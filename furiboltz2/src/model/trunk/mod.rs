//! Boltz-2's trunk on the device at any token bucket (`boltz/model/models/boltz2.py`, `Boltz2.forward` up to the
//! distogram head): recycling over the MSA and template modules and the Pairformer stack. A [`TrunkBucket`] binds the
//! bucket's kernels and names its bond terms and cache slot; the MSA and template modules run through [`PairModules`].
mod bucket;
mod inputs;
pub mod msa;
pub mod pipeline;
pub mod template;
pub mod tiled;

pub use bucket::TrunkBucket;
pub use inputs::relative_features;

use self::pipeline::TrunkStorage;
use super::{
    contact::{self, Contacts},
    features::FeatureBundle,
    input_embedding::EmbeddedState,
    pipeline as p,
    runtime::{CacheStats, LoadContext, PackSpec, ParameterCache, WeightSource},
    weights::{WeightArchive, WeightFormat},
};
use crate::host::pairformer::{self, Masks, PairformerStack};
use crate::host::values::HbmValues;
use crate::kernel::ops_trunk::{self as kernels, PairChannels, Projected, SingleChannels};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::{cell::RefCell, future::Future, pin::Pin};

use fb_prim::nn::Chip;

pub type Rows<R, C, D = f32> = HbmTensor<D, Chip, m![R, C]>;

pub type Grid<T, P, D = f32> = HbmTensor<D, Chip, m![T, P, PairChannels]>;

type RowMapping<R, C> = m![R, C];

pub type Weight<Outputs, Inputs> = HbmTensor<bf16, Chip, m![Outputs, Inputs]>;

pub type Vector<Features> = HbmTensor<f32, Chip, m![Features]>;

pub type Indices<R> = HbmTensor<i32, Chip, m![R]>;

pub type PairRows<B, D = f32> = Grid<<B as TrunkBucket>::Tokens, <B as TrunkBucket>::Partners, D>;

pub type SingleRows<B> = fb_prim::shape::SingleState<<B as TrunkBucket>::Tokens>;

pub type Embedding<B> = SingleRows<B>;

const SOURCES_BEFORE_BONDS: [&str; 10] = [
    "s_init.weight",
    "z_init_1.weight",
    "z_init_2.weight",
    "rel_pos.linear_layer.weight",
    "s_recycle.weight",
    "z_recycle.weight",
    "s_norm.weight",
    "s_norm.bias",
    "z_norm.weight",
    "z_norm.bias",
];

const SOURCES_AFTER_BONDS: [&str; 3] = [
    "contact_conditioning.encoding_unspecified",
    "distogram_module.distogram.weight",
    "distogram_module.distogram.bias",
];

const CHECKPOINTS: [&str; 2] = [
    "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
];

const LAYERS: (&str, usize) = ("pairformer_module.layers", 64);

const RELATIVE_FEATURES: usize = 139;

pub struct TrunkWeights<B: TrunkBucket> {
    s_init: Weight<Projected, SingleChannels>,
    z_init_1: Weight<PairChannels, SingleChannels>,
    z_init_2: Weight<PairChannels, SingleChannels>,
    relative: Weight<PairChannels, kernels::relative::Inputs>,
    s_recycle: Weight<Projected, SingleChannels>,
    z_recycle: Weight<kernels::recycle_z::Outputs, PairChannels>,
    s_norm: (Vector<SingleChannels>, Vector<SingleChannels>),
    z_norm: (Vector<PairChannels>, Vector<PairChannels>),
    bonds: B::BondWeights,
    contact_unspecified: Vector<PairChannels>,
    distogram: (
        Weight<kernels::distogram::Outputs, PairChannels>,
        Vector<kernels::distogram::Outputs>,
    ),
}

impl<B: TrunkBucket> TrunkWeights<B> {
    async fn load(device: &mut Device, archive: &WeightArchive) -> Result<(Self, CacheStats)> {
        ensure!(
            CHECKPOINTS.contains(&archive.checkpoint_sha256()),
            "unqualified trunk architecture"
        );
        let read = |name: &str| archive.f32(name, &archive.shape(name)?);
        let relative = read("rel_pos.linear_layer.weight")?;
        ensure!(
            relative.len() == PairChannels::SIZE * RELATIVE_FEATURES,
            "relative input architecture"
        );
        let mut padded = vec![0.; PairChannels::SIZE * kernels::relative::Inputs::SIZE];
        for (row, weights) in relative.chunks_exact(RELATIVE_FEATURES).enumerate() {
            let start = row * kernels::relative::Inputs::SIZE;
            padded[start..start + RELATIVE_FEATURES].copy_from_slice(weights);
        }
        let weights = Self {
            s_init: upload_bf16(device, &read("s_init.weight")?).await?,
            z_init_1: upload_bf16(device, &read("z_init_1.weight")?).await?,
            z_init_2: upload_bf16(device, &read("z_init_2.weight")?).await?,
            relative: upload_bf16(device, &padded).await?,
            s_recycle: upload_bf16(device, &read("s_recycle.weight")?).await?,
            z_recycle: upload_bf16(device, &read("z_recycle.weight")?).await?,
            s_norm: (
                upload(device, read("s_norm.weight")?).await?,
                upload(device, read("s_norm.bias")?).await?,
            ),
            z_norm: (
                upload(device, read("z_norm.weight")?).await?,
                upload(device, read("z_norm.bias")?).await?,
            ),
            bonds: B::load_bonds(device, archive).await?,
            contact_unspecified: upload(device, read("contact_conditioning.encoding_unspecified")?)
                .await?,
            distogram: (
                upload_bf16(device, &read("distogram_module.distogram.weight")?).await?,
                // The bias adds to the FP32 sums as the BF16 value autocast rounds it to.
                upload(
                    device,
                    rounded_to_bf16(read("distogram_module.distogram.bias")?),
                )
                .await?,
            ),
        };
        let stats = CacheStats {
            uploads: B::WEIGHTS_UPLOADS,
            packed_bytes: B::WEIGHTS_BYTES,
        };
        Ok((weights, stats))
    }
}

async fn upload_bf16<Mapping: M>(
    device: &mut Device,
    values: &[f32],
) -> Result<HbmTensor<bf16, Chip, Mapping>> {
    crate::host::values::upload_bf16(device, values).await
}

async fn upload_indices<Mapping: M>(
    device: &mut Device,
    values: Vec<i32>,
) -> Result<HbmTensor<i32, Chip, Mapping>> {
    crate::host::values::upload(device, values).await
}

async fn upload<Mapping: M>(
    device: &mut Device,
    values: Vec<f32>,
) -> Result<HbmTensor<f32, Chip, Mapping>> {
    crate::host::values::upload(device, values).await
}

fn rounded_to_bf16(values: Vec<f32>) -> Vec<f32> {
    values
        .into_iter()
        .map(|value| bf16::from_f32(value).to_f32())
        .collect()
}

pub fn initialize<B: TrunkBucket>(
    ctx: &mut LoadContext,
) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
    Box::pin(async move {
        let sources = SOURCES_BEFORE_BONDS
            .iter()
            .chain(B::BOND_SOURCES)
            .chain(&SOURCES_AFTER_BONDS)
            .map(|name| WeightSource::new(*name, WeightFormat::Native))
            .collect();
        let spec = PackSpec {
            region: "trunk".into(),
            packing: B::WEIGHTS_PACKING.into(),
            sources,
        };
        ctx.stage_group(B::WEIGHTS_SLOT, spec, |device, archive| {
            Box::pin(TrunkWeights::<B>::load(device, archive))
        })
        .await?;
        contact::initialize(ctx, "trunk", "").await?;
        PairformerStack::<B>::register(ctx, LAYERS.0, LAYERS.1).await
    })
}

/// The MSA and template modules the trunk runs in each recycling pass for bucket `B`.
pub trait PairModules<B: TrunkBucket> {
    type Request;

    fn templates_supported(&self) -> bool {
        false
    }

    fn prepare<'a>(
        &'a mut self,
        device: &'a mut Device,
        features: &'a FeatureBundle,
    ) -> p::StageFuture<'a, Self::Request>;

    fn forward<'a>(
        &'a mut self,
        device: &'a mut Device,
        request: &'a Self::Request,
        z: pairformer::PairState<B>,
        embedding: Embedding<B>,
    ) -> p::StageFuture<
        'a,
        (
            pairformer::PairState<B>,
            pairformer::PairState<B>,
            Embedding<B>,
        ),
    >;
}

/// The trunk's output of one input: the FP32 tracks (rows as the later LayerNorms read them, so a stage borrows them
/// in place), the relative position encoding the diffusion conditioning reads and the distogram logits.
pub struct TrunkState<B: TrunkBucket> {
    pub n: usize,
    pub passes: usize,
    pub s: RefCell<Option<SingleRows<B>>>,
    pub z: RefCell<Option<Rows<<B as TrunkBucket>::Pairs, PairChannels>>>,
    pub relative: RefCell<Option<B::Relative>>,
    pub distogram: B::Distogram,
}

pub struct Trunk<B: TrunkBucket, Modules: PairModules<B>> {
    pub modules: Modules,
    stack: PairformerStack<B>,
    checkpoint: String,
}

impl<B: TrunkBucket, Modules: PairModules<B>> Trunk<B, Modules> {
    pub async fn from_cache_on(
        device: &mut Device,
        cache: &ParameterCache,
        modules: Modules,
    ) -> Result<Self> {
        cache.get::<TrunkWeights<B>>(B::WEIGHTS_SLOT)?;
        let stack = PairformerStack::from_cache(device, cache, LAYERS.0, LAYERS.1).await?;
        Ok(Self {
            modules,
            stack,
            checkpoint: cache.checkpoint_sha256().into(),
        })
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        cache: &ParameterCache,
        features: &FeatureBundle,
        input: &EmbeddedState,
        recycles: usize,
    ) -> Result<TrunkStorage> {
        let embedding = B::take_embedding(input)?;
        let (embedding, state) = self.run(device, cache, features, embedding, recycles).await?;
        B::return_embedding(input, embedding);
        Ok(B::storage(state))
    }

    async fn run(
        &mut self,
        device: &mut Device,
        cache: &ParameterCache,
        features: &FeatureBundle,
        mut embedding: Embedding<B>,
        recycles: usize,
    ) -> Result<(Embedding<B>, TrunkState<B>)> {
        ensure!(
            self.checkpoint == cache.checkpoint_sha256(),
            "trunk checkpoint/cache mismatch"
        );
        ensure!(recycles <= 10, "supported recycling steps 0..10");
        let n = features.lengths.tokens;
        ensure!(n > 0 && n <= B::TOKENS, "trunk token capacity");
        let bonds = B::bonds(device, features, n).await?;
        let contacts = Contacts::from_features(
            n,
            &inputs::feature(features, "contact_conditioning")?,
            &inputs::feature(features, "contact_threshold")?,
            p::StageId::Trunk,
        )?;
        ensure!(
            self.modules.templates_supported()
                || inputs::feature(features, "template_mask")?
                    .iter()
                    .all(|x| *x == 0.),
            "active template needs the template module"
        );
        let tokens = inputs::feature(features, "token_pad_mask")?;
        let pairs: Vec<f32> = tokens
            .iter()
            .flat_map(|a| tokens.iter().map(move |b| a * b))
            .collect();
        let masks = Masks::<B>::upload(device, &tokens, &pairs, n).await?;
        let (mut s, mut z) =
            pairformer::upload_states::<B>(device, &vec![0.; n * 384], &vec![0.; n * n * 128], n)
                .await?;
        let relative: Rows<B::Pairs, kernels::relative::Inputs> =
            upload(device, relative_features::<B>(features)?).await?;
        let request = self.modules.prepare(device, features).await?;
        let weights = cache.get::<TrunkWeights<B>>(B::WEIGHTS_SLOT)?;

        let s_init = B::single_projection(device, &embedding, &weights.s_init).await?;
        let a = B::pair_projection(device, &embedding, &weights.z_init_1).await?;
        let b = B::pair_projection(device, &embedding, &weights.z_init_2).await?;
        let relative: PairRows<B, bf16> = B::relative(device, &relative, &weights.relative)
            .await?
            .relabel();
        let zero;
        let contact = match contacts {
            None => &weights.contact_unspecified,
            // The gathered rows carry every pair's contact term, UNSPECIFIED included.
            Some(_) => {
                zero = upload(device, vec![0.; PairChannels::SIZE]).await?;
                &zero
            }
        };
        let (mut z_init, relative) = B::initial_pair(
            device,
            a,
            b.relabel(),
            relative,
            &weights.bonds,
            &bonds,
            contact,
        )
        .await?;
        if let Some(contacts) = &contacts {
            let table = contacts
                .table(device, cache.get::<contact::Weights>(&contact::slot(""))?)
                .await?;
            let offsets: Indices<B::Pairs> =
                upload_indices(device, contacts.offsets(B::TOKENS)).await?;
            let rows = B::gather_contacts(device, &table, &offsets).await?;
            if contact::dumping() {
                let host = rows
                    .to_host::<RowMapping<B::Pairs, PairChannels>>(&mut device.pdma)
                    .await?
                    .into_vec();
                contact::dump(
                    &format!("trunk-{}", &self.checkpoint[..12]),
                    n,
                    B::TOKENS,
                    &host,
                )?;
            }
            z_init = B::add_pairs(device, &z_init, &rows.relabel()).await?;
        }
        let z_init: pairformer::PairState<B> = HbmValues::relabeled(z_init);

        let mut distogram = None;
        for pass in 0..=recycles {
            let (s_weight, s_bias) = &weights.s_norm;
            let s_normalized = B::norm_single(device, &s.relabel(), s_weight, s_bias).await?;
            let (z_weight, z_bias) = &weights.z_norm;
            let z_normalized = B::norm_pair(device, &z.relabel(), z_weight, z_bias).await?;
            let s_update = B::single_projection(device, &s_normalized, &weights.s_recycle).await?;
            let z_update = B::pair_recycling(device, &z_normalized, &weights.z_recycle).await?;
            let recycled_s = B::add_single(device, &s_init, &s_update).await?;
            let recycled_z = B::add_pair_update(device, &z_init, z_update.relabel()).await?;
            let (update, parent, borrowed) = self
                .modules
                .forward(device, &request, recycled_z, embedding)
                .await?;
            embedding = borrowed;
            let recycled_z = B::add_pairs(device, &parent.relabel(), &update.relabel()).await?;
            (s, z) = self
                .stack
                .forward(
                    device,
                    cache,
                    HbmValues::relabeled(recycled_s),
                    HbmValues::relabeled(recycled_z),
                    &masks,
                )
                .await?;
            if pass == recycles {
                let rows: PairRows<B> = z.relabel();
                let symmetric = B::symmetrize(device, &rows).await?;
                z = HbmValues::relabeled(rows);
                let (weight, bias) = &weights.distogram;
                distogram = Some(B::distogram(device, &symmetric.relabel(), weight, bias).await?);
            }
        }
        let state = TrunkState {
            n,
            passes: recycles + 1,
            s: RefCell::new(Some(s.relabel())),
            z: RefCell::new(Some(z.relabel())),
            relative: RefCell::new(Some(HbmValues::relabeled(relative))),
            distogram: HbmValues::relabeled(
                distogram.expect("the last pass computes the distogram"),
            ),
        };
        Ok((embedding, state))
    }
}
