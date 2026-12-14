//! What the trunk differs in between token buckets: its kernel modules, the bond terms of `z_init`, the input
//! embeddings it accepts and its cache slot. Each kernel binding is one launch of `fb_k_trunk::kernel::ops_trunk`.
use super::inputs::{bond_offsets, feature};
use super::pipeline::TrunkStorage;
use super::{
    Embedding, Indices, PairRows, Rows, TrunkState, Vector, Weight, upload, upload_bf16,
    upload_indices,
};
use crate::host::pairformer::{self, Bucket, Tokens128, Tokens256, Tokens512};
use crate::host::values::HbmValues;
use crate::kernel::ops_diffusion_conditioning as conditioning;
use crate::kernel::ops_trunk::{
    self as k, Binary, PairChannels, Projected, SingleChannels, TrunkKernels, Types,
};
use k::distogram::Outputs as DistogramBins;
use crate::model::{
    features::FeatureBundle, input_embedding::EmbeddedState, weights::WeightArchive,
};
use crate::pairformer::residual_stream;
use eyre::{Result, ensure, eyre};
use furiosa_opt_std::prelude::*;
use std::cell::RefCell;

#[allow(async_fn_in_trait)]
pub trait TrunkBucket: Bucket {
    type Tokens: AxisName + Send + Sync;
    type Partners: AxisName;
    type Pairs: AxisName + Send + Sync;
    type Kernels: TrunkKernels<
        Tokens = Self::Tokens,
        Partners = Self::Partners,
        Pairs = Self::Pairs,
    >;
    type Relative: HbmValues<Element = bf16> + Send + 'static;
    type Distogram: HbmValues<Element = bf16> + Send + 'static;
    type BondWeights: Send + Sync + 'static;
    type Bonds;

    const WEIGHTS_SLOT: &'static str;
    const WEIGHTS_PACKING: &'static str;
    const BOND_SOURCES: &'static [&'static str];
    const WEIGHTS_UPLOADS: usize;
    const WEIGHTS_BYTES: usize;

    async fn load_bonds(device: &mut Device, archive: &WeightArchive) -> Result<Self::BondWeights>;
    async fn bonds(
        device: &mut Device,
        features: &FeatureBundle,
        tokens: usize,
    ) -> Result<Self::Bonds>;
    fn take_embedding(input: &EmbeddedState) -> Result<Embedding<Self>>;
    fn return_embedding(input: &EmbeddedState, embedding: Embedding<Self>);
    fn storage(state: TrunkState<Self>) -> TrunkStorage;

    /// `bf16(bf16(x) · Wᵀ)` of the single track `[Tokens, 384]`: `s_init` and `s_recycle`.
    async fn single_projection(
        device: &mut Device,
        single: &Rows<Self::Tokens, SingleChannels>,
        weight: &Weight<Projected, SingleChannels>,
    ) -> Result<Rows<Self::Tokens, Projected, bf16>> {
        Ok(launch(Self::Kernels::single_projection(), (&mut *device, single, weight)).await?)
    }
    async fn pair_projection(
        device: &mut Device,
        single: &Rows<Self::Tokens, SingleChannels>,
        weight: &Weight<PairChannels, SingleChannels>,
    ) -> Result<Rows<Self::Tokens, PairChannels, bf16>> {
        Ok(launch(Self::Kernels::pair_projection(), (&mut *device, single, weight)).await?)
    }
    async fn relative(
        device: &mut Device,
        features: &Rows<Self::Pairs, k::relative::Inputs>,
        weight: &Weight<PairChannels, k::relative::Inputs>,
    ) -> Result<Rows<Self::Pairs, PairChannels, bf16>> {
        Ok(launch(Self::Kernels::relative(), (&mut *device, features, weight)).await?)
    }
    #[allow(clippy::too_many_arguments)]
    async fn initial_pair(
        device: &mut Device,
        left: Rows<Self::Tokens, PairChannels, bf16>,
        right: Rows<Self::Partners, PairChannels, bf16>,
        relative: PairRows<Self, bf16>,
        weights: &Self::BondWeights,
        bonds: &Self::Bonds,
        contact: &Vector<PairChannels>,
    ) -> Result<(PairRows<Self>, PairRows<Self, bf16>)>;
    async fn gather_contacts(
        device: &mut Device,
        table: &k::contact::table::Table,
        offsets: &Indices<Self::Pairs>,
    ) -> Result<Rows<Self::Pairs, PairChannels>> {
        Ok(launch(Self::Kernels::gather_contacts(), (&mut *device, table, offsets)).await?)
    }
    async fn add_pairs(
        device: &mut Device,
        pair: &PairRows<Self>,
        update: &PairRows<Self>,
    ) -> Result<PairRows<Self>> {
        Ok(launch(Self::Kernels::add_pairs(), (&mut *device, pair, update)).await?)
    }
    async fn norm_single(
        device: &mut Device,
        single: &Rows<Self::Tokens, SingleChannels>,
        weight: &Vector<SingleChannels>,
        bias: &Vector<SingleChannels>,
    ) -> Result<Rows<Self::Tokens, SingleChannels>> {
        Ok(launch(Self::Kernels::norm_single(), (&mut *device, single, weight, bias)).await?)
    }
    async fn norm_pair(
        device: &mut Device,
        pair: &Rows<Self::Pairs, PairChannels>,
        weight: &Vector<PairChannels>,
        bias: &Vector<PairChannels>,
    ) -> Result<Rows<Self::Pairs, PairChannels>> {
        Ok(launch(Self::Kernels::norm_pair(), (&mut *device, pair, weight, bias)).await?)
    }
    async fn pair_recycling(
        device: &mut Device,
        pair: &Rows<Self::Pairs, PairChannels>,
        weight: &Weight<k::recycle_z::Outputs, PairChannels>,
    ) -> Result<Rows<Self::Pairs, k::recycle_z::Outputs, bf16>> {
        Ok(launch(Self::Kernels::pair_recycling(), (&mut *device, pair, weight)).await?)
    }
    /// `f32(bf16(s_init + update))`.
    async fn add_single(
        device: &mut Device,
        initial: &Rows<Self::Tokens, Projected, bf16>,
        update: &Rows<Self::Tokens, Projected, bf16>,
    ) -> Result<Rows<Self::Tokens, Projected>> {
        Ok(launch(Self::Kernels::add_single(), (&mut *device, initial, update)).await?)
    }
    /// `z + f32(u)` of the FP32 pair track and a BF16 update.
    async fn add_pair_update(
        device: &mut Device,
        pair: &pairformer::PairState<Self>,
        update: Rows<Self::Pairs, k::recycle_z::Outputs, bf16>,
    ) -> Result<pairformer::PairState<Self>>;
    async fn symmetrize(device: &mut Device, pair: &PairRows<Self>) -> Result<PairRows<Self>> {
        Ok(launch(Self::Kernels::symmetrize(), (&mut *device, pair)).await?)
    }
    async fn distogram(
        device: &mut Device,
        pair: &Rows<Self::Pairs, PairChannels>,
        weight: &Weight<k::distogram::Outputs, PairChannels>,
        bias: &Vector<k::distogram::Outputs>,
    ) -> Result<Rows<Self::Pairs, k::distogram::Outputs, bf16>> {
        Ok(launch(Self::Kernels::distogram(), (&mut *device, pair, weight, bias)).await?)
    }
}

fn checkout<Embedded: HbmValues<Element = f32>, Mapping: M>(
    lease: &RefCell<Option<Embedded>>,
) -> Result<HbmTensor<f32, m![1], Mapping>> {
    let embedded = lease
        .borrow_mut()
        .take()
        .ok_or_else(|| eyre!("input embedding owner checked out"))?;
    Ok(embedded.relabel())
}

fn check_in<Embedded: HbmValues<Element = f32>, Mapping: M>(
    lease: &RefCell<Option<Embedded>>,
    embedding: HbmTensor<f32, m![1], Mapping>,
) {
    lease.replace(Some(HbmValues::relabeled(embedding)));
}

pub struct GatheredBondWeights {
    /// `token_bonds` for an unbonded and a bonded pair, BF16.
    bonded: HbmTensor<bf16, m![1], m![Binary, PairChannels]>,
    /// `token_bonds_type`, 7 types padded to 8, FP32.
    types: HbmTensor<f32, m![1], m![Types, PairChannels]>,
}

async fn load_gathered_bonds(
    device: &mut Device,
    archive: &WeightArchive,
) -> Result<GatheredBondWeights> {
    let read = |name: &str| archive.f32(name, &archive.shape(name)?);
    ensure!(
        archive.shape("token_bonds.weight")? == [128, 1],
        "binary bond linear architecture"
    );
    let mut bonded = vec![0.; 128];
    bonded.extend(read("token_bonds.weight")?);
    ensure!(
        archive.shape("token_bonds_type.weight")? == [7, 128],
        "bond type architecture"
    );
    let mut types = read("token_bonds_type.weight")?;
    types.resize(Types::SIZE * 128, 0.);
    Ok(GatheredBondWeights {
        bonded: upload_bf16(device, &bonded).await?,
        types: upload(device, types).await?,
    })
}

type Logits<Tokens, Keys> = HbmTensor<bf16, m![1], m![Tokens, Keys, DistogramBins]>;

const TRUNK256_PACKING: &str = "trunk256-native-v3:relative139-pad160,bf16-ce,fp32-norm,rounded-linear-bias;binary-bond-gather,types7-pad8,unspecified-contact";

const TRUNK512_PACKING: &str = "trunk512-native-v3:relative139-pad160,bf16-ce,fp32-norm,rounded-linear-bias;binary-bond-gather,types7-pad8,unspecified-contact";

type Indices2<I, J> = HbmTensor<i32, m![1], m![I, J]>;

/// 128 tokens.
impl TrunkBucket for Tokens128 {
    type Tokens = k::Tokens;
    type Partners = k::Partners;
    type Pairs = k::Pairs;
    type Kernels = k::n128::Kernels;
    type Relative = conditioning::n128::PairState;
    type Distogram = Logits<conditioning::n128::Tok, conditioning::n128::Key>;
    type BondWeights = Vector<PairChannels>;
    type Bonds = ();

    const WEIGHTS_SLOT: &'static str = "trunk128/native-v2";
    const WEIGHTS_PACKING: &'static str = "trunk128-native-v2:relative139-pad160,bf16-ce,fp32-norm,rounded-linear-bias;zero-bond-type0-unspecified-contact";
    const BOND_SOURCES: &'static [&'static str] = &["token_bonds_type.weight"];
    const WEIGHTS_UPLOADS: usize = 14;
    const WEIGHTS_BYTES: usize = 881920;

    fn take_embedding(input: &EmbeddedState) -> Result<Embedding<Self>> {
        match input {
            EmbeddedState::W8N128(state) => checkout(&state.s_inputs),
            EmbeddedState::W128N128(state) => checkout(&state.s_inputs),
            _ => Err(eyre!("larger recycled trunk provider is pending")),
        }
    }

    fn return_embedding(input: &EmbeddedState, embedding: Embedding<Self>) {
        match input {
            EmbeddedState::W8N128(state) => check_in(&state.s_inputs, embedding),
            EmbeddedState::W128N128(state) => check_in(&state.s_inputs, embedding),
            _ => unreachable!("the trunk took the embedding from an accepted input"),
        }
    }

    fn storage(state: TrunkState<Self>) -> TrunkStorage {
        TrunkStorage::N128(state)
    }

    /// Row 0 of the bond-type embedding: the 128-token trunk runs only inputs without bonds.
    async fn load_bonds(device: &mut Device, archive: &WeightArchive) -> Result<Self::BondWeights> {
        let types = archive.f32(
            "token_bonds_type.weight",
            &archive.shape("token_bonds_type.weight")?,
        )?;
        upload(device, types[..PairChannels::SIZE].to_vec()).await
    }

    async fn bonds(_: &mut Device, features: &FeatureBundle, _: usize) -> Result<()> {
        ensure!(
            feature(features, "token_bonds")?.iter().all(|value| *value == 0.)
                && feature(features, "type_bonds")?.iter().all(|value| *value == 0.),
            "nonzero bonds need the general initialization entry"
        );
        Ok(())
    }

    async fn initial_pair(
        device: &mut Device,
        left: Rows<Self::Tokens, PairChannels, bf16>,
        right: Rows<Self::Partners, PairChannels, bf16>,
        relative: PairRows<Self, bf16>,
        bond: &Self::BondWeights,
        _: &(),
        contact: &Vector<PairChannels>,
    ) -> Result<(PairRows<Self>, PairRows<Self, bf16>)> {
        let pair = launch(
            k::init_pair::forward,
            (&mut *device, &left, &right, &relative, bond, contact),
        )
        .await?;
        Ok((pair, relative))
    }

    async fn add_pair_update(
        device: &mut Device,
        pair: &pairformer::PairState<Self>,
        update: Rows<Self::Pairs, k::recycle_z::Outputs, bf16>,
    ) -> Result<pairformer::PairState<Self>> {
        let update = update.relabel();
        Ok(launch(residual_stream::pair128::add, (&mut *device, pair, &update)).await?)
    }
}

/// 256 tokens.
impl TrunkBucket for Tokens256 {
    type Tokens = k::n256::Tokens;
    type Partners = k::n256::Partners;
    type Pairs = k::n256::Pairs;
    type Kernels = k::n256::Kernels;
    type Relative = conditioning::n256::PairState;
    type Distogram = Logits<conditioning::n256::Tok, conditioning::n256::Key>;
    type BondWeights = GatheredBondWeights;
    type Bonds = (
        Indices2<k::n256::init_pair_bonds::I, k::n256::init_pair_bonds::J>,
        Indices2<k::n256::init_pair_bonds::I, k::n256::init_pair_bonds::J>,
    );

    const WEIGHTS_SLOT: &'static str = "trunk256/native-v3";
    const WEIGHTS_PACKING: &'static str = TRUNK256_PACKING;
    const BOND_SOURCES: &'static [&'static str] =
        &["token_bonds.weight", "token_bonds_type.weight"];
    const WEIGHTS_UPLOADS: usize = 15;
    const WEIGHTS_BYTES: usize = 886016;

    fn take_embedding(input: &EmbeddedState) -> Result<Embedding<Self>> {
        match input {
            EmbeddedState::N256(state) => checkout(&state.s_inputs),
            _ => Err(eyre!("larger recycled trunk provider is pending")),
        }
    }

    fn return_embedding(input: &EmbeddedState, embedding: Embedding<Self>) {
        match input {
            EmbeddedState::N256(state) => check_in(&state.s_inputs, embedding),
            _ => unreachable!("the trunk took the embedding from an accepted input"),
        }
    }

    fn storage(state: TrunkState<Self>) -> TrunkStorage {
        TrunkStorage::N256(state)
    }

    async fn load_bonds(device: &mut Device, archive: &WeightArchive) -> Result<Self::BondWeights> {
        load_gathered_bonds(device, archive).await
    }

    async fn bonds(
        device: &mut Device,
        features: &FeatureBundle,
        tokens: usize,
    ) -> Result<Self::Bonds> {
        let (bonds, types) = bond_offsets(features, tokens, Self::TOKENS)?;
        let bonds: Indices2<k::n256::init_pair_bonds::I, k::n256::init_pair_bonds::J> =
            upload_indices(device, bonds).await?;
        let types: Indices2<k::n256::init_pair_bonds::I, k::n256::init_pair_bonds::J> =
            upload_indices(device, types).await?;
        Ok((bonds, types))
    }

    async fn initial_pair(
        device: &mut Device,
        left: Rows<Self::Tokens, PairChannels, bf16>,
        right: Rows<Self::Partners, PairChannels, bf16>,
        relative: PairRows<Self, bf16>,
        weights: &Self::BondWeights,
        (bond_offsets, type_offsets): &Self::Bonds,
        contact: &Vector<PairChannels>,
    ) -> Result<(PairRows<Self>, PairRows<Self, bf16>)> {
        let (left, right, relative) = (left.relabel(), right.relabel(), relative.relabel());
        let pair = launch(
            k::n256::init_pair_bonds::forward,
            (
                &mut *device,
                &left,
                &right,
                &relative,
                &weights.bonded,
                bond_offsets,
                &weights.types,
                type_offsets,
                contact,
            ),
        )
        .await?;
        Ok((pair.relabel(), relative.relabel()))
    }

    async fn add_pair_update(
        device: &mut Device,
        pair: &pairformer::PairState<Self>,
        update: Rows<Self::Pairs, k::recycle_z::Outputs, bf16>,
    ) -> Result<pairformer::PairState<Self>> {
        let update = update.relabel();
        Ok(launch(residual_stream::pair256::add, (&mut *device, pair, &update)).await?)
    }
}

/// 512 tokens.
impl TrunkBucket for Tokens512 {
    type Tokens = k::n512::Tokens;
    type Partners = k::n512::Partners;
    type Pairs = k::n512::Pairs;
    type Kernels = k::n512::Kernels;
    type Relative = conditioning::n512::PairState;
    type Distogram = Logits<conditioning::n512::Tok, conditioning::n512::Key>;
    type BondWeights = GatheredBondWeights;
    type Bonds = (
        Indices2<k::n512::init_pair_bonds::I, k::n512::init_pair_bonds::J>,
        Indices2<k::n512::init_pair_bonds::I, k::n512::init_pair_bonds::J>,
    );

    const WEIGHTS_SLOT: &'static str = "trunk512/native-v3";
    const WEIGHTS_PACKING: &'static str = TRUNK512_PACKING;
    const BOND_SOURCES: &'static [&'static str] =
        &["token_bonds.weight", "token_bonds_type.weight"];
    const WEIGHTS_UPLOADS: usize = 15;
    const WEIGHTS_BYTES: usize = 886016;

    fn take_embedding(input: &EmbeddedState) -> Result<Embedding<Self>> {
        match input {
            EmbeddedState::N384(state) => checkout(&state.s_inputs),
            EmbeddedState::N512(state) => checkout(&state.s_inputs),
            _ => Err(eyre!("larger recycled trunk provider is pending")),
        }
    }

    fn return_embedding(input: &EmbeddedState, embedding: Embedding<Self>) {
        match input {
            EmbeddedState::N384(state) => check_in(&state.s_inputs, embedding),
            EmbeddedState::N512(state) => check_in(&state.s_inputs, embedding),
            _ => unreachable!("the trunk took the embedding from an accepted input"),
        }
    }

    fn storage(state: TrunkState<Self>) -> TrunkStorage {
        TrunkStorage::N512(state)
    }

    async fn load_bonds(device: &mut Device, archive: &WeightArchive) -> Result<Self::BondWeights> {
        load_gathered_bonds(device, archive).await
    }

    async fn bonds(
        device: &mut Device,
        features: &FeatureBundle,
        tokens: usize,
    ) -> Result<Self::Bonds> {
        let (bonds, types) = bond_offsets(features, tokens, Self::TOKENS)?;
        let bonds: Indices2<k::n512::init_pair_bonds::I, k::n512::init_pair_bonds::J> =
            upload_indices(device, bonds).await?;
        let types: Indices2<k::n512::init_pair_bonds::I, k::n512::init_pair_bonds::J> =
            upload_indices(device, types).await?;
        Ok((bonds, types))
    }

    async fn initial_pair(
        device: &mut Device,
        left: Rows<Self::Tokens, PairChannels, bf16>,
        right: Rows<Self::Partners, PairChannels, bf16>,
        relative: PairRows<Self, bf16>,
        weights: &Self::BondWeights,
        (bond_offsets, type_offsets): &Self::Bonds,
        contact: &Vector<PairChannels>,
    ) -> Result<(PairRows<Self>, PairRows<Self, bf16>)> {
        let (left, right, relative) = (left.relabel(), right.relabel(), relative.relabel());
        let pair = launch(
            k::n512::init_pair_bonds::forward,
            (
                &mut *device,
                &left,
                &right,
                &relative,
                &weights.bonded,
                bond_offsets,
                &weights.types,
                type_offsets,
                contact,
            ),
        )
        .await?;
        Ok((pair.relabel(), relative.relabel()))
    }

    async fn add_pair_update(
        device: &mut Device,
        pair: &pairformer::PairState<Self>,
        update: Rows<Self::Pairs, k::recycle_z::Outputs, bf16>,
    ) -> Result<pairformer::PairState<Self>> {
        let update = update.relabel();
        Ok(launch(residual_stream::pair512::add, (&mut *device, pair, &update)).await?)
    }
}
