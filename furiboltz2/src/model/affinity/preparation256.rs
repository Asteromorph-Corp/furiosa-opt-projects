//! Affinity-specific source-order projections and geometry/conditioning.
use crate::host::pairformer::NamedWeights;
use crate::host::values::{HbmValues, bf16_values, upload};
use crate::{
    kernel::ops_diffusion_conditioning::n256 as g,
    ops_transition_layer::n256 as t,
};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use g::{In, Src};
use fb_k_confidence::geometry::{self, n256 as gm};
use gm::Pairs as ER;
use fb_k_affinity::preparation as p;
use p::{Channels as C, Pack as P, Partners as J, Tokens as I};
use t::{C as TC, H as TH, P as TP, R as TR};
use fb_prim::nn::Chip;
pub use fb_k_confidence::samples::Coordinates;
pub use p::{PairState, Single};
pub struct Features {
    pub pair_mask: p::PairMask,
    pub pool_mask: p::PairRows,
    pub indices: geometry::AtomOffsets<gm::Tokens>,
    pub present: geometry::Present<gm::Tokens>,
    pub logical_n: usize,
    pub logical_atoms: usize,
}
/// One transition of the pairwise conditioner, its 256 hidden channels zero-padded to 512.
struct Transition {
    norm: HbmTensor<f32, Chip, m![TP, TC]>,
    fc1: HbmTensor<bf16, Chip, m![TH, TC]>,
    fc2: HbmTensor<bf16, Chip, m![TH, TC]>,
    fc3: HbmTensor<bf16, Chip, m![TC, TH]>,
}

impl Transition {
    async fn load(device: &mut Device, weights: &impl NamedWeights, name: &str) -> Result<Self> {
        let get =
            |part: &str| -> Result<Vec<f32>> { Ok(weights.weight(&format!("{name}.{part}"))?.values) };
        let mut norm = get("norm.weight")?;
        norm.extend(get("norm.bias")?);
        let mut fc1 = get("fc1.weight")?;
        let mut fc2 = get("fc2.weight")?;
        fc1.resize(512 * 128, 0.);
        fc2.resize(512 * 128, 0.);
        let narrow = get("fc3.weight")?;
        let mut fc3 = vec![0.; 128 * 512];
        for (row, values) in narrow.chunks_exact(256).enumerate() {
            fc3[row * 512..row * 512 + 256].copy_from_slice(values);
        }
        Ok(Self {
            norm: upload(device, norm).await?,
            fc1: upload(device, bf16_values(fc1)).await?,
            fc2: upload(device, bf16_values(fc2)).await?,
            fc3: upload(device, bf16_values(fc3)).await?,
        })
    }
}
pub struct Preparation256 {
    norm: p::Norm,
    pair_weight: p::Weight,
    s1: p::SingleWeight,
    s2: p::SingleWeight,
    bounds: geometry::Boundaries,
    table: geometry::Table,
    cn: HbmTensor<f32, Chip, m![P, In]>,
    cw: HbmTensor<bf16, Chip, m![C, In]>,
    transitions: [Transition; 2],
}
impl Preparation256 {
    pub async fn load_source_on(
        device: &mut Device,
        weights: &impl NamedWeights,
    ) -> Result<Self> {
        let get = |name: &str| -> Result<Vec<f32>> { Ok(weights.weight(name)?.values) };
        let mut norm = get("z_norm.weight")?;
        norm.extend(get("z_norm.bias")?);
        let mut init_norm = get("pairwise_conditioner.dim_pairwise_init_proj.0.weight")?;
        init_norm.extend(get("pairwise_conditioner.dim_pairwise_init_proj.0.bias")?);
        let mut bounds = get("boundaries")?;
        ensure!(bounds.len() == 63, "affinity distance boundaries");
        bounds.push(f32::INFINITY);
        let transitions = [
            Transition::load(device, weights, "pairwise_conditioner.transitions.0").await?,
            Transition::load(device, weights, "pairwise_conditioner.transitions.1").await?,
        ];
        Ok(Self {
            norm: upload(device, norm).await?,
            pair_weight: upload(device, bf16_values(get("z_linear.weight")?)).await?,
            s1: upload(device, bf16_values(get("s_to_z_prod_in1.weight")?)).await?,
            s2: upload(device, bf16_values(get("s_to_z_prod_in2.weight")?)).await?,
            bounds: upload(device, bounds).await?,
            table: upload(device, get("dist_bin_pairwise_embed.weight")?).await?,
            cn: upload(device, init_norm).await?,
            cw: upload(
                device,
                bf16_values(get("pairwise_conditioner.dim_pairwise_init_proj.1.weight")?),
            )
            .await?,
            transitions,
        })
    }
    pub(crate) fn packed_bytes(&self) -> usize {
        p::Norm::size()
            + p::Weight::size()
            + 2 * p::SingleWeight::size()
            + geometry::Boundaries::size()
            + geometry::Table::size()
            + HbmTensor::<f32, Chip, m![P, In]>::size()
            + HbmTensor::<bf16, Chip, m![C, In]>::size()
            + 2 * (HbmTensor::<f32, Chip, m![TP, TC]>::size()
                + 3 * HbmTensor::<bf16, Chip, m![TH, TC]>::size())
    }
    pub(crate) fn uploads(&self) -> usize {
        16
    }
    pub async fn forward_on(
        &self,
        device: &mut Device,
        single: &Single,
        pair: &PairState,
        coords: &Coordinates,
        features: &Features,
    ) -> Result<PairState> {
        ensure!(
            features.logical_n <= 256 && features.logical_atoms <= 16384,
            "affinity shape exceeds prepared bucket"
        );
        let left = launch(p::project_single, (&mut *device, single, &self.s1)).await?;
        let right = launch(p::project_single, (&mut *device, single, &self.s2)).await?;
        let pair = launch(
            p::initialize_pair,
            (
                &mut *device,
                pair,
                &features.pair_mask,
                &left,
                &right,
                &self.norm,
                &self.pair_weight,
            ),
        )
        .await?;
        let reps = launch(
            gm::gather_representatives,
            (&mut *device, coords, &features.indices, &features.present),
        )
        .await?;
        let reps = launch(gm::round_representatives, (&mut *device, &reps)).await?;
        let distances = launch(gm::token_distances, (&mut *device, &reps)).await?;
        let distances: HbmTensor<f32, Chip, m![ER]> = distances.relabel();
        let bins = launch(gm::distance_bins, (&mut *device, &distances, &self.bounds)).await?;
        let embedding = launch(gm::embed_bins, (&mut *device, &self.table, &bins)).await?;
        let embedding: HbmTensor<f32, Chip, m![I, J, Src]> = embedding.relabel();
        let pair_input: HbmTensor<f32, Chip, m![I, J, Src]> = pair.relabel();
        let mut conditioned = launch(
            g::initialize,
            (&mut *device, &pair_input, &embedding, &self.cn, &self.cw),
        )
        .await?;
        for transition in &self.transitions {
            let rows: HbmTensor<f32, Chip, m![TR, TC]> = conditioned.relabel();
            let updated = launch(
                t::forward_cached_amp,
                (
                    &mut *device,
                    &rows,
                    &transition.norm,
                    &transition.fc1,
                    &transition.fc2,
                    &transition.fc3,
                ),
            )
            .await?;
            conditioned = launch(g::round_widen, (&mut *device, &updated.relabel())).await?;
        }
        Ok(launch(
            p::add_conditioner,
            (&mut *device, &pair_input.relabel(), &conditioned),
        )
        .await?)
    }
}

/// Static featurization metadata; only the one-hot atom identity and binary selectors are prepared on the host.
pub struct FeatureSpec {
    pub representative_atoms: Vec<Option<usize>>,
    pub receptor: Vec<bool>,
    pub ligand: Vec<bool>,
    pub atoms: usize,
}
impl FeatureSpec {
    pub async fn prepare_on(&self, device: &mut Device) -> Result<Features> {
        let token_count = self.representative_atoms.len();
        ensure!(
            token_count > 0
                && token_count <= 256
                && self.atoms <= 16384
                && self.receptor.len() == token_count
                && self.ligand.len() == token_count,
            "affinity feature dimensions"
        );
        ensure!(
            self.representative_atoms
                .iter()
                .flatten()
                .all(|atom| *atom < self.atoms),
            "representative atom outside current sample"
        );
        let mut indices = vec![0i32; 256];
        let mut present = vec![0f32; 256];
        let mut rec = vec![0f32; 256];
        let mut lig = rec.clone();
        for token in 0..token_count {
            if let Some(atom) = self.representative_atoms[token] {
                indices[token] = (atom * 32) as i32;
                present[token] = 1.;
            }
            rec[token] = f32::from(self.receptor[token]);
            lig[token] = f32::from(self.ligand[token]);
        }
        use p as m;
        use gm::Tokens as RI;
        use m::{Partners as MJ, Tokens as MI};
        let indices = HostTensor::<i32, m![RI]>::from_vec(indices)
            .to_hbm(&mut device.pdma)
            .await?;
        let present = HostTensor::<f32, m![RI]>::from_vec(present)
            .to_hbm(&mut device.pdma)
            .await?;
        let rec = HostTensor::<f32, m![MI]>::from_vec(rec)
            .to_hbm(&mut device.pdma)
            .await?;
        let lig = HostTensor::<f32, m![MI]>::from_vec(lig)
            .to_hbm(&mut device.pdma)
            .await?;
        // The PairState stack/preparation includes the diagonal; the heads use their off-diagonal mask. Never
        // interchange.
        let ones = HostTensor::<f32, m![MI, MJ]>::from_vec(vec![1.; 256 * 256])
            .to_hbm(&mut device.pdma)
            .await?;
        let pair = launch(m::cross_pair_mask, (&mut *device, &rec, &lig, &ones)).await?;
        let mut off_diagonal = vec![1.; 256 * 256];
        for token in 0..256 {
            off_diagonal[token * 256 + token] = 0.;
        }
        let off_diagonal = HostTensor::<f32, m![MI, MJ]>::from_vec(off_diagonal)
            .to_hbm(&mut device.pdma)
            .await?;
        let pool_mask = launch(m::cross_pair_mask, (&mut *device, &rec, &lig, &off_diagonal)).await?;
        Ok(Features {
            pair_mask: pair.relabel(),
            pool_mask: pool_mask.relabel(),
            indices,
            present,
            logical_n: token_count,
            logical_atoms: self.atoms,
        })
    }
}
