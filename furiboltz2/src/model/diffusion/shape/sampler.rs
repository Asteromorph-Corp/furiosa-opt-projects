use super::{Chip, Hbm, relabel};
use crate::kernel::ops_atom::{AlignLanes, CovarianceFlat, Lanes, QuatCol, QuatOuterFlat, QuatRow, g16384, w8, w128};
use eyre::Result;
use fb_k_diffusion::sampler::{
    self, Channels as SamplerChannels, Coordinates, Placement, PrecisionKernels, Rotations, Samples, Schedule,
    Translations,
};
use fb_prim::nn::precision::{Faithful, Fast};
use furiosa_opt_std::prelude::*;

/// The sampler's coordinate kernels at one atom count, and the reverse rigid alignment there. Launches whose arithmetic
/// the score model's precision decides are each precision's ([`PrecisionKernels`], launched by `precision::Denoiser`).
#[allow(async_fn_in_trait)]
pub trait SamplerAtoms: Placement + PrecisionKernels<Fast> + PrecisionKernels<Faithful> + Sized + 'static {
    type AlignWeights: Hbm<Scalar = f32>;
    async fn initialize(
        device: &mut Device, noise: &Coordinates<Self>, schedule: &Schedule, first: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>>;
    async fn augment(
        device: &mut Device, coords: &Coordinates<Self>, weights: &Coordinates<Self>, rotations: &Rotations,
        translations: &Translations, step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>>;
    async fn euler_step(
        device: &mut Device, noisy: &Coordinates<Self>, denoised: &Coordinates<Self>, schedule: &Schedule,
        step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>>;
    async fn store_sample(
        device: &mut Device, coords: &Coordinates<Self>, samples: &mut Samples<Self>, block: &HbmScalar<usize>,
    ) -> Result<()>;
    async fn rigid_align(
        device: &mut Device, noisy: Coordinates<Self>, denoised: Coordinates<Self>, weights: &Self::AlignWeights,
        tables: &AlignTables,
    ) -> Result<(Coordinates<Self>, Coordinates<Self>)>;
}

/// The alignment's constant tables (`tables::rigid_align_tables`), the same at every atom count.
pub struct AlignTables {
    pub n_map: HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>,
    pub r_map: HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, Lanes]>,
    pub half_ident: HbmTensor<f32, Chip, m![QuatRow, QuatCol]>,
    pub ident: HbmTensor<f32, Chip, m![QuatOuterFlat]>,
}

impl SamplerAtoms for sampler::atoms256::Atoms {
    type AlignWeights = w8::Coordinates;
    async fn initialize(
        device: &mut Device, noise: &Coordinates<Self>, schedule: &Schedule, first: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms256::initialize, (device, noise, schedule, first)).await?)
    }
    async fn augment(
        device: &mut Device, coords: &Coordinates<Self>, weights: &Coordinates<Self>, rotations: &Rotations,
        translations: &Translations, step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms256::augment, (device, coords, weights, rotations, translations, step)).await?)
    }
    async fn euler_step(
        device: &mut Device, noisy: &Coordinates<Self>, denoised: &Coordinates<Self>, schedule: &Schedule,
        step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms256::euler_step, (device, noisy, denoised, schedule, step)).await?)
    }
    async fn store_sample(
        device: &mut Device, coords: &Coordinates<Self>, samples: &mut Samples<Self>, block: &HbmScalar<usize>,
    ) -> Result<()> {
        Ok(launch(sampler::atoms256::store_sample, (device, coords, samples, block)).await?)
    }
    async fn rigid_align(
        device: &mut Device, noisy: Coordinates<Self>, denoised: Coordinates<Self>, weights: &w8::Coordinates,
        tables: &AlignTables,
    ) -> Result<(Coordinates<Self>, Coordinates<Self>)> {
        let (noisy, denoised): (w8::Coordinates, w8::Coordinates) = unsafe { (relabel(noisy), relabel(denoised)) };
        let aligned = launch(
            w8::rigid_align,
            (device, &noisy, &denoised, weights, &tables.n_map, &tables.r_map, &tables.half_ident, &tables.ident),
        )
        .await?;
        Ok(unsafe { (relabel(aligned), relabel(denoised)) })
    }
}

impl SamplerAtoms for sampler::atoms4096::Atoms {
    type AlignWeights = w128::Coordinates;
    async fn initialize(
        device: &mut Device, noise: &Coordinates<Self>, schedule: &Schedule, first: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms4096::initialize, (device, noise, schedule, first)).await?)
    }
    async fn augment(
        device: &mut Device, coords: &Coordinates<Self>, weights: &Coordinates<Self>, rotations: &Rotations,
        translations: &Translations, step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms4096::augment, (device, coords, weights, rotations, translations, step)).await?)
    }
    async fn euler_step(
        device: &mut Device, noisy: &Coordinates<Self>, denoised: &Coordinates<Self>, schedule: &Schedule,
        step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms4096::euler_step, (device, noisy, denoised, schedule, step)).await?)
    }
    async fn store_sample(
        device: &mut Device, coords: &Coordinates<Self>, samples: &mut Samples<Self>, block: &HbmScalar<usize>,
    ) -> Result<()> {
        Ok(launch(sampler::atoms4096::store_sample, (device, coords, samples, block)).await?)
    }
    async fn rigid_align(
        device: &mut Device, noisy: Coordinates<Self>, denoised: Coordinates<Self>, weights: &w128::Coordinates,
        tables: &AlignTables,
    ) -> Result<(Coordinates<Self>, Coordinates<Self>)> {
        let (noisy, denoised): (w128::Coordinates, w128::Coordinates) = unsafe { (relabel(noisy), relabel(denoised)) };
        let aligned = launch(
            w128::rigid_align,
            (device, &noisy, &denoised, weights, &tables.n_map, &tables.r_map, &tables.half_ident, &tables.ident),
        )
        .await?;
        Ok(unsafe { (relabel(aligned), relabel(denoised)) })
    }
}

impl SamplerAtoms for sampler::atoms16384::Atoms {
    type AlignWeights = g16384::Coordinates;
    async fn initialize(
        device: &mut Device, noise: &Coordinates<Self>, schedule: &Schedule, first: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms16384::initialize, (device, noise, schedule, first)).await?)
    }
    async fn augment(
        device: &mut Device, coords: &Coordinates<Self>, weights: &Coordinates<Self>, rotations: &Rotations,
        translations: &Translations, step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms16384::augment, (device, coords, weights, rotations, translations, step)).await?)
    }
    async fn euler_step(
        device: &mut Device, noisy: &Coordinates<Self>, denoised: &Coordinates<Self>, schedule: &Schedule,
        step: &HbmScalar<usize>,
    ) -> Result<Coordinates<Self>> {
        Ok(launch(sampler::atoms16384::euler_step, (device, noisy, denoised, schedule, step)).await?)
    }
    async fn store_sample(
        device: &mut Device, coords: &Coordinates<Self>, samples: &mut Samples<Self>, block: &HbmScalar<usize>,
    ) -> Result<()> {
        Ok(launch(sampler::atoms16384::store_sample, (device, coords, samples, block)).await?)
    }
    async fn rigid_align(
        device: &mut Device, noisy: Coordinates<Self>, denoised: Coordinates<Self>, weights: &g16384::Coordinates,
        tables: &AlignTables,
    ) -> Result<(Coordinates<Self>, Coordinates<Self>)> {
        let (noisy, denoised): (g16384::Coordinates, g16384::Coordinates) =
            unsafe { (relabel(noisy), relabel(denoised)) };
        let aligned = launch(
            g16384::rigid_align,
            (device, &noisy, &denoised, weights, &tables.n_map, &tables.r_map, &tables.half_ident, &tables.ident),
        )
        .await?;
        Ok(unsafe { (relabel(aligned), relabel(denoised)) })
    }
}

pub type SamplerRows<D, A> = HbmTensor<D, Chip, m![A, SamplerChannels]>;
