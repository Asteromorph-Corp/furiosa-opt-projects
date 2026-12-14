//! Boltz-2's diffusion module and its sampler on the device (`DiffusionModule` and `AtomDiffusion` in
//! `boltz/model/modules/diffusionv2.py`), at every token bucket. What differs between sizes is in [`shape`].
pub mod atoms;
mod chunks;
pub mod conditioning;
pub mod precision;
pub mod sampler;
pub mod scratch;
pub mod shape;
pub mod stage;
pub mod tables;
pub mod tiled;
pub mod tiled_sampler;
pub mod weights;

pub use chunks::Chunked;
pub use conditioning::{TokenConditioning, WindowConditioning};
pub use sampler::{Denoised, DeviceSchedule, StepHook, Tape, Unguided};
pub use shape::{AtomWindows, SamplerAtoms, TokenBucket, WindowTokens, Windows8, Windows128};
pub use weights::{FaithfulWeights, PairConditioner, Weights};

use crate::api::DenoiserPrecision;
use crate::model::atom::{AtomFeatures, TokenFeatures};
use crate::model::runtime::{CacheStats, Initializer, LoadContext, PackSpec};
use atoms::AtomPath;
use precision::Denoiser;
use eyre::Result;
use fb_k_diffusion::sampler::{Coordinates, Samples};
use fb_prim::shape::SingleState;
use shape::upload;
use furiosa_opt_std::prelude::*;
use scratch::Relabel;
use shape::{ConditionedPair, PairBias, Single};
use std::{future::Future, pin::Pin};

pub struct TrunkOutputs<B: TokenBucket> {
    pub s_trunk: SingleState<B>,
    pub s_inputs: SingleState<B>,
    pub pair: ConditionedPair<B>,
}

pub struct Conditioning<B: TokenBucket, P: AtomPath<B>, D: Denoiser<B>> {
    pub tokens: TokenConditioning<B>,
    pub atoms: P::Conditioning<D>,
    pub mean_weights: Coordinates<P::Atoms>,
    pub align_weights: <P::Atoms as SamplerAtoms>::AlignWeights,
    pub a_up: usize,
}

pub struct Diffusion<'a, B: TokenBucket> {
    pub weights: &'a Weights<B>,
}

impl<B: TokenBucket> Diffusion<'_, B> {
    pub fn initialize(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
        Box::pin(async move {
            let sources = weights::sources(ctx.archive());
            let spec = PackSpec { region: "structure_module".into(), packing: B::PACKING.into(), sources };
            ctx.stage_group(B::SLOT, spec, |device, archive| {
                Box::pin(async move {
                    let stats = CacheStats { uploads: B::UPLOADS, packed_bytes: weights::source_bytes(archive) };
                    Ok((Weights::<B>::load(device, archive).await?, stats))
                })
            })
            .await
        })
    }

    pub fn initialize_faithful(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
        Box::pin(async move {
            let spec = PackSpec {
                region: "structure_module".into(),
                packing: FaithfulWeights::<B>::PACKING.into(),
                sources: FaithfulWeights::<B>::sources(ctx.archive()),
            };
            ctx.stage_group(&FaithfulWeights::<B>::slot(), spec, |device, archive| {
                Box::pin(async move {
                    let stats =
                        CacheStats { uploads: FaithfulWeights::<B>::UPLOADS, packed_bytes: FaithfulWeights::<B>::bytes() };
                    Ok((FaithfulWeights::<B>::load(device, archive).await?, stats))
                })
            })
            .await
        })
    }

    pub fn with_precision(mut initializers: Vec<Initializer>, precision: DenoiserPrecision) -> Vec<Initializer> {
        if precision == DenoiserPrecision::Faithful {
            initializers.push(Self::initialize_faithful);
        }
        initializers
    }

    pub fn fits<P: AtomPath<B>>(a_up: usize, tokens: usize) -> bool {
        P::fits(a_up) && tokens <= <B::Tok as AxisName>::SIZE
    }

    pub async fn condition<P: AtomPath<B>, D: Denoiser<B>>(
        &self, device: &mut Device, own: &D::Weights, atoms: &AtomFeatures, tokens: &TokenFeatures,
        trunk: TrunkOutputs<B>, pair_bias: PairBias<B>,
    ) -> Result<(Conditioning<B, P, D>, TrunkOutputs<B>)> {
        let a_up = atoms.a_up;
        eyre::ensure!(
            Self::fits::<P>(a_up, tokens.n) && a_up.is_multiple_of(32),
            "diffusion capacity: atoms {a_up}, tokens {} ≤ {}",
            tokens.n,
            <B::Tok as AxisName>::SIZE
        );
        let (s_trunk, s_inputs): (Single<B>, Single<B>) =
            unsafe { (trunk.s_trunk.relabel(), trunk.s_inputs.relabel()) };
        let token_conditioning = TokenConditioning::new(device, &s_trunk, &s_inputs, tokens.n, pair_bias).await?;
        let (atom_conditioning, pair, s_trunk) =
            P::condition::<D>(device, &self.weights.atoms, own, atoms, tokens, trunk.pair, s_trunk).await?;
        let (mean, align) = tables::atom_weights(&atoms.mask, a_up, <P::Atoms as AxisName>::SIZE);
        let conditioning = Conditioning {
            tokens: token_conditioning,
            atoms: atom_conditioning,
            mean_weights: upload(device, mean).await?,
            align_weights: upload(device, align).await?,
            a_up,
        };
        let trunk =
            TrunkOutputs { s_trunk: unsafe { s_trunk.relabel() }, s_inputs: unsafe { s_inputs.relabel() }, pair };
        Ok((conditioning, trunk))
    }

    pub async fn sample<P: AtomPath<B>, D: Denoiser<B>>(
        &self, device: &mut Device, own: &D::Weights, conditioning: &Conditioning<B, P, D>,
        schedule: &DeviceSchedule<B, D>, tapes: &[Tape], slots: &[usize], hook: &mut impl StepHook<P::Atoms>,
        out: &mut Samples<P::Atoms>,
    ) -> Result<u64> {
        sampler::sample(device, self.weights, own, conditioning, schedule, tapes, slots, hook, out).await
    }
}

pub fn initialize_pair_conditioning<B: TokenBucket>(
    ctx: &mut LoadContext,
) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
    Box::pin(async move {
        let spec = PackSpec {
            region: weights::CONDITIONING.into(),
            packing: pair_packing::<B>(),
            sources: PairConditioner::sources(),
        };
        ctx.stage_group(&pair_slot::<B>(), spec, |device, archive| {
            Box::pin(async move {
                let stats = CacheStats { uploads: PairConditioner::UPLOADS, packed_bytes: PairConditioner::bytes() };
                Ok((PairConditioner::load(device, archive).await?, stats))
            })
        })
        .await
    })
}

pub fn pair_slot<B: TokenBucket>() -> String {
    format!("diffusion-conditioning/v1/{}", B::BUCKET)
}

fn pair_packing<B: TokenBucket>() -> String {
    format!("pair-conditioning-v1/{}/norm-f32,ce-bf16,hidden256-zero512,bias24-head-row32-key", B::BUCKET)
}

pub struct PairConditioned<B: TokenBucket> {
    pub pair: ConditionedPair<B>,
    pub token_bias: PairBias<B>,
}

pub async fn condition_pair<B: TokenBucket>(
    device: &mut Device, cache: &crate::model::runtime::ParameterCache, z: shape::PairInput<'_, f32, B>,
    relative: shape::PairInput<'_, bf16, B>,
) -> Result<PairConditioned<B>> {
    let weights = cache.get::<PairConditioner>(&pair_slot::<B>())?;
    let (pair, token_bias) = weights.condition::<B>(device, z, relative).await?;
    Ok(PairConditioned { pair, token_bias })
}
