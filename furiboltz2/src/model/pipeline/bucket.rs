//! The pipeline's token buckets: for each padded token count, what every block runs in it.
use crate::api::DenoiserPrecision;
use crate::host::pairformer::{Tokens128, Tokens256, Tokens512};
use crate::model::{
    confidence::{Confidence, ConfidenceBucket},
    diffusion::{self, Diffusion},
    input_embedding::{self as embedder, Placement},
    runtime::{Initializer, ParameterCache},
    trunk::{self, PairModules},
};
use eyre::Result;
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

#[allow(async_fn_in_trait)]
pub trait Bucket: ConfidenceBucket {
    type Modules: PairModules<Self> + Send;
    const EMBEDDING: Placement;
    const CHECKS_FRAMES: bool;
    const AFFINITY: bool;
    type DiffusionTokens: diffusion::shape::TokenBucket;

    fn initializers() -> Vec<Initializer>;

    fn initializers_at(precision: DenoiserPrecision) -> Vec<Initializer> {
        Diffusion::<Self::DiffusionTokens>::with_precision(Self::initializers(), precision)
    }

    async fn modules(device: &mut Device, cache: &ParameterCache) -> Result<Self::Modules>;
}

impl Bucket for Tokens128 {
    type Modules = trunk::msa::Selected128;
    const EMBEDDING: Placement = Placement::Fitting;
    const CHECKS_FRAMES: bool = false;
    const AFFINITY: bool = false;
    type DiffusionTokens = tokens128::Tokens;

    fn initializers() -> Vec<Initializer> {
        vec![
            embedder::initialize::<embedder::Atoms256Tokens128>,
            embedder::initialize::<embedder::Atoms4096Tokens128>,
            trunk::initialize::<Self>,
            trunk::msa::initialize,
            diffusion::initialize_pair_conditioning::<tokens128::Tokens>,
            Confidence::<Self>::initialize,
            Diffusion::<tokens128::Tokens>::initialize,
        ]
    }

    async fn modules(device: &mut Device, cache: &ParameterCache) -> Result<Self::Modules> {
        trunk::msa::Selected128::from_cache_on(device, cache).await
    }
}

impl Bucket for Tokens256 {
    type Modules = trunk::template::WithTemplate<Self, trunk::msa::Selected256>;
    const EMBEDDING: Placement = Placement::Tokens256;
    const CHECKS_FRAMES: bool = true;
    const AFFINITY: bool = true;
    type DiffusionTokens = tokens256::Tokens;

    fn initializers() -> Vec<Initializer> {
        vec![
            embedder::initialize::<embedder::Atoms4096Tokens256>,
            trunk::initialize::<Self>,
            trunk::msa::initialize,
            trunk::template::initialize,
            diffusion::initialize_pair_conditioning::<tokens256::Tokens>,
            Confidence::<Self>::initialize,
            Diffusion::<tokens256::Tokens>::initialize,
        ]
    }

    async fn modules(device: &mut Device, cache: &ParameterCache) -> Result<Self::Modules> {
        let msa = trunk::msa::Selected256::from_cache_on(device, cache).await?;
        trunk::template::WithTemplate::from_cache_on(device, cache, msa).await
    }
}

impl Bucket for Tokens512 {
    type Modules = trunk::template::WithTemplate<Self, trunk::msa::Selected512>;
    const EMBEDDING: Placement = Placement::Tokens512;
    const CHECKS_FRAMES: bool = true;
    const AFFINITY: bool = false;
    type DiffusionTokens = tokens512::Tokens;

    fn initializers() -> Vec<Initializer> {
        vec![
            embedder::initialize::<embedder::Atoms4096Tokens512>,
            trunk::initialize::<Self>,
            trunk::msa::initialize,
            trunk::template::initialize,
            diffusion::initialize_pair_conditioning::<tokens512::Tokens>,
            Confidence::<Self>::initialize,
            Diffusion::<tokens512::Tokens>::initialize,
        ]
    }

    async fn modules(device: &mut Device, cache: &ParameterCache) -> Result<Self::Modules> {
        let msa = trunk::msa::Selected512::from_cache_on(device, cache).await?;
        trunk::template::WithTemplate::from_cache_on(device, cache, msa).await
    }
}
