//! The MSA module ([`crate::model::msa`]) as the trunk's [`PairModules`] at each token bucket: 128 and 256 tokens load
//! both MSA depths and pick one per request ([`Depths`]); 512 tokens has one shape ([`OneDepth`]).
use super::{Embedding, PairModules};
use crate::model::msa::{
    ModuleWeights, Msa, Request, RequestFeatures, Shape,
    shapes::{
        Tokens128Msa128, Tokens128Msa8192, Tokens256Msa128, Tokens256Msa8192, Tokens512Msa128,
    },
};
use crate::model::{
    features::FeatureBundle,
    pipeline as p,
    runtime::{LoadContext, PackSpec, ParameterCache, WeightSource},
    weights::WeightFormat,
};
use crate::host::pairformer::PairState;
use crate::host::values::HbmValues;
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::{future::Future, pin::Pin};

const SLOT: &str = "msa-native-parameter-source/v1";

const PREFIX: &str = "msa_module.";

const SHALLOW_DEPTH: usize = 128;

pub fn initialize(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
    Box::pin(async move {
        let names: Vec<_> = ctx
            .archive()
            .tensor_names()
            .into_iter()
            .filter(|x| x.starts_with(PREFIX))
            .map(str::to_owned)
            .collect();
        ensure!(!names.is_empty(), "MSA module weights missing");
        let spec = PackSpec {
            region: "msa_module".into(),
            packing: "native-msa-relative-keys-v1:exact-dtypes/bytes,no-neural-inputs".into(),
            sources: names
                .iter()
                .map(|x| WeightSource::new(x, WeightFormat::Native))
                .collect(),
        };
        ctx.stage_asset(SLOT, spec, |archive| {
            ModuleWeights::from_archive(archive, PREFIX)
        })
    })
}

async fn load<S: Shape>(device: &mut Device, cache: &ParameterCache) -> Result<Msa<S>> {
    Msa::load(device, cache.get::<ModuleWeights>(SLOT)?).await
}

async fn forward<S: Shape>(
    msa: &mut Msa<S>,
    device: &mut Device,
    request: &Request<S>,
    z: PairState<S::Bucket>,
    embedding: &Embedding<S::Bucket>,
) -> Result<(PairState<S::Bucket>, PairState<S::Bucket>)> {
    let z = S::from_stack(z);
    let single = embedding.view_as::<S::Single>();
    let output = msa.forward(device, request, &z, single).await?;
    Ok((S::into_stack(output), S::into_stack(z)))
}

pub type Selected128 = Depths<Tokens128Msa128, Tokens128Msa8192>;

pub type Selected256 = Depths<Tokens256Msa128, Tokens256Msa8192>;

pub type Selected512 = OneDepth<Tokens512Msa128>;

pub struct Depths<Shallow: Shape, Deep: Shape> {
    shallow: Msa<Shallow>,
    deep: Msa<Deep>,
}

pub enum Depth<Shallow: Shape, Deep: Shape> {
    Shallow(Request<Shallow>),
    Deep(Request<Deep>),
}

impl<Shallow: Shape, Deep: Shape<Bucket = Shallow::Bucket>> Depths<Shallow, Deep> {
    pub async fn from_cache_on(device: &mut Device, cache: &ParameterCache) -> Result<Self> {
        Ok(Self {
            shallow: load(device, cache).await?,
            deep: load(device, cache).await?,
        })
    }
}

impl<Shallow: Shape, Deep: Shape<Bucket = Shallow::Bucket>> PairModules<Shallow::Bucket>
    for Depths<Shallow, Deep>
{
    type Request = Depth<Shallow, Deep>;

    fn prepare<'a>(
        &'a mut self,
        device: &'a mut Device,
        features: &'a FeatureBundle,
    ) -> p::StageFuture<'a, Self::Request> {
        Box::pin(async move {
            let request = RequestFeatures::new(features);
            Ok(if features.lengths.msa_depth <= SHALLOW_DEPTH {
                Depth::Shallow(Request::prepare(device, &request).await?)
            } else {
                Depth::Deep(Request::prepare(device, &request).await?)
            })
        })
    }

    fn forward<'a>(
        &'a mut self,
        device: &'a mut Device,
        request: &'a Self::Request,
        z: PairState<Shallow::Bucket>,
        embedding: Embedding<Shallow::Bucket>,
    ) -> p::StageFuture<
        'a,
        (
            PairState<Shallow::Bucket>,
            PairState<Shallow::Bucket>,
            Embedding<Shallow::Bucket>,
        ),
    > {
        Box::pin(async move {
            let (output, z) = match request {
                Depth::Shallow(request) => {
                    forward(&mut self.shallow, device, request, z, &embedding).await?
                }
                Depth::Deep(request) => forward(&mut self.deep, device, request, z, &embedding).await?,
            };
            Ok((output, z, embedding))
        })
    }
}

pub struct OneDepth<S: Shape> {
    msa: Msa<S>,
}

impl<S: Shape> OneDepth<S> {
    pub async fn from_cache_on(device: &mut Device, cache: &ParameterCache) -> Result<Self> {
        Ok(Self {
            msa: load(device, cache).await?,
        })
    }
}

impl<S: Shape> PairModules<S::Bucket> for OneDepth<S> {
    type Request = Request<S>;

    fn prepare<'a>(
        &'a mut self,
        device: &'a mut Device,
        features: &'a FeatureBundle,
    ) -> p::StageFuture<'a, Self::Request> {
        Box::pin(async move { Request::prepare(device, &RequestFeatures::new(features)).await })
    }

    fn forward<'a>(
        &'a mut self,
        device: &'a mut Device,
        request: &'a Self::Request,
        z: PairState<S::Bucket>,
        embedding: Embedding<S::Bucket>,
    ) -> p::StageFuture<'a, (PairState<S::Bucket>, PairState<S::Bucket>, Embedding<S::Bucket>)>
    {
        Box::pin(async move {
            let (output, z) = forward(&mut self.msa, device, request, z, &embedding).await?;
            Ok((output, z, embedding))
        })
    }
}
