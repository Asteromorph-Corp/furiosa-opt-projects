//! The template module ([`crate::model::template`]) in front of the trunk's MSA stage at 256 and 512 tokens: `z` plus the
//! template update goes to the MSA module, which keeps upstream's two outer residuals and their order. The affinity
//! checkpoint has no template module, and its stage passes `z` through.
use super::{Embedding, PairModules, TrunkBucket};
use crate::model::msa::{ModuleWeights, RequestFeatures};
use crate::model::template::{self, Template, TemplateBucket};
use crate::model::{
    features::FeatureBundle,
    pipeline as p,
    runtime::{LoadContext, PackSpec, ParameterCache, WeightSource},
    weights::WeightFormat,
};
use crate::host::pairformer::PairState;
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::{future::Future, pin::Pin};

const SLOT: &str = "template-native-parameter-source/v1";

const PREFIX: &str = "template_module.";

pub fn initialize(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
    Box::pin(async move {
        let names: Vec<_> = ctx
            .archive()
            .tensor_names()
            .into_iter()
            .filter(|x| x.starts_with(PREFIX))
            .map(str::to_owned)
            .collect();
        if ctx.archive().checkpoint_kind() == "aff" {
            ensure!(
                names.is_empty(),
                "the affinity checkpoint unexpectedly has templates"
            );
            return Ok(());
        }
        ensure!(!names.is_empty(), "template module weights missing");
        let spec = PackSpec {
            region: "template_module".into(),
            packing: "native-template-relative-keys-v1:exact-dtypes/bytes,no-neural-inputs".into(),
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

fn token_mask(features: &FeatureBundle) -> Result<Vec<f32>> {
    let tokens = crate::model::input_embedding::floats(features, "token_pad_mask")?;
    ensure!(
        tokens.len() == features.lengths.tokens && tokens.iter().all(|x| *x == 0. || *x == 1.),
        "template token mask"
    );
    Ok(tokens)
}

pub struct WithTemplate<B: TemplateBucket + TrunkBucket, M: PairModules<B>> {
    pub msa: M,
    template: Option<Template<B>>,
}

pub struct Request<B: TemplateBucket, R> {
    msa: R,
    template: Option<template::Request<B>>,
}

impl<B: TemplateBucket + TrunkBucket, M: PairModules<B>> WithTemplate<B, M> {
    pub async fn from_cache_on(device: &mut Device, cache: &ParameterCache, msa: M) -> Result<Self> {
        let template = match cache.get::<ModuleWeights>(SLOT) {
            Ok(weights) => Some(Template::load(device, weights).await?),
            Err(_) => None,
        };
        Ok(Self { msa, template })
    }
}

impl<B: TemplateBucket + TrunkBucket, M: PairModules<B>> PairModules<B> for WithTemplate<B, M> {
    type Request = Request<B, M::Request>;

    fn templates_supported(&self) -> bool {
        // The affinity checkpoint's template branch is disabled upstream as well.
        true
    }

    fn prepare<'a>(
        &'a mut self,
        device: &'a mut Device,
        features: &'a FeatureBundle,
    ) -> p::StageFuture<'a, Self::Request> {
        Box::pin(async move {
            let template = match &self.template {
                Some(_) => {
                    let tokens = token_mask(features)?;
                    let request = RequestFeatures::new(features);
                    Some(template::Request::prepare(device, &request, &tokens).await?)
                }
                None => None,
            };
            let msa = self.msa.prepare(device, features).await?;
            Ok(Request { msa, template })
        })
    }

    fn forward<'a>(
        &'a mut self,
        device: &'a mut Device,
        request: &'a Self::Request,
        z: PairState<B>,
        embedding: Embedding<B>,
    ) -> p::StageFuture<'a, (PairState<B>, PairState<B>, Embedding<B>)> {
        Box::pin(async move {
            let z = match (&mut self.template, &request.template) {
                (Some(module), Some(templates)) => {
                    let (update, z) = module.forward(device, templates, z).await?;
                    B::add_update(device, z, update).await?
                }
                (None, None) => z,
                _ => eyre::bail!("template module and request disagree"),
            };
            self.msa.forward(device, &request.msa, z, embedding).await
        })
    }
}
