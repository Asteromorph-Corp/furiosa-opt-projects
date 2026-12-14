//! The confidence module of one checkpoint at bucket `B` (`boltz/model/modules/confidencev2.py`,
//! `ConfidenceModule.forward`): conditioning, Pairformer stack, heads and scores, run on each diffusion sample.
use super::bucket::{ConfidenceBucket, PairAxis};
use super::conditioning::{self, Conditioned};
use super::frames::{Diagnostics, PredictedFrames};
use super::heads::{self, Logits, Maps};
use super::request::Request;
use super::scores::{self, Scores};
use super::weights::{self, ConfidenceWeights};
use crate::api::FeatureBundle;
use crate::host::pairformer::PairformerStack;
use crate::host::values::{HbmValues, Lent};
use crate::kernel::ops_trunk::PairChannels;
use crate::model::diffusion::stage::Samples;
use crate::model::input_embedding::EmbeddedState;
use crate::model::pipeline as p;
use crate::model::runtime::{LoadContext, ParameterCache};
use crate::model::trunk::{Embedding, Rows, SingleRows, TrunkState, pipeline::TrunkStorage};
use eyre::{Result, ensure, eyre};
use fb_k_confidence::heads::{BinLogits, Bins};
use fb_k_confidence::samples;
use furiosa_opt_std::prelude::*;
use std::cell::Ref;
use std::{future::Future, ops::Deref, pin::Pin};

const LAYERS: (&str, usize) = ("confidence_module.pairformer_stack.layers", 8);

pub struct ConfidenceOutput<B: ConfidenceBucket> {
    pub raw: Logits<B>,
    pub metrics: Maps<B>,
    pub globals: Scores,
}

pub struct Confidences<B: ConfidenceBucket> {
    pub outputs: Vec<ConfidenceOutput<B>>,
    pub iptm: samples::CandidateScores,
    pub ranking: samples::Scores,
    ids: Vec<u64>,
}

impl<B: ConfidenceBucket> Confidences<B> {
    pub fn sample_ids(&self) -> &[u64] {
        &self.ids
    }
}

pub enum Input<'a, T> {
    Borrowed(Ref<'a, T>),
    Lent(Lent<'a, T>),
    Owned(T),
}

impl<T> Deref for Input<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Borrowed(value) => value,
            Self::Lent(value) => value,
            Self::Owned(value) => value,
        }
    }
}

pub enum Distogram<'a, B: ConfidenceBucket> {
    Trunk(&'a B::Distogram),
    Owned(BinLogits<bf16, PairAxis<B>>),
}

pub struct TrunkInputs<'a, B: ConfidenceBucket> {
    pub s_inputs: Input<'a, Embedding<B>>,
    pub s: Input<'a, SingleRows<B>>,
    pub z: Input<'a, Rows<B::Pairs, PairChannels>>,
    pub distogram: Distogram<'a, B>,
}

type PairBins<P> = m![P, Bins];

impl<'a, B: ConfidenceBucket> TrunkInputs<'a, B> {
    fn borrow(embedded: &'a EmbeddedState, trunk: &'a TrunkState<B>) -> Result<Self> {
        let missing = || eyre!("confidence input owner missing/checked out");
        let s = Ref::filter_map(trunk.s.try_borrow()?, Option::as_ref).map_err(|_| missing())?;
        let z = Ref::filter_map(trunk.z.try_borrow()?, Option::as_ref).map_err(|_| missing())?;
        let s_inputs = Lent::new(B::take_embedding(embedded)?, move |value| {
            B::return_embedding(embedded, value)
        });
        Ok(Self {
            s_inputs: Input::Lent(s_inputs),
            s: Input::Borrowed(s),
            z: Input::Borrowed(z),
            distogram: Distogram::Trunk(&trunk.distogram),
        })
    }

    pub fn distogram(&self) -> HbmTensorView<'_, bf16, m![1], PairBins<PairAxis<B>>> {
        match &self.distogram {
            Distogram::Trunk(logits) => logits.view_as(),
            Distogram::Owned(logits) => logits.view(),
        }
    }
}

pub struct Confidence<B: ConfidenceBucket> {
    stack: PairformerStack<B>,
    checkpoint: String,
    diagnostics: Diagnostics,
}

impl<B: ConfidenceBucket> Confidence<B> {
    pub fn initialize(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
        Box::pin(async move {
            weights::register(ctx, B::TOKENS).await?;
            PairformerStack::<B>::register(ctx, LAYERS.0, LAYERS.1).await
        })
    }

    pub async fn from_cache_on(device: &mut Device, cache: &ParameterCache) -> Result<Self> {
        let before = cache.stats();
        ConfidenceWeights::from_cache(cache)?;
        let stack = PairformerStack::from_cache(device, cache, LAYERS.0, LAYERS.1).await?;
        ensure!(
            cache.stats() == before,
            "confidence construction changed the parameter cache"
        );
        Ok(Self {
            stack,
            checkpoint: cache.checkpoint_sha256().into(),
            diagnostics: Diagnostics::default(),
        })
    }

    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics.clone()
    }

    pub fn set_diagnostics(&mut self, diagnostics: Diagnostics) {
        self.diagnostics = diagnostics;
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        cache: &ParameterCache,
        features: &FeatureBundle,
        embedded: &EmbeddedState,
        trunk: &TrunkStorage,
        sampled: &Samples,
    ) -> Result<Confidences<B>> {
        let tokens = B::TOKENS;
        if features.lengths.tokens > tokens || !B::accepts(trunk) {
            return Err(p::NotYetOnDevice::new(
                p::StageId::Confidence,
                format!("complete confidence maps/conditioning currently require logical N<={tokens}; physical{tokens} supported"),
            )
            .into());
        }
        let count = sampled.sample_ids().len();
        ensure!(
            features.lengths.tokens == trunk.n() && (1..=16).contains(&count),
            "confidence sample/token handoff mismatch"
        );
        ensure!(sampled.atoms == features.lengths.physical_atoms, "confidence original atom extent mismatch");
        ensure!(
            self.checkpoint == cache.checkpoint_sha256(),
            "confidence stage belongs to a different checkpoint"
        );
        let before = cache.stats();
        self.diagnostics.begin(cache.checkpoint_sha256())?;
        let trunk = match B::cropped(device, embedded, trunk).await? {
            Some(cropped) => cropped,
            None => {
                let state = B::trunk(trunk).ok_or_else(|| eyre!("confidence trunk bucket mismatch"))?;
                TrunkInputs::borrow(embedded, state)?
            }
        };
        let (n, atoms, ids) = (features.lengths.tokens, features.lengths.physical_atoms, sampled.sample_ids());
        let request = Request::<B>::upload(device, features, n, atoms, ids.len()).await?;
        let weights = ConfidenceWeights::from_cache(cache)?;
        let mut packed = request.packed;
        let mut outputs = Vec::with_capacity(ids.len());
        for ((index, slot), &id) in request.samples.iter().zip(ids) {
            let coordinates = launch(
                samples::sample_coordinates,
                (&mut *device, &sampled.coordinates, index, &request.atom_ramp),
            )
            .await?;
            let frames = request.frames.forward(device, &coordinates, &self.diagnostics, id).await?;
            let (offsets, present) = &request.representatives;
            let representatives = B::gather_representatives(device, &coordinates, offsets, present).await?;
            let Conditioned { s, z, distances } =
                conditioning::condition(device, &weights, &trunk, &request.conditioning, &representatives).await?;
            let (s, z) = self.stack.forward(device, cache, s, z, &request.masks).await?;
            let logits = heads::logits(device, &weights.heads, s, z, &request.chains).await?;
            let tm_weights = &request.scores.tm_weights;
            let maps = heads::expectations(device, &weights.heads, &logits, trunk.distogram(), tm_weights).await?;
            let valid = B::frame_validity(device, &coordinates, &frames, &request.scores.token_pad).await?;
            let (maps, scores) = scores::scores(device, &request.scores, maps, &distances, &valid).await?;
            packed = packed
                .insert(device, slot, &scores.complex_plddt, &scores.tm.ptm, &scores.tm.iptm)
                .await?;
            outputs.push(ConfidenceOutput {
                raw: logits,
                metrics: maps,
                globals: scores,
            });
        }
        let ranking = scores::ranking(device, &packed.plddt, &packed.ptm, &packed.iptm, &request.sample_mask).await?;
        let iptm = launch(samples::candidate_scores, (&mut *device, &packed.iptm)).await?;
        ensure!(
            cache.stats() == before,
            "confidence forward changed parameter cache"
        );
        ensure!(outputs.len() == ids.len(), "confidence/sample extent mismatch");
        Ok(Confidences { outputs, iptm, ranking, ids: ids.to_vec() })
    }
}
