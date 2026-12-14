//! The affinity module at 256 tokens (`boltz/model/modules/affinity.py`, `AffinityModule.forward`): per head a
//! preparation, a pair-only Pairformer stack, pooling and an MLP, then the ensemble of the two heads.
use crate::host::pairformer::{ArchiveLayer, Bucket, Masks, PairStack, Tokens256};
use crate::host::values::HbmValues;
use crate::model::affinity::preparation256::{self as prep, FeatureSpec, Features, Preparation256};
use crate::model::affinity::{EnsembleFactors, EnsembleOutput, HeadOutput, Heads512};
use crate::model::weights::WeightArchive;
use eyre::{Result, ensure};
use fb_k_affinity::preparation as p;
use furiosa_opt_std::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// The uploads of one pair layer's parameters at 256 tokens (`Tokens256::load_pair`).
const PAIR_LAYER_UPLOADS: usize = 2 * 7 + 2 * 5 + 4;

pub const HEAD_LAYERS: [usize; 2] = [8, 4];

pub struct PreparedFeatures256 {
    pub geometry: Features,
    pub masks: Masks<Tokens256>,
    pub factors: EnsembleFactors,
}

impl PreparedFeatures256 {
    pub async fn prepare_request_on(
        d: &mut Device,
        spec: &FeatureSpec,
        molecular_weight: f64,
        correction: bool,
    ) -> Result<Self> {
        let geometry = spec.prepare_on(d).await?;
        let pair = launch(p::copy_mask, (&mut *d, &geometry.pair_mask)).await?;
        let masks = Masks::<Tokens256>::from_pair_mask(d, pair.relabel(), geometry.logical_n).await?;
        let factors = EnsembleFactors::new_on(d, molecular_weight, correction).await?;
        Ok(Self {
            geometry,
            masks,
            factors,
        })
    }
}

pub(crate) struct HeadParameters {
    pub(crate) preparation: Arc<Preparation256>,
    pub(crate) layers: Vec<Arc<<Tokens256 as Bucket>::PairParameters>>,
    pub(crate) head: Arc<Heads512>,
}

impl HeadParameters {
    /// Uploads the head under `prefix` with `layers` pair layers, in the checkpoint's order.
    pub(crate) async fn load(
        device: &mut Device,
        archive: &WeightArchive,
        prefix: &str,
        layers: usize,
    ) -> Result<Self> {
        let source = ArchiveLayer { archive, prefix };
        let preparation = Arc::new(Preparation256::load_source_on(device, &source).await?);
        let mut pair_layers = Vec::with_capacity(layers);
        for index in 0..layers {
            let prefix = format!("{prefix}.pairformer_stack.layers.{index}");
            let layer = ArchiveLayer {
                archive,
                prefix: &prefix,
            };
            pair_layers.push(Arc::new(Tokens256::load_pair(device, &layer).await?));
        }
        let head = Arc::new(Heads512::from_source_prefixed_on(device, &source, "affinity_heads.").await?);
        Ok(Self {
            preparation,
            layers: pair_layers,
            head,
        })
    }

    pub(crate) fn stats(&self) -> (usize, usize) {
        let layer_bytes: usize = self.layers.iter().map(|layer| Tokens256::pair_packed_bytes(layer)).sum();
        (
            self.preparation.uploads() + self.head.uploads() + PAIR_LAYER_UPLOADS * self.layers.len(),
            self.preparation.packed_bytes() + self.head.packed_bytes() + layer_bytes,
        )
    }
}

struct Head256 {
    preparation: Arc<Preparation256>,
    layers: Range<usize>,
    head: Arc<Heads512>,
}

impl Head256 {
    async fn forward_on(
        &self,
        d: &mut Device,
        input: &Inputs256<'_>,
        features: &PreparedFeatures256,
        stack: &mut PairStack<Tokens256>,
    ) -> Result<HeadOutput> {
        let z = self
            .preparation
            .forward_on(d, input.single, input.pair, input.coordinates, &features.geometry)
            .await?;
        let mut z = HbmValues::relabeled(z);
        for index in self.layers.clone() {
            z = stack.forward_layer(d, index, z, &features.masks).await?;
        }
        self.head
            .forward_on(d, &z.relabel(), &features.geometry.pool_mask)
            .await
    }
}

/// `single` is the *affinity=True* input embedding (profile_affinity and deletion_mean_affinity), not the trunk
/// single. Coordinates are the affinity sample with the best ipTM, packed FP32 [16384,8].
pub struct Inputs256<'a> {
    pub single: &'a prep::Single,
    pub pair: &'a prep::PairState,
    pub coordinates: &'a prep::Coordinates,
    pub checkpoint_sha256: &'a str,
}

pub struct Output256 {
    pub head1: HeadOutput,
    pub head2: HeadOutput,
    pub ensemble: EnsembleOutput,
}

pub struct Affinity256 {
    checkpoint_sha256: String,
    heads: [Head256; 2],
    layers: Vec<Arc<<Tokens256 as Bucket>::PairParameters>>,
}

impl Affinity256 {
    pub(crate) fn from_parameters(checkpoint: &str, one: &HeadParameters, two: &HeadParameters) -> Result<Self> {
        ensure!(
            one.layers.len() == HEAD_LAYERS[0] && two.layers.len() == HEAD_LAYERS[1],
            "affinity heads require eight and four distinct pair layers"
        );
        let head = |parameters: &HeadParameters, layers: Range<usize>| Head256 {
            preparation: parameters.preparation.clone(),
            layers,
            head: parameters.head.clone(),
        };
        let split = one.layers.len();
        Ok(Self {
            checkpoint_sha256: checkpoint.to_owned(),
            heads: [
                head(one, 0..split),
                head(two, split..split + two.layers.len()),
            ],
            layers: one.layers.iter().chain(&two.layers).cloned().collect(),
        })
    }

    pub async fn pair_stack(&self, device: &mut Device) -> Result<PairStack<Tokens256>> {
        PairStack::from_layers(device, self.layers.clone()).await
    }

    pub async fn forward_on(
        &self,
        d: &mut Device,
        input: &Inputs256<'_>,
        features: &PreparedFeatures256,
        stack: &mut PairStack<Tokens256>,
    ) -> Result<Output256> {
        ensure!(
            input.checkpoint_sha256 == self.checkpoint_sha256,
            "affinity input/cache checkpoint identity mismatch"
        );
        let head1 = self.heads[0].forward_on(d, input, features, stack).await?;
        let head2 = self.heads[1].forward_on(d, input, features, stack).await?;
        // Upstream computes the ensemble with autocast off: FP32 sigmoid, sum and half. The heads keep their
        // BF16 projection operands.
        let ensemble = features.factors.forward_on(d, &head1, &head2).await?;
        Ok(Output256 {
            head1,
            head2,
            ensemble,
        })
    }
}
