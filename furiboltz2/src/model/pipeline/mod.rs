//! Boltz-2 on the device, one prediction at a time (`boltz/model/models/boltz2.py`, `Boltz2.forward`): input embedder,
//! trunk, diffusion sampling and confidence, then for an affinity target a second pass on the affinity checkpoint.
//! [`load`] picks the token bucket a target needs; every block runs in that bucket ([`Bucket`]).
pub use fb_core::model::pipeline::*;

mod affinity_features;
mod bucket;
mod checkpoint;
mod metadata;
mod readback;
mod tiled;

pub use bucket::Bucket;

use crate::api::{
    AffinityDrawTape, DenoiserPrecision, DrawTape, FeatureBundle, ModelPaths, PrecisionSelection, PredictOptions,
    PredictionBackend, PredictionBatch, RuntimeOptions,
};
use crate::host::pairformer::{Tokens128, Tokens256, Tokens512};
use crate::model::{
    affinity::stage256::AffinityStage256,
    confidence::Confidence,
    diffusion::precision::{self as diffusion_precision, Faithful, Fast, PipelineDenoiser},
    diffusion::stage as diffusion,
    input_embedding,
    runtime::{Model, ParameterCache},
    trunk::{Trunk, pipeline::{TrunkStorage, condition_pair_on}},
};
use affinity_features::AffinityFeatures;
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::Device;
use serde_json::{Value, json};
use std::time::Instant;
use telemetry::{Measurements, Scope};

/// `run` awaited in a measured span named after `stage` in `pass`; `run` takes `measurements` to record its own spans.
async fn timed<T>(
    measurements: &mut Measurements, pass: &PassOptions, stage: StageId,
    run: impl AsyncFnOnce(&mut Measurements) -> Result<T>,
) -> Result<T> {
    let span = measurements.begin(format!("{stage:?}"), Scope::pass(pass.kind.name()), None)?;
    let result = run(measurements).await;
    measurements.end(span, result.is_ok())?;
    result
}

/// Boltz-2 on one checkpoint at bucket `B`: the trunk and the confidence module over the cached parameters.
pub struct Boltz2<B: Bucket> {
    trunk: Trunk<B, B::Modules>,
    confidence: Confidence<B>,
}

impl<B: Bucket> Boltz2<B> {
    async fn new(model: &mut Model) -> Result<Self> {
        let (device, cache) = model.parts();
        let modules = B::modules(device, cache).await?;
        let trunk = Trunk::from_cache_on(device, cache, modules).await?;
        let confidence = Confidence::from_cache_on(device, cache).await?;
        Ok(Self { trunk, confidence })
    }

    /// One pass over `features` on the checkpoint `model`, read back; the sampler draws from the validation tape
    /// `validation` or the affinity population tape `population` when given.
    #[allow(clippy::too_many_arguments)]
    async fn forward(
        &mut self,
        model: &mut Model,
        features: &FeatureBundle,
        pass: &PassOptions,
        validation: Option<DrawTape>,
        population: Option<AffinityDrawTape>,
        affinity: Option<&mut AffinityStage256>,
        measurements: &mut Measurements,
    ) -> Result<PredictionBatch> {
        let (d, cache) = model.parts();
        let affinity_features = pass.kind == PassKind::Affinity;
        let embedded = timed(measurements, pass, StageId::InputEmbedding, async |_| {
            input_embedding::forward(d, cache, features, affinity_features, B::EMBEDDING).await
        })
        .await?;
        let trunk = timed(measurements, pass, StageId::Trunk, async |_| {
            self.trunk.forward(d, cache, features, &embedded, pass.recycling_steps).await
        })
        .await?;
        ensure!(trunk.n() == features.lengths.tokens, "trunk output logical length mismatch");
        let samples = match pass.precision {
            DenoiserPrecision::Fast => {
                diffuse::<Fast>(d, cache, features, &embedded, &trunk, pass, validation, population, measurements)
                    .await?
            }
            DenoiserPrecision::Faithful => {
                diffuse::<Faithful>(d, cache, features, &embedded, &trunk, pass, validation, population, measurements)
                    .await?
            }
        };
        let diagnostics = self.confidence.diagnostics();
        match affinity {
            None => {
                let confidence = timed(measurements, pass, StageId::Confidence, async |_| {
                    self.confidence.forward(d, cache, features, &embedded, &trunk, &samples).await
                })
                .await?;
                timed(measurements, pass, StageId::OutputReadback, async |measurements| {
                    readback::structure::<B>(d, cache, features, &samples, &confidence, &diagnostics, measurements)
                        .await
                })
                .await
            }
            Some(module) => {
                let output = {
                    let confidence = timed(measurements, pass, StageId::Confidence, async |_| {
                        self.confidence.forward(d, cache, features, &embedded, &trunk, &samples).await
                    })
                    .await?;
                    timed(measurements, pass, StageId::Affinity, async |_| {
                        module.forward(d, cache, features, pass, &embedded, &trunk, &samples, &confidence).await
                    })
                    .await?
                };
                timed(measurements, pass, StageId::OutputReadback, async |measurements| {
                    readback::affinity::<B>(d, cache, features, &output, &diagnostics, measurements).await
                })
                .await
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn diffuse<D: PipelineDenoiser>(
    d: &mut Device, cache: &ParameterCache, features: &FeatureBundle, embedded: &input_embedding::EmbeddedState,
    trunk: &TrunkStorage, pass: &PassOptions, validation: Option<DrawTape>, population: Option<AffinityDrawTape>,
    measurements: &mut Measurements,
) -> Result<diffusion::Samples> {
    let affinity_features = pass.kind == PassKind::Affinity;
    let prepared = timed(measurements, pass, StageId::DiffusionPreparation, async |_| {
        let pair = condition_pair_on(d, cache, trunk).await?;
        diffusion::prepare::<D>(d, cache, features, embedded, trunk, pair, affinity_features).await
    })
    .await?;
    timed(measurements, pass, StageId::Sampler, async |measurements| {
        diffusion::sample(d, cache, features, &prepared, pass, validation, population, measurements).await
    })
    .await
}

struct AffinityCheckpoint<B: Bucket> {
    model: Model,
    boltz2: Boltz2<B>,
    module: AffinityStage256,
}

impl<B: Bucket> AffinityCheckpoint<B> {
    async fn new(structure: &mut Model, mut model: Model) -> Result<Self> {
        let boltz2 = {
            let mut active = structure.activate_sibling(&mut model)?;
            Boltz2::<B>::new(active.model()).await?
        };
        Ok(Self { model, boltz2, module: AffinityStage256::default() })
    }

    /// The affinity pass of `f` after its structure pass `result`, merged into `result`; returns the pass's
    /// measurements and the featurization's host time.
    async fn run(
        &mut self,
        structure: &mut Model,
        features: &mut AffinityFeatures,
        f: &FeatureBundle,
        result: &mut PredictionBatch,
        options: &PredictOptions,
        pass: &PassOptions,
    ) -> Result<(Value, u64)> {
        let start = Instant::now();
        let affinity_features = features.prepare(f, result, options)?;
        let features_host_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        if let Some(tape) = &options.affinity_draw_tape {
            ensure!(
                tape.atoms_up() == affinity_features.lengths.physical_atoms,
                "AFF tape physical atom extent differs from fresh crop"
            );
        }
        // The guard returns the device to the structure checkpoint on success, error or cancellation.
        let mut active = structure.activate_sibling(&mut self.model)?;
        let model = active.model();
        let before = model.parameters().stats();
        let mut measurements = Measurements::new(true);
        let appendix = self
            .boltz2
            .forward(
                model,
                &affinity_features,
                pass,
                None,
                options.affinity_draw_tape.clone(),
                Some(&mut self.module),
                &mut measurements,
            )
            .await?;
        let affinity_measurements = measurements.report();
        ensure!(before == model.parameters().stats(), "parameter cache changed during affinity forward");
        readback::merge_affinity(result, appendix)?;
        Ok((affinity_measurements, features_host_ns))
    }
}

pub struct Predictor<B: Bucket> {
    structure: Model,
    boltz2: Boltz2<B>,
    affinity: Option<AffinityCheckpoint<B>>,
    features: AffinityFeatures,
    precision: PrecisionSelection,
}

impl<B: Bucket> Predictor<B> {
    async fn load(paths: ModelPaths, runtime: RuntimeOptions) -> Result<Self> {
        let wants_affinity = runtime.load_affinity || runtime.affinity_checkpoint.is_some();
        if wants_affinity && !B::AFFINITY {
            return Err(NotYetOnDevice::new(StageId::Affinity, "the affinity module runs in the 256-token bucket").into());
        }
        let mut features = AffinityFeatures::new(paths.clone());
        // The resident worker also serves the output writer, so every target starts it during load.
        features.prewarm()?;
        let (mut structure, sibling) = checkpoint::load::<B>(&paths, &runtime, wants_affinity).await?;
        let boltz2 = Boltz2::<B>::new(&mut structure).await?;
        let affinity = match sibling {
            Some(model) => {
                let mut affinity = AffinityCheckpoint::<B>::new(&mut structure, model).await?;
                // The readback checks both passes' frame tie counts in one record.
                affinity.boltz2.confidence.set_diagnostics(boltz2.confidence.diagnostics());
                Some(affinity)
            }
            None => None,
        };
        ensure!(structure.weight_manifest["checkpoint_kind"] == "conf", "structure runtime must own confidence checkpoint");
        ensure!(structure.has_active_device(), "structure runtime must own the active device");
        if let Some(affinity) = &affinity {
            let model = &affinity.model;
            ensure!(!model.has_active_device(), "affinity must be an inactive sibling on the structure device");
            ensure!(model.weight_manifest["checkpoint_kind"] == "aff", "affinity runtime must own affinity checkpoint");
            ensure!(
                structure.parameters().checkpoint_sha256() != model.parameters().checkpoint_sha256(),
                "CONF and AFF runtimes must own distinct checkpoint caches"
            );
        }
        Ok(Self { structure, boltz2, affinity, features, precision: diffusion_precision::selection(runtime.precision) })
    }

    async fn execute(&mut self, f: &FeatureBundle, options: &PredictOptions) -> Result<PredictionBatch> {
        let started = Instant::now();
        options.validate_for_features(f)?;
        let wants_affinity = !f.record["record"]["affinity"].is_null();
        let precision = check_precision(options, self.precision)?;
        ensure!(
            !wants_affinity || self.affinity.is_some(),
            "affinity requested: load the separate affinity runtime/ParameterCache before predict"
        );
        let seed = options.seed.or_else(|| f.manifest["seed"].as_u64()).unwrap_or(0);
        let structure_pass = PassOptions::from_predict(options, PassKind::Structure, seed);
        let affinity_pass = PassOptions::from_predict(options, PassKind::Affinity, seed);
        // The sampler rejects a pass it cannot run (guidance it lacks) before the structure trunk runs.
        diffusion::preflight(f, &structure_pass)?;
        if wants_affinity {
            diffusion::preflight(f, &affinity_pass)?;
        }
        let before = self.structure.parameters().stats();
        let mut measurements = Measurements::new(true);
        let mut result = self
            .boltz2
            .forward(&mut self.structure, f, &structure_pass, options.draw_tape.clone(), None, None, &mut measurements)
            .await?;
        let structure_measurements = measurements.report();
        ensure!(before == self.structure.parameters().stats(), "parameter cache changed during structure forward");
        let mut affinity_measurements = Value::Null;
        let mut affinity_features_host_ns = None;
        if wants_affinity {
            let affinity = self.affinity.as_mut().expect("checked above");
            let (measurements, features_host_ns) = affinity
                .run(&mut self.structure, &mut self.features, f, &mut result, options, &affinity_pass)
                .await?;
            affinity_measurements = measurements;
            affinity_features_host_ns = Some(features_host_ns);
        }
        let affinity = if wants_affinity { self.affinity.as_ref().map(|a| &a.model) } else { None };
        metadata::run(&mut result, options, precision, &self.structure, affinity, self.features.resident_writer_socket());
        let device = cfg!(backend = "npu");
        result.stage_seconds = json!({"structure": structure_measurements, "affinity": affinity_measurements,
            "affinity_features_host_ns": affinity_features_host_ns,
            "host_pipeline_ns": started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            "device_execution": device, "exit_evidence": false,
            "precision": result.metadata["precision"], "checkpoints": result.metadata["checkpoints"]});
        Ok(result)
    }
}

impl<B: Bucket> PredictionBackend for Predictor<B> {
    fn name(&self) -> &'static str {
        "rngd"
    }

    fn effective_seed(&self) -> u64 {
        crate::api::time_seed()
    }

    fn predict_async<'a>(
        &'a mut self,
        features: &'a FeatureBundle,
        options: &'a PredictOptions,
    ) -> StageFuture<'a, PredictionBatch> {
        Box::pin(self.execute(features, options))
    }

    fn predict(&mut self, _features: &FeatureBundle, _options: &PredictOptions) -> Result<PredictionBatch> {
        eyre::bail!("RNGD inference is asynchronous; call Model::predict(...).await")
    }
}

/// The denoiser precision `options` request, which must be the one the runtime loaded, `loaded`.
fn check_precision(options: &PredictOptions, loaded: PrecisionSelection) -> Result<PrecisionSelection> {
    if loaded.mode != options.precision || loaded.variant.is_empty() {
        return Err(NotYetOnDevice::new(
            StageId::Sampler,
            format!(
                "requested {} denoiser, loaded {} variant {}; owner dispatch is not available",
                options.precision.as_str(),
                loaded.mode.as_str(),
                loaded.variant
            ),
        )
        .into());
    }
    Ok(loaded)
}

pub async fn load(paths: ModelPaths, runtime: RuntimeOptions) -> Result<Box<dyn PredictionBackend>> {
    Ok(match runtime.token_capacity.unwrap_or(128) {
        0..=128 => Box::new(Predictor::<Tokens128>::load(paths, runtime).await?),
        129..=256 => Box::new(Predictor::<Tokens256>::load(paths, runtime).await?),
        257..=512 => Box::new(Predictor::<Tokens512>::load(paths, runtime).await?),
        _ => Box::new(tiled::TiledPredictor::load(paths, runtime).await?),
    })
}
