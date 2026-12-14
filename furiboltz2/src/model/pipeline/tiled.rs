//! End-to-end 256-token tiled Boltz-2 predictor (`N > 512`), dispatched from [`super::load`] whenever
//! `runtime.token_capacity > 512`.
use super::{
    AffinityCheckpoint, PassKind, PassOptions, StageFuture, StageId,
    affinity_features::AffinityFeatures,
    check_precision, checkpoint, metadata,
    readback::PredictionBuilder,
    telemetry::Measurements,
    timed,
};
use crate::api::{
    DenoiserPrecision, FeatureBundle, ModelPaths, PrecisionSelection, PredictOptions, PredictionBackend,
    PredictionBatch, RuntimeOptions,
};
use crate::host::pairformer::Tokens256;
use crate::model::{
    confidence::{Confidence, tiled::TiledConfidence},
    diffusion::{self, Diffusion, precision::{Faithful, Fast}, stage as diffusion_stage, tiled_sampler},
    input_embedding,
    runtime::Model,
    trunk::tiled::TiledTrunk,
    weights::WeightArchive,
};
use eyre::{Result, ensure};
use fb_prim::shape::tokens256;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;

/// End-to-end 256-token tiled predictor; an affinity target's affinity pass runs on its crop in the static 256-token
/// bucket.
pub struct TiledPredictor {
    structure: Model,
    trunk: TiledTrunk,
    confidence: TiledConfidence,
    affinity: Option<AffinityCheckpoint<Tokens256>>,
    features: AffinityFeatures,
    precision: PrecisionSelection,
}

impl TiledPredictor {
    /// Loads the structure checkpoint and all tiled modules, and the affinity checkpoint when `runtime` asks for it.
    pub async fn load(paths: ModelPaths, runtime: RuntimeOptions) -> Result<Self> {
        let wants_affinity = runtime.load_affinity || runtime.affinity_checkpoint.is_some();
        ensure!(runtime.device_index == 0, "only RNGD device zero is supported");
        ensure!(
            cfg!(backend = "npu"),
            "device factory requires cargo furiosa-opt NPU build"
        );

        let mut features = AffinityFeatures::new(paths.clone());
        features.prewarm()?;

        let structure_directory =
            checkpoint::directory(&paths, &runtime.checkpoint, &checkpoint::STRUCTURE);
        checkpoint::require_archive(&structure_directory)?;
        let initializers = Diffusion::<tokens256::Tokens>::with_precision(
            vec![
                input_embedding::initialize::<input_embedding::Atoms4096Tokens256>,
                diffusion::initialize_pair_conditioning::<tokens256::Tokens>,
                Confidence::<Tokens256>::initialize,
                Diffusion::<tokens256::Tokens>::initialize,
            ],
            runtime.precision,
        );
        let mut structure = Model::load(
            crate::kernel::ops_trunk::init_s::forward.topology(),
            structure_directory.clone(),
            checkpoint::STRUCTURE.kind,
            checkpoint::STRUCTURE.sha256,
            &initializers,
        )
        .await?;
        let affinity_model = if wants_affinity {
            Some(checkpoint::load_affinity::<Tokens256>(&mut structure, &paths, &runtime).await?)
        } else {
            None
        };

        let archive = WeightArchive::open(
            &structure_directory,
            checkpoint::STRUCTURE.kind,
            checkpoint::STRUCTURE.sha256,
        )?;
        let (device, _cache) = structure.parts();
        let trunk = TiledTrunk::load(device, &archive).await?;
        let confidence = TiledConfidence::load(device, &archive).await?;
        let affinity = match affinity_model {
            Some(model) => Some(AffinityCheckpoint::<Tokens256>::new(&mut structure, model).await?),
            None => None,
        };

        Ok(Self {
            structure,
            trunk,
            confidence,
            affinity,
            features,
            precision: diffusion::precision::selection(runtime.precision),
        })
    }

    async fn execute(
        &mut self,
        f: &FeatureBundle,
        options: &PredictOptions,
    ) -> Result<PredictionBatch> {
        let started = Instant::now();
        options.validate_for_features(f)?;
        let wants_affinity = !f.record["record"]["affinity"].is_null();
        ensure!(
            !wants_affinity || self.affinity.is_some(),
            "affinity requested: load the separate affinity runtime/ParameterCache before predict"
        );
        let precision = check_precision(options, self.precision)?;
        let seed = options
            .seed
            .or_else(|| f.manifest["seed"].as_u64())
            .unwrap_or(0);
        let pass = PassOptions::from_predict(options, PassKind::Structure, seed);
        let affinity_pass = PassOptions::from_predict(options, PassKind::Affinity, seed);
        if wants_affinity {
            diffusion_stage::preflight(f, &affinity_pass)?;
        }

        let mut measurements = Measurements::new(true);
        let (d, cache) = self.structure.parts();

        let s_inputs = timed(&mut measurements, &pass, StageId::InputEmbedding, async |_| {
            input_embedding::forward_tiled(d, cache, f, false).await
        })
        .await?;

        let trunk = timed(&mut measurements, &pass, StageId::Trunk, async |_| {
            self.trunk
                .forward(d, f, &s_inputs, pass.recycling_steps)
                .await
        })
        .await?;
        ensure!(
            trunk.logical_tokens == f.lengths.tokens,
            "tiled trunk output logical length mismatch"
        );

        let samples = timed(&mut measurements, &pass, StageId::Sampler, async |_| match pass.precision {
            DenoiserPrecision::Fast => {
                tiled_sampler::sample_tiled::<Fast>(d, cache, f, &s_inputs, &trunk, &pass, &options.draw_tape).await
            }
            DenoiserPrecision::Faithful => {
                tiled_sampler::sample_tiled::<Faithful>(d, cache, f, &s_inputs, &trunk, &pass, &options.draw_tape)
                    .await
            }
        })
        .await?;

        let conf = timed(&mut measurements, &pass, StageId::Confidence, async |_| {
            self.confidence
                .forward_batch(d, cache, f, &s_inputs, &trunk, &samples)
                .await
        })
        .await?;

        let n = f.lengths.tokens;
        let atoms = f.lengths.physical_atoms;
        let count = samples.len();
        let sample_ids: Vec<u64> = (0..count as u64).collect();

        let mut coords = Vec::with_capacity(count * atoms * 3);
        for sample in &samples {
            for atom in sample.iter().take(atoms) {
                coords.extend_from_slice(atom);
            }
        }
        let mut out = PredictionBuilder::new();
        out.field("coords", vec![count, atoms, 3], coords)?;
        out.field(
            "masks",
            vec![1, atoms],
            input_embedding::floats(f, "atom_pad_mask")?,
        )?;
        out.field("confidence_score", vec![count], conf.ranking)?;

        let mut globals: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
        let mut pairs: BTreeMap<i64, BTreeMap<i64, Vec<f32>>> = BTreeMap::new();
        let (mut pae, mut pde, mut plddt) = (
            Vec::with_capacity(count * n * n),
            Vec::with_capacity(count * n * n),
            Vec::with_capacity(count * n),
        );
        for sample in conf.outputs {
            plddt.extend_from_slice(&sample.maps.plddt);
            pae.extend_from_slice(&sample.maps.pae);
            pde.extend_from_slice(&sample.maps.pde);
            let g = sample.globals;
            for (name, val) in [
                ("ptm", g.ptm),
                ("iptm", g.iptm),
                ("ligand_iptm", g.ligand_iptm),
                ("protein_iptm", g.protein_iptm),
                ("complex_plddt", g.complex_plddt),
                ("complex_iplddt", g.complex_iplddt),
                ("complex_pde", g.complex_pde),
                ("complex_ipde", g.complex_ipde),
            ] {
                globals.entry(name).or_default().push(val);
            }
            for (c, rows) in g.pair_chains_iptm {
                for (r, val) in rows {
                    pairs.entry(c).or_default().entry(r).or_default().push(val);
                }
            }
        }
        out.field("plddt", vec![count, n], plddt)?;
        out.field("pae", vec![count, n, n], pae)?;
        out.field("pde", vec![count, n, n], pde)?;
        for (key, values) in globals {
            out.field(key, vec![count], values)?;
        }
        let mut columns = Vec::new();
        for (c, rows) in pairs {
            let mut nested = Vec::new();
            for (r, values) in rows {
                nested.push(json!([
                    r,
                    out.tensor(&format!("prediction/pair_chains_iptm/{c}/{r}"), vec![count], values)?
                ]));
            }
            columns.push(json!([c, {"type": "dict", "items": nested}]));
        }
        out.node("pair_chains_iptm", json!({"type": "dict", "items": columns}));
        let mut result = out.finish(f, Value::Null)?;
        metadata::structure(&mut result.metadata, &sample_ids);
        let structure_measurements = measurements.report();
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
        let affinity = if wants_affinity { self.affinity.as_ref().map(|affinity| &affinity.model) } else { None };
        metadata::run(
            &mut result,
            options,
            precision,
            &self.structure,
            affinity,
            self.features.resident_writer_socket(),
        );
        result.stage_seconds = json!({
            "structure": structure_measurements,
            "affinity": affinity_measurements,
            "affinity_features_host_ns": affinity_features_host_ns,
            "host_pipeline_ns": started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            "device_execution": cfg!(backend = "npu"),
            "exit_evidence": false,
            "precision": result.metadata["precision"],
            "checkpoints": result.metadata["checkpoints"],
        });
        Ok(result)
    }
}

impl PredictionBackend for TiledPredictor {
    fn name(&self) -> &'static str {
        "rngd-tiled"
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

    fn predict(
        &mut self,
        _features: &FeatureBundle,
        _options: &PredictOptions,
    ) -> Result<PredictionBatch> {
        eyre::bail!("RNGD inference is asynchronous; call Model::predict(...).await")
    }
}
