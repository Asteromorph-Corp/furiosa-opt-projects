//! Host API. CapturedCpuBackend is explicit test scaffolding, never device inference.
mod draw_tape;
pub use draw_tape::{
    AffinityDrawTape, CandidateDraws, DrawTape, FkDrawTape, FkDraws, PredictionProfile,
    ResampleEvent,
};
pub use crate::model::features::FeatureBundle;
pub use crate::model::pipeline;
use eyre::{Context, Result, bail, ensure};
use safetensors::SafeTensors;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
pub static REQUEST_ID: AtomicU64 = AtomicU64::new(0);

/// Arithmetic policy for score_model.forward only; other regions keep their policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenoiserPrecision {
    Faithful,
    #[default]
    Fast,
}
impl DenoiserPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Faithful => "faithful",
            Self::Fast => "fast",
        }
    }
}
impl std::str::FromStr for DenoiserPrecision {
    type Err = eyre::Report;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "faithful" => Ok(Self::Faithful),
            "fast" => Ok(Self::Fast),
            _ => bail!("precision must be faithful or fast"),
        }
    }
}
/// The denoiser precision the sampler runs and the name of the packed variant it runs with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecisionSelection {
    pub mode: DenoiserPrecision,
    pub variant: &'static str,
}
pub fn reference_precision(metadata: &Value) -> Result<DenoiserPrecision> {
    if let Some(mode) = metadata["options"]["precision"]
        .as_str()
        .or_else(|| metadata["precision"]["selected"].as_str())
    {
        return mode.parse();
    }
    match metadata["precision"]["denoiser"].as_str() {
        Some("fp32" | "faithful") => Ok(DenoiserPrecision::Faithful),
        Some("virtual_amp" | "fast") => Ok(DenoiserPrecision::Fast),
        Some(value) => bail!("unrecognized reference denoiser precision {value}"),
        // Legacy captures use the pinned upstream FP32 sampler/denoiser override.
        None => Ok(DenoiserPrecision::Faithful),
    }
}

#[derive(Clone, Debug)]
pub struct PredictOptions {
    pub recycling_steps: usize,
    pub sampling_steps: usize,
    pub diffusion_samples: usize,
    pub seed: Option<u64>,
    pub precision: DenoiserPrecision,
    pub profile: PredictionProfile,
    pub draw_tape: Option<DrawTape>,
    pub affinity_draw_tape: Option<AffinityDrawTape>,
    pub sampling_steps_affinity: usize,
    pub diffusion_samples_affinity: usize,
    pub affinity_mw_correction: bool,
    pub max_parallel_samples: Option<usize>,
    pub max_msa_seqs: usize,
    pub subsample_msa: bool,
    pub num_subsampled_msa: usize,
    pub step_scale: Option<f64>,
    pub method: Option<String>,
    pub use_potentials: bool,
    pub write_pae: bool,
    pub write_pde: bool,
    pub output_format: String,
    pub override_output: bool,
}
impl Default for PredictOptions {
    fn default() -> Self {
        Self {
            recycling_steps: 3,
            sampling_steps: 200,
            diffusion_samples: 1,
            seed: None,
            precision: DenoiserPrecision::Fast,
            profile: PredictionProfile::Production,
            draw_tape: None,
            affinity_draw_tape: None,
            sampling_steps_affinity: 200,
            diffusion_samples_affinity: 5,
            affinity_mw_correction: false,
            max_parallel_samples: None,
            max_msa_seqs: 8192,
            subsample_msa: false,
            num_subsampled_msa: 1024,
            step_scale: None,
            method: None,
            use_potentials: false,
            write_pae: false,
            write_pde: false,
            output_format: "mmcif".into(),
            override_output: false,
        }
    }
}
impl PredictOptions {
    pub fn validate(&self) -> Result<()> {
        if let Some(tape) = &self.draw_tape {
            ensure!(
                self.profile == PredictionProfile::Validation,
                "--draw-tape is rejected in production profiles; select --profile validation"
            );
            ensure!(
                self.seed == Some(tape.seed())
                    && self.sampling_steps == tape.steps()
                    && self.diffusion_samples == 1,
                "draw tape seed/steps/multiplicity differ from prediction options"
            );
            // A schema-2 (FK) tape carries the steering draws `--use_potentials` replays; a schema-1 tape carries none.
            ensure!(
                self.use_potentials == tape.fk().is_some(),
                "{}",
                if self.use_potentials {
                    "--use_potentials needs an FK (schema 2) draw tape"
                } else {
                    "an FK (schema 2) draw tape needs --use_potentials"
                }
            );
            tape.verify()?;
        }
        if let Some(tape) = &self.affinity_draw_tape {
            ensure!(
                self.profile == PredictionProfile::Validation && self.draw_tape.is_some(),
                "affinity draw tape requires validation and its structure tape"
            );
            ensure!(
                self.seed == Some(tape.seed())
                    && self.sampling_steps_affinity == tape.steps()
                    && self.diffusion_samples_affinity == 5,
                "affinity population seed/steps/multiplicity differs"
            );
            tape.verify()?;
        }
        ensure!(
            self.sampling_steps > 0 && self.diffusion_samples > 0,
            "steps and samples must be positive"
        );
        ensure!(
            self.sampling_steps_affinity > 0 && self.diffusion_samples_affinity > 0,
            "affinity steps and samples must be positive"
        );
        ensure!(
            (1..=8192).contains(&self.max_msa_seqs),
            "max_msa_seqs must be in 1..8192"
        );
        ensure!(
            self.num_subsampled_msa > 0 && self.max_parallel_samples != Some(0),
            "sample/MSA chunk sizes must be positive"
        );
        ensure!(
            self.step_scale.is_none_or(|x| x.is_finite() && x > 0.0),
            "step_scale must be finite and positive"
        );
        ensure!(
            ["mmcif", "cif", "pdb"].contains(&self.output_format.as_str()),
            "output_format must be mmcif, cif or pdb"
        );
        Ok(())
    }
    pub fn validate_for_features(&self, features: &FeatureBundle) -> Result<()> {
        self.validate()?;
        if let Some(tape) = &self.draw_tape {
            ensure!(
                tape.atoms_up() == features.lengths.physical_atoms,
                "draw tape physical atom extent differs"
            );
            // The draw tape belongs only to the structure pass.
        }
        ensure!(
            self.affinity_draw_tape.is_none() || !features.record["record"]["affinity"].is_null(),
            "affinity tape supplied for non-affinity target"
        );
        Ok(())
    }
    pub fn to_json(&self) -> Value {
        json!({"recycling_steps":self.recycling_steps,
        "sampling_steps":self.sampling_steps,"diffusion_samples":self.diffusion_samples,"seed":self.seed,"precision":self.precision.as_str(),
        "profile":self.profile.as_str(),"draw_tape":self.draw_tape.as_ref().map(DrawTape::receipt),
        "affinity_draw_tape":self.affinity_draw_tape.as_ref().map(AffinityDrawTape::receipt),
        "sampling_steps_affinity":self.sampling_steps_affinity,"diffusion_samples_affinity":self.diffusion_samples_affinity,
        "affinity_mw_correction":self.affinity_mw_correction,"max_parallel_samples":self.max_parallel_samples,
        "max_msa_seqs":self.max_msa_seqs,"subsample_msa":self.subsample_msa,"num_subsampled_msa":self.num_subsampled_msa,
        "step_scale":self.step_scale.unwrap_or(1.5),"method":self.method,"use_potentials":self.use_potentials,
        "write_pae":self.write_pae,"write_pde":self.write_pde,"output_format":self.output_format})
    }
}

#[derive(Clone, Debug)]
pub struct ModelPaths {
    pub reference_capture: PathBuf,
    pub python: PathBuf,
    pub repository: PathBuf,
    pub cache: PathBuf,
}
#[derive(Clone, Debug, Default)]
pub struct RuntimeOptions {
    pub precision: DenoiserPrecision,
    pub device_index: usize,
    pub checkpoint: Option<PathBuf>,
    pub affinity_checkpoint: Option<PathBuf>,
    pub load_affinity: bool,
    pub token_capacity: Option<usize>,
}
impl RuntimeOptions {
    pub fn for_features(mut self, features: &FeatureBundle) -> Result<Self> {
        let n = features.lengths.tokens;
        ensure!((1..=crate::model::features::MAX_TOKENS).contains(&n), "device token capacity exceeded");
        let atoms = features.lengths.physical_atoms;
        let atom_limit = crate::model::features::atom_capacity(n);
        ensure!(
            (1..=atom_limit).contains(&atoms),
            "device atom capacity exceeded (maximum {atom_limit})"
        );
        self.load_affinity |=
            self.affinity_checkpoint.is_some() || !features.record["record"]["affinity"].is_null();
        // The 128 trunk refuses bonds and active templates; the 256/512 factories carry both.
        let active = |key| -> Result<bool> {
            Ok(crate::model::input_embedding::floats(features, key)?
                .iter()
                .any(|x| *x != 0.))
        };
        let general = active("token_bonds")? || active("type_bonds")? || active("template_mask")?;
        // Above 512 tokens the tiled predictor runs whole 256-token tiles.
        self.token_capacity = Some(if n > 512 {
            n.div_ceil(256) * 256
        } else if n > 256 || atoms > 4096 {
            512
        } else if n > 128 || self.load_affinity || general {
            256
        } else {
            128
        });
        // Diagnostic only, for contact checks: raise, never lower, the bucket.
        if let Some(min) = std::env::var("FURIBOLTZ_DIAG_MIN_TOKEN_CAPACITY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            ensure!(
                [128, 256, 512].contains(&min) || (min > 512 && min.is_multiple_of(256)),
                "FURIBOLTZ_DIAG_MIN_TOKEN_CAPACITY must be 128, 256, 512 or a multiple of 256 above 512 (tiled)"
            );
            self.token_capacity = self.token_capacity.map(|c| c.max(min));
        }
        Ok(self)
    }
}

/// All model execution is behind this trait; production device implementations plug in here.
pub trait PredictionBackend: Send {
    fn name(&self) -> &'static str;
    fn effective_seed(&self) -> u64;
    fn predict(
        &mut self,
        features: &FeatureBundle,
        options: &PredictOptions,
    ) -> Result<PredictionBatch>;
    fn predict_async<'a>(
        &'a mut self,
        features: &'a FeatureBundle,
        options: &'a PredictOptions,
    ) -> pipeline::StageFuture<'a, PredictionBatch> {
        Box::pin(async move { self.predict(features, options) })
    }
}

pub fn time_seed() -> u64 {
    (SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64) % (u32::MAX as u64)
}

#[derive(Clone, Debug)]
pub struct PredictionBatch {
    pub backend: String,
    pub metadata: Value,
    pub arrays: Arc<Vec<u8>>,
    pub stage_seconds: Value,
    pub identities: Value,
    pub record: Value,
}
impl PredictionBatch {
    pub fn device_execution(&self) -> bool {
        self.metadata["device_execution"].as_bool().unwrap_or(false)
    }
    pub fn exit_evidence(&self) -> bool {
        self.metadata["exit_evidence"].as_bool().unwrap_or(false)
    }
    pub fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.arrays)?)
    }
    pub fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>> {
        let items = self.metadata["prediction"]["items"]
            .as_array()
            .ok_or_else(|| eyre::eyre!("missing prediction dictionary"))?;
        let tree = items
            .iter()
            .find(|item| item[0].as_str() == Some(name))
            .ok_or_else(|| eyre::eyre!("missing prediction field {name}"))?;
        let key = tree[1]["name"]
            .as_str()
            .ok_or_else(|| eyre::eyre!("prediction field {name} is not a tensor"))?;
        Ok(self.tensors()?.tensor(key)?)
    }
}

pub struct CapturedCpuBackend {
    metadata: Value,
    arrays: Arc<Vec<u8>>,
    predictions: usize,
}
impl CapturedCpuBackend {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let metadata: Value = serde_json::from_slice(&fs::read(path.join("prediction.json"))?)?;
        ensure!(
            metadata["schema"] == "furiboltz.prediction.v1"
                && metadata["backend"] == "captured-upstream-cpu-reference",
            "unsupported reference capture schema/backend"
        );
        let arrays = fs::read(path.join("prediction.safetensors"))?;
        ensure!(
            metadata["arrays_sha256"].as_str()
                == Some(format!("{:x}", Sha256::digest(&arrays)).as_str()),
            "reference arrays SHA-256 mismatch"
        );
        SafeTensors::deserialize(&arrays)?;
        ensure!(
            metadata["options"]["seed"].as_u64().is_some(),
            "capture seed missing"
        );
        Ok(Self {
            metadata,
            arrays: Arc::new(arrays),
            predictions: 0,
        })
    }
}
impl PredictionBackend for CapturedCpuBackend {
    fn name(&self) -> &'static str {
        "captured-upstream-cpu-reference"
    }
    fn effective_seed(&self) -> u64 {
        self.metadata["options"]["seed"].as_u64().unwrap()
    }
    fn predict(
        &mut self,
        features: &FeatureBundle,
        options: &PredictOptions,
    ) -> Result<PredictionBatch> {
        let started = Instant::now();
        options.validate()?;
        ensure!(
            options.draw_tape.is_none() && options.affinity_draw_tape.is_none(),
            "captured CPU replay cannot consume --draw-tape"
        );
        let captured = self.metadata["features"]
            .as_object()
            .ok_or_else(|| eyre::eyre!("capture features missing"))?;
        let current = features.manifest["tensors"].as_object().unwrap();
        ensure!(
            captured.len() == current.len(),
            "reference capture feature inventory mismatch"
        );
        for (key, hash) in captured {
            ensure!(
                current.get(key).map(|v| &v["sha256"]) == Some(hash),
                "reference capture does not match input tensor {key}; capture this input before replay"
            );
        }
        let mut actual = options.to_json();
        actual["seed"] = json!(options.seed.unwrap_or(self.effective_seed()));
        let expected = &self.metadata["options"];
        ensure!(
            options.precision == reference_precision(&self.metadata)?,
            "reference capture option mismatch precision: requested {}",
            options.precision.as_str()
        );
        for key in [
            "recycling_steps",
            "sampling_steps",
            "diffusion_samples",
            "seed",
            "max_parallel_samples",
            "subsample_msa",
            "num_subsampled_msa",
            "step_scale",
            "method",
            "use_potentials",
        ] {
            ensure!(
                actual[key] == expected[key],
                "reference capture option mismatch {key}: requested {}, captured {}",
                actual[key],
                expected[key]
            );
        }
        if !features.record["record"]["affinity"].is_null() {
            ensure!(
                !self.metadata["affinity"].is_null(),
                "affinity requested but capture has no affinity arrays"
            );
            for key in [
                "sampling_steps_affinity",
                "diffusion_samples_affinity",
                "affinity_mw_correction",
            ] {
                ensure!(
                    actual[key] == expected[key],
                    "reference capture affinity option mismatch {key}"
                );
            }
        }
        self.predictions += 1;
        Ok(PredictionBatch {
            backend: self.name().into(),
            metadata: self.metadata.clone(),
            arrays: Arc::clone(&self.arrays),
            identities: features.maps.clone(),
            record: features.record.clone(),
            stage_seconds: json!({"reference_replay":started.elapsed().as_secs_f64(),"prediction_index":self.predictions,"model_loads":1}),
        })
    }
}

pub struct CpuReferenceBackend {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    scratch: PathBuf,
}
impl CpuReferenceBackend {
    pub fn load(paths: &ModelPaths, runtime: &RuntimeOptions) -> Result<Self> {
        let mut command = Command::new(&paths.python);
        command
            .arg("-u")
            .arg(paths.repository.join("scripts/writer/cpu_backend.py"))
            .arg("--cache")
            .arg(&paths.cache)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(path) = &runtime.checkpoint {
            command.arg("--checkpoint").arg(path);
        }
        if let Some(path) = &runtime.affinity_checkpoint {
            command.arg("--affinity_checkpoint").arg(path);
        }
        let mut child = command
            .spawn()
            .wrap_err("starting resident CPU reference backend")?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut backend = Self {
            child,
            input,
            output,
            scratch: paths.repository.join(".tmp/cpu-reference"),
        };
        let ready = backend.read_response()?;
        ensure!(
            ready["ready"] == true,
            "CPU reference model failed to load: {ready}"
        );
        Ok(backend)
    }
    fn read_response(&mut self) -> Result<Value> {
        let mut line = String::new();
        ensure!(
            self.output.read_line(&mut line)? > 0,
            "CPU reference worker exited; see its stderr"
        );
        serde_json::from_str(&line).wrap_err("invalid CPU reference response")
    }
}
impl Drop for CpuReferenceBackend {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl PredictionBackend for CpuReferenceBackend {
    fn name(&self) -> &'static str {
        "upstream-cpu-reference"
    }
    fn effective_seed(&self) -> u64 {
        time_seed()
    }
    fn predict(
        &mut self,
        features: &FeatureBundle,
        options: &PredictOptions,
    ) -> Result<PredictionBatch> {
        options.validate()?;
        ensure!(
            options.draw_tape.is_none() && options.affinity_draw_tape.is_none(),
            "the CPU backend does not take draw tapes"
        );
        fs::create_dir_all(&self.scratch)?;
        let work = self.scratch.join(format!(
            "{}-{}",
            std::process::id(),
            REQUEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&work)?;
        let work = Scratch(work);
        let capture = work.0.join("capture");
        let mut resolved = options.to_json();
        if resolved["seed"].is_null() {
            resolved["seed"] = features.manifest["seed"].clone();
        }
        writeln!(
            self.input,
            "{}",
            json!({"features":features.directory,"capture":capture,"options":resolved})
        )?;
        self.input.flush()?;
        let response = self.read_response()?;
        ensure!(
            response["ok"] == true,
            "upstream CPU reference failed: {}",
            response["error"]
        );
        let loaded = CapturedCpuBackend::load(&capture)?;
        Ok(PredictionBatch {
            backend: self.name().into(),
            metadata: loaded.metadata,
            arrays: loaded.arrays,
            identities: features.maps.clone(),
            record: features.record.clone(),
            stage_seconds: response["result"].clone(),
        })
    }
}

pub struct Scratch(pub PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
pub fn run(command: &mut Command, stage: &str) -> Result<()> {
    let output = command
        .output()
        .wrap_err_with(|| format!("launching {stage}"))?;
    if !output.status.success() {
        bail!(
            "{stage} failed ({}): {}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}
