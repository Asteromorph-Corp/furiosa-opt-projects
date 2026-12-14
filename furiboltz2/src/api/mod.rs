//! Host API: `Model` loads the device backend through `pipeline::load`; options, backends and draw tapes are
//! fb-core's (`fb_core::api`).
pub use fb_core::api::*;
pub use crate::model::pipeline;
use eyre::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::{atomic::Ordering},
    time::Instant,
};
/// One backend load, reused for every call to predict or predict_file.
pub struct Model {
    /// The loaded backend; on the device, none until the first prediction names its token bucket.
    backend: Option<Box<dyn PredictionBackend>>,
    paths: ModelPaths,
    /// The device options the caller asked for.
    device_request: Option<RuntimeOptions>,
    /// The device options the loaded backend was loaded with; no token capacity while none is loaded.
    device_runtime: Option<RuntimeOptions>,
}
impl Model {
    pub async fn load(device: &str, paths: ModelPaths, runtime: RuntimeOptions) -> Result<Self> {
        if device == "rngd" || device == "gpu" {
            ensure!(
                paths.reference_capture.as_os_str().is_empty(),
                "RNGD backend cannot select captured CPU replay"
            );
            let backend = if cfg!(backend = "npu") && runtime.token_capacity.is_none() {
                None
            } else {
                Some(pipeline::load(paths.clone(), runtime.clone()).await?)
            };
            return Ok(Self { backend, paths, device_request: Some(runtime.clone()), device_runtime: Some(runtime) });
        }
        ensure!(
            device == "cpu" && runtime.device_index == 0,
            "device backend is not registered; use explicit CPU reference capture for scaffolding"
        );
        let backend: Box<dyn PredictionBackend> = if paths.reference_capture.as_os_str().is_empty()
        {
            Box::new(CpuReferenceBackend::load(&paths, &runtime)?)
        } else {
            Box::new(CapturedCpuBackend::load(&paths.reference_capture)?)
        };
        Ok(Self::with_backend(backend, paths))
    }
    pub fn with_backend(backend: Box<dyn PredictionBackend>, paths: ModelPaths) -> Self {
        Self {
            backend: Some(backend),
            paths,
            device_runtime: None,
            device_request: None,
        }
    }
    pub fn backend_name(&self) -> &str {
        self.backend.as_ref().map_or("rngd", |backend| backend.name())
    }
    fn effective_seed(&self) -> u64 {
        self.backend.as_ref().map_or_else(time_seed, |backend| backend.effective_seed())
    }
    pub async fn predict(
        &mut self,
        features: &FeatureBundle,
        options: &PredictOptions,
    ) -> Result<PredictionBatch> {
        options.validate_for_features(features)?;
        let mut reload_ns = None;
        if let Some(runtime) = self.device_runtime.clone() {
            let requested = self.device_request.as_ref().unwrap_or(&runtime).clone();
            let mut selected = requested.clone().for_features(features)?;
            selected.precision = options.precision;
            if runtime.token_capacity.is_none()
                || selected.token_capacity.unwrap() > runtime.token_capacity.unwrap_or(128)
                || (selected.load_affinity && !runtime.load_affinity)
                || selected.precision != runtime.precision
            {
                let start = Instant::now();
                // A second full-chip Device cannot open while the old backend owns its PEs, so drop it first.
                self.backend = None;
                let mut unloaded = requested;
                unloaded.token_capacity = None;
                self.device_runtime = Some(unloaded);
                self.backend = Some(pipeline::load(self.paths.clone(), selected.clone()).await?);
                self.device_runtime = Some(selected);
                reload_ns = Some(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            }
        }
        let backend = self.backend.as_mut().ok_or_else(|| {
            pipeline::NotYetOnDevice::new(pipeline::StageId::InputEmbedding, "feature-selected runtime has not been loaded")
        })?;
        let mut prediction = backend.predict_async(features, options).await?;
        if let Some(tape) = &options.draw_tape {
            let mut expected = tape.receipt();
            expected["consumed"] = json!(true);
            ensure!(
                prediction.metadata["draw_tape"] == expected,
                "backend did not confirm consumption of the requested validation draw tape"
            );
        } else {
            ensure!(
                prediction.metadata["draw_tape"].is_null(),
                "backend reports an unrequested draw tape"
            );
        }
        if let Some(tape) = &options.affinity_draw_tape {
            let mut expected = tape.receipt();
            expected["consumed"] = json!(true);
            ensure!(
                prediction.metadata["affinity_draw_tape"] == expected,
                "backend did not confirm full AFF population consumption"
            );
        } else {
            ensure!(
                prediction.metadata["affinity_draw_tape"].is_null(),
                "backend reports unrequested AFF tape"
            );
        }
        prediction.metadata["profile"] = json!(options.profile.as_str());
        if options.profile == PredictionProfile::Validation {
            prediction.metadata["validation_only"] = json!(true);
            prediction.metadata["exit_evidence"] = json!(false);
            prediction.stage_seconds["exit_evidence"] = json!(false);
        }
        if prediction.metadata["precision"].get("selected").is_none() {
            let selected = if matches!(
                prediction.backend.as_str(),
                "captured-upstream-cpu-reference" | "upstream-cpu-reference"
            ) {
                Some(reference_precision(&prediction.metadata)?)
            } else {
                None
            };
            if !prediction.metadata["precision"].is_null() {
                prediction.metadata["reference_precision_metadata"] =
                    prediction.metadata["precision"].clone();
            }
            prediction.metadata["precision"] = json!({"requested":options.precision.as_str(),
                "selected":selected.map(DenoiserPrecision::as_str),
                "variant":selected.map(|mode|match mode {
                    DenoiserPrecision::Faithful=>"upstream-fp32",DenoiserPrecision::Fast=>"upstream-autocast-bf16"}),
                "scope":"structure_module.score_model.forward"});
        }
        prediction.metadata["precision"]["requested"] = json!(options.precision.as_str());
        if prediction.device_execution()
            && (prediction.metadata["precision"]["selected"].as_str()
                != Some(options.precision.as_str())
                || prediction.metadata["precision"]["variant"]
                    .as_str()
                    .is_none_or(str::is_empty))
        {
            return Err(pipeline::NotYetOnDevice::new(
                pipeline::StageId::Sampler,
                format!(
                    "device backend did not confirm requested denoiser precision {} and variant",
                    options.precision.as_str()
                ),
            )
            .into());
        }
        if let Some(ns) = reload_ns {
            prediction.stage_seconds["runtime_reload_ns"] = json!(ns);
        }
        Ok(prediction)
    }
    pub async fn predict_file(
        &mut self,
        input: impl AsRef<Path>,
        out_dir: impl AsRef<Path>,
        options: &PredictOptions,
    ) -> Result<PathBuf> {
        options.validate()?;
        let input = input
            .as_ref()
            .canonicalize()
            .wrap_err("opening prediction input")?;
        let out = out_dir.as_ref();
        fs::create_dir_all(out)?;
        let out = out.canonicalize()?;
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| eyre::eyre!("input stem is not UTF-8"))?;
        let result = out.join(format!("boltz_results_{stem}"));
        ensure!(
            !result.exists() || options.override_output,
            "output exists: {}; use --override",
            result.display()
        );
        let seed = options.seed.unwrap_or_else(|| self.effective_seed());
        let id = REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        let scratch = out.join(format!(".furiboltz-{}-{id}", std::process::id()));
        fs::create_dir(&scratch)?;
        let scratch = Scratch(scratch);
        let bundle = scratch.0.join("features");
        let start = Instant::now();
        let mut command = Command::new(&self.paths.python);
        command
            .arg(self.paths.repository.join("scripts/reference/features.py"))
            .arg(&input)
            .arg("--out")
            .arg(&bundle)
            .arg("--cache")
            .arg(&self.paths.cache)
            .arg("--seed")
            .arg(seed.to_string())
            .arg("--max_msa_seqs")
            .arg(options.max_msa_seqs.to_string());
        if let Some(method) = &options.method {
            command.arg("--method").arg(method);
        }
        run(&mut command, "upstream feature bridge")?;
        let features = FeatureBundle::read(&bundle)?;
        let feature_seconds = start.elapsed().as_secs_f64();
        let mut inference_options = options.clone();
        inference_options.seed = Some(seed);
        let prediction = self.predict(&features, &inference_options).await?;
        let staging = scratch.0.join("result");
        fs::create_dir(&staging)?;
        self.write_prediction(&features, &prediction, &staging, options)?;
        let mut resolved = options.to_json();
        resolved["seed"] = json!(seed);
        fs::write(
            staging.join("run.json"),
            serde_json::to_vec_pretty(&json!({"schema":1,
            "backend":prediction.backend,"device_execution":prediction.device_execution(),"exit_evidence":prediction.exit_evidence(),"options":resolved,"precision":prediction.metadata["precision"],
            "profile":prediction.metadata["profile"],"draw_tape":prediction.metadata["draw_tape"],
            "affinity_draw_tape":prediction.metadata["affinity_draw_tape"],
            "features_seconds":feature_seconds,"backend_metadata":prediction.stage_seconds,
            "input_sha256":features.manifest["input"]["sha256"]}))?,
        )?;
        if result.exists() {
            fs::remove_dir_all(&result)?;
        }
        fs::rename(staging, &result)?;
        Ok(result)
    }
    /// Predict from an already verified, frozen feature bundle; raw final arrays stay beside the writer files.
    pub async fn predict_bundle_to_dir(
        &mut self,
        bundle: impl AsRef<Path>,
        out_dir: impl AsRef<Path>,
        options: &PredictOptions,
    ) -> Result<PathBuf> {
        options.validate()?;
        let features = FeatureBundle::read(bundle)?;
        let name = features.record["record"]["id"]
            .as_str()
            .ok_or_else(|| eyre::eyre!("frozen record ID missing"))?;
        ensure!(
            !name.is_empty()
                && name != "."
                && name != ".."
                && !name.contains('/')
                && !name.contains('\\'),
            "unsafe frozen record ID"
        );
        fs::create_dir_all(out_dir.as_ref())?;
        let out = out_dir.as_ref().canonicalize()?;
        let result = out.join(format!("boltz_results_{name}"));
        ensure!(
            !result.exists() || options.override_output,
            "output exists: {}; use --override",
            result.display()
        );
        let id = REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        let scratch = out.join(format!(".furiboltz-{}-{id}", std::process::id()));
        fs::create_dir(&scratch)?;
        let scratch = Scratch(scratch);
        let mut resolved = options.clone();
        resolved.seed = Some(
            options
                .seed
                .unwrap_or_else(|| self.effective_seed()),
        );
        let prediction = self.predict(&features, &resolved).await?;
        let staging = scratch.0.join("result");
        fs::create_dir(&staging)?;
        self.write_prediction(&features, &prediction, &staging, &resolved)?;
        let raw = staging.join("raw");
        fs::create_dir(&raw)?;
        ensure!(
            prediction.metadata["arrays_sha256"].as_str()
                == Some(format!("{:x}", Sha256::digest(prediction.arrays.as_slice())).as_str()),
            "readback array hash differs from prediction metadata"
        );
        fs::write(
            raw.join("prediction.json"),
            serde_json::to_vec_pretty(&prediction.metadata)?,
        )?;
        fs::write(
            raw.join("prediction.safetensors"),
            prediction.arrays.as_slice(),
        )?;
        let receipt = json!({"schema":1,"backend":prediction.backend,
            "device_execution":prediction.device_execution(),"exit_evidence":prediction.exit_evidence(),
            "options":resolved.to_json(),"precision":prediction.metadata["precision"],"backend_metadata":prediction.stage_seconds,
            "profile":prediction.metadata["profile"],"draw_tape":prediction.metadata["draw_tape"],
            "affinity_draw_tape":prediction.metadata["affinity_draw_tape"],
            "frozen_features":features.directory,"feature_manifest_sha256":
                format!("{:x}",Sha256::digest(fs::read(features.directory.join("manifest.json"))?)),
            "feature_arrays_sha256":features.manifest["files"]["features.safetensors"]});
        fs::write(
            staging.join("run.json"),
            serde_json::to_vec_pretty(&receipt)?,
        )?;
        if result.exists() {
            fs::remove_dir_all(&result)?;
        }
        fs::rename(staging, &result)?;
        Ok(result)
    }
    pub fn write_prediction(
        &self,
        features: &FeatureBundle,
        prediction: &PredictionBatch,
        output: &Path,
        options: &PredictOptions,
    ) -> Result<()> {
        let capture = output.join(".capture");
        fs::create_dir(&capture)?;
        fs::write(
            capture.join("prediction.json"),
            serde_json::to_vec(&prediction.metadata)?,
        )?;
        fs::write(
            capture.join("prediction.safetensors"),
            prediction.arrays.as_slice(),
        )?;
        #[cfg(unix)]
        if self.backend_name() == "rngd"
            && let Some(socket) = prediction.metadata["_resident_writer_socket"].as_str()
        {
            // The worker listens only after its imports; a short non-affinity pipeline can finish first.
            let deadline = Instant::now() + std::time::Duration::from_secs(300);
            let mut stream = loop {
                match std::os::unix::net::UnixStream::connect(socket) {
                    Ok(stream) => break stream,
                    Err(_) if Instant::now() < deadline => {
                        std::thread::sleep(std::time::Duration::from_millis(50))
                    }
                    Err(error) => return Err(error).wrap_err("connect resident upstream writer"),
                }
            };
            let request = json!({"features":features.directory,"capture":capture,"out":output.join("predictions"),
                    "output_format":options.output_format,"write_pae":options.write_pae,"write_pde":options.write_pde,"precision":options.precision.as_str()});
            writeln!(stream, "{}", serde_json::to_string(&request)?)?;
            stream.flush()?;
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            ensure!(
                reader.read_line(&mut line)? > 0,
                "resident upstream writer exited"
            );
            let response: Value = serde_json::from_str(&line)?;
            ensure!(
                response["ok"] == true,
                "resident upstream writer failed: {}",
                response
            );
            fs::remove_dir_all(capture)?;
            return Ok(());
        }
        let mut command = Command::new(&self.paths.python);
        command
            .arg(self.paths.repository.join("scripts/writer/bridge.py"))
            .arg("--features")
            .arg(&features.directory)
            .arg("--capture")
            .arg(&capture)
            .arg("--out")
            .arg(output.join("predictions"))
            .arg("--output_format")
            .arg(&options.output_format)
            .arg("--precision")
            .arg(options.precision.as_str());
        if options.write_pae {
            command.arg("--write_pae");
        }
        if options.write_pde {
            command.arg("--write_pde");
        }
        run(&mut command, "upstream output writer")?;
        fs::remove_dir_all(capture)?;
        Ok(())
    }
}
