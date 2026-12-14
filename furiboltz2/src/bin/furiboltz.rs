//! Use the public API's single backend factory/registry for this process.
use clap::{Args, Parser, Subcommand};
use eyre::{Result, ensure};
use furiboltz2::api::{
    AffinityDrawTape, DenoiserPrecision, DrawTape, FeatureBundle, Model, ModelPaths,
    PredictOptions, PredictionProfile, RuntimeOptions,
};
use std::path::PathBuf;
use std::str::FromStr;
// Direct kernel-crate dependencies: a re-export path would rename the compiled kernel image.
#[allow(unused_imports)]
use fb_prim as _;
#[allow(unused_imports)]
use fb_k_msa as _;
#[allow(unused_imports)]
use fb_k_template as _;
#[allow(unused_imports)]
use fb_k_trunk as _;
#[allow(unused_imports)]
use fb_k_diffusion as _;
#[allow(unused_imports)]
use fb_k_atom as _;
#[allow(unused_imports)]
use fb_k_affinity as _;
#[allow(unused_imports)]
use fb_k_confidence as _;
#[allow(unused_imports)]
use fb_k_potentials as _;

/// Boltz-2 inference on one Furiosa RNGD chip.
///
/// Set FURIBOLTZ_ROOT and FURIBOLTZ_PYTHON to the repository and the pinned upstream venv.
#[derive(Parser)]
#[command(
    name = "furiboltz",
    arg_required_else_help = true,
    args_override_self = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Predict one YAML/FASTA input with upstream `boltz predict` options.
    Predict(Predict),
}

#[derive(Args)]
struct Predict {
    /// YAML/FASTA input (with --frozen_features, a verified feature bundle).
    input: PathBuf,
    #[arg(long = "out_dir", default_value = ".")]
    out_dir: PathBuf,
    #[arg(long, env = "BOLTZ_CACHE", default_value = ".boltz")]
    cache: PathBuf,
    /// Exact fixture replay from a reference capture.
    #[arg(long = "reference-capture", env = "FURIBOLTZ_REFERENCE_CAPTURE")]
    reference_capture: Option<PathBuf>,
    /// `cpu` selects a resident upstream CPU reference model.
    #[arg(long, default_value = "rngd", value_parser = ["cpu", "rngd", "gpu"])]
    accelerator: String,
    #[arg(long = "recycling_steps", default_value_t = PredictOptions::default().recycling_steps)]
    recycling_steps: usize,
    #[arg(long = "sampling_steps", default_value_t = PredictOptions::default().sampling_steps)]
    sampling_steps: usize,
    #[arg(long = "diffusion_samples", default_value_t = PredictOptions::default().diffusion_samples)]
    diffusion_samples: usize,
    #[arg(long = "sampling_steps_affinity", default_value_t = PredictOptions::default().sampling_steps_affinity)]
    sampling_steps_affinity: usize,
    #[arg(long = "diffusion_samples_affinity", default_value_t = PredictOptions::default().diffusion_samples_affinity)]
    diffusion_samples_affinity: usize,
    #[arg(long)]
    seed: Option<u64>,
    /// Denoiser precision; RNGD runs `fast` only.
    #[arg(long, value_parser = parse::<DenoiserPrecision>, default_value = PredictOptions::default().precision.as_str())]
    precision: DenoiserPrecision,
    /// `validation` admits --draw-tape and --affinity-draw-tape.
    #[arg(long, value_parser = parse::<PredictionProfile>, default_value = PredictOptions::default().profile.as_str())]
    profile: PredictionProfile,
    /// Structure draw tape (validation profile, RNGD only).
    #[arg(long = "draw-tape")]
    draw_tape: Option<PathBuf>,
    /// Full five-sample affinity draw tape, alongside the structure tape.
    #[arg(long = "affinity-draw-tape")]
    affinity_draw_tape: Option<PathBuf>,
    /// mmcif, cif or pdb.
    #[arg(long = "output_format", default_value_t = PredictOptions::default().output_format)]
    output_format: String,
    #[arg(long = "max_msa_seqs", default_value_t = PredictOptions::default().max_msa_seqs)]
    max_msa_seqs: usize,
    #[arg(long = "num_subsampled_msa", default_value_t = PredictOptions::default().num_subsampled_msa)]
    num_subsampled_msa: usize,
    #[arg(long = "subsample_msa")]
    subsample_msa: bool,
    #[arg(long = "max_parallel_samples")]
    max_parallel_samples: Option<usize>,
    #[arg(long)]
    method: Option<String>,
    #[arg(long = "step_scale")]
    step_scale: Option<f64>,
    /// Physical-guidance potentials and FK steering, as upstream.
    #[arg(long = "use_potentials")]
    use_potentials: bool,
    #[arg(long = "write_pae", visible_alias = "write_full_pae")]
    write_pae: bool,
    #[arg(long = "write_full_pde")]
    write_pde: bool,
    #[arg(
        long = "affinity_mw_correction",
        overrides_with = "no_affinity_mw_correction"
    )]
    affinity_mw_correction: bool,
    #[arg(
        long = "no-affinity_mw_correction",
        overrides_with = "affinity_mw_correction"
    )]
    no_affinity_mw_correction: bool,
    #[arg(long = "override")]
    override_output: bool,
    /// INPUT is a verified feature bundle; keep the raw final arrays for parity.
    #[arg(long = "frozen_features")]
    frozen_features: bool,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long = "affinity_checkpoint")]
    affinity_checkpoint: Option<PathBuf>,
    /// Rejected: supply local MSA paths in the YAML/FASTA input.
    #[arg(long = "use_msa_server")]
    use_msa_server: bool,
    #[command(flatten)]
    _upstream: UpstreamOnly,
}

/// Upstream options accepted for command-line compatibility; they change nothing here.
#[derive(Args)]
#[allow(dead_code)]
struct UpstreamOnly {
    #[arg(long, value_parser = ["1"], hide = true)]
    devices: Option<String>,
    #[arg(long, value_parser = ["boltz2"], hide = true)]
    model: Option<String>,
    #[arg(long = "preprocessing-threads", alias = "num_workers", hide = true)]
    preprocessing_threads: Option<usize>,
    #[arg(long = "no_kernels", hide = true)]
    no_kernels: bool,
}

fn parse<T: FromStr<Err = eyre::Report>>(value: &str) -> std::result::Result<T, String> {
    value.parse().map_err(|e: eyre::Report| e.to_string())
}

fn main() {
    let Command::Predict(predict) = Cli::parse().command;
    if let Err(error) = run(predict) {
        eprintln!("furiboltz: {error:#}");
        std::process::exit(1);
    }
}
fn run(p: Predict) -> Result<()> {
    ensure!(
        !p.use_msa_server,
        "external MSA is disabled; supply local MSA paths in YAML/FASTA"
    );
    let mut options = PredictOptions {
        recycling_steps: p.recycling_steps,
        sampling_steps: p.sampling_steps,
        diffusion_samples: p.diffusion_samples,
        seed: p.seed,
        precision: p.precision,
        profile: p.profile,
        sampling_steps_affinity: p.sampling_steps_affinity,
        diffusion_samples_affinity: p.diffusion_samples_affinity,
        affinity_mw_correction: p.affinity_mw_correction,
        max_parallel_samples: p.max_parallel_samples,
        max_msa_seqs: p.max_msa_seqs,
        subsample_msa: p.subsample_msa,
        num_subsampled_msa: p.num_subsampled_msa,
        step_scale: p.step_scale,
        method: p.method,
        use_potentials: p.use_potentials,
        write_pae: p.write_pae,
        write_pde: p.write_pde,
        output_format: p.output_format,
        override_output: p.override_output,
        ..PredictOptions::default()
    };
    let mut runtime_options = RuntimeOptions {
        checkpoint: p.checkpoint,
        affinity_checkpoint: p.affinity_checkpoint,
        ..RuntimeOptions::default()
    };
    let repository = std::env::var_os("FURIBOLTZ_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    let python = std::env::var_os("FURIBOLTZ_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("python3"));
    let accelerator = p.accelerator;
    ensure!(
        p.reference_capture.is_none()
            || (runtime_options.checkpoint.is_none()
                && runtime_options.affinity_checkpoint.is_none()),
        "checkpoint overrides require live CPU reference; create a new capture for replay"
    );
    let capture = p.reference_capture.unwrap_or_default();
    let selected_device = if !capture.as_os_str().is_empty() || accelerator == "cpu" {
        "cpu"
    } else {
        "rngd"
    };
    if let Some(path) = p.draw_tape {
        ensure!(
            options.profile == PredictionProfile::Validation,
            "--draw-tape is rejected in production profiles; select --profile validation"
        );
        ensure!(
            selected_device == "rngd",
            "--draw-tape requires the real RNGD validation backend"
        );
        options.draw_tape = Some(DrawTape::load(path)?);
    }
    if let Some(path) = p.affinity_draw_tape {
        ensure!(
            options.profile == PredictionProfile::Validation && selected_device == "rngd",
            "AFF population tape requires real RNGD validation"
        );
        options.affinity_draw_tape = Some(AffinityDrawTape::load(path)?);
    }
    options.validate()?;
    runtime_options.precision = options.precision;
    if p.frozen_features && selected_device == "rngd" {
        let features = FeatureBundle::read(&p.input)?;
        options.validate_for_features(&features)?;
        runtime_options = runtime_options.for_features(&features)?;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let mut model = Model::load(
            selected_device,
            ModelPaths {
                reference_capture: capture,
                python,
                repository,
                cache: p.cache,
            },
            runtime_options,
        )
        .await?;
        eprintln!(
            "furiboltz backend={} requested_accelerator={accelerator}",
            model.backend_name()
        );
        let result = if p.frozen_features {
            model
                .predict_bundle_to_dir(p.input, p.out_dir, &options)
                .await?
        } else {
            model.predict_file(p.input, p.out_dir, &options).await?
        };
        println!("{}", result.display());
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn predict(args: &[&str]) -> std::result::Result<Predict, clap::Error> {
        let argv = ["furiboltz", "predict", "in.yaml"]
            .into_iter()
            .chain(args.iter().copied());
        Cli::try_parse_from(argv).map(|cli| match cli.command {
            Command::Predict(p) => p,
        })
    }

    /// Upstream `boltz predict` defaults (src/boltz/main.py), except that the accelerator is RNGD and the precision and
    /// profile, which upstream lacks, are `fast` and `production`.
    #[test]
    fn defaults_match_upstream_boltz_predict() {
        let p = predict(&[]).unwrap();
        assert_eq!(
            (p.recycling_steps, p.sampling_steps, p.diffusion_samples),
            (3, 200, 1)
        );
        assert_eq!(
            (p.sampling_steps_affinity, p.diffusion_samples_affinity),
            (200, 5)
        );
        assert_eq!((p.max_msa_seqs, p.num_subsampled_msa), (8192, 1024));
        assert_eq!(
            (
                p.output_format.as_str(),
                p.out_dir.to_str(),
                p.accelerator.as_str()
            ),
            ("mmcif", Some("."), "rngd")
        );
        assert_eq!(
            (p.precision, p.profile),
            (DenoiserPrecision::Fast, PredictionProfile::Production)
        );
        assert_eq!(
            (p.seed, p.step_scale, p.max_parallel_samples, p.method),
            (None, None, None, None)
        );
        assert!(
            !(p.use_potentials
                || p.write_pae
                || p.write_pde
                || p.affinity_mw_correction
                || p.subsample_msa
                || p.override_output)
        );
    }

    #[test]
    fn upstream_spellings_aliases_and_last_value_wins() {
        let p = predict(&[
            "--out_dir",
            "o",
            "--write_full_pae",
            "--num_workers",
            "2",
            "--use_potentials",
            "--profile",
            "validation",
            "--affinity_mw_correction",
            "--no-affinity_mw_correction",
            "--seed",
            "1",
            "--seed",
            "7",
            "--devices",
            "1",
            "--model",
            "boltz2",
            "--no_kernels",
            "--draw-tape",
            "t.json",
            "--output_format",
            "pdb",
        ])
        .unwrap();
        assert!(p.write_pae && p.use_potentials && !p.affinity_mw_correction);
        assert_eq!(
            (p.seed, p.profile, p.output_format.as_str()),
            (Some(7), PredictionProfile::Validation, "pdb")
        );
        assert_eq!(
            (
                p.out_dir.to_str(),
                p.draw_tape.as_deref().and_then(|t| t.to_str())
            ),
            (Some("o"), Some("t.json"))
        );
    }

    #[test]
    fn rejects_unsupported_values() {
        for bad in [
            &["--devices", "2"][..],
            &["--model", "boltz1"],
            &["--accelerator", "tpu"],
            &["--precision", "fp8"],
            &["--bogus"],
        ] {
            assert!(predict(bad).is_err(), "{bad:?}");
        }
    }
}
