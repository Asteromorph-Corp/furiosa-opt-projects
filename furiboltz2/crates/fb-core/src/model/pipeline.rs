//! What the pipeline's passes share with the API: a pass's options, the boxed future the backends return, the error
//! for a feature the device does not run, and the measurements of a pass.
use crate::api::{DenoiserPrecision, PredictOptions};
use eyre::Result;
use std::{future::Future, pin::Pin};

pub mod telemetry;

pub type StageFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

#[path = "pipeline_error.rs"]
mod error;
pub use error::{NotYetOnDevice, StageId};

/// Which pass of a prediction runs: the structure pass on the structure checkpoint, or the affinity pass on the
/// affinity checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Structure,
    Affinity,
}
impl PassKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Structure => "structure",
            Self::Affinity => "affinity",
        }
    }
}
/// The options of one pass, from the prediction's options: upstream's affinity pass runs five recycling steps, one
/// sample at a time, without contact or physical guidance.
#[derive(Clone, Debug, PartialEq)]
pub struct PassOptions {
    pub kind: PassKind,
    pub seed: u64,
    pub recycling_steps: usize,
    pub sampling_steps: usize,
    pub samples: usize,
    pub max_parallel_samples: Option<usize>,
    pub step_scale: f64,
    pub physical_guidance: bool,
    pub contact_guidance: bool,
    pub affinity_mw_correction: bool,
    pub precision: DenoiserPrecision,
}
impl PassOptions {
    pub fn from_predict(options: &PredictOptions, kind: PassKind, seed: u64) -> Self {
        let affinity = kind == PassKind::Affinity;
        Self {
            kind,
            seed,
            recycling_steps: if affinity { 5 } else { options.recycling_steps },
            sampling_steps: if affinity {
                options.sampling_steps_affinity
            } else {
                options.sampling_steps
            },
            samples: if affinity {
                options.diffusion_samples_affinity
            } else {
                options.diffusion_samples
            },
            max_parallel_samples: if affinity {
                Some(1)
            } else {
                options.max_parallel_samples
            },
            step_scale: options.step_scale.unwrap_or(1.5),
            physical_guidance: !affinity && options.use_potentials,
            contact_guidance: !affinity,
            affinity_mw_correction: affinity && options.affinity_mw_correction,
            precision: options.precision,
        }
    }
}
