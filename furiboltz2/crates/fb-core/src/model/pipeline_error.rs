//! The error for a feature the device does not run, which the CLI reports instead of falling back to the host.
use std::fmt;

/// The part of a prediction that refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageId {
    InputEmbedding,
    Trunk,
    DiffusionPreparation,
    Sampler,
    Confidence,
    Affinity,
    OutputReadback,
}

/// A feature the device does not run, refused by `stage` for the reason `detail`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotYetOnDevice {
    pub stage: StageId,
    pub detail: String,
}

impl NotYetOnDevice {
    pub fn new(stage: StageId, detail: impl Into<String>) -> Self {
        Self { stage, detail: detail.into() }
    }
}

impl fmt::Display for NotYetOnDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NotYetOnDevice: {:?}: {}", self.stage, self.detail)
    }
}

impl std::error::Error for NotYetOnDevice {}
