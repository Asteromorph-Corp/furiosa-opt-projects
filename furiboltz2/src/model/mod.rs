//! The Boltz-2 model on the device: the pipeline and its blocks. Features, weights and the runtime come from fb-core.
pub use fb_core::model::{features, weights, runtime};
pub mod affinity;
pub mod atom;
pub mod confidence;
pub mod contact;
pub mod diffusion;
pub mod guidance;
pub mod input_embedding;
pub mod msa;
pub mod pair_stack;
pub mod pipeline;
pub mod template;
pub mod template_tiled;
pub mod trunk;
