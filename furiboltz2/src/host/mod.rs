//! Host-side fixture and layer support.
pub use fb_core::host::fixtures;

pub(crate) mod values;

pub(crate) mod pairformer;
pub(crate) mod tiled;

pub use pairformer::tiled_layer::run_tiled_pairformer_parity_check;
