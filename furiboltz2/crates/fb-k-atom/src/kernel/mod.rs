// The row passes define the macros the other modules share, so their module comes first.
#[macro_use]
mod rows;
mod atom_conditioning;
mod atom_transformer;
mod bridge;
pub mod input_embedder_io;
pub mod ops_atom;
mod pairs;
pub mod precision;
pub mod tiled_chunks;

// Private imports of other families' kernel modules: a public cross-crate re-export renames the compiled images.
#[allow(unused_imports)]
use fb_k_diffusion::kernel::ops_diffusion_attention;
