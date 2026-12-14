#![expect(clippy::type_complexity)]
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

// Private imports only: a public re-export of a kernel module renames its compiled images.
mod kernel {
    pub(crate) use fb_k_diffusion::kernel::ops_diffusion_step_layout;
    pub(crate) use fb_k_trunk::kernel::ops_trunk;
    pub(crate) use fb_k_atom::kernel::ops_atom;
    pub(crate) use fb_k_potentials as potentials;
    pub(crate) use fb_k_atom::kernel::input_embedder_io;
    pub(crate) use fb_k_atom::kernel::tiled_chunks;
    pub(crate) use fb_k_diffusion::kernel::ops_diffusion_step;
    pub(crate) use fb_k_diffusion::kernel::ops_diffusion_conditioning;
}
use fb_k_trunk::ops_transition_integration;
use fb_k_trunk::pairformer;
use fb_k_trunk::ops_transition_layer;
use fb_k_msa::{tokens128_msa128, tokens128_msa8192, tokens256_msa128, tokens256_msa8192, tokens512_msa128};

pub mod host;
pub mod model;
pub mod api;

pub use model::msa;
