//! furiboltz2 kernel family `diffusion`, at the original module paths (`kernel::…`, root `ops_…`).
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod kernel;
pub mod sampler;
pub mod transformer;

pub use kernel::ops_diffusion_attention;
