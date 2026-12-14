//! Boltz-2's confidence module on the device: input conditioning, token geometry, confidence heads, scores, ligand
//! frames and per-sample ranking vectors, each generic over [`layout::TokenLayout`] with one entry per bucket.
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod conditioning;
pub mod crop;
pub mod frames;
pub mod geometry;
pub mod heads;
pub mod kernels;
pub mod layout;
pub mod samples;
pub mod scores;
