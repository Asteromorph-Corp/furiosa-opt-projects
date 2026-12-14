//! Boltz-2's MSA module kernels, one module per shape (token bucket and MSA depth); the compositions are in [`msa`],
//! [`averaging`], [`transition`], [`outer_product`] and [`source`].
#![feature(proc_macro_hygiene)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod averaging;
pub mod msa;
pub mod outer_product;
pub mod shallow;
pub mod source;
pub mod transition;

#[path = "kernel/tokens128_msa128.rs"]
pub mod tokens128_msa128;
#[path = "kernel/tokens128_msa8192.rs"]
pub mod tokens128_msa8192;
#[path = "kernel/tokens256_msa128.rs"]
pub mod tokens256_msa128;
#[path = "kernel/tokens256_msa8192.rs"]
pub mod tokens256_msa8192;
#[path = "kernel/tokens512_msa128.rs"]
pub mod tokens512_msa128;
