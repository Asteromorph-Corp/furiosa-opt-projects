//! Shared kernel base: the module foundation (`nn`), the tensors that cross blocks (`shape`).
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod nn;
pub mod shape;

