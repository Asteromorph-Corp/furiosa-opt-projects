//! Boltz-2's affinity module on the device at 256 tokens: the preparation of its pair input and its head. Its
//! geometry runs on `fb_k_confidence::geometry`, its pair stack on `fb_k_trunk::pairformer`.
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod head;
pub mod preparation;
