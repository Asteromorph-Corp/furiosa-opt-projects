//! furiboltz2 kernel family `atom`, at the original module paths (`kernel::…`, root `ops_…`).
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod kernel;
pub mod rigid_align;
