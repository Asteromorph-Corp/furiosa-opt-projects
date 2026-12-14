//! furiboltz2 kernel family `trunk`, at the original module paths (`kernel::…`, root `ops_…`).
#![feature(proc_macro_hygiene)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod kernel;
pub mod pairformer;
pub mod ops_transition_integration;
pub mod ops_transition_layer;
