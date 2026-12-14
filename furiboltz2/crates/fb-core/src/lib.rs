//! Host foundations below the model families: pipeline options, errors and telemetry, API backends, features, runtime,
//! weights.
#![feature(stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod api;
pub mod host;
pub mod model;
