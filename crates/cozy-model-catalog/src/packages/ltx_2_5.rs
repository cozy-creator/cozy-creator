//! Assemble the public LTX 2.5 package without linking the model implementation.
#[path = "../../../models/ltx-2.5/src/catalog.rs"]
mod inference;

pub use inference::*;

pub const SPEC: crate::ModelSpec = inference::MODEL;
