//! Assemble the public MAGI-2 Preview package without linking the model implementation.
#[path = "../../../models/magi-2/src/catalog.rs"]
mod inference;

pub use inference::*;

pub const SPEC: crate::ModelSpec = inference::MODEL;
