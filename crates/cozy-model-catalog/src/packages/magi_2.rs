//! Assemble the public MAGI-2 package without linking the model implementation.
#[path = "../../../models/magi-2/src/catalog_flagship.rs"]
mod inference;

pub use inference::*;

pub const SPEC: crate::ModelSpec = inference::MODEL;
