//! SAM 3.1's entry in the catalog, without its network.
#[path = "../../../models/sam3/src/catalog.rs"]
mod inference;

pub use inference::*;

pub const SPEC: crate::ModelSpec = inference::MODEL;
