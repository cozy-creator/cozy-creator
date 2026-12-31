//! MAGI-2 by Sand.ai: video with sound from text. The Preview has 114 billion parameters (cr-805).

#![forbid(unsafe_code)]

mod config;
pub mod model;
pub mod positions;

pub use config::{Experts, TransformerConfig};
