//! MAGI-2 by Sand.ai: video with sound from text. The Preview has 114 billion parameters (cr-805).

#![forbid(unsafe_code)]

pub mod caption;
mod config;
pub mod generate;
pub mod model;
mod package;
pub mod picture;
pub mod positions;
pub mod sound;

pub use config::{Experts, TransformerConfig};
pub use package::package;
