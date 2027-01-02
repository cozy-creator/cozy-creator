//! MAGI-2 by Sand.ai: video with sound from text. The Preview has 114 billion parameters, the Flagship 482 (cr-805).

#![forbid(unsafe_code)]

mod caption;
pub mod config;
mod flagship;
mod generate;
pub mod model;
mod package;
pub mod picture;
pub mod positions;
pub mod sound;

pub use config::{Experts, TransformerConfig};
pub use flagship::{BEFORE, denoised, words};
pub use package::{of_flagship, package};
