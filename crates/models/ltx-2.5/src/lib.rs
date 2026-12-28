//! LTX 2.5 by Lightricks: video with sound from text, 22 billion parameters (cr-747).

#![forbid(unsafe_code)]

mod config;
mod generate;
pub mod model;
mod package;
pub mod positions;
pub mod sound;
pub mod video_vae;

pub use config::{ConnectorsConfig, FRAMES, LATENT_CHANNELS, PIXELS, Stream, TransformerConfig};
pub use package::package;
