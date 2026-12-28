#![allow(dead_code, unused_imports)]
#[derive(Debug)] pub enum Error { Config(String) }
pub type Result<T> = std::result::Result<T, Error>;
pub fn white(c: u8, a: u8) -> u8 { ((u16::from(c) * u16::from(a) + 255 * (255 - u16::from(a)) + 127) / 255) as u8 }
pub mod adapter { #[derive(Clone, Copy, PartialEq, Debug)] pub enum InferenceProfile { Exact, Quality, Fast, Aggressive } }
pub mod diffusion {
    pub mod pcrg; pub mod spatial_prune; mod reference_tokens; mod thin_clip; mod white_margins;
    pub use reference_tokens::KeptTokens; pub use thin_clip::{ClipGrid, thin_clip, thin_clip_range}; pub use white_margins::cut_white_margins;
    #[cfg(test)] mod same_as_before;
}
