//! Shared `AutoencoderKLQwenImage21` (238-tensor RGBA 16×) & `AutoencoderKLQwenImage`
//! (194-tensor RGB 8×) VAE re-exports.
//!
//! The canonical implementation lives in [`strassen_components::vae::qwen_image`]; this module
//! re-exports its public surface for source compatibility with `qwen-image-2` and downstream
//! callers.

pub use strassen_components::vae::qwen_image::*;
