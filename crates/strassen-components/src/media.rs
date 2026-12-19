//! Canonical shared media, PNG/WebP/PPM codec, `SourceImage`, and half/bf16 pixel helpers
//! (`cr-419` Wave 0).
//!
//! Supersedes cross-model imports of `sdxl::png` and `qwen_image_2::SourceImage` so Waves 1–4
//! model crates and `cozy-runtime` depend on ONE canonical home with zero circular deps.

#![forbid(unsafe_code)]

pub use strassen_media::edit_preserve::SourceImage;
pub use strassen_media::image::{
    ImageOutputFormat, PixelIntegrityStats, RgbImage, RgbaImage, WEBP_VP8L_MAX_DIMENSION,
    WebpHeader, check_finite_rgb, decode_webp_lossless_header, decode_webp_lossless_rgba,
    encode_image_rgb, encode_image_rgba, encode_png_rgb, encode_png_rgba, encode_ppm_rgb,
    encode_webp_rgb, encode_webp_rgba, f32_chw_to_rgb_u8, f32_chw_to_rgba_u8, write_image_rgb,
};

pub use crate::fixture::{convert_bytes_to_bf16, convert_bytes_to_f32, f16_bits_to_f32};
use crate::{Error, Result};

/// Convert raw little-endian BF16 `[3, H, W]` VAE output pixels in `[-1, 1]` to interleaved RGB8
/// (`H * W * 3` bytes) while computing float-domain [`PixelIntegrityStats`] before clamping.
pub fn bf16_chw_to_rgb_u8(
    raw_bf16: &[u8],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, PixelIntegrityStats)> {
    let floats = convert_bytes_to_f32("BF16", raw_bf16)?;
    f32_chw_to_rgb_u8(&floats, width, height).map_err(|e| Error::Media(e.to_string()))
}
