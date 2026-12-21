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

/// Encode packed RGB8 or RGBA8 directly as four little-endian BF16 planes in `[-1, 1]`.
/// Keep straight RGB even at zero alpha. RGB inputs receive an opaque alpha plane.
pub fn source_image_to_rgba_bf16_chw(image: &SourceImage) -> Result<Vec<u8>> {
    let (width, height, channels) = (image.width, image.height, image.channels);
    if width == 0 || height == 0 || !matches!(channels, 3 | 4) {
        return Err(Error::Config(format!("invalid image shape {width}x{height}x{channels}")));
    }
    let count = width.checked_mul(height)
        .ok_or_else(|| Error::Config("image pixel count overflow".into()))?;
    let bytes = count.checked_mul(4 * 2)
        .ok_or_else(|| Error::Config("RGBA BF16 byte count overflow".into()))?;
    if image.pixels.len() != count * channels {
        return Err(Error::Config(format!(
            "image buffer length {} does not match {width}x{height}x{channels}", image.pixels.len()
        )));
    }

    // Keep the FP32 operation order and round once per input level. Writing each plane
    // sequentially avoids both an interleaved RGBA copy and a full FP32 image.
    let levels: [[u8; 2]; 256] = std::array::from_fn(|i| {
        let value = (i as f32 / 255.0) * 2.0 - 1.0;
        strassen::diffusion::f32_to_bf16_bits(value).to_le_bytes()
    });
    let mut planes = Vec::new();
    planes.try_reserve_exact(bytes / 2).map_err(|e| {
        Error::Runtime(format!("cannot reserve {bytes} host bytes for RGBA BF16 input: {e}"))
    })?;
    for channel in 0..channels {
        let pixels = image.pixels.chunks_exact(channels);
        planes.extend(pixels.map(|pixel| levels[usize::from(pixel[channel])]));
    }
    if channels == 3 {
        planes.resize(bytes / 2, levels[255]);
    }
    Ok(planes.into_flattened())
}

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
