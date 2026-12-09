//! Zero-Python pure-Rust PNG, lossless WebP (`VP8L`), & PPM image helpers + IEEE-754 half/bf16
//! pixel conversions.
//!
//! Generic image codecs and float-domain [`PixelIntegrityStats`] live in `strassen-media`; this
//! module keeps thin compatibility wrappers for `sdxl` and downstream callers (`flux-2`,
//! `flux-3-klein`, `moss-image`) plus Strassen BF16/F16 byte conversion helpers.

use std::path::Path;

use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
pub use strassen_media::image::{
    ImageOutputFormat, PixelIntegrityStats, WEBP_VP8L_MAX_DIMENSION, WebpHeader,
};

use crate::{Result, SdxlError};

/// Exact IEEE-754 binary16 (`f16`) to `f32` conversion (handles normals, subnormals, inf, NaN).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        let f_mant = m << 13;
        f32::from_bits(sign | f_exp | f_mant)
    } else if exp == 31 {
        let f_mant = mant << 13;
        f32::from_bits(sign | 0x7f80_0000 | f_mant)
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        let f_mant = mant << 13;
        f32::from_bits(sign | f_exp | f_mant)
    }
}

/// Convert raw little-endian bytes of `F16`, `BF16`, or `F32` tensor data into little-endian BF16 bytes.
pub fn convert_bytes_to_bf16(dtype_name: &str, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype_name {
        "BF16" | "bf16" => Ok(raw.to_vec()),
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(SdxlError::Config(format!(
                    "F16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len());
            for &[lo, hi] in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes([lo, hi]));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(SdxlError::Config(format!(
                    "F32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &[b0, b1, b2, b3] in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([b0, b1, b2, b3]);
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(SdxlError::Config(format!(
            "unsupported tensor dtype {other:?} for BF16 conversion"
        ))),
    }
}

/// Convert raw little-endian bytes of `F32`, `BF16`, or `F16` tensor data into `Vec<f32>`.
pub fn convert_bytes_to_f32(dtype_name: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype_name {
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(SdxlError::Config(format!(
                    "F32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        "BF16" | "bf16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(SdxlError::Config(format!(
                    "BF16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(SdxlError::Config(format!(
                    "F16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(SdxlError::Config(format!(
            "unsupported tensor dtype {other:?} for F32 conversion"
        ))),
    }
}

/// Convert decoded VAE `[3, H, W]` f32 pixels in `[-1, 1]` to interleaved RGB `[H, W, 3]` u8
/// while computing float-domain integrity stats BEFORE clamping/quantization.
pub fn f32_chw_to_rgb_u8(
    pixels_chw: &[f32],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, PixelIntegrityStats)> {
    Ok(strassen_media::image::f32_chw_to_rgb_u8(
        pixels_chw, width, height,
    )?)
}

/// Convert raw little-endian BF16 `[3, H, W]` VAE output to interleaved RGB u8 + float stats.
pub fn bf16_chw_to_rgb_u8(
    raw_bf16: &[u8],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, PixelIntegrityStats)> {
    let floats = convert_bytes_to_f32("BF16", raw_bf16)?;
    f32_chw_to_rgb_u8(&floats, width, height)
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) into a valid PNG byte stream.
pub fn encode_png_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    Ok(strassen_media::image::encode_png_rgb(rgb, width, height)?)
}

/// Encode interleaved 8-bit RGB pixels into binary PPM (`P6`).
pub fn encode_ppm_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    Ok(strassen_media::image::encode_ppm_rgb(rgb, width, height)?)
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) in `format`.
pub fn encode_image_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageOutputFormat,
) -> Result<Vec<u8>> {
    Ok(strassen_media::image::encode_image_rgb(
        rgb, width, height, format,
    )?)
}

/// Write an interleaved RGB image to `path` as PNG (default), lossless WebP (`.webp`),
/// or PPM (`.ppm`).
pub fn write_image_rgb(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    Ok(strassen_media::image::write_image_rgb(
        path, rgb, width, height,
    )?)
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream (`alpha_is_used = false`).
pub fn encode_webp_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    Ok(strassen_media::image::encode_webp_rgb(rgb, width, height)?)
}

/// Encode interleaved 8-bit RGBA pixels (`width * height * 4` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream.
pub fn encode_webp_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    Ok(strassen_media::image::encode_webp_rgba(
        rgba, width, height,
    )?)
}

/// Validate and parse the RIFF/WEBP/VP8L header of a lossless WebP byte stream.
pub fn decode_webp_lossless_header(data: &[u8]) -> Result<WebpHeader> {
    Ok(strassen_media::image::decode_webp_lossless_header(data)?)
}

/// Pure-Rust decoder for non-transformed RFC 9649 lossless WebP (`VP8L`) streams.
pub fn decode_webp_lossless_rgba(data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    Ok(strassen_media::image::decode_webp_lossless_rgba(data)?)
}

#[cfg(test)]
mod webp_tests {
    use super::*;

    #[test]
    fn lossless_webp_header_and_pixel_round_trip_across_patterns() {
        let rgb_1x1 = [42u8, 128, 250];
        let w1 = encode_webp_rgb(&rgb_1x1, 1, 1).unwrap();
        assert_eq!(&w1[0..4], b"RIFF");
        assert_eq!(&w1[8..12], b"WEBP");
        assert_eq!(&w1[12..16], b"VP8L");
        let h1 = decode_webp_lossless_header(&w1).unwrap();
        assert_eq!(
            (h1.width, h1.height, h1.alpha_is_used, h1.version),
            (1, 1, false, 0)
        );
        let (dec1, dw1, dh1) = decode_webp_lossless_rgba(&w1).unwrap();
        assert_eq!((dw1, dh1), (1, 1));
        assert_eq!(dec1, vec![42, 128, 250, 255]);

        let mut rgb_2c = Vec::with_capacity(4 * 4 * 3);
        for y in 0..4 {
            for x in 0..4 {
                if (x + y) % 2 == 0 {
                    rgb_2c.extend_from_slice(&[0, 1, 200]);
                } else {
                    rgb_2c.extend_from_slice(&[255, 254, 10]);
                }
            }
        }
        let w2 = encode_webp_rgb(&rgb_2c, 4, 4).unwrap();
        let (dec2, dw2, dh2) = decode_webp_lossless_rgba(&w2).unwrap();
        assert_eq!((dw2, dh2), (4, 4));
        for i in 0..16 {
            assert_eq!(&dec2[i * 4..i * 4 + 3], &rgb_2c[i * 3..i * 3 + 3]);
            assert_eq!(dec2[i * 4 + 3], 255);
        }

        let mut rgb_256 = Vec::with_capacity(16 * 16 * 3);
        for i in 0..256usize {
            rgb_256.push(i as u8);
            rgb_256.push((255 - i) as u8);
            rgb_256.push(((i * 7) & 0xff) as u8);
        }
        let w256 = encode_webp_rgb(&rgb_256, 16, 16).unwrap();
        let h256 = decode_webp_lossless_header(&w256).unwrap();
        assert_eq!(
            (h256.width, h256.height, h256.alpha_is_used),
            (16, 16, false)
        );
        let (dec256, dw256, dh256) = decode_webp_lossless_rgba(&w256).unwrap();
        assert_eq!((dw256, dh256), (16, 16));
        for i in 0..256 {
            assert_eq!(&dec256[i * 4..i * 4 + 3], &rgb_256[i * 3..i * 3 + 3]);
            assert_eq!(dec256[i * 4 + 3], 255);
        }

        let (rw, rh) = (17u32, 13u32);
        let mut rgba = Vec::with_capacity((rw * rh * 4) as usize);
        let mut st = 0x1234_5678_9abc_def0_u64;
        for i in 0..(rw * rh) {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = if i % 5 == 0 {
                12
            } else {
                ((st >> 40) & 0xff) as u8
            };
            let g = ((st >> 32) & 0xff) as u8;
            let b = ((st >> 24) & 0xff) as u8;
            let a = if i % 3 == 0 { 128 } else { 255 };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
        let w_rgba = encode_webp_rgba(&rgba, rw, rh).unwrap();
        let h_rgba = decode_webp_lossless_header(&w_rgba).unwrap();
        assert_eq!(
            (h_rgba.width, h_rgba.height, h_rgba.alpha_is_used),
            (rw, rh, true)
        );
        let (dec_rgba, dw_rgba, dh_rgba) = decode_webp_lossless_rgba(&w_rgba).unwrap();
        assert_eq!((dw_rgba, dh_rgba), (rw, rh));
        assert_eq!(dec_rgba, rgba);

        assert_eq!(
            ImageOutputFormat::from_path(Path::new("out.webp")),
            ImageOutputFormat::Webp
        );
        assert_eq!(
            ImageOutputFormat::from_path(Path::new("out.png")),
            ImageOutputFormat::Png
        );
        assert_eq!(
            ImageOutputFormat::from_path(Path::new("out.ppm")),
            ImageOutputFormat::Ppm
        );
        let via_fmt = encode_image_rgb(&rgb_1x1, 1, 1, ImageOutputFormat::Webp).unwrap();
        assert_eq!(via_fmt, w1);

        assert!(encode_webp_rgb(&[], 0, 1).is_err());
        assert!(encode_webp_rgb(&[0; 3], WEBP_VP8L_MAX_DIMENSION + 1, 1).is_err());
        assert!(decode_webp_lossless_header(b"NOT_A_WEBP_HEADER_AT_ALL_0000").is_err());

        let mut bad_riff = w1.clone();
        bad_riff[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_webp_lossless_header(&bad_riff).unwrap_err(),
            SdxlError::Config(_)
        ));
        let mut bad_vp8l = w1.clone();
        bad_vp8l[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_webp_lossless_header(&bad_vp8l).unwrap_err(),
            SdxlError::Config(_)
        ));
    }
}
