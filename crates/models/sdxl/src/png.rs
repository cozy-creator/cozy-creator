//! Zero-Python pure-Rust PNG & PPM image writer + IEEE-754 half/bf16 pixel helpers.
//!
//! Produces standard 8-bit RGB PNGs (using `flate2` zlib compression + IEEE-802.3 CRC32) and
//! binary `P6` PPMs directly from decoded VAE pixel tensors `[1, 3, H, W]` in `[-1, 1]`.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use ember_dit::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};

use crate::{Result, SdxlError};

/// Float-domain pixel integrity statistics computed BEFORE uint8 quantization
/// (matching `packages/sdxl/sdxl/__init__.py::_integrity`: quantization erases NaN evidence).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PixelIntegrityStats {
    pub width: u32,
    pub height: u32,
    pub elements: usize,
    pub non_finite: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub std: f64,
}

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
        // Subnormal: normalize mantissa.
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
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| SdxlError::Config("image pixel count overflow".into()))?;
    let expected = hw
        .checked_mul(3)
        .ok_or_else(|| SdxlError::Config("image RGB element count overflow".into()))?;
    if pixels_chw.len() != expected {
        return Err(SdxlError::Config(format!(
            "expected {} CHW floats for {}x{} RGB image, got {}",
            expected,
            width,
            height,
            pixels_chw.len()
        )));
    }

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut non_finite = 0usize;
    for &v in pixels_chw {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            let vf = f64::from(v);
            sum += vf;
            sum_sq += vf * vf;
        } else {
            non_finite += 1;
        }
    }
    let finite = expected.saturating_sub(non_finite);
    let mean = if finite > 0 {
        sum / (finite as f64)
    } else {
        0.0
    };
    let var = if finite > 0 {
        (sum_sq / (finite as f64) - mean * mean).max(0.0)
    } else {
        0.0
    };
    let stats = PixelIntegrityStats {
        width,
        height,
        elements: expected,
        non_finite,
        min: if finite > 0 { min_v } else { 0.0 },
        max: if finite > 0 { max_v } else { 0.0 },
        mean,
        std: var.sqrt(),
    };

    let mut rgb = vec![0u8; expected];
    let r_plane = &pixels_chw[0..hw];
    let g_plane = &pixels_chw[hw..2 * hw];
    let b_plane = &pixels_chw[2 * hw..3 * hw];
    for p in 0..hw {
        rgb[p * 3] = quantize_vae_pixel(r_plane[p]);
        rgb[p * 3 + 1] = quantize_vae_pixel(g_plane[p]);
        rgb[p * 3 + 2] = quantize_vae_pixel(b_plane[p]);
    }
    Ok((rgb, stats))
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

#[inline]
fn quantize_vae_pixel(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let unit = (v * 0.5 + 0.5).clamp(0.0, 1.0);
    (unit * 255.0).round() as u8
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) into a valid PNG byte stream.
pub fn encode_png_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let row_bytes = (width as usize)
        .checked_mul(3)
        .ok_or_else(|| SdxlError::Config("PNG row byte count overflow".into()))?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| SdxlError::Config("PNG total byte count overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(SdxlError::Config(format!(
            "invalid PNG RGB buffer: {}x{} expects {} bytes, got {}",
            width,
            height,
            expected,
            rgb.len()
        )));
    }

    // PNG scanlines: 1 filter byte (0 = None) + RGB row bytes.
    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw_scanlines.push(0u8);
        raw_scanlines.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw_scanlines)?;
    let compressed = encoder.finish()?;

    let mut out = Vec::with_capacity(64 + compressed.len());
    // Standard 8-byte PNG signature.
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR: width(4), height(4), bit_depth=8, color_type=2 (RGB), compression=0, filter=0, interlace=0.
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &compressed);
    write_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encode interleaved 8-bit RGB pixels into binary PPM (`P6`).
pub fn encode_ppm_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let expected = (width as usize) * (height as usize) * 3;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(SdxlError::Config(format!(
            "invalid PPM RGB buffer: {}x{} expects {} bytes, got {}",
            width,
            height,
            expected,
            rgb.len()
        )));
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + rgb.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(rgb);
    Ok(out)
}

/// Write an interleaved RGB image to `path` as PNG (default) or PPM (`.ppm` extension).
pub fn write_image_rgb(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    let is_ppm = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ppm"));
    let bytes = if is_ppm {
        encode_ppm_rgb(rgb, width, height)?
    } else {
        encode_png_rgb(rgb, width, height)?
    };
    let mut f = File::create(path)?;
    f.write_all(&bytes)?;
    f.flush()?;
    Ok(())
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = data.len() as u32;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_chunk(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_chunk(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320_u32 & mask);
        }
    }
    !crc
}
