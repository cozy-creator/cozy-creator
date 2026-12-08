//! Zero-Python pure-Rust PNG, lossless WebP (`VP8L`), & PPM image writer + IEEE-754 half/bf16
//! pixel helpers.
//!
//! Produces standard 8-bit RGB PNGs (using `flate2` zlib compression + IEEE-802.3 CRC32),
//! RFC 9649 lossless `VP8L` WebP images (pure Rust, zero unsafe, zero extra dependencies), and
//! binary `P6` PPMs directly from decoded VAE pixel tensors `[1, 3, H, W]` in `[-1, 1]`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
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

/// Output image format supported by pure-Rust SDXL image encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageOutputFormat {
    Png,
    Webp,
    Ppm,
}

impl ImageOutputFormat {
    /// Infer image output format from a file path extension (`.webp` -> WebP, `.ppm` -> PPM,
    /// everything else -> PNG).
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("webp") => Self::Webp,
            Some("ppm") => Self::Ppm,
            _ => Self::Png,
        }
    }
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) in `format`.
pub fn encode_image_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageOutputFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageOutputFormat::Png => encode_png_rgb(rgb, width, height),
        ImageOutputFormat::Webp => encode_webp_rgb(rgb, width, height),
        ImageOutputFormat::Ppm => encode_ppm_rgb(rgb, width, height),
    }
}

/// Write an interleaved RGB image to `path` as PNG (default), lossless WebP (`.webp`),
/// or PPM (`.ppm`).
pub fn write_image_rgb(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    let bytes = encode_image_rgb(rgb, width, height, ImageOutputFormat::from_path(path))?;
    let mut f = File::create(path)?;
    f.write_all(&bytes)?;
    f.flush()?;
    Ok(())
}

// ============================================================================
// Pure-Rust RFC 9649 Lossless WebP (RIFF / WEBP / VP8L) encoder & verifier
// ============================================================================

/// Maximum width or height encodable in a VP8L 14-bit lossless WebP header (`2^14 = 16384`).
pub const WEBP_VP8L_MAX_DIMENSION: u32 = 16_384;
/// VP8L lossless bitstream signature byte (`0x2f`).
const VP8L_SIGNATURE: u8 = 0x2f;
/// Code-length-code permutation order defined in RFC 9649 §4.1.2 (`16` follows `5`, before `6`).
const VP8L_CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Parsed lossless WebP (`VP8L`) container & bitstream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebpHeader {
    pub width: u32,
    pub height: u32,
    pub alpha_is_used: bool,
    pub version: u8,
    pub vp8l_payload_len: usize,
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream (`alpha_is_used = false`).
pub fn encode_webp_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let pixel_count = validate_webp_dims(width, height)?;
    let expected = pixel_count
        .checked_mul(3)
        .ok_or_else(|| SdxlError::Config("WebP RGB buffer size overflow".into()))?;
    if rgb.len() != expected {
        return Err(SdxlError::Config(format!(
            "invalid WebP RGB buffer: {width}x{height} expects {expected} bytes, got {}",
            rgb.len()
        )));
    }
    encode_vp8l_pixels(width, height, false, pixel_count, |i| {
        let base = i * 3;
        (rgb[base], rgb[base + 1], rgb[base + 2], 255u8)
    })
}

/// Encode interleaved 8-bit RGBA pixels (`width * height * 4` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream.
pub fn encode_webp_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let pixel_count = validate_webp_dims(width, height)?;
    let expected = pixel_count
        .checked_mul(4)
        .ok_or_else(|| SdxlError::Config("WebP RGBA buffer size overflow".into()))?;
    if rgba.len() != expected {
        return Err(SdxlError::Config(format!(
            "invalid WebP RGBA buffer: {width}x{height} expects {expected} bytes, got {}",
            rgba.len()
        )));
    }
    let alpha_is_used = rgba.as_chunks::<4>().0.iter().any(|px| px[3] != 255);
    encode_vp8l_pixels(width, height, alpha_is_used, pixel_count, |i| {
        let base = i * 4;
        (rgba[base], rgba[base + 1], rgba[base + 2], rgba[base + 3])
    })
}

fn validate_webp_dims(width: u32, height: u32) -> Result<usize> {
    if width == 0
        || height == 0
        || width > WEBP_VP8L_MAX_DIMENSION
        || height > WEBP_VP8L_MAX_DIMENSION
    {
        return Err(SdxlError::Config(format!(
            "WebP dimensions must be in 1..={WEBP_VP8L_MAX_DIMENSION}, got {width}x{height}"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| SdxlError::Config("WebP pixel count overflow".into()))
}

fn encode_vp8l_pixels(
    width: u32,
    height: u32,
    alpha_is_used: bool,
    pixel_count: usize,
    pixel_at: impl Fn(usize) -> (u8, u8, u8, u8),
) -> Result<Vec<u8>> {
    let mut g_counts = [0u32; 280];
    let mut r_counts = [0u32; 256];
    let mut b_counts = [0u32; 256];
    let mut a_counts = [0u32; 256];
    for i in 0..pixel_count {
        let (r, g, b, a) = pixel_at(i);
        g_counts[usize::from(g)] += 1;
        r_counts[usize::from(r)] += 1;
        b_counts[usize::from(b)] += 1;
        a_counts[usize::from(a)] += 1;
    }

    let mut bw = BitWriter::with_capacity(64 + pixel_count * 3);
    // VP8L 5-byte lossless header (signature + 14b width-1 + 14b height-1 + 1b alpha + 3b version=0).
    bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
    bw.write_bits(width - 1, 14);
    bw.write_bits(height - 1, 14);
    bw.write_bits(u32::from(alpha_is_used), 1);
    bw.write_bits(0, 3);

    // No transforms (0), no color cache (0), no meta prefix codes (0).
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);

    // Five prefix code groups: Green (280), Red (256), Blue (256), Alpha (256), Distance (40).
    let g_table = write_vp8l_prefix_code(&mut bw, &g_counts);
    let r_table = write_vp8l_prefix_code(&mut bw, &r_counts);
    let b_table = write_vp8l_prefix_code(&mut bw, &b_counts);
    let a_table = write_vp8l_prefix_code(&mut bw, &a_counts);
    let mut dist_counts = [0u32; 40];
    dist_counts[0] = 1;
    let _ = write_vp8l_prefix_code(&mut bw, &dist_counts);

    for i in 0..pixel_count {
        let (r, g, b, a) = pixel_at(i);
        g_table.write(&mut bw, usize::from(g));
        r_table.write(&mut bw, usize::from(r));
        b_table.write(&mut bw, usize::from(b));
        a_table.write(&mut bw, usize::from(a));
    }

    let vp8l = bw.finish();
    let pad = vp8l.len() & 1;
    let vp8l_len_u32 = u32::try_from(vp8l.len())
        .map_err(|_| SdxlError::Config("WebP VP8L payload exceeds u32 RIFF limit".into()))?;
    let riff_size = (4usize)
        .checked_add(8)
        .and_then(|n| n.checked_add(vp8l.len()))
        .and_then(|n| n.checked_add(pad))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| SdxlError::Config("WebP RIFF container exceeds u32 limit".into()))?;

    let mut out = Vec::with_capacity(20 + vp8l.len() + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&vp8l_len_u32.to_le_bytes());
    out.extend_from_slice(&vp8l);
    if pad == 1 {
        out.push(0);
    }
    Ok(out)
}

/// Validate and parse the RIFF/WEBP/VP8L header of a lossless WebP byte stream.
pub fn decode_webp_lossless_header(data: &[u8]) -> Result<WebpHeader> {
    if data.len() < 25 {
        return Err(SdxlError::Config(format!(
            "WebP buffer too short ({} bytes, minimum 25)",
            data.len()
        )));
    }
    if &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(SdxlError::Config(
            "invalid WebP container: missing RIFF/WEBP signature".into(),
        ));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let total_riff_len = riff_size
        .checked_add(8)
        .ok_or_else(|| SdxlError::Config("WebP RIFF size overflow".into()))?;
    if total_riff_len != data.len() {
        return Err(SdxlError::Config(format!(
            "invalid WebP RIFF size: header says {} bytes (+8), actual buffer is {} bytes",
            riff_size,
            data.len()
        )));
    }
    if &data[12..16] != b"VP8L" {
        return Err(SdxlError::Config(format!(
            "expected lossless VP8L chunk, found {:?}",
            &data[12..16]
        )));
    }
    let vp8l_len = u32::from_le_bytes([data[16], data[17], data[18], data[19]]) as usize;
    let pad = vp8l_len & 1;
    let chunk_end = 20usize
        .checked_add(vp8l_len)
        .and_then(|n| n.checked_add(pad))
        .ok_or_else(|| SdxlError::Config("WebP VP8L chunk length overflow".into()))?;
    if vp8l_len < 5 || chunk_end > data.len() {
        return Err(SdxlError::Config(format!(
            "invalid VP8L chunk length {vp8l_len} for buffer of {} bytes",
            data.len()
        )));
    }
    let payload = &data[20..20 + vp8l_len];
    if payload[0] != VP8L_SIGNATURE {
        return Err(SdxlError::Config(format!(
            "invalid VP8L signature byte 0x{:02x}, expected 0x{:02x}",
            payload[0], VP8L_SIGNATURE
        )));
    }
    let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let width = (bits & 0x3fff) + 1;
    let height = ((bits >> 14) & 0x3fff) + 1;
    let alpha_is_used = ((bits >> 28) & 1) != 0;
    let version = ((bits >> 29) & 0x7) as u8;
    if version != 0 {
        return Err(SdxlError::Config(format!(
            "unsupported VP8L bitstream version {version} (expected 0)"
        )));
    }
    Ok(WebpHeader {
        width,
        height,
        alpha_is_used,
        version,
        vp8l_payload_len: vp8l_len,
    })
}

/// Pure-Rust decoder for non-transformed RFC 9649 lossless WebP (`VP8L`) streams (returns
/// interleaved RGBA `[height * width * 4]` + `(width, height)` for exact round-trip verification).
pub fn decode_webp_lossless_rgba(data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    let hdr = decode_webp_lossless_header(data)?;
    let payload = &data[20..20 + hdr.vp8l_payload_len];
    let mut br = BitReader::new(&payload[5..]);

    if br.read_bits(1)? != 0 {
        return Err(SdxlError::Config(
            "decode_webp_lossless_rgba only decodes non-transformed VP8L streams".into(),
        ));
    }
    if br.read_bits(1)? != 0 {
        return Err(SdxlError::Config(
            "decode_webp_lossless_rgba does not support VP8L color cache".into(),
        ));
    }
    if br.read_bits(1)? != 0 {
        return Err(SdxlError::Config(
            "decode_webp_lossless_rgba does not support VP8L meta prefix codes".into(),
        ));
    }

    let g_dec = read_vp8l_prefix_code(&mut br, 280)?;
    let r_dec = read_vp8l_prefix_code(&mut br, 256)?;
    let b_dec = read_vp8l_prefix_code(&mut br, 256)?;
    let a_dec = read_vp8l_prefix_code(&mut br, 256)?;
    let _d_dec = read_vp8l_prefix_code(&mut br, 40)?;

    let pixel_count = (hdr.width as usize) * (hdr.height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        let g = g_dec.decode(&mut br)?;
        if g >= 256 {
            return Err(SdxlError::Config(
                "decode_webp_lossless_rgba encountered LZ77 length symbol".into(),
            ));
        }
        let r = r_dec.decode(&mut br)?;
        let b = b_dec.decode(&mut br)?;
        let a = a_dec.decode(&mut br)?;
        rgba.push(r as u8);
        rgba.push(g as u8);
        rgba.push(b as u8);
        rgba.push(a as u8);
    }
    Ok((rgba, hdr.width, hdr.height))
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.acc |= (u64::from(val) & mask) << self.bits;
        self.bits += u32::from(nbits);
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xff) as u8);
        }
        self.buf
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    fn refill(&mut self, needed: u32) {
        while self.bits < needed && self.byte_pos < self.data.len() {
            self.acc |= u64::from(self.data[self.byte_pos]) << self.bits;
            self.byte_pos += 1;
            self.bits += 8;
        }
    }

    fn read_bits(&mut self, nbits: u8) -> Result<u32> {
        let need = u32::from(nbits);
        if need == 0 {
            return Ok(0);
        }
        self.refill(need);
        if self.bits < need {
            return Err(SdxlError::Config("unexpected EOF in VP8L bitstream".into()));
        }
        let mask = (1u64 << need) - 1;
        let val = (self.acc & mask) as u32;
        self.acc >>= need;
        self.bits -= need;
        Ok(val)
    }
}

struct PrefixEncodeTable {
    codes: Vec<u32>,
    lengths: Vec<u8>,
}

impl PrefixEncodeTable {
    #[inline]
    fn write(&self, bw: &mut BitWriter, sym: usize) {
        bw.write_bits(self.codes[sym], self.lengths[sym]);
    }
}

#[inline]
fn reverse_bits(mut val: u32, nbits: u8) -> u32 {
    let mut out = 0u32;
    for _ in 0..nbits {
        out = (out << 1) | (val & 1);
        val >>= 1;
    }
    out
}

/// Build length-limited canonical Huffman code lengths (`<= max_bits`) for `counts`.
fn build_limited_huffman_lengths(counts: &[u32], max_bits: u8) -> Vec<u8> {
    let n = counts.len();
    let mut active: Vec<(usize, u64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some((s, u64::from(c))))
        .collect();
    if active.is_empty() {
        return vec![0u8; n];
    }
    if active.len() == 1 {
        let mut lens = vec![0u8; n];
        lens[active[0].0] = 1;
        return lens;
    }

    loop {
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
        let mut left = Vec::with_capacity(active.len() * 2);
        let mut right = Vec::with_capacity(active.len() * 2);
        let mut sym_of = Vec::with_capacity(active.len() * 2);
        for &(s, c) in &active {
            let id = left.len();
            left.push(usize::MAX);
            right.push(usize::MAX);
            sym_of.push(s);
            heap.push(Reverse((c, id)));
        }
        while heap.len() > 1 {
            let Reverse((w1, i1)) = heap.pop().expect("heap len > 1");
            let Reverse((w2, i2)) = heap.pop().expect("heap len > 0");
            let id = left.len();
            left.push(i1);
            right.push(i2);
            sym_of.push(usize::MAX);
            heap.push(Reverse((w1 + w2, id)));
        }
        let root = heap.pop().expect("non-empty heap").0.1;
        let mut lens = vec![0u8; n];
        let mut max_depth = 0u8;
        let mut stack = vec![(root, 0u8)];
        while let Some((node, depth)) = stack.pop() {
            if sym_of[node] != usize::MAX {
                lens[sym_of[node]] = depth;
                max_depth = max_depth.max(depth);
            } else {
                stack.push((left[node], depth + 1));
                stack.push((right[node], depth + 1));
            }
        }
        if max_depth <= max_bits {
            return lens;
        }
        // Halve weights with floor 1 until tree depth <= max_bits (uniform counts have depth <= ceil(log2(256)) = 8 <= 15).
        for (_, w) in &mut active {
            *w = ((*w + 1) >> 1).max(1);
        }
    }
}

/// Derive canonical LSB-first VP8L bit codes from `lengths`.
fn canonical_lsb_codes(lengths: &[u8], max_bits: usize) -> Vec<u32> {
    let mut bl_count = vec![0u32; max_bits + 1];
    for &l in lengths {
        if l > 0 {
            bl_count[usize::from(l)] += 1;
        }
    }
    let mut next_code = vec![0u32; max_bits + 1];
    let mut code = 0u32;
    for bits in 1..=max_bits {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut out = vec![0u32; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let msb = next_code[usize::from(l)];
            next_code[usize::from(l)] += 1;
            out[sym] = reverse_bits(msb, l);
        }
    }
    out
}

/// Write one RFC 9649 VP8L prefix code group (simple 1/2-symbol or normal Huffman) and return its
/// encoding table.
fn write_vp8l_prefix_code(bw: &mut BitWriter, counts: &[u32]) -> PrefixEncodeTable {
    let n = counts.len();
    let mut active: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some(s))
        .collect();
    if active.is_empty() {
        active.push(0);
    }

    // Simple prefix code for 1 or 2 symbols (`< 256`).
    if active.len() <= 2 && active.iter().all(|&s| s < 256) {
        bw.write_bits(1, 1); // is_simple_code = 1
        let mut codes = vec![0u32; n];
        let mut lengths = vec![0u8; n];
        let s0 = active[0];
        if active.len() == 1 {
            bw.write_bits(0, 1); // num_symbols - 1 = 0
            if s0 < 2 {
                bw.write_bits(0, 1); // is_first_8bits = 0
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1); // is_first_8bits = 1
                bw.write_bits(s0 as u32, 8);
            }
            codes[s0] = 0;
            lengths[s0] = 0;
        } else {
            let s1 = active[1];
            bw.write_bits(1, 1); // num_symbols - 1 = 1
            if s0 < 2 {
                bw.write_bits(0, 1);
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(s0 as u32, 8);
            }
            bw.write_bits(s1 as u32, 8);
            codes[s0] = 0;
            lengths[s0] = 1;
            codes[s1] = 1;
            lengths[s1] = 1;
        }
        return PrefixEncodeTable { codes, lengths };
    }

    // Normal prefix code (`is_simple_code = 0`).
    bw.write_bits(0, 1);
    let lengths = build_limited_huffman_lengths(counts, 15);
    let codes = canonical_lsb_codes(&lengths, 15);

    // Run-length encode `lengths` using RFC 9649 code-length alphabet (0..=18).
    let mut rle: Vec<(usize, u8, u32)> = Vec::with_capacity(n);
    let mut i = 0usize;
    let mut prev_nonzero = 8u8;
    while i < n {
        let len = lengths[i];
        let mut run = 1usize;
        while i + run < n && lengths[i + run] == len {
            run += 1;
        }
        if len == 0 {
            let mut rem = run;
            while rem > 0 {
                if rem >= 11 {
                    let take = rem.min(138);
                    rle.push((18, 7, (take - 11) as u32));
                    rem -= take;
                } else if rem >= 3 {
                    let take = rem.min(10);
                    rle.push((17, 3, (take - 3) as u32));
                    rem -= take;
                } else {
                    rle.push((0, 0, 0));
                    rem -= 1;
                }
            }
        } else {
            let mut rem = run;
            if len != prev_nonzero {
                rle.push((usize::from(len), 0, 0));
                prev_nonzero = len;
                rem -= 1;
            }
            while rem > 0 {
                if rem >= 3 {
                    let take = rem.min(6);
                    rle.push((16, 2, (take - 3) as u32));
                    rem -= take;
                } else {
                    rle.push((usize::from(len), 0, 0));
                    rem -= 1;
                }
            }
        }
        i += run;
    }

    let mut cl_counts = [0u32; 19];
    for &(sym, _, _) in &rle {
        cl_counts[sym] += 1;
    }
    let cl_active_count = cl_counts.iter().filter(|&&c| c > 0).count();
    let cl_lengths = build_limited_huffman_lengths(&cl_counts, 7);
    let cl_codes = canonical_lsb_codes(&cl_lengths, 7);

    let last_nonzero = VP8L_CODE_LENGTH_ORDER
        .iter()
        .rposition(|&sym| cl_lengths[sym] > 0)
        .unwrap_or(0);
    let num_code_lengths = (last_nonzero + 1).max(4);
    bw.write_bits((num_code_lengths - 4) as u32, 4);
    for &sym in &VP8L_CODE_LENGTH_ORDER[..num_code_lengths] {
        bw.write_bits(u32::from(cl_lengths[sym]), 3);
    }

    // `use_max_symbol = 0` -> read the full `alphabet_size` code lengths cleanly.
    bw.write_bits(0, 1);
    for &(sym, extra_bits, extra_val) in &rle {
        if cl_active_count > 1 {
            bw.write_bits(cl_codes[sym], cl_lengths[sym]);
        }
        if extra_bits > 0 {
            bw.write_bits(extra_val, extra_bits);
        }
    }

    PrefixEncodeTable { codes, lengths }
}

enum PrefixDecoder {
    Single(usize),
    Canonical {
        max_len: usize,
        /// Per bit-length `l`: `(first_msb_code, symbols_in_order)`
        by_len: Vec<(u32, Vec<usize>)>,
    },
}

impl PrefixDecoder {
    fn from_lengths(lengths: &[u8], max_bits: usize) -> Result<Self> {
        let active: Vec<usize> = lengths
            .iter()
            .enumerate()
            .filter_map(|(s, &l)| (l > 0).then_some(s))
            .collect();
        if active.is_empty() {
            return Err(SdxlError::Config("empty VP8L Huffman table".into()));
        }
        if active.len() == 1 {
            return Ok(Self::Single(active[0]));
        }

        let mut by_len: Vec<(u32, Vec<usize>)> = vec![(0, Vec::new()); max_bits + 1];
        let mut max_len = 0usize;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let lu = usize::from(l);
                if lu > max_bits {
                    return Err(SdxlError::Config(format!(
                        "VP8L code length {lu} exceeds max_bits {max_bits}"
                    )));
                }
                by_len[lu].1.push(sym);
                max_len = max_len.max(lu);
            }
        }
        let mut code = 0u32;
        for bits in 1..=max_len {
            code = (code + by_len[bits - 1].1.len() as u32) << 1;
            by_len[bits].0 = code;
        }
        Ok(Self::Canonical { max_len, by_len })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<usize> {
        match self {
            Self::Single(sym) => Ok(*sym),
            Self::Canonical { max_len, by_len } => {
                let mut code = 0u32;
                for (first, syms) in by_len.iter().take(*max_len + 1).skip(1) {
                    code = (code << 1) | br.read_bits(1)?;
                    if !syms.is_empty() && code >= *first {
                        let offset = (code - *first) as usize;
                        if offset < syms.len() {
                            return Ok(syms[offset]);
                        }
                    }
                }
                Err(SdxlError::Config("invalid VP8L Huffman code in bitstream".into()))
            }
        }
    }
}

fn read_vp8l_prefix_code(br: &mut BitReader<'_>, alphabet_size: usize) -> Result<PrefixDecoder> {
    let is_simple = br.read_bits(1)?;
    if is_simple == 1 {
        let num_symbols_m1 = br.read_bits(1)?;
        let is_first_8bits = br.read_bits(1)?;
        let sym0 = br.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as usize;
        if num_symbols_m1 == 0 {
            return Ok(PrefixDecoder::Single(sym0));
        }
        let sym1 = br.read_bits(8)? as usize;
        let mut by_len = vec![(0u32, Vec::new()); 2];
        by_len[1] = (0, vec![sym0, sym1]);
        return Ok(PrefixDecoder::Canonical { max_len: 1, by_len });
    }

    let num_code_lengths = (br.read_bits(4)? as usize) + 4;
    if num_code_lengths > VP8L_CODE_LENGTH_ORDER.len() {
        return Err(SdxlError::Config(format!(
            "invalid VP8L num_code_lengths {num_code_lengths}"
        )));
    }
    let mut cl_lengths = [0u8; 19];
    for &sym in &VP8L_CODE_LENGTH_ORDER[..num_code_lengths] {
        cl_lengths[sym] = br.read_bits(3)? as u8;
    }
    let cl_dec = PrefixDecoder::from_lengths(&cl_lengths, 7)?;

    let max_symbol = if br.read_bits(1)? == 1 {
        let length_nbits = 2 + 2 * (br.read_bits(3)? as u8);
        let ms = (br.read_bits(length_nbits)? as usize) + 2;
        if ms > alphabet_size {
            return Err(SdxlError::Config(format!(
                "VP8L max_symbol {ms} exceeds alphabet size {alphabet_size}"
            )));
        }
        ms
    } else {
        alphabet_size
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut prev_nonzero = 8u8;
    let mut idx = 0usize;
    let mut rem_tokens = max_symbol;
    while idx < alphabet_size && rem_tokens > 0 {
        rem_tokens -= 1;
        let code = cl_dec.decode(br)?;
        match code {
            0..=15 => {
                lengths[idx] = code as u8;
                if code > 0 {
                    prev_nonzero = code as u8;
                }
                idx += 1;
            }
            16 => {
                let repeat = (br.read_bits(2)? as usize) + 3;
                if idx + repeat > alphabet_size {
                    return Err(SdxlError::Config("VP8L code-length repeat 16 overflow".into()));
                }
                for _ in 0..repeat {
                    lengths[idx] = prev_nonzero;
                    idx += 1;
                }
            }
            17 => {
                let repeat = (br.read_bits(3)? as usize) + 3;
                if idx + repeat > alphabet_size {
                    return Err(SdxlError::Config("VP8L code-length repeat 17 overflow".into()));
                }
                idx += repeat;
            }
            18 => {
                let repeat = (br.read_bits(7)? as usize) + 11;
                if idx + repeat > alphabet_size {
                    return Err(SdxlError::Config("VP8L code-length repeat 18 overflow".into()));
                }
                idx += repeat;
            }
            other => {
                return Err(SdxlError::Config(format!(
                    "unexpected VP8L code-length symbol {other}"
                )));
            }
        }
    }
    PrefixDecoder::from_lengths(&lengths, 15)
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

#[cfg(test)]
mod webp_tests {
    use super::*;

    #[test]
    fn lossless_webp_header_and_pixel_round_trip_across_patterns() {
        // 1. 1x1 solid color (1-symbol simple codes across all channels)
        let rgb_1x1 = [42u8, 128, 250];
        let w1 = encode_webp_rgb(&rgb_1x1, 1, 1).unwrap();
        assert_eq!(&w1[0..4], b"RIFF");
        assert_eq!(&w1[8..12], b"WEBP");
        assert_eq!(&w1[12..16], b"VP8L");
        let h1 = decode_webp_lossless_header(&w1).unwrap();
        assert_eq!((h1.width, h1.height, h1.alpha_is_used, h1.version), (1, 1, false, 0));
        let (dec1, dw1, dh1) = decode_webp_lossless_rgba(&w1).unwrap();
        assert_eq!((dw1, dh1), (1, 1));
        assert_eq!(dec1, vec![42, 128, 250, 255]);

        // 2. 2-color checkerboard (2-symbol simple codes)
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

        // 3. Full 256-value ramp (16x16, exercises normal Huffman codes with uniform 8-bit lengths
        //    and all 256 literal byte values!)
        let mut rgb_256 = Vec::with_capacity(16 * 16 * 3);
        for i in 0..256usize {
            rgb_256.push(i as u8);
            rgb_256.push((255 - i) as u8);
            rgb_256.push(((i * 7) & 0xff) as u8);
        }
        let w256 = encode_webp_rgb(&rgb_256, 16, 16).unwrap();
        let h256 = decode_webp_lossless_header(&w256).unwrap();
        assert_eq!((h256.width, h256.height, h256.alpha_is_used), (16, 16, false));
        let (dec256, dw256, dh256) = decode_webp_lossless_rgba(&w256).unwrap();
        assert_eq!((dw256, dh256), (16, 16));
        for i in 0..256 {
            assert_eq!(&dec256[i * 4..i * 4 + 3], &rgb_256[i * 3..i * 3 + 3]);
            assert_eq!(dec256[i * 4 + 3], 255);
        }

        // 4. Skewed non-square RGBA with alpha channel (17x13, exercises multi-depth Huffman + alpha)
        let (rw, rh) = (17u32, 13u32);
        let mut rgba = Vec::with_capacity((rw * rh * 4) as usize);
        let mut st = 0x1234_5678_9abc_def0_u64;
        for i in 0..(rw * rh) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = if i % 5 == 0 { 12 } else { ((st >> 40) & 0xff) as u8 };
            let g = ((st >> 32) & 0xff) as u8;
            let b = ((st >> 24) & 0xff) as u8;
            let a = if i % 3 == 0 { 128 } else { 255 };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
        let w_rgba = encode_webp_rgba(&rgba, rw, rh).unwrap();
        let h_rgba = decode_webp_lossless_header(&w_rgba).unwrap();
        assert_eq!((h_rgba.width, h_rgba.height, h_rgba.alpha_is_used), (rw, rh, true));
        let (dec_rgba, dw_rgba, dh_rgba) = decode_webp_lossless_rgba(&w_rgba).unwrap();
        assert_eq!((dw_rgba, dh_rgba), (rw, rh));
        assert_eq!(dec_rgba, rgba);

        // 5. ImageOutputFormat dispatch & invalid dimensions rejection
        assert_eq!(ImageOutputFormat::from_path(Path::new("out.webp")), ImageOutputFormat::Webp);
        assert_eq!(ImageOutputFormat::from_path(Path::new("out.png")), ImageOutputFormat::Png);
        assert_eq!(ImageOutputFormat::from_path(Path::new("out.ppm")), ImageOutputFormat::Ppm);
        let via_fmt = encode_image_rgb(&rgb_1x1, 1, 1, ImageOutputFormat::Webp).unwrap();
        assert_eq!(via_fmt, w1);

        assert!(encode_webp_rgb(&[], 0, 1).is_err());
        assert!(encode_webp_rgb(&[0; 3], WEBP_VP8L_MAX_DIMENSION + 1, 1).is_err());
        assert!(decode_webp_lossless_header(b"NOT_A_WEBP_HEADER_AT_ALL_0000").is_err());

        // 6. Adversarial u32::MAX RIFF / VP8L lengths fail cleanly without integer overflow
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
