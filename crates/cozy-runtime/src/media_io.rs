//! Shared pure-Rust media encoding/decoding & IPC progress callback helpers across
//! `cozy-runtime` Tier-1 model handlers (`qwen-image-2`, `ltx-2-5`, `minimax-h3-image`,
//! `orbit`, `upscale-dat2`, `birefnet`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use serde_json::Value;
use strassen::model::RunCallbacks;
use strassen::{Error, Result};

use crate::llm_client::decode_base64;
use crate::server::send_progress_frame;

/// Output image container format requested by a client payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFormat {
    #[default]
    Png,
    Webp,
}

impl ImageFormat {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "png" | "image/png" => Ok(Self::Png),
            "webp" | "image/webp" => Ok(Self::Webp),
            other => Err(format!(
                "unsupported `output_format` {other:?} (expected `png` or `webp`)"
            )),
        }
    }

    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }
}

/// Image input source supporting TensorD `Invoke.inputs` paths, inline RGB24, and inline RGBA32.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageInputSource {
    Path(PathBuf),
    InlineRgb {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    InlineRgba {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
}

impl ImageInputSource {
    /// Parse an image input from a JSON string or object (`path`, `asset_ref`, `rgb_base64`, `rgba_base64`).
    pub fn from_json(
        val: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
        field_name: &str,
    ) -> std::result::Result<Self, String> {
        if let Some(s) = val.as_str() {
            if s.trim().is_empty() {
                return Err(format!("`{field_name}` path must not be empty"));
            }
            if let Some(mapped) = inputs_map.get(s) {
                return Ok(Self::Path(mapped.clone()));
            }
            return Ok(Self::Path(PathBuf::from(s)));
        }
        let obj = val.as_object().ok_or_else(|| {
            format!("`{field_name}` must be a path string or JSON object")
        })?;
        if let Some(b64) = obj.get("rgba_base64").and_then(Value::as_str) {
            let width = parse_dim(obj, "width", field_name)?;
            let height = parse_dim(obj, "height", field_name)?;
            let rgba = decode_base64(b64)
                .map_err(|e| format!("invalid `{field_name}.rgba_base64`: {e}"))?;
            let expected = (width as usize) * (height as usize) * 4;
            if rgba.len() != expected {
                return Err(format!(
                    "`{field_name}` rgba_base64 bytes ({}) != {width}x{height}x4 ({expected})",
                    rgba.len()
                ));
            }
            return Ok(Self::InlineRgba {
                width,
                height,
                rgba,
            });
        }
        if let Some(b64) = obj.get("rgb_base64").and_then(Value::as_str) {
            let width = parse_dim(obj, "width", field_name)?;
            let height = parse_dim(obj, "height", field_name)?;
            let rgb = decode_base64(b64)
                .map_err(|e| format!("invalid `{field_name}.rgb_base64`: {e}"))?;
            let expected = (width as usize) * (height as usize) * 3;
            if rgb.len() != expected {
                return Err(format!(
                    "`{field_name}` rgb_base64 bytes ({}) != {width}x{height}x3 ({expected})",
                    rgb.len()
                ));
            }
            return Ok(Self::InlineRgb { width, height, rgb });
        }
        let path_str = obj
            .get("path")
            .or_else(|| obj.get("asset_ref"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "`{field_name}` object requires `path`, `asset_ref`, `rgb_base64`, or `rgba_base64`"
                )
            })?;
        if let Some(mapped) = inputs_map.get(path_str) {
            return Ok(Self::Path(mapped.clone()));
        }
        Ok(Self::Path(PathBuf::from(path_str)))
    }

    /// Resolve an asset reference path against TensorD's `Invoke.inputs` map.
    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Self::Path(p) = self
            && let Some(key) = p.to_str()
            && let Some(mapped) = inputs_map.get(key)
        {
            *p = mapped.clone();
        }
    }

    /// Decode to `(width, height, rgba8)` bytes.
    pub fn decode_rgba(&self) -> Result<(u32, u32, Vec<u8>)> {
        match self {
            Self::InlineRgba {
                width,
                height,
                rgba,
            } => Ok((*width, *height, rgba.clone())),
            Self::InlineRgb { width, height, rgb } => {
                let mut rgba = Vec::with_capacity((rgb.len() / 3) * 4);
                for px in rgb.as_chunks::<3>().0 {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                Ok((*width, *height, rgba))
            }
            Self::Path(path) => decode_file_rgba(path),
        }
    }

    /// Decode to `(width, height, rgb8)` bytes (dropping alpha if present).
    pub fn decode_rgb(&self) -> Result<(u32, u32, Vec<u8>)> {
        match self {
            Self::InlineRgb { width, height, rgb } => Ok((*width, *height, rgb.clone())),
            Self::InlineRgba {
                width,
                height,
                rgba,
            } => {
                let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
                for px in rgba.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&px[..3]);
                }
                Ok((*width, *height, rgb))
            }
            Self::Path(path) => decode_file_rgb(path),
        }
    }
}

fn parse_dim(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    field_name: &str,
) -> std::result::Result<u32, String> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("inline `{field_name}` requires positive integer `{key}`"))?;
    Ok(v)
}

fn decode_file_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    // Fast pure-Rust path for lossless VP8L WebP files.
    if let Ok(raw) = std::fs::read(path)
        && raw.len() >= 12
        && &raw[0..4] == b"RIFF"
        && &raw[8..12] == b"WEBP"
        && let Ok((rgba, w, h)) = sdxl::png::decode_webp_lossless_rgba(&raw)
    {
        return Ok((w, h, rgba));
    }
    let probe = minimax_h3::mux::Mp4Reader::probe(path)
        .map_err(|e| Error::Config(format!("failed to probe image {:?}: {e}", path)))?;
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
        .output()?;
    if !out.status.success() {
        return Err(Error::Config(format!(
            "ffmpeg RGBA decode failed for {:?}: {}",
            path,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let expected = (probe.width as usize) * (probe.height as usize) * 4;
    if out.stdout.len() != expected {
        return Err(Error::Config(format!(
            "decoded RGBA bytes ({}) != {}x{}x4 ({expected}) for {:?}",
            out.stdout.len(),
            probe.width,
            probe.height,
            path
        )));
    }
    Ok((probe.width, probe.height, out.stdout))
}

fn decode_file_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    if let Ok(raw) = std::fs::read(path)
        && raw.len() >= 12
        && &raw[0..4] == b"RIFF"
        && &raw[8..12] == b"WEBP"
        && let Ok((rgba, w, h)) = sdxl::png::decode_webp_lossless_rgba(&raw)
    {
        let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
        for px in rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        return Ok((w, h, rgb));
    }
    let probe = minimax_h3::mux::Mp4Reader::probe(path)
        .map_err(|e| Error::Config(format!("failed to probe image {:?}: {e}", path)))?;
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()?;
    if !out.status.success() {
        return Err(Error::Config(format!(
            "ffmpeg RGB decode failed for {:?}: {}",
            path,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let expected = (probe.width as usize) * (probe.height as usize) * 3;
    if out.stdout.len() != expected {
        return Err(Error::Config(format!(
            "decoded RGB bytes ({}) != {}x{}x3 ({expected}) for {:?}",
            out.stdout.len(),
            probe.width,
            probe.height,
            path
        )));
    }
    Ok((probe.width, probe.height, out.stdout))
}

/// Pure-Rust 8-bit RGBA PNG encoder (`color_type = 6`, zlib IDAT, IEEE-802.3 CRC32).
pub fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| Error::Config("RGBA PNG row byte count overflow".into()))?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| Error::Config("RGBA PNG total byte count overflow".into()))?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(Error::Config(format!(
            "invalid PNG RGBA buffer: {width}x{height} expects {expected} bytes, got {}",
            rgba.len()
        )));
    }

    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw_scanlines.push(0u8);
        raw_scanlines.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw_scanlines)?;
    let compressed = encoder.finish()?;

    let mut out = Vec::with_capacity(64 + compressed.len());
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit_depth = 8
    ihdr[9] = 6; // color_type = 6 (RGBA)
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &compressed);
    write_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encode RGB8 pixels in the requested [`ImageFormat`] (`png` or lossless `webp`).
pub fn encode_rgb_with_format(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => {
            sdxl::png::encode_png_rgb(rgb, width, height).map_err(|e| Error::Kernel(e.to_string()))
        }
        ImageFormat::Webp => {
            sdxl::png::encode_webp_rgb(rgb, width, height).map_err(|e| Error::Kernel(e.to_string()))
        }
    }
}

/// Encode RGBA8 pixels in the requested [`ImageFormat`] (`png` RGBA or lossless `webp` RGBA).
pub fn encode_rgba_with_format(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => encode_png_rgba(rgba, width, height),
        ImageFormat::Webp => sdxl::png::encode_webp_rgba(rgba, width, height)
            .map_err(|e| Error::Kernel(e.to_string())),
    }
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = 0xffff_ffff_u32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

/// Bridge `strassen::model::RunCallbacks` to TensorD `Event::Progress` IPC frames + cooperative
/// cancellation.
pub(crate) struct IpcStepCallbacks<'a, W: Write + Send> {
    request_id: String,
    stage: &'static str,
    step_offset: u64,
    total_override: Option<u64>,
    cancel: Arc<AtomicBool>,
    writer: &'a mut W,
    last_step_at: Instant,
    io_error: Option<std::io::Error>,
}

impl<'a, W: Write + Send> IpcStepCallbacks<'a, W> {
    pub(crate) fn new(
        request_id: impl Into<String>,
        stage: &'static str,
        step_offset: u64,
        total_override: Option<u64>,
        cancel: Arc<AtomicBool>,
        writer: &'a mut W,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            stage,
            step_offset,
            total_override,
            cancel,
            writer,
            last_step_at: Instant::now(),
            io_error: None,
        }
    }

    pub(crate) fn take_io_error(&mut self) -> Option<std::io::Error> {
        self.io_error.take()
    }
}

impl<W: Write + Send> RunCallbacks for IpcStepCallbacks<'_, W> {
    fn on_progress(&mut self, step: usize, total_steps: usize, _sigma: f64) {
        if self.io_error.is_some() || self.cancel.load(Ordering::Acquire) {
            return;
        }
        let step_ms = self.last_step_at.elapsed().as_secs_f64() * 1000.0;
        self.last_step_at = Instant::now();
        let pos = self.step_offset + (step as u64);
        let total = self.total_override.unwrap_or(total_steps.max(1) as u64);
        if let Err(err) = send_progress_frame(
            self.writer,
            &self.request_id,
            self.stage,
            pos,
            total,
            step_ms,
            pos,
        ) {
            self.io_error = Some(err);
            self.cancel.store(true, Ordering::Release);
        }
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_rgba_png_and_decodes_inline_sources() {
        let rgba = vec![255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 255, 255, 255, 255];
        let png = encode_png_rgba(&rgba, 2, 2).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(png[25], 6); // RGBA color type

        let webp = encode_rgba_with_format(&rgba, 2, 2, ImageFormat::Webp).unwrap();
        let (decoded, w, h) = sdxl::png::decode_webp_lossless_rgba(&webp).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(decoded, rgba);

        // Inline RGB -> RGBA round-trip.
        let src = ImageInputSource::InlineRgb {
            width: 2,
            height: 1,
            rgb: vec![10, 20, 30, 40, 50, 60],
        };
        let (dw, dh, drgba) = src.decode_rgba().unwrap();
        assert_eq!((dw, dh), (2, 1));
        assert_eq!(drgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
    }
}
