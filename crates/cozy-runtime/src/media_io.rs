//! Shared pure-Rust media encoding/decoding & IPC progress callback helpers across
//! `cozy-runtime` Tier-1 model handlers (`qwen-image-2`, `ltx-2-5`, `minimax-h3-image`,
//! `orbit`, `upscale-dat2`, `birefnet`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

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

/// Image input source supporting TensorD `Invoke.inputs` paths, inline RGB24, inline RGBA32,
/// and base64 / data-URI encoded image files (PNG/JPEG/WebP/PPM).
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
    InlineEncoded(Vec<u8>),
}

impl ImageInputSource {
    /// Parse an image input from a JSON string (file path, `Invoke.inputs` key, or
    /// `data:image/...;base64,...` data URI) or object (`path`, `asset_ref`, `rgb_base64`,
    /// `rgba_base64`, `base64`, `image_base64`, `data_uri`, or `url`).
    pub fn from_json(
        val: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
        field_name: &str,
    ) -> std::result::Result<Self, String> {
        if let Some(s) = val.as_str() {
            if s.trim().is_empty() {
                return Err(format!("`{field_name}` path must not be empty"));
            }
            if let Some(encoded) = try_decode_image_data_uri(s, field_name)? {
                return Ok(Self::InlineEncoded(encoded));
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
        if let Some(raw_b64) = obj
            .get("base64")
            .or_else(|| obj.get("image_base64"))
            .or_else(|| obj.get("data_uri"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            let bytes = if let Some(decoded) = try_decode_image_data_uri(raw_b64, field_name)? {
                decoded
            } else {
                decode_base64(raw_b64)
                    .map_err(|e| format!("invalid `{field_name}` base64 payload: {e}"))?
            };
            if bytes.is_empty() {
                return Err(format!("`{field_name}` base64 payload is empty"));
            }
            return Ok(Self::InlineEncoded(bytes));
        }
        if let Some(url) = obj.get("url").and_then(Value::as_str)
            && let Some(decoded) = try_decode_image_data_uri(url, field_name)?
        {
            return Ok(Self::InlineEncoded(decoded));
        }
        let path_str = obj
            .get("path")
            .or_else(|| obj.get("asset_ref"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "`{field_name}` object requires `path`, `asset_ref`, `rgb_base64`, `rgba_base64`, `base64`, or `data_uri`"
                )
            })?;
        if let Some(decoded) = try_decode_image_data_uri(path_str, field_name)? {
            return Ok(Self::InlineEncoded(decoded));
        }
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
            Self::InlineEncoded(bytes) => decode_encoded_bytes_rgba(bytes),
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
            Self::InlineEncoded(bytes) => decode_encoded_bytes_rgb(bytes),
            Self::Path(path) => decode_file_rgb(path),
        }
    }
}

fn try_decode_image_data_uri(
    raw: &str,
    field_name: &str,
) -> std::result::Result<Option<Vec<u8>>, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("data:image/") {
        return Ok(None);
    }
    let Some((header, body)) = trimmed.split_once(',') else {
        return Err(format!("`{field_name}` data URI missing ',' delimiter"));
    };
    if !header.to_ascii_lowercase().ends_with(";base64") {
        return Err(format!(
            "`{field_name}` data URI must use `;base64` encoding"
        ));
    }
    let bytes = decode_base64(body)
        .map_err(|e| format!("invalid `{field_name}` data URI base64 payload: {e}"))?;
    if bytes.is_empty() {
        return Err(format!("`{field_name}` data URI payload is empty"));
    }
    Ok(Some(bytes))
}

fn decode_encoded_bytes_with_temp<F>(bytes: &[u8], decode_fn: F) -> Result<(u32, u32, Vec<u8>)>
where
    F: FnOnce(&Path) -> Result<(u32, u32, Vec<u8>)>,
{
    use std::io::Write as _;
    use std::sync::atomic::AtomicU64;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let ext = if bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
        "png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else {
        "img"
    };

    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let mut created: Option<(TempFileGuard, std::fs::File)> = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let candidate = dir.join(format!("cozy_runtime_inline_img_{pid}_{nanos:x}_{seq}.{ext}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                created = Some((TempFileGuard(candidate), file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Error::Config(format!(
                    "failed to stage inline image buffer for decoding: {e}"
                )));
            }
        }
    }
    let (guard, mut file) = created.ok_or_else(|| {
        Error::Config("failed to allocate unique temp file for inline image decoding".into())
    })?;
    file.write_all(bytes).map_err(|e| {
        Error::Config(format!(
            "failed to write inline image buffer for decoding: {e}"
        ))
    })?;
    file.flush().map_err(|e| {
        Error::Config(format!(
            "failed to flush inline image buffer for decoding: {e}"
        ))
    })?;
    drop(file);
    decode_fn(&guard.0)
}

fn decode_encoded_bytes_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if let Some(ppm) = strassen_media::image::try_decode_ppm_p6(bytes) {
        return Ok(ppm);
    }
    if bytes.len() >= 12
        && &bytes[0..4] == b"RIFF"
        && &bytes[8..12] == b"WEBP"
        && let Ok((rgba, w, h)) = strassen_media::image::decode_webp_lossless_rgba(bytes)
    {
        let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
        for px in rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        return Ok((w, h, rgb));
    }
    decode_encoded_bytes_with_temp(bytes, decode_file_rgb)
}

fn decode_encoded_bytes_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.len() >= 12
        && &bytes[0..4] == b"RIFF"
        && &bytes[8..12] == b"WEBP"
        && let Ok((rgba, w, h)) = strassen_media::image::decode_webp_lossless_rgba(bytes)
    {
        return Ok((w, h, rgba));
    }
    if let Some((w, h, rgb)) = strassen_media::image::try_decode_ppm_p6(bytes) {
        let mut rgba = Vec::with_capacity((rgb.len() / 3) * 4);
        for px in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        return Ok((w, h, rgba));
    }
    decode_encoded_bytes_with_temp(bytes, decode_file_rgba)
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
    strassen_media::image::decode_image_file_rgba(path)
        .map_err(|e| Error::Config(format!("failed to decode RGBA image {:?}: {e}", path)))
}

fn decode_file_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    strassen_media::image::decode_image_file_rgb(path)
        .map_err(|e| Error::Config(format!("failed to decode RGB image {:?}: {e}", path)))
}

/// Pure-Rust 8-bit RGBA PNG encoder (`color_type = 6`, zlib IDAT, IEEE-802.3 CRC32).
pub fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    strassen_media::image::encode_png_rgba(rgba, width, height)
        .map_err(|e| Error::Config(e.to_string()))
}

/// Encode RGB8 pixels in the requested [`ImageFormat`] (`png` or lossless `webp`).
pub fn encode_rgb_with_format(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => strassen_media::image::encode_png_rgb(rgb, width, height)
            .map_err(|e| Error::Kernel(e.to_string())),
        ImageFormat::Webp => strassen_media::image::encode_webp_rgb(rgb, width, height)
            .map_err(|e| Error::Kernel(e.to_string())),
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
        ImageFormat::Webp => strassen_media::image::encode_webp_rgba(rgba, width, height)
            .map_err(|e| Error::Kernel(e.to_string())),
    }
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
