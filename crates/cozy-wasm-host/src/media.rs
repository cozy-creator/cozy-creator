//! Bounded host-managed media table backing `cozy:media/ops@0.2.0` via `strassen-media`.
//!
//! Pixel and audio buffers stay in host memory behind native Component Model RAII resources
//! (`resource image` and `resource audio`) with pre-decode header bounds checking to reject
//! decompression / allocation bombs before allocating pixel/sample buffers.

use std::collections::BTreeMap;

use strassen_media::{
    CropRegion, RoundingMode, crop_rgb_u8, decode_webp_lossless_header, decode_webp_lossless_rgba,
    encode_png_rgb, encode_ppm_rgb, encode_webp_rgb, resize_bilinear_rgb8, resize_lanczos3_rgb8,
    try_decode_ppm_p6, try_decode_wav_stereo_f32,
};

/// Maximum number of live opaque media handles per Wasm store.
pub const MAX_MEDIA_HANDLES: usize = 64;
/// Maximum size in bytes of a single decoded image or audio buffer in host media memory (32 MiB).
pub const MAX_MEDIA_BUFFER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum aggregate decoded media bytes held simultaneously in one Wasm store (128 MiB).
pub const MAX_TOTAL_MEDIA_BYTES: usize = 128 * 1024 * 1024;
/// Maximum image width or height accepted by `cozy:media/ops@0.2.0`.
pub const MAX_MEDIA_DIMENSION: u32 = 8192;

/// Metadata returned by `cozy:media/ops@0.2.0.image-meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaImageInfo {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
}

/// Metadata returned by `cozy:media/ops@0.2.0.audio-meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaAudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

struct DecodedImage {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

struct DecodedAudio {
    sample_rate: u32,
    left: Vec<f32>,
    right: Vec<f32>,
}

/// Bounded per-store table backing `cozy:media/ops@0.2.0` native RAII resources via `strassen-media`.
pub struct MediaHandleTable {
    next_handle: u32,
    images: BTreeMap<u32, DecodedImage>,
    audios: BTreeMap<u32, DecodedAudio>,
    total_bytes: usize,
}

impl Default for MediaHandleTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaHandleTable {
    pub fn new() -> Self {
        Self {
            next_handle: 1,
            images: BTreeMap::new(),
            audios: BTreeMap::new(),
            total_bytes: 0,
        }
    }

    /// Number of currently live decoded image + audio resources.
    pub fn live_handle_count(&self) -> usize {
        self.images.len().saturating_add(self.audios.len())
    }

    /// Current aggregate host memory held across all live media resources.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn alloc_handle(&mut self) -> Result<u32, String> {
        if self.live_handle_count() >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.checked_add(1).ok_or_else(|| {
            "media_handle_overflow: exhausted opaque media handle space".to_owned()
        })?;
        Ok(handle)
    }

    fn reserve_bytes(&mut self, bytes: usize) -> Result<(), String> {
        if bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded buffer {bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let next = self.total_bytes.saturating_add(bytes);
        if next > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: aggregate media buffers {next} bytes exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        self.total_bytes = next;
        Ok(())
    }

    fn check_image_budget(
        &self,
        width: u32,
        height: u32,
        decode_channels: usize,
    ) -> Result<usize, String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "decode_image: dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        if self.live_handle_count() >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let decode_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(decode_channels))
            .ok_or_else(|| "decode_image: pixel buffer size overflow".to_owned())?;
        if decode_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded image {width}x{height} ({decode_bytes} bytes) exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let rgb_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| "decode_image: RGB buffer size overflow".to_owned())?;
        if self.total_bytes.saturating_add(rgb_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: decoded image would exceed {MAX_TOTAL_MEDIA_BYTES} byte aggregate media limit"
            ));
        }
        Ok(rgb_bytes)
    }

    pub fn decode_image(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() {
            return Err("decode_image: empty image payload".into());
        }
        if bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "decode_image: encoded payload {} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit",
                bytes.len()
            ));
        }
        let (width, height, rgb) = if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            let (w, h) = precheck_png_header(bytes)?;
            let _ = self.check_image_budget(w, h, 4)?;
            strassen_media::image::try_decode_png(bytes, false)
                .ok_or_else(|| "decode_image: unsupported or corrupt PNG payload".to_owned())?
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            let header = decode_webp_lossless_header(bytes)
                .map_err(|e| format!("decode_image (webp header): {e}"))?;
            let _ = self.check_image_budget(header.width, header.height, 4)?;
            let (rgba, w, h) = decode_webp_lossless_rgba(bytes)
                .map_err(|e| format!("decode_image (webp): {e}"))?;
            (
                w,
                h,
                strassen_media::image::composite_rgba8_over_white_in_place(rgba),
            )
        } else if bytes.starts_with(b"P6") {
            let (w, h) = precheck_ppm_header(bytes)?;
            let _ = self.check_image_budget(w, h, 3)?;
            try_decode_ppm_p6(bytes)
                .ok_or_else(|| "decode_image: corrupt PPM P6 payload".to_owned())?
        } else {
            return Err(
                "decode_image: unsupported image format (expected 8-bit PNG, lossless WebP, or PPM P6)"
                    .into(),
            );
        };
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "decode_image: dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        self.reserve_bytes(rgb.len())?;
        let handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(rgb.len());
                return Err(e);
            }
        };
        self.images
            .insert(handle, DecodedImage { width, height, rgb });
        Ok(handle)
    }

    pub fn image_meta(&self, handle: u32) -> Result<MediaImageInfo, String> {
        let img = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        Ok(MediaImageInfo {
            width: img.width,
            height: img.height,
            channels: 3,
        })
    }

    pub fn resize_image(
        &mut self,
        handle: u32,
        width: u32,
        height: u32,
        filter: &str,
    ) -> Result<u32, String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "resize_image: target dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        let dst_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "resize_image: target buffer size overflow".to_owned())?;
        if dst_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "resize_image: target buffer {dst_bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        if self.total_bytes.saturating_add(dst_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: resize target would exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        let src = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        let resized = match filter.trim().to_ascii_lowercase().as_str() {
            "" | "lanczos" | "lanczos3" => resize_lanczos3_rgb8(
                &src.rgb,
                src.width as usize,
                src.height as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            ),
            "bilinear" => resize_bilinear_rgb8(
                &src.rgb,
                src.width as usize,
                src.height as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            ),
            other => {
                return Err(format!(
                    "resize_image: unsupported filter {other:?} (expected lanczos3 or bilinear)"
                ));
            }
        }
        .map_err(|e| format!("resize_image: {e}"))?;
        self.reserve_bytes(resized.len())?;
        let new_handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(resized.len());
                return Err(e);
            }
        };
        self.images.insert(
            new_handle,
            DecodedImage {
                width,
                height,
                rgb: resized,
            },
        );
        Ok(new_handle)
    }

    pub fn crop_image(
        &mut self,
        handle: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<u32, String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "crop_image: dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        let x_end = x
            .checked_add(width)
            .ok_or_else(|| format!("crop_image: x + width overflow ({x} + {width})"))?;
        let y_end = y
            .checked_add(height)
            .ok_or_else(|| format!("crop_image: y + height overflow ({y} + {height})"))?;
        let dst_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "crop_image: target buffer size overflow".to_owned())?;
        if dst_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "crop_image: target buffer {dst_bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        if self.total_bytes.saturating_add(dst_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: crop target would exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        if self.live_handle_count() >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let src = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        if x_end > src.width || y_end > src.height {
            return Err(format!(
                "crop_image: region ({x},{y})+{width}x{height} exceeds source dimensions {}x{}",
                src.width, src.height
            ));
        }
        let cropped = crop_rgb_u8(
            &src.rgb,
            src.width as usize,
            src.height as usize,
            CropRegion {
                x: x as usize,
                y: y as usize,
                width: width as usize,
                height: height as usize,
            },
        )
        .map_err(|e| format!("crop_image: {e}"))?;
        self.reserve_bytes(cropped.len())?;
        let new_handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(cropped.len());
                return Err(e);
            }
        };
        self.images.insert(
            new_handle,
            DecodedImage {
                width,
                height,
                rgb: cropped,
            },
        );
        Ok(new_handle)
    }

    pub fn encode_image(&self, handle: u32, format: &str) -> Result<Vec<u8>, String> {
        let img = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        match format.trim().to_ascii_lowercase().as_str() {
            "" | "png" => encode_png_rgb(&img.rgb, img.width, img.height),
            "webp" => encode_webp_rgb(&img.rgb, img.width, img.height),
            "ppm" => encode_ppm_rgb(&img.rgb, img.width, img.height),
            other => {
                return Err(format!(
                    "encode_image: unsupported format {other:?} (expected png, webp, or ppm)"
                ));
            }
        }
        .map_err(|e| format!("encode_image: {e}"))
    }

    pub fn drop_image(&mut self, handle: u32) {
        if let Some(img) = self.images.remove(&handle) {
            self.total_bytes = self.total_bytes.saturating_sub(img.rgb.len());
        }
    }

    pub fn decode_audio(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() {
            return Err("decode_audio: empty audio payload".into());
        }
        if bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "decode_audio: encoded payload {} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit",
                bytes.len()
            ));
        }
        if self.live_handle_count() >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let (sample_rate, estimated_bytes) = precheck_wav_header(bytes)?;
        if estimated_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded audio {estimated_bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        if self.total_bytes.saturating_add(estimated_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: decoded audio would exceed {MAX_TOTAL_MEDIA_BYTES} byte aggregate media limit"
            ));
        }
        let (left, right) = try_decode_wav_stereo_f32(bytes).ok_or_else(|| {
            "decode_audio: unsupported audio format (expected uncompressed RIFF/WAVE PCM16 or float32)"
                .to_owned()
        })?;
        let byte_len = (left.len().saturating_add(right.len())).saturating_mul(4);
        self.reserve_bytes(byte_len)?;
        let handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(byte_len);
                return Err(e);
            }
        };
        self.audios.insert(
            handle,
            DecodedAudio {
                sample_rate,
                left,
                right,
            },
        );
        Ok(handle)
    }

    pub fn audio_meta(&self, handle: u32) -> Result<MediaAudioInfo, String> {
        let audio = self
            .audios
            .get(&handle)
            .ok_or_else(|| format!("unknown audio handle {handle}"))?;
        Ok(MediaAudioInfo {
            sample_rate: audio.sample_rate,
            channels: 2,
            frames: audio.left.len() as u64,
        })
    }

    pub fn encode_audio(&self, handle: u32, format: &str) -> Result<Vec<u8>, String> {
        let audio = self
            .audios
            .get(&handle)
            .ok_or_else(|| format!("unknown audio handle {handle}"))?;
        match format.trim().to_ascii_lowercase().as_str() {
            "" | "wav" => encode_wav_stereo_pcm16(audio.sample_rate, &audio.left, &audio.right),
            other => Err(format!(
                "encode_audio: unsupported format {other:?} (expected wav)"
            )),
        }
    }

    pub fn drop_audio(&mut self, handle: u32) {
        if let Some(audio) = self.audios.remove(&handle) {
            let byte_len = (audio.left.len().saturating_add(audio.right.len())).saturating_mul(4);
            self.total_bytes = self.total_bytes.saturating_sub(byte_len);
        }
    }
}

fn precheck_png_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return Err("decode_image: malformed PNG IHDR header".into());
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Ok((width, height))
}

fn precheck_ppm_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if !bytes.starts_with(b"P6") {
        return Err("decode_image: expected PPM P6 header".into());
    }
    let mut pos = 2usize;
    let mut nums = [0u32; 3];
    for slot in &mut nums {
        while pos < bytes.len() {
            let b = bytes[pos];
            if b.is_ascii_whitespace() {
                pos += 1;
            } else if b == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() && pos - start < 16 {
            pos += 1;
        }
        if start == pos {
            return Err("decode_image: malformed PPM P6 dimensions".into());
        }
        let token = std::str::from_utf8(&bytes[start..pos])
            .map_err(|_| "decode_image: invalid PPM header UTF-8".to_owned())?;
        *slot = token
            .parse::<u32>()
            .map_err(|_| "decode_image: PPM dimension overflow".to_owned())?;
    }
    if nums[2] != 255 {
        return Err(format!(
            "decode_image: unsupported PPM maxval {} (expected 255)",
            nums[2]
        ));
    }
    Ok((nums[0], nums[1]))
}

fn precheck_wav_header(bytes: &[u8]) -> Result<(u32, usize), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("decode_audio: expected RIFF/WAVE header".into());
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_size: Option<usize> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| "decode_audio: WAV chunk size overflow".to_owned())?;
        if id == b"fmt " && size >= 16 && body_end <= bytes.len() {
            audio_fmt = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
            channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[body_start + 4],
                bytes[body_start + 5],
                bytes[body_start + 6],
                bytes[body_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
        } else if id == b"data" {
            data_size = Some(size);
        }
        if body_end > bytes.len() {
            if data_size.is_some() {
                break;
            }
            return Err("decode_audio: truncated WAV chunk".into());
        }
        pos = body_end
            .checked_add(size & 1)
            .ok_or_else(|| "decode_audio: WAV offset overflow".to_owned())?;
    }
    let data_bytes = data_size.ok_or_else(|| "decode_audio: missing WAV data chunk".to_owned())?;
    if !matches!(channels, 1 | 2) || !matches!((audio_fmt, bits_per_sample), (1, 16) | (3, 32)) {
        return Err(
            "decode_audio: unsupported WAV format (expected mono/stereo PCM16 or float32)".into(),
        );
    }
    let bytes_per_frame = usize::from(channels) * usize::from(bits_per_sample / 8);
    let frames = data_bytes / bytes_per_frame.max(1);
    let decoded_bytes = frames
        .checked_mul(8)
        .ok_or_else(|| "decode_audio: decoded audio buffer overflow".to_owned())?;
    Ok((
        if sample_rate > 0 { sample_rate } else { 44_100 },
        decoded_bytes,
    ))
}

fn encode_wav_stereo_pcm16(
    sample_rate: u32,
    left: &[f32],
    right: &[f32],
) -> Result<Vec<u8>, String> {
    let frames = left.len().min(right.len());
    let data_bytes = frames
        .checked_mul(4)
        .ok_or_else(|| "encode_audio: WAV length overflow".to_owned())?;
    let data_u32 = u32::try_from(data_bytes)
        .map_err(|_| "encode_audio: WAV payload exceeds 4 GiB RIFF limit".to_owned())?;
    let riff_size = data_u32
        .checked_add(36)
        .ok_or_else(|| "encode_audio: RIFF chunk size overflow".to_owned())?;
    let sr = sample_rate.max(1);
    let byte_rate = sr.saturating_mul(4);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_u32.to_le_bytes());
    for i in 0..frames {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ppm(width: u32, height: u32) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push((x * 17) as u8);
                rgb.push((y * 31) as u8);
                rgb.push(((x + y) * 13) as u8);
            }
        }
        encode_ppm_rgb(&rgb, width, height).expect("encode test ppm")
    }

    #[test]
    fn crop_image_extracts_exact_subregion_and_accounts_bytes() {
        let mut table = MediaHandleTable::new();
        let src = table.decode_image(&test_ppm(6, 5)).expect("decode 6x5");
        assert_eq!(table.total_bytes(), 6 * 5 * 3);
        assert_eq!(table.live_handle_count(), 1);

        let cropped = table.crop_image(src, 2, 1, 3, 2).expect("crop 3x2 at (2,1)");
        let meta = table.image_meta(cropped).expect("cropped meta");
        assert_eq!(
            meta,
            MediaImageInfo {
                width: 3,
                height: 2,
                channels: 3,
            }
        );
        assert_eq!(table.total_bytes(), 6 * 5 * 3 + 3 * 2 * 3);
        assert_eq!(table.live_handle_count(), 2);

        let ppm = table.encode_image(cropped, "ppm").expect("encode cropped ppm");
        let (w, h, rgb) = try_decode_ppm_p6(&ppm).expect("decode cropped ppm");
        assert_eq!((w, h), (3, 2));
        for dy in 0..2u32 {
            for dx in 0..3u32 {
                let idx = ((dy * 3 + dx) * 3) as usize;
                let sx = dx + 2;
                let sy = dy + 1;
                assert_eq!(
                    &rgb[idx..idx + 3],
                    &[(sx * 17) as u8, (sy * 31) as u8, ((sx + sy) * 13) as u8]
                );
            }
        }

        table.drop_image(cropped);
        assert_eq!(table.total_bytes(), 6 * 5 * 3);
        assert_eq!(table.live_handle_count(), 1);
    }

    #[test]
    fn crop_image_refuses_zero_oob_overflow_unknown_and_dimension_cap() {
        let mut table = MediaHandleTable::new();
        let src = table.decode_image(&test_ppm(4, 4)).expect("decode 4x4");

        // Zero dimensions.
        assert!(table.crop_image(src, 0, 0, 0, 2).is_err());
        assert!(table.crop_image(src, 0, 0, 2, 0).is_err());
        // Out of bounds.
        assert!(table.crop_image(src, 3, 0, 2, 2).is_err());
        assert!(table.crop_image(src, 0, 3, 2, 2).is_err());
        assert!(table.crop_image(src, 4, 0, 1, 1).is_err());
        // Arithmetic overflow.
        assert!(table.crop_image(src, u32::MAX, 0, 2, 1).is_err());
        assert!(table.crop_image(src, 0, u32::MAX, 1, 2).is_err());
        // Dimension cap.
        assert!(table.crop_image(src, 0, 0, MAX_MEDIA_DIMENSION + 1, 1).is_err());
        // Unknown handle.
        assert!(table.crop_image(9999, 0, 0, 1, 1).is_err());
        // Total byte accounting stayed untouched on all errors.
        assert_eq!(table.total_bytes(), 4 * 4 * 3);
        assert_eq!(table.live_handle_count(), 1);
    }
}
