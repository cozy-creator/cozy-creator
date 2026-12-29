//! Pure-Rust WAV PCM16 stereo writer, `platform::tools::ffmpeg`-backed H.264/AAC MP4 muxer,
//! and keyframe contact-sheet PNG strip generator for MAGI-2 (`cr-805` Phase 2B).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero Python, zero external WAV/PNG crates (reuses
//! `strassen-media` and `platform::tools::ffmpeg`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use strassen_media::{
    Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig, RoundingMode, VideoColorRange,
    encode_png_rgb, resize_lanczos3_rgb8, write_image_rgb,
};

use crate::config::{Magi2Error, Result};

/// Default MAGI-2 stereo audio output sample rate (44.1 kHz, shared by `EAR_VAE` and
/// `StableAudioOpenDecoder`).
pub const MAGI2_AUDIO_SAMPLE_RATE: u32 = 44_100;

/// Encode planar stereo `f32` samples (`[-1.0, 1.0]`) into an uncompressed RIFF/WAVE
/// 16-bit signed PCM stereo byte buffer (zero external crates).
pub fn encode_wav_pcm16_stereo(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<Vec<u8>> {
    if sample_rate == 0 {
        return Err(Magi2Error::Config(
            "WAV sample_rate must be > 0".into(),
        ));
    }
    if left.len() != right.len() {
        return Err(Magi2Error::Shape(format!(
            "stereo WAV channel length mismatch: left={} vs right={}",
            left.len(),
            right.len()
        )));
    }
    let num_samples = left.len();
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| Magi2Error::Shape("WAV byte_rate overflow".into()))?;
    let data_bytes_usize = num_samples
        .checked_mul(usize::from(block_align))
        .ok_or_else(|| Magi2Error::Shape("WAV data byte size overflow".into()))?;
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| Magi2Error::Shape("WAV payload exceeds 4 GiB RIFF limit".into()))?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| Magi2Error::Shape("WAV RIFF chunk size overflow".into()))?;

    let mut out = Vec::with_capacity(44 + data_bytes_usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    // fmt  chunk (16 bytes, PCM format = 1)
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());

    // data chunk (interleaved little-endian i16: L, R, L, R, ...)
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for (&l, &r) in left.iter().zip(right.iter()) {
        let li = float_to_pcm16(l);
        let ri = float_to_pcm16(r);
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    Ok(out)
}

#[inline]
fn float_to_pcm16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0_f32, 1.0_f32);
    if clamped <= -1.0_f32 {
        i16::MIN
    } else {
        (clamped * 32767.0_f32).round().clamp(-32768.0, 32767.0) as i16
    }
}

/// Write planar stereo `f32` samples as a 16-bit PCM WAV file at `path`.
pub fn write_wav_pcm16_stereo(
    path: &Path,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bytes = encode_wav_pcm16_stereo(left, right, sample_rate)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Discover a working `libx264`-capable `ffmpeg` binary via `platform::tools::ffmpeg`
/// (probing Cozy's managed `~/.cozy/tools`, system folders, and `PATH`).
pub fn resolve_ffmpeg_bin() -> Option<PathBuf> {
    let tools_dir = std::env::var_os("COZY_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cozy")))
        .unwrap_or_else(|| PathBuf::from(".cozy"))
        .join("tools");
    let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|raw| std::env::split_paths(&raw).collect())
        .unwrap_or_default();
    platform::tools::ffmpeg(&tools_dir, &path_dirs).map(|(found, _ffprobe)| found.path)
}

/// Convert a positive floating-point frame rate (e.g. `12.5`, `25.0`, `24.0`, `29.97`) into an
/// exact reduced rational `(num, den)` for drift-free FFmpeg A/V muxing.
pub fn fps_to_rational(fps: f64) -> Result<(u32, u32)> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(Magi2Error::Config(format!(
            "MP4 fps must be positive and finite, got {fps}"
        )));
    }
    if (fps - 12.5).abs() < 1e-6 {
        return Ok((25, 2));
    }
    if (fps - 25.0).abs() < 1e-6 {
        return Ok((25, 1));
    }
    if (fps - 24.0).abs() < 1e-6 {
        return Ok((24, 1));
    }
    if (fps - 30.0).abs() < 1e-6 {
        return Ok((30, 1));
    }
    let scale = 1000u64;
    let num = (fps * (scale as f64)).round().max(1.0) as u64;
    let g = gcd_u64(num, scale);
    let r_num = u32::try_from(num / g)
        .map_err(|_| Magi2Error::Config(format!("fps rational numerator overflow for {fps}")))?;
    let r_den = u32::try_from(scale / g)
        .map_err(|_| Magi2Error::Config(format!("fps rational denominator overflow for {fps}")))?;
    Ok((r_num, r_den))
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Configuration for MAGI-2 H.264 + AAC MP4 muxing via `platform::tools::ffmpeg` and
/// `strassen_media::Mp4StreamWriter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2Mp4MuxConfig {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub crf: u8,
    pub preset: String,
    pub audio_sample_rate: u32,
    pub audio_bitrate_kbps: u32,
    pub ffmpeg_bin: Option<PathBuf>,
}

impl Magi2Mp4MuxConfig {
    pub fn new(width: u32, height: u32, fps: f64) -> Self {
        Self {
            width,
            height,
            fps,
            crf: 18,
            preset: "medium".to_owned(),
            audio_sample_rate: MAGI2_AUDIO_SAMPLE_RATE,
            audio_bitrate_kbps: 192,
            ffmpeg_bin: None,
        }
    }
}

/// Summary of a completed MAGI-2 MP4 mux.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2Mp4MuxSummary {
    pub output_path: PathBuf,
    pub frames_written: usize,
    pub audio_samples_written: usize,
    pub has_audio: bool,
    pub ffmpeg_bin: Option<PathBuf>,
}

/// Mux tightly-packed RGB8 video frames `[T, H, W, 3]` plus optional planar stereo `f32` PCM audio
/// into a BT.709 H.264 + AAC `.mp4` file using `platform::tools::ffmpeg` and
/// `strassen_media::Mp4StreamWriter`.
pub fn mux_rgb8_frames_to_mp4(
    output_path: &Path,
    frames_rgb8: &[u8],
    frame_count: usize,
    audio: Option<(&[f32], &[f32])>,
    cfg: &Magi2Mp4MuxConfig,
) -> Result<Magi2Mp4MuxSummary> {
    if frame_count == 0 {
        return Err(Magi2Error::Shape(
            "mux_rgb8_frames_to_mp4 requires frame_count >= 1".into(),
        ));
    }
    let expected_bytes = (frame_count)
        .checked_mul(cfg.width as usize)
        .and_then(|v| v.checked_mul(cfg.height as usize))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Magi2Error::Shape("RGB8 video buffer size overflow".into()))?;
    if frames_rgb8.len() != expected_bytes {
        return Err(Magi2Error::Shape(format!(
            "RGB8 frames len {} != {frame_count} * {} * {} * 3 ({expected_bytes})",
            frames_rgb8.len(),
            cfg.width,
            cfg.height
        )));
    }

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let (fps_num, fps_den) = fps_to_rational(cfg.fps)?;
    let ffmpeg_bin = cfg.ffmpeg_bin.clone().or_else(resolve_ffmpeg_bin);
    let mut writer_cfg = Mp4StreamWriterConfig::new(output_path, cfg.width, cfg.height)
        .with_fps_rational(fps_num, fps_den)
        .with_crf(cfg.crf)
        .with_preset(cfg.preset.clone())
        .with_color_range(VideoColorRange::Limited);
    writer_cfg.audio = Mp4AudioConfig {
        sample_rate: cfg.audio_sample_rate,
        bitrate_kbps: cfg.audio_bitrate_kbps,
    };
    writer_cfg.ffmpeg_bin = ffmpeg_bin.clone();

    let mut writer = Mp4StreamWriter::start(writer_cfg, audio)?;
    writer.push_rgb8_chunk(frames_rgb8, frame_count)?;
    let summary = writer.finish_verified(frame_count)?;
    Ok(Magi2Mp4MuxSummary {
        output_path: summary.output_path,
        frames_written: summary.frames_written,
        audio_samples_written: summary.audio_samples_written,
        has_audio: summary.has_audio,
        ffmpeg_bin,
    })
}

/// Select up to `max_keyframes` uniformly spaced frame indices across `0..frame_count`,
/// always including the first and last frames when `frame_count >= 2` and `max_keyframes >= 2`.
pub fn select_contact_sheet_indices(frame_count: usize, max_keyframes: usize) -> Vec<usize> {
    if frame_count == 0 || max_keyframes == 0 {
        return Vec::new();
    }
    if frame_count <= max_keyframes {
        return (0..frame_count).collect();
    }
    if max_keyframes == 1 {
        return vec![0];
    }
    let last = frame_count - 1;
    let mut indices = Vec::with_capacity(max_keyframes);
    for i in 0..max_keyframes {
        let idx = ((i * last) + (max_keyframes - 1) / 2) / (max_keyframes - 1);
        if indices.last().copied() != Some(idx) {
            indices.push(idx);
        }
    }
    indices
}

/// Build an RGB8 contact-sheet keyframe strip (horizontal strip for `<= 6` tiles, 2-row grid
/// for `> 6` tiles, 4px dark borders) for direct visual inspection of generated MAGI-2 clips.
///
/// Returns `(sheet_rgb8, sheet_width, sheet_height, sampled_frame_indices)`.
pub fn build_contact_sheet_rgb8(
    frames_rgb8: &[u8],
    frame_count: usize,
    width: u32,
    height: u32,
    max_keyframes: usize,
    tile_width: u32,
) -> Result<(Vec<u8>, u32, u32, Vec<usize>)> {
    if frame_count == 0 || width == 0 || height == 0 || tile_width == 0 {
        return Err(Magi2Error::Shape(
            "contact sheet requires positive frame_count, width, height, and tile_width".into(),
        ));
    }
    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Magi2Error::Shape("frame byte count overflow".into()))?;
    let expected = frame_bytes
        .checked_mul(frame_count)
        .ok_or_else(|| Magi2Error::Shape("video byte count overflow".into()))?;
    if frames_rgb8.len() != expected {
        return Err(Magi2Error::Shape(format!(
            "contact sheet frames len {} != expected {expected}",
            frames_rgb8.len()
        )));
    }

    let indices = select_contact_sheet_indices(frame_count, max_keyframes.max(1));
    let tw = tile_width.min(width) as usize;
    let th = (((height as f64) * (tw as f64) / (width as f64)).round() as usize).max(1);
    let cols = if indices.len() <= 6 {
        indices.len()
    } else {
        indices.len().div_ceil(2)
    };
    let rows = indices.len().div_ceil(cols);
    let pad = 4usize;
    let sheet_w = cols * tw + (cols + 1) * pad;
    let sheet_h = rows * th + (rows + 1) * pad;

    let mut sheet = vec![16u8; sheet_w * sheet_h * 3];
    for (slot, &frame_idx) in indices.iter().enumerate() {
        let src = &frames_rgb8[frame_idx * frame_bytes..(frame_idx + 1) * frame_bytes];
        let tile = if tw == width as usize && th == height as usize {
            src.to_vec()
        } else {
            resize_lanczos3_rgb8(
                src,
                width as usize,
                height as usize,
                tw,
                th,
                RoundingMode::HalfAwayFromZero,
            )?
        };
        let row_idx = slot / cols;
        let col_idx = slot % cols;
        let dst_y0 = pad + row_idx * (th + pad);
        let dst_x0 = pad + col_idx * (tw + pad);
        for y in 0..th {
            let src_row = &tile[y * tw * 3..(y + 1) * tw * 3];
            let dst_off = ((dst_y0 + y) * sheet_w + dst_x0) * 3;
            sheet[dst_off..dst_off + tw * 3].copy_from_slice(src_row);
        }
    }

    Ok((sheet, sheet_w as u32, sheet_h as u32, indices))
}

/// Render and write a PNG keyframe contact-sheet strip to `path`, returning the sampled frame
/// indices.
pub fn write_contact_sheet_png(
    path: &Path,
    frames_rgb8: &[u8],
    frame_count: usize,
    width: u32,
    height: u32,
    max_keyframes: usize,
    tile_width: u32,
) -> Result<Vec<usize>> {
    let (sheet_rgb, sw, sh, indices) =
        build_contact_sheet_rgb8(frames_rgb8, frame_count, width, height, max_keyframes, tile_width)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        let png = encode_png_rgb(&sheet_rgb, sw, sh)?;
        fs::write(path, png)?;
    } else {
        write_image_rgb(path, &sheet_rgb, sw, sh)?;
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use strassen_media::try_decode_wav_stereo_f32_at_rate;

    use super::*;

    #[test]
    fn wav_pcm16_stereo_roundtrip_and_fps_rational() {
        let n = 441usize;
        let left: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin() * 0.75).collect();
        let right: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.03).cos() * 0.5).collect();
        let wav = encode_wav_pcm16_stereo(&left, &right, MAGI2_AUDIO_SAMPLE_RATE).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + n * 4);

        let (dec_l, dec_r) =
            try_decode_wav_stereo_f32_at_rate(&wav, Some(MAGI2_AUDIO_SAMPLE_RATE), None).unwrap();
        assert_eq!(dec_l.len(), n);
        assert_eq!(dec_r.len(), n);
        for i in 0..n {
            assert!((dec_l[i] - left[i]).abs() < 1e-3);
            assert!((dec_r[i] - right[i]).abs() < 1e-3);
        }

        assert_eq!(fps_to_rational(12.5).unwrap(), (25, 2));
        assert_eq!(fps_to_rational(25.0).unwrap(), (25, 1));
        assert_eq!(fps_to_rational(24.0).unwrap(), (24, 1));
        assert_eq!(fps_to_rational(29.97).unwrap(), (2997, 100));
    }

    #[test]
    fn contact_sheet_strip_samples_keyframes_and_encodes_valid_png() {
        let (w, h, t) = (32u32, 16u32, 10usize);
        let mut frames = vec![0u8; t * (w as usize) * (h as usize) * 3];
        for f in 0..t {
            let val = ((f * 25) as u8).min(255);
            let off = f * (w as usize) * (h as usize) * 3;
            frames[off..off + (w as usize) * (h as usize) * 3].fill(val);
        }
        let (sheet, sw, sh, indices) = build_contact_sheet_rgb8(&frames, t, w, h, 4, 16).unwrap();
        assert_eq!(indices, vec![0, 3, 6, 9]);
        assert_eq!(sw, 4 * 16 + 5 * 4);
        assert_eq!(sh, 8 + 2 * 4);
        let png = encode_png_rgb(&sheet, sw, sh).unwrap();
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    }
}
