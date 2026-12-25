//! Generic pure-Rust video/audio resampling, center-cropping, and staged media decoding helpers
//! shared across video pipelines (`strassen-media`).

#![forbid(unsafe_code)]

use crate::fit::fit_resampled_rgb8_frames;
use crate::Result;
#[cfg(feature = "ffmpeg")]
use crate::MediaError;
#[cfg(feature = "ffmpeg")]
use crate::mux::{Mp4Reader, try_decode_wav_stereo_f32};
#[cfg(feature = "ffmpeg")]
use std::fs;
#[cfg(feature = "ffmpeg")]
use std::path::Path;

/// Nearest-frame temporal index resampling from `src_fps` to `target_fps`.
pub fn resample_frame_indices(num_frames: usize, src_fps: f64, target_fps: f64) -> Vec<usize> {
    if num_frames <= 1
        || !src_fps.is_finite()
        || src_fps <= 0.0
        || !target_fps.is_finite()
        || target_fps <= 0.0
        || (src_fps - target_fps).abs() <= 0.05
    {
        return (0..num_frames).collect();
    }
    let target_frames = ((num_frames as f64) / src_fps * target_fps).round().max(1.0) as usize;
    (0..target_frames)
        .map(|t| (((t as f64) * src_fps / target_fps).round() as usize).min(num_frames - 1))
        .collect()
}

/// Extract a zero-padded stereo PCM window `[start_sample .. start_sample + window_len)`.
pub fn extract_stereo_audio_window(
    left: &[f32],
    right: &[f32],
    start_sample: isize,
    window_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let src_len = left.len().min(right.len()) as isize;
    let mut out_l = vec![0.0_f32; window_len];
    let mut out_r = vec![0.0_f32; window_len];
    let copy_lo = start_sample.max(0);
    let copy_hi = (start_sample + window_len as isize).min(src_len);
    if copy_hi > copy_lo {
        let dst_off = (copy_lo - start_sample) as usize;
        let count = (copy_hi - copy_lo) as usize;
        let src_lo = copy_lo as usize;
        out_l[dst_off..dst_off + count].copy_from_slice(&left[src_lo..src_lo + count]);
        out_r[dst_off..dst_off + count].copy_from_slice(&right[src_lo..src_lo + count]);
    }
    (out_l, out_r)
}

/// Trim stereo PCM buffers to the duration of `num_frames` at `fps` and `sample_rate`.
pub fn trim_stereo_audio_to_frames(
    audio: Option<(Vec<f32>, Vec<f32>)>,
    num_frames: usize,
    fps: f64,
    sample_rate: u32,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let (mut left, mut right) = audio?;
    let max_samples = (((num_frames as f64) / fps) * f64::from(sample_rate)).round() as usize;
    let keep = left.len().min(right.len()).min(max_samples);
    if keep == 0 {
        return None;
    }
    left.truncate(keep);
    right.truncate(keep);
    Some((left, right))
}

/// Center-crop `num_frames` packed RGB8 frames from `(src_w, src_h)` to `(dst_w, dst_h)`.
pub fn center_crop_rgb8_frames(
    src: &[u8],
    num_frames: usize,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        let keep = num_frames * dst_w * dst_h * 3;
        return src[..keep.min(src.len())].to_vec();
    }
    let top = src_h.saturating_sub(dst_h) / 2;
    let left = src_w.saturating_sub(dst_w) / 2;
    let src_frame_bytes = src_w * src_h * 3;
    let mut out = Vec::with_capacity(num_frames * dst_w * dst_h * 3);
    for f in 0..num_frames {
        let f_base = f * src_frame_bytes;
        if f_base + src_frame_bytes > src.len() {
            break;
        }
        for y in 0..dst_h {
            let row_start = f_base + ((top + y) * src_w + left) * 3;
            out.extend_from_slice(&src[row_start..row_start + dst_w * 3]);
        }
    }
    out
}

/// Decoded, temporally resampled, and spatially cover-fitted RGB8 video clip with optional stereo audio.
#[derive(Debug, Clone)]
pub struct DecodedResampledVideo {
    pub width: u32,
    pub height: u32,
    pub num_frames: usize,
    pub fps: f64,
    pub rgb_frames: Vec<u8>,
    pub audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
}

/// Resample and cover-fit an in-memory RGB8 frame buffer onto `target_fps` and `dst_size`,
/// optionally trimming stereo PCM audio to the resampled frame count.
#[allow(clippy::too_many_arguments)]
pub fn resample_inline_video_rgb8(
    raw_frames: &[u8],
    num_frames: usize,
    src_fps: f64,
    src_size: (u32, u32),
    dst_size: (u32, u32),
    target_fps: f64,
    max_target_frames: Option<usize>,
    max_aspect_ratio: Option<u32>,
    audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
    audio_sample_rate: Option<u32>,
) -> Result<DecodedResampledVideo> {
    let mut indices = resample_frame_indices(num_frames, src_fps, target_fps);
    if let Some(max_f) = max_target_frames {
        indices.truncate(max_f);
    }
    let resampled_frames = indices.len();
    let rgb_frames = fit_resampled_rgb8_frames(
        raw_frames,
        num_frames,
        &indices,
        src_size,
        dst_size,
        max_aspect_ratio,
    )?;
    let trimmed_audio = audio_sample_rate.and_then(|sr| {
        trim_stereo_audio_to_frames(audio_stereo, resampled_frames, target_fps, sr)
    });
    Ok(DecodedResampledVideo {
        width: dst_size.0,
        height: dst_size.1,
        num_frames: resampled_frames,
        fps: target_fps,
        rgb_frames,
        audio_stereo: trimmed_audio,
    })
}

/// Decode a staged audio or media file into stereo `f32` PCM at `sample_rate`, taking the zero-spawn
/// WAV fast-path before falling back to [`Mp4Reader::read_audio_stereo_f32`].
#[cfg(feature = "ffmpeg")]
pub fn decode_audio_file_stereo_f32(
    path: &Path,
    sample_rate: u32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let raw = fs::read(path).map_err(|e| {
        MediaError::Codec(format!("failed to read audio file {}: {e}", path.display()))
    })?;
    if let Some(wav) = try_decode_wav_stereo_f32(&raw) {
        return Ok(wav);
    }
    let aud = Mp4Reader::read_audio_stereo_f32(path, sample_rate, None, None).map_err(|e| {
        MediaError::Codec(format!("audio decode {} failed: {e}", path.display()))
    })?;
    Ok((aud.left, aud.right))
}

/// Probe and decode a staged video file, resampling onto `target_fps`, resolving target canvas via
/// `resolve_dst_size(src_w, src_h)`, cover-fitting every frame, and optionally decoding & trimming
/// stereo audio at `audio_sample_rate`.
#[cfg(feature = "ffmpeg")]
pub fn decode_video_file_resampled_rgb8<E>(
    path: &Path,
    target_fps: f64,
    max_target_frames: Option<usize>,
    audio_sample_rate: Option<u32>,
    max_aspect_ratio: Option<u32>,
    resolve_dst_size: impl FnOnce(u32, u32) -> std::result::Result<(u32, u32), E>,
) -> std::result::Result<DecodedResampledVideo, E>
where
    E: From<MediaError>,
{
    let probe = Mp4Reader::probe(path).map_err(|e| {
        MediaError::Codec(format!("Mp4Reader::probe {} failed: {e}", path.display()))
    })?;
    let src_fps = probe.fps();
    let max_src_frames = max_target_frames.map(|max_f| {
        if !src_fps.is_finite() || src_fps <= 0.0 || (src_fps - target_fps).abs() <= 0.05 {
            max_f
        } else {
            (((max_f as f64) * src_fps / target_fps).ceil() as usize).saturating_add(2)
        }
    });
    let decoded = Mp4Reader::read_video_frames_rgb8(path, 0, max_src_frames).map_err(|e| {
        MediaError::Codec(format!(
            "Mp4Reader video decode {} failed: {e}",
            path.display()
        ))
    })?;
    let dst_size = resolve_dst_size(decoded.width, decoded.height)?;
    let mut video = resample_inline_video_rgb8(
        &decoded.data,
        decoded.frame_count,
        src_fps,
        (decoded.width, decoded.height),
        dst_size,
        target_fps,
        max_target_frames,
        max_aspect_ratio,
        None,
        None,
    )?;
    if let Some(sr) = audio_sample_rate
        && probe.has_audio
    {
        let audio_dur =
            max_target_frames.map(|_| ((video.num_frames as f64) / target_fps) + 0.1);
        let aud = Mp4Reader::read_audio_stereo_f32(path, sr, None, audio_dur)
            .map_err(|e| MediaError::Codec(format!("Mp4Reader audio decode failed: {e}")))?;
        video.audio_stereo = trim_stereo_audio_to_frames(
            Some((aud.left, aud.right)),
            video.num_frames,
            target_fps,
            sr,
        );
    }
    Ok(video)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_audio_window_and_center_crop_invariants() {
        assert_eq!(resample_frame_indices(24, 24.0, 24.0).len(), 24);
        assert_eq!(resample_frame_indices(30, 30.0, 24.0).len(), 24);
        let (wl, wr) = extract_stereo_audio_window(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], -1, 5);
        assert_eq!(wl, vec![0.0, 1.0, 2.0, 3.0, 0.0]);
        assert_eq!(wr, vec![0.0, 4.0, 5.0, 6.0, 0.0]);
        let frame: Vec<u8> = (0u8..48).collect(); // 4x4 RGB
        let cropped = center_crop_rgb8_frames(&frame, 1, 4, 4, 2, 2);
        assert_eq!(cropped.len(), 2 * 2 * 3);
    }
}
