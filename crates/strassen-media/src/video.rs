//! Generic pure-Rust video/audio resampling, center-cropping, and staged media decoding helpers
//! shared across video pipelines (`strassen-media`).

#![forbid(unsafe_code)]

use crate::image::RgbImage;
use crate::mux::DecodedAudioStereoF32;
use crate::{MediaError, Result};
#[cfg(feature = "ffmpeg")]
use crate::fit::{FrameFit, fit_resampled_rgb8_frames, resample_frame_count_at_fps};
#[cfg(feature = "ffmpeg")]
use crate::mux::{Mp4Reader, try_decode_wav_stereo_f32_at_rate};
#[cfg(feature = "ffmpeg")]
use std::fs;
#[cfg(feature = "ffmpeg")]
use std::path::Path;

/// The source frame shown at each of `count` ticks of a `target_fps` clock that starts at `from_s`.
pub fn frames_shown(times: &[f64], src_fps: f64, target_fps: f64, from_s: f64, count: usize) -> Vec<usize> {
    let half_frame = if src_fps.is_finite() && src_fps > 0.0 { 0.5 / src_fps } else { 0.0 };
    (0..count)
        .map(|tick| {
            // The nearest one, the later of two as near, however the container's clock rounds them.
            let until = from_s + tick as f64 / target_fps + half_frame + 2e-5;
            times.partition_point(|&time| time <= until).saturating_sub(1)
        })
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

/// Extract a zero-padded stereo PCM window of `window_samples` samples anchored at video `frame`
/// (`fps`, `sample_rate`): `[sample - window_samples .. sample)` when `backward` is `true`, or
/// `[sample .. sample + window_samples)` when `backward` is `false`.
pub fn extract_stereo_audio_window_at_frame(
    left: &[f32],
    right: &[f32],
    frame: usize,
    fps: f64,
    sample_rate: u32,
    window_samples: usize,
    backward: bool,
) -> (Vec<f32>, Vec<f32>) {
    let sample = ((frame as f64 / fps) * f64::from(sample_rate)).round() as isize;
    let start = if backward {
        sample - window_samples as isize
    } else {
        sample
    };
    extract_stereo_audio_window(left, right, start, window_samples)
}

/// Borrow the stereo PCM slice corresponding to video frames `[start_frame .. end_frame)` out of
/// `total_frames` at `fps` and `sample_rate`.
///
/// When the requested range covers the full clip (`start_frame == 0 && end_frame == total_frames`),
/// returns the full `(left, right)` slices unchanged; otherwise slices to rounded sample bounds
/// clamped to `left.len().min(right.len())`.
pub fn slice_stereo_audio_for_frame_range<'a>(
    left: &'a [f32],
    right: &'a [f32],
    start_frame: usize,
    end_frame: usize,
    total_frames: usize,
    fps: f64,
    sample_rate: u32,
) -> (&'a [f32], &'a [f32]) {
    if start_frame == 0 && end_frame == total_frames {
        (left, right)
    } else {
        let max_len = left.len().min(right.len());
        let a_start = (((start_frame as f64) / fps) * f64::from(sample_rate)).round() as usize;
        let a_end = (((end_frame as f64) / fps) * f64::from(sample_rate)).round() as usize;
        let lo = a_start.min(max_len);
        let hi = a_end.min(max_len).max(lo);
        (&left[lo..hi], &right[lo..hi])
    }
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

/// Full-resolution decoded video stored as one contiguous packed RGB8 buffer (`[T, H, W, 3]`)
/// with rational FPS metadata and optional stereo audio (zero per-frame copy overhead).
#[derive(Debug, Clone)]
pub struct DecodedPackedRgb8Video {
    pub data: Vec<u8>,
    pub frame_count: usize,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub fps_rational: Option<(u32, u32)>,
    pub audio: Option<DecodedAudioStereoF32>,
}

impl DecodedPackedRgb8Video {
    /// Split the contiguous packed RGB8 buffer into per-frame [`RgbImage`]s.
    pub fn into_frames(self) -> Result<DecodedRgb8Video> {
        let w = self.width as usize;
        let h = self.height as usize;
        let frame_bytes = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("decoded video frame byte overflow".into()))?;
        let mut frames = Vec::with_capacity(self.frame_count);
        if frame_bytes > 0 {
            for slice in self.data.chunks_exact(frame_bytes) {
                frames.push(RgbImage::new(w, h, slice.to_vec())?);
            }
        }
        Ok(DecodedRgb8Video {
            frames,
            width: self.width,
            height: self.height,
            fps: self.fps,
            fps_rational: self.fps_rational,
            audio: self.audio,
        })
    }
}

/// Full-resolution decoded RGB8 video frames with rational FPS metadata and optional stereo audio.
#[derive(Debug, Clone)]
pub struct DecodedRgb8Video {
    pub frames: Vec<RgbImage>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub fps_rational: Option<(u32, u32)>,
    pub audio: Option<DecodedAudioStereoF32>,
}

/// Select an AAC-compatible sample rate matching `src_sr` when valid, or fall back to `48_000` Hz.
pub fn select_aac_sample_rate(src_sr: Option<u32>) -> u32 {
    const AAC_RATES: [u32; 9] = [
        8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
    ];
    match src_sr {
        Some(sr) if AAC_RATES.contains(&sr) => sr,
        _ => 48_000,
    }
}

/// Decode all frames into a single contiguous packed RGB8 buffer + optional stereo F32 audio
/// (`audio_sample_rate = None` auto-selects an AAC-compatible rate via [`select_aac_sample_rate`]).
#[cfg(feature = "ffmpeg")]
pub fn decode_video_file_packed_rgb8_with_audio(
    path: &Path,
    audio_sample_rate: Option<u32>,
) -> Result<DecodedPackedRgb8Video> {
    let (probe, decoded) = Mp4Reader::probe_and_read_video_frames_rgb8(path, 0, None).map_err(
        |e| MediaError::Codec(format!("failed to decode video {}: {e}", path.display())),
    )?;
    let fps_rational =
        (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
    let fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
        probe.fps()
    } else {
        24.0
    };
    let audio = if probe.has_audio {
        let sr =
            audio_sample_rate.unwrap_or_else(|| select_aac_sample_rate(probe.audio_sample_rate));
        let decoded_audio = Mp4Reader::read_audio_stereo_f32(path, sr, None, None).map_err(|e| {
            MediaError::Codec(format!("failed to decode audio {}: {e}", path.display()))
        })?;
        (!decoded_audio.left.is_empty()).then_some(decoded_audio)
    } else {
        None
    };
    Ok(DecodedPackedRgb8Video {
        data: decoded.data,
        frame_count: decoded.frame_count,
        width: decoded.width,
        height: decoded.height,
        fps,
        fps_rational,
        audio,
    })
}

/// Decode all RGB8 frames + optional stereo F32 audio (`audio_sample_rate = None` auto-selects
/// an AAC-compatible rate via [`select_aac_sample_rate`]).
#[cfg(feature = "ffmpeg")]
pub fn decode_video_file_rgb8_with_audio(
    path: &Path,
    audio_sample_rate: Option<u32>,
) -> Result<DecodedRgb8Video> {
    decode_video_file_packed_rgb8_with_audio(path, audio_sample_rate)?.into_frames()
}

/// Decode a staged audio or media file into stereo `f32` PCM at `sample_rate`, taking the zero-spawn
/// WAV fast-path (only when sample rate already matches) before falling back to
/// [`Mp4Reader::read_audio_stereo_f32`].
#[cfg(feature = "ffmpeg")]
pub fn decode_audio_file_stereo_f32(
    path: &Path,
    sample_rate: u32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    decode_audio_file_stereo_f32_max_seconds(path, sample_rate, None)
}

/// Duration-capped variant of [`decode_audio_file_stereo_f32`], truncating decoded audio to at most
/// `max_seconds` (when `Some(s)` with finite `s > 0.0`) on both the WAV fast-path and ffmpeg decode.
#[cfg(feature = "ffmpeg")]
pub fn decode_audio_file_stereo_f32_max_seconds(
    path: &Path,
    sample_rate: u32,
    max_seconds: Option<f64>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    decode_audio_file_stereo_f32_range(path, sample_rate, None, max_seconds)
}

/// Time-range variant of [`decode_audio_file_stereo_f32`], decoding stereo `f32` PCM starting at
/// `start_secs` (defaults to `0.0`) for at most `max_seconds` (when `Some(s)` with finite `s > 0.0`)
/// on both the WAV fast-path and ffmpeg decode (`cr-710`).
#[cfg(feature = "ffmpeg")]
pub fn decode_audio_file_stereo_f32_range(
    path: &Path,
    sample_rate: u32,
    start_secs: Option<f64>,
    max_seconds: Option<f64>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let start_s = start_secs.filter(|s| s.is_finite() && *s > 0.0);
    let cap_secs = max_seconds.filter(|s| s.is_finite() && *s > 0.0);
    let start_sample = start_s.map_or(0usize, |s| (s * f64::from(sample_rate)).round() as usize);
    let max_samples = cap_secs.map(|s| (s * f64::from(sample_rate)).round() as usize);
    let is_riff_wave = fs::symlink_metadata(path)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false)
        && fs::File::open(path)
            .and_then(|mut f| {
                let mut hdr = [0u8; 12];
                std::io::Read::read_exact(&mut f, &mut hdr)?;
                Ok(&hdr[0..4] == b"RIFF" && &hdr[8..12] == b"WAVE")
            })
            .unwrap_or(false);
    if is_riff_wave {
        let raw = fs::read(path).map_err(|e| {
            MediaError::Codec(format!("failed to read audio file {}: {e}", path.display()))
        })?;
        let decode_cap = max_samples.map(|m| start_sample.saturating_add(m));
        if let Some((left, right)) =
            try_decode_wav_stereo_f32_at_rate(&raw, Some(sample_rate), decode_cap)
        {
            if start_sample == 0 {
                return Ok((left, right));
            }
            if start_sample >= left.len() || start_sample >= right.len() {
                return Ok((Vec::new(), Vec::new()));
            }
            let len = left.len().min(right.len());
            let end = max_samples.map_or(len, |m| start_sample.saturating_add(m).min(len));
            return Ok((left[start_sample..end].to_vec(), right[start_sample..end].to_vec()));
        }
    }
    let aud = Mp4Reader::read_audio_stereo_f32(path, sample_rate, start_s, cap_secs).map_err(|e| {
        MediaError::Codec(format!("audio decode {} failed: {e}", path.display()))
    })?;
    let (mut left, mut right) = (aud.left, aud.right);
    if let Some(limit) = max_samples {
        if left.len() > limit {
            left.truncate(limit);
        }
        if right.len() > limit {
            right.truncate(limit);
        }
    }
    Ok((left, right))
}

/// Decode up to `max_frames` of a video file as a `target_fps` clock from `from_s` shows them, each fitted to the
/// size `resolve_dst_size(src_w, src_h)` gives, with their sound at `audio_sample_rate`.
#[cfg(feature = "ffmpeg")]
pub fn decode_video_file_resampled_rgb8<E>(
    path: &Path,
    target_fps: u32,
    from_s: f64,
    max_frames: usize,
    audio_sample_rate: Option<u32>,
    fit: FrameFit,
    resolve_dst_size: impl FnOnce(u32, u32) -> std::result::Result<(u32, u32), E>,
) -> std::result::Result<DecodedResampledVideo, E>
where
    E: From<MediaError>,
{
    let unreadable = |e| MediaError::Codec(format!("couldn't read the video {}: {e}", path.display()));
    let probe = Mp4Reader::probe(path).map_err(unreadable)?;
    let times = Mp4Reader::video_frame_times(path).map_err(unreadable)?;
    let fps = f64::from(target_fps);
    let total = resample_frame_count_at_fps(times.len(), probe.fps(), target_fps).unwrap_or(0);
    let left = total.saturating_sub((from_s * fps).round() as usize);
    let mut shown = frames_shown(&times, probe.fps(), fps, from_s, max_frames.min(left));
    let first = shown.first().copied().unwrap_or(0);
    let count = shown.last().map_or(0, |last| last + 1 - first);
    let decoded = Mp4Reader::read_video_frames_rgb8(path, first, Some(count)).map_err(unreadable)?;
    let last = decoded
        .frame_count
        .checked_sub(1)
        .ok_or_else(|| MediaError::Codec(format!("the video {} has no frames", path.display())))?;
    shown.iter_mut().for_each(|frame| *frame = (*frame - first).min(last));
    let (width, height) = resolve_dst_size(decoded.width, decoded.height)?;
    let rgb_frames = fit_resampled_rgb8_frames(
        &decoded.data,
        decoded.frame_count,
        &shown,
        (decoded.width, decoded.height),
        (width, height),
        fit,
    )?;
    let audio_stereo = match audio_sample_rate.filter(|_| probe.has_audio) {
        Some(rate) => {
            let seconds = shown.len() as f64 / fps + 0.1;
            let sound = Mp4Reader::read_audio_stereo_f32(path, rate, Some(from_s), Some(seconds)).map_err(unreadable)?;
            trim_stereo_audio_to_frames(Some((sound.left, sound.right)), shown.len(), fps, rate)
        }
        None => None,
    };
    Ok(DecodedResampledVideo {
        width,
        height,
        num_frames: shown.len(),
        fps,
        rgb_frames,
        audio_stereo,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_audio_window_and_center_crop_invariants() {
        let (wl, wr) = extract_stereo_audio_window(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], -1, 5);
        assert_eq!(wl, vec![0.0, 1.0, 2.0, 3.0, 0.0]);
        assert_eq!(wr, vec![0.0, 4.0, 5.0, 6.0, 0.0]);
        let frame: Vec<u8> = (0u8..48).collect(); // 4x4 RGB
        let cropped = center_crop_rgb8_frames(&frame, 1, 4, 4, 2, 2);
        assert_eq!(cropped.len(), 2 * 2 * 3);

        assert_eq!(select_aac_sample_rate(Some(44_100)), 44_100);
        assert_eq!(select_aac_sample_rate(Some(32_000)), 32_000);
        assert_eq!(select_aac_sample_rate(Some(96_000)), 48_000);
        assert_eq!(select_aac_sample_rate(None), 48_000);

        // `extract_stereo_audio_window_at_frame`: exact rounding, backward/forward, and leading/trailing zero-pad.
        let sr = 32_000u32;
        let fps = 24.0_f64;
        let len = 64_000usize;
        let left: Vec<f32> = (0..len).map(|i| i as f32).collect();
        let right: Vec<f32> = (0..len).map(|i| -(i as f32)).collect();
        // Frame 30 -> sample = round(30 / 24 * 32000) = 40000; backward 1s -> [8000..40000).
        let (bl, br) =
            extract_stereo_audio_window_at_frame(&left, &right, 30, fps, sr, sr as usize, true);
        assert_eq!((bl.len(), br.len()), (32_000, 32_000));
        assert_eq!((bl[0], bl[31_999]), (8_000.0, 39_999.0));
        assert_eq!((br[0], br[31_999]), (-8_000.0, -39_999.0));
        // Frame 10 -> sample = round(10 / 24 * 32000) = 13333; backward 1s -> start = -18667 (zero-padded head).
        let (pl, pr) =
            extract_stereo_audio_window_at_frame(&left, &right, 10, fps, sr, sr as usize, true);
        assert_eq!(pl.len(), 32_000);
        assert!(pl[..18_667].iter().all(|&v| v == 0.0));
        assert_eq!((pl[18_667], pl[31_999]), (0.0, 13_332.0));
        assert_eq!((pr[18_667], pr[31_999]), (0.0, -13_332.0));
        // Frame 36 -> sample = 48000; forward 1s -> [48000..64000) + 16000 zero tail.
        let (fl, fr) =
            extract_stereo_audio_window_at_frame(&left, &right, 36, fps, sr, sr as usize, false);
        assert_eq!((fl[0], fl[15_999], fl[16_000]), (48_000.0, 63_999.0, 0.0));
        assert_eq!((fr[0], fr[15_999], fr[16_000]), (-48_000.0, -63_999.0, 0.0));

        // `slice_stereo_audio_for_frame_range`: full-clip passthrough preserves un-truncated PCM;
        // sub-range slices to exact rounded boundaries and clamps cleanly.
        let (full_l, full_r) =
            slice_stereo_audio_for_frame_range(&left, &right, 0, 48, 48, fps, sr);
        assert_eq!((full_l.len(), full_r.len()), (len, len));
        let (sub_l, sub_r) =
            slice_stereo_audio_for_frame_range(&left, &right, 12, 36, 48, fps, sr);
        // 12/24*32000 = 16000, 36/24*32000 = 48000
        assert_eq!((sub_l.len(), sub_l[0], *sub_l.last().unwrap()), (32_000, 16_000.0, 47_999.0));
        assert_eq!((sub_r.len(), sub_r[0], *sub_r.last().unwrap()), (32_000, -16_000.0, -47_999.0));
        // Inverted or past-end ranges clamp safely without panicking.
        let (inv_l, inv_r) =
            slice_stereo_audio_for_frame_range(&left, &right, 30, 10, 48, fps, sr);
        assert!(inv_l.is_empty() && inv_r.is_empty());
        let (clamped_l, _) =
            slice_stereo_audio_for_frame_range(&left, &right, 24, 100, 124, fps, sr);
        assert_eq!((clamped_l.len(), clamped_l[0]), (len - 32_000, 32_000.0));
    }

    #[test]
    fn frames_shown_follow_the_clips_own_times() {
        let steady = |fps: f64, frames: usize| -> Vec<f64> { (0..frames).map(|i| i as f64 / fps).collect() };
        // A steady clip gives the frames its rate says, the later of two as near.
        for fps in [24.0, 25.0, 30.0, 50.0, 60.0, 30_000.0 / 1_001.0] {
            let want: Vec<usize> = (0..200).map(|t| (t as f64 * fps / 24.0).round() as usize).collect();
            assert_eq!(frames_shown(&steady(fps, 600), fps, 24.0, 0.0, 200), want, "{fps}");
        }
        // 23.976 isn't 24: after a minute it is one and a half frames behind.
        let film = 24_000.0 / 1_001.0;
        assert_eq!(frames_shown(&steady(film, 2_000), film, 24.0, 60.0, 1), [1_439]);
        // Half the rate for its middle second.
        let mut slowed = steady(30.0, 30);
        slowed.extend((0..15).map(|i| 1.0 + f64::from(i) / 15.0));
        slowed.extend((0..30).map(|i| 2.0 + f64::from(i) / 30.0));
        assert_eq!(frames_shown(&slowed, 25.0, 2.0, 0.5, 4), [15, 30, 37, 45]);
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn a_picture_that_starts_late_comes_with_the_sound_of_its_moment() {
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("late.mp4");
        // Silent until its picture starts, 0.4 s in.
        let sound = "aevalsrc=0.5*sin(2764.6*t)*gte(t\\,0.4):s=48000:d=2";
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", sound, "-itsoffset", "0.4", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=30:d=1.6"])
            .args(["-map", "1:v", "-map", "0:a", "-fps_mode", "passthrough", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&clip)
            .status();
        assert!(made.unwrap().success());
        let decoded = decode_video_file_resampled_rgb8(&clip, 24, 0.0, 24, Some(48_000), FrameFit::Stretch, |w, h| Ok::<_, MediaError>((w, h))).unwrap();
        let heard = &decoded.audio_stereo.unwrap().0[..4_800];
        let level = (heard.iter().map(|v| v * v).sum::<f32>() / 4_800.0).sqrt();
        assert!((level - 0.354).abs() < 0.03, "{level}");
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn decode_audio_file_stereo_f32_max_seconds_handles_48khz_wav_and_standalone_containers() {
        let dir = tempfile::tempdir().unwrap();
        let wav_48k = dir.path().join("tone_48k_mono.wav");
        let flac_44k = dir.path().join("tone_44k_stereo.flac");
        let m4a_48k = dir.path().join("tone_48k_stereo.m4a");

        for (out_path, args) in [
            (
                &wav_48k,
                vec![
                    "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=2.0",
                    "-ac", "1", "-c:a", "pcm_s16le",
                ],
            ),
            (
                &flac_44k,
                vec![
                    "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=523:sample_rate=44100:duration=2.0",
                    "-ac", "2", "-c:a", "flac",
                ],
            ),
            (
                &m4a_48k,
                vec![
                    "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=659:sample_rate=48000:duration=2.0",
                    "-ac", "2", "-c:a", "aac", "-b:a", "128k",
                ],
            ),
        ] {
            let status = std::process::Command::new("ffmpeg")
                .args(&args)
                .arg(out_path)
                .status()
                .unwrap();
            assert!(status.success(), "ffmpeg failed generating {}", out_path.display());
        }

        for path in [&wav_48k, &flac_44k, &m4a_48k] {
            let (left, right) =
                decode_audio_file_stereo_f32_max_seconds(path, 32_000, Some(0.5))
                    .unwrap_or_else(|e| panic!("decode {} failed: {e}", path.display()));
            assert_eq!(left.len(), right.len(), "{}", path.display());
            assert!(
                !left.is_empty() && left.len() <= 16_000,
                "{}: expected (0, 16000] samples, got {}",
                path.display(),
                left.len()
            );
            assert!(left.iter().all(|v| v.is_finite()) && right.iter().all(|v| v.is_finite()));
            let rms = (left.iter().map(|v| v * v).sum::<f32>() / left.len() as f32).sqrt();
            // FFmpeg `lavfi` `sine` emits peak `0.125` (mono RMS `~0.0884`; `-ac 2` stereo encode
            // splits power by `1/sqrt(2)` -> `~0.0625`).
            assert!(
                rms > 0.05,
                "{}: unexpected near-silent RMS {rms}",
                path.display()
            );
            if path == &wav_48k {
                // Mono WAV upmixes via `pan=stereo|c0=c0|c1=c0` (equal L/R without -3 dB drop).
                assert!(
                    (rms - 0.0884).abs() < 0.015,
                    "{}: expected ~0.0884 mono-upmix RMS, got {rms}",
                    path.display()
                );
                assert_eq!(left, right);
            }
        }

        // `decode_audio_file_stereo_f32_range` seeks cleanly on both WAV fast-path (32 kHz) and
        // ffmpeg-decoded containers without restarting at 0:00 (`cr-710`).
        let wav_32k = dir.path().join("chirp_32k.wav");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v", "error", "-y", "-f", "lavfi", "-i",
                "aevalsrc=0.5*sin(2*PI*(200*t+250*t*t)):s=32000:d=2.0",
                "-ac", "2", "-c:a", "pcm_s16le",
            ])
            .arg(&wav_32k)
            .status()
            .unwrap();
        assert!(status.success());
        let (full_l, _) = decode_audio_file_stereo_f32_range(&wav_32k, 32_000, None, None).unwrap();
        let (mid_l, mid_r) =
            decode_audio_file_stereo_f32_range(&wav_32k, 32_000, Some(0.75), Some(0.5)).unwrap();
        assert_eq!((mid_l.len(), mid_r.len()), (16_000, 16_000));
        // Offset 0.75 s = sample 24_000 must match the full WAV slice sample-for-sample.
        for i in 0..16_000 {
            assert!(
                (mid_l[i] - full_l[24_000 + i]).abs() < 1e-6,
                "WAV range offset mismatch at sample {i}: {} vs {}",
                mid_l[i],
                full_l[24_000 + i]
            );
        }
        // Seeking past EOF returns empty slices cleanly.
        let (past_l, past_r) =
            decode_audio_file_stereo_f32_range(&wav_32k, 32_000, Some(5.0), Some(0.5)).unwrap();
        assert!(past_l.is_empty() && past_r.is_empty());
    }
}
