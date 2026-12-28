//! Pure-Rust video/audio crossfaders, shot-cut detector, WAV PCM decoder, and (under
//! `feature = "ffmpeg"`) hardened streaming BT.709 H.264/AAC [`Mp4StreamWriter`] and
//! [`Mp4Reader`].
//!
//! Security hardening across all `ffmpeg` / `ffprobe` paths:
//! - Explicit `file:<path>` `OsString` arguments paired with `-protocol_whitelist file[,pipe]`
//!   (blocking leading-`-` option injection and protocol-prefix injection).
//! - Symlink rejection (`reject_if_symlink`) + atomic `O_NOFOLLOW` + `create_new(true)` file
//!   creation (`create_new_file_no_follow`).
//! - Private `0o700` RAII temporary working directories (`TempDirGuard::create_private`) for
//!   intermediate mux files.
//! - Output-path aliasing checks and drained `stderr` threads (zero pipe deadlocks).

use std::f64::consts::FRAC_PI_2;
#[cfg(feature = "ffmpeg")]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "ffmpeg")]
use std::ffi::{OsStr, OsString};
#[cfg(feature = "ffmpeg")]
use std::fs::{self, DirBuilder, File, OpenOptions};
#[cfg(feature = "ffmpeg")]
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
#[cfg(feature = "ffmpeg")]
use std::path::{Path, PathBuf};
#[cfg(feature = "ffmpeg")]
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
#[cfg(feature = "ffmpeg")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(feature = "ffmpeg")]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(feature = "ffmpeg")]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(feature = "ffmpeg")]
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

#[cfg(feature = "ffmpeg")]
use crate::image::RgbImage;
#[cfg(feature = "ffmpeg")]
use crate::resize::CropRegion;
#[cfg(feature = "ffmpeg")]
use crate::signs::{self, Sign, Watch};
use crate::{MediaError, Result};

/// Default shot-cut picture block-mean MAD threshold (`0.08`).
pub const SHOT_CUT_MIN_PICTURE_MAD: f64 = 0.08;
/// Default shot-cut 16-bin RGB histogram total-variation threshold (`0.10`).
pub const SHOT_CUT_MIN_COLOUR_TV: f64 = 0.10;
/// Default shot-cut median outlier multiplier (`4.0`).
pub const SHOT_CUT_OUTLIER_MULT: f64 = 4.0;
/// Default target long-side resolution for shot-cut block-mean downsampling (`64`).
pub const SHOT_CUT_TARGET_SIDE: usize = 64;
/// Default shot-cut flash guard window in frames (`4`).
pub const SHOT_CUT_FLASH_GUARD_FRAMES: usize = 4;

#[cfg(feature = "ffmpeg")]
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Pure-Rust Video & Audio Crossfaders
// ============================================================================

/// Sample-grid phase convention for equal-power `cos`/`sin` half-pi audio crossfades.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioCrossfadePhase {
    /// Open-interval grid `theta[i] = ((i + 1) / (N + 1)) * (pi / 2)` (MiniMax-H3 `shot.py`).
    OpenInterval,
    /// Midpoint grid `theta[i] = ((i + 0.5) / N) * (pi / 2)` (LTX-2.5 `edits.py`).
    Midpoint,
}

/// Linear RGB8 blend of `amount` of `made` over `own` (`own * (1 - amount) + made * amount`).
///
/// When `round == true` (MiniMax-H3), rounds to nearest integer; when `round == false` (LTX-2.5),
/// truncates via `as u8` after clamping to `[0.0, 255.0]`.
pub fn blend_rgb8_frame(own: &[u8], made: &[u8], amount: f32, round: bool) -> Result<Vec<u8>> {
    if own.len() != made.len() {
        return Err(MediaError::Geometry(format!(
            "blend_rgb8_frame length mismatch: own={} vs made={}",
            own.len(),
            made.len()
        )));
    }
    if !amount.is_finite() {
        return Err(MediaError::Config(format!(
            "blend_rgb8_frame amount ({amount}) must be finite"
        )));
    }
    let a = amount.clamp(0.0, 1.0);
    if a >= 1.0 {
        return Ok(made.to_vec());
    }
    if a <= 0.0 {
        return Ok(own.to_vec());
    }
    let inv = 1.0 - a;
    if round {
        Ok(own
            .iter()
            .zip(made.iter())
            .map(|(&o, &m)| (inv * f32::from(o) + a * f32::from(m)).round().clamp(0.0, 255.0) as u8)
            .collect())
    } else {
        Ok(own
            .iter()
            .zip(made.iter())
            .map(|(&o, &m)| (f32::from(o) * inv + f32::from(m) * a).clamp(0.0, 255.0) as u8)
            .collect())
    }
}

/// Linear RGB8 video crossfade across `n` overlapping boundary frames:
/// `w_k = (k + 1) / (n + 1)` for `k in 0..n`.
pub fn crossfade_video_frames_rgb8(
    from_frames: &[&[u8]],
    to_frames: &[&[u8]],
    width: u32,
    height: u32,
    round: bool,
) -> Result<Vec<Vec<u8>>> {
    if from_frames.len() != to_frames.len() {
        return Err(MediaError::Geometry(format!(
            "video crossfade frame count mismatch: from={} vs to={}",
            from_frames.len(),
            to_frames.len()
        )));
    }
    let count = from_frames.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("video crossfade frame byte size overflow".into()))?;
    if expected_bytes == 0 {
        return Err(MediaError::Geometry(
            "video crossfade width and height must be positive".into(),
        ));
    }
    let mut blended = Vec::with_capacity(count);
    for (idx, (&a, &b)) in from_frames.iter().zip(to_frames.iter()).enumerate() {
        if a.len() != expected_bytes || b.len() != expected_bytes {
            return Err(MediaError::Geometry(format!(
                "frame {idx} byte len mismatch (from={}, to={}, expected={expected_bytes})",
                a.len(),
                b.len()
            )));
        }
        let w = ((idx + 1) as f32) / ((count + 1) as f32);
        blended.push(blend_rgb8_frame(a, b, w, round)?);
    }
    Ok(blended)
}

/// Equal-power cosine/sine crossfade across a single audio channel (`cos² + sin² == 1.0`).
pub fn crossfade_audio_equal_power(
    out: &[f32],
    into: &[f32],
    phase: AudioCrossfadePhase,
) -> Result<Vec<f32>> {
    if out.len() != into.len() {
        return Err(MediaError::Geometry(format!(
            "audio crossfade length mismatch: out={} vs into={}",
            out.len(),
            into.len()
        )));
    }
    let n = out.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut faded = Vec::with_capacity(n);
    match phase {
        AudioCrossfadePhase::OpenInterval => {
            let denom = (n + 1) as f64;
            for i in 0..n {
                let theta = ((i + 1) as f64 / denom) * FRAC_PI_2;
                let c = theta.cos() as f32;
                let s = theta.sin() as f32;
                faded.push(out[i] * c + into[i] * s);
            }
        }
        AudioCrossfadePhase::Midpoint => {
            let inv_n = 1.0_f64 / (n as f64);
            for i in 0..n {
                let turn = ((i as f64) + 0.5) * inv_n * FRAC_PI_2;
                let v = f64::from(out[i]) * turn.cos() + f64::from(into[i]) * turn.sin();
                faded.push(v as f32);
            }
        }
    }
    Ok(faded)
}

/// Equal-power crossfade across planar multi-channel waveforms (`[channels][samples]`).
pub fn crossfade_audio_planar(
    out: &[&[f32]],
    into: &[&[f32]],
    phase: AudioCrossfadePhase,
) -> Result<Vec<Vec<f32>>> {
    if out.len() != into.len() {
        return Err(MediaError::Geometry(format!(
            "planar audio crossfade channel mismatch: out={} vs into={}",
            out.len(),
            into.len()
        )));
    }
    out.iter()
        .zip(into.iter())
        .map(|(o, i)| crossfade_audio_equal_power(o, i, phase))
        .collect()
}

/// Equal-power cosine/sine stereo F32 audio crossfade over `[left, right]`.
pub fn crossfade_audio_stereo_f32(
    from: [&[f32]; 2],
    to: [&[f32]; 2],
    phase: AudioCrossfadePhase,
) -> Result<[Vec<f32>; 2]> {
    let n = from[0].len();
    if from[1].len() != n || to[0].len() != n || to[1].len() != n {
        return Err(MediaError::Geometry(format!(
            "audio crossfade length mismatch: from=[{}, {}], to=[{}, {}]",
            from[0].len(),
            from[1].len(),
            to[0].len(),
            to[1].len()
        )));
    }
    let left = crossfade_audio_equal_power(from[0], to[0], phase)?;
    let right = crossfade_audio_equal_power(from[1], to[1], phase)?;
    Ok([left, right])
}

/// Splice two stereo F32 buffers `[left, right]` with an equal-power cosine/sine overlap of
/// `fade_samples`, returning total length `a.len() + b.len() - eff_fade`.
pub fn splice_audio_crossfade_stereo_f32(
    a: [&[f32]; 2],
    b: [&[f32]; 2],
    fade_samples: usize,
    phase: AudioCrossfadePhase,
) -> Result<[Vec<f32>; 2]> {
    if a[0].len() != a[1].len() || b[0].len() != b[1].len() {
        return Err(MediaError::Geometry(
            "stereo left/right channel lengths must match".into(),
        ));
    }
    let eff_fade = fade_samples.min(a[0].len()).min(b[0].len());
    let a_keep = a[0].len() - eff_fade;
    let total = a_keep + eff_fade + (b[0].len() - eff_fade);
    let mut out_l = Vec::with_capacity(total);
    let mut out_r = Vec::with_capacity(total);
    out_l.extend_from_slice(&a[0][..a_keep]);
    out_r.extend_from_slice(&a[1][..a_keep]);
    if eff_fade > 0 {
        let [fl, fr] = crossfade_audio_stereo_f32(
            [&a[0][a_keep..], &a[1][a_keep..]],
            [&b[0][..eff_fade], &b[1][..eff_fade]],
            phase,
        )?;
        out_l.extend_from_slice(&fl);
        out_r.extend_from_slice(&fr);
    }
    out_l.extend_from_slice(&b[0][eff_fade..]);
    out_r.extend_from_slice(&b[1][eff_fade..]);
    Ok([out_l, out_r])
}

/// Where an audio crossfade is placed at an edit edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSpliceSide {
    /// Crossfade in the held context just outside the edit (`[start - fade, start)` / `[end, end + fade)`).
    Context,
    /// Crossfade just inside the edit (used at a shot change where no context is held across the cut).
    Inside,
    /// No crossfade (used at the take's start or end).
    None,
}

/// Splice planar `made` (`[channels][made_samples]`, whose sample `0` aligns with `sound`'s
/// sample `at`) over `sound[..][start..end]` in place with equal-power crossfades of `fade`
/// samples at `lead` and `tail` edges.
#[allow(clippy::too_many_arguments)]
pub fn splice_audio_waveform(
    sound: &mut [Vec<f32>],
    made: &[&[f32]],
    at: usize,
    start: usize,
    end: usize,
    lead: AudioSpliceSide,
    tail: AudioSpliceSide,
    fade: usize,
    phase: AudioCrossfadePhase,
) -> Result<()> {
    if sound.len() != made.len() {
        return Err(MediaError::Geometry(format!(
            "splice_audio_waveform channel mismatch: sound={} vs made={}",
            sound.len(),
            made.len()
        )));
    }
    if sound.is_empty() {
        return Ok(());
    }
    let sound_len = sound[0].len();
    let made_len = made[0].len();
    if sound.iter().any(|ch| ch.len() != sound_len) || made.iter().any(|ch| ch.len() != made_len) {
        return Err(MediaError::Geometry(
            "splice_audio_waveform requires uniform channel sample lengths".into(),
        ));
    }
    if end < start {
        return Err(MediaError::Geometry(format!(
            "splice_audio_waveform requires end ({end}) >= start ({start})"
        )));
    }
    let stop = sound_len.min(at.saturating_add(made_len));

    let put = |sound: &mut [Vec<f32>],
               lo_raw: usize,
               hi_raw: usize,
               fade_in: Option<bool>|
     -> Result<()> {
        let lo = lo_raw.max(at);
        let hi = hi_raw.min(stop);
        if hi <= lo {
            return Ok(());
        }
        let m_lo = lo - at;
        let m_hi = hi - at;
        for (ch_dst, ch_made) in sound.iter_mut().zip(made.iter()) {
            let new_slice = &ch_made[m_lo..m_hi];
            match fade_in {
                None => ch_dst[lo..hi].copy_from_slice(new_slice),
                Some(true) => {
                    let blended = crossfade_audio_equal_power(&ch_dst[lo..hi], new_slice, phase)?;
                    ch_dst[lo..hi].copy_from_slice(&blended);
                }
                Some(false) => {
                    let blended = crossfade_audio_equal_power(new_slice, &ch_dst[lo..hi], phase)?;
                    ch_dst[lo..hi].copy_from_slice(&blended);
                }
            }
        }
        Ok(())
    };

    let mut a = start;
    let mut b = end;
    match lead {
        AudioSpliceSide::Context => put(sound, start.saturating_sub(fade), start, Some(true))?,
        AudioSpliceSide::Inside => {
            put(sound, start, start.saturating_add(fade), Some(true))?;
            a = start.saturating_add(fade);
        }
        AudioSpliceSide::None => {}
    }
    match tail {
        AudioSpliceSide::Context => put(sound, end, end.saturating_add(fade), Some(false))?,
        AudioSpliceSide::Inside => {
            put(sound, end.saturating_sub(fade), end, Some(false))?;
            b = end.saturating_sub(fade);
        }
        AudioSpliceSide::None => {}
    }
    put(sound, a, b, None)
}

// ============================================================================
// Pure-Rust Shot-Change Detector (`detect_shot_cuts`)
// ============================================================================

/// Configuration for [`detect_shot_cuts_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShotCutConfig {
    /// Minimum block-mean RGB MAD in `[0, 1]` (default `0.08`).
    pub min_picture_mad: f64,
    /// Minimum 16-bin per-channel RGB histogram TV distance in `[0, 1]` (default `0.10`).
    pub min_colour_tv: f64,
    /// Multiplier over median consecutive frame delta (default `4.0`).
    pub outlier_mult: f64,
    /// Target long-side resolution for block-mean downsampling (default `64`).
    pub target_side: usize,
    /// Flash guard lookback/lookahead frames (default `4`).
    pub flash_guard_frames: usize,
}

impl Default for ShotCutConfig {
    fn default() -> Self {
        Self {
            min_picture_mad: SHOT_CUT_MIN_PICTURE_MAD,
            min_colour_tv: SHOT_CUT_MIN_COLOUR_TV,
            outlier_mult: SHOT_CUT_OUTLIER_MULT,
            target_side: SHOT_CUT_TARGET_SIDE,
            flash_guard_frames: SHOT_CUT_FLASH_GUARD_FRAMES,
        }
    }
}

impl ShotCutConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_picture_mad.is_finite() || self.min_picture_mad < 0.0 {
            return Err(MediaError::Config(format!(
                "min_picture_mad ({}) must be finite and >= 0",
                self.min_picture_mad
            )));
        }
        if !self.min_colour_tv.is_finite() || self.min_colour_tv < 0.0 {
            return Err(MediaError::Config(format!(
                "min_colour_tv ({}) must be finite and >= 0",
                self.min_colour_tv
            )));
        }
        if !self.outlier_mult.is_finite() || self.outlier_mult < 0.0 {
            return Err(MediaError::Config(format!(
                "outlier_mult ({}) must be finite and >= 0",
                self.outlier_mult
            )));
        }
        if self.target_side == 0 {
            return Err(MediaError::Config("target_side must be >= 1".into()));
        }
        Ok(())
    }
}

struct FrameMeasure {
    small_rgb: Vec<f64>,
    hist_48: [f64; 48],
}

fn measure_rgb8_frame(
    rgb: &[u8],
    width: usize,
    height: usize,
    target_side: usize,
) -> Result<FrameMeasure> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("RGB8 frame dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "RGB8 frame len {} does not match {width}x{height}x3 ({expected})",
            rgb.len()
        )));
    }
    let factor = (height.max(width) / target_side)
        .min(height.min(width))
        .max(1);
    let sh = height / factor;
    let sw = width / factor;
    let mut small_rgb = vec![0.0_f64; sh * sw * 3];
    let block_norm = 1.0_f64 / ((factor * factor) as f64 * 255.0);

    for by in 0..sh {
        for bx in 0..sw {
            let mut sum = [0u64; 3];
            for dy in 0..factor {
                let y = by * factor + dy;
                let row_off = (y * width + bx * factor) * 3;
                for dx in 0..factor {
                    let off = row_off + dx * 3;
                    sum[0] += u64::from(rgb[off]);
                    sum[1] += u64::from(rgb[off + 1]);
                    sum[2] += u64::from(rgb[off + 2]);
                }
            }
            let dst = (by * sw + bx) * 3;
            small_rgb[dst] = (sum[0] as f64) * block_norm;
            small_rgb[dst + 1] = (sum[1] as f64) * block_norm;
            small_rgb[dst + 2] = (sum[2] as f64) * block_norm;
        }
    }

    let mut counts = [0u64; 48];
    for px in rgb.as_chunks::<3>().0 {
        counts[(px[0] >> 4) as usize] += 1;
        counts[16 + (px[1] >> 4) as usize] += 1;
        counts[32 + (px[2] >> 4) as usize] += 1;
    }
    let inv_total = 1.0_f64 / ((width * height * 3) as f64);
    let mut hist_48 = [0.0_f64; 48];
    for (dst, &c) in hist_48.iter_mut().zip(counts.iter()) {
        *dst = (c as f64) * inv_total;
    }
    Ok(FrameMeasure { small_rgb, hist_48 })
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Detect shot-cut frame indices (first frame opening a new shot) using default thresholds.
pub fn detect_shot_cuts(frames: &[&[u8]], width: u32, height: u32) -> Result<Vec<usize>> {
    detect_shot_cuts_with_config(frames, width, height, ShotCutConfig::default())
}

/// Detect shot-cut frame indices with explicit [`ShotCutConfig`] thresholds.
pub fn detect_shot_cuts_with_config(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    cfg: ShotCutConfig,
) -> Result<Vec<usize>> {
    cfg.validate()?;
    if frames.len() < 3 {
        return Ok(Vec::new());
    }
    let (w, h) = (width as usize, height as usize);
    let measured: Vec<FrameMeasure> = frames
        .iter()
        .map(|f| measure_rgb8_frame(f, w, h, cfg.target_side))
        .collect::<Result<Vec<_>>>()?;

    let picture = |a: usize, b: usize| -> f64 {
        let sa = &measured[a].small_rgb;
        let sb = &measured[b].small_rgb;
        let sum: f64 = sa.iter().zip(sb.iter()).map(|(&x, &y)| (y - x).abs()).sum();
        sum / (sa.len() as f64)
    };
    let colour = |a: usize, b: usize| -> f64 {
        let ha = &measured[a].hist_48;
        let hb = &measured[b].hist_48;
        0.5 * ha
            .iter()
            .zip(hb.iter())
            .map(|(&x, &y)| (y - x).abs())
            .sum::<f64>()
    };

    let last = measured.len() - 1;
    let moved: Vec<f64> = (0..last).map(|i| picture(i, i + 1)).collect();
    let colour_diffs: Vec<f64> = (0..last).map(|i| colour(i, i + 1)).collect();

    let least_pic = cfg
        .min_picture_mad
        .max(cfg.outlier_mult * median_f64(&moved));
    let least_col = cfg
        .min_colour_tv
        .max(cfg.outlier_mult * median_f64(&colour_diffs));

    let changed =
        |a: usize, b: usize| -> bool { picture(a, b) >= least_pic && colour(a, b) >= least_col };

    let mut cuts = Vec::new();
    for i in 0..last {
        if !changed(i, i + 1) {
            continue;
        }
        let prev_ok = i == 0 || moved[i - 1] < least_pic;
        let next_ok = i + 1 >= last || moved[i + 1] < least_pic;
        if !prev_ok || !next_ok {
            continue;
        }
        let left_anchor = i.saturating_sub(cfg.flash_guard_frames);
        let right_anchor = i
            .saturating_add(1)
            .saturating_add(cfg.flash_guard_frames)
            .min(last);
        if changed(left_anchor, i + 1) && changed(i, right_anchor) {
            cuts.push(i + 1);
        }
    }
    Ok(cuts)
}

/// Closest shot cut within `snap_radius` frames of `edge`, breaking ties toward the earlier cut.
pub fn nearest_shot_cut(cuts: &[usize], edge: usize, snap_radius: usize) -> Option<usize> {
    cuts.iter()
        .copied()
        .filter(|&cut| cut.abs_diff(edge) <= snap_radius)
        .min_by_key(|&cut| (cut.abs_diff(edge), cut))
}

/// Detect shot cuts and return the closest cut within `snap_radius` frames of `target_frame`.
pub fn find_shot_cut_near(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    target_frame: usize,
    snap_radius: usize,
) -> Result<Option<usize>> {
    let cuts = detect_shot_cuts(frames, width, height)?;
    Ok(nearest_shot_cut(&cuts, target_frame, snap_radius))
}

// ============================================================================
// Pure-Rust WAV Stereo F32 Decoder (PCM 16-bit & IEEE Float 32-bit)
// ============================================================================

/// Decode an uncompressed RIFF/WAVE PCM16 (`format=1, 16-bit`) or IEEE float32 (`format=3, 32-bit`)
/// mono or stereo WAV byte buffer into planar `(left, right)` `f32` channels in `[-1.0, 1.0]`.
pub fn try_decode_wav_stereo_f32(bytes: &[u8]) -> Option<(Vec<f32>, Vec<f32>)> {
    try_decode_wav_stereo_f32_at_rate(bytes, None, None)
}

/// Sample-rate-checked and optionally length-capped variant of [`try_decode_wav_stereo_f32`].
/// Returns `None` if `expected_sample_rate` is `Some(sr)` and the WAV header's sample rate does
/// not match `sr`, allowing callers to fall back to resampling decode cleanly.
pub fn try_decode_wav_stereo_f32_at_rate(
    bytes: &[u8],
    expected_sample_rate: Option<u32>,
    max_samples: Option<usize>,
) -> Option<(Vec<f32>, Vec<f32>)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(size)?;
        if body_end > bytes.len() {
            return None;
        }
        if id == b"fmt " && size >= 16 {
            audio_fmt = u16::from_le_bytes(bytes[body_start..body_start + 2].try_into().ok()?);
            channels = u16::from_le_bytes(bytes[body_start + 2..body_start + 4].try_into().ok()?);
            sample_rate =
                u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().ok()?);
            bits_per_sample =
                u16::from_le_bytes(bytes[body_start + 14..body_start + 16].try_into().ok()?);
        } else if id == b"data" {
            pcm_data = Some(&bytes[body_start..body_end]);
        }
        pos = body_end.checked_add(size & 1)?;
    }
    let data = pcm_data?;
    if channels == 0 || channels > 2 {
        return None;
    }
    if expected_sample_rate.is_some_and(|want| sample_rate != want) {
        return None;
    }
    let cap = max_samples.unwrap_or(usize::MAX);
    let mut left = Vec::new();
    let mut right = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = (channels as usize) * 2;
            for frame in data.chunks_exact(frame_bytes).take(cap) {
                let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
                let r = if channels == 2 {
                    i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0
                } else {
                    l
                };
                left.push(l);
                right.push(r);
            }
            Some((left, right))
        }
        (3, 32) => {
            let frame_bytes = (channels as usize) * 4;
            for frame in data.chunks_exact(frame_bytes).take(cap) {
                let l = f32::from_le_bytes(frame[0..4].try_into().ok()?);
                let r = if channels == 2 {
                    f32::from_le_bytes(frame[4..8].try_into().ok()?)
                } else {
                    l
                };
                left.push(l);
                right.push(r);
            }
            Some((left, right))
        }
        _ => None,
    }
}

// ============================================================================
// Hardened Subprocess, Path, Symlink & `0o700` TempDir Helpers (`feature = "ffmpeg"`)
// ============================================================================

#[cfg(feature = "ffmpeg")]
pub(crate) fn validate_local_path_no_nul(path: &Path) -> Result<()> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(MediaError::Config(format!(
            "invalid local path {:?}: empty or contains NUL byte",
            path
        )));
    }
    Ok(())
}

/// Reject symlink targets before reading or writing (complementing atomic `O_NOFOLLOW` opens).
#[cfg(feature = "ffmpeg")]
pub(crate) fn reject_if_symlink(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(MediaError::Config(format!(
            "refusing to follow symlink path `{}`",
            path.display()
        )));
    }
    Ok(())
}

/// Atomically create a brand-new regular file with `platform::durable::open_nofollow`
/// and `create_new(true)`, refusing symlinks and pre-existing files.
#[cfg(feature = "ffmpeg")]
pub(crate) fn create_new_file_no_follow(path: &Path) -> Result<File> {
    validate_local_path_no_nul(path)?;
    reject_if_symlink(path)?;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    platform::durable::open_nofollow(path, &opts)
        .map_err(|e| MediaError::Io(std::io::Error::from(e)))
}

/// Atomically create a brand-new readable+writable regular file with
/// `platform::durable::open_nofollow` and `create_new(true)`, refusing symlinks and existing files.
#[cfg(feature = "ffmpeg")]
pub(crate) fn create_new_rw_file_no_follow(path: &Path) -> Result<File> {
    validate_local_path_no_nul(path)?;
    reject_if_symlink(path)?;

    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    platform::durable::open_nofollow(path, &opts)
        .map_err(|e| MediaError::Io(std::io::Error::from(e)))
}

/// Allowlisted `ffmpeg`/`ffprobe` demuxers for untrusted media files (cl-1365).
///
/// Excludes `image2` (sequence glob expansion), `concat`, `hls`, and playlist demuxers so a
/// crafted file can never instruct ffmpeg/ffprobe to open neighboring files or remote URLs.
#[cfg(feature = "ffmpeg")]
pub const FFMPEG_DEMUXERS: &str = "mov,matroska,avi,asf,mpeg,mpegts,flv,png_pipe,apng,jpeg_pipe,webp_pipe,gif,bmp_pipe,tiff_pipe,jpegxl_pipe,jpegxl_anim,psd_pipe,ico,mp3,ogg,flac,wav,aac,aiff,amr,ape,dsf";

/// Single-file picture demuxer selected from the first 12 bytes of `path` (or glob-safe extension
/// fallback when the path contains `*`, `?`, or `{`).
#[cfg(feature = "ffmpeg")]
pub fn ffmpeg_picture_demuxer(path: &Path) -> Option<&'static str> {
    let mut head = [0u8; 12];
    let read = File::open(path)
        .and_then(|mut file| file.read(&mut head))
        .unwrap_or(0);
    let by_content = match &head[..read] {
        [0xFF, 0xD8, 0xFF, ..] => Some("jpeg_pipe"),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P'] => Some("webp_pipe"),
        [b'G', b'I', b'F', b'8', ..] => Some("gif"),
        [b'B', b'M', _, _, _, _, 0, 0, 0, 0, ..] => Some("bmp_pipe"),
        [b'I', b'I', 0x2A, 0, ..] | [b'M', b'M', 0, 0x2A, ..] => Some("tiff_pipe"),
        [b'8', b'B', b'P', b'S', ..] => Some("psd_pipe"),
        _ => None,
    };
    if by_content.is_some() || !path.to_string_lossy().contains(['*', '?', '{']) {
        return by_content;
    }
    path.extension()
        .and_then(OsStr::to_str)
        .and_then(|extension| match extension.to_ascii_lowercase().as_str() {
            "png" => Some("png_pipe"),
            "apng" => Some("apng"),
            "jxl" => Some("jpegxl_pipe"),
            "ico" => Some("ico"),
            _ => None,
        })
}

/// Shared hardened `ffmpeg`/`ffprobe` input arguments (cl-1365): enforces `-max_pixels` at
/// [`crate::image::MAX_IMAGE_PIXELS`], restricts protocols to `file` (or `file,pipe`), restricts
/// demuxers to [`FFMPEG_DEMUXERS`], pins single-file picture demuxers, and appends `-i <path>`.
#[cfg(feature = "ffmpeg")]
pub fn ffmpeg_input_args(
    path: &Path,
    allow_pipe: bool,
    use_file_prefix: bool,
) -> Result<Vec<OsString>> {
    validate_local_path_no_nul(path)?;
    let whitelist = if allow_pipe { "file,pipe" } else { "file" };
    let mut args: Vec<OsString> = vec![
        OsString::from("-max_pixels"),
        OsString::from(crate::image::MAX_IMAGE_PIXELS.to_string()),
        OsString::from("-protocol_whitelist"),
        OsString::from(whitelist),
        OsString::from("-format_whitelist"),
        OsString::from(FFMPEG_DEMUXERS),
    ];
    if let Some(demuxer) = ffmpeg_picture_demuxer(path) {
        args.push(OsString::from("-f"));
        args.push(OsString::from(demuxer));
    }
    args.push(OsString::from("-i"));
    if use_file_prefix {
        args.push(ffmpeg_file_arg(path)?);
    } else {
        args.push(path.as_os_str().to_os_string());
    }
    Ok(args)
}

/// Spawn `cmd`, read at most `max_stdout_bytes` from stdout (never unbounded `.output()`), drain
/// stderr concurrently with a tail cap, and verify exit status.
#[cfg(feature = "ffmpeg")]
pub(crate) fn run_ffmpeg_stdout_bounded(cmd: Command, max_stdout_bytes: u64, context: &str) -> Result<Vec<u8>> {
    run_ffmpeg_stdout_bounded_cancellable(cmd, Stdio::null(), max_stdout_bytes, None, context)
}

#[cfg(feature = "ffmpeg")]
fn run_ffmpeg_stdout_bounded_cancellable(
    mut cmd: Command,
    stdin: Stdio,
    max_stdout_bytes: u64,
    cancel: Option<&AtomicBool>,
    context: &str,
) -> Result<Vec<u8>> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return Err(MediaError::Runtime(format!("{context} cancelled"))); }
    let (mut child, _watch) = signs::start(cmd.stdin(stdin).stdout(Stdio::piped()).stderr(Stdio::piped()))
        .map_err(|e| MediaError::Runtime(format!("failed to invoke {context}: {e}")))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| MediaError::Runtime(format!("{context} missing piped stdout")))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| MediaError::Runtime(format!("{context} missing piped stderr")))?;
    let stderr_handle = spawn_stderr_drain(stderr);
    let (mut out, mut chunk) = (Vec::new(), [0u8; 64 * 1024]);
    let abort = |child: &mut Child, h: JoinHandle<Vec<u8>>, err: MediaError| { let _ = child.kill(); let _ = child.wait(); let _ = h.join(); Err(err) };
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return abort(&mut child, stderr_handle, MediaError::Runtime(format!("{context} cancelled"))); }
        match stdout.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => { out.extend_from_slice(&chunk[..n]); if (out.len() as u64) > max_stdout_bytes { return abort(&mut child, stderr_handle, MediaError::Geometry(format!("image_too_large: {context} output exceeded bounded limit of {max_stdout_bytes} bytes"))); } }
            Err(e) => return abort(&mut child, stderr_handle, MediaError::Runtime(format!("failed reading {context} stdout: {e}"))),
        }
    }

    let status = child
        .wait()
        .map_err(|e| MediaError::Runtime(format!("failed waiting on {context}: {e}")))?;
    let stderr_bytes = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        let stderr_text = String::from_utf8_lossy(&stderr_bytes);
        if stderr_text.contains("exceeds specified max pixel count") {
            return Err(MediaError::Geometry(format!(
                "image_too_large: {context} refused input over {} MP: {}",
                crate::image::MAX_IMAGE_PIXELS / 1_000_000,
                stderr_text.trim()
            )));
        }
        return Err(MediaError::Runtime(format!(
            "{context} failed ({status}): {}",
            stderr_text.trim()
        )));
    }
    Ok(out)
}

/// Format a local filesystem path as an explicit `file:<path>` `OsString` argument for
/// `ffmpeg`/`ffprobe` (paired with `-protocol_whitelist file[,pipe]`).
#[cfg(feature = "ffmpeg")]
pub(crate) fn ffmpeg_file_arg(path: &Path) -> Result<OsString> {
    validate_local_path_no_nul(path)?;
    let mut arg = OsString::from("file:");
    arg.push(path.as_os_str());
    Ok(arg)
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn comparable_path_key(path: &Path) -> Result<PathBuf> {
    validate_local_path_no_nul(path)?;
    if let Ok(canon) = fs::canonicalize(path) {
        return Ok(canon);
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    match path.file_name() {
        Some(name) => Ok(canon_parent.join(name)),
        None => Ok(canon_parent),
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) struct TempDirGuard {
    path: PathBuf,
}

#[cfg(feature = "ffmpeg")]
impl TempDirGuard {
    /// Atomically create a private (`0o700` on Unix) temporary working directory under `parent`,
    /// retrying on `AlreadyExists` to defeat predictable-filename symlink pre-creation races.
    pub(crate) fn create_private(parent: &Path, tag: &str) -> Result<Self> {
        let pid = std::process::id();
        for _ in 0..1024 {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".cozy_media_{tag}_{pid}_{id}"));
            #[cfg_attr(not(unix), allow(unused_mut))]
            let mut builder = DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Err(MediaError::Runtime(format!(
            "failed to create unique private temp directory under {}",
            parent.display()
        )))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(feature = "ffmpeg")]
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(feature = "ffmpeg")]
const MAX_STDERR_TAIL_BYTES: usize = 128 * 1024;

#[cfg(feature = "ffmpeg")]
fn spawn_stderr_drain(mut stderr: ChildStderr) -> JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut tail = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match stderr.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    tail.extend_from_slice(&buf[..n]);
                    if tail.len() > MAX_STDERR_TAIL_BYTES {
                        let excess = tail.len() - MAX_STDERR_TAIL_BYTES;
                        tail.drain(..excess);
                    }
                }
            }
        }
        tail
    })
}

/// Parse `(major, minor)` from `ffmpeg -version` output (or bare `"4.4.2"`, `"n6.0"`, etc.).
pub fn parse_ffmpeg_version(output: &str) -> Option<(u32, u32)> {
    let first = output.lines().find(|l| !l.trim().is_empty())?.trim();
    let token = first.strip_prefix("ffmpeg version ").unwrap_or(first).split_whitespace().next()?;
    let mut parts = token.strip_prefix('n').unwrap_or(token).split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor_digits: String = parts.next()?.chars().take_while(char::is_ascii_digit).collect();
    (!minor_digits.is_empty()).then(|| minor_digits.parse().ok()).flatten().map(|m| (major, m))
}

/// Whether `ffmpeg -version` output supports `-fps_mode` (FFmpeg `>= 5.1`, or git `N-107268+`).
pub fn ffmpeg_version_supports_fps_mode(output: &str) -> bool {
    if let Some(ver) = parse_ffmpeg_version(output) { return ver >= (5, 1); }
    let Some(first) = output.lines().find(|l| !l.trim().is_empty()) else { return false; };
    let token = first.trim().strip_prefix("ffmpeg version ").unwrap_or(first.trim()).split_whitespace().next().unwrap_or("");
    token.strip_prefix("N-")
        .and_then(|r| r.chars().take_while(char::is_ascii_digit).collect::<String>().parse::<u32>().ok())
        .is_some_and(|rev| rev >= 107_268)
}

/// One-time cached `ffmpeg -version` probe (`true` on FFmpeg `>= 5.1`, `false` for `-vsync` fallback).
#[cfg(feature = "ffmpeg")]
pub fn ffmpeg_supports_fps_mode() -> bool {
    static SUPPORTS_FPS_MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTS_FPS_MODE.get_or_init(|| {
        Command::new("ffmpeg").arg("-version").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).output()
            .ok().is_some_and(|o| o.status.success() && ffmpeg_version_supports_fps_mode(&String::from_utf8_lossy(&o.stdout)))
    })
}

/// Returns `["-fps_mode", "passthrough"]` on FFmpeg `>= 5.1`, else `["-vsync", "0"]`.
#[cfg(feature = "ffmpeg")]
pub fn ffmpeg_passthrough_args() -> [&'static str; 2] {
    if ffmpeg_supports_fps_mode() { ["-fps_mode", "passthrough"] } else { ["-vsync", "0"] }
}

/// Returns `["-fps_mode", "vfr"]` on FFmpeg `>= 5.1`, else `["-vsync", "vfr"]`.
#[cfg(feature = "ffmpeg")]
pub fn ffmpeg_vfr_args() -> [&'static str; 2] {
    if ffmpeg_supports_fps_mode() { ["-fps_mode", "vfr"] } else { ["-vsync", "vfr"] }
}

/// Return true if `ffmpeg` is invocable on `PATH`.
#[cfg(feature = "ffmpeg")]
pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Return true if `ffprobe` is invocable on `PATH`.
#[cfg(feature = "ffmpeg")]
pub fn ffprobe_available() -> bool {
    Command::new("ffprobe")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn run_ffmpeg_checked(args: &[&OsStr]) -> Result<()> {
    let out = signs::output(Command::new("ffmpeg").args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()))
        .map_err(|e| MediaError::Runtime(format!("failed to invoke ffmpeg: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(MediaError::Runtime(format!(
            "ffmpeg failed ({}): {}",
            out.status,
            stderr.trim()
        )));
    }
    Ok(())
}

// ============================================================================
// Streaming BT.709 H.264/AAC MP4 Writer (`Mp4StreamWriter`)
// ============================================================================

/// Color range signaling for BT.709 H.264 streams.
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoColorRange {
    /// Full-range (`pc` / `0..255`).
    #[default]
    Full,
    /// Limited TV range (`tv` / `16..235`).
    Limited,
}

/// How [`Mp4StreamWriter`] writes the stereo sound it's given (`32 kHz` `fltp` AAC by default).
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mp4AudioConfig {
    pub sample_rate: u32,
    pub bitrate_kbps: u32,
}

#[cfg(feature = "ffmpeg")]
impl Default for Mp4AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 32_000,
            bitrate_kbps: 192,
        }
    }
}

/// Configuration for streaming BT.709 H.264/AAC MP4 output.
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mp4StreamWriterConfig {
    pub output_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Optional exact rational frame rate `(num, den)` (e.g. `(30000, 1001)` for 29.97 fps or
    /// `(24000, 1001)` for 23.976 fps). When `Some((num, den))`, overrides integer `fps` and
    /// emits `-r {num}/{den}` to `ffmpeg` so fractional rates never drift against audio.
    #[serde(default)]
    pub fps_rational: Option<(u32, u32)>,
    /// Optional explicit H.264 GOP / keyframe interval (`Some(1)` for all-intra + `-bf 0`).
    pub keyframe_interval: Option<u32>,
    /// `libx264` CRF quality target (default `18`).
    pub crf: u8,
    /// `libx264` speed preset (default `"medium"`).
    pub preset: String,
    /// Color range (BT.709 primaries/transfer/matrix, default `Full`).
    pub color_range: VideoColorRange,
    /// How a sound given to [`Mp4StreamWriter::start`] is written.
    pub audio: Mp4AudioConfig,
    /// ALAC in place of AAC, which spoils the first 25 ms of a sound that starts loud.
    pub lossless_audio: bool,
    /// Optional container metadata tags (written via `-movflags +faststart+use_metadata_tags`).
    pub metadata: BTreeMap<String, String>,
    /// Optional explicit `ffmpeg` binary path (defaults to `"ffmpeg"` on `PATH`).
    pub ffmpeg_bin: Option<PathBuf>,
}

#[cfg(feature = "ffmpeg")]
impl Mp4StreamWriterConfig {
    /// Standard 24 fps BT.709 full-range H.264 + 32 kHz stereo AAC MP4 config.
    pub fn new(output_path: impl Into<PathBuf>, width: u32, height: u32) -> Self {
        Self {
            output_path: output_path.into(),
            width,
            height,
            fps: 24,
            fps_rational: None,
            keyframe_interval: None,
            crf: 18,
            preset: "medium".into(),
            color_range: VideoColorRange::Full,
            audio: Mp4AudioConfig::default(),
            lossless_audio: false,
            metadata: BTreeMap::new(),
            ffmpeg_bin: None,
        }
    }

    /// All-intra (`keyframe_interval = 1`, `-bf 0`) 24 fps BT.709 MP4 config (e.g. `orbit`).
    pub fn all_intra(output_path: impl Into<PathBuf>, width: u32, height: u32) -> Self {
        Self::new(output_path, width, height).with_keyframe_interval(1)
    }

    pub fn with_metadata_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    pub fn with_keyframe_interval(mut self, gop: u32) -> Self {
        self.keyframe_interval = Some(gop);
        self
    }

    pub fn with_preset(mut self, preset: impl Into<String>) -> Self {
        self.preset = preset.into();
        self
    }

    pub fn with_fps(mut self, fps: u32) -> Self {
        self.fps = fps;
        self.fps_rational = None;
        self
    }

    /// Configure an exact rational frame rate `(num, den)` (e.g. `(30000, 1001)` for 29.97 fps).
    pub fn with_fps_rational(mut self, num: u32, den: u32) -> Self {
        self.fps_rational = Some((num, den));
        if num > 0 && den > 0 {
            self.fps = ((f64::from(num) / f64::from(den)).round() as u32).max(1);
        }
        self
    }

    fn ffmpeg_fps_arg(&self) -> String {
        match self.fps_rational {
            Some((num, den)) => format!("{num}/{den}"),
            None => self.fps.to_string(),
        }
    }

    pub fn with_crf(mut self, crf: u8) -> Self {
        self.crf = crf;
        self
    }

    /// For a model's video that's kept: written so that `splice_video` can put a part behind it without encoding it again. x264's faster
    /// presets leave false edges, which build up until the next key frame and are gone there at once (cr-696).
    pub fn for_keeping(self) -> Self {
        let (preset, crf) = crate::splice::WRITTEN[0];
        self.with_preset(preset).with_crf(crf)
    }

    /// For a part that `splice_video` encodes again: next to nothing is lost before that.
    pub fn for_splicing(mut self) -> Self {
        self.preset = "ultrafast".into();
        self.crf = 8;
        self.lossless_audio = true;
        self
    }

    pub fn with_color_range(mut self, color_range: VideoColorRange) -> Self {
        self.color_range = color_range;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(2)
            || !self.height.is_multiple_of(2)
        {
            return Err(MediaError::Config(format!(
                "MP4 video dimensions ({}x{}) must be positive even integers for yuv420p H.264",
                self.width, self.height
            )));
        }
        if let Some((num, den)) = self.fps_rational {
            if num == 0 || den == 0 {
                return Err(MediaError::Config(format!(
                    "MP4 fps_rational ({num}/{den}) must have positive numerator and denominator"
                )));
            }
        } else if self.fps == 0 {
            return Err(MediaError::Config("MP4 fps must be positive".into()));
        }
        if let Some(0) = self.keyframe_interval {
            return Err(MediaError::Config(
                "MP4 keyframe_interval must be >= 1".into(),
            ));
        }
        if self.audio.sample_rate == 0 {
            return Err(MediaError::Config("MP4 audio sample_rate must be positive".into()));
        }
        Ok(())
    }
}

/// Summary returned by [`Mp4StreamWriter::finish`].
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mp4WriteSummary {
    pub output_path: PathBuf,
    pub frames_written: usize,
    pub audio_samples_written: usize,
    pub has_audio: bool,
}

#[cfg(feature = "ffmpeg")]
impl Mp4WriteSummary {
    /// Verify this mux wrote a positive, exact `expected_frames` count.
    pub fn verify_frames(&self, expected_frames: usize) -> Result<()> {
        if expected_frames == 0 || self.frames_written != expected_frames {
            return Err(MediaError::Runtime(format!(
                "incomplete MP4 mux: wrote {}/{expected_frames} frames",
                self.frames_written
            )));
        }
        Ok(())
    }
}

/// x264's memory goes by its threads. Left alone it takes three for two cores: at 3840 × 2160 1.2 GB on 4 cores, 7.3 on 64 (cr-714).
/// And no more than one for 32 rows of pixels, as it does by itself.
#[cfg(feature = "ffmpeg")]
fn x264_threads(height: u32) -> usize {
    let cores = thread::available_parallelism().map_or(8, |cores| cores.get());
    (cores * 3 / 2).min(12).min(height as usize / 32).max(1)
}

/// What `ffmpeg` and the frames that wait for it take in RAM while an MP4 of this size is written: measured with 12 threads.
pub const fn mp4_writer_bytes(width: usize, height: usize, chunk_frames: usize) -> usize {
    width * height * (210 + 2 * 3 * chunk_frames)
}

/// The pictures that wait for `ffmpeg` take no more than this, or are one chunk.
#[cfg(feature = "ffmpeg")]
const MP4_WAITING_BYTES: usize = 256 << 20;

/// How many bytes of pictures wait for `ffmpeg`. `None`: nobody writes any more, and nobody waits for it.
#[cfg(feature = "ffmpeg")]
struct Waiting {
    bytes: Mutex<Option<usize>>,
    fewer: Condvar,
}

#[cfg(feature = "ffmpeg")]
impl Waiting {
    fn new() -> Arc<Self> {
        Arc::new(Self { bytes: Mutex::new(Some(0)), fewer: Condvar::new() })
    }

    fn add(&self, bytes: usize) {
        let waiting = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        let full = |waiting: &mut Option<usize>| waiting.is_some_and(|waiting| waiting > 0 && waiting + bytes > MP4_WAITING_BYTES);
        let mut waiting = self.fewer.wait_while(waiting, full).unwrap_or_else(|e| e.into_inner());
        *waiting = waiting.map(|waiting| waiting + bytes);
    }

    fn change(&self, to: impl FnOnce(usize) -> Option<usize>) {
        let mut waiting = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *waiting = waiting.and_then(to);
        self.fewer.notify_all();
    }
}

/// Once this is gone, nobody waits any more: the next chunk finds that nobody writes.
#[cfg(feature = "ffmpeg")]
struct Writing(Arc<Waiting>);

#[cfg(feature = "ffmpeg")]
impl Drop for Writing {
    fn drop(&mut self) {
        self.0.change(|_| None);
    }
}

#[cfg(feature = "ffmpeg")]
fn spawn_stdin_writer(
    mut stdin: ChildStdin,
    frame_bytes: usize,
    rx: Receiver<Vec<u8>>,
    waiting: Arc<Waiting>,
) -> JoinHandle<std::io::Result<()>> {
    let sign = Sign::of_this_run();
    thread::spawn(move || {
        let waiting = Writing(waiting);
        while let Ok(chunk) = rx.recv() {
            waiting.0.change(|waiting| Some(waiting - chunk.len()));
            // Frame by frame: a decoder hands over dozens at once.
            for frame in chunk.chunks(frame_bytes) {
                stdin.write_all(frame)?;
                sign.iter().for_each(Sign::give);
            }
        }
        Ok(())
    })
}

/// Both sides of a sound to a new file at `path`, a sample of each in turn.
#[cfg(feature = "ffmpeg")]
fn write_stereo_f32(path: &Path, (left, right): (&[f32], &[f32])) -> Result<()> {
    let mut file = BufWriter::new(create_new_file_no_follow(path)?);
    for sample in left.iter().zip(right).flat_map(|(l, r)| [l, r]) {
        file.write_all(&sample.clamp(-1.0, 1.0).to_le_bytes())?;
    }
    Ok(file.flush()?)
}

/// Streaming BT.709 H.264/AAC MP4 writer accepting incremental RGB8 chunks so full-clip decoded
/// frames never accumulate in RAM.
#[cfg(feature = "ffmpeg")]
pub struct Mp4StreamWriter {
    config: Mp4StreamWriterConfig,
    frame_bytes: usize,
    frames_written: usize,
    audio_samples: Option<usize>,
    video_child: Option<Child>,
    video_tx: Option<Sender<Vec<u8>>>,
    waiting: Arc<Waiting>,
    stdin_thread: Option<JoinHandle<std::io::Result<()>>>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
    /// Holds the sound while `ffmpeg` reads it.
    sound_dir: Option<TempDirGuard>,
    _watch: Watch,
}

#[cfg(feature = "ffmpeg")]
impl Mp4StreamWriter {
    /// Start an MP4 of `sound`, its left and right side whole (`[-1.0, 1.0]`), and the pictures pushed after this.
    /// The output's folder has to be there: one that has gone meanwhile stays gone.
    pub fn start(config: Mp4StreamWriterConfig, sound: Option<(&[f32], &[f32])>) -> Result<Self> {
        config.validate()?;
        if let Some((left, right)) = sound
            && (left.is_empty() || left.len() != right.len())
        {
            return Err(MediaError::Geometry(format!("the sound's sides must be as long, and not empty: left={} right={}", left.len(), right.len())));
        }
        validate_local_path_no_nul(&config.output_path)?;
        reject_if_symlink(&config.output_path)?;
        let ffmpeg_bin = config
            .ffmpeg_bin
            .clone()
            .unwrap_or_else(|| PathBuf::from("ffmpeg"));
        let frame_bytes = (config.width as usize)
            .checked_mul(config.height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("RGB8 frame byte size overflow".into()))?;

        let parent = config
            .output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(std::io::Error::new(ErrorKind::NotFound, format!("{} isn't a folder", parent.display())).into());
        }

        let sound_dir = sound.map(|sound| -> Result<_> {
            let dir = TempDirGuard::create_private(parent, "mux")?;
            let path = dir.path().join("audio.f32le");
            write_stereo_f32(&path, sound)?;
            Ok((path, dir))
        });
        let (sound_path, sound_dir) = sound_dir.transpose()?.unzip();

        let fps_arg = config.ffmpeg_fps_arg();
        let target_arg = ffmpeg_file_arg(&config.output_path)?;
        let mut cmd = Command::new(&ffmpeg_bin);
        cmd.args([
            "-y",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
        ])
        .arg(format!("{}x{}", config.width, config.height))
        .args(["-r", &fps_arg, "-i", "pipe:0"]);
        if let Some(path) = &sound_path {
            let (codec, format) = if config.lossless_audio { ("alac", "s32p") } else { ("aac", "fltp") };
            let rate = config.audio.sample_rate.to_string();
            cmd.args(["-protocol_whitelist", "file", "-f", "f32le", "-ar", &rate, "-ac", "2", "-i"])
                .arg(ffmpeg_file_arg(path)?)
                .args(["-map", "0:v:0", "-map", "1:a:0", "-c:a", codec, "-b:a", &format!("{}k", config.audio.bitrate_kbps)])
                .args(["-af", &format!("aformat=sample_fmts={format}:sample_rates={rate}:channel_layouts=stereo")]);
        }

        // Exact BT.709 color conversion + explicit container/VUI color signaling. From FFmpeg 7.1
        // the frames' tags override the encoder options, so the frames carry them too.
        let (vf_range, range_flag) = match config.color_range {
            VideoColorRange::Full => ("full", "pc"),
            VideoColorRange::Limited => ("limited", "tv"),
        };
        cmd.args([
            "-vf",
            &format!(
                "scale=in_range=full:out_range={vf_range}:in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:range={vf_range}"
            ),
            "-c:v",
            "libx264",
            "-preset",
            &config.preset,
            "-crf",
            &config.crf.to_string(),
            "-threads:v",
            &x264_threads(config.height).to_string(),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            range_flag,
        ]);

        if let Some(gop) = config.keyframe_interval {
            cmd.args(["-g", &gop.to_string(), "-keyint_min", &gop.to_string()]);
            if gop == 1 {
                cmd.args(["-bf", "0"]);
            }
        }

        cmd.args(["-movflags", "+faststart+use_metadata_tags"]);
        for (k, v) in &config.metadata {
            cmd.args(["-metadata", &format!("{k}={v}")]);
        }

        cmd.arg(&target_arg)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let (mut child, watch) = signs::start(&mut cmd).map_err(|e| {
            MediaError::Runtime(format!(
                "failed to spawn ffmpeg ({}) for MP4 stream writer: {e}",
                ffmpeg_bin.display()
            ))
        })?;
        let stderr_thread = child.stderr.take().map(spawn_stderr_drain);
        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stderr_thread {
                    let _ = h.join();
                }
                return Err(MediaError::Runtime("ffmpeg stdin pipe unavailable".into()));
            }
        };

        let (video_tx, video_rx) = mpsc::channel::<Vec<u8>>();
        let waiting = Waiting::new();
        let stdin_thread = spawn_stdin_writer(stdin, frame_bytes, video_rx, Arc::clone(&waiting));

        Ok(Self {
            config,
            frame_bytes,
            frames_written: 0,
            audio_samples: sound.map(|(left, _)| left.len()),
            video_child: Some(child),
            video_tx: Some(video_tx),
            waiting,
            stdin_thread: Some(stdin_thread),
            stderr_thread,
            sound_dir,
            _watch: watch,
        })
    }

    /// Hands `frame_count` frames to the thread that writes to `ffmpeg`. Waits while [`MP4_WAITING_BYTES`] are waiting there.
    pub fn push_rgb8_chunk(&mut self, rgb8: &[u8], frame_count: usize) -> Result<()> {
        self.validate_rgb8_chunk(rgb8.len(), frame_count)?;
        if frame_count == 0 {
            return Ok(());
        }
        self.send_rgb8_chunk(rgb8.to_vec(), frame_count)
    }

    /// Zero-copy variant of [`Self::push_rgb8_chunk`] taking ownership of an `RGB8` buffer.
    pub fn push_rgb8_chunk_owned(&mut self, rgb8: Vec<u8>, frame_count: usize) -> Result<()> {
        self.validate_rgb8_chunk(rgb8.len(), frame_count)?;
        if frame_count == 0 {
            return Ok(());
        }
        self.send_rgb8_chunk(rgb8, frame_count)
    }

    fn validate_rgb8_chunk(&self, byte_len: usize, frame_count: usize) -> Result<()> {
        let expected = self
            .frame_bytes
            .checked_mul(frame_count)
            .ok_or_else(|| MediaError::Geometry("RGB8 chunk byte size overflow".into()))?;
        if byte_len != expected {
            return Err(MediaError::Geometry(format!(
                "RGB8 chunk byte len {byte_len} != {frame_count} frames * {} B = {expected}",
                self.frame_bytes
            )));
        }
        Ok(())
    }

    fn send_rgb8_chunk(&mut self, rgb8: Vec<u8>, frame_count: usize) -> Result<()> {
        let Some(tx) = self.video_tx.as_ref() else {
            return Err(MediaError::Runtime("ffmpeg stdin closed".into()));
        };
        self.waiting.add(rgb8.len());
        if tx.send(rgb8).is_err() {
            self.end()?;
            return Err(MediaError::Runtime("ffmpeg stdin closed".into()));
        }
        self.frames_written += frame_count;
        Ok(())
    }

    /// Finalize the MP4 container once the last picture is encoded.
    pub fn finish(mut self) -> Result<Mp4WriteSummary> {
        self.end()?;
        drop(self.sound_dir.take());
        Ok(Mp4WriteSummary {
            output_path: self.config.output_path.clone(),
            frames_written: self.frames_written,
            audio_samples_written: self.audio_samples.unwrap_or(0),
            has_audio: self.audio_samples.is_some(),
        })
    }

    /// Finalize the MP4 container and verify `expected_frames > 0` and exact `frames_written`.
    pub fn finish_verified(self, expected_frames: usize) -> Result<Mp4WriteSummary> {
        let summary = self.finish()?;
        summary.verify_frames(expected_frames)?;
        Ok(summary)
    }

    /// Waits until ffmpeg has ended; if it failed, the error is what ffmpeg said.
    fn end(&mut self) -> Result<()> {
        drop(self.video_tx.take());
        let mut deferred_broken_pipe: Option<std::io::Error> = None;
        if let Some(h) = self.stdin_thread.take() {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) if err.kind() == ErrorKind::BrokenPipe => {
                    deferred_broken_pipe = Some(err);
                }
                Ok(Err(err)) => return Err(err.into()),
                Err(_) => {
                    return Err(MediaError::Runtime(
                        "ffmpeg stdin writer thread panicked".into(),
                    ));
                }
            }
        }
        let Some(mut child) = self.video_child.take() else {
            return Err(MediaError::Runtime("ffmpeg has already ended".into()));
        };
        let status = child.wait()?;
        let stderr_bytes = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            return Err(MediaError::Runtime(format!(
                "ffmpeg video encode failed ({status}): {}",
                stderr.trim()
            )));
        }
        deferred_broken_pipe.map_or(Ok(()), |err| Err(err.into()))
    }
}

/// Encode packed `RGB8` frames (plus optional stereo F32 PCM) via [`Mp4StreamWriter`] to
/// `cfg.output_path`, optionally verify `frame_count > 0` and exact frames written, and return
/// the finished MP4 bytes.
#[cfg(feature = "ffmpeg")]
pub fn mux_rgb8_mp4_bytes(
    cfg: Mp4StreamWriterConfig,
    frames_rgb: &[u8],
    frame_count: usize,
    audio: Option<(&[f32], &[f32])>,
    verify_frames: bool,
) -> Result<Vec<u8>> {
    let out_path = cfg.output_path.clone();
    let mut writer = Mp4StreamWriter::start(cfg, audio)?;
    writer.push_rgb8_chunk(frames_rgb, frame_count)?;
    if verify_frames {
        let _ = writer.finish_verified(frame_count)?;
    } else {
        let _ = writer.finish()?;
    }
    Ok(fs::read(&out_path)?)
}

/// Probed audio stream summary for a video container or standalone audio file (WAV/MP3/FLAC/M4A/OGG).
#[cfg(feature = "ffmpeg")]
struct AudioSourceProbe {
    has_audio: bool,
    /// How long after the file's start its picture does.
    picture_from_s: f64,
    /// When its picture starts on the file's own clock, which an MPEG file doesn't start at 0; its
    /// sound's start, if it has no picture.
    picture_at_s: f64,
    sound_at_s: f64,
    audio_channels: Option<u16>,
    /// As ffprobe names it; `None` where the file has none.
    audio_layout: Option<String>,
}

#[cfg(feature = "ffmpeg")]
impl AudioSourceProbe {
    /// The filter that makes the sound stereo. FFmpeg's own way plays a mono track 3 dB quieter.
    fn to_stereo(&self) -> &'static str {
        if self.audio_channels == Some(1) {
            "pan=stereo|c0=c0|c1=c0"
        } else {
            "aformat=channel_layouts=stereo"
        }
    }

    /// The filter that gives the sound a layout every player knows: its own if that's mono, 5.1 or 7.1,
    /// else stereo. What else FFmpeg can write as AAC differs by version, and not every player reads it.
    fn to_common_layout(&self) -> &'static str {
        match (self.audio_layout.as_deref(), self.audio_channels) {
            (Some("mono"), _) | (None, Some(1)) => "aformat=channel_layouts=mono",
            // Its side channels are the back ones of AAC's 5.1.
            (Some("5.1" | "5.1(side)"), _) | (None, Some(6)) => "aformat=channel_layouts=5.1",
            (Some("7.1"), _) | (None, Some(8)) => "aformat=channel_layouts=7.1",
            _ => self.to_stereo(),
        }
    }
}

/// The filters that put a sound where it is against its picture, from `from_s` of `clock` on: silent until
/// a track that starts later. `PTS` is the file's own clock with `-copyts` only: without, FFmpeg counts an
/// MPEG file from the first stream in use, wherever the others start.
#[cfg(feature = "ffmpeg")]
fn placed(clock: &str, from_s: f64, end_s: Option<f64>) -> String {
    let end = end_s.map_or(String::new(), |end| format!(":end={end:.6}"));
    // Cut before it's filled with silence: FFmpeg makes a whole pause at once, 3 GB for one of 90 minutes.
    format!("asetpts=round({clock}-({from_s:.9})/TB),atrim=start=0{end},aresample=async=1:first_pts=0")
}

/// Probe an audio-bearing media file (video container or standalone audio file like WAV/MP3/FLAC/M4A/OGG)
/// for audio presence, where its picture starts (ignoring embedded album art), and channel count.
#[cfg(feature = "ffmpeg")]
fn probe_audio_source(path: &Path) -> Result<AudioSourceProbe> {
    validate_local_path_no_nul(path)?;
    reject_if_symlink(path)?;
    let file_arg = ffmpeg_file_arg(path)?;
    let out = signs::output(Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "--",
        ])
        .arg(&file_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped()))
        .map_err(|e| MediaError::Runtime(format!("failed to invoke ffprobe: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(MediaError::Runtime(format!(
            "ffprobe failed on {} ({}): {}",
            path.display(),
            out.status,
            stderr.trim()
        )));
    }
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let streams = json["streams"]
        .as_array()
        .ok_or_else(|| MediaError::Runtime("ffprobe output missing streams array".into()))?;
    let Some(audio) = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("audio"))
    else {
        return Ok(AudioSourceProbe {
            has_audio: false,
            picture_from_s: 0.0,
            picture_at_s: 0.0,
            sound_at_s: 0.0,
            audio_channels: None,
            audio_layout: None,
        });
    };
    let video = streams.iter().find(|s| {
        s["codec_type"].as_str() == Some("video")
            && s["disposition"]["attached_pic"].as_i64() != Some(1)
    });
    let starts = |of: &serde_json::Value| of["start_time"].as_str()?.parse::<f64>().ok();
    let sound_at_s = starts(audio).unwrap_or(0.0);
    let picture_at_s = video.and_then(starts).unwrap_or(sound_at_s);
    let picture_from_s = starts(&json["format"]).map_or(0.0, |file| (picture_at_s - file).max(0.0));
    let audio_channels = audio["channels"]
        .as_u64()
        .and_then(|c| u16::try_from(c).ok())
        .filter(|&c| c > 0);
    Ok(AudioSourceProbe {
        has_audio: true,
        picture_from_s,
        picture_at_s,
        sound_at_s,
        audio_channels,
        audio_layout: audio["channel_layout"].as_str().filter(|name| *name != "unknown").map(str::to_owned),
    })
}

/// Write `video_mp4_path`, its picture copied, with the sound that `source_media_path`, a video or a
/// sound file, has in the `duration_s` seconds from `start_s` on, counted from its picture's start. The
/// sound stays where it is against that picture: silent until a track that starts later, and without
/// what comes before.
///
/// `Ok(false)`, and no file, if the source has no sound. Sound that ends before the video doesn't
/// shorten it. `lossless_audio` writes stereo ALAC, for `splice_video`.
#[cfg(feature = "ffmpeg")]
pub fn mux_video_with_source_audio(
    video_mp4_path: &Path,
    source_media_path: &Path,
    output_path: &Path,
    start_s: f64,
    duration_s: f64,
    lossless_audio: bool,
    metadata: &BTreeMap<String, String>,
) -> Result<bool> {
    validate_local_path_no_nul(video_mp4_path)?;
    validate_local_path_no_nul(source_media_path)?;
    validate_local_path_no_nul(output_path)?;
    reject_if_symlink(video_mp4_path)?;
    reject_if_symlink(source_media_path)?;
    reject_if_symlink(output_path)?;
    let output_key = comparable_path_key(output_path)?;
    if output_key == comparable_path_key(video_mp4_path)?
        || output_key == comparable_path_key(source_media_path)?
    {
        return Err(MediaError::Config(format!(
            "{} cannot overwrite its own input during source-audio mux",
            output_path.display()
        )));
    }

    let probe = probe_audio_source(source_media_path)?;
    if !probe.has_audio {
        return Ok(false);
    }
    let clean_start = if start_s.is_finite() && start_s > 0.0 { start_s } else { 0.0 };
    let placed = placed("PTS", probe.picture_at_s + clean_start, Some(duration_s).filter(|s| s.is_finite() && *s > 0.0));
    // Mixed as floats: FFmpeg turns a mix of whole numbers down, 5.1.4 by 10 dB.
    let mixed = |layout: &str| format!("{placed},{layout},aformat=sample_fmts=fltp");
    let mux = |filters: &str, codec: &[&str]| -> Result<bool> {
        let mut args: Vec<OsString> = ["-y", "-loglevel", "error", "-nostdin", "-copyts"].map(Into::into).into();
        args.extend(ffmpeg_input_args(video_mp4_path, false, true)?);
        args.extend(ffmpeg_input_args(source_media_path, false, true)?);
        args.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", filters].map(Into::into));
        args.extend(codec.iter().map(Into::into));
        // The source's chapters and its track's name aren't the new video's.
        args.extend(["-map_chapters", "-1", "-map_metadata:s:a", "-1"].map(Into::into));
        args.extend(["-movflags", "+faststart+use_metadata_tags"].map(Into::into));
        for (k, v) in metadata {
            args.extend(["-metadata".into(), format!("{k}={v}").into()]);
        }
        args.push(ffmpeg_file_arg(output_path)?);
        run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())?;
        Ok(true)
    };
    if lossless_audio {
        return mux(&format!("{},aformat=sample_fmts=s32p", mixed(probe.to_stereo())), &["-c:a", "alac"]);
    }
    mux(&mixed(probe.to_common_layout()), &["-c:a", "aac", "-b:a", "192k"])
}

/// Re-encode an intermediate H.264 MP4 (such as a CRF 8 `for_splicing()` render whose `xs-293`
/// compositor pass bypassed) using `config`'s `libx264` preset, CRF, BT.709 color range, and
/// container metadata while stream-copying any existing audio track (`-c:a copy`) (`cr-710`).
#[cfg(feature = "ffmpeg")]
pub fn transcode_mp4_video_copy_audio(
    input_path: &Path,
    config: &Mp4StreamWriterConfig,
) -> Result<()> {
    config.validate()?;
    validate_local_path_no_nul(input_path)?;
    validate_local_path_no_nul(&config.output_path)?;
    reject_if_symlink(input_path)?;
    reject_if_symlink(&config.output_path)?;
    if comparable_path_key(&config.output_path)? == comparable_path_key(input_path)? {
        return Err(MediaError::Config(format!(
            "{} cannot overwrite its own input during MP4 transcode",
            config.output_path.display()
        )));
    }
    if let Some(parent) = config.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            MediaError::Io(std::io::Error::new(
                e.kind(),
                format!("failed to create output directory {}: {e}", parent.display()),
            ))
        })?;
    }

    let (vf_range, range_flag) = match config.color_range {
        VideoColorRange::Full => ("full", "pc"),
        VideoColorRange::Limited => ("limited", "tv"),
    };
    let vf = format!(
        "scale=out_range={vf_range}:out_color_matrix=bt709,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range={vf_range}"
    );
    let crf_s = config.crf.to_string();
    let mut args: Vec<OsString> = ["-y", "-loglevel", "error", "-nostdin"].map(Into::into).into();
    args.extend(ffmpeg_input_args(input_path, false, true)?);
    args.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            vf.as_str(),
            "-c:v",
            "libx264",
            "-preset",
            config.preset.as_str(),
            "-crf",
            crf_s.as_str(),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            range_flag,
            "-c:a",
            "copy",
        ]
        .map(Into::into),
    );
    if let Some(gop) = config.keyframe_interval {
        let gop_s = gop.to_string();
        args.extend(["-g", gop_s.as_str(), "-keyint_min", gop_s.as_str()].map(Into::into));
        if gop == 1 {
            args.extend(["-bf", "0"].map(Into::into));
        }
    }
    args.extend(["-movflags", "+faststart+use_metadata_tags"].map(Into::into));
    for (k, v) in &config.metadata {
        args.extend(["-metadata".into(), format!("{k}={v}").into()]);
    }
    args.push(ffmpeg_file_arg(&config.output_path)?);
    run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())
}

#[cfg(feature = "ffmpeg")]
impl Drop for Mp4StreamWriter {
    fn drop(&mut self) {
        drop(self.video_tx.take());
        // Kill the child before joining `stdin_thread` so a blocked pipe write unblocks immediately.
        if let Some(mut child) = self.video_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.stdin_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
        drop(self.sound_dir.take());
    }
}

// ============================================================================
// Single-Frame H.264 Conditioning CRF Roundtrip (`apply_image_conditioning_crf_rgb8`)
// ============================================================================

/// Re-compress a single RGB8 conditioning still through single-frame `libx264` (`-preset veryfast`,
/// `-crf <crf>`, `-pix_fmt yuv420p`) and decode it back to RGB8, matching Lightricks `ltx-pipelines`
/// `media_io.preprocess` / Diffusers `ltx2/utils.py::apply_image_conditioning_crf`.
///
/// `crf == 0` skips re-compression and returns a copy of `rgb`. Odd dimensions are replicate-padded
/// by 1 pixel on the right/bottom edge for `yuv420p` compatibility and cropped back on decode.
#[cfg(feature = "ffmpeg")]
pub fn apply_image_conditioning_crf_rgb8(
    rgb: &[u8],
    width: u32,
    height: u32,
    crf: u8,
) -> Result<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            MediaError::Geometry("apply_image_conditioning_crf_rgb8 size overflow".into())
        })?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "apply_image_conditioning_crf_rgb8 invalid dims: {width}x{height} (len={})",
            rgb.len()
        )));
    }
    if crf == 0 {
        return Ok(rgb.to_vec());
    }

    let enc_w = width
        .checked_add(width & 1)
        .ok_or_else(|| MediaError::Geometry("apply_image_conditioning_crf_rgb8 width overflow".into()))?;
    let enc_h = height
        .checked_add(height & 1)
        .ok_or_else(|| MediaError::Geometry("apply_image_conditioning_crf_rgb8 height overflow".into()))?;
    let padded_storage: Vec<u8>;
    let enc_rgb: &[u8] = if enc_w == width && enc_h == height {
        rgb
    } else {
        let w = width as usize;
        let h = height as usize;
        let ew = enc_w as usize;
        let eh = enc_h as usize;
        let padded_len = ew
            .checked_mul(eh)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                MediaError::Geometry("apply_image_conditioning_crf_rgb8 padded size overflow".into())
            })?;
        let mut buf = vec![0u8; padded_len];
        for y in 0..eh {
            let sy = y.min(h - 1);
            let src_row = &rgb[sy * w * 3..(sy + 1) * w * 3];
            let dst_row = &mut buf[y * ew * 3..(y + 1) * ew * 3];
            dst_row[..w * 3].copy_from_slice(src_row);
            if ew > w {
                let last_px = &src_row[(w - 1) * 3..w * 3];
                dst_row[w * 3..ew * 3].copy_from_slice(last_px);
            }
        }
        padded_storage = buf;
        &padded_storage
    };

    let mut enc = Command::new("ffmpeg");
    enc.args([
        "-y",
        "-loglevel",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
    ])
    .arg(format!("{enc_w}x{enc_h}"))
    .args([
        "-r",
        "1",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        &crf.to_string(),
        "-pix_fmt",
        "yuv420p",
        "-frames:v",
        "1",
        "-f",
        "h264",
        "pipe:1",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let (mut child, _watch) = signs::start(&mut enc).map_err(|e| {
        MediaError::Runtime(format!(
            "failed to spawn ffmpeg for conditioning CRF encode: {e}"
        ))
    })?;
    let stderr_thread = child.stderr.take().map(spawn_stderr_drain);
    let encoded = child.stdout.take().map_or_else(Stdio::null, Stdio::from);
    let write_res = if let Some(mut stdin) = child.stdin.take() {
        let r = stdin.write_all(enc_rgb).and_then(|()| stdin.flush());
        drop(stdin);
        r
    } else {
        let _ = child.kill();
        let _ = child.wait();
        if let Some(h) = stderr_thread {
            let _ = h.join();
        }
        return Err(MediaError::Runtime(
            "ffmpeg conditioning CRF stdin pipe unavailable".into(),
        ));
    };
    let mut dec = Command::new("ffmpeg");
    dec.args([
        "-loglevel",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "h264",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-sws_flags",
        "bicubic+accurate_rnd+full_chroma_int",
        "-f",
        "image2pipe",
        "-vcodec",
        "pam",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);

    let max_stdout = ((enc_w as u64).saturating_mul(enc_h as u64).saturating_mul(3))
        .saturating_add(1024);
    let decoded =
        run_ffmpeg_stdout_bounded_cancellable(dec, encoded, max_stdout, None, "ffmpeg conditioning CRF decode");
    let status = child.wait()?;
    let stderr_bytes = stderr_thread
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if let Err(err) = write_res
        && err.kind() != ErrorKind::BrokenPipe
    {
        return Err(err.into());
    }
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        return Err(MediaError::Runtime(format!(
            "ffmpeg conditioning CRF encode failed ({status}): {}",
            stderr.trim()
        )));
    }
    let pam_bytes = decoded?;

    let (dec_w, dec_h, dec_rgb) =
        crate::image::try_decode_pam_p7(&pam_bytes, 3).ok_or_else(|| {
            MediaError::Runtime(format!(
                "ffmpeg conditioning CRF decode returned invalid PAM ({} bytes)",
                pam_bytes.len()
            ))
        })?;
    if dec_w != enc_w || dec_h != enc_h {
        return Err(MediaError::Runtime(format!(
            "ffmpeg conditioning CRF decode returned {dec_w}x{dec_h}, expected {enc_w}x{enc_h}"
        )));
    }
    if enc_w == width && enc_h == height {
        return Ok(dec_rgb);
    }

    let w = width as usize;
    let h = height as usize;
    let ew = enc_w as usize;
    let mut cropped = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = &dec_rgb[y * ew * 3..y * ew * 3 + w * 3];
        cropped.extend_from_slice(row);
    }
    Ok(cropped)
}

// ============================================================================
// `Mp4Reader` Probe & Frame/Audio Decode Helper
// ============================================================================

/// Probed MP4 container & stream metadata returned by [`Mp4Reader::probe`].
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mp4Probe {
    pub width: u32,
    pub height: u32,
    /// Clockwise display rotation in degrees (`0`, `90`, `180`, or `270`) parsed from the
    /// video stream's `Display Matrix` side data (or legacy `tags.rotate`). `width` and `height`
    /// already reflect post-rotation (and square-pixel SAR) display dimensions.
    #[serde(default)]
    pub rotation_deg: i32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: Option<u64>,
    pub duration_secs: Option<f64>,
    /// How long after the file's start its picture does: some start with a little sound.
    #[serde(default)]
    pub picture_from_s: f64,
    pub has_audio: bool,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u16>,
    /// Colour tags as ffprobe names them; `None` where the file has none.
    pub color_space: Option<String>,
    pub color_primaries: Option<String>,
    pub color_transfer: Option<String>,
    pub color_range: Option<String>,
    /// One tick of the video stream's clock, in seconds: `(num, den)`.
    pub time_base: (u32, u32),
    pub metadata: BTreeMap<String, String>,
}

#[cfg(feature = "ffmpeg")]
impl Mp4Probe {
    /// Video frame rate in frames per second.
    #[inline]
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            0.0
        } else {
            f64::from(self.fps_num) / f64::from(self.fps_den)
        }
    }

    /// `true` when the probed video stream carries HDR transfer/colorimetry metadata (PQ
    /// `smpte2084`, HLG `arib-std-b67`, BT.2020 primaries, or BT.2020 matrix coefficients).
    #[inline]
    pub fn is_hdr(&self) -> bool {
        let has_hdr_trc = self.color_transfer.as_deref().is_some_and(|s| {
            let t = s.trim();
            t.eq_ignore_ascii_case("smpte2084") || t.eq_ignore_ascii_case("arib-std-b67")
        });
        let has_bt2020_primaries = self
            .color_primaries
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("bt2020"));
        let has_bt2020_space = self.color_space.as_deref().is_some_and(|s| {
            let t = s.trim();
            t.eq_ignore_ascii_case("bt2020nc") || t.eq_ignore_ascii_case("bt2020c")
        });
        has_hdr_trc || has_bt2020_primaries || has_bt2020_space
    }

    /// What an untagged clip's colours are read as: BT.709 from 720 lines up and BT.601 below, as browsers do.
    pub(crate) fn untagged_colors(&self) -> &'static str {
        let lines = if matches!(self.rotation_deg, 90 | 270) { self.width } else { self.height };
        if lines >= 720 { "bt709" } else { "smpte170m" }
    }

    /// The filter that makes the sound stereo. FFmpeg's own way plays a mono track 3 dB quieter.
    pub(crate) fn to_stereo(&self) -> &'static str {
        if self.audio_channels == Some(1) { "pan=stereo|c0=c0|c1=c0" } else { "aformat=channel_layouts=stereo" }
    }
}

/// Decoded RGB8 video frames returned by [`Mp4Reader::read_video_frames_rgb8`].
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVideoRgb8 {
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    /// Packed `frame_count * height * width * 3` RGB8 bytes.
    pub data: Vec<u8>,
}

#[cfg(feature = "ffmpeg")]
impl DecodedVideoRgb8 {
    /// Borrow frame `idx` as a `width * height * 3` RGB8 slice.
    pub fn frame(&self, idx: usize) -> Option<&[u8]> {
        if idx >= self.frame_count {
            return None;
        }
        let stride = (self.width as usize) * (self.height as usize) * 3;
        Some(&self.data[idx * stride..(idx + 1) * stride])
    }
}

/// Decoded planar stereo F32 PCM returned by audio decoders.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudioStereoF32 {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

/// Helper for probing MP4 files and decoding RGB8 video frames / stereo F32 audio.
#[cfg(feature = "ffmpeg")]
pub struct Mp4Reader;

#[cfg(feature = "ffmpeg")]
impl Mp4Reader {
    /// Probe container & stream metadata via `ffprobe` (hardened: `-protocol_whitelist file`,
    /// explicit `file:<path>`, symlink rejected). Returns post-rotation (and square-pixel SAR)
    /// display `width`/`height` along with normalized clockwise `rotation_deg`.
    pub fn probe(path: &Path) -> Result<Mp4Probe> {
        Self::probe_internal(path).map(|(probe, _, _)| probe)
    }

    /// The ordinary probe plus non-square pixel geometry and whether the first
    /// audio stream lies entirely within the first video's presentation interval.
    pub(crate) fn probe_internal(path: &Path) -> Result<(Mp4Probe, bool, bool)> {
        validate_local_path_no_nul(path)?;
        reject_if_symlink(path)?;
        let file_arg = ffmpeg_file_arg(path)?;
        let out = signs::output(Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "--",
            ])
            .arg(&file_arg)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped()))
            .map_err(|e| MediaError::Runtime(format!("failed to invoke ffprobe: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(MediaError::Runtime(format!(
                "ffprobe failed on {} ({}): {}",
                path.display(),
                out.status,
                stderr.trim()
            )));
        }

        let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        let streams = json["streams"]
            .as_array()
            .ok_or_else(|| MediaError::Runtime("ffprobe output missing streams array".into()))?;

        let video = streams
            .iter()
            .find(|s| s["codec_type"].as_str() == Some("video"))
            .ok_or_else(|| {
                MediaError::Runtime(format!("{} contains no video stream", path.display()))
            })?;
        let audio = streams
            .iter()
            .find(|s| s["codec_type"].as_str() == Some("audio"));

        let coded_width = video["width"]
            .as_u64()
            .ok_or_else(|| MediaError::Runtime("video stream missing width".into()))?
            as u32;
        let coded_height = video["height"]
            .as_u64()
            .ok_or_else(|| MediaError::Runtime("video stream missing height".into()))?
            as u32;
        let rotation_deg = parse_stream_rotation_cw(video);
        let swaps_axes = rotation_deg == 90 || rotation_deg == 270;
        let (rot_w, rot_h) = if swaps_axes {
            (coded_height, coded_width)
        } else {
            (coded_width, coded_height)
        };
        let (width, height, non_square_sar) =
            match parse_sar_pair(video["sample_aspect_ratio"].as_str()) {
                Some((sar_n, sar_d)) if sar_n != sar_d => {
                    let (eff_n, eff_d) = if swaps_axes {
                        (sar_d, sar_n)
                    } else {
                        (sar_n, sar_d)
                    };
                    let scaled_w = ((f64::from(rot_w) * f64::from(eff_n) / f64::from(eff_d))
                        .round() as u32)
                        .max(1);
                    (scaled_w, rot_h, scaled_w != rot_w)
                }
                _ => (rot_w, rot_h, false),
            };

        let rate_str = video["avg_frame_rate"]
            .as_str()
            .filter(|&r| r != "0/0" && !r.starts_with("0/"))
            .or_else(|| video["r_frame_rate"].as_str())
            .unwrap_or("24/1");
        let (fps_num, fps_den) = parse_rate_pair(rate_str);

        let duration_secs = video["duration"]
            .as_str()
            .and_then(|s| s.parse::<f64>().ok())
            .or_else(|| {
                json["format"]["duration"]
                    .as_str()
                    .and_then(|s| s.parse::<f64>().ok())
            });

        let starts = |of: &serde_json::Value| of["start_time"].as_str()?.parse::<f64>().ok();
        let picture_from_s = starts(video).zip(starts(&json["format"])).map_or(0.0, |(picture, file)| (picture - file).max(0.0));
        let bounds = |stream: &serde_json::Value| {
            let start = starts(stream)?;
            let duration = stream["duration"].as_str()?.parse::<f64>().ok()?;
            (duration > 0.).then_some((start, start + duration))
        };
        let audio_in_picture = audio.and_then(bounds).zip(bounds(video))
            .is_some_and(|((a, b), (start, end))| start <= a && b <= end);

        let frame_count = video["nb_frames"]
            .as_str()
            .and_then(|s| s.parse::<u64>().ok())
            .or_else(|| {
                duration_secs.and_then(|d| {
                    if fps_den > 0 {
                        Some((d * f64::from(fps_num) / f64::from(fps_den)).round() as u64)
                    } else {
                        None
                    }
                })
            });

        let mut metadata = BTreeMap::new();
        if let Some(tags) = json["format"]["tags"].as_object() {
            for (k, v) in tags {
                if let Some(vs) = v.as_str() {
                    metadata.insert(k.clone(), vs.to_owned());
                }
            }
        }

        let tag = |name: &str| {
            video[name].as_str().filter(|v| !matches!(*v, "unknown" | "reserved")).map(str::to_owned)
        };
        let audio_sample_rate = audio
            .and_then(|a| a["sample_rate"].as_str())
            .and_then(|s| s.parse::<u32>().ok());
        let audio_channels = audio
            .and_then(|a| a["channels"].as_u64())
            .map(|c| c as u16);

        Ok((
            Mp4Probe {
                width,
                height,
                rotation_deg,
                fps_num,
                fps_den,
                frame_count,
                duration_secs,
                picture_from_s,
                has_audio: audio.is_some(),
                audio_sample_rate,
                audio_channels,
                color_space: tag("color_space"),
                color_primaries: tag("color_primaries"),
                color_transfer: tag("color_transfer"),
                color_range: tag("color_range"),
                time_base: parse_rate_pair(video["time_base"].as_str().unwrap_or("1/90000")),
                metadata,
            },
            non_square_sar,
            audio_in_picture,
        ))
    }

    /// Probe container metadata and decode RGB8 video frames starting at `start_frame` (up to
    /// `max_frames` if `Some`), applying display-matrix rotation and square-pixel SAR via PAM
    /// frame headers so frame strides can never silently mismatch decoded dimensions.
    pub fn probe_and_read_video_frames_rgb8(
        path: &Path,
        start_frame: usize,
        max_frames: Option<usize>,
    ) -> Result<(Mp4Probe, DecodedVideoRgb8)> {
        let select = match max_frames {
            _ if start_frame == 0 => None,
            Some(n) => {
                let end_incl = start_frame
                    .checked_add(n)
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(|| {
                        MediaError::Geometry(format!(
                            "start_frame ({start_frame}) + max_frames ({n}) overflow"
                        ))
                    })?;
                Some(format!("between(n\\,{start_frame}\\,{end_incl})"))
            }
            None => Some(format!("gte(n\\,{start_frame})")),
        };
        Self::read_selected_frames_rgb8(path, select, max_frames)
    }

    /// The frames of `path` with these numbers, in the order they're shown. One past its end is left out.
    pub fn read_video_frames_at(path: &Path, frames: &BTreeSet<usize>) -> Result<DecodedVideoRgb8> {
        let each: Vec<String> = frames.iter().map(|frame| format!("eq(n\\,{frame})")).collect();
        Self::read_selected_frames_rgb8(path, Some(each.join("+")), Some(frames.len())).map(|(_, frames)| frames)
    }

    /// The frames that ffmpeg's `select` takes, all without it, up to `max_frames`.
    fn read_selected_frames_rgb8(
        path: &Path,
        select: Option<String>,
        max_frames: Option<usize>,
    ) -> Result<(Mp4Probe, DecodedVideoRgb8)> {
        let (mut probe, non_square_sar, _) = Self::probe_internal(path)?;
        if max_frames == Some(0) {
            let (width, height) = (probe.width, probe.height);
            return Ok((
                probe,
                DecodedVideoRgb8 {
                    width,
                    height,
                    frame_count: 0,
                    data: Vec::new(),
                },
            ));
        }
        let label = path.display().to_string();
        let pixel_count = crate::image::check_pixel_limit(probe.width, probe.height, &label)?;
        let frame_bytes = pixel_count
            .checked_mul(3)
            .ok_or_else(|| MediaError::Geometry("decoded RGB8 frame size overflow".into()))?;
        let input_args = ffmpeg_input_args(path, true, true)?;
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-loglevel", "error", "-nostdin"])
            .args(&input_args);

        let mut vf_parts: Vec<String> = Vec::new();
        if probe.color_space.is_none() {
            vf_parts.push(format!("setparams=colorspace={}", probe.untagged_colors()));
        }
        if let Some(select) = select {
            vf_parts.push(format!("select='{select}'"));
        }
        if non_square_sar {
            vf_parts.push(format!(
                "scale=w={}:h={}:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1",
                probe.width, probe.height
            ));
        }
        if !vf_parts.is_empty() {
            cmd.args(["-vf", &vf_parts.join(",")]);
        }
        cmd.args(ffmpeg_passthrough_args());
        if let Some(n) = max_frames {
            cmd.args(["-frames:v", &n.to_string()]);
        }
        cmd.args([
            "-sws_flags",
            "bicubic+accurate_rnd+full_chroma_int",
            "-f",
            "image2pipe",
            "-vcodec",
            "pam",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);

        // Bound stdout to the frames requested (plus PAM header headroom per frame).
        let expected_frames = match max_frames {
            Some(n) => n.max(1),
            None => probe
                .frame_count
                .filter(|&n| n > 0)
                .map(|n| (n as usize).saturating_add(8))
                .unwrap_or(10_000),
        };
        let max_stdout = (frame_bytes as u64)
            .saturating_add(256)
            .saturating_mul(expected_frames as u64);
        let raw_pam = run_ffmpeg_stdout_bounded(cmd, max_stdout, "ffmpeg video decode")?;
        let decoded = parse_pam_rgb24_stream(&raw_pam, probe.width, probe.height, &label)?;
        if decoded.frame_count > 0 {
            probe.width = decoded.width;
            probe.height = decoded.height;
        }
        Ok((probe, decoded))
    }

    /// When each frame is shown, in seconds from the first. A file that doesn't say plays at its constant rate.
    pub fn video_frame_times(path: &Path) -> Result<Vec<f64>> {
        Self::probe_frame_times(path).map(|(_, times)| times)
    }

    /// [`Self::probe`] and [`Self::video_frame_times`] in one.
    pub fn probe_frame_times(path: &Path) -> Result<(Mp4Probe, Vec<f64>)> {
        let probe = Self::probe(path)?;
        let mut cmd = Command::new("ffprobe");
        cmd.args(["-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0"])
            .args(["-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", "--"])
            .arg(ffmpeg_file_arg(path)?);
        let out = run_ffmpeg_stdout_bounded(cmd, 256 << 20, "ffprobe frame times")?;
        let packets = String::from_utf8_lossy(&out);
        let shown = packets.lines().filter_map(|line| {
            let (time, flags) = line.split_once(',')?;
            // `D`: decoded for the frames after it, but never shown.
            (!flags.contains('D')).then_some(time)
        });
        let Ok(mut times) = shown.map(str::parse::<f64>).collect::<std::result::Result<Vec<_>, _>>() else {
            let frames = probe.frame_count.unwrap_or(0);
            let times = (0..frames).map(|frame| frame as f64 / probe.fps()).collect();
            return Ok((probe, times));
        };
        times.sort_by(f64::total_cmp);
        let first = times.first().copied().unwrap_or(0.0);
        times.iter_mut().for_each(|time| *time -= first);
        Ok((probe, times))
    }

    /// Decode RGB8 video frames starting at `start_frame` (up to `max_frames` if `Some`).
    pub fn read_video_frames_rgb8(
        path: &Path,
        start_frame: usize,
        max_frames: Option<usize>,
    ) -> Result<DecodedVideoRgb8> {
        Self::probe_and_read_video_frames_rgb8(path, start_frame, max_frames).map(|(_, v)| v)
    }

    /// Sample RGB8 video keyframes via hardened `ffprobe` (`Self::probe`) + `ffmpeg`
    /// (`-protocol_whitelist file`, `-max_pixels 200000000`, `fps`/`scale`, even `temporal_patch=2`, cancel).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_video_frames_rgb8(
        path: &Path, fps: Option<f64>, min_frames: Option<usize>, max_frames: Option<usize>,
        max_edge: Option<u32>, video_end: Option<f64>, cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<RgbImage>, Vec<f64>)> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return Err(MediaError::Runtime("ffmpeg video sample cancelled".into())); }
        let (req_fps, limit) = (fps.unwrap_or(2.0), max_edge.unwrap_or(1024));
        if !req_fps.is_finite() || req_fps <= 0.0 || !(2..=4096).contains(&limit) || video_end.is_some_and(|e| !e.is_finite() || e <= 0.0) {
            return Err(MediaError::Config("invalid sample_video_frames_rgb8 parameters".into()));
        }
        let min_f = min_frames.unwrap_or(2).clamp(2, 768);
        let max_f = max_frames.unwrap_or(64).clamp(min_f, 768);
        let probe = Self::probe(path)?;
        let eff_dur = match (probe.duration_secs.filter(|d| d.is_finite() && *d > 0.0), video_end) { (Some(d), Some(e)) => Some(d.min(e)), (Some(d), None) => Some(d), (None, e) => e };
        let sample_fps = eff_dur.map_or(req_fps, |dur| (((dur * req_fps).round().max(1.0) as usize).clamp(min_f, max_f) as f64) / dur).clamp(1e-4, 30.0);
        let tags = if probe.color_space.is_none() { format!("setparams=colorspace={},", probe.untagged_colors()) } else { String::new() };
        let vf = format!("{tags}fps={sample_fps:.6},scale='if(gt(iw,ih),min(iw,{limit}),-2)':'if(gt(iw,ih),-2,min(ih,{limit}))'");
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-loglevel", "error", "-nostdin"]).args(ffmpeg_input_args(path, false, true)?);
        if let Some(end) = video_end { cmd.args(["-t", &format!("{end:.6}")]); }
        cmd.args(["-vf", &vf, "-frames:v", &max_f.to_string(), "-f", "image2pipe", "-vcodec", "pam", "-pix_fmt", "rgb24", "pipe:1"]);
        let max_stdout = (u64::from(limit) * u64::from(limit) * 3 + 256).saturating_mul(max_f as u64).min(2_147_483_648);
        let raw = run_ffmpeg_stdout_bounded_cancellable(cmd, Stdio::null(), max_stdout, cancel, "ffmpeg video sample")?;
        let label = path.display().to_string();
        let dec = parse_pam_rgb24_stream(&raw, probe.width.min(limit), probe.height.min(limit), &label)?;
        drop(raw);
        if dec.frame_count == 0 { return Err(MediaError::Runtime(format!("ffmpeg decoded 0 video frames for {label}"))); }
        let mut frames: Vec<RgbImage> = (0..dec.frame_count).map(|i| RgbImage::new(dec.width as usize, dec.height as usize, dec.frame(i).expect("frame").to_vec())).collect::<Result<_>>()?;
        while frames.len() < min_f { frames.push(frames.last().expect("non-empty").clone()); }
        if !frames.len().is_multiple_of(2) { if frames.len() < max_f { frames.push(frames.last().expect("non-empty").clone()); } else { frames.pop(); } }
        let ts = (0..frames.len()).map(|i| i as f64 / sample_fps).collect();
        Ok((frames, ts))
    }

    /// Decode the audio track of a video or a sound file as planar stereo F32 PCM resampled to
    /// `sample_rate` Hz, from `start_secs` of its picture on, where `mux_video_with_source_audio` puts it
    /// too. With neither a start nor a length it's the whole sound, to go with all frames in a row. Empty
    /// vectors if the file has no audio track.
    pub fn read_audio_stereo_f32(
        path: &Path,
        sample_rate: u32,
        start_secs: Option<f64>,
        duration_secs: Option<f64>,
    ) -> Result<DecodedAudioStereoF32> {
        if sample_rate == 0 {
            return Err(MediaError::Config(
                "read_audio_stereo_f32 sample_rate must be positive".into(),
            ));
        }
        let probe = probe_audio_source(path)?;
        if !probe.has_audio {
            return Ok(DecodedAudioStereoF32 {
                sample_rate,
                left: Vec::new(),
                right: Vec::new(),
            });
        }
        let file_arg = ffmpeg_file_arg(path)?;
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-loglevel", "error"]);
        let whole = start_secs.is_none() && duration_secs.is_none();
        let placed = if whole {
            // Its frames are taken in a row. Where the clock of picture and sound jumps, as in two joined
            // `.ts` files, nothing is missing: FFmpeg closes that if it counts itself. Only the sound is in
            // use, as FFmpeg would take its distance from the picture in the file for a jump too.
            cmd.args(["-dts_delta_threshold", "0.1"]);
            placed("PTS-STARTPTS", probe.picture_at_s - probe.sound_at_s, None)
        } else {
            let start = start_secs.unwrap_or(0.0);
            cmd.arg("-copyts");
            if probe.picture_from_s + start > 0.0 {
                cmd.args(["-ss", &format!("{:.9}", probe.picture_from_s + start)]);
            }
            // `-t` cuts to the sample.
            placed("PTS", probe.picture_at_s + start, duration_secs.map(|dur| dur + 1.0))
        };
        cmd.args(["-protocol_whitelist", "file,pipe", "-i"]).arg(&file_arg);
        if let Some(dur) = duration_secs {
            cmd.args(["-t", &format!("{dur:.9}")]);
        }
        cmd.args([
            "-map",
            "0:a:0",
            "-af",
            &format!("{placed},{}", probe.to_stereo()),
            "-ar",
            &sample_rate.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let out = signs::output(&mut cmd).map_err(|e| {
            MediaError::Runtime(format!("failed to invoke ffmpeg audio decode: {e}"))
        })?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(MediaError::Runtime(format!(
                "ffmpeg audio decode failed ({}): {}",
                out.status,
                stderr.trim()
            )));
        }
        let raw = out.stdout;
        let sample_count = raw.len() / 8;
        let mut left = Vec::with_capacity(sample_count);
        let mut right = Vec::with_capacity(sample_count);
        for chunk in raw.as_chunks::<8>().0 {
            left.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            right.push(f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
        }
        Ok(DecodedAudioStereoF32 {
            sample_rate,
            left,
            right,
        })
    }
}

/// Hardened streaming RGB8 video frame reader backed by a single bounded-memory `ffmpeg` PAM
/// (`P7`, `DEPTH 3`, `MAXVAL 255`) pipe.
///
/// Never buffers the entire clip in memory: holds only one frame pipe buffer at a time so 1080p
/// and 4K videos stream with O(1) RAM. Optional `crop` and `scale` run directly inside `ffmpeg`'s
/// SIMD filtergraph before emitting PAM frames.
#[cfg(feature = "ffmpeg")]
pub struct Mp4FrameStreamReader {
    probe: Mp4Probe,
    width: u32,
    height: u32,
    strict_dims: bool,
    label: String,
    frames_read: usize,
    eof: bool,
    child: Option<Child>,
    stdout: Option<BufReader<ChildStdout>>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
    _watch: Watch,
}

#[cfg(feature = "ffmpeg")]
impl Mp4FrameStreamReader {
    /// Open a streaming RGB8 frame reader over `path`, applying display-matrix rotation and
    /// square-pixel SAR, optional native-coordinate `crop`, and optional `scale` (`(width, height)`
    /// with validated `scale_flags`, defaulting to `"lanczos+accurate_rnd+full_chroma_int"`).
    pub fn open(
        path: &Path,
        crop: Option<CropRegion>,
        scale: Option<(u32, u32)>,
        scale_flags: Option<&str>,
    ) -> Result<Self> {
        let (probe, non_square_sar, _) = Mp4Reader::probe_internal(path)?;
        let label = path.display().to_string();
        let _ = crate::image::check_pixel_limit(probe.width, probe.height, &label)?;

        if let Some(r) = crop {
            if r.width == 0
                || r.height == 0
                || r.x.saturating_add(r.width) > probe.width as usize
                || r.y.saturating_add(r.height) > probe.height as usize
            {
                return Err(MediaError::Geometry(format!(
                    "Mp4FrameStreamReader crop {r:?} out of bounds for {}x{} ({label})",
                    probe.width, probe.height
                )));
            }
        }
        let (out_w, out_h) = match scale {
            Some((sw, sh)) => {
                if sw == 0 || sh == 0 {
                    return Err(MediaError::Geometry(format!(
                        "Mp4FrameStreamReader invalid scale {sw}x{sh} ({label})"
                    )));
                }
                let _ = crate::image::check_pixel_limit(sw, sh, &label)?;
                (sw, sh)
            }
            None => match crop {
                Some(r) => (r.width as u32, r.height as u32),
                None => (probe.width, probe.height),
            },
        };
        let flags = scale_flags.unwrap_or("lanczos+accurate_rnd+full_chroma_int");
        if flags.is_empty()
            || !flags
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'+')
        {
            return Err(MediaError::Config(format!(
                "invalid ffmpeg swscale flags {flags:?}"
            )));
        }

        let input_args = ffmpeg_input_args(path, true, true)?;
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-loglevel", "error", "-nostdin"])
            .args(&input_args);

        let mut vf_parts: Vec<String> = Vec::new();
        if probe.color_space.is_none() {
            vf_parts.push(format!("setparams=colorspace={}", probe.untagged_colors()));
        }
        if non_square_sar {
            vf_parts.push(format!(
                "scale=w={}:h={}:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1",
                probe.width, probe.height
            ));
        }
        if let Some(r) = crop
            && (r.x != 0
                || r.y != 0
                || r.width != probe.width as usize
                || r.height != probe.height as usize)
        {
            // Convert to full-resolution RGB24 before cropping with `exact=1` so subsampled
            // `yuv420p` inputs never silently snap odd `x`/`y`/`w`/`h` coordinates to even pixels.
            vf_parts.push(format!(
                "format=rgb24,crop=w={}:h={}:x={}:y={}:exact=1",
                r.width, r.height, r.x, r.y
            ));
        }
        if let Some((sw, sh)) = scale {
            let cur_w = crop.map_or(probe.width, |r| r.width as u32);
            let cur_h = crop.map_or(probe.height, |r| r.height as u32);
            if sw != cur_w || sh != cur_h {
                vf_parts.push(format!("scale=w={sw}:h={sh}:flags={flags}"));
            }
        }
        if !vf_parts.is_empty() {
            cmd.args(["-vf", &vf_parts.join(",")]);
        }
        cmd.args(ffmpeg_passthrough_args());
        cmd.args([
            "-sws_flags",
            "bicubic+accurate_rnd+full_chroma_int",
            "-f",
            "image2pipe",
            "-vcodec",
            "pam",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);

        let (mut child, watch) = signs::start(
            cmd.stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped()),
        )
        .map_err(|e| MediaError::Runtime(format!("failed to invoke ffmpeg stream decode: {e}")))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| MediaError::Runtime("ffmpeg stream decode missing piped stdout".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| MediaError::Runtime("ffmpeg stream decode missing piped stderr".into()))?;
        let stderr_thread = Some(spawn_stderr_drain(stderr));

        Ok(Self {
            probe,
            width: out_w,
            height: out_h,
            strict_dims: crop.is_some() || scale.is_some(),
            label,
            frames_read: 0,
            eof: false,
            child: Some(child),
            stdout: Some(BufReader::with_capacity(256 * 1024, stdout)),
            stderr_thread,
            _watch: watch,
        })
    }

    #[inline]
    pub fn probe(&self) -> &Mp4Probe {
        &self.probe
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn frames_read(&self) -> usize {
        self.frames_read
    }

    /// Read the next RGB8 frame into `dst` (reusing its capacity), returning `Ok(true)` if a frame
    /// was read or `Ok(false)` on clean EOF.
    pub fn read_next_frame_into(&mut self, dst: &mut Vec<u8>) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        let mut line = String::new();
        let magic_bytes = {
            let Some(reader) = self.stdout.as_mut() else {
                self.eof = true;
                return Ok(false);
            };
            reader.read_line(&mut line).map_err(|e| {
                MediaError::Runtime(format!(
                    "ffmpeg stream decode read error for {}: {e}",
                    self.label
                ))
            })?
        };
        if magic_bytes == 0 {
            self.eof = true;
            self.stdout.take();
            self.verify_eof_exit()?;
            return Ok(false);
        }
        if line.trim_end_matches(['\r', '\n']) != "P7" {
            return Err(MediaError::Runtime(format!(
                "ffmpeg stream decode returned invalid PAM magic {:?} on frame {} for {}",
                line, self.frames_read, self.label
            )));
        }

        let mut width: Option<u32> = None;
        let mut height: Option<u32> = None;
        let mut depth: Option<usize> = None;
        let mut maxval: Option<u32> = None;
        let mut saw_endhdr = false;

        let reader = self
            .stdout
            .as_mut()
            .ok_or_else(|| MediaError::Runtime("ffmpeg stream stdout closed".into()))?;
        for _ in 0..64 {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| {
                MediaError::Runtime(format!(
                    "ffmpeg stream decode header read error for {}: {e}",
                    self.label
                ))
            })?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed == "ENDHDR" {
                saw_endhdr = true;
                break;
            }
            let mut parts = trimmed.split_whitespace();
            if let (Some(key), Some(val)) = (parts.next(), parts.next()) {
                match key {
                    "WIDTH" => width = val.parse().ok(),
                    "HEIGHT" => height = val.parse().ok(),
                    "DEPTH" => depth = val.parse().ok(),
                    "MAXVAL" => maxval = val.parse().ok(),
                    _ => {}
                }
            }
        }

        if !saw_endhdr || depth != Some(3) || maxval != Some(255) {
            return Err(MediaError::Runtime(format!(
                "ffmpeg stream decode returned unsupported PAM header (depth={depth:?}, maxval={maxval:?}) for {}",
                self.label
            )));
        }
        let w = width.filter(|&v| v > 0).ok_or_else(|| {
            MediaError::Runtime(format!("ffmpeg PAM frame missing WIDTH for {}", self.label))
        })?;
        let h = height.filter(|&v| v > 0).ok_or_else(|| {
            MediaError::Runtime(format!("ffmpeg PAM frame missing HEIGHT for {}", self.label))
        })?;
        if self.frames_read == 0 {
            let _ = crate::image::check_pixel_limit(w, h, &self.label)?;
            if self.strict_dims && (w != self.width || h != self.height) {
                return Err(MediaError::Geometry(format!(
                    "ffmpeg stream decode produced {w}x{h}, expected requested {}x{} for {}",
                    self.width, self.height, self.label
                )));
            }
            self.width = w;
            self.height = h;
        } else if w != self.width || h != self.height {
            return Err(MediaError::Runtime(format!(
                "ffmpeg stream decode changed frame dimensions mid-stream ({}x{} -> {w}x{h}) for {}",
                self.width, self.height, self.label
            )));
        }

        let frame_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("streamed PAM RGB8 frame size overflow".into()))?;
        dst.resize(frame_bytes, 0);
        reader.read_exact(dst).map_err(|e| {
            MediaError::Runtime(format!(
                "ffmpeg stream decode truncated frame {} ({frame_bytes} B) for {}: {e}",
                self.frames_read, self.label
            ))
        })?;
        self.frames_read += 1;
        Ok(true)
    }

    fn verify_eof_exit(&mut self) -> Result<()> {
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        let status = child
            .wait()
            .map_err(|e| MediaError::Runtime(format!("failed waiting on ffmpeg stream decode: {e}")))?;
        let stderr_bytes = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            let stderr_text = String::from_utf8_lossy(&stderr_bytes);
            if stderr_text.contains("exceeds specified max pixel count") {
                return Err(MediaError::Geometry(format!(
                    "image_too_large: ffmpeg stream decode refused input over {} MP: {}",
                    crate::image::MAX_IMAGE_PIXELS / 1_000_000,
                    stderr_text.trim()
                )));
            }
            return Err(MediaError::Runtime(format!(
                "ffmpeg stream decode failed ({status}) for {}: {}",
                self.label,
                stderr_text.trim()
            )));
        }
        Ok(())
    }
}

#[cfg(feature = "ffmpeg")]
impl Drop for Mp4FrameStreamReader {
    fn drop(&mut self) {
        drop(self.stdout.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }
}

/// Extract clockwise rotation in `{0, 90, 180, 270}` from ffprobe's video stream JSON.
///
/// FFmpeg's `Display Matrix` side data reports counter-clockwise rotation (`-90` means rotate
/// 90° clockwise to stand upright), while legacy `tags.rotate` reports clockwise degrees.
#[cfg(feature = "ffmpeg")]
fn parse_stream_rotation_cw(video: &serde_json::Value) -> i32 {
    let normalize_cw = |deg: f64| -> i32 {
        if !deg.is_finite() {
            return 0;
        }
        let rounded = deg.round() as i64;
        let q = (rounded.saturating_add(45).rem_euclid(360) / 90) * 90;
        (q % 360) as i32
    };
    if let Some(side_data) = video["side_data_list"].as_array() {
        for entry in side_data {
            let is_dm = entry["side_data_type"]
                .as_str()
                .is_some_and(|t| t.eq_ignore_ascii_case("Display Matrix"));
            if is_dm
                && let Some(rot) = entry["rotation"]
                    .as_f64()
                    .or_else(|| entry["rotation"].as_str().and_then(|s| s.trim().parse::<f64>().ok()))
            {
                return normalize_cw(-rot);
            }
        }
    }
    if let Some(tag_rot) = video["tags"]["rotate"]
        .as_str()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .or_else(|| video["tags"]["rotate"].as_f64())
    {
        return normalize_cw(tag_rot);
    }
    0
}

#[cfg(feature = "ffmpeg")]
fn parse_sar_pair(raw: Option<&str>) -> Option<(u32, u32)> {
    let s = raw?.trim();
    let (a, b) = s.split_once(':')?;
    let num = a.trim().parse::<u32>().ok()?;
    let den = b.trim().parse::<u32>().ok()?;
    (num > 0 && den > 0).then_some((num, den))
}

/// Parse a concatenated stream of binary PAM (`P7`, `DEPTH 3`, `MAXVAL 255`) frames into a packed
/// [`DecodedVideoRgb8`], verifying every frame's dimensions against pixel limits and consistency.
#[cfg(feature = "ffmpeg")]
fn parse_pam_rgb24_stream(
    raw: &[u8],
    fallback_w: u32,
    fallback_h: u32,
    label: &str,
) -> Result<DecodedVideoRgb8> {
    if raw.is_empty() {
        return Ok(DecodedVideoRgb8 {
            width: fallback_w,
            height: fallback_h,
            frame_count: 0,
            data: Vec::new(),
        });
    }

    let mut pos = 0usize;
    let mut out_dims: Option<(u32, u32, usize)> = None;
    let mut frame_count = 0usize;
    let mut data = Vec::with_capacity(raw.len());

    while pos < raw.len() {
        let rest = &raw[pos..];
        if !rest.starts_with(b"P7\n") && !rest.starts_with(b"P7\r\n") {
            return Err(MediaError::Runtime(format!(
                "ffmpeg video decode returned invalid PAM magic at byte offset {pos} for {label}"
            )));
        }
        pos += if rest.starts_with(b"P7\r\n") { 4 } else { 3 };
        let mut width: Option<u32> = None;
        let mut height: Option<u32> = None;
        let mut depth: Option<usize> = None;
        let mut maxval: Option<u32> = None;
        let mut saw_endhdr = false;

        while pos < raw.len() {
            let line_start = pos;
            let nl_rel = raw[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .ok_or_else(|| {
                    MediaError::Runtime(format!(
                        "ffmpeg video decode truncated PAM header for {label}"
                    ))
                })?;
            let line_end = pos + nl_rel;
            pos = line_end + 1;
            let line = std::str::from_utf8(&raw[line_start..line_end])
                .map_err(|_| {
                    MediaError::Runtime(format!(
                        "ffmpeg video decode returned non-UTF-8 PAM header for {label}"
                    ))
                })?
                .trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line == "ENDHDR" {
                saw_endhdr = true;
                break;
            }
            let mut parts = line.split_whitespace();
            if let (Some(key), Some(val)) = (parts.next(), parts.next()) {
                match key {
                    "WIDTH" => width = val.parse().ok(),
                    "HEIGHT" => height = val.parse().ok(),
                    "DEPTH" => depth = val.parse().ok(),
                    "MAXVAL" => maxval = val.parse().ok(),
                    _ => {}
                }
            }
        }

        if !saw_endhdr || depth != Some(3) || maxval != Some(255) {
            return Err(MediaError::Runtime(format!(
                "ffmpeg video decode returned unsupported PAM header (depth={depth:?}, maxval={maxval:?}) for {label}"
            )));
        }
        let w = width.filter(|&v| v > 0).ok_or_else(|| {
            MediaError::Runtime(format!("ffmpeg PAM frame missing valid WIDTH for {label}"))
        })?;
        let h = height.filter(|&v| v > 0).ok_or_else(|| {
            MediaError::Runtime(format!("ffmpeg PAM frame missing valid HEIGHT for {label}"))
        })?;

        let frame_bytes = match out_dims {
            Some((ew, eh, fb)) => {
                if w != ew || h != eh {
                    return Err(MediaError::Runtime(format!(
                        "ffmpeg video decode changed frame dimensions mid-stream ({ew}x{eh} -> {w}x{h}) for {label}"
                    )));
                }
                fb
            }
            None => {
                let px = crate::image::check_pixel_limit(w, h, label)?;
                let fb = px.checked_mul(3).ok_or_else(|| {
                    MediaError::Geometry("decoded PAM RGB8 frame size overflow".into())
                })?;
                out_dims = Some((w, h, fb));
                fb
            }
        };

        let end = pos.checked_add(frame_bytes).ok_or_else(|| {
            MediaError::Geometry("decoded PAM stream offset overflow".into())
        })?;
        if end > raw.len() {
            return Err(MediaError::Runtime(format!(
                "ffmpeg video decode truncated PAM frame {frame_count} (need {frame_bytes} B, have {} B) for {label}",
                raw.len() - pos
            )));
        }
        data.extend_from_slice(&raw[pos..end]);
        pos = end;
        frame_count += 1;
    }

    let (width, height, _) = out_dims.unwrap_or((fallback_w, fallback_h, 0));
    Ok(DecodedVideoRgb8 {
        width,
        height,
        frame_count,
        data,
    })
}

#[cfg(feature = "ffmpeg")]
fn parse_rate_pair(raw: &str) -> (u32, u32) {
    if let Some((a, b)) = raw.split_once('/')
        && let (Ok(n), Ok(d)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
        && n > 0
        && d > 0
    {
        return (n, d);
    }
    if let Ok(n) = raw.trim().parse::<u32>()
        && n > 0
    {
        return (n, 1);
    }
    (24, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ffmpeg_version_and_fps_mode_floor() {
        for (raw, expected) in [
            ("4.4.2", Some((4, 4))), ("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright", Some((4, 4))),
            ("5.0", Some((5, 0))), ("5.1", Some((5, 1))), ("6.1.1", Some((6, 1))), ("7.1", Some((7, 1))),
            ("n6.0", Some((6, 0))), ("ffmpeg version n5.1-2-gabc Copyright", Some((5, 1))),
            ("ffmpeg version N-112345-gabcdef Copyright", None), ("", None),
        ] {
            assert_eq!(parse_ffmpeg_version(raw), expected, "raw={raw:?}");
        }
        for old in ["4.4.2", "ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright", "5.0", "n5.0", "ffmpeg version N-100000-gabc", "unknown"] {
            assert!(!ffmpeg_version_supports_fps_mode(old), "expected -vsync fallback for {old:?}");
        }
        for modern in ["5.1", "5.1.4", "6.1.1", "7.1", "n6.0", "ffmpeg version n5.1-2-gabc", "ffmpeg version N-112345-gabcdef"] {
            assert!(ffmpeg_version_supports_fps_mode(modern), "expected -fps_mode support for {modern:?}");
        }
    }

    #[test]
    fn crossfade_phases_rounding_shot_cuts_and_wav_decode() {
        // 1. Video crossfade rounding vs truncating
        let black = vec![0u8; 4 * 4 * 3];
        let white = vec![250u8; 4 * 4 * 3];
        let from = [black.as_slice(); 4];
        let to = [white.as_slice(); 4];
        let mixed = crossfade_video_frames_rgb8(&from, &to, 4, 4, true).unwrap();
        for (k, &exp) in [50u8, 100, 150, 200].iter().enumerate() {
            assert!(mixed[k].iter().all(|&p| p == exp));
        }

        // 2. Both equal-power audio crossfade phases conserve energy cos^2 + sin^2 == 1.
        let ones = vec![1.0f32; 128];
        let zeros = vec![0.0f32; 128];
        for phase in [AudioCrossfadePhase::OpenInterval, AudioCrossfadePhase::Midpoint] {
            let [l, r] = crossfade_audio_stereo_f32([&ones, &zeros], [&zeros, &ones], phase).unwrap();
            for i in 0..128 {
                let e = l[i] * l[i] + r[i] * r[i];
                assert!((e - 1.0).abs() < 1e-5);
            }
        }

        // 3. Shot-cut detection
        let scene_a = [20u8, 40, 210].repeat(64 * 64);
        let scene_b = [235u8, 190, 15].repeat(64 * 64);
        let mut seq: Vec<&[u8]> = Vec::new();
        for i in 0..24 {
            seq.push(if i < 12 { &scene_a } else { &scene_b });
        }
        assert_eq!(detect_shot_cuts(&seq, 64, 64).unwrap(), vec![12]);
        assert_eq!(find_shot_cut_near(&seq, 64, 64, 15, 17).unwrap(), Some(12));

        // 4. WAV PCM16 decode
        let mut wav = Vec::new();
        let data_bytes: Vec<u8> = [16384i16, -16384i16]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&(32000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data_bytes);
        let (wl, wr) = try_decode_wav_stereo_f32(&wav).unwrap();
        assert_eq!(wl.len(), 1);
        assert!((wl[0] - 0.5).abs() < 1e-4);
        assert!((wr[0] + 0.5).abs() < 1e-4);
        assert!(try_decode_wav_stereo_f32_at_rate(&wav, Some(32000), Some(1)).is_some());
        assert!(try_decode_wav_stereo_f32_at_rate(&wav, Some(48000), None).is_none());
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn ffmpeg_path_and_concat_security_guards_run_without_ffmpeg_binary() {
        let dir = tempfile::tempdir().unwrap();
        assert!(ffmpeg_file_arg(Path::new("bad\0.mp4")).is_err());
        assert_eq!(
            ffmpeg_file_arg(Path::new("-dash.mp4")).unwrap(),
            OsString::from("file:-dash.mp4")
        );

        // Private temp dir must be created with 0o700 on Unix and cleaned up on Drop.
        let guard = TempDirGuard::create_private(dir.path(), "security_test").unwrap();
        let dir_path = guard.path().to_path_buf();
        assert!(dir_path.is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&dir_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
        }
        drop(guard);
        assert!(
            !dir_path.exists(),
            "TempDirGuard must remove its directory on Drop"
        );

        // Rotation, SAR, rational FPS, and multi-frame PAM stream parsing work purely in Rust.
        let dm_90 = serde_json::json!({
            "side_data_list": [{ "side_data_type": "Display Matrix", "rotation": -90 }]
        });
        assert_eq!(parse_stream_rotation_cw(&dm_90), 90);
        let dm_270 = serde_json::json!({
            "side_data_list": [{ "side_data_type": "Display Matrix", "rotation": "90" }]
        });
        assert_eq!(parse_stream_rotation_cw(&dm_270), 270);
        let tag_180 = serde_json::json!({ "tags": { "rotate": "180" } });
        assert_eq!(parse_stream_rotation_cw(&tag_180), 180);

        assert_eq!(parse_sar_pair(Some("4:3")), Some((4, 3)));
        assert_eq!(parse_sar_pair(Some("0:1")), None);
        assert_eq!(parse_rate_pair("30000/1001"), (30000, 1001));
        assert_eq!(parse_rate_pair("0/1"), (24, 1));

        let mut pam_stream = Vec::new();
        pam_stream.extend_from_slice(
            b"P7\n# comment line\nMAXVAL 255\nDEPTH 3\nHEIGHT 1\nWIDTH 2\nTUPLTYPE RGB\nENDHDR\n",
        );
        pam_stream.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        pam_stream.extend_from_slice(
            b"P7\r\nWIDTH 2\r\nHEIGHT 1\r\nDEPTH 3\r\nMAXVAL 255\r\nENDHDR\r\n",
        );
        pam_stream.extend_from_slice(&[7, 8, 9, 10, 11, 12]);
        let parsed = parse_pam_rgb24_stream(&pam_stream, 2, 1, "test").unwrap();
        assert_eq!((parsed.width, parsed.height, parsed.frame_count), (2, 1, 2));
        assert_eq!(parsed.data, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert!(parse_pam_rgb24_stream(&pam_stream[..pam_stream.len() - 1], 2, 1, "trunc").is_err());

        let ntsc = Mp4StreamWriterConfig::new(dir.path().join("ntsc.mp4"), 16, 16)
            .with_fps_rational(30000, 1001);
        assert_eq!(ntsc.ffmpeg_fps_arg(), "30000/1001");
        assert!(ntsc.validate().is_ok());
        let bad_rat = Mp4StreamWriterConfig::new(dir.path().join("bad.mp4"), 16, 16)
            .with_fps_rational(0, 1001);
        assert!(bad_rat.validate().is_err());
    }

    /// cr-656: a finished video whose encoder is slow isn't lost at 240 s. One that takes nothing is still ended, busy or not (cl-1435). The
    /// watch here is the engine's own, with a limit of 2.5 s.
    #[cfg(all(feature = "ffmpeg", target_os = "linux"))]
    #[test]
    fn a_slow_encoder_is_not_taken_for_a_hang_and_one_that_gets_nowhere_is() {
        use platform::liveness::{Evidence, Observation, Tracker};
        use std::{os::unix::fs::PermissionsExt, sync::Arc, time::{Duration, Instant}};
        const LIMIT: Duration = Duration::from_millis(2500);

        let dir = tempfile::tempdir().unwrap();
        let encoder = |name: &str, does: &str| {
            let path = dir.path().join(name);
            fs::write(&path, format!("#!/bin/bash\n{does}\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let encoders = [
            encoder("slow", "for n in $(seq 12); do head -c 196608 > /dev/null; sleep 0.4; done"),
            encoder("busy", "while [ $SECONDS -lt 6 ]; do :; done; cat > /dev/null"),
            encoder("still", "exec sleep 6"),
            // About 10 ms of work each second.
            encoder("dozing", "exec 9<> <(:); while [ $SECONDS -lt 6 ]; do read -t 0.9 -u 9; for ((i = 0; i < 3000; i++)); do :; done; done"),
        ];
        let ended_for = |encoder: PathBuf| {
            let mut config = Mp4StreamWriterConfig::new(encoder.with_extension("mp4"), 256, 256);
            config.ffmpeg_bin = Some(encoder);
            let (signs, over, started) = (Arc::new(AtomicU64::new(0)), AtomicBool::new(false), Instant::now());
            thread::scope(|scope| {
                let watch = scope.spawn(|| {
                    let mut tracker = Tracker::new(started).with_busy_without_progress_kill_after(LIMIT);
                    let mut cpu_ns = 0;
                    while !over.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(20));
                        cpu_ns += 20_000_000;
                        let seen = Observation { progress: signs.load(Ordering::Acquire), meters: BTreeMap::from([(1, Some((cpu_ns, 0)))]), ..Default::default() };
                        if let Some(evidence) = tracker.observe(&seen, Instant::now()).evidence {
                            return Some(evidence);
                        }
                    }
                    None
                });
                signs::counted_in(&signs, || {
                    let mut writer = Mp4StreamWriter::start(config, None).unwrap();
                    writer.push_rgb8_chunk_owned(vec![0; 256 * 256 * 3 * 12], 12).unwrap();
                    let _ = writer.finish();
                });
                over.store(true, Ordering::Release);
                assert!(started.elapsed() > LIMIT * 3 / 2, "too quick to show anything");
                watch.join().unwrap()
            })
        };
        let ended = thread::scope(|scope| encoders.map(|encoder| scope.spawn(|| ended_for(encoder))).map(|run| run.join().unwrap()));
        assert_eq!(ended, [None, Some(Evidence::BusyWithoutProgress), Some(Evidence::BusyWithoutProgress), Some(Evidence::BusyWithoutProgress)]);
    }

    /// A real one: signs while it makes 3 s of video at the pace it plays, and none while it waits for the next frame.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn an_ffmpeg_gives_signs_while_it_works_and_none_while_it_waits() {
        use std::{sync::Arc, time::Duration};
        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let out = ffmpeg_file_arg(&dir.path().join("works.avi")).unwrap();
        let args = ["-y", "-loglevel", "error", "-nostdin", "-re", "-f", "lavfi", "-i", "testsrc=s=640x360:d=3", "-c:v", "rawvideo"].map(OsString::from);
        let args: Vec<&OsStr> = args.iter().map(OsString::as_os_str).chain([out.as_os_str()]).collect();
        let signs = Arc::new(AtomicU64::new(0));
        signs::counted_in(&signs, || run_ffmpeg_checked(&args)).unwrap();
        assert!(signs.load(Ordering::Acquire) >= 2, "{signs:?}");

        signs::counted_in(&signs, || {
            let mut writer = Mp4StreamWriter::start(Mp4StreamWriterConfig::new(dir.path().join("waits.mp4"), 256, 256), None).unwrap();
            writer.push_rgb8_chunk(&vec![90; 256 * 256 * 3 * 2], 2).unwrap();
            thread::sleep(Duration::from_millis(2500));
            let before = signs.load(Ordering::Acquire);
            thread::sleep(Duration::from_millis(3500));
            assert_eq!(signs.load(Ordering::Acquire), before);
            assert_eq!(writer.finish().unwrap().frames_written, 2);
        });
    }

    /// Through both ffmpegs at once, a small picture with odd sides and one larger than a pipe holds: the size is kept and the look nearly so.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn a_conditioning_picture_comes_back_at_its_size() {
        if !ffmpeg_available() {
            return;
        }
        for (width, height) in [(33u32, 17u32), (1919, 1080)] {
            let rgb: Vec<u8> = (0..height).flat_map(|y| (0..width).flat_map(move |x| [(x * 255 / width) as u8, (y * 255 / height) as u8, 128])).collect();
            let back = apply_image_conditioning_crf_rgb8(&rgb, width, height, 18).unwrap();
            assert_eq!(back.len(), rgb.len());
            let off: u64 = back.iter().zip(&rgb).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
            assert!(off / (rgb.len() as u64) < 4, "{width}x{height}: off by {off} in {} values", rgb.len());
        }
    }

    /// Large frames wait for each other, and for nobody once ffmpeg is gone, however many come.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn nobody_waits_for_a_writer_that_is_gone() {
        let waiting = Waiting::new();
        let writing = Writing(Arc::clone(&waiting));
        let large = MP4_WAITING_BYTES * 3 / 4;
        waiting.add(large);
        let (came, next) = mpsc::channel();
        let pushing = {
            let waiting = Arc::clone(&waiting);
            thread::spawn(move || {
                for _ in 0..3 {
                    waiting.add(large);
                    came.send(()).unwrap();
                }
            })
        };
        assert!(next.recv_timeout(std::time::Duration::from_millis(200)).is_err(), "it waits for the first one");
        writing.0.change(|waiting| Some(waiting - large));
        next.recv().unwrap();
        assert!(next.recv_timeout(std::time::Duration::from_millis(200)).is_err());
        drop(writing);
        next.recv().unwrap();
        next.recv().unwrap();
        pushing.join().unwrap();
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn a_writer_does_not_bring_back_a_folder_that_has_gone() {
        let dir = tempfile::tempdir().unwrap();
        let (gone, sound) = (dir.path().join("gone"), vec![0.1f32; 100]);
        for sound in [None, Some((&sound[..], &sound[..]))] {
            let started = Mp4StreamWriter::start(Mp4StreamWriterConfig::new(gone.join("run/clip.mp4"), 64, 64), sound);
            assert!(matches!(started, Err(MediaError::Io(e)) if e.kind() == ErrorKind::NotFound));
            assert!(!gone.exists());
        }
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn live_ffmpeg_bt709_mux_probe_read_and_security_guards() {
        if !ffmpeg_available() || !ffprobe_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (64u32, 64u32);
        let frame_bytes = (w * h * 3) as usize;

        // 1. Streaming BT.709 H.264 + 32 kHz stereo AAC MP4
        let av_path = dir.path().join("clip.mp4");
        let audio = vec![0.1f32; 16_000];
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&av_path, w, h)
                .with_preset("ultrafast")
                .with_metadata_tag("comment", r#"{"ok":true}"#),
            Some((&audio, &audio)),
        )
        .unwrap();
        let chunk = vec![128u8; 8 * frame_bytes];
        writer.push_rgb8_chunk(&chunk, 8).unwrap();
        let summary = writer.finish().unwrap();
        assert_eq!((summary.frames_written, summary.audio_samples_written, summary.has_audio), (8, 16_000, true));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "only the video is left");
        let sound = Mp4StreamWriterConfig::new(dir.path().join("uneven.mp4"), w, h);
        assert!(Mp4StreamWriter::start(sound, Some((&audio, &audio[1..]))).is_err());

        let probe = Mp4Reader::probe(&av_path).unwrap();
        assert_eq!((probe.width, probe.height), (w, h));
        assert_eq!(probe.color_space.as_deref(), Some("bt709"));
        assert_eq!(probe.color_range.as_deref(), Some("pc"));
        let tags = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0", "-of", "csv=p=0"])
            .args(["-show_entries", "stream=color_transfer,color_primaries"])
            .arg(&av_path)
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&tags.stdout).trim(), "bt709,bt709");
        assert_eq!(
            probe.metadata.get("comment").map(String::as_str),
            Some(r#"{"ok":true}"#)
        );

        let aud_24k = Mp4Reader::read_audio_stereo_f32(&av_path, 24_000, None, None).unwrap();
        assert_eq!(aud_24k.sample_rate, 24_000);
        assert!((12_000..13_000).contains(&aud_24k.left.len()), "half a second of sound: {}", aud_24k.left.len());

        // 2. Hardened symlink guards on live MP4 paths
        #[cfg(unix)]
        {
            let link = dir.path().join("link.mp4");
            std::os::unix::fs::symlink(&av_path, &link).unwrap();
            assert!(Mp4Reader::probe(&link).is_err());
            assert!(
                Mp4StreamWriter::start(Mp4StreamWriterConfig::all_intra(&link, w, h), None).is_err()
            );
        }

        // 3. Silent GOP=1
        let orbit_path = dir.path().join("orbit.mp4");
        let mut ow = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::all_intra(&orbit_path, w, h).with_preset("ultrafast"),
            None,
        )
        .unwrap();
        ow.push_rgb8_chunk(&chunk, 8).unwrap();
        ow.finish().unwrap();

        // 4. Bounded async stdin writer (> queue cap 4), early drop, and bad-preset error propagation.
        let async_path = dir.path().join("async_multi.mp4");
        let mut aw = Mp4StreamWriter::start(Mp4StreamWriterConfig::all_intra(&async_path, w, h).with_preset("ultrafast"), None).unwrap();
        for i in 0..7u8 {
            let buf = vec![i.wrapping_mul(31); 2 * frame_bytes];
            if i % 2 == 0 { aw.push_rgb8_chunk_owned(buf, 2).unwrap(); } else { aw.push_rgb8_chunk(&buf, 2).unwrap(); }
        }
        assert_eq!(aw.finish().unwrap().frames_written, 14);
        assert_eq!(Mp4Reader::probe(&async_path).unwrap().frame_count, Some(14));

        let sound_left = || std::fs::read_dir(dir.path()).unwrap().any(|e| e.unwrap().file_name().to_string_lossy().contains("cozy_media_mux"));
        let mut dw = Mp4StreamWriter::start(Mp4StreamWriterConfig::all_intra(dir.path().join("early_drop.mp4"), w, h).with_preset("ultrafast"), Some((&audio, &audio))).unwrap();
        dw.push_rgb8_chunk_owned(vec![64u8; 4 * frame_bytes], 4).unwrap();
        assert!(sound_left());
        drop(dw);
        assert!(!sound_left(), "a dropped writer takes its sound along");

        // Until ffmpeg is gone and a push fails: that one says why, not only that the pipe broke.
        let mut bw = Mp4StreamWriter::start(Mp4StreamWriterConfig::all_intra(dir.path().join("bad_preset.mp4"), w, h).with_preset("nonexistent_preset_ev025"), Some((&audio, &audio))).unwrap();
        let said = (0..100_000).find_map(|_| bw.push_rgb8_chunk_owned(vec![32u8; 2 * frame_bytes], 2).err()).expect("ffmpeg refuses the preset").to_string();
        assert!(said.contains("preset"), "{said}");
        assert!(bw.finish().is_err(), "a video ffmpeg gave up isn't finished");
        assert!(!sound_left(), "a failed one too");

        // 5. Hardened video frame sampling: scale, even temporal_patch=2 alignment, timestamps, cancel.
        let (sampled, ts) = Mp4Reader::sample_video_frames_rgb8(&orbit_path, Some(10.0), Some(2), Some(6), Some(32), Some(0.5), None).unwrap();
        assert!(sampled.len() >= 2 && sampled.len() <= 6 && sampled.len().is_multiple_of(2) && sampled.len() == ts.len());
        assert!(sampled.iter().all(|f| f.width <= 32 && f.height <= 32) && ts.windows(2).all(|p| p[1] > p[0]));
        let cancelled = AtomicBool::new(true);
        assert!(Mp4Reader::sample_video_frames_rgb8(&orbit_path, Some(4.0), Some(2), Some(4), Some(32), None, Some(&cancelled)).is_err());

        // 6. `mux_video_with_source_audio` works on standalone audio files (e.g. `<Audio 1>` WAV)
        //    and returns Ok(false) on silent video sources without creating output.
        let wav_path = dir.path().join("tone.wav");
        let n_samples = 16_000usize;
        let mut wav_bytes = Vec::with_capacity(44 + n_samples * 4);
        let data_len = (n_samples * 4) as u32;
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());
        wav_bytes.extend_from_slice(&32_000u32.to_le_bytes());
        wav_bytes.extend_from_slice(&(32_000u32 * 4).to_le_bytes());
        wav_bytes.extend_from_slice(&4u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&data_len.to_le_bytes());
        for _ in 0..n_samples {
            wav_bytes.extend_from_slice(&4000i16.to_le_bytes());
            wav_bytes.extend_from_slice(&(-4000i16).to_le_bytes());
        }
        fs::write(&wav_path, &wav_bytes).unwrap();
        let muxed_wav = dir.path().join("orbit_with_wav.mp4");
        assert!(
            mux_video_with_source_audio(
                &orbit_path,
                &wav_path,
                &muxed_wav,
                0.0,
                0.5,
                false,
                &BTreeMap::new(),
            )
            .unwrap()
        );
        assert!(Mp4Reader::probe(&muxed_wav).unwrap().has_audio);
        let silent_out = dir.path().join("still_silent.mp4");
        assert!(
            !mux_video_with_source_audio(
                &orbit_path,
                &orbit_path,
                &silent_out,
                0.0,
                0.5,
                false,
                &BTreeMap::new(),
            )
            .unwrap()
        );
        assert!(!silent_out.exists());

        // 7. `Mp4WriteSummary::verify_frames`, `finish_verified`, and `mux_rgb8_mp4_bytes`.
        summary.verify_frames(8).unwrap();
        assert!(summary.verify_frames(0).is_err());
        assert!(summary.verify_frames(7).is_err());

        let verified_path = dir.path().join("verified.mp4");
        let mut vw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&verified_path, w, h).with_preset("ultrafast"),
            None,
        )
        .unwrap();
        vw.push_rgb8_chunk(&chunk, 8).unwrap();
        assert_eq!(vw.finish_verified(8).unwrap().frames_written, 8);

        let mismatched_path = dir.path().join("mismatched.mp4");
        let mut mw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&mismatched_path, w, h).with_preset("ultrafast"),
            None,
        )
        .unwrap();
        mw.push_rgb8_chunk(&chunk, 8).unwrap();
        assert!(mw.finish_verified(9).is_err());

        let bytes_av = mux_rgb8_mp4_bytes(
            Mp4StreamWriterConfig::new(dir.path().join("bytes_av.mp4"), w, h)
                .with_preset("ultrafast"),
            &chunk,
            8,
            Some((&audio, &audio)),
            true,
        )
        .unwrap();
        assert!(!bytes_av.is_empty());
        assert!(
            mux_rgb8_mp4_bytes(
                Mp4StreamWriterConfig::new(dir.path().join("bytes_zero.mp4"), w, h)
                    .with_preset("ultrafast"),
                &[],
                0,
                None,
                true,
            )
            .is_err()
        );
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn stream_reader_preserves_exact_odd_crop_offset_and_dims_on_yuv420p() {
        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("odd_crop.mp4");
        let (w, h) = (192usize, 108usize);
        // Exact odd crop region matching `1920x1080 -> 1344x768` style odd offset (`x=15`) plus
        // odd `y=3`, odd `width=161`, odd `height=101`.
        let crop = CropRegion {
            x: 15,
            y: 3,
            width: 161,
            height: 101,
        };
        let mut frame = vec![16u8; w * h * 3];
        for y in crop.y..(crop.y + crop.height) {
            for x in crop.x..(crop.x + crop.width) {
                let p = (y * w + x) * 3;
                frame[p] = 240;
                frame[p + 1] = 240;
                frame[p + 2] = 240;
            }
        }
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::all_intra(&clip, w as u32, h as u32)
                .with_crf(2)
                .with_preset("ultrafast"),
            None,
        )
        .unwrap();
        writer.push_rgb8_chunk(&frame, 1).unwrap();
        writer.finish().unwrap();

        let mut reader = Mp4FrameStreamReader::open(&clip, Some(crop), None, None).unwrap();
        let mut out = Vec::new();
        assert!(reader.read_next_frame_into(&mut out).unwrap());
        assert_eq!((reader.width(), reader.height()), (crop.width as u32, crop.height as u32));
        assert_eq!(out.len(), crop.width * crop.height * 3);
        // If `yuv420p` snapped `x=15 -> 14` or `y=3 -> 2`, the first column/row would be dark (~16).
        let px = |x: usize, y: usize| -> u8 { out[(y * crop.width + x) * 3] };
        assert!(px(0, 50) > 200, "x=15 left column snapped to x=14: luma={}", px(0, 50));
        assert!(px(80, 0) > 200, "y=3 top row snapped to y=2: luma={}", px(80, 0));
        assert!(
            px(crop.width - 1, 50) > 200,
            "rightmost odd-width column clipped: luma={}",
            px(crop.width - 1, 50)
        );
        assert!(
            px(80, crop.height - 1) > 200,
            "bottommost odd-height row clipped: luma={}",
            px(80, crop.height - 1)
        );
        assert!(!reader.read_next_frame_into(&mut out).unwrap());
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn frames_read_by_their_numbers_are_those_frames() {
        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("clip.mp4");
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=24:d=2", "-g", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status();
        assert!(made.unwrap().success());
        let all = Mp4Reader::read_video_frames_rgb8(&clip, 0, None).unwrap();
        assert_eq!(all.frame_count, 48);
        let some = Mp4Reader::read_video_frames_at(&clip, &BTreeSet::from([31, 0, 7, 47, 48])).unwrap();
        assert_eq!(some.frame_count, 4);
        for (at, frame) in [0, 7, 31, 47].into_iter().enumerate() {
            assert!(some.frame(at) == all.frame(frame), "frame {frame}");
        }
        let part = Mp4Reader::read_video_frames_rgb8(&clip, 5, Some(3)).unwrap();
        assert!((0..3).all(|at| part.frame(at) == all.frame(5 + at)) && part.frame_count == 3);
    }
}
