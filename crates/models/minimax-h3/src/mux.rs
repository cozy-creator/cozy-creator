//! Streaming BT.709 H.264/AAC MP4 muxer, rational A/V clock sync, crossfaders, shot-cut
//! detector, packet-copy `retake` splicer, and `Mp4Reader` for MiniMax-H3 (`xs-238`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero C-FFI dependencies:
//! - Exact rational `AvClock` (`5/3` ticks/frame @ 24 fps / 32 kHz / 40 Hz audio latents) with
//!   `exit_offset ∈ [-1/3, +1/3]` ticks and zero cumulative drift across arbitrary chains.
//! - Pure-Rust 4-frame linear RGB8 video crossfade & 40 ms (`1280` samples @ 32 kHz) equal-power
//!   cosine/sine stereo audio crossfade.
//! - Exact `retake` shot-change detector (64px block-mean MAD + 16-bin RGB histogram TV +
//!   neighbor motion suppression + 4-frame flash guard).
//! - Incremental streaming `Mp4StreamWriter` feeding raw RGB8 chunks (e.g. 8-frame VAE chunks)
//!   directly to `ffmpeg` (`libx264`, BT.709 full-range, configurable GOP including `GOP=1` for
//!   `orbit`, optional silent mode, optional custom JSON container metadata, 32 kHz stereo `fltp`
//!   AAC) so full-clip RGB frames never accumulate in RAM.
//! - Packet-copy `splice_retake_mp4` stream-copying outside `[start, end)` packets untouched.
//! - `Mp4Reader` probing and decoding RGB8 video frames + 32 kHz stereo F32 PCM audio.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, Command, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_LATENTS_PER_SECOND, H3_AUDIO_SAMPLING_RATE, H3_FPS,
    H3_FRAMES_PER_CHUNK, H3_LATENTS_PER_CHUNK, H3_MAX_FRAMES, H3_MIN_FRAMES, MinimaxH3Error,
    Result,
};

/// Default video crossfade length in frames (Herrgotts' 4-frame linear crossfade).
pub const CROSSFADE_VIDEO_FRAMES: usize = 4;
/// Default equal-power audio crossfade duration at 32 kHz (`40 ms = 1/25 s = 1280` samples).
pub const CROSSFADE_AUDIO_SAMPLES_32K: usize = (H3_AUDIO_SAMPLING_RATE as usize) / 25;
/// One second of carried sound in frames (24) and audio ticks (40).
pub const AUDIO_CARRY_FRAMES: u32 = H3_FPS;
pub const AUDIO_CARRY_TICKS: u32 = H3_AUDIO_LATENTS_PER_SECOND;
/// Allowed cycle-aligned picture carry windows (`17k + 5` frames -> `7, 12, 17` latents).
pub const CONTEXT_CARRY_FRAMES: [u32; 3] = [22, 39, 56];

/// Shot-cut detector thresholds matching `packages/minimax-h3/minimax_h3/retake.py`.
const SHOT_CUT_MIN_PICTURE_MAD: f64 = 0.08;
const SHOT_CUT_MIN_COLOUR_TV: f64 = 0.10;
const SHOT_CUT_OUTLIER_MULT: f64 = 4.0;
const SHOT_CUT_TARGET_SIDE: usize = 64;
const SHOT_CUT_FLASH_GUARD_FRAMES: usize = 4;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Exact Rational Arithmetic & Zero-Drift A/V Clock (`AvClock`)
// ============================================================================

/// Exact reduced rational number `num / den` (`den > 0`), matching Python `fractions.Fraction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    num: i64,
    den: i64,
}

impl Rational {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };
    /// Exact MiniMax-H3 audio ticks per video frame (`40 / 24 = 5 / 3`).
    pub const TICKS_PER_FRAME: Self = Self { num: 5, den: 3 };

    /// Construct a reduced rational `num / den`, returning an error if `den == 0`.
    pub fn new(num: i64, den: i64) -> Result<Self> {
        if den == 0 {
            return Err(MinimaxH3Error::Geometry(
                "Rational denominator cannot be zero".into(),
            ));
        }
        let (n, d) = if den < 0 {
            (
                num.checked_neg().ok_or_else(|| {
                    MinimaxH3Error::Geometry("Rational numerator negation overflow".into())
                })?,
                den.checked_neg().ok_or_else(|| {
                    MinimaxH3Error::Geometry("Rational denominator negation overflow".into())
                })?,
            )
        } else {
            (num, den)
        };
        let g = gcd_i64(n.unsigned_abs(), d.unsigned_abs()) as i64;
        Ok(Self {
            num: n / g,
            den: d / g,
        })
    }

    #[inline]
    pub const fn from_int(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    #[inline]
    pub const fn num(self) -> i64 {
        self.num
    }

    #[inline]
    pub const fn den(self) -> i64 {
        self.den
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }

    pub fn checked_add(self, rhs: Self) -> Result<Self> {
        let lhs_term = i128::from(self.num)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational add lhs overflow".into()))?;
        let rhs_term = i128::from(rhs.num)
            .checked_mul(i128::from(self.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational add rhs overflow".into()))?;
        let n = lhs_term
            .checked_add(rhs_term)
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational add sum overflow".into()))?;
        let d = i128::from(self.den)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational add den overflow".into()))?;
        from_i128_pair(n, d)
    }

    pub fn checked_sub(self, rhs: Self) -> Result<Self> {
        let lhs_term = i128::from(self.num)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational sub lhs overflow".into()))?;
        let rhs_term = i128::from(rhs.num)
            .checked_mul(i128::from(self.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational sub rhs overflow".into()))?;
        let n = lhs_term
            .checked_sub(rhs_term)
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational sub diff overflow".into()))?;
        let d = i128::from(self.den)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational sub den overflow".into()))?;
        from_i128_pair(n, d)
    }

    pub fn checked_mul(self, rhs: Self) -> Result<Self> {
        let n = i128::from(self.num)
            .checked_mul(i128::from(rhs.num))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational mul num overflow".into()))?;
        let d = i128::from(self.den)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MinimaxH3Error::Geometry("Rational mul den overflow".into()))?;
        from_i128_pair(n, d)
    }

    /// Exact ceiling integer (`math.ceil(Fraction)`).
    pub fn ceil(self) -> i64 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den);
        if r > 0 { q + 1 } else { q }
    }

    /// Exact floor integer (`math.floor(Fraction)`).
    pub fn floor(self) -> i64 {
        self.num.div_euclid(self.den)
    }

    /// Exact round-half-to-even (banker's rounding, matching Python 3 `round(Fraction)`).
    pub fn round_ties_to_even(self) -> i64 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den);
        let twice_r = i128::from(r) * 2;
        let den = i128::from(self.den);
        match twice_r.cmp(&den) {
            std::cmp::Ordering::Less => q,
            std::cmp::Ordering::Greater => q + 1,
            std::cmp::Ordering::Equal => {
                if q % 2 == 0 {
                    q
                } else {
                    q + 1
                }
            }
        }
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let lhs = i128::from(self.num) * i128::from(other.den);
        let rhs = i128::from(other.num) * i128::from(self.den);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl FromStr for Rational {
    type Err = MinimaxH3Error;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if let Some((a, b)) = trimmed.split_once('/') {
            let num: i64 = a.trim().parse().map_err(|e| {
                MinimaxH3Error::Geometry(format!("invalid rational numerator in {s:?}: {e}"))
            })?;
            let den: i64 = b.trim().parse().map_err(|e| {
                MinimaxH3Error::Geometry(format!("invalid rational denominator in {s:?}: {e}"))
            })?;
            Self::new(num, den)
        } else {
            let num: i64 = trimmed
                .parse()
                .map_err(|e| MinimaxH3Error::Geometry(format!("invalid rational {s:?}: {e}")))?;
            Ok(Self::from_int(num))
        }
    }
}

fn gcd_i64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn from_i128_pair(n: i128, d: i128) -> Result<Rational> {
    if d == 0 {
        return Err(MinimaxH3Error::Geometry(
            "Rational denominator cannot be zero".into(),
        ));
    }
    let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
    let g = gcd_u128(n.unsigned_abs(), d.unsigned_abs()) as i128;
    let rn = i64::try_from(n / g)
        .map_err(|_| MinimaxH3Error::Geometry("Rational numerator overflow".into()))?;
    let rd = i64::try_from(d / g)
        .map_err(|_| MinimaxH3Error::Geometry("Rational denominator overflow".into()))?;
    Ok(Rational { num: rn, den: rd })
}

/// What a segment carries from its predecessor (picture window and/or 1 s of sound).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CarrySpec {
    pub frames: u32,
    pub audio: bool,
}

impl CarrySpec {
    pub const NONE: Self = Self {
        frames: 0,
        audio: false,
    };

    pub fn new(frames: u32, audio: bool) -> Result<Self> {
        let spec = Self { frames, audio };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(self) -> Result<()> {
        if self.frames != 0 && !CONTEXT_CARRY_FRAMES.contains(&self.frames) {
            return Err(MinimaxH3Error::Geometry(format!(
                "carried picture window must be 0, 22, 39, or 56 frames (got {})",
                self.frames
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        self.frames > 0 || self.audio
    }

    /// Regenerated, cut head frames needed for this carry (`frames`, or `24` for audio-only).
    #[inline]
    pub const fn head_frames(self) -> u32 {
        if self.frames > 0 {
            self.frames
        } else if self.audio {
            AUDIO_CARRY_FRAMES
        } else {
            0
        }
    }
}

/// Exact audio tick count for `frames` video frames at 24 fps / 40 Hz (`(5 * frames + 1) / 3`).
#[inline]
pub const fn audio_ticks_for_frames(frames: u32) -> u32 {
    (5 * frames + 1) / 3
}

/// Snap a frame count up onto MiniMax-H3's `17n + 5` video VAE grid.
#[inline]
pub const fn align_up_17n_plus_5(frames: u32) -> u32 {
    let rem = frames % H3_FRAMES_PER_CHUNK;
    let add = (H3_LATENTS_PER_CHUNK + H3_FRAMES_PER_CHUNK - rem) % H3_FRAMES_PER_CHUNK;
    frames + add
}

/// One segment's exact rational A/V clock plan (matches `continuation.py::ContinuationPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvSegmentPlan {
    pub new_frames: u32,
    pub carried: CarrySpec,
    pub successor: CarrySpec,
    pub suffix: CarrySpec,
    pub tail: u32,
}

impl AvSegmentPlan {
    pub fn new(
        new_frames: u32,
        carried: CarrySpec,
        successor: CarrySpec,
        suffix: CarrySpec,
        tail: u32,
    ) -> Result<Self> {
        let plan = Self {
            new_frames,
            carried,
            successor,
            suffix,
            tail,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<()> {
        self.carried.validate()?;
        self.successor.validate()?;
        self.suffix.validate()?;
        if self.new_frames == 0 {
            return Err(MinimaxH3Error::Geometry(
                "AvSegmentPlan requires new_frames >= 1".into(),
            ));
        }
        if self.cut_tail() > 0 && self.successor.is_active() {
            return Err(MinimaxH3Error::Geometry(
                "a segment cutting its tail cannot carry to a successor".into(),
            ));
        }
        if self.suffix.is_active()
            && (self.suffix.frames == 0
                || self.tail > self.suffix.frames
                || self.sample_frames() != self.prefix_frames() + self.new_frames + self.suffix.frames)
        {
            return Err(MinimaxH3Error::Geometry(
                "suffix must align exactly to the sample's final whole VAE cycles".into(),
            ));
        }
        let sf = self.sample_frames();
        if !(H3_MIN_FRAMES..=H3_MAX_FRAMES).contains(&sf) {
            return Err(MinimaxH3Error::Geometry(format!(
                "sample_frames ({sf}) outside supported MiniMax-H3 envelope [{H3_MIN_FRAMES}, {H3_MAX_FRAMES}]"
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn prefix_frames(&self) -> u32 {
        self.carried.head_frames()
    }

    #[inline]
    pub const fn cut_tail(&self) -> u32 {
        if self.tail > self.suffix.frames {
            self.tail
        } else {
            self.suffix.frames
        }
    }

    #[inline]
    pub const fn sample_frames(&self) -> u32 {
        align_up_17n_plus_5(self.prefix_frames() + self.new_frames + self.cut_tail())
    }

    #[inline]
    pub const fn delivery_end(&self) -> u32 {
        if self.cut_tail() > 0 {
            self.prefix_frames() + self.new_frames
        } else if self.successor.audio && self.successor.frames == 0 {
            let sf = self.sample_frames();
            let covered = 3 * audio_ticks_for_frames(sf) / 5;
            if covered < sf { covered } else { sf }
        } else {
            self.sample_frames()
        }
    }

    #[inline]
    pub const fn delivered_frames(&self) -> u32 {
        self.delivery_end() - self.prefix_frames()
    }

    /// Delivered audio end position in exact rational ticks.
    pub fn sound_end(&self) -> Result<Rational> {
        let picture =
            Rational::TICKS_PER_FRAME.checked_mul(Rational::from_int(i64::from(self.delivery_end())))?;
        if !self.successor.audio {
            return Ok(picture);
        }
        let sampled_ticks = i64::from(audio_ticks_for_frames(self.sample_frames()));
        let end_tick = sampled_ticks.min(picture.ceil());
        Ok(Rational::from_int(end_tick))
    }

    /// Exact sub-tick offset (`sound_end - 5/3 * delivery_end`), always in `[-1/3, +1/3]` ticks!
    pub fn exit_offset(&self) -> Result<Rational> {
        let picture =
            Rational::TICKS_PER_FRAME.checked_mul(Rational::from_int(i64::from(self.delivery_end())))?;
        self.sound_end()?.checked_sub(picture)
    }

    /// Exact `[start_sample, end_sample)` range at `sample_rate` (32 kHz -> 800 samples/tick).
    pub fn audio_sample_range(&self, entry_offset: Rational, sample_rate: u32) -> Result<(usize, usize)> {
        let prefix_ticks = Rational::TICKS_PER_FRAME
            .checked_mul(Rational::from_int(i64::from(self.prefix_frames())))?;
        let start = if self.carried.audio {
            prefix_ticks.checked_add(entry_offset)?
        } else {
            prefix_ticks
        };
        if start < Rational::ZERO {
            return Err(MinimaxH3Error::Geometry(
                "carried sound ends before segment begins".into(),
            ));
        }
        let end = self.sound_end()?;
        let per_tick = Rational::new(i64::from(sample_rate), i64::from(H3_AUDIO_LATENTS_PER_SECOND))?;
        let s_idx = start.checked_mul(per_tick)?.round_ties_to_even();
        let e_idx = end.checked_mul(per_tick)?.round_ties_to_even();
        if s_idx < 0 || e_idx < s_idx {
            return Err(MinimaxH3Error::Geometry(format!(
                "invalid audio sample range [{s_idx}, {e_idx})"
            )));
        }
        Ok((s_idx as usize, e_idx as usize))
    }
}

/// Per-segment video/audio slice produced by [`AvClock::step_segment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentAvSlice {
    pub sample_frames: u32,
    pub prefix_frames: u32,
    pub delivery_end: u32,
    pub delivered_frames: u32,
    pub audio_start_sample: usize,
    pub audio_end_sample: usize,
    pub delivered_audio_ticks: Rational,
    pub entry_offset: Rational,
    pub exit_offset: Rational,
}

/// Cumulative zero-drift A/V clock tracker across chained MiniMax-H3 continuations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvClock {
    pub fps: u32,
    pub sample_rate: u32,
    pub total_frames: u64,
    pub total_audio_ticks: Rational,
    pub total_audio_samples: u64,
    pub audio_offset: Rational,
}

impl Default for AvClock {
    fn default() -> Self {
        Self::new()
    }
}

impl AvClock {
    pub const fn new() -> Self {
        Self {
            fps: H3_FPS,
            sample_rate: H3_AUDIO_SAMPLING_RATE,
            total_frames: 0,
            total_audio_ticks: Rational::ZERO,
            total_audio_samples: 0,
            audio_offset: Rational::ZERO,
        }
    }

    /// Advance the clock by one segment plan, enforcing `exit_offset ∈ [-1/3, +1/3]` ticks and
    /// accumulating exact rational audio ticks, video frames, and cumulative target PCM samples.
    pub fn step_segment(&mut self, plan: AvSegmentPlan) -> Result<SegmentAvSlice> {
        plan.validate()?;
        let entry_offset = self.audio_offset;
        let (audio_start_sample, audio_end_sample) =
            plan.audio_sample_range(entry_offset, self.sample_rate)?;
        let exit_offset = plan.exit_offset()?;

        let third = Rational::new(1, 3)?;
        let neg_third = Rational::new(-1, 3)?;
        if exit_offset < neg_third || exit_offset > third || 3 % exit_offset.den() != 0 {
            return Err(MinimaxH3Error::Geometry(format!(
                "exit_offset {exit_offset} violated [-1/3, +1/3] tick invariant"
            )));
        }

        let prefix_ticks = Rational::TICKS_PER_FRAME
            .checked_mul(Rational::from_int(i64::from(plan.prefix_frames())))?;
        let start_ticks = if plan.carried.audio {
            prefix_ticks.checked_add(entry_offset)?
        } else {
            prefix_ticks
        };
        let delivered_audio_ticks = plan.sound_end()?.checked_sub(start_ticks)?;

        let delivered_frames = plan.delivered_frames();
        self.total_frames += u64::from(delivered_frames);
        self.total_audio_ticks = self.total_audio_ticks.checked_add(delivered_audio_ticks)?;
        let per_tick = Rational::new(
            i64::from(self.sample_rate),
            i64::from(H3_AUDIO_LATENTS_PER_SECOND),
        )?;
        self.total_audio_samples = self
            .total_audio_ticks
            .checked_mul(per_tick)?
            .round_ties_to_even()
            .max(0) as u64;
        self.audio_offset = if plan.successor.audio {
            exit_offset
        } else {
            Rational::ZERO
        };

        Ok(SegmentAvSlice {
            sample_frames: plan.sample_frames(),
            prefix_frames: plan.prefix_frames(),
            delivery_end: plan.delivery_end(),
            delivered_frames,
            audio_start_sample,
            audio_end_sample,
            delivered_audio_ticks,
            entry_offset,
            exit_offset,
        })
    }

    /// Exact A/V drift in seconds (`total_audio_samples / sample_rate - total_frames / fps`).
    pub fn drift_seconds(&self) -> f64 {
        let audio_s = (self.total_audio_samples as f64) / f64::from(self.sample_rate);
        let video_s = (self.total_frames as f64) / f64::from(self.fps);
        audio_s - video_s
    }

    /// Exact rational drift in ticks (`total_audio_ticks - 5/3 * total_frames`), which telescopes
    /// identically to `audio_offset ∈ [-1/3, +1/3]` across arbitrary continuation chains!
    pub fn drift_ticks(&self) -> Result<Rational> {
        let v_ticks =
            Rational::TICKS_PER_FRAME.checked_mul(Rational::from_int(self.total_frames as i64))?;
        self.total_audio_ticks.checked_sub(v_ticks)
    }
}

// ============================================================================
// Pure-Rust Video & Audio Crossfaders
// ============================================================================

/// 4-frame (or arbitrary `n`-frame) linear RGB8 video crossfade matching `shot.py::_faded`:
/// for frame `k` in `0..n`, `w = (k + 1) / (n + 1)` (`0.2, 0.4, 0.6, 0.8` for `n = 4`),
/// `out[k] = round((1 - w) * from[k] + w * to[k])`.
pub fn crossfade_video_frames_rgb8(
    from_frames: &[&[u8]],
    to_frames: &[&[u8]],
    width: u32,
    height: u32,
) -> Result<Vec<Vec<u8>>> {
    if from_frames.len() != to_frames.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "video crossfade frame count mismatch: from={} vs to={}",
            from_frames.len(),
            to_frames.len()
        )));
    }
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MinimaxH3Error::Geometry("frame byte size overflow".into()))?;
    let count = from_frames.len();
    let mut blended = Vec::with_capacity(count);
    for (idx, (&a, &b)) in from_frames.iter().zip(to_frames.iter()).enumerate() {
        if a.len() != expected_bytes || b.len() != expected_bytes {
            return Err(MinimaxH3Error::Geometry(format!(
                "frame {idx} byte len mismatch (from={}, to={}, expected={expected_bytes})",
                a.len(),
                b.len()
            )));
        }
        let w = ((idx + 1) as f32) / ((count + 1) as f32);
        let one_minus_w = 1.0 - w;
        let mut frame = Vec::with_capacity(expected_bytes);
        for (&pa, &pb) in a.iter().zip(b.iter()) {
            let mixed = (one_minus_w * f32::from(pa) + w * f32::from(pb))
                .round()
                .clamp(0.0, 255.0) as u8;
            frame.push(mixed);
        }
        blended.push(frame);
    }
    Ok(blended)
}

/// 40 ms (`1280` samples @ 32 kHz, or arbitrary length) equal-power cosine/sine stereo F32
/// audio crossfade matching `shot.py::crossfade`:
/// `theta[i] = ((i + 1) / (N + 1)) * (pi / 2)`, `out = from * cos(theta) + to * sin(theta)`.
pub fn crossfade_audio_stereo_f32(
    from: [&[f32]; 2],
    to: [&[f32]; 2],
) -> Result<[Vec<f32>; 2]> {
    let n = from[0].len();
    if from[1].len() != n || to[0].len() != n || to[1].len() != n {
        return Err(MinimaxH3Error::Geometry(format!(
            "audio crossfade length mismatch: from=[{}, {}], to=[{}, {}]",
            from[0].len(),
            from[1].len(),
            to[0].len(),
            to[1].len()
        )));
    }
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);
    let denom = (n + 1) as f64;
    for i in 0..n {
        let theta = ((i + 1) as f64 / denom) * std::f64::consts::FRAC_PI_2;
        let c = theta.cos() as f32;
        let s = theta.sin() as f32;
        left.push(from[0][i] * c + to[0][i] * s);
        right.push(from[1][i] * c + to[1][i] * s);
    }
    Ok([left, right])
}

/// Splice two stereo F32 buffers `[left, right]` with an equal-power cosine/sine overlap of
/// `fade_samples` (default [`CROSSFADE_AUDIO_SAMPLES_32K`] = 1,280 samples @ 32 kHz), returning
/// total length `a.len() + b.len() - eff_fade`.
pub fn splice_audio_crossfade_stereo_f32(
    a: [&[f32]; 2],
    b: [&[f32]; 2],
    fade_samples: usize,
) -> Result<[Vec<f32>; 2]> {
    if a[0].len() != a[1].len() || b[0].len() != b[1].len() {
        return Err(MinimaxH3Error::Geometry(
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
        )?;
        out_l.extend_from_slice(&fl);
        out_r.extend_from_slice(&fr);
    }
    out_l.extend_from_slice(&b[0][eff_fade..]);
    out_r.extend_from_slice(&b[1][eff_fade..]);
    Ok([out_l, out_r])
}

// ============================================================================
// Shot-Change Detector (`detect_shot_cuts` — matches `retake.py::shot_changes`)
// ============================================================================

struct FrameMeasure {
    small_rgb: Vec<f64>,
    hist_48: [f64; 48],
}

fn measure_rgb8_frame(rgb: &[u8], width: usize, height: usize) -> Result<FrameMeasure> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MinimaxH3Error::Geometry("frame dimensions overflow".into()))?;
    if rgb.len() != expected || width == 0 || height == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "RGB8 frame len {} does not match {width}x{height}x3 ({expected})",
            rgb.len()
        )));
    }
    let factor = (height.max(width) / SHOT_CUT_TARGET_SIDE)
        .min(height.min(width))
        .max(1);
    let sh = height / factor;
    let sw = width / factor;
    let mut small_rgb = vec![0.0f64; sh * sw * 3];
    let block_norm = 1.0f64 / ((factor * factor) as f64 * 255.0);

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
    let inv_total = 1.0f64 / ((width * height * 3) as f64);
    let mut hist_48 = [0.0f64; 48];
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
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Detect shot-cut frame indices (first frame opening a new shot) across consecutive RGB8 frames.
///
/// Exact Rust port of `packages/minimax-h3/minimax_h3/retake.py::shot_changes`:
/// - 64px block-mean MAD `>= max(0.08, 4 * median)`
/// - AND 16-bin RGB histogram TV `>= max(0.10, 4 * median)`
/// - AND adjacent neighbor pairs below threshold (suppresses sustained camera motion / whip pans)
/// - AND change persists across `±4` frames (suppresses strobes / muzzle flashes).
pub fn detect_shot_cuts(frames: &[&[u8]], width: u32, height: u32) -> Result<Vec<usize>> {
    if frames.len() < 3 {
        return Ok(Vec::new());
    }
    let (w, h) = (width as usize, height as usize);
    let measured: Vec<FrameMeasure> = frames
        .iter()
        .map(|f| measure_rgb8_frame(f, w, h))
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
        0.5 * ha.iter().zip(hb.iter()).map(|(&x, &y)| (y - x).abs()).sum::<f64>()
    };

    let last = measured.len() - 1;
    let moved: Vec<f64> = (0..last).map(|i| picture(i, i + 1)).collect();
    let colour_diffs: Vec<f64> = (0..last).map(|i| colour(i, i + 1)).collect();

    let least_pic = SHOT_CUT_MIN_PICTURE_MAD.max(SHOT_CUT_OUTLIER_MULT * median_f64(&moved));
    let least_col = SHOT_CUT_MIN_COLOUR_TV.max(SHOT_CUT_OUTLIER_MULT * median_f64(&colour_diffs));

    let changed = |a: usize, b: usize| -> bool {
        picture(a, b) >= least_pic && colour(a, b) >= least_col
    };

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
        let left_anchor = i.saturating_sub(SHOT_CUT_FLASH_GUARD_FRAMES);
        let right_anchor = (i + 1 + SHOT_CUT_FLASH_GUARD_FRAMES).min(last);
        if changed(left_anchor, i + 1) && changed(i, right_anchor) {
            cuts.push(i + 1);
        }
    }
    Ok(cuts)
}

/// Find the closest detected shot cut within `snap_radius` frames (default `17`) of `target_frame`
/// for `retake` suffix branching.
pub fn find_shot_cut_near(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    target_frame: usize,
    snap_radius: usize,
) -> Result<Option<usize>> {
    let cuts = detect_shot_cuts(frames, width, height)?;
    Ok(cuts
        .into_iter()
        .filter(|&c| c.abs_diff(target_frame) <= snap_radius)
        .min_by_key(|&c| c.abs_diff(target_frame)))
}

// ============================================================================
// Tool Discovery & Temp File RAII Guard
// ============================================================================

/// Return true if `ffmpeg` is invocable on `PATH`.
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
pub fn ffprobe_available() -> bool {
    Command::new("ffprobe")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn unique_temp_path(parent: &Path, tag: &str, ext: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    parent.join(format!(".cozy_h3_{tag}_{pid}_{id}.{ext}"))
}

const MAX_STDERR_TAIL_BYTES: usize = 128 * 1024;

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

fn validate_local_path_no_nul(path: &Path) -> Result<()> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(MinimaxH3Error::Config(format!(
            "invalid local path {:?}: empty or contains NUL byte",
            path
        )));
    }
    Ok(())
}

/// Format a local filesystem path as an explicit `file:<path>` `OsString` argument for
/// `ffmpeg`/`ffprobe` (paired with `-protocol_whitelist file[,pipe]`), eliminating both
/// leading-`-` option injection and protocol-prefix (`http:`, `concat:`, etc.) injection while
/// preserving arbitrary non-UTF8 OS paths via `&OsStr`.
fn ffmpeg_file_arg(path: &Path) -> Result<OsString> {
    validate_local_path_no_nul(path)?;
    let mut arg = OsString::from("file:");
    arg.push(path.as_os_str());
    Ok(arg)
}

/// Format a concat-demuxer `file '...'` line after canonicalizing and rejecting `\n`, `\r`, `\0`.
fn format_concat_entry(path: &Path) -> Result<String> {
    validate_local_path_no_nul(path)?;
    let abs = fs::canonicalize(path)?;
    let s = abs.to_str().ok_or_else(|| {
        MinimaxH3Error::Config(format!(
            "concat path {:?} is not valid UTF-8 for ffmpeg concat demuxer",
            abs
        ))
    })?;
    if s.bytes().any(|b| b == b'\n' || b == b'\r' || b == 0) {
        return Err(MinimaxH3Error::Config(format!(
            "concat path {:?} contains forbidden newline/CR/NUL character",
            abs
        )));
    }
    let escaped = s.replace('\'', "'\\''");
    Ok(format!("file '{escaped}'\n"))
}

/// Resolve a path to a comparable canonical identity (canonicalizing parent + file name when the
/// target file does not yet exist) so aliasing checks catch identical paths reliably.
fn comparable_path_key(path: &Path) -> Result<PathBuf> {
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

struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

// ============================================================================
// Streaming BT.709 H.264/AAC MP4 Writer (`Mp4StreamWriter`)
// ============================================================================

/// Color range signaling for BT.709 H.264 streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoColorRange {
    /// Full-range (`pc` / `0..255`), matching MiniMax-H3 streaming decode output.
    #[default]
    Full,
    /// Limited TV range (`tv` / `16..235`).
    Limited,
}

/// Audio track configuration for [`Mp4StreamWriter`] (`32 kHz` stereo `fltp` AAC by default).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mp4AudioConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub bitrate_kbps: u32,
}

impl Default for Mp4AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: H3_AUDIO_SAMPLING_RATE,
            channels: H3_AUDIO_CHANNELS as u16,
            bitrate_kbps: 192,
        }
    }
}

/// Configuration for streaming BT.709 H.264/AAC MP4 output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mp4StreamWriterConfig {
    pub output_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Optional explicit H.264 GOP / keyframe interval (`Some(1)` for `orbit` all-intra).
    pub keyframe_interval: Option<u32>,
    /// `libx264` CRF quality target (default `18`).
    pub crf: u8,
    /// `libx264` speed preset (default `"medium"`).
    pub preset: String,
    /// Color range (BT.709 primaries/transfer/matrix, default `Full`).
    pub color_range: VideoColorRange,
    /// Optional audio track (`None` produces a silent MP4 with zero audio track, e.g. `orbit`).
    pub audio: Option<Mp4AudioConfig>,
    /// Optional container metadata tags (e.g. `"comment"` holding JSON provenance/orbit metadata).
    pub metadata: BTreeMap<String, String>,
    /// Optional explicit `ffmpeg` binary path (defaults to `"ffmpeg"` on `PATH`).
    pub ffmpeg_bin: Option<PathBuf>,
}

impl Mp4StreamWriterConfig {
    /// Standard 24 fps BT.709 full-range H.264 + 32 kHz stereo AAC MP4 config.
    pub fn new(output_path: impl Into<PathBuf>, width: u32, height: u32) -> Self {
        Self {
            output_path: output_path.into(),
            width,
            height,
            fps: H3_FPS,
            keyframe_interval: None,
            crf: 18,
            preset: "medium".into(),
            color_range: VideoColorRange::Full,
            audio: Some(Mp4AudioConfig::default()),
            metadata: BTreeMap::new(),
            ffmpeg_bin: None,
        }
    }

    /// Silent all-intra (`keyframe_interval = 1`) 24 fps BT.709 MP4 config for `orbit` (`orb360`).
    pub fn orbit_silent(output_path: impl Into<PathBuf>, width: u32, height: u32) -> Self {
        Self {
            keyframe_interval: Some(1),
            audio: None,
            ..Self::new(output_path, width, height)
        }
    }

    /// Attach a custom JSON metadata tag stored in the MP4 container (`comment` by default or
    /// any custom key via `use_metadata_tags`).
    pub fn with_metadata_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    pub fn with_keyframe_interval(mut self, gop: u32) -> Self {
        self.keyframe_interval = Some(gop);
        self
    }

    pub fn with_silent(mut self) -> Self {
        self.audio = None;
        self
    }

    pub fn with_preset(mut self, preset: impl Into<String>) -> Self {
        self.preset = preset.into();
        self
    }

    fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 || !self.width.is_multiple_of(2) || !self.height.is_multiple_of(2) {
            return Err(MinimaxH3Error::Config(format!(
                "MP4 video dimensions ({}x{}) must be positive even integers for yuv420p H.264",
                self.width, self.height
            )));
        }
        if self.fps == 0 {
            return Err(MinimaxH3Error::Config("MP4 fps must be positive".into()));
        }
        if let Some(0) = self.keyframe_interval {
            return Err(MinimaxH3Error::Config(
                "MP4 keyframe_interval must be >= 1".into(),
            ));
        }
        if let Some(ref a) = self.audio
            && (a.sample_rate == 0 || a.channels == 0)
        {
            return Err(MinimaxH3Error::Config(
                "MP4 audio sample_rate and channels must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Summary returned by [`Mp4StreamWriter::finish`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mp4WriteSummary {
    pub output_path: PathBuf,
    pub frames_written: usize,
    pub audio_samples_written: usize,
    pub has_audio: bool,
}

/// Streaming BT.709 H.264/AAC MP4 writer accepting incremental RGB8 chunks (e.g. 8 frames at a
/// time) so full-clip decoded frames never accumulate in RAM.
pub struct Mp4StreamWriter {
    config: Mp4StreamWriterConfig,
    ffmpeg_bin: PathBuf,
    frame_bytes: usize,
    frames_written: usize,
    audio_samples_written: usize,
    video_child: Option<Child>,
    video_stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
    tmp_video_path: Option<PathBuf>,
    tmp_audio_path: Option<PathBuf>,
    audio_spool: Option<BufWriter<File>>,
    finished: bool,
}

impl Mp4StreamWriter {
    /// Start a streaming MP4 encode session.
    pub fn start(config: Mp4StreamWriterConfig) -> Result<Self> {
        config.validate()?;
        validate_local_path_no_nul(&config.output_path)?;
        let ffmpeg_bin = config
            .ffmpeg_bin
            .clone()
            .unwrap_or_else(|| PathBuf::from("ffmpeg"));
        let frame_bytes = (config.width as usize)
            .checked_mul(config.height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| MinimaxH3Error::Geometry("RGB8 frame byte size overflow".into()))?;

        let parent = config
            .output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;

        let has_audio = config.audio.is_some();
        let mut tmp_video_guard: Option<TempFileGuard> = None;
        let mut tmp_audio_guard: Option<TempFileGuard> = None;
        let (video_target, tmp_video_path, tmp_audio_path, audio_spool) = if has_audio {
            let v_tmp = unique_temp_path(parent, "vid", "mp4");
            let a_tmp = unique_temp_path(parent, "aud", "f32le");
            tmp_video_guard = Some(TempFileGuard::new(v_tmp.clone()));
            tmp_audio_guard = Some(TempFileGuard::new(a_tmp.clone()));
            let a_file = BufWriter::new(File::create(&a_tmp)?);
            (v_tmp.clone(), Some(v_tmp), Some(a_tmp), Some(a_file))
        } else {
            (config.output_path.clone(), None, None, None)
        };

        let target_arg = ffmpeg_file_arg(&video_target)?;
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
        .args(["-r", &config.fps.to_string(), "-i", "pipe:0", "-an"]);

        // BT.709 color conversion + explicit container/VUI color signaling.
        let (vf_range, range_flag) = match config.color_range {
            VideoColorRange::Full => ("full", "pc"),
            VideoColorRange::Limited => ("limited", "tv"),
        };
        cmd.args([
            "-vf",
            &format!(
                "scale=in_range=full:out_range={vf_range}:in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p"
            ),
            "-c:v",
            "libx264",
            "-preset",
            &config.preset,
            "-crf",
            &config.crf.to_string(),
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

        if !has_audio {
            cmd.args(["-movflags", "+faststart+use_metadata_tags"]);
            for (k, v) in &config.metadata {
                cmd.args(["-metadata", &format!("{k}={v}")]);
            }
        } else {
            cmd.args(["-movflags", "+faststart"]);
        }

        cmd.arg(&target_arg)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            MinimaxH3Error::Runtime(format!(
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
                return Err(MinimaxH3Error::Runtime(
                    "ffmpeg stdin pipe unavailable".into(),
                ));
            }
        };

        // Transfer temp-file cleanup ownership to `Self::drop`.
        if let Some(ref mut g) = tmp_video_guard {
            g.disarm();
        }
        if let Some(ref mut g) = tmp_audio_guard {
            g.disarm();
        }

        Ok(Self {
            config,
            ffmpeg_bin,
            frame_bytes,
            frames_written: 0,
            audio_samples_written: 0,
            video_child: Some(child),
            video_stdin: Some(BufWriter::with_capacity(
                frame_bytes.min(4 * 1024 * 1024),
                stdin,
            )),
            stderr_thread,
            tmp_video_path,
            tmp_audio_path,
            audio_spool,
            finished: false,
        })
    }

    /// Stream an incremental RGB8 frame chunk (`frame_count` frames, e.g. 8 frames from the tiled
    /// video VAE decoder) directly into `ffmpeg` without buffering the whole clip in RAM.
    pub fn push_rgb8_chunk(&mut self, rgb8: &[u8], frame_count: usize) -> Result<()> {
        if self.finished {
            return Err(MinimaxH3Error::Runtime(
                "Mp4StreamWriter already finished".into(),
            ));
        }
        let expected = self
            .frame_bytes
            .checked_mul(frame_count)
            .ok_or_else(|| MinimaxH3Error::Geometry("RGB8 chunk byte size overflow".into()))?;
        if rgb8.len() != expected {
            return Err(MinimaxH3Error::Geometry(format!(
                "RGB8 chunk byte len {} != {frame_count} frames * {} B = {expected}",
                rgb8.len(),
                self.frame_bytes
            )));
        }
        if frame_count == 0 {
            return Ok(());
        }
        let stdin = self
            .video_stdin
            .as_mut()
            .ok_or_else(|| MinimaxH3Error::Runtime("ffmpeg stdin closed".into()))?;
        stdin.write_all(rgb8)?;
        self.frames_written += frame_count;
        Ok(())
    }

    /// Append a chunk of planar stereo F32 PCM (`[left, right]` in `[-1.0, 1.0]`) to the audio
    /// track spool (refused loudly if writer was configured in silent mode or non-stereo channels).
    pub fn push_audio_stereo_f32(&mut self, left: &[f32], right: &[f32]) -> Result<()> {
        if self.finished {
            return Err(MinimaxH3Error::Runtime(
                "Mp4StreamWriter already finished".into(),
            ));
        }
        let Some(ref audio_cfg) = self.config.audio else {
            return Err(MinimaxH3Error::Config(
                "cannot push audio to a silent Mp4StreamWriter (audio=None)".into(),
            ));
        };
        if audio_cfg.channels != H3_AUDIO_CHANNELS as u16 {
            return Err(MinimaxH3Error::Config(format!(
                "push_audio_stereo_f32 requires audio.channels == 2 (got {})",
                audio_cfg.channels
            )));
        }
        let Some(ref mut spool) = self.audio_spool else {
            return Err(MinimaxH3Error::Runtime(
                "audio spool closed before finish".into(),
            ));
        };
        if left.len() != right.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "stereo audio channel lengths differ: left={} right={}",
                left.len(),
                right.len()
            )));
        }
        let mut interleaved = Vec::with_capacity(left.len() * 8);
        for (&l, &r) in left.iter().zip(right.iter()) {
            interleaved.extend_from_slice(&l.clamp(-1.0, 1.0).to_le_bytes());
            interleaved.extend_from_slice(&r.clamp(-1.0, 1.0).to_le_bytes());
        }
        spool.write_all(&interleaved)?;
        self.audio_samples_written += left.len();
        Ok(())
    }

    /// Finalize the MP4 container (closing video stdin, muxing AAC `fltp` audio via `-c:v copy`
    /// when audio is configured, attaching container metadata, and cleaning temporary files).
    pub fn finish(mut self) -> Result<Mp4WriteSummary> {
        self.finished = true;
        if let Some(mut stdin) = self.video_stdin.take() {
            if let Err(err) = stdin.flush()
                && err.kind() != ErrorKind::BrokenPipe
            {
                return Err(err.into());
            }
            drop(stdin);
        }
        if let Some(mut child) = self.video_child.take() {
            let status = child.wait()?;
            let stderr_bytes = self
                .stderr_thread
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            if !status.success() {
                let stderr = String::from_utf8_lossy(&stderr_bytes);
                return Err(MinimaxH3Error::Runtime(format!(
                    "ffmpeg video encode failed ({status}): {}",
                    stderr.trim()
                )));
            }
        }
        if let Some(mut spool) = self.audio_spool.take() {
            spool.flush()?;
            drop(spool);
        }

        if let (Some(audio_cfg), Some(v_tmp), Some(a_tmp)) = (
            self.config.audio.as_ref(),
            self.tmp_video_path.as_ref(),
            self.tmp_audio_path.as_ref(),
        ) {
            let layout = if audio_cfg.channels == 1 {
                "mono"
            } else {
                "stereo"
            };
            let v_arg = ffmpeg_file_arg(v_tmp)?;
            let a_arg = ffmpeg_file_arg(a_tmp)?;
            let out_arg = ffmpeg_file_arg(&self.config.output_path)?;
            let mut mux = Command::new(&self.ffmpeg_bin);
            mux.args([
                "-y",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
            ])
            .arg(&v_arg)
            .args([
                "-f",
                "f32le",
                "-ar",
                &audio_cfg.sample_rate.to_string(),
                "-ac",
                &audio_cfg.channels.to_string(),
                "-i",
            ])
            .arg(&a_arg)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                &format!("{}k", audio_cfg.bitrate_kbps),
                "-af",
                &format!(
                    "aformat=sample_fmts=fltp:sample_rates={}:channel_layouts={layout}",
                    audio_cfg.sample_rate
                ),
                "-movflags",
                "+faststart+use_metadata_tags",
            ]);
            for (k, v) in &self.config.metadata {
                mux.args(["-metadata", &format!("{k}={v}")]);
            }
            mux.arg(&out_arg)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());

            let out = mux.output()?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(MinimaxH3Error::Runtime(format!(
                    "ffmpeg A/V mux failed ({}): {}",
                    out.status,
                    stderr.trim()
                )));
            }
        }

        self.cleanup_temps();
        Ok(Mp4WriteSummary {
            output_path: self.config.output_path.clone(),
            frames_written: self.frames_written,
            audio_samples_written: self.audio_samples_written,
            has_audio: self.config.audio.is_some(),
        })
    }

    fn cleanup_temps(&mut self) {
        if let Some(p) = self.tmp_video_path.take() {
            let _ = fs::remove_file(p);
        }
        if let Some(p) = self.tmp_audio_path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

impl Drop for Mp4StreamWriter {
    fn drop(&mut self) {
        drop(self.video_stdin.take());
        if let Some(mut child) = self.video_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
        drop(self.audio_spool.take());
        self.cleanup_temps();
    }
}

// ============================================================================
// Packet-Copy `retake` Splicer (`splice_retake_mp4`)
// ============================================================================

/// Splice `replacement_mp4` into `source_mp4` over frame range `[start_frame, end_frame)` at
/// `fps`, stream-copying outside packets (`[0, start_frame)` and `[end_frame, EOF)`) untouched
/// via `-c copy` with continuous PTS.
///
/// **Keyframe-alignment note:** Because `-c copy` cuts on coded packets without re-encoding,
/// exact frame-accurate splicing requires `start_frame` and `end_frame` to fall on H.264 IDR
/// keyframes (e.g. `keyframe_interval = 1` or GOP-aligned boundaries). Non-keyframe cuts snap
/// to the nearest packet boundary as handled by `ffmpeg -c copy`; callers needing frame-accurate
/// edits on arbitrary long-GOP sources should re-encode the boundary GOPs around the splice.
pub fn splice_retake_mp4(
    source_mp4: &Path,
    replacement_mp4: &Path,
    output_mp4: &Path,
    start_frame: u32,
    end_frame: u32,
    fps: u32,
) -> Result<()> {
    if fps == 0 {
        return Err(MinimaxH3Error::Config(
            "splice_retake_mp4 fps must be positive".into(),
        ));
    }
    if end_frame <= start_frame {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_retake_mp4 requires end_frame ({end_frame}) > start_frame ({start_frame})"
        )));
    }
    validate_local_path_no_nul(source_mp4)?;
    validate_local_path_no_nul(replacement_mp4)?;
    validate_local_path_no_nul(output_mp4)?;

    let out_key = comparable_path_key(output_mp4)?;
    if out_key == comparable_path_key(source_mp4)?
        || out_key == comparable_path_key(replacement_mp4)?
    {
        return Err(MinimaxH3Error::Config(format!(
            "splice_retake_mp4 output_mp4 ({}) must not alias source_mp4 or replacement_mp4",
            output_mp4.display()
        )));
    }

    let src_probe = Mp4Reader::probe(source_mp4)?;
    let _rep_probe = Mp4Reader::probe(replacement_mp4)?;

    let parent = output_mp4
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let mut guards: Vec<TempFileGuard> = Vec::new();
    let mut parts: Vec<PathBuf> = Vec::new();

    let src_arg = ffmpeg_file_arg(source_mp4)?;

    if start_frame > 0 {
        let prefix_path = unique_temp_path(parent, "retake_pre", "mp4");
        guards.push(TempFileGuard::new(prefix_path.clone()));
        let prefix_arg = ffmpeg_file_arg(&prefix_path)?;
        let start_ts = OsString::from(format!("{:.9}", f64::from(start_frame) / f64::from(fps)));
        run_ffmpeg_checked(&[
            OsStr::new("-y"),
            OsStr::new("-loglevel"),
            OsStr::new("error"),
            OsStr::new("-protocol_whitelist"),
            OsStr::new("file"),
            OsStr::new("-i"),
            src_arg.as_os_str(),
            OsStr::new("-t"),
            start_ts.as_os_str(),
            OsStr::new("-c"),
            OsStr::new("copy"),
            OsStr::new("-avoid_negative_ts"),
            OsStr::new("make_zero"),
            prefix_arg.as_os_str(),
        ])?;
        parts.push(prefix_path);
    }

    parts.push(fs::canonicalize(replacement_mp4)?);

    let total_frames = src_probe.frame_count.unwrap_or(0) as u32;
    if total_frames == 0 || end_frame < total_frames {
        let suffix_path = unique_temp_path(parent, "retake_suf", "mp4");
        guards.push(TempFileGuard::new(suffix_path.clone()));
        let suffix_arg = ffmpeg_file_arg(&suffix_path)?;
        let end_ts = OsString::from(format!("{:.9}", f64::from(end_frame) / f64::from(fps)));
        run_ffmpeg_checked(&[
            OsStr::new("-y"),
            OsStr::new("-loglevel"),
            OsStr::new("error"),
            OsStr::new("-protocol_whitelist"),
            OsStr::new("file"),
            OsStr::new("-ss"),
            end_ts.as_os_str(),
            OsStr::new("-i"),
            src_arg.as_os_str(),
            OsStr::new("-c"),
            OsStr::new("copy"),
            OsStr::new("-avoid_negative_ts"),
            OsStr::new("make_zero"),
            suffix_arg.as_os_str(),
        ])?;
        if fs::metadata(&suffix_path).is_ok_and(|m| m.len() > 0) {
            parts.push(suffix_path);
        }
    }

    let list_path = unique_temp_path(parent, "retake_concat", "txt");
    guards.push(TempFileGuard::new(list_path.clone()));
    {
        let mut f = File::create(&list_path)?;
        for p in &parts {
            let line = format_concat_entry(p)?;
            f.write_all(line.as_bytes())?;
        }
    }

    let list_arg = ffmpeg_file_arg(&list_path)?;
    let out_arg = ffmpeg_file_arg(output_mp4)?;
    run_ffmpeg_checked(&[
        OsStr::new("-y"),
        OsStr::new("-loglevel"),
        OsStr::new("error"),
        OsStr::new("-protocol_whitelist"),
        OsStr::new("file"),
        OsStr::new("-f"),
        OsStr::new("concat"),
        OsStr::new("-safe"),
        OsStr::new("0"),
        OsStr::new("-i"),
        list_arg.as_os_str(),
        OsStr::new("-c"),
        OsStr::new("copy"),
        OsStr::new("-movflags"),
        OsStr::new("+faststart"),
        out_arg.as_os_str(),
    ])?;

    drop(guards);
    Ok(())
}

fn run_ffmpeg_checked(args: &[&OsStr]) -> Result<()> {
    let out = Command::new("ffmpeg")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| MinimaxH3Error::Runtime(format!("failed to invoke ffmpeg: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(MinimaxH3Error::Runtime(format!(
            "ffmpeg failed ({}): {}",
            out.status,
            stderr.trim()
        )));
    }
    Ok(())
}

// ============================================================================
// `Mp4Reader` Probe & Frame/Audio Decode Helper
// ============================================================================

/// Probed MP4 container & stream metadata returned by [`Mp4Reader::probe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mp4Probe {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: Option<u64>,
    pub duration_secs: Option<f64>,
    pub has_audio: bool,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u16>,
    pub color_space: Option<String>,
    pub color_range: Option<String>,
    pub metadata: BTreeMap<String, String>,
}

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
}

/// Decoded RGB8 video frames returned by [`Mp4Reader::read_video_frames_rgb8`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVideoRgb8 {
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    /// Packed `frame_count * height * width * 3` RGB8 bytes.
    pub data: Vec<u8>,
}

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

/// Decoded 32 kHz planar stereo F32 PCM returned by [`Mp4Reader::read_audio_stereo_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudioStereoF32 {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

/// Helper for probing MP4 files and decoding RGB8 video frames / 32 kHz stereo F32 audio
/// (used by `Ref2VA`, plate `guide_rows`, continuations, and `retake`).
pub struct Mp4Reader;

impl Mp4Reader {
    /// Probe `(width, height, fps, frame_count, has_audio, metadata)` via `ffprobe`.
    pub fn probe(path: &Path) -> Result<Mp4Probe> {
        let file_arg = ffmpeg_file_arg(path)?;
        let out = Command::new("ffprobe")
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
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| MinimaxH3Error::Runtime(format!("failed to invoke ffprobe: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(MinimaxH3Error::Runtime(format!(
                "ffprobe failed on {} ({}): {}",
                path.display(),
                out.status,
                stderr.trim()
            )));
        }

        let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        let streams = json["streams"]
            .as_array()
            .ok_or_else(|| MinimaxH3Error::Runtime("ffprobe output missing streams array".into()))?;

        let video = streams
            .iter()
            .find(|s| s["codec_type"].as_str() == Some("video"))
            .ok_or_else(|| {
                MinimaxH3Error::Runtime(format!("{} contains no video stream", path.display()))
            })?;
        let audio = streams
            .iter()
            .find(|s| s["codec_type"].as_str() == Some("audio"));

        let width = video["width"]
            .as_u64()
            .ok_or_else(|| MinimaxH3Error::Runtime("video stream missing width".into()))?
            as u32;
        let height = video["height"]
            .as_u64()
            .ok_or_else(|| MinimaxH3Error::Runtime("video stream missing height".into()))?
            as u32;

        let rate_str = video["avg_frame_rate"]
            .as_str()
            .filter(|&r| r != "0/0")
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

        let audio_sample_rate = audio
            .and_then(|a| a["sample_rate"].as_str())
            .and_then(|s| s.parse::<u32>().ok());
        let audio_channels = audio
            .and_then(|a| a["channels"].as_u64())
            .map(|c| c as u16);

        Ok(Mp4Probe {
            width,
            height,
            fps_num,
            fps_den,
            frame_count,
            duration_secs,
            has_audio: audio.is_some(),
            audio_sample_rate,
            audio_channels,
            color_space: video["color_space"].as_str().map(str::to_owned),
            color_range: video["color_range"].as_str().map(str::to_owned),
            metadata,
        })
    }

    /// Decode RGB8 video frames starting at `start_frame` (up to `max_frames` if `Some`).
    pub fn read_video_frames_rgb8(
        path: &Path,
        start_frame: usize,
        max_frames: Option<usize>,
    ) -> Result<DecodedVideoRgb8> {
        let probe = Self::probe(path)?;
        if max_frames == Some(0) {
            return Ok(DecodedVideoRgb8 {
                width: probe.width,
                height: probe.height,
                frame_count: 0,
                data: Vec::new(),
            });
        }
        let frame_bytes = (probe.width as usize)
            .checked_mul(probe.height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| MinimaxH3Error::Geometry("decoded RGB8 frame size overflow".into()))?;
        let file_arg = ffmpeg_file_arg(path)?;
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(&file_arg);
        if start_frame > 0 {
            let end_expr = match max_frames {
                Some(n) => {
                    let end_incl = start_frame
                        .checked_add(n)
                        .and_then(|v| v.checked_sub(1))
                        .ok_or_else(|| {
                            MinimaxH3Error::Geometry(format!(
                                "start_frame ({start_frame}) + max_frames ({n}) overflow"
                            ))
                        })?;
                    format!("between(n\\,{start_frame}\\,{end_incl})")
                }
                None => format!("gte(n\\,{start_frame})"),
            };
            cmd.args(["-vf", &format!("select='{end_expr}'"), "-vsync", "0"]);
        } else if let Some(n) = max_frames {
            cmd.args(["-frames:v", &n.to_string()]);
        }
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let out = cmd
            .output()
            .map_err(|e| MinimaxH3Error::Runtime(format!("failed to invoke ffmpeg decode: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(MinimaxH3Error::Runtime(format!(
                "ffmpeg video decode failed ({}): {}",
                out.status,
                stderr.trim()
            )));
        }
        let data = out.stdout;
        if frame_bytes == 0 || !data.len().is_multiple_of(frame_bytes) {
            return Err(MinimaxH3Error::Runtime(format!(
                "decoded RGB8 byte len {} is not a multiple of frame_bytes {frame_bytes}",
                data.len()
            )));
        }
        let frame_count = data.len() / frame_bytes;
        Ok(DecodedVideoRgb8 {
            width: probe.width,
            height: probe.height,
            frame_count,
            data,
        })
    }

    /// Decode the audio track as 32 kHz planar stereo F32 PCM (returns empty vectors if the file
    /// has no audio track).
    pub fn read_audio_stereo_f32(
        path: &Path,
        start_secs: Option<f64>,
        duration_secs: Option<f64>,
    ) -> Result<DecodedAudioStereoF32> {
        let probe = Self::probe(path)?;
        if !probe.has_audio {
            return Ok(DecodedAudioStereoF32 {
                sample_rate: H3_AUDIO_SAMPLING_RATE,
                left: Vec::new(),
                right: Vec::new(),
            });
        }
        let file_arg = ffmpeg_file_arg(path)?;
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-loglevel", "error", "-protocol_whitelist", "file,pipe"]);
        if let Some(ss) = start_secs {
            cmd.args(["-ss", &format!("{ss:.9}")]);
        }
        cmd.arg("-i").arg(&file_arg);
        if let Some(dur) = duration_secs {
            cmd.args(["-t", &format!("{dur:.9}")]);
        }
        cmd.args([
            "-vn",
            "-ar",
            &H3_AUDIO_SAMPLING_RATE.to_string(),
            "-ac",
            &H3_AUDIO_CHANNELS.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let out = cmd.output().map_err(|e| {
            MinimaxH3Error::Runtime(format!("failed to invoke ffmpeg audio decode: {e}"))
        })?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(MinimaxH3Error::Runtime(format!(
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
            sample_rate: H3_AUDIO_SAMPLING_RATE,
            left,
            right,
        })
    }
}

fn parse_rate_pair(raw: &str) -> (u32, u32) {
    if let Some((a, b)) = raw.split_once('/') {
        let num = a.trim().parse::<u32>().unwrap_or(H3_FPS);
        let den = b.trim().parse::<u32>().unwrap_or(1).max(1);
        (num, den)
    } else {
        (raw.trim().parse::<u32>().unwrap_or(H3_FPS), 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_av_clock_zero_drift_over_10_chained_continuations() {
        let mut clock = AvClock::new();
        let carry_39 = CarrySpec::new(39, true).unwrap();
        let carry_22 = CarrySpec::new(22, true).unwrap();
        let third = Rational::new(1, 3).unwrap();
        let neg_third = Rational::new(-1, 3).unwrap();

        // Chain 10 segments with varying durations (5 s .. 12 s) and carries (22 & 39 frames).
        let segment_new_frames = [124u32, 120, 144, 168, 192, 120, 216, 144, 120, 144];
        for (i, &nf) in segment_new_frames.iter().enumerate() {
            let carried = if i == 0 {
                CarrySpec::NONE
            } else if i % 2 == 0 {
                carry_22
            } else {
                carry_39
            };
            let successor = if i + 1 == segment_new_frames.len() {
                CarrySpec::NONE
            } else if (i + 1) % 2 == 0 {
                carry_22
            } else {
                carry_39
            };
            let plan = AvSegmentPlan::new(nf, carried, successor, CarrySpec::NONE, 0)
                .unwrap_or_else(|e| panic!("segment {i} plan failed: {e}"));
            let slice = clock
                .step_segment(plan)
                .unwrap_or_else(|e| panic!("segment {i} step failed: {e}"));

            assert!(
                slice.exit_offset >= neg_third && slice.exit_offset <= third,
                "segment {i}: exit_offset {} out of [-1/3, +1/3]",
                slice.exit_offset
            );
            assert_eq!(3 % slice.exit_offset.den(), 0);
            // Total exact rational drift telescopes identically to exit_offset (<= ±1/3 tick)!
            let drift_ticks = clock.drift_ticks().unwrap();
            assert_eq!(drift_ticks, slice.exit_offset);
            assert!(
                drift_ticks >= neg_third && drift_ticks <= third,
                "segment {i}: cumulative drift_ticks {drift_ticks} exceeded ±1/3 tick"
            );
            assert!(
                clock.drift_seconds().abs() <= (1.0 / 120.0) + 1e-4,
                "segment {i}: cumulative drift {} s > 8.33 ms",
                clock.drift_seconds()
            );
        }
        // Final segment has successor=NONE -> exact rational drift is ZERO!
        assert_eq!(clock.drift_ticks().unwrap(), Rational::ZERO);
        assert!(
            clock.drift_seconds().abs() < 1e-4,
            "final chain drift {} s should be ~0",
            clock.drift_seconds()
        );
    }

    #[test]
    fn video_4_frame_linear_crossfade_and_audio_40ms_equal_power_crossfade() {
        // 4-frame linear video crossfade: weights 0.2, 0.4, 0.6, 0.8.
        let (w, h) = (4u32, 4u32);
        let len = (w * h * 3) as usize;
        let black = vec![0u8; len];
        let white = vec![250u8; len];
        let from = [
            black.as_slice(),
            black.as_slice(),
            black.as_slice(),
            black.as_slice(),
        ];
        let to = [
            white.as_slice(),
            white.as_slice(),
            white.as_slice(),
            white.as_slice(),
        ];
        let mixed = crossfade_video_frames_rgb8(&from, &to, w, h).unwrap();
        assert_eq!(mixed.len(), CROSSFADE_VIDEO_FRAMES);
        let expected_vals = [50u8, 100, 150, 200];
        for (k, &exp) in expected_vals.iter().enumerate() {
            assert!(mixed[k].iter().all(|&p| p == exp), "frame {k} expected {exp}");
        }

        // 40 ms (1,280 samples @ 32 kHz) equal-power cosine/sine crossfade energy conservation:
        // For two uncorrelated unit-variance signals (or orthogonal sines),
        // E[out^2] = cos^2(theta)*E[a^2] + sin^2(theta)*E[b^2] == const!
        let n = CROSSFADE_AUDIO_SAMPLES_32K;
        assert_eq!(n, 1280);
        // Verify exact weight energy cos^2 + sin^2 == 1.0 using orthogonal channels:
        // from = [1, 0], to = [0, 1] -> at every sample out_l^2 + out_r^2 == cos^2 + sin^2 == 1.0!
        let ones = vec![1.0f32; n];
        let zeros = vec![0.0f32; n];
        let [out_l, out_r] = crossfade_audio_stereo_f32([&ones, &zeros], [&zeros, &ones]).unwrap();
        for i in 0..n {
            let energy = out_l[i] * out_l[i] + out_r[i] * out_r[i];
            assert!(
                (energy - 1.0).abs() < 1e-5,
                "sample {i}: equal-power energy {energy} != 1.0"
            );
        }
        // Monotonic fade-out on left, monotonic fade-in on right.
        assert!(out_l[0] > 0.99 && out_l[n - 1] < 0.01);
        assert!(out_r[0] < 0.01 && out_r[n - 1] > 0.99);

        // Verify splice total length.
        let a_l = vec![0.25f32; 2000];
        let a_r = vec![0.25f32; 2000];
        let b_l = vec![0.75f32; 2000];
        let b_r = vec![0.75f32; 2000];
        let [sl, sr] =
            splice_audio_crossfade_stereo_f32([&a_l, &a_r], [&b_l, &b_r], n).unwrap();
        assert_eq!(sl.len(), 2000 + 2000 - n);
        assert_eq!(sr.len(), 2000 + 2000 - n);
    }

    #[test]
    fn shot_cut_detector_distinguishes_steady_flash_and_abrupt_cut() {
        let (w, h) = (64u32, 64u32);
        let n_bytes = (w * h * 3) as usize;
        let scene_a: Vec<u8> = (0..n_bytes)
            .map(|i| match i % 3 {
                0 => 20,
                1 => 40,
                _ => 210,
            })
            .collect();
        let scene_b: Vec<u8> = (0..n_bytes)
            .map(|i| match i % 3 {
                0 => 235,
                1 => 190,
                _ => 15,
            })
            .collect();
        let flash = vec![255u8; n_bytes];

        // 1. Steady scene -> zero cuts.
        let steady: Vec<&[u8]> = vec![scene_a.as_slice(); 20];
        assert!(detect_shot_cuts(&steady, w, h).unwrap().is_empty());

        // 2. Single-frame flash -> suppressed by 4-frame flash guard.
        let mut with_flash: Vec<&[u8]> = vec![scene_a.as_slice(); 20];
        with_flash[10] = flash.as_slice();
        assert!(detect_shot_cuts(&with_flash, w, h).unwrap().is_empty());

        // 3. Abrupt scene cut at frame 12 -> detected at exact frame 12!
        let mut with_cut: Vec<&[u8]> = Vec::with_capacity(24);
        for i in 0..24 {
            with_cut.push(if i < 12 {
                scene_a.as_slice()
            } else {
                scene_b.as_slice()
            });
        }
        let cuts = detect_shot_cuts(&with_cut, w, h).unwrap();
        assert_eq!(cuts, vec![12]);
        assert_eq!(find_shot_cut_near(&with_cut, w, h, 15, 17).unwrap(), Some(12));
        assert_eq!(find_shot_cut_near(&with_cut, w, h, 2, 3).unwrap(), None);
    }

    #[test]
    fn live_ffmpeg_roundtrip_av_orbit_and_retake_splice() {
        if !ffmpeg_available() || !ffprobe_available() {
            eprintln!("skipping live ffmpeg round-trip test: ffmpeg/ffprobe not on PATH");
            return;
        }
        let tmp_dir = std::env::temp_dir().join(format!(
            "cozy_h3_mux_test_{}_{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&tmp_dir).unwrap();

        let (w, h) = (64u32, 64u32);
        let frame_bytes = (w * h * 3) as usize;
        let total_frames = 24usize; // 1.0 s @ 24 fps

        // 1. Streaming BT.709 H.264 + 32 kHz stereo AAC MP4 in 8-frame chunks + custom JSON metadata.
        let av_path = tmp_dir.join("clip_av.mp4");
        let meta_json = r#"{"model":"minimax-h3","track":"d"}"#;
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&av_path, w, h)
                .with_preset("ultrafast")
                .with_metadata_tag("comment", meta_json),
        )
        .expect("start av writer");

        for chunk_idx in 0..3 {
            let mut chunk = Vec::with_capacity(8 * frame_bytes);
            for f in 0..8 {
                let val = ((chunk_idx * 8 + f) * 10).min(255) as u8;
                chunk.extend(std::iter::repeat_n(val, frame_bytes));
            }
            writer.push_rgb8_chunk(&chunk, 8).expect("push 8-frame chunk");
        }
        let n_audio = H3_AUDIO_SAMPLING_RATE as usize; // 1.0 s @ 32 kHz
        let left: Vec<f32> = (0..n_audio)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 32_000.0).sin())
            .collect();
        let right: Vec<f32> = (0..n_audio)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 660.0 * (i as f32) / 32_000.0).sin())
            .collect();
        writer
            .push_audio_stereo_f32(&left, &right)
            .expect("push stereo f32 audio");
        let summary = writer.finish().expect("finish av mp4");
        assert_eq!(summary.frames_written, total_frames);
        assert_eq!(summary.audio_samples_written, n_audio);
        assert!(summary.has_audio);

        // Probe & decode back via Mp4Reader.
        let probe = Mp4Reader::probe(&av_path).expect("probe av mp4");
        assert_eq!(probe.width, w);
        assert_eq!(probe.height, h);
        assert!((probe.fps() - 24.0).abs() < 0.01);
        assert_eq!(probe.frame_count, Some(total_frames as u64));
        assert!(probe.has_audio);
        assert_eq!(probe.audio_sample_rate, Some(H3_AUDIO_SAMPLING_RATE));
        assert_eq!(probe.audio_channels, Some(2));
        assert_eq!(probe.color_space.as_deref(), Some("bt709"));
        assert_eq!(probe.color_range.as_deref(), Some("pc"));
        assert_eq!(
            probe.metadata.get("comment").map(String::as_str),
            Some(meta_json)
        );

        let decoded_vid = Mp4Reader::read_video_frames_rgb8(&av_path, 0, Some(8)).unwrap();
        assert_eq!(decoded_vid.frame_count, 8);
        assert_eq!(decoded_vid.frame(0).unwrap().len(), frame_bytes);

        let decoded_aud = Mp4Reader::read_audio_stereo_f32(&av_path, None, None).unwrap();
        assert_eq!(decoded_aud.sample_rate, H3_AUDIO_SAMPLING_RATE);
        assert!(
            decoded_aud.left.len() >= n_audio - 2048,
            "decoded audio samples {} too short",
            decoded_aud.left.len()
        );
        assert_eq!(decoded_aud.left.len(), decoded_aud.right.len());

        // 2. Silent GOP=1 `orbit` mode (zero audio track, all-intra).
        let orbit_path = tmp_dir.join("orbit_silent.mp4");
        let mut orbit_writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::orbit_silent(&orbit_path, w, h).with_preset("ultrafast"),
        )
        .expect("start orbit writer");
        let chunk = vec![128u8; 8 * frame_bytes];
        orbit_writer.push_rgb8_chunk(&chunk, 8).unwrap();
        // Silent writer must refuse audio loudly.
        assert!(orbit_writer.push_audio_stereo_f32(&[0.0; 16], &[0.0; 16]).is_err());
        let orbit_sum = orbit_writer.finish().expect("finish orbit mp4");
        assert!(!orbit_sum.has_audio);
        assert_eq!(orbit_sum.frames_written, 8);

        let orbit_probe = Mp4Reader::probe(&orbit_path).expect("probe orbit mp4");
        assert!(!orbit_probe.has_audio);
        assert_eq!(orbit_probe.frame_count, Some(8));

        // 3. Packet-copy retake splicer test on GOP=1 silent clip (replace frames [2, 6)).
        let rep_path = tmp_dir.join("retake_rep.mp4");
        let mut rep_writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::orbit_silent(&rep_path, w, h).with_preset("ultrafast"),
        )
        .unwrap();
        rep_writer
            .push_rgb8_chunk(&vec![220u8; 4 * frame_bytes], 4)
            .unwrap();
        rep_writer.finish().unwrap();

        let spliced_path = tmp_dir.join("spliced.mp4");
        splice_retake_mp4(&orbit_path, &rep_path, &spliced_path, 2, 6, H3_FPS)
            .expect("splice_retake_mp4");
        let spliced_probe = Mp4Reader::probe(&spliced_path).expect("probe spliced mp4");
        assert_eq!(spliced_probe.width, w);
        assert_eq!(spliced_probe.height, h);
        assert!(spliced_probe.frame_count.unwrap_or(0) >= 6);

        // 4. `max_frames == Some(0)` short-circuits cleanly without invoking ffmpeg.
        let zero_vid = Mp4Reader::read_video_frames_rgb8(&orbit_path, 0, Some(0)).unwrap();
        assert_eq!(zero_vid.frame_count, 0);
        assert_eq!((zero_vid.width, zero_vid.height), (w, h));
        assert!(zero_vid.data.is_empty());

        // 5. Output aliasing source or replacement is refused loudly.
        assert!(splice_retake_mp4(&orbit_path, &rep_path, &orbit_path, 2, 6, H3_FPS).is_err());
        assert!(splice_retake_mp4(&orbit_path, &rep_path, &rep_path, 2, 6, H3_FPS).is_err());

        // 6. Leading-dash & colon/protocol-like filenames round-trip safely via `file:` + whitelist.
        let weird_path = tmp_dir.join("-http:weird_clip.mp4");
        let mut weird_writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::orbit_silent(&weird_path, w, h).with_preset("ultrafast"),
        )
        .expect("start weird-filename writer");
        weird_writer.push_rgb8_chunk(&chunk, 8).unwrap();
        weird_writer.finish().expect("finish weird-filename mp4");
        let weird_probe = Mp4Reader::probe(&weird_path).expect("probe weird-filename mp4");
        assert_eq!(weird_probe.frame_count, Some(8));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mux_guards_reject_newline_injection_invalid_carry_and_extreme_aspect() {
        // 1. Concat entry rejects newline, CR, and NUL injection.
        let tmp_dir = std::env::temp_dir().join(format!(
            "cozy_h3_guard_test_{}_{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&tmp_dir).unwrap();
        let bad_nl = tmp_dir.join("evil\nfile 'other.mp4'");
        if File::create(&bad_nl).is_ok() {
            assert!(
                format_concat_entry(&bad_nl).is_err(),
                "newline in concat path must be refused"
            );
        }
        assert!(ffmpeg_file_arg(Path::new("bad\0path.mp4")).is_err());
        assert_eq!(
            ffmpeg_file_arg(Path::new("-leading.mp4")).unwrap(),
            OsString::from("file:-leading.mp4")
        );
        let _ = fs::remove_dir_all(&tmp_dir);

        // 2. Direct-struct `AvSegmentPlan` with invalid `CarrySpec` is rejected by `validate()`.
        let bad_plan = AvSegmentPlan {
            new_frames: 124,
            carried: CarrySpec {
                frames: 10,
                audio: false,
            },
            successor: CarrySpec::NONE,
            suffix: CarrySpec::NONE,
            tail: 0,
        };
        assert!(bad_plan.validate().is_err());

        // 3. Extreme >64:1 aspect ratio (`128x1`) produces finite zero cuts (no 0/0 NaN).
        let strip = vec![100u8; 128 * 3];
        let frames = [strip.as_slice(), strip.as_slice(), strip.as_slice()];
        assert!(detect_shot_cuts(&frames, 128, 1).unwrap().is_empty());

        // 4. `push_audio_stereo_f32` refuses non-stereo `Mp4AudioConfig` when started.
        if ffmpeg_available() {
            let mono_dir = std::env::temp_dir().join(format!(
                "cozy_h3_mono_guard_{}_{}",
                std::process::id(),
                TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&mono_dir).unwrap();
            let mut cfg =
                Mp4StreamWriterConfig::new(mono_dir.join("mono.mp4"), 16, 16).with_preset("ultrafast");
            cfg.audio = Some(Mp4AudioConfig {
                sample_rate: H3_AUDIO_SAMPLING_RATE,
                channels: 1,
                bitrate_kbps: 128,
            });
            let mut w = Mp4StreamWriter::start(cfg).unwrap();
            assert!(w.push_audio_stereo_f32(&[0.0; 8], &[0.0; 8]).is_err());
            drop(w);
            let _ = fs::remove_dir_all(&mono_dir);
        }
    }
}
