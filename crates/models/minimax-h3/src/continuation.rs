//! Zero-roundtrip MiniMax-H3 motion continuation (`AVContext` schema v3, safetensors codec,
//! `ContinuationPlan`, double-form `align_context_rows` + `unprotect_carried`) and range redo
//! (`RetakePlan` + shot-change detector).
//!
//! Matches `packages/minimax-h3/minimax_h3/{continuation,retake}.py` verbatim.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Add, Mul, Sub};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::ref2va::Ref2VaPackedPlan;
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_HOP_LENGTH, H3_AUDIO_LATENTS_PER_SECOND, H3_AUDIO_SAMPLING_RATE,
    H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_FPS, H3_FRAMES_PER_CHUNK,
    H3_LATENTS_PER_CHUNK, H3_MAX_FRAMES, H3_MIN_FRAMES, H3_VAE_SPATIAL_COMPRESSION,
    MinimaxH3Error, Result,
};

/// Safetensors schema identifier for MiniMax-H3 zero-roundtrip AV continuation contexts.
pub const CONTEXT_SCHEMA: &str = "cozy.minimax-h3.av-context/3";
/// Allowed carried picture windows (whole VAE cycles `17k + 5` -> `7, 12, 17` latents).
pub const CONTEXT_FRAMES: [u32; 3] = [22, 39, 56];
/// Allowed carried video latent frame counts corresponding to [`CONTEXT_FRAMES`].
pub const CONTEXT_LATENT_FRAMES: [usize; 3] = [7, 12, 17];
/// One second of carried audio = `24` frames = `40` ticks @ 40 Hz (`80` stereo rows).
pub const AUDIO_FRAMES: u32 = H3_FPS;
pub const AUDIO_TICKS: usize = H3_AUDIO_LATENTS_PER_SECOND as usize;
pub const AUDIO_TICKS_PER_S: u32 = H3_AUDIO_LATENTS_PER_SECOND;
/// Audio samples per 40 Hz latent tick at 32 kHz (`32_000 / 40 = 800`).
pub const SAMPLES_PER_TICK: u32 = H3_AUDIO_HOP_LENGTH;
/// Maximum serialized `AVContext` safetensors payload size (`16 MiB`).
pub const MAX_CONTEXT_BYTES: usize = 16 << 20;
/// Maximum safetensors JSON header length (`64 KiB`, matching `continuation.py::decode_context`).
pub const MAX_CONTEXT_HEADER_BYTES: usize = 65_536;
/// Maximum provenance string length (`16 KiB`).
pub const MAX_PROVENANCE_BYTES: usize = 16_384;
/// Maximum carried canvas area (`1344 * 768 * 5 / 4`).
pub const MAX_CONTEXT_PIXELS: u32 = H3_DEFAULT_WIDTH * H3_DEFAULT_HEIGHT * 5 / 4;
/// Video VAE latent channel count (`24`) and audio VAE latent channel count (`32`).
pub const VIDEO_LATENT_CHANNELS: usize = 24;
pub const AUDIO_LATENT_CHANNELS: usize = 32;

/// Retake constants (`retake.py`).
pub const RETAKE_PREFIX_FRAMES: u32 = 22;
pub const RETAKE_SUFFIX_FRAMES: u32 = 39;
pub const RETAKE_SNAP_FRAMES: u32 = H3_FRAMES_PER_CHUNK;
pub const RETAKE_TAIL_FRAMES: u32 = 4;
pub const RETAKE_FLASH_FRAMES: usize = 4;
const RETAKE_MOST_NEW: u32 = H3_MAX_FRAMES - RETAKE_PREFIX_FRAMES; // 340
const RETAKE_LEAST_NEW: u32 = H3_MIN_FRAMES - RETAKE_PREFIX_FRAMES; // 102

// Shot-change detector thresholds (`retake.py`).
const SHOT_PICTURE_MAD: f64 = 0.08;
const SHOT_COLOUR_TV: f64 = 0.10;
const SHOT_OUTLIER_MULT: f64 = 4.0;
const SHOT_THUMB_SIDE: usize = 64;

fn refuse_continuation(msg: impl Into<String>) -> MinimaxH3Error {
    MinimaxH3Error::InvalidRequest(msg.into())
}

// ============================================================================
// Exact Reduced Rational (`Fraction` equivalent for zero-drift A/V clocks)
// ============================================================================

/// Exact reduced rational number `num / den` (`den > 0`, `gcd(|num|, den) == 1`), matching
/// Python's `fractions.Fraction` for zero-drift 24 fps / 40 Hz (`5/3` ticks/frame) clock math.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl Rational {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    /// Exact audio ticks per video frame (`40 Hz / 24 fps = 5 / 3`).
    pub const TICKS_PER_FRAME: Self = Self { num: 5, den: 3 };

    /// Construct a reduced rational `num / den` (returns `InvalidRequest` if `den == 0`).
    pub fn new(num: i64, den: i64) -> Result<Self> {
        if den == 0 {
            return Err(refuse_continuation("rational denominator cannot be zero"));
        }
        let (n, d) = if den < 0 {
            (
                num.checked_neg()
                    .ok_or_else(|| refuse_continuation("rational numerator overflow"))?,
                den.checked_neg()
                    .ok_or_else(|| refuse_continuation("rational denominator overflow"))?,
            )
        } else {
            (num, den)
        };
        if n == 0 {
            return Ok(Self::ZERO);
        }
        let g = gcd_u128(u128::from(n.unsigned_abs()), u128::from(d.unsigned_abs())) as i64;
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
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }

    /// Exact integer ceiling `ceil(num / den)`.
    pub fn ceil_i64(self) -> i64 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den);
        if r == 0 { q } else { q + 1 }
    }

    /// Exact integer round-half-to-even (`round(Fraction)` in Python) with zero FP rounding error.
    pub fn round_ties_even_i64(self) -> i64 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den);
        let twice_r = i128::from(r) * 2;
        let den = i128::from(self.den);
        if twice_r < den {
            q
        } else if twice_r > den {
            q + 1
        } else if q % 2 == 0 {
            q
        } else {
            q + 1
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

impl Add for Rational {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let num = i128::from(self.num) * i128::from(rhs.den)
            + i128::from(rhs.num) * i128::from(self.den);
        if num == 0 {
            return Self::ZERO;
        }
        let den = i128::from(self.den) * i128::from(rhs.den);
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Self {
            num: (num / g) as i64,
            den: (den / g) as i64,
        }
    }
}

impl Sub for Rational {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + Self {
            num: -rhs.num,
            den: rhs.den,
        }
    }
}

impl Mul for Rational {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let num = i128::from(self.num) * i128::from(rhs.num);
        if num == 0 {
            return Self::ZERO;
        }
        let den = i128::from(self.den) * i128::from(rhs.den);
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Self {
            num: (num / g) as i64,
            den: (den / g) as i64,
        }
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
        if let Some((n_str, d_str)) = trimmed.split_once('/') {
            let n = n_str
                .trim()
                .parse::<i64>()
                .map_err(|_| refuse_continuation(format!("invalid rational numerator {s:?}")))?;
            let d = d_str
                .trim()
                .parse::<i64>()
                .map_err(|_| refuse_continuation(format!("invalid rational denominator {s:?}")))?;
            Self::new(n, d)
        } else {
            let n = trimmed
                .parse::<i64>()
                .map_err(|_| refuse_continuation(format!("invalid rational integer {s:?}")))?;
            Ok(Self::from_int(n))
        }
    }
}

// ============================================================================
// Geometry Helpers, Carry & Zero-Drift ContinuationPlan
// ============================================================================

/// Whether an `AVContext` can carry a canvas of `(height, width)` pixels.
pub fn carries(height: u32, width: u32) -> bool {
    height.min(width) >= H3_CANVAS_MULTIPLE
        && height.is_multiple_of(H3_CANVAS_MULTIPLE)
        && width.is_multiple_of(H3_CANVAS_MULTIPLE)
        && u64::from(height) * u64::from(width) <= u64::from(MAX_CONTEXT_PIXELS)
}

/// Video VAE latent frames for a `17k + 5` frame run (`22 -> 7`, `39 -> 12`, `56 -> 17`).
#[inline]
pub const fn video_tokens(frames: u32) -> u32 {
    H3_LATENTS_PER_CHUNK * ((frames - H3_LATENTS_PER_CHUNK) / H3_FRAMES_PER_CHUNK) + 2
}

/// Exact MiniMax-H3 audio ticks for `frames` video frames: `round(5 * frames / 3) = (5 * frames + 1) / 3`.
#[inline]
pub const fn audio_ticks(frames: u32) -> u32 {
    (5 * frames + 1) / 3
}

/// What a segment carries from its predecessor (or holds as a retake suffix):
/// a cycle-aligned picture window (`0 | 22 | 39 | 56` frames) and/or 1 second of sound (`40` ticks).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Carry {
    pub frames: u32,
    pub audio: bool,
}

impl Carry {
    pub const NONE: Self = Self {
        frames: 0,
        audio: false,
    };

    pub fn new(frames: u32, audio: bool) -> Result<Self> {
        if frames != 0 && !CONTEXT_FRAMES.contains(&frames) {
            return Err(refuse_continuation(
                "a carried picture window is 0, 22, 39 or 56 frames",
            ));
        }
        Ok(Self { frames, audio })
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        self.frames > 0 || self.audio
    }

    /// Regenerated, cut head frames needed by this carry (`frames`, or `24` for audio-only carry).
    #[inline]
    pub const fn head_frames(self) -> u32 {
        if self.frames > 0 {
            self.frames
        } else if self.audio {
            AUDIO_FRAMES
        } else {
            0
        }
    }
}

/// One continuation/retake segment's exact video and audio clocks (`continuation.py::ContinuationPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuationPlan {
    pub frames: u32,
    pub carried: Carry,
    pub successor: Carry,
    pub suffix: Carry,
    pub tail: u32,
}

impl ContinuationPlan {
    pub fn new(
        frames: u32,
        carried: Carry,
        successor: Carry,
        suffix: Carry,
        tail: u32,
    ) -> Result<Self> {
        // Re-validate Carry fields in case struct literals were passed directly.
        Carry::new(carried.frames, carried.audio)?;
        Carry::new(successor.frames, successor.audio)?;
        Carry::new(suffix.frames, suffix.audio)?;

        let plan = Self {
            frames,
            carried,
            successor,
            suffix,
            tail,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<()> {
        if self.frames < 1 {
            return Err(refuse_continuation(
                "a segment delivers at least one new frame",
            ));
        }
        if self.cut_tail() > 0 && self.successor.is_active() {
            return Err(refuse_continuation(
                "a segment that cuts its tail is its part's last: nothing carries on from it",
            ));
        }
        if self.suffix.is_active()
            && (self.suffix.frames == 0
                || self.tail > self.suffix.frames
                || self.sample_frames() != self.prefix_frames() + self.frames + self.suffix.frames)
        {
            return Err(refuse_continuation(
                "a suffix is held over the sample's last frames, whole VAE cycles",
            ));
        }
        let sample = self.sample_frames();
        if !(H3_MIN_FRAMES..=H3_MAX_FRAMES).contains(&sample) {
            return Err(refuse_continuation(format!(
                "{} new frames plus {} carried and {} held after samples {sample} frames, outside the {H3_MIN_FRAMES}-{H3_MAX_FRAMES}-frame envelope",
                self.frames,
                self.prefix_frames(),
                self.cut_tail()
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
        if self.tail >= self.suffix.frames {
            self.tail
        } else {
            self.suffix.frames
        }
    }

    /// Snapped up onto `17n + 5`: `f + (5 - f) mod 17`.
    #[inline]
    pub const fn sample_frames(&self) -> u32 {
        let f = self.prefix_frames() + self.frames + self.cut_tail();
        let rem = (H3_LATENTS_PER_CHUNK + H3_FRAMES_PER_CHUNK - (f % H3_FRAMES_PER_CHUNK))
            % H3_FRAMES_PER_CHUNK;
        f + rem
    }

    #[inline]
    pub const fn delivery_end(&self) -> u32 {
        if self.cut_tail() > 0 {
            self.prefix_frames() + self.frames
        } else if self.successor.audio && self.successor.frames == 0 {
            let max_by_sound = 3 * audio_ticks(self.sample_frames()) / 5;
            let sample = self.sample_frames();
            if sample <= max_by_sound {
                sample
            } else {
                max_by_sound
            }
        } else {
            self.sample_frames()
        }
    }

    #[inline]
    pub const fn delivered_frames(&self) -> u32 {
        self.delivery_end() - self.prefix_frames()
    }

    /// Where delivered sound ends, in exact ticks.
    pub fn sound_end(&self) -> Rational {
        let picture = Rational::TICKS_PER_FRAME * Rational::from_int(i64::from(self.delivery_end()));
        if !self.successor.audio {
            return picture;
        }
        let cap = i64::from(audio_ticks(self.sample_frames()));
        Rational::from_int(cap.min(picture.ceil_i64()))
    }

    /// Exact offset where the carried second of sound ends past the picture join:
    /// `sound_end - (5/3) * delivery_end ∈ [-1/3, +1/3]` ticks.
    pub fn exit_offset(&self) -> Rational {
        self.sound_end()
            - Rational::TICKS_PER_FRAME * Rational::from_int(i64::from(self.delivery_end()))
    }

    /// Delivered audio sample slice `[start_sample, end_sample)` at `sample_rate` (default 32 kHz -> 800 samples/tick).
    pub fn audio_samples(&self, entry: Rational, sample_rate: u32) -> Result<(usize, usize)> {
        let entry_adj = if self.carried.audio {
            entry
        } else {
            Rational::ZERO
        };
        let start = Rational::TICKS_PER_FRAME * Rational::from_int(i64::from(self.prefix_frames()))
            + entry_adj;
        let end = self.sound_end();
        if start < Rational::ZERO {
            return Err(refuse_continuation(
                "carried sound ends before this segment begins",
            ));
        }
        let per_tick = Rational::new(i64::from(sample_rate), i64::from(AUDIO_TICKS_PER_S))?;
        let s_idx = (start * per_tick).round_ties_even_i64();
        let e_idx = (end * per_tick).round_ties_even_i64();
        Ok((s_idx as usize, e_idx as usize))
    }
}

// ============================================================================
// Provenance & `AVContext` v3 + Strict Safetensors Codec (<= 16 MiB)
// ============================================================================

/// Model provenance recorded inside `AVContext` safetensors metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderProvenance {
    pub model_manifest: String,
    #[serde(default)]
    pub turbo_lora_manifest: String,
}

fn is_sha256_manifest(raw: &str) -> bool {
    let Some(hex) = raw.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl RenderProvenance {
    pub fn new(model_manifest: impl Into<String>, turbo_lora_manifest: impl Into<String>) -> Result<Self> {
        let model_manifest = model_manifest.into();
        let turbo_lora_manifest = turbo_lora_manifest.into();
        if !is_sha256_manifest(&model_manifest) {
            return Err(refuse_continuation(
                "H3 rendering needs its exact sha256 model manifest",
            ));
        }
        if !turbo_lora_manifest.is_empty() && !is_sha256_manifest(&turbo_lora_manifest) {
            return Err(refuse_continuation(
                "H3 turbo needs its exact sha256 adapter manifest",
            ));
        }
        Ok(Self {
            model_manifest,
            turbo_lora_manifest,
        })
    }

    pub fn to_json_string(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

/// Carried normalized video latent window `f32 [1, 24, T_carry, H_lat, W_lat]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AVContextVideo {
    pub shape: [usize; 5],
    pub data: Vec<f32>,
}

/// Carried normalized stereo audio latent rows `f32 [80, 32]` (40 ticks × 2 channels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AVContextAudio {
    pub shape: [usize; 2],
    pub data: Vec<f32>,
}

/// Zero-roundtrip carried AV latents (`cozy.minimax-h3.av-context/3`, ≤16 MiB safetensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AVContext {
    pub video: Option<AVContextVideo>,
    pub audio: Option<AVContextAudio>,
    pub audio_offset: Rational,
    pub provenance: String,
}

impl AVContext {
    pub fn new(
        video: Option<AVContextVideo>,
        audio: Option<AVContextAudio>,
        audio_offset: Rational,
        provenance: impl Into<String>,
    ) -> Result<Self> {
        let ctx = Self {
            video,
            audio,
            audio_offset,
            provenance: provenance.into(),
        };
        ctx.validate()?;
        Ok(ctx)
    }

    /// Canvas `(height, width)` in pixels of the carried picture window, if present.
    pub fn canvas(&self) -> Option<(u32, u32)> {
        self.video.as_ref().and_then(|v| {
            let h = u32::try_from(v.shape[3])
                .ok()?
                .checked_mul(H3_VAE_SPATIAL_COMPRESSION)?;
            let w = u32::try_from(v.shape[4])
                .ok()?
                .checked_mul(H3_VAE_SPATIAL_COMPRESSION)?;
            Some((h, w))
        })
    }

    /// Corresponding [`Carry`] descriptor (`frames ∈ {0, 22, 39, 56}`, `audio: bool`).
    pub fn carry(&self) -> Carry {
        let frames = self
            .video
            .as_ref()
            .and_then(|v| {
                CONTEXT_FRAMES
                    .iter()
                    .copied()
                    .find(|&f| video_tokens(f) as usize == v.shape[2])
            })
            .unwrap_or(0);
        Carry {
            frames,
            audio: self.audio.is_some(),
        }
    }

    /// Packed video row count of this context's video window under `patch_size`.
    pub fn picture_rows(&self, patch_size: [u32; 3]) -> usize {
        let Some(ref v) = self.video else {
            return 0;
        };
        let [_, ph, pw] = patch_size;
        v.shape[2] * (v.shape[3] / (ph as usize)) * (v.shape[4] / (pw as usize))
    }

    /// Strict validation matching `continuation.py::AVContext.validate` verbatim.
    pub fn validate(&self) -> Result<()> {
        if self.video.is_none() && self.audio.is_none() {
            return Err(refuse_continuation(
                "context carries neither picture nor sound",
            ));
        }
        if let Some(ref v) = self.video {
            if v.shape[0] != 1
                || v.shape[1] != VIDEO_LATENT_CHANNELS
                || !CONTEXT_LATENT_FRAMES.contains(&v.shape[2])
            {
                return Err(refuse_continuation(
                    "context picture is outside the qualified H3 window or canvas",
                ));
            }
            let expected: usize = v
                .shape
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .ok_or_else(|| refuse_continuation("context video shape overflows element count"))?;
            if v.data.len() != expected || !v.data.iter().all(|x| x.is_finite()) {
                return Err(refuse_continuation(
                    "context video must hold finite float32 latents matching its shape",
                ));
            }
            let canvas = self.canvas();
            if canvas.is_none_or(|(h, w)| !carries(h, w)) {
                return Err(refuse_continuation(
                    "context picture is outside the qualified H3 window or canvas",
                ));
            }
        }
        if let Some(ref a) = self.audio {
            let want_rows = (H3_AUDIO_CHANNELS as usize) * AUDIO_TICKS;
            if a.shape != [want_rows, AUDIO_LATENT_CHANNELS]
                || a.data.len() != want_rows * AUDIO_LATENT_CHANNELS
                || !a.data.iter().all(|x| x.is_finite())
            {
                return Err(refuse_continuation(
                    "context sound must be one second [80, 32] of finite float32 stereo audio latents",
                ));
            }
        }
        let third = Rational::new(1, 3)?;
        let neg_third = Rational::new(-1, 3)?;
        if self.audio_offset.den <= 0
            || 3 % self.audio_offset.den != 0
            || self.audio_offset < neg_third
            || self.audio_offset > third
            || (self.audio.is_none() && !self.audio_offset.is_zero())
        {
            return Err(refuse_continuation(
                "context sound offset is off the frame/tick grid",
            ));
        }
        if self.provenance.is_empty() || self.provenance.len() > MAX_PROVENANCE_BYTES {
            return Err(refuse_continuation(
                "context requires bounded non-empty renderer provenance",
            ));
        }
        Ok(())
    }

    /// Encode this `AVContext` to standard HuggingFace Safetensors bytes (`cozy.minimax-h3.av-context/3`, ≤16 MiB).
    pub fn encode_safetensors(&self) -> Result<Vec<u8>> {
        self.validate()?;

        let mut header_map = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert(
            "schema".to_owned(),
            serde_json::Value::String(CONTEXT_SCHEMA.to_owned()),
        );
        meta.insert(
            "audio_offset".to_owned(),
            serde_json::Value::String(self.audio_offset.to_string()),
        );
        meta.insert(
            "provenance".to_owned(),
            serde_json::Value::String(self.provenance.clone()),
        );
        header_map.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

        let mut body_offset = 0usize;
        let mut raw_body = Vec::new();

        if let Some(ref v) = self.video {
            let nbytes = v.data.len() * 4;
            let start = body_offset;
            let end = start + nbytes;
            body_offset = end;
            header_map.insert(
                "video".to_owned(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": v.shape,
                    "data_offsets": [start, end],
                }),
            );
            raw_body.reserve(nbytes);
            for &x in &v.data {
                raw_body.extend_from_slice(&x.to_le_bytes());
            }
        }

        if let Some(ref a) = self.audio {
            let nbytes = a.data.len() * 4;
            let start = body_offset;
            let end = start + nbytes;
            header_map.insert(
                "audio".to_owned(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": a.shape,
                    "data_offsets": [start, end],
                }),
            );
            raw_body.reserve(nbytes);
            for &x in &a.data {
                raw_body.extend_from_slice(&x.to_le_bytes());
            }
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        let total_len = 8 + header_bytes.len() + raw_body.len();
        if total_len > MAX_CONTEXT_BYTES {
            return Err(refuse_continuation(
                "encoded context exceeds its 16 MiB bound",
            ));
        }

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&raw_body);
        Ok(out)
    }

    /// Decode and strictly validate an `AVContext` v3 safetensors payload (`continuation.py::decode_context`).
    pub fn decode_safetensors(data: &[u8]) -> Result<Self> {
        if data.len() < 8 || data.len() > MAX_CONTEXT_BYTES {
            return Err(refuse_continuation(
                "context carrier is absent or exceeds its 16 MiB bound",
            ));
        }
        let header_len = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let max_hdr = MAX_CONTEXT_HEADER_BYTES.min(data.len() - 8);
        if header_len < 2 || header_len > max_hdr {
            return Err(refuse_continuation(
                "context header is invalid or exceeds its bound",
            ));
        }
        let header_slice = &data[8..8 + header_len];
        let body = &data[8 + header_len..];

        let root: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(header_slice)
                .map_err(|_| refuse_continuation("invalid safetensors JSON header"))?;

        let metadata = root
            .get("__metadata__")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| refuse_continuation("context metadata missing"))?;
        let schema = metadata
            .get("schema")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if schema != CONTEXT_SCHEMA {
            return Err(refuse_continuation(format!(
                "context schema {schema:?} does not match expected {CONTEXT_SCHEMA:?}"
            )));
        }
        let offset_str = metadata
            .get("audio_offset")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| refuse_continuation("context metadata missing audio_offset"))?;
        let audio_offset = Rational::from_str(offset_str)?;
        let provenance = metadata
            .get("provenance")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| refuse_continuation("context metadata missing provenance"))?
            .to_owned();

        let mut parsed: BTreeMap<&str, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (key, val) in &root {
            if key == "__metadata__" {
                continue;
            }
            if key != "video" && key != "audio" {
                return Err(refuse_continuation(format!(
                    "context holds unexpected tensor {key:?}"
                )));
            }
            let obj = val
                .as_object()
                .ok_or_else(|| refuse_continuation("malformed tensor entry in context header"))?;
            let dtype = obj
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if dtype != "F32" {
                return Err(refuse_continuation(format!(
                    "context tensor {key:?} must be F32, got {dtype:?}"
                )));
            }
            let shape_arr = obj
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| refuse_continuation("missing tensor shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d_u64 = dim
                    .as_u64()
                    .ok_or_else(|| refuse_continuation("invalid tensor dimension"))?;
                let d = usize::try_from(d_u64)
                    .map_err(|_| refuse_continuation("tensor dimension overflows usize"))?;
                shape.push(d);
            }
            let offsets = obj
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| refuse_continuation("missing tensor data_offsets"))?;
            let start_u64 = offsets[0]
                .as_u64()
                .ok_or_else(|| refuse_continuation("invalid start offset"))?;
            let end_u64 = offsets[1]
                .as_u64()
                .ok_or_else(|| refuse_continuation("invalid end offset"))?;
            let start = usize::try_from(start_u64)
                .map_err(|_| refuse_continuation("start offset overflows usize"))?;
            let end = usize::try_from(end_u64)
                .map_err(|_| refuse_continuation("end offset overflows usize"))?;

            let elems: usize = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| refuse_continuation("tensor shape overflow"))?;
            let expected_bytes = elems
                .checked_mul(4)
                .ok_or_else(|| refuse_continuation("tensor byte length overflow"))?;
            if start > end || end > body.len() || (end - start) != expected_bytes {
                return Err(refuse_continuation(
                    "tensor data_offsets out of bounds or disagree with shape",
                ));
            }
            for &(prev_start, prev_end) in &ranges {
                if start < prev_end && prev_start < end {
                    return Err(refuse_continuation(
                        "context tensor data_offsets overlap",
                    ));
                }
            }
            ranges.push((start, end));
            let raw = &body[start..end];
            let mut values = Vec::with_capacity(elems);
            for chunk in raw.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(*chunk));
            }
            parsed.insert(key.as_str(), (shape, values));
        }

        let video = match parsed.remove("video") {
            Some((shape, data)) => {
                let arr: [usize; 5] = shape
                    .try_into()
                    .map_err(|_| refuse_continuation("context video must be rank-5"))?;
                Some(AVContextVideo { shape: arr, data })
            }
            None => None,
        };
        let audio = match parsed.remove("audio") {
            Some((shape, data)) => {
                let arr: [usize; 2] = shape
                    .try_into()
                    .map_err(|_| refuse_continuation("context audio must be rank-2"))?;
                Some(AVContextAudio { shape: arr, data })
            }
            None => None,
        };

        Self::new(video, audio, audio_offset, provenance)
    }
}

/// Slice a successor's [`AVContext`] directly from a segment's denoised normalized latents
/// (`continuation.py::export_context`), enforcing `(total_latents - T_carry) % 5 == 0` so the
/// carried window stays in exact `1/4/4/4/4` VAE phase!
///
/// - `video`: `[1, 24, T, H_lat, W_lat]` contiguous f32
/// - `audio`: `[2, 32, N_aud]` contiguous f32
pub fn export_context(
    video: &[f32],
    video_shape: [usize; 5],
    audio: &[f32],
    audio_shape: [usize; 3],
    plan: &ContinuationPlan,
    provenance: impl Into<String>,
) -> Result<Option<AVContext>> {
    plan.validate()?;
    let carry = plan.successor;
    if !carry.is_active() {
        return Ok(None);
    }

    let vid_ctx = if carry.frames > 0 {
        let [b, c, total, h, w] = video_shape;
        let expected_v: usize = video_shape.iter().copied().product();
        if video.len() != expected_v || b != 1 || c != VIDEO_LATENT_CHANNELS {
            return Err(refuse_continuation(
                "video latent buffer disagrees with [1, 24, T, H, W] shape",
            ));
        }
        let tokens = video_tokens(carry.frames) as usize;
        if total != video_tokens(plan.sample_frames()) as usize
            || total < tokens
            || !(total - tokens).is_multiple_of(H3_LATENTS_PER_CHUNK as usize)
        {
            return Err(refuse_continuation(
                "picture window is not whole VAE cycles at the sampled end",
            ));
        }
        let t_start = total - tokens;
        let hw = h * w;
        let mut out = Vec::with_capacity(c * tokens * hw);
        for ch in 0..c {
            let src_start = (ch * total + t_start) * hw;
            let src_end = (ch * total + total) * hw;
            out.extend_from_slice(&video[src_start..src_end]);
        }
        Some(AVContextVideo {
            shape: [1, c, tokens, h, w],
            data: out,
        })
    } else {
        None
    };

    let aud_ctx = if carry.audio {
        let want_ticks = audio_ticks(plan.sample_frames()) as usize;
        if audio_shape != [H3_AUDIO_CHANNELS as usize, AUDIO_LATENT_CHANNELS, want_ticks]
            || audio.len() != audio_shape.iter().copied().product::<usize>()
        {
            return Err(refuse_continuation(
                "sampled audio latents differ from the segment's clock",
            ));
        }
        let sound_end = plan.sound_end();
        if sound_end.den != 1 {
            return Err(refuse_continuation(
                "carried audio sound_end must land on an integer tick",
            ));
        }
        let end = sound_end.num as usize;
        if end < AUDIO_TICKS || end > want_ticks {
            return Err(refuse_continuation(
                "carried audio window out of sampled range",
            ));
        }
        let start = end - AUDIO_TICKS;
        // Permute `[2, 32, N]` sliced to `[start..end]` -> channel-major `[80, 32]`.
        let mut rows = Vec::with_capacity(2 * AUDIO_TICKS * AUDIO_LATENT_CHANNELS);
        for ch in 0..(H3_AUDIO_CHANNELS as usize) {
            for t in start..end {
                for d in 0..AUDIO_LATENT_CHANNELS {
                    rows.push(audio[(ch * AUDIO_LATENT_CHANNELS + d) * want_ticks + t]);
                }
            }
        }
        Some(AVContextAudio {
            shape: [2 * AUDIO_TICKS, AUDIO_LATENT_CHANNELS],
            data: rows,
        })
    } else {
        None
    };

    Ok(Some(AVContext::new(
        vid_ctx,
        aud_ctx,
        plan.exit_offset(),
        provenance,
    )?))
}

// ============================================================================
// Double-Form Alignment (`align_context_rows` + `unprotect_carried`)
// ============================================================================

/// Shift carried context rows (and optional retake suffix rows), packed as the last private
/// condition rows, directly onto this clip's target rotary timeline (`continuation.py::align_context_rows`):
/// - Carried video rotary times shift onto target frames `[0..T_carry)` in exact phase.
/// - Suffix video rotary times shift onto the last `T_suffix` target frames of `sample_frames`.
/// - Carried audio rotary times shift to `origin + (5/3 * head_frames + audio_offset - 40)` in
///   exact FP64 sub-tick phase.
/// - Suffix audio rotary times shift to `origin + (5/3 * (sample_frames - suffix_frames) + suffix.audio_offset)`.
pub fn align_context_rows(
    plan: &mut Ref2VaPackedPlan,
    context: &AVContext,
    patch_size: [u32; 3],
    suffix: Option<&AVContext>,
    sample_frames: u32,
) -> Result<()> {
    let targets = plan.num_condition_video_rows;
    if targets >= plan.video_indices.len() {
        return Err(refuse_continuation(
            "packed layout has no target video rows to align context onto",
        ));
    }
    let origin = plan.position_ids[plan.video_indices[targets]][0];
    let held = suffix.map_or(0, |s| s.picture_rows(patch_size));

    if context.video.is_some() {
        let count = context.picture_rows(patch_size);
        if count + held > targets {
            return Err(refuse_continuation(
                "context packed picture geometry is inconsistent",
            ));
        }
        let rows_start = targets - held - count;
        let rows_end = targets - held;
        let first_t = plan.position_ids[plan.video_indices[rows_start]][0];
        let delta = origin - first_t;
        for &packed_idx in &plan.video_indices[rows_start..rows_end] {
            plan.position_ids[packed_idx][0] += delta;
        }
    }

    if let Some(suf) = suffix
        && let Some(ref sv) = suf.video
    {
        if held > targets || held == 0 {
            return Err(refuse_continuation(
                "suffix packed picture geometry is inconsistent",
            ));
        }
        if sample_frames < H3_LATENTS_PER_CHUNK {
            return Err(refuse_continuation(format!(
                "sample_frames ({sample_frames}) must be >= {H3_LATENTS_PER_CHUNK} when aligning a suffix"
            )));
        }
        let suf_frames_lat = sv.shape[2];
        let per_frame = held / suf_frames_lat;
        let total_lat = video_tokens(sample_frames) as usize;
        if total_lat < suf_frames_lat {
            return Err(refuse_continuation(
                "sample_frames shorter than suffix latent window",
            ));
        }
        let first = total_lat - suf_frames_lat;
        let at_idx = targets + first * per_frame;
        if at_idx >= plan.video_indices.len() {
            return Err(refuse_continuation(
                "suffix alignment target frame out of range",
            ));
        }
        let at_t = plan.position_ids[plan.video_indices[at_idx]][0];
        let rows_start = targets - held;
        let first_t = plan.position_ids[plan.video_indices[rows_start]][0];
        let delta = at_t - first_t;
        for &packed_idx in &plan.video_indices[rows_start..targets] {
            plan.position_ids[packed_idx][0] += delta;
        }
    }

    let sounds = plan.num_condition_audio_rows;
    let later = suffix
        .and_then(|s| s.audio.as_ref())
        .map_or(0, |a| a.shape[0]);

    if let Some(ref ca) = context.audio {
        let count = ca.shape[0];
        if count + later > sounds {
            return Err(refuse_continuation(
                "context packed sound geometry is inconsistent",
            ));
        }
        let rows_start = sounds - later - count;
        let rows_end = sounds - later;
        let ticks = Rational::TICKS_PER_FRAME
            * Rational::from_int(i64::from(context.carry().head_frames()))
            + context.audio_offset
            - Rational::from_int(AUDIO_TICKS as i64);
        let first_t = plan.position_ids[plan.audio_indices[rows_start]][0];
        let delta = origin + ticks.to_f64() - first_t;
        for &packed_idx in &plan.audio_indices[rows_start..rows_end] {
            plan.position_ids[packed_idx][0] += delta;
        }
    }

    if let Some(suf) = suffix
        && later > 0
    {
        if later > sounds {
            return Err(refuse_continuation(
                "suffix packed sound geometry is inconsistent",
            ));
        }
        let rows_start = sounds - later;
        let ticks = Rational::TICKS_PER_FRAME
            * Rational::from_int(i64::from(sample_frames) - i64::from(suf.carry().frames))
            + suf.audio_offset;
        let first_t = plan.position_ids[plan.audio_indices[rows_start]][0];
        let delta = origin + ticks.to_f64() - first_t;
        for &packed_idx in &plan.audio_indices[rows_start..sounds] {
            plan.position_ids[packed_idx][0] += delta;
        }
    }

    Ok(())
}

/// Permute carried picture rows (and optional retake suffix picture rows) out of
/// `protected_prefix` right before the first target video row (`reference_rows.py::unprotect_carried`)
/// so Sol sparse attention routes them after dense steps.
pub fn unprotect_carried(
    plan: &mut Ref2VaPackedPlan,
    context: &AVContext,
    patch_size: [u32; 3],
    suffix: Option<&AVContext>,
) -> Result<usize> {
    let held = suffix.map_or(0, |s| s.picture_rows(patch_size));
    let count = context.picture_rows(patch_size);
    let conditions = plan.num_condition_video_rows;
    let moved_suf = if held > 0 && held <= conditions {
        plan.unprotect_video_run(conditions - held, held)?
    } else {
        0
    };
    let moved_ctx = if count > 0 && count + held <= conditions {
        plan.unprotect_video_run(conditions - held - count, count)?
    } else {
        0
    };
    let total_moved = moved_suf + moved_ctx;
    plan.carried_video_rows += total_moved;
    Ok(total_moved)
}

/// Streaming frame-chunk delivery slicer matching `continuation.py::DeliveredFrames`:
/// selects frames `[plan.prefix_frames(), plan.delivery_end())` out of a streamed decode.
#[derive(Debug, Clone)]
pub struct DeliveredFrames {
    pub plan: ContinuationPlan,
    pub seen: u32,
    pub delivered: u32,
}

impl DeliveredFrames {
    pub fn new(plan: ContinuationPlan) -> Self {
        Self {
            plan,
            seen: 0,
            delivered: 0,
        }
    }

    /// Given a decoded chunk of `chunk_frames`, returns the local `[start..end)` frame range to emit.
    pub fn push_range(&mut self, chunk_frames: u32) -> std::ops::Range<usize> {
        let start = self.plan.prefix_frames().saturating_sub(self.seen).min(chunk_frames);
        let end = self
            .plan
            .delivery_end()
            .saturating_sub(self.seen)
            .min(chunk_frames);
        let end = end.max(start);
        self.seen += chunk_frames;
        self.delivered += end - start;
        (start as usize)..(end as usize)
    }

    /// Verify exact frame counts at stream end.
    pub fn finish(&self) -> Result<u32> {
        if self.seen != self.plan.sample_frames() || self.delivered != self.plan.delivered_frames() {
            return Err(refuse_continuation(
                "completed continuation decode differs from its sampled/delivered frame plan",
            ));
        }
        Ok(self.delivered)
    }
}

// ============================================================================
// `RetakePlan` & Shot-Change Detection (`retake.py`)
// ============================================================================

/// Complete retake window plan (`retake.py::Window`):
/// - Prefix: `22` frames (`7` latents) + 1 s audio before `start`.
/// - Clean-cut branch (`suffix == false`, `cut == true`): stops cleanly on a shot change within
///   `17` frames of `end` with a `>= 4`-frame cut tail (no suffix, no `last_frame` anchor).
/// - Continuous-suffix branch (`suffix == true`): holds next `39` frames (`12` latents) + first
///   1 s of sound as a double-form suffix aligned onto the last `12` target latents of the final
///   segment, plus `last_frame` anchor at `end + 39`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetakePlan {
    pub start: u32,
    pub end: u32,
    pub suffix: bool,
    pub cut: bool,
    /// Per-segment new delivered frame counts in order.
    pub lengths: Vec<u32>,
    /// Frame index of the `last_frame` keyframe anchor (`Some(end + 39)` when `suffix == true`).
    pub last_frame_anchor: Option<u32>,
    pub warnings: Vec<String>,
}

fn fmt_seconds(frames: u32) -> String {
    format!("{:.2} s", f64::from(frames) / f64::from(H3_FPS))
}

fn split_retake_segments(total: u32, least: u32, most: u32) -> Vec<u32> {
    if total <= most {
        return vec![total];
    }
    let count = 2 + (total - most - 1) / RETAKE_MOST_NEW;
    let avg_chunks = (f64::from(total) / f64::from(count) / f64::from(H3_FRAMES_PER_CHUNK))
        .round_ties_even() as u32;
    let mut each = (H3_FRAMES_PER_CHUNK * avg_chunks).clamp(RETAKE_LEAST_NEW, RETAKE_MOST_NEW);
    while total > (count - 1) * each + most && each + H3_FRAMES_PER_CHUNK <= RETAKE_MOST_NEW {
        each += H3_FRAMES_PER_CHUNK;
    }
    while total < (count - 1) * each + least && each >= RETAKE_LEAST_NEW + H3_FRAMES_PER_CHUNK {
        each -= H3_FRAMES_PER_CHUNK;
    }
    let mut out = vec![each; (count - 1) as usize];
    out.push(total - (count - 1) * each);
    out
}

impl RetakePlan {
    /// Compute the exact retake window for `[start, end)` inside a take of `length` frames
    /// (`retake.py::window`).
    ///
    /// - `phased`: whether the take carries native H3 latents (`start` snaps onto `17k + 5` and
    ///   continuous suffix `end` onto a multiple of `17`).
    /// - `cut`: optional shot-change frame index (first frame of the next shot) within `17` frames
    ///   of `end`.
    pub fn plan(
        start: u32,
        end: u32,
        length: u32,
        phased: bool,
        cut: Option<u32>,
    ) -> Result<Self> {
        if length <= RETAKE_PREFIX_FRAMES {
            return Err(refuse_continuation(format!(
                "take length ({length}) must exceed retake prefix ({RETAKE_PREFIX_FRAMES} frames)"
            )));
        }
        let mut warnings = Vec::new();
        if start < RETAKE_PREFIX_FRAMES {
            warnings.push(format!(
                "a redo goes on from {RETAKE_PREFIX_FRAMES} frames before it, so it starts at {}, not {}",
                fmt_seconds(RETAKE_PREFIX_FRAMES),
                fmt_seconds(start)
            ));
        }
        let a = if phased {
            let k = start
                .saturating_sub(H3_LATENTS_PER_CHUNK)
                .checked_div(H3_FRAMES_PER_CHUNK)
                .unwrap_or(0)
                .max(1);
            H3_FRAMES_PER_CHUNK * k + H3_LATENTS_PER_CHUNK
        } else {
            start.max(RETAKE_PREFIX_FRAMES)
        };
        if a != start && start >= RETAKE_PREFIX_FRAMES {
            warnings.push(format!(
                "the redo starts at {}, on H3's grid, {} before the {} asked",
                fmt_seconds(a),
                fmt_seconds(start - a),
                fmt_seconds(start)
            ));
        }

        if let Some(c) = cut
            && c > a
        {
            if c > length {
                return Err(refuse_continuation(format!(
                    "shot cut frame ({c}) exceeds take length ({length})"
                )));
            }
            if c != end {
                warnings.push(format!(
                    "the redo ends on the shot change at {}, not {}",
                    fmt_seconds(c),
                    fmt_seconds(end)
                ));
            }
            return Ok(Self {
                start: a,
                end: c,
                suffix: false,
                cut: true,
                lengths: split_retake_segments(c - a, 1, RETAKE_MOST_NEW - RETAKE_TAIL_FRAMES),
                last_frame_anchor: None,
                warnings,
            });
        }

        let mut b = if phased {
            end.max(a + 1).div_ceil(H3_FRAMES_PER_CHUNK) * H3_FRAMES_PER_CHUNK
        } else {
            let span = end.saturating_sub(a).max(1);
            let rem = (12 + H3_FRAMES_PER_CHUNK - (span % H3_FRAMES_PER_CHUNK)) % H3_FRAMES_PER_CHUNK;
            a + span + rem
        };

        let least = H3_MIN_FRAMES - RETAKE_PREFIX_FRAMES - RETAKE_SUFFIX_FRAMES; // 63
        while b - a < least {
            b += H3_FRAMES_PER_CHUNK;
        }
        if b + RETAKE_SUFFIX_FRAMES > length {
            warnings.push(format!(
                "the redo ends within {} of the take's end, so it runs on to the end, {}",
                fmt_seconds(RETAKE_SUFFIX_FRAMES),
                fmt_seconds(length)
            ));
            return Ok(Self {
                start: a,
                end: length,
                suffix: false,
                cut: false,
                lengths: split_retake_segments(length - a, 1, RETAKE_MOST_NEW - RETAKE_TAIL_FRAMES),
                last_frame_anchor: None,
                warnings,
            });
        }
        if b != end {
            warnings.push(format!(
                "the redo ends at {}, on H3's grid, {} after the {} asked",
                fmt_seconds(b),
                fmt_seconds(b - end),
                fmt_seconds(end)
            ));
        }
        Ok(Self {
            start: a,
            end: b,
            suffix: true,
            cut: false,
            lengths: split_retake_segments(b - a, least, RETAKE_MOST_NEW - RETAKE_SUFFIX_FRAMES),
            last_frame_anchor: Some(b + RETAKE_SUFFIX_FRAMES),
            warnings,
        })
    }

    /// Build the ordered [`ContinuationPlan`] for every segment of this retake window
    /// (`retake.py::Window.plans`).
    pub fn segment_plans(&self, sound: bool) -> Result<Vec<ContinuationPlan>> {
        let carry = Carry::new(RETAKE_PREFIX_FRAMES, true)?;
        let first = Carry::new(RETAKE_PREFIX_FRAMES, sound)?;
        let mut plans = Vec::with_capacity(self.lengths.len());
        for (idx, &frames) in self.lengths.iter().enumerate() {
            let last = idx + 1 == self.lengths.len();
            let carried = if idx == 0 { first } else { carry };
            let successor = if last { Carry::NONE } else { carry };
            let suffix = if last && self.suffix {
                Carry::new(RETAKE_SUFFIX_FRAMES, sound)?
            } else {
                Carry::NONE
            };
            let tail = if !last || self.suffix {
                0
            } else {
                RETAKE_TAIL_FRAMES.max(RETAKE_LEAST_NEW.saturating_sub(frames))
            };
            plans.push(ContinuationPlan::new(frames, carried, successor, suffix, tail)?);
        }
        Ok(plans)
    }
}

/// Measure one RGB8 `(height, width, 3)` frame: 64px block-mean thumbnail in `[0, 1]` and
/// 3×16-bin normalized RGB color histogram (`retake.py::_measures`).
fn measure_frame(rgb: &[u8], height: usize, width: usize) -> (Vec<f64>, [f64; 48]) {
    let factor = (height.max(width) / SHOT_THUMB_SIDE).max(1);
    let bh = height / factor;
    let bw = width / factor;
    let mut small = vec![0.0_f64; bh * bw * 3];
    let inv_area = 1.0 / ((factor * factor) as f64 * 255.0);
    for by in 0..bh {
        for bx in 0..bw {
            let mut acc = [0u64; 3];
            for dy in 0..factor {
                let y = by * factor + dy;
                let row_off = (y * width + bx * factor) * 3;
                for dx in 0..factor {
                    let p = row_off + dx * 3;
                    acc[0] += u64::from(rgb[p]);
                    acc[1] += u64::from(rgb[p + 1]);
                    acc[2] += u64::from(rgb[p + 2]);
                }
            }
            let dst = (by * bw + bx) * 3;
            small[dst] = (acc[0] as f64) * inv_area;
            small[dst + 1] = (acc[1] as f64) * inv_area;
            small[dst + 2] = (acc[2] as f64) * inv_area;
        }
    }

    let mut counts = [0u64; 48];
    let n_pix = height * width;
    for i in 0..n_pix {
        let p = i * 3;
        counts[(rgb[p] >> 4) as usize] += 1;
        counts[16 + (rgb[p + 1] >> 4) as usize] += 1;
        counts[32 + (rgb[p + 2] >> 4) as usize] += 1;
    }
    let total = (n_pix * 3) as f64;
    let mut hist = [0.0_f64; 48];
    if total > 0.0 {
        for (h_out, &c) in hist.iter_mut().zip(counts.iter()) {
            *h_out = (c as f64) / total;
        }
    }
    (small, hist)
}

fn median_f64(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Detect shot-change frame indices (`retake.py::shot_changes`):
/// 64px MAD `>= max(0.08, 4 * median)` AND 16-bin RGB histogram TV `>= max(0.10, 4 * median)`,
/// isolated from neighboring motion and holding across `FLASH = 4` frames on both sides.
pub fn detect_shot_changes(frames: &[&[u8]], height: usize, width: usize) -> Result<Vec<usize>> {
    if frames.len() < 3 {
        return Ok(Vec::new());
    }
    let expected = height * width * 3;
    for (idx, f) in frames.iter().enumerate() {
        if f.len() != expected {
            return Err(refuse_continuation(format!(
                "frame {idx} byte length ({}) != {}x{}x3 ({expected})",
                f.len(),
                height,
                width
            )));
        }
    }

    let measured: Vec<(Vec<f64>, [f64; 48])> = frames
        .iter()
        .map(|f| measure_frame(f, height, width))
        .collect();

    let picture = |a: usize, b: usize| -> f64 {
        let sa = &measured[a].0;
        let sb = &measured[b].0;
        let sum: f64 = sa.iter().zip(sb.iter()).map(|(x, y)| (y - x).abs()).sum();
        sum / (sa.len().max(1) as f64)
    };
    let colour = |a: usize, b: usize| -> f64 {
        let ha = &measured[a].1;
        let hb = &measured[b].1;
        0.5 * ha
            .iter()
            .zip(hb.iter())
            .map(|(x, y)| (y - x).abs())
            .sum::<f64>()
    };

    let last = measured.len() - 1;
    let moved: Vec<f64> = (0..last).map(|i| picture(i, i + 1)).collect();
    let colour_moved: Vec<f64> = (0..last).map(|i| colour(i, i + 1)).collect();
    let least_pic = SHOT_PICTURE_MAD.max(SHOT_OUTLIER_MULT * median_f64(&moved));
    let least_col = SHOT_COLOUR_TV.max(SHOT_OUTLIER_MULT * median_f64(&colour_moved));
    let changed = |a: usize, b: usize| picture(a, b) >= least_pic && colour(a, b) >= least_col;

    let mut cuts = Vec::new();
    for i in 0..last {
        if !changed(i, i + 1) {
            continue;
        }
        let left_ok = i == 0 || moved[i - 1] < least_pic;
        let right_ok = i + 1 >= last || moved[i + 1] < least_pic;
        if !left_ok || !right_ok {
            continue;
        }
        let pre = i.saturating_sub(RETAKE_FLASH_FRAMES);
        let post = (i + 1 + RETAKE_FLASH_FRAMES).min(last);
        if changed(pre, i + 1) && changed(i, post) {
            cuts.push(i + 1);
        }
    }
    Ok(cuts)
}

/// Default audio sample rate re-export helper for continuation audio slicing (`32_000` Hz).
pub const CONTINUATION_AUDIO_SAMPLE_RATE: u32 = H3_AUDIO_SAMPLING_RATE;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::H3_PATCH_SIZE;
    use crate::ref2va::RefLayoutEntry;

    fn sample_provenance() -> String {
        RenderProvenance::new(
            format!("sha256:{}", "a".repeat(64)),
            format!("sha256:{}", "b".repeat(64)),
        )
        .unwrap()
        .to_json_string()
        .unwrap()
    }

    #[test]
    fn av_context_v3_safetensors_roundtrip_and_strict_validation() {
        let video = AVContextVideo {
            shape: [1, 24, 7, 4, 4],
            data: (0..(24 * 7 * 4 * 4))
                .map(|i| (i as f32) * 0.01 - 1.5)
                .collect(),
        };
        let audio = AVContextAudio {
            shape: [80, 32],
            data: (0..(80 * 32)).map(|i| (i as f32) * 0.005).collect(),
        };
        let offset = Rational::new(-1, 3).unwrap();
        let ctx = AVContext::new(Some(video), Some(audio), offset, sample_provenance()).unwrap();
        assert_eq!(ctx.carry(), Carry { frames: 22, audio: true });
        assert_eq!(ctx.canvas(), Some((64, 64)));

        let bytes = ctx.encode_safetensors().unwrap();
        assert!(bytes.len() <= MAX_CONTEXT_BYTES);
        let decoded = AVContext::decode_safetensors(&bytes).unwrap();
        assert_eq!(decoded, ctx);

        // 1. Refuse > 16 MiB payload loudly.
        let oversized = vec![0u8; MAX_CONTEXT_BYTES + 1];
        assert!(matches!(
            AVContext::decode_safetensors(&oversized),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // 2. Refuse wrong schema version.
        let wrong_schema = bytes.clone();
        let hdr_len = u64::from_le_bytes(wrong_schema[..8].try_into().unwrap()) as usize;
        let hdr_str = std::str::from_utf8(&wrong_schema[8..8 + hdr_len])
            .unwrap()
            .replace("av-context/3", "av-context/2");
        let mut patched = Vec::new();
        patched.extend_from_slice(&(hdr_str.len() as u64).to_le_bytes());
        patched.extend_from_slice(hdr_str.as_bytes());
        patched.extend_from_slice(&wrong_schema[8 + hdr_len..]);
        assert!(matches!(
            AVContext::decode_safetensors(&patched),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // 3. Refuse invalid T_carry (e.g., 8 latents instead of {7, 12, 17}).
        let bad_video = AVContextVideo {
            shape: [1, 24, 8, 4, 4],
            data: vec![0.0; 24 * 8 * 4 * 4],
        };
        assert!(matches!(
            AVContext::new(Some(bad_video), None, Rational::ZERO, sample_provenance()),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // 4. Refuse invalid audio_offset denominator (e.g. 1/4 — 4 does not divide 3).
        let ok_audio = AVContextAudio {
            shape: [80, 32],
            data: vec![0.0; 80 * 32],
        };
        assert!(matches!(
            AVContext::new(
                None,
                Some(ok_audio),
                Rational::new(1, 4).unwrap(),
                sample_provenance()
            ),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // 5. Refuse export_context when (total_latents - T_carry) % 5 != 0!
        let plan = ContinuationPlan::new(
            124,
            Carry::NONE,
            Carry::new(22, true).unwrap(),
            Carry::NONE,
            0,
        )
        .unwrap();
        let good_vid = vec![0.25_f32; 24 * 37 * 4 * 4];
        let good_aud = vec![0.5_f32; 2 * 32 * (audio_ticks(124) as usize)];
        let exported = export_context(
            &good_vid,
            [1, 24, 37, 4, 4],
            &good_aud,
            [2, 32, audio_ticks(124) as usize],
            &plan,
            sample_provenance(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(exported.video.as_ref().unwrap().shape, [1, 24, 7, 4, 4]);
        assert_eq!(exported.audio.as_ref().unwrap().shape, [80, 32]);
        assert_eq!(exported.audio_offset, plan.exit_offset());

        // Mismatched total latent frames fails loudly!
        let bad_vid = vec![0.25_f32; 24 * 36 * 4 * 4];
        assert!(export_context(
            &bad_vid,
            [1, 24, 36, 4, 4],
            &good_aud,
            [2, 32, audio_ticks(124) as usize],
            &plan,
            sample_provenance(),
        )
        .is_err());

        // 6. Crafted-header overflow regression (`[0, 24, 7, 2, 268435456]`, `data_offsets = [0, 0]`)
        //    must return clean `Err(InvalidRequest)` instead of panicking in `canvas()` / `validate()`.
        let crafted_header = serde_json::json!({
            "__metadata__": {
                "schema": CONTEXT_SCHEMA,
                "audio_offset": "0",
                "provenance": sample_provenance(),
            },
            "video": {
                "dtype": "F32",
                "shape": [0, 24, 7, 2, 268_435_456_u64],
                "data_offsets": [0, 0],
            }
        });
        let hdr_bytes = serde_json::to_vec(&crafted_header).unwrap();
        let mut crafted = Vec::with_capacity(8 + hdr_bytes.len());
        crafted.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        crafted.extend_from_slice(&hdr_bytes);
        assert!(matches!(
            AVContext::decode_safetensors(&crafted),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // 7. Overlapping `video` and `audio` `data_offsets` intervals must be rejected cleanly.
        let v_bytes = 24 * 7 * 4 * 4 * 4;
        let a_bytes = 80 * 32 * 4;
        let overlap_header = serde_json::json!({
            "__metadata__": {
                "schema": CONTEXT_SCHEMA,
                "audio_offset": "0",
                "provenance": sample_provenance(),
            },
            "video": {
                "dtype": "F32",
                "shape": [1, 24, 7, 4, 4],
                "data_offsets": [0, v_bytes],
            },
            "audio": {
                "dtype": "F32",
                "shape": [80, 32],
                "data_offsets": [0, a_bytes],
            }
        });
        let oh_bytes = serde_json::to_vec(&overlap_header).unwrap();
        let mut overlap_payload = Vec::with_capacity(8 + oh_bytes.len() + v_bytes);
        overlap_payload.extend_from_slice(&(oh_bytes.len() as u64).to_le_bytes());
        overlap_payload.extend_from_slice(&oh_bytes);
        overlap_payload.resize(8 + oh_bytes.len() + v_bytes, 0);
        assert!(matches!(
            AVContext::decode_safetensors(&overlap_payload),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));
    }

    #[test]
    fn align_context_rows_exact_sub_tick_phase_and_unprotect_carried() {
        let ctx = AVContext::new(
            Some(AVContextVideo {
                shape: [1, 24, 7, 4, 4],
                data: vec![0.0; 24 * 7 * 4 * 4],
            }),
            Some(AVContextAudio {
                shape: [80, 32],
                data: vec![0.0; 80 * 32],
            }),
            Rational::new(1, 3).unwrap(),
            sample_provenance(),
        )
        .unwrap();
        let suf = AVContext::new(
            Some(AVContextVideo {
                shape: [1, 24, 12, 4, 4],
                data: vec![0.0; 24 * 12 * 4 * 4],
            }),
            Some(AVContextAudio {
                shape: [80, 32],
                data: vec![0.0; 80 * 32],
            }),
            Rational::new(-1, 3).unwrap(),
            sample_provenance(),
        )
        .unwrap();

        // Sample 124 frames (37 latents): 22 carry (7 lat) + 63 new + 39 suffix (12 lat) = 124!
        let refs = vec![
            RefLayoutEntry::image(4, 4), // 4 public ref rows
            RefLayoutEntry::context(Some([7, 4, 4]), 80), // carried context: 28 vid + 80 aud
            RefLayoutEntry::context(Some([12, 4, 4]), 80), // retake suffix: 48 vid + 80 aud
        ];
        let mut plan =
            Ref2VaPackedPlan::build(&[1; 4], &refs, 64, 64, 124, H3_PATCH_SIZE, 96, 32)
                .unwrap();

        align_context_rows(&mut plan, &ctx, H3_PATCH_SIZE, Some(&suf), 124).unwrap();

        let targets = plan.num_condition_video_rows; // 4 + 28 + 48 = 80
        let origin = plan.position_ids[plan.video_indices[targets]][0];

        // 1. Carried video rows align directly onto target frames [0..7) in exact phase!
        for i in 0..28 {
            let carried_t = plan.position_ids[plan.video_indices[4 + i]][0];
            let target_t = plan.position_ids[plan.video_indices[targets + i]][0];
            assert!(
                (carried_t - target_t).abs() < 1e-12,
                "carry video row {i}: {carried_t} vs {target_t}"
            );
        }

        // 2. Suffix video rows align directly onto the last 12 target latent frames [25..37)!
        for i in 0..48 {
            let suf_t = plan.position_ids[plan.video_indices[4 + 28 + i]][0];
            let target_t = plan.position_ids[plan.video_indices[targets + 25 * 4 + i]][0];
            assert!(
                (suf_t - target_t).abs() < 1e-12,
                "suffix video row {i}: {suf_t} vs {target_t}"
            );
        }

        // 3. Carried audio starts at `origin + (5/3 * 22 + 1/3 - 40) = origin - 3.0` exact FP64!
        let expected_carry_aud = origin + (Rational::new(5 * 22 + 1 - 40 * 3, 3).unwrap()).to_f64();
        let carry_aud_t0 = plan.position_ids[plan.audio_indices[0]][0];
        assert!((carry_aud_t0 - expected_carry_aud).abs() < 1e-12);

        // 4. Suffix audio starts at `origin + (5/3 * (124 - 39) - 1/3) = origin + 424/3` exact FP64!
        let expected_suf_aud = origin + (Rational::new(5 * 85 - 1, 3).unwrap()).to_f64();
        let suf_aud_t0 = plan.position_ids[plan.audio_indices[80]][0];
        assert!((suf_aud_t0 - expected_suf_aud).abs() < 1e-12);

        // 5. `unprotect_carried` moves suffix (48) + carry (28) = 76 rows right before target video!
        let protected_before = plan.protected_prefix();
        let moved = unprotect_carried(&mut plan, &ctx, H3_PATCH_SIZE, Some(&suf)).unwrap();
        assert_eq!(moved, 28 + 48);
        assert_eq!(plan.protected_prefix(), protected_before - 76);
        let first_target_pos = plan.video_indices[targets];
        // Suffix (48 rows) moves first, then carry (28 rows) moves right before target video,
        // leaving both unprotected in [first_target_pos - 76 .. first_target_pos)!
        assert_eq!(plan.video_indices[4 + 28], first_target_pos - 76);
        assert_eq!(plan.video_indices[4], first_target_pos - 28);
        assert_eq!(plan.protected_prefix(), first_target_pos - 76);
    }

    #[test]
    fn continuation_plan_zero_drift_over_10_chained_segments() {
        let carry_both = Carry::new(22, true).unwrap();
        let mut entry_offset = Rational::ZERO;
        let mut total_delivered_frames = 0u64;
        let mut total_delivered_samples = 0u64;

        // Chain 10 segments (segment 0 has no carry, segments 1..9 carry 22 frames + 1 s audio;
        // segment 9 is final so successor = NONE).
        for seg in 0..10 {
            let carried = if seg == 0 { Carry::NONE } else { carry_both };
            let successor = if seg == 9 { Carry::NONE } else { carry_both };
            // Vary requested durations (5s..14s) across the chain.
            let new_frames = if seg % 2 == 1 { 170 } else { 120 };
            let plan =
                ContinuationPlan::new(new_frames, carried, successor, Carry::NONE, 0).unwrap();

            // `exit_offset` always strictly in [-1/3, +1/3] ticks!
            let third = Rational::new(1, 3).unwrap();
            let neg_third = Rational::new(-1, 3).unwrap();
            assert!(
                plan.exit_offset() >= neg_third && plan.exit_offset() <= third,
                "seg {seg} exit_offset {} out of [-1/3, 1/3]",
                plan.exit_offset()
            );

            let (s_start, s_end) = plan
                .audio_samples(entry_offset, CONTINUATION_AUDIO_SAMPLE_RATE)
                .unwrap();
            assert!(s_end > s_start);
            total_delivered_frames += u64::from(plan.delivered_frames());
            total_delivered_samples += (s_end - s_start) as u64;

            // At every single join, cumulative audio drift vs picture clock is <= 1/3 tick (<= 267 samples)!
            let ideal_samples =
                (total_delivered_frames as f64) * (f64::from(CONTINUATION_AUDIO_SAMPLE_RATE) / f64::from(H3_FPS));
            let drift_samples = (total_delivered_samples as f64 - ideal_samples).abs();
            assert!(
                drift_samples <= (f64::from(SAMPLES_PER_TICK) / 3.0) + 1.0,
                "seg {seg} cumulative drift {drift_samples} samples exceeded 1/3 tick!"
            );

            // Streamed DeliveredFrames check matches plan exactly!
            let mut tracker = DeliveredFrames::new(plan);
            let mut rem = plan.sample_frames();
            while rem > 0 {
                let step = rem.min(17);
                let _ = tracker.push_range(step);
                rem -= step;
            }
            assert_eq!(tracker.finish().unwrap(), plan.delivered_frames());

            entry_offset = plan.exit_offset();
        }

        // At the end of segment 9 (successor = NONE), exit_offset == 0 and total A/V drift is < 1 sample!
        assert_eq!(entry_offset, Rational::ZERO);
        let final_ideal =
            (total_delivered_frames as f64) * (f64::from(CONTINUATION_AUDIO_SAMPLE_RATE) / f64::from(H3_FPS));
        assert!(
            (total_delivered_samples as f64 - final_ideal).abs() < 1.0,
            "final 10-segment cumulative A/V drift must be < 1 sample, got {} vs {}",
            total_delivered_samples,
            final_ideal
        );
    }

    #[test]
    fn retake_plan_clean_cut_vs_continuous_suffix_and_shot_change_detector() {
        // 1. Clean-cut branch (`cut = Some(120)` within 17 frames of `end = 115`):
        // `suffix = false`, `cut = true`, `last_frame_anchor = None`, tail >= 4.
        let cut_plan = RetakePlan::plan(39, 115, 362, true, Some(120)).unwrap();
        assert!(!cut_plan.suffix);
        assert!(cut_plan.cut);
        assert_eq!(cut_plan.start, 39); // 17*2 + 5 = 39
        assert_eq!(cut_plan.end, 120);
        assert_eq!(cut_plan.last_frame_anchor, None);
        let cut_segs = cut_plan.segment_plans(true).unwrap();
        assert_eq!(cut_segs.len(), 1);
        assert_eq!(cut_segs[0].carried, Carry { frames: 22, audio: true });
        assert_eq!(cut_segs[0].suffix, Carry::NONE);
        assert!(cut_segs[0].tail >= RETAKE_TAIL_FRAMES);

        // 2. Continuous-suffix branch (`cut = None`):
        // `suffix = true`, `39` frames (`12` latents) + 1 s sound held on last 12 target latents,
        // plus `last_frame_anchor = Some(end + 39)`!
        let suf_plan = RetakePlan::plan(39, 120, 362, true, None).unwrap();
        assert!(suf_plan.suffix);
        assert!(!suf_plan.cut);
        assert_eq!(suf_plan.start, 39);
        // Phased end snaps up to multiple of 17: ceil(120/17)*17 = 136; 136 - 39 = 97 >= 63.
        assert_eq!(suf_plan.end, 136);
        assert_eq!(suf_plan.last_frame_anchor, Some(136 + RETAKE_SUFFIX_FRAMES));
        let suf_segs = suf_plan.segment_plans(true).unwrap();
        assert_eq!(suf_segs.len(), 1);
        assert_eq!(suf_segs[0].carried, Carry { frames: 22, audio: true });
        assert_eq!(suf_segs[0].suffix, Carry { frames: 39, audio: true });
        // Sample is exact: 22 + 97 + 39 = 158 = 17*9 + 5!
        assert_eq!(suf_segs[0].sample_frames(), 22 + 97 + 39);
        assert_eq!(video_tokens(suf_segs[0].sample_frames()), 47);

        // 3. Multi-segment retake (> 340 frames) chains segments with suffix ONLY on the last!
        let long_retake = RetakePlan::plan(39, 500, 700, true, None).unwrap();
        assert!(long_retake.lengths.len() >= 2);
        let long_segs = long_retake.segment_plans(true).unwrap();
        for (i, s) in long_segs.iter().enumerate() {
            if i + 1 < long_segs.len() {
                assert_eq!(s.suffix, Carry::NONE);
                assert_eq!(s.successor, Carry { frames: 22, audio: true });
            } else {
                assert_eq!(s.suffix, Carry { frames: 39, audio: true });
                assert_eq!(s.successor, Carry::NONE);
            }
        }

        // 4. Shot-change detector detects a hard cut at frame 10 and ignores a 1-frame flash at frame 20!
        let (h, w) = (64, 64);
        let dark = vec![20u8; h * w * 3];
        let bright = vec![220u8; h * w * 3];
        let mut seq: Vec<&[u8]> = Vec::new();
        for f in 0..30 {
            if f < 10 {
                seq.push(&dark);
            } else if f == 20 {
                // Single-frame flash back to dark must be rejected by FLASH=4 persistence check!
                seq.push(&dark);
            } else {
                seq.push(&bright);
            }
        }
        let cuts = detect_shot_changes(&seq, h, w).unwrap();
        assert_eq!(cuts, vec![10]);
    }
}
