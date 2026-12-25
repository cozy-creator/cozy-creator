//! Zero-roundtrip MiniMax-H3 motion continuation (`AVContext` schema v1 via
//! [`strassen::adapter::SafetensorsArchive`] + [`strassen_model::encode_f32_safetensors`],
//! `ContinuationPlan`, double-form `align_context_rows` + `unprotect_carried`) and range redo
//! (`RetakePlan` + shot-change detector).
//!
//! Matches `packages/minimax-h3/minimax_h3/{continuation,retake}.py` verbatim.

use std::collections::BTreeMap;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use strassen::DType;
use strassen::adapter::SafetensorsArchive;
use strassen_media::fit::{DeliveredFrameSlicer, FrameGrid};
pub use strassen_media::rational::Rational;
use strassen_model::encode_f32_safetensors;

use crate::ref2va::Ref2VaPackedPlan;
use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_HOP_LENGTH, H3_AUDIO_LATENTS_PER_SECOND, H3_AUDIO_SAMPLING_RATE,
    H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_FPS, H3_FRAMES_PER_CHUNK,
    H3_LATENTS_PER_CHUNK, H3_MAX_FRAMES, H3_MIN_FRAMES, H3_VAE_SPATIAL_COMPRESSION,
    MinimaxH3Error, Result,
};

pub const CONTEXT_SCHEMA: &str = "cozy.minimax-h3.av-context/1";
pub const CONTEXT_FRAMES: [u32; 3] = [22, 39, 56];
pub const CONTEXT_LATENT_FRAMES: [usize; 3] = [7, 12, 17];
pub const AUDIO_FRAMES: u32 = H3_FPS;
pub const AUDIO_TICKS: usize = H3_AUDIO_LATENTS_PER_SECOND as usize;
pub const AUDIO_TICKS_PER_S: u32 = H3_AUDIO_LATENTS_PER_SECOND;
pub const SAMPLES_PER_TICK: u32 = H3_AUDIO_HOP_LENGTH;
pub const MAX_CONTEXT_BYTES: usize = 16 << 20;
pub const MAX_CONTEXT_HEADER_BYTES: usize = 65_536;
pub const MAX_PROVENANCE_BYTES: usize = 16_384;
pub const MAX_CONTEXT_PIXELS: u32 = H3_DEFAULT_WIDTH * H3_DEFAULT_HEIGHT * 5 / 4;
pub const VIDEO_LATENT_CHANNELS: usize = 24;
pub const AUDIO_LATENT_CHANNELS: usize = 32;

pub const RETAKE_PREFIX_FRAMES: u32 = 22;
pub const RETAKE_SUFFIX_FRAMES: u32 = 39;
pub const RETAKE_SNAP_FRAMES: u32 = H3_FRAMES_PER_CHUNK;
pub const RETAKE_TAIL_FRAMES: u32 = 4;
pub const RETAKE_FLASH_FRAMES: usize = 4;
const RETAKE_MOST_NEW: u32 = H3_MAX_FRAMES - RETAKE_PREFIX_FRAMES;
const RETAKE_LEAST_NEW: u32 = H3_MIN_FRAMES - RETAKE_PREFIX_FRAMES;

const H3_FRAME_GRID: FrameGrid = FrameGrid::new(
    H3_FRAMES_PER_CHUNK,
    H3_LATENTS_PER_CHUNK,
    H3_MIN_FRAMES,
    H3_MAX_FRAMES,
);
const H3_TICKS_PER_FRAME: Rational = Rational::from_ratio_const(5, 3);

fn refuse_continuation(msg: impl Into<String>) -> MinimaxH3Error {
    MinimaxH3Error::InvalidRequest(msg.into())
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
        H3_FRAME_GRID.snap_up(self.prefix_frames() + self.frames + self.cut_tail())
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
        let picture = H3_TICKS_PER_FRAME * Rational::from_int(i64::from(self.delivery_end()));
        if !self.successor.audio {
            return picture;
        }
        let cap = i64::from(audio_ticks(self.sample_frames()));
        Rational::from_int(cap.min(picture.ceil()))
    }

    /// Exact offset where the carried second of sound ends past the picture join:
    /// `sound_end - (5/3) * delivery_end ∈ [-1/3, +1/3]` ticks.
    pub fn exit_offset(&self) -> Rational {
        self.sound_end() - H3_TICKS_PER_FRAME * Rational::from_int(i64::from(self.delivery_end()))
    }

    /// Delivered audio sample slice `[start_sample, end_sample)` at `sample_rate`.
    pub fn audio_samples(&self, entry: Rational, sample_rate: u32) -> Result<(usize, usize)> {
        let entry_adj = if self.carried.audio {
            entry
        } else {
            Rational::ZERO
        };
        let start =
            H3_TICKS_PER_FRAME * Rational::from_int(i64::from(self.prefix_frames())) + entry_adj;
        if start < Rational::ZERO {
            return Err(refuse_continuation(
                "carried sound ends before this segment begins",
            ));
        }
        Ok(Rational::audio_sample_range(
            start,
            self.sound_end(),
            sample_rate,
            AUDIO_TICKS_PER_S,
        )?)
    }
}

// ============================================================================
// Provenance & `AVContext` v3 + Safetensors Codec (`SafetensorsArchive`, <= 16 MiB)
// ============================================================================

/// Model provenance recorded inside `AVContext` safetensors metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderProvenance {
    pub model_manifest: String,
    #[serde(default)]
    pub turbo_lora_manifest: String,
}

fn is_sha256_manifest(raw: &str) -> bool {
    raw.strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

impl RenderProvenance {
    pub fn new(
        model_manifest: impl Into<String>,
        turbo_lora_manifest: impl Into<String>,
    ) -> Result<Self> {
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AVContextVideo {
    pub shape: [usize; 5],
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AVContextAudio {
    pub shape: [usize; 2],
    pub data: Vec<f32>,
}

/// Zero-roundtrip carried AV latents (`cozy.minimax-h3.av-context/1`, ≤16 MiB safetensors).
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
            if self.canvas().is_none_or(|(h, w)| !carries(h, w)) {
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
        let third = Rational::from_ratio_const(1, 3);
        if !self.audio_offset.is_on_bounded_grid(3, third)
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

    /// Encode this `AVContext` to standard Safetensors bytes (`cozy.minimax-h3.av-context/1`, ≤16 MiB).
    pub fn encode_safetensors(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut meta = BTreeMap::new();
        meta.insert("schema".to_owned(), CONTEXT_SCHEMA.to_owned());
        meta.insert("audio_offset".to_owned(), self.audio_offset.to_string());
        meta.insert("provenance".to_owned(), self.provenance.clone());
        let mut tensors: Vec<(&str, &[usize], &[f32])> = Vec::with_capacity(2);
        if let Some(ref v) = self.video {
            tensors.push(("video", &v.shape[..], &v.data[..]));
        }
        if let Some(ref a) = self.audio {
            tensors.push(("audio", &a.shape[..], &a.data[..]));
        }
        encode_f32_safetensors(&meta, &tensors, MAX_CONTEXT_BYTES)
            .map_err(|e| refuse_continuation(e.to_string()))
    }

    /// Decode and strictly validate an `AVContext` v3 safetensors payload via [`SafetensorsArchive`].
    pub fn decode_safetensors(data: &[u8]) -> Result<Self> {
        if data.len() < 8 || data.len() > MAX_CONTEXT_BYTES {
            return Err(refuse_continuation(
                "context carrier is absent or exceeds its 16 MiB bound",
            ));
        }
        let archive =
            SafetensorsArchive::from_bytes_with_max_header(data, MAX_CONTEXT_HEADER_BYTES as u64)
                .map_err(|e| refuse_continuation(format!("invalid context safetensors: {e}")))?;
        let schema = archive.metadata_str("schema").unwrap_or("");
        if schema != CONTEXT_SCHEMA {
            return Err(refuse_continuation(format!(
                "context schema {schema:?} does not match expected {CONTEXT_SCHEMA:?}"
            )));
        }
        let offset_str = archive
            .metadata_str("audio_offset")
            .ok_or_else(|| refuse_continuation("context metadata missing audio_offset"))?;
        let audio_offset = Rational::from_str(offset_str)?;
        let provenance = archive
            .metadata_str("provenance")
            .ok_or_else(|| refuse_continuation("context metadata missing provenance"))?
            .to_owned();

        let mut video = None;
        let mut audio = None;
        for view in archive.iter() {
            if view.dtype != DType::F32 {
                return Err(refuse_continuation(format!(
                    "context tensor {:?} must be F32, got {}",
                    view.name, view.dtype
                )));
            }
            let vals = view
                .to_f32_vec()
                .map_err(|e| refuse_continuation(format!("decode context {:?}: {e}", view.name)))?;
            match view.name {
                "video" => {
                    let shape: [usize; 5] = view
                        .shape
                        .try_into()
                        .map_err(|_| refuse_continuation("context video must be rank-5"))?;
                    video = Some(AVContextVideo { shape, data: vals });
                }
                "audio" => {
                    let shape: [usize; 2] = view
                        .shape
                        .try_into()
                        .map_err(|_| refuse_continuation("context audio must be rank-2"))?;
                    audio = Some(AVContextAudio { shape, data: vals });
                }
                other => {
                    return Err(refuse_continuation(format!(
                        "context holds unexpected tensor {other:?}"
                    )));
                }
            }
        }
        Self::new(video, audio, audio_offset, provenance)
    }
}

/// Slice a successor's [`AVContext`] directly from a segment's denoised normalized latents
/// (`continuation.py::export_context`), enforcing `(total_latents - T_carry) % 5 == 0`.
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
            out.extend_from_slice(&video[(ch * total + t_start) * hw..(ch * total + total) * hw]);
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
        if sound_end.den() != 1 {
            return Err(refuse_continuation(
                "carried audio sound_end must land on an integer tick",
            ));
        }
        let end = sound_end.num() as usize;
        if end < AUDIO_TICKS || end > want_ticks {
            return Err(refuse_continuation(
                "carried audio window out of sampled range",
            ));
        }
        let start = end - AUDIO_TICKS;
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

fn shift_rotary_times(position_ids: &mut [[f64; 3]], indices: &[usize], target_t: f64) {
    if let Some(&first_idx) = indices.first() {
        let delta = target_t - position_ids[first_idx][0];
        for &packed_idx in indices {
            position_ids[packed_idx][0] += delta;
        }
    }
}

/// Shift carried context rows (and optional retake suffix rows) onto this clip's target rotary
/// timeline (`continuation.py::align_context_rows`).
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
        shift_rotary_times(
            &mut plan.position_ids,
            &plan.video_indices[targets - held - count..targets - held],
            origin,
        );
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
        let at_idx = targets + (total_lat - suf_frames_lat) * per_frame;
        if at_idx >= plan.video_indices.len() {
            return Err(refuse_continuation(
                "suffix alignment target frame out of range",
            ));
        }
        let at_t = plan.position_ids[plan.video_indices[at_idx]][0];
        shift_rotary_times(
            &mut plan.position_ids,
            &plan.video_indices[targets - held..targets],
            at_t,
        );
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
        let ticks = H3_TICKS_PER_FRAME
            * Rational::from_int(i64::from(context.carry().head_frames()))
            + context.audio_offset
            - Rational::from_int(AUDIO_TICKS as i64);
        shift_rotary_times(
            &mut plan.position_ids,
            &plan.audio_indices[sounds - later - count..sounds - later],
            origin + ticks.to_f64(),
        );
    }

    if let Some(suf) = suffix
        && later > 0
    {
        if later > sounds {
            return Err(refuse_continuation(
                "suffix packed sound geometry is inconsistent",
            ));
        }
        let ticks = H3_TICKS_PER_FRAME
            * Rational::from_int(i64::from(sample_frames) - i64::from(suf.carry().frames))
            + suf.audio_offset;
        shift_rotary_times(
            &mut plan.position_ids,
            &plan.audio_indices[sounds - later..sounds],
            origin + ticks.to_f64(),
        );
    }
    Ok(())
}

/// Permute carried picture rows (and optional retake suffix picture rows) out of `protected_prefix`
/// right before the first target video row (`reference_rows.py::unprotect_carried`).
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
        let moved = plan.unprotect_video_run(conditions - held, held)?;
        plan.carried_video_rows += moved;
        moved
    } else {
        0
    };
    let moved_ctx = if count > 0 && count + held <= conditions {
        let moved = plan.unprotect_video_run(conditions - held - count, count)?;
        plan.carried_video_rows += moved;
        moved
    } else {
        0
    };
    Ok(moved_suf + moved_ctx)
}

/// Streaming frame-chunk delivery slicer matching `continuation.py::DeliveredFrames`.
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

    fn slicer(&self) -> DeliveredFrameSlicer {
        DeliveredFrameSlicer {
            prefix_frames: self.plan.prefix_frames(),
            delivery_end: self.plan.delivery_end(),
            sample_frames: self.plan.sample_frames(),
            seen: self.seen,
            delivered: self.delivered,
        }
    }

    pub fn push_range(&mut self, chunk_frames: u32) -> std::ops::Range<usize> {
        let mut slicer = self.slicer();
        let range = slicer.push_range(chunk_frames);
        self.seen = slicer.seen;
        self.delivered = slicer.delivered;
        range
    }

    pub fn finish(&self) -> Result<u32> {
        self.slicer().finish().map_err(|_| {
            refuse_continuation(
                "completed continuation decode differs from its sampled/delivered frame plan",
            )
        })
    }
}

// ============================================================================
// `RetakePlan` & Shot-Change Detection (`retake.py`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetakePlan {
    pub start: u32,
    pub end: u32,
    pub suffix: bool,
    pub cut: bool,
    pub lengths: Vec<u32>,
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
    /// Compute the exact retake window for `[start, end)` inside a take of `length` frames.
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
            H3_FRAME_GRID.snap_down(start, 1)
        } else {
            start.max(RETAKE_PREFIX_FRAMES)
        };
        if a >= length {
            return Err(refuse_continuation(format!(
                "retake start ({a}) must precede take length ({length})"
            )));
        }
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
            let rem =
                (12 + H3_FRAMES_PER_CHUNK - (span % H3_FRAMES_PER_CHUNK)) % H3_FRAMES_PER_CHUNK;
            a + span + rem
        };

        let least = H3_MIN_FRAMES - RETAKE_PREFIX_FRAMES - RETAKE_SUFFIX_FRAMES;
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
                lengths: split_retake_segments(
                    length - a,
                    1,
                    RETAKE_MOST_NEW - RETAKE_TAIL_FRAMES,
                ),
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
            plans.push(ContinuationPlan::new(
                frames, carried, successor, suffix, tail,
            )?);
        }
        Ok(plans)
    }
}

/// Detect shot-change frame indices via `strassen_media::mux::detect_shot_cuts`.
pub fn detect_shot_changes(frames: &[&[u8]], height: usize, width: usize) -> Result<Vec<usize>> {
    strassen_media::mux::detect_shot_cuts(frames, width as u32, height as u32)
        .map_err(|e| refuse_continuation(e.to_string()))
}

pub const CONTINUATION_AUDIO_SAMPLE_RATE: u32 = H3_AUDIO_SAMPLING_RATE;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_drift_alignment_and_retake_plan_invariants() {
        let seg0 = ContinuationPlan::new(
            124,
            Carry::new(0, false).unwrap(),
            Carry::new(22, true).unwrap(),
            Carry::new(0, false).unwrap(),
            0,
        )
        .unwrap();
        let seg_next = ContinuationPlan::new(
            124,
            Carry::new(22, true).unwrap(),
            Carry::new(22, true).unwrap(),
            Carry::new(0, false).unwrap(),
            0,
        )
        .unwrap();
        let mut entry = Rational::ZERO;
        let mut total_frames = 0u64;
        let mut total_samples = 0usize;
        for idx in 0..10 {
            let p = if idx == 0 { &seg0 } else { &seg_next };
            let (s, e) = p
                .audio_samples(entry, CONTINUATION_AUDIO_SAMPLE_RATE)
                .unwrap();
            assert!(e > s);
            total_samples += e - s;
            total_frames += u64::from(p.delivered_frames());
            let exit = p.exit_offset();
            let third = Rational::new(1, 3).unwrap();
            assert!(
                exit >= -third && exit <= third,
                "segment {idx} exit_offset {exit:?} drifted outside [-1/3, +1/3] ticks"
            );
            entry = exit;
        }
        let expected_samples =
            ((total_frames as f64) * f64::from(CONTINUATION_AUDIO_SAMPLE_RATE) / 24.0).round()
                as usize;
        assert!(
            total_samples.abs_diff(expected_samples) <= 800,
            "10-segment cumulative A/V drift exceeded 1 tick: got {total_samples} vs expected {expected_samples}"
        );

        let sample_total = seg_next.sample_frames();
        let expected_delivered = seg_next.delivered_frames();
        let mut del = DeliveredFrames::new(seg_next);
        let r0 = del.push_range(30);
        assert_eq!(r0, 22..30, "first 22 carried frames must not be re-delivered");
        let r1 = del.push_range(sample_total - 30);
        assert_eq!(r1.len() + r0.len(), expected_delivered as usize);
        assert_eq!(del.finish().unwrap(), expected_delivered);

        let retake = RetakePlan::plan(120, 240, 362, false, None).unwrap();
        let segs = retake.segment_plans(true).unwrap();
        assert!(!segs.is_empty());
        for seg in &segs {
            seg.validate().unwrap();
        }
        assert!(RetakePlan::plan(362, 400, 362, false, None).is_err());
    }

    #[test]
    fn av_context_safetensors_roundtrip_and_strict_validation() {
        let vid = AVContextVideo {
            shape: [1, VIDEO_LATENT_CHANNELS, 7, 2, 2],
            data: vec![0.25_f32; VIDEO_LATENT_CHANNELS * 7 * 4],
        };
        let aud = AVContextAudio {
            shape: [2 * AUDIO_TICKS, AUDIO_LATENT_CHANNELS],
            data: vec![-0.5_f32; 2 * AUDIO_TICKS * AUDIO_LATENT_CHANNELS],
        };
        let ctx = AVContext::new(
            Some(vid),
            Some(aud),
            Rational::new(1, 3).unwrap(),
            r#"{"model_manifest":"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        )
        .unwrap();
        let encoded = ctx.encode_safetensors().unwrap();
        let decoded = AVContext::decode_safetensors(&encoded).unwrap();
        assert_eq!(decoded, ctx);

        // Unexpected tensor name must be refused loudly.
        let mut meta = BTreeMap::new();
        meta.insert("schema".to_owned(), CONTEXT_SCHEMA.to_owned());
        meta.insert("audio_offset".to_owned(), "0".to_owned());
        meta.insert("provenance".to_owned(), "ok".to_owned());
        let bad = encode_f32_safetensors(
            &meta,
            &[("extra", &[1][..], &[1.0][..])],
            MAX_CONTEXT_BYTES,
        )
        .unwrap();
        assert!(AVContext::decode_safetensors(&bad).is_err());
    }
}
