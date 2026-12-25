//! Pure-Rust typed request normalization, prompt formatting, and canvas/frame geometry for
//! **MiniMax-H3** (`_/minimax-h3`: `generate`, `edit`, `retake`, `upscale`, `fl2va_segment`,
//! `ref2va_segment`, `regenerate_shot`) and **Orbit** (`_/orbit`: `orbit`).
//!
//! ZERO raw request JSON parsing — Calcifer and `cozy-runtime` decode and stage-resolve
//! all `#[derive(ModelInputs)]` structs once at the runtime boundary (`Owner decision 2026-12-22`,
//! `cr-455`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use cozy_model_catalog::models::minimax_h3::{
    EditInput, Fl2vaSegmentInput, GenerateInput, Ref2vaSegmentInput, RegenerateShotInput,
    RetakeInput, UpscaleInput,
};
use cozy_model_catalog::models::orbit::OrbitInput;
use cozy_plugin_spec::{AspectRatio, MediaKind, StagedMedia};
use strassen::adapter::{AttentionBackend, InferenceProfile, SparseAttentionSchedule};
use strassen::{DenoiseGeometry, Error, Result};
use strassen_media::fit::{FrameGrid, SizeRule, resample_frame_count_at_fps};
use strassen_media::mux::Mp4Reader;
use strassen_model::{
    EntrypointPrepareHints, ModelError, Result as ModelResult, parse_positive_canvas_pair,
    parse_quality_profile, validate_time_range,
};
use tensorfs::sha256::hex_digest;

use crate::continuation::{AVContext, Carry, RETAKE_PREFIX_FRAMES};
use crate::orbit::{
    ORBIT_GENERATED_FRAMES, ORBIT_LOOP_FRAMES, ORBIT_LORA_REF, OrbitLoopMode,
    OrbitOrchestrationPlan, orbit_metadata_json, plan_orbit_turn,
};
use crate::plates::{PlateMode, inject_plate_trigger};
use crate::prompt_format::{
    self as h3_prompt, PromptReference, PromptReferenceKind, SegmentCallOptions,
};
use crate::ref2va::{RefKind, clip_canvas_size, validate_reference_policy, within_ratio};
use crate::upscale::{H3_UPSCALE_STARTS, UpscalePreset, UpscaleResolution};
use crate::{
    CanvasSize, H3_AUDIO_CHANNELS, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH,
    H3_FPS, H3_FRAMES_PER_CHUNK, H3_LATENTS_PER_CHUNK, H3_MAX_DURATION_S, H3_MAX_FRAMES,
    H3_MIN_DURATION_S, H3_MIN_FRAMES, MinimaxH3Variant, align_num_frames,
    audio_latent_num_frames, frames_for_duration, resolve_canvas_size, video_latent_num_frames,
};

/// MiniMax-H3 blocks that always run dense (never sparse Sol).
pub const H3_DENSE_LAYERS: &[usize] = &[0, 1];

/// Canonical MiniMax-H3 Turbo Sol sparse schedule (`4+4` Fast / `2+6` Aggressive).
pub const fn h3_turbo_sparse_schedule(profile: InferenceProfile) -> SparseAttentionSchedule {
    let dense_first_steps = match profile {
        InferenceProfile::Aggressive => 2,
        _ => 4,
    };
    SparseAttentionSchedule {
        dense_first_steps,
        dense_last_steps: 0,
        tau_x100: 100,
        dense_layers: H3_DENSE_LAYERS,
        outlier_layers: &[],
    }
}

/// Canonical MiniMax-H3 Regular Sol sparse schedule (`10+20` Fast / `6+24` Aggressive).
pub const fn h3_regular_sparse_schedule(profile: InferenceProfile) -> SparseAttentionSchedule {
    let dense_first_steps = match profile {
        InferenceProfile::Aggressive => 6,
        _ => 10,
    };
    SparseAttentionSchedule {
        dense_first_steps,
        dense_last_steps: 0,
        tau_x100: 100,
        dense_layers: H3_DENSE_LAYERS,
        outlier_layers: &[],
    }
}

/// Canonical MiniMax-H3 2K upscale Sol sparse schedule (`1+rest` Fast / `0+all tau=1.75` Aggressive).
pub const fn h3_upscale_sparse_schedule(profile: InferenceProfile) -> SparseAttentionSchedule {
    let (dense_first_steps, tau_x100) = match profile {
        InferenceProfile::Aggressive => (0, 175),
        _ => (1, 100),
    };
    SparseAttentionSchedule {
        dense_first_steps,
        dense_last_steps: 0,
        tau_x100,
        dense_layers: H3_DENSE_LAYERS,
        outlier_layers: &[],
    }
}

pub const H3_DEFAULT_DURATION_S: u32 = 5;
pub const H3_DEFAULT_FULL_STEPS: usize = 30;
pub const H3_DEFAULT_TURBO_STEPS: usize = 8;
pub const H3_DEFAULT_REF_IMAGE_SHORT_EDGE: u32 = 1024;
pub const H3_UPSCALE_DEFAULT_STRENGTH: f64 = 0.7;

const H3_FRAME_GRID: FrameGrid = FrameGrid::new(
    H3_FRAMES_PER_CHUNK,
    H3_LATENTS_PER_CHUNK,
    H3_MIN_FRAMES,
    H3_MAX_FRAMES,
);

/// Input media source carried in a prepared MiniMax-H3 request.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    Ref { field: String, value: String },
    Staged(PathBuf),
    /// First visible RGB frame of this edit's aligned guide. Resolved once at decode time.
    PlateOpening,
    InlineRgb {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    InlineAudio {
        left: Vec<f32>,
        right: Vec<f32>,
        sample_rate: u32,
    },
    InlineBytes(Vec<u8>),
}

impl MediaSource {
    pub fn from_staged_media(field: &str, media: &StagedMedia) -> Self {
        match media.resolved().and_then(|r| r.path()) {
            Some(path) => Self::Staged(path.to_path_buf()),
            None => Self::Ref {
                field: field.to_owned(),
                value: media.id().to_owned(),
            },
        }
    }

    pub fn from_opt_staged(field: &str, media: Option<&StagedMedia>) -> Option<Self> {
        media.map(|m| Self::from_staged_media(field, m))
    }

    pub fn probe_image_dimensions(&self) -> Option<(u32, u32)> {
        match self {
            Self::InlineRgb { width, height, .. } => {
                (*width > 0 && *height > 0).then_some((*width, *height))
            }
            Self::Staged(path) => strassen_media::probe_file(path)
                .and_then(|h| (h.width > 0 && h.height > 0).then_some((h.width, h.height))),
            _ => None,
        }
    }

    pub fn probe_video_dimensions(&self) -> Option<(u32, u32)> {
        match self {
            Self::Staged(path) => Mp4Reader::probe(path)
                .ok()
                .and_then(|p| (p.width > 0 && p.height > 0).then_some((p.width, p.height))),
            _ => None,
        }
    }

    /// A video's frames and its frame rate.
    fn video_frames(&self) -> Option<(usize, f64)> {
        let Self::Staged(path) = self else { return None };
        let frames = Mp4Reader::video_frame_times(path).ok()?.len();
        Some((frames, Mp4Reader::probe(path).ok()?.fps())).filter(|(frames, fps)| *frames > 0 && *fps > 0.0)
    }

    /// A video's frames on H3's 24 fps clock.
    pub fn video_frames_at_24fps(&self) -> Option<usize> {
        let (frames, fps) = self.video_frames()?;
        resample_frame_count_at_fps(frames, fps, H3_FPS)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct H3ReferenceInput {
    pub kind: RefKind,
    pub source: MediaSource,
    pub has_audio: Option<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationRequest {
    pub source: MediaSource,
    pub carry_frames: u32,
    pub carry_audio: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetakeRequest {
    pub start_s: f64,
    pub end_s: f64,
    pub source_video: Option<MediaSource>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PickupRequest {
    pub take_video: Option<MediaSource>,
    /// Where the new part starts, on the take's clock.
    pub start_s: f64,
    pub carry_frames: u32,
    /// Whether the result is the take up to there and the new part, or the new part alone.
    pub joined: bool,
}

impl PickupRequest {
    /// A pickup at `out_frame`, counted in the take's own frames, and what it carries in. `latents` are the
    /// take's end, so a pickup before it goes on from the video's own frames there.
    fn new(
        take_video: Option<MediaSource>,
        latents: Option<MediaSource>,
        out_frame: u32,
        carry: Carry,
        joined: bool,
    ) -> ModelResult<(Self, Option<ContinuationRequest>)> {
        let mut carry_frames = carry.frames;
        let (frames, fps) = (take_video.as_ref())
            .and_then(MediaSource::video_frames)
            .unwrap_or((out_frame as usize, f64::from(H3_FPS)));
        let continuation = latents.filter(|_| out_frame as usize >= frames).map(|source| {
            ContinuationRequest { source, carry_frames, carry_audio: carry.audio }
        });
        if let Some(ContinuationRequest { source: MediaSource::Staged(path), .. }) = &continuation {
            let bytes = std::fs::read(path).map_err(|e| {
                ModelError::InvalidInput(format!("couldn't read the take's latents: {e}"))
            })?;
            carry_frames = AVContext::decode_safetensors(&bytes)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
                .carry()
                .head_frames();
        }
        let start_s = (out_frame as usize).min(frames) as f64 / fps;
        if start_s * f64::from(H3_FPS) < 1.0 {
            return Err(ModelError::InvalidInput(format!("a pickup at frame {out_frame} has nothing to go on from")));
        }
        let joined = joined && take_video.is_some();
        Ok((Self { take_video, start_s, carry_frames, joined }, continuation))
    }
}

/// Audio handling policy for MiniMax-H3 video generation and editing (`cr-609`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3AudioMode {
    /// Synthesize synchronized audio through the joint A/V DiT and Audio VAE.
    #[default]
    Generate,
    /// Skip audio generation and Audio VAE completely; preserve the source/reference video's
    /// original soundtrack verbatim (or emit video-only when the source has no audio track).
    Original,
    /// Skip audio generation and Audio VAE completely; emit a video-only MP4 with no audio track.
    Mute,
}

impl H3AudioMode {
    pub fn parse(raw: &str) -> ModelResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "generate" => Ok(Self::Generate),
            "original" => Ok(Self::Original),
            "mute" | "none" | "off" => Ok(Self::Mute),
            other => Err(ModelError::InvalidInput(format!(
                "invalid `audio` mode {other:?}; expected `original`, `generate`, or `mute`"
            ))),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::Original => "original",
            Self::Mute => "mute",
        }
    }

    #[inline]
    pub const fn generates_audio(self) -> bool {
        matches!(self, Self::Generate)
    }

    #[inline]
    pub const fn preserves_original_audio(self) -> bool {
        matches!(self, Self::Original)
    }
}

/// Normalized, validated MiniMax-H3 video+audio generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimaxH3Request {
    pub prompt: String,
    pub effective_prompt: String,
    pub references: Vec<H3ReferenceInput>,
    pub first_frame: Option<MediaSource>,
    pub last_frame: Option<MediaSource>,
    pub plate: Option<PlateMode>,
    pub guide_video: Option<MediaSource>,
    pub has_ref_anchor: bool,
    pub continuation: Option<ContinuationRequest>,
    pub pickup: Option<PickupRequest>,
    pub retake: Option<RetakeRequest>,
    pub turbo: bool,
    pub audio_mode: H3AudioMode,
    pub duration_s: u32,
    pub num_frames: u32,
    pub explicit_duration: bool,
    pub width: u32,
    pub height: u32,
    pub aspect_ratio: Option<String>,
    pub explicit_dimensions: bool,
    pub steps: usize,
    pub seed: u64,
    pub export_av_context: bool,
    pub successor_carry_frames: u32,
    pub successor_carry_audio: bool,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    pub warnings: Vec<String>,
}

pub(crate) fn resolve_plate_default_frames(guide_video: Option<&MediaSource>) -> (u32, u32) {
    if let Some(probed_frames) = guide_video.and_then(MediaSource::video_frames_at_24fps)
        && let Ok(probed_u32) = u32::try_from(probed_frames)
        && probed_u32 > 0
    {
        let aligned = H3_FRAME_GRID.align_clamped(probed_u32);
        let dur = (f64::from(probed_u32.min(H3_MAX_FRAMES)) / f64::from(H3_FPS))
            .round()
            .clamp(f64::from(H3_MIN_DURATION_S), f64::from(H3_MAX_DURATION_S))
            as u32;
        return (dur, aligned);
    }
    (H3_MAX_DURATION_S, H3_MAX_FRAMES)
}

/// Single authoritative frame, video-latent, and audio window shared across H3 admission,
/// guide video decode/resampling, audio decode/trimming, VAE encoding, and Ref2VA packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H3GuideWindow {
    pub target_frames: u32,
    pub guide_frames: u32,
    pub guide_video_latents: u32,
    pub target_video_latents: u32,
    pub guide_audio_latents: u32,
    pub guide_audio_rows: usize,
}

impl H3GuideWindow {
    pub fn resolve(
        requested_target_frames: u32,
        source_frames_24fps: Option<usize>,
        has_audio: bool,
    ) -> Self {
        let cap = H3_FRAME_GRID.align_clamped(requested_target_frames.max(H3_MIN_FRAMES));
        let (target_frames, guide_frames) = match source_frames_24fps.filter(|&n| n > 0) {
            Some(src_f) => {
                let src_u32 = u32::try_from(src_f).unwrap_or(u32::MAX);
                let target = H3_FRAME_GRID.align_clamped(src_u32).min(cap);
                (target, src_u32.min(target))
            }
            None => (cap, cap),
        };
        let target_video_latents =
            video_latent_num_frames(target_frames).unwrap_or(H3_LATENTS_PER_CHUNK);
        let guide_video_latents = if guide_frames <= 1 {
            1
        } else {
            guide_frames
                .div_ceil(H3_FRAMES_PER_CHUNK)
                .saturating_mul(H3_LATENTS_PER_CHUNK)
                .saturating_sub(crate::video_vae::TOKEN_DROP as u32)
                .clamp(1, target_video_latents)
        };
        let guide_audio_latents = if has_audio {
            audio_latent_num_frames(guide_frames).min(audio_latent_num_frames(target_frames))
        } else {
            0
        };
        let guide_audio_rows = (guide_audio_latents as usize) * (H3_AUDIO_CHANNELS as usize);
        Self {
            target_frames,
            guide_frames,
            guide_video_latents,
            target_video_latents,
            guide_audio_latents,
            guide_audio_rows,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H3ExecutionMode {
    T2va,
    Fl2va,
    Ref2va,
}

impl H3ExecutionMode {
    #[allow(clippy::too_many_arguments)]
    pub const fn resolve(
        has_references: bool,
        is_plate_edit: bool,
        has_guide_video: bool,
        has_continuation: bool,
        has_pickup: bool,
        has_retake: bool,
        has_first_frame: bool,
        has_last_frame: bool,
    ) -> Self {
        if has_references
            || is_plate_edit
            || has_guide_video
            || has_continuation
            || has_pickup
            || has_retake
        {
            Self::Ref2va
        } else if has_first_frame || has_last_frame {
            Self::Fl2va
        } else {
            Self::T2va
        }
    }

    pub const fn is_base_mode(self) -> bool {
        matches!(self, Self::T2va | Self::Fl2va)
    }

    pub const fn qwen3vl_mode_str(self) -> &'static str {
        match self {
            Self::T2va => "t2va",
            Self::Fl2va => "fl2va",
            Self::Ref2va => "ref2va",
        }
    }

    pub const fn target_trunk(self) -> MinimaxH3Variant {
        match self {
            Self::T2va | Self::Fl2va => MinimaxH3Variant::Fl2va,
            Self::Ref2va => MinimaxH3Variant::Ref2va,
        }
    }
}

pub(crate) fn resolve_canvas_from_media_dims(raw_w: u32, raw_h: u32) -> Option<(u32, u32)> {
    if raw_w == 0 || raw_h == 0 {
        return None;
    }
    let (cw, ch) = within_ratio(raw_w, raw_h);
    resolve_canvas_size(f64::from(cw), f64::from(ch))
        .ok()
        .map(|c| (c.width, c.height))
}

struct ParsedPromptRef {
    input: H3ReferenceInput,
    prompt_ref: PromptReference,
    always_include: bool,
}

fn inject_plate_trigger_preserving_sections(prompt: &str, mode: PlateMode) -> String {
    let trimmed = prompt.trim();
    if h3_prompt::starts_with_section_header(trimmed) {
        let injected = inject_plate_trigger(trimmed, mode);
        if injected == trimmed {
            trimmed.to_owned()
        } else {
            format!("{}\n\n{trimmed}", mode.prompt_trigger())
        }
    } else {
        inject_plate_trigger(prompt, mode)
    }
}

fn classify_media_kind(
    media_kind: MediaKind,
    image_ref_kind: PromptReferenceKind,
    is_anchor_video: bool,
) -> (RefKind, PromptReferenceKind, usize, &'static str, Option<bool>) {
    match media_kind {
        MediaKind::Image => (RefKind::Image, image_ref_kind, 0, "Image", Some(false)),
        MediaKind::Video => (
            RefKind::Video,
            if is_anchor_video {
                PromptReferenceKind::AnchorVideo
            } else {
                PromptReferenceKind::Video
            },
            1,
            "Video",
            None,
        ),
        MediaKind::Audio => (RefKind::Audio, PromptReferenceKind::Audio, 2, "Audio", Some(true)),
    }
}

fn resolved_media_kind(media: &StagedMedia) -> MediaKind {
    media
        .resolved()
        .map(|m| m.kind)
        .or_else(|| media.kind())
        .unwrap_or(MediaKind::Image)
}

fn parse_typed_prompt_references(
    refs: &[cozy_plugin_spec::PromptReference],
) -> Vec<ParsedPromptRef> {
    let mut out = Vec::with_capacity(refs.len());
    let mut dedup: BTreeSet<(String, u8, String)> = BTreeSet::new();
    let mut anon_counts = [0usize; 3];
    for (idx, r) in refs.iter().enumerate() {
        let is_edit = r
            .role
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("edit"));
        let image_kind = if is_edit {
            PromptReferenceKind::EditImage
        } else {
            PromptReferenceKind::from_image_asset_type(r.asset_type.as_deref().unwrap_or(""), false)
        };
        let (ref_kind, prompt_kind, slot_idx, prefix, has_audio) =
            classify_media_kind(resolved_media_kind(&r.media), image_kind, is_edit);
        let trimmed_name = r.name.trim();
        let (name, always_include) = if !trimmed_name.is_empty() {
            (trimmed_name.to_owned(), false)
        } else {
            anon_counts[slot_idx] += 1;
            (format!("{prefix} {}", anon_counts[slot_idx]), true)
        };
        if !dedup.insert((h3_prompt::name_key(&name), slot_idx as u8, r.media.id().to_owned())) {
            continue;
        }
        let source = MediaSource::from_staged_media(&format!("prompt.references.{idx}.file"), &r.media);
        let prompt_ref = PromptReference::new(name, prompt_kind)
            .with_description(r.description.as_deref().unwrap_or("").trim().to_owned());
        out.push(ParsedPromptRef {
            input: H3ReferenceInput {
                kind: ref_kind,
                source,
                has_audio,
            },
            prompt_ref,
            always_include,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn resolve_h3_dimensions(
    model_tag: &str,
    aspect_ratio_opt: Option<&AspectRatio>,
    fallback_wh: (u32, u32),
    canvas_wh: Option<(u32, u32)>,
    dim_overrides: (Option<u32>, Option<u32>),
    min_side: u32,
    warnings: Option<&mut Vec<String>>,
) -> ModelResult<(u32, u32, Option<String>, bool)> {
    let aspect_ratio = aspect_ratio_opt
        .map(|ar| ar.as_str().trim().to_owned())
        .filter(|s| !s.is_empty());
    let (default_w, default_h) = match aspect_ratio_opt {
        Some(ar) => {
            let canvas = resolve_canvas_size(ar.width_part(), ar.height_part())
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            (canvas.width, canvas.height)
        }
        None => fallback_wh,
    };
    let explicit_w = canvas_wh
        .map(|(w, _)| u64::from(w))
        .or_else(|| dim_overrides.0.map(u64::from));
    let explicit_h = canvas_wh
        .map(|(_, h)| u64::from(h))
        .or_else(|| dim_overrides.1.map(u64::from));
    if explicit_w == Some(0) || explicit_h == Some(0) {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }
    let explicit_dimensions =
        aspect_ratio.is_some() || explicit_w.is_some() || explicit_h.is_some();
    let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
        let rule = SizeRule::new(H3_CANVAS_MULTIPLE, min_side, 4096);
        let (w, h, warn) = rule.snap_explicit_size(
            explicit_w.unwrap_or(u64::from(default_w)),
            explicit_h.unwrap_or(u64::from(default_h)),
        );
        if let Some(msg) = warn {
            tracing::warn!(model = model_tag, "{msg}");
            if let Some(ws) = warnings {
                ws.push(msg);
            }
        }
        (w, h)
    } else {
        (default_w, default_h)
    };
    Ok((width, height, aspect_ratio, explicit_dimensions))
}

fn clamp_min_frames_with_warning(
    aligned: u32,
    request_desc: &str,
    warnings: &mut Vec<String>,
) -> u32 {
    if aligned < H3_MIN_FRAMES {
        warnings.push(format!(
            "requested {request_desc} is below MiniMax-H3's trained {H3_MIN_DURATION_S} s \
             minimum ({H3_MIN_FRAMES} frames); sampling {H3_MIN_FRAMES} frames"
        ));
        H3_MIN_FRAMES
    } else {
        aligned
    }
}

fn resolve_duration_and_frames(
    explicit_frames: Option<u32>,
    explicit_duration_s: Option<f64>,
    retake: Option<&RetakeRequest>,
    is_plate_edit: bool,
    guide_video: Option<&MediaSource>,
    warnings: &mut Vec<String>,
) -> ModelResult<(u32, u32, bool)> {
    let explicit_duration = explicit_frames.is_some() || explicit_duration_s.is_some();
    if let Some(raw_f) = explicit_frames {
        if raw_f == 0 {
            return Err(ModelError::InvalidInput(
                "`frames` must be a positive integer".into(),
            ));
        }
        let aligned = align_num_frames(raw_f).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        if aligned > H3_MAX_FRAMES {
            return Err(ModelError::InvalidInput(format!(
                "minimax-h3 single-pass generation supports at most {H3_MAX_DURATION_S} s \
                 ({H3_MAX_FRAMES} aligned frames), got {aligned} frames ({raw_f} requested); \
                 use `pickup` continuation for shots longer than {H3_MAX_DURATION_S} s"
            )));
        }
        let bounded = clamp_min_frames_with_warning(aligned, &format!("{raw_f} frames"), warnings);
        return Ok((bounded.div_ceil(H3_FPS).max(1), bounded, explicit_duration));
    }
    if let Some(raw_d) = explicit_duration_s {
        if !raw_d.is_finite() || raw_d <= 0.0 {
            return Err(ModelError::InvalidInput(
                "`duration_s` must be a positive finite number".into(),
            ));
        }
        let d = raw_d.round() as u32;
        if d == 0 || d > H3_MAX_DURATION_S {
            return Err(ModelError::InvalidInput(format!(
                "minimax-h3 single-pass `duration_s` must be in 1..={H3_MAX_DURATION_S} \
                 (got {d}); use `pickup` continuation for shots longer than {H3_MAX_DURATION_S} s"
            )));
        }
        let aligned = frames_for_duration(d).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let bounded = clamp_min_frames_with_warning(aligned, &format!("duration {d} s"), warnings);
        return Ok((d, bounded, explicit_duration));
    }
    if let Some(ret) = retake {
        let start_f = (ret.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (ret.end_s * f64::from(H3_FPS)).round() as u32;
        let span_f = end_f.saturating_sub(start_f).max(1);
        let est = align_num_frames(span_f.saturating_add(RETAKE_PREFIX_FRAMES))
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        if est > H3_MAX_FRAMES {
            return Err(ModelError::InvalidInput(format!(
                "minimax-h3 single-pass retake window [{:.2}s, {:.2}s] ({span_f} frames + \
                 {RETAKE_PREFIX_FRAMES} prefix) exceeds single-pass ceiling ({H3_MAX_FRAMES} \
                 frames / {H3_MAX_DURATION_S} s); narrow the retake range",
                ret.start_s, ret.end_s
            )));
        }
        let bounded = est.max(H3_MIN_FRAMES);
        return Ok((bounded.div_ceil(H3_FPS).max(1), bounded, false));
    }
    if is_plate_edit {
        let (dur, frames) = resolve_plate_default_frames(guide_video);
        return Ok((dur, frames, false));
    }
    let aligned = frames_for_duration(H3_DEFAULT_DURATION_S)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    Ok((H3_DEFAULT_DURATION_S, aligned, false))
}

struct StandardH3Plan {
    prompt: String,
    parsed_refs: Vec<ParsedPromptRef>,
    bound_count: usize,
    first_frame: Option<MediaSource>,
    last_frame: Option<MediaSource>,
    plate: Option<PlateMode>,
    guide_video: Option<MediaSource>,
    continuation: Option<ContinuationRequest>,
    pickup: Option<PickupRequest>,
    retake: Option<RetakeRequest>,
    explicit_frames: Option<u32>,
    explicit_duration_s: Option<f64>,
    aspect_ratio: Option<AspectRatio>,
    canvas_wh: Option<(u32, u32)>,
    dim_overrides: (Option<u32>, Option<u32>),
    requested_turbo: bool,
    explicit_steps: Option<i64>,
    audio_mode: H3AudioMode,
    quality: String,
    seed: u64,
    export_av_context: bool,
    successor_carry_frames: u32,
    successor_carry_audio: bool,
}

impl Default for StandardH3Plan {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            parsed_refs: Vec::new(),
            bound_count: 0,
            first_frame: None,
            last_frame: None,
            plate: None,
            guide_video: None,
            continuation: None,
            pickup: None,
            retake: None,
            explicit_frames: None,
            explicit_duration_s: None,
            aspect_ratio: None,
            canvas_wh: None,
            dim_overrides: (None, None),
            requested_turbo: true,
            explicit_steps: None,
            audio_mode: H3AudioMode::Generate,
            quality: String::new(),
            seed: 42,
            export_av_context: true,
            successor_carry_frames: 22,
            successor_carry_audio: true,
        }
    }
}

fn build_standard_h3_request(plan: StandardH3Plan) -> ModelResult<MinimaxH3Request> {
    let mut warnings = Vec::new();
    let mut guide_video = plan.guide_video;
    let anchor_ref_indices: Vec<usize> = plan
        .parsed_refs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.prompt_ref.kind == PromptReferenceKind::AnchorVideo)
        .map(|(i, _)| i)
        .collect();
    if anchor_ref_indices.len() > 1 || (!anchor_ref_indices.is_empty() && guide_video.is_some()) {
        return Err(ModelError::InvalidInput(
            "at most one `plate` / `anchor_video` reference is allowed per call".into(),
        ));
    }
    if let Some(&anchor_idx) = anchor_ref_indices.first() {
        guide_video = Some(plan.parsed_refs[anchor_idx].input.source.clone());
    }

    let has_ref_anchor = !anchor_ref_indices.is_empty();
    let is_plate_edit =
        plan.plate.is_some() || has_ref_anchor || (guide_video.is_some() && plan.retake.is_none());
    let generate_audio = plan.audio_mode.generates_audio();
    if generate_audio
        && !plan.parsed_refs.is_empty()
        && !is_plate_edit
        && plan.parsed_refs.iter().all(|r| r.input.kind == RefKind::Audio)
    {
        let kinds: Vec<RefKind> = plan.parsed_refs.iter().map(|r| r.input.kind).collect();
        validate_reference_policy(&kinds).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    }

    let (duration_s, num_frames, explicit_duration) = resolve_duration_and_frames(
        plan.explicit_frames,
        plan.explicit_duration_s,
        plan.retake.as_ref(),
        is_plate_edit,
        guide_video.as_ref(),
        &mut warnings,
    )?;

    let (references, call_prompt_opt) = if !plan.parsed_refs.is_empty() || is_plate_edit {
        let mut ignored_audio_names: Vec<String> = Vec::new();
        let mut prompt_refs: Vec<PromptReference> = Vec::with_capacity(plan.parsed_refs.len() + 1);
        for (idx, r) in plan.parsed_refs.iter().enumerate() {
            if !generate_audio && r.prompt_ref.kind == PromptReferenceKind::Audio {
                ignored_audio_names.push(format!("<{}>", r.prompt_ref.name));
                continue;
            }
            let mut pr = r.prompt_ref.clone().with_source_index(idx);
            if !generate_audio {
                pr.use_audio = false;
                pr.has_voice = false;
            }
            prompt_refs.push(pr);
        }
        if !ignored_audio_names.is_empty() {
            warnings.push(format!(
                "audio=\"{}\" ignores supplied audio reference(s) ({}); pass audio=\"generate\" to condition on them",
                plan.audio_mode.as_str(),
                ignored_audio_names.join(", "),
            ));
        }
        if is_plate_edit && !has_ref_anchor {
            prompt_refs.push(PromptReference::new("Plate", PromptReferenceKind::AnchorVideo));
        }
        if prompt_refs.is_empty() {
            (Vec::new(), None)
        } else {
            warnings.extend(h3_prompt::unique_names(&mut prompt_refs));

            let mut forced = BTreeSet::new();
            for pref in &prompt_refs {
                if pref.kind == PromptReferenceKind::AnchorVideo {
                    forced.insert(pref.name.clone());
                } else if let Some(idx) = pref.source_index
                    && (idx < plan.bound_count || plan.parsed_refs[idx].always_include)
                {
                    forced.insert(pref.name.clone());
                }
            }
            let call = h3_prompt::segment_call(
                &plan.prompt,
                &prompt_refs,
                &SegmentCallOptions {
                    forced,
                    keyframes: plan.first_frame.is_some() || plan.last_frame.is_some(),
                    continues: plan.continuation.is_some() || plan.pickup.is_some(),
                    generate_audio,
                },
            );
            warnings.extend(call.warnings);

            for bound in prompt_refs
                .iter()
                .filter(|p| p.source_index.is_some_and(|i| i < plan.bound_count))
            {
                let selected = call
                    .references
                    .iter()
                    .any(|r| r.source_index == bound.source_index && r.voice_owner.is_none());
                if !selected {
                    return Err(ModelError::InvalidInput(format!(
                        "H3 could not include all media bound to <{}>. Check the reference limits and include a visual reference with audio.",
                        bound.name
                    )));
                }
            }
            let final_refs: Vec<H3ReferenceInput> = call
                .references
                .iter()
                .filter(|pref| pref.kind != PromptReferenceKind::AnchorVideo)
                .filter(|pref| generate_audio || pref.kind != PromptReferenceKind::Audio)
                .filter_map(|pref| {
                    pref.source_index.map(|i| {
                        let mut input_ref = plan.parsed_refs[i].input.clone();
                        if !generate_audio && input_ref.kind == RefKind::Video {
                            input_ref.has_audio = Some(false);
                        }
                        input_ref
                    })
                })
                .collect();
            if !final_refs.is_empty() {
                let kinds: Vec<RefKind> = final_refs.iter().map(|r| r.kind).collect();
                validate_reference_policy(&kinds)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            }
            let active_call_prompt = (!call.references.is_empty()).then_some(call.prompt);
            (final_refs, active_call_prompt)
        }
    } else {
        (Vec::new(), None)
    };

    if plan.audio_mode.preserves_original_audio()
        && guide_video.is_none()
        && !references.iter().any(|r| r.kind == RefKind::Video)
    {
        warnings.push(
            "audio=\"original\" requires a source or reference video; rendering silent video"
                .into(),
        );
    }

    let execution_mode = H3ExecutionMode::resolve(
        !references.is_empty(),
        is_plate_edit,
        guide_video.is_some(),
        plan.continuation.is_some(),
        plan.pickup.is_some(),
        plan.retake.is_some(),
        plan.first_frame.is_some(),
        plan.last_frame.is_some(),
    );
    let raw_synthesized_prompt = if execution_mode.is_base_mode() {
        h3_prompt::fl2va_prompt(
            &plan.prompt,
            plan.first_frame.is_some(),
            plan.last_frame.is_some(),
            f64::from(duration_s),
        )
    } else if let Some(call_prompt) = call_prompt_opt {
        h3_prompt::encoder_prompt(false, &call_prompt)
    } else {
        let normalized = h3_prompt::normalize_prompt_headers(&plan.prompt);
        h3_prompt::encoder_prompt(false, &normalized)
    };
    let synthesized_prompt = if generate_audio {
        raw_synthesized_prompt
    } else {
        h3_prompt::enforce_silent_audio_sections(
            execution_mode.is_base_mode(),
            &raw_synthesized_prompt,
        )
    };
    let effective_prompt = match plan.plate {
        Some(mode) => inject_plate_trigger_preserving_sections(&synthesized_prompt, mode),
        None => synthesized_prompt,
    };

    let (width, height, aspect_ratio, explicit_dimensions) = resolve_h3_dimensions(
        "minimax-h3",
        plan.aspect_ratio.as_ref(),
        (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
        plan.canvas_wh,
        plan.dim_overrides,
        H3_CANVAS_MULTIPLE,
        Some(&mut warnings),
    )?;

    // Owner decision (2026-12-25, cr-609): `turbo` is authoritative (`default = true`).
    // PDD-8 Turbo always runs its fixed 8-step distilled schedule; explicit `steps` is ignored
    // with a warning rather than silently flipping `turbo` off.
    let turbo = plan.requested_turbo;
    let steps = if turbo {
        if let Some(s) = plan.explicit_steps {
            warnings.push(format!(
                "parameter `steps` ({s}) is not used when `turbo` is true (PDD-8 Turbo always runs {H3_DEFAULT_TURBO_STEPS} steps); set `turbo=false` to customize steps"
            ));
        }
        H3_DEFAULT_TURBO_STEPS
    } else {
        match plan.explicit_steps {
            None => H3_DEFAULT_FULL_STEPS,
            Some(s) if (1..=200).contains(&s) => s as usize,
            Some(_) => return Err(ModelError::InvalidInput("`steps` must be in 1..=200".into())),
        }
    };

    let successor_carry_audio = plan.successor_carry_audio && generate_audio;
    if plan.export_av_context {
        Carry::new(plan.successor_carry_frames, successor_carry_audio)
            .map_err(|e| ModelError::InvalidInput(format!("invalid carry config: {e}")))?;
    }
    let profile = parse_quality_profile("minimax-h3", &plan.quality)?;

    let mut req = MinimaxH3Request {
        prompt: plan.prompt,
        effective_prompt,
        references,
        first_frame: plan.first_frame,
        last_frame: plan.last_frame,
        plate: plan.plate,
        guide_video,
        has_ref_anchor,
        continuation: plan.continuation,
        pickup: plan.pickup,
        retake: plan.retake,
        turbo,
        audio_mode: plan.audio_mode,
        duration_s,
        num_frames,
        explicit_duration,
        width,
        height,
        aspect_ratio,
        explicit_dimensions,
        steps,
        seed: plan.seed,
        export_av_context: plan.export_av_context,
        successor_carry_frames: plan.successor_carry_frames,
        successor_carry_audio,
        profile,
        attention_backend: None,
        warnings,
    };
    req.refresh_canvas_from_media();
    req.refresh_plate_frames_from_media();
    Ok(req)
}

#[inline]
fn carry_frames_or_default(n: i64) -> u32 {
    if n > 0 { n as u32 } else { 22 }
}

/// Frames to sample for a pickup of `duration_s`: the ones it carries in, and that long after them to the nearest
/// chunk, as many as H3 samples at once.
fn pickup_sample_frames(duration_s: f64, carry_frames: u32) -> u32 {
    let chunk = f64::from(H3_FRAMES_PER_CHUNK);
    let chunks = (duration_s * f64::from(H3_FPS) / chunk).round() as u32;
    let most = (H3_MAX_FRAMES - carry_frames) / H3_FRAMES_PER_CHUNK;
    carry_frames + chunks.min(most) * H3_FRAMES_PER_CHUNK
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`GenerateInput`].
pub fn prepare_generate_request(
    input: &GenerateInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let parsed_refs = parse_typed_prompt_references(&input.prompt.references);
    let bound_count = parsed_refs.len();
    let carry_frames = u32::try_from(input.carried_frames).map_err(|_| {
        ModelError::InvalidInput(format!("invalid `carried_frames`: {}", input.carried_frames))
    })?;
    let audio_mode = H3AudioMode::parse(&input.audio)?;
    let mut continuation = None;
    let mut pickup = None;
    let mut pickup_frames = None;
    if let Some(ref p) = input.pickup {
        let carry = Carry::new(carry_frames, audio_mode.generates_audio())
            .map_err(|e| ModelError::InvalidInput(format!("invalid pickup carry_frames: {e}")))?;
        let (asked, carried) = PickupRequest::new(
            MediaSource::from_opt_staged("pickup.take.file", p.take.video.as_ref()),
            MediaSource::from_opt_staged("pickup.take.latents", p.take.latents.as_ref()),
            p.out_frame,
            carry,
            true,
        )?;
        pickup_frames = Some(pickup_sample_frames(input.duration_s, asked.carry_frames));
        (pickup, continuation) = (Some(asked), carried);
    }

    let mut req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        first_frame: MediaSource::from_opt_staged("first_frame", input.first_frame.as_ref()),
        last_frame: MediaSource::from_opt_staged("last_frame", input.last_frame.as_ref()),
        continuation,
        pickup,
        explicit_frames: pickup_frames,
        explicit_duration_s: Some(input.duration_s),
        aspect_ratio: input.aspect_ratio.clone(),
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        audio_mode,
        quality: input.quality.clone(),
        seed: input.seed.unwrap_or(42),
        successor_carry_frames: carry_frames,
        ..Default::default()
    })?;
    if let Some((pickup, sampled)) = req.pickup.as_ref().zip(pickup_frames) {
        let new_s = f64::from(sampled - pickup.carry_frames) / f64::from(H3_FPS);
        if new_s + 0.5 < input.duration_s {
            req.warnings.push(format!(
                "H3 samples the {} frames a pickup goes on from too, {H3_MAX_FRAMES} in all, so the new part is \
                 {new_s:.1} s, not {} s",
                pickup.carry_frames, input.duration_s
            ));
        }
        if !pickup.joined {
            req.warnings.push("the take came without its video, so this is the new part alone".into());
        }
    }
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`EditInput`].
pub fn prepare_edit_request(
    input: &EditInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let mode = PlateMode::parse(&input.edit)
        .map_err(|e| ModelError::InvalidInput(format!("invalid edit mode: {e}")))?;
    let mut parsed_refs = parse_typed_prompt_references(&input.prompt.references);
    // A plate supplies motion privately. Without a separate picture, make its
    // opening visible to both encoders as a scene, never a fixed keyframe (#5492).
    if !parsed_refs.iter().any(|r| r.input.kind == RefKind::Image) {
        parsed_refs.push(ParsedPromptRef {
            input: H3ReferenceInput {
                kind: RefKind::Image,
                source: MediaSource::PlateOpening,
                has_audio: Some(false),
            },
            prompt_ref: PromptReference::new("Plate opening", PromptReferenceKind::WorldState),
            always_include: true,
        });
    }
    let audio_mode = H3AudioMode::parse(&input.audio)?;
    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        plate: Some(mode),
        guide_video: Some(MediaSource::from_staged_media("plate", &input.plate)),
        explicit_duration_s: input.duration_s,
        dim_overrides,
        requested_turbo: input.turbo,
        audio_mode,
        quality: input.quality.clone(),
        seed: input.seed.unwrap_or(42),
        ..Default::default()
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`RetakeInput`].
pub fn prepare_retake_request(
    input: &RetakeInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    validate_time_range("retake", input.start_s, input.end_s)?;
    let source_video =
        MediaSource::from_opt_staged("video", input.video.video.as_ref()).ok_or_else(|| {
            ModelError::InvalidInput("minimax-h3/retake requires a staged `video` input".into())
        })?;
    let parsed_refs = parse_typed_prompt_references(&input.prompt.references);
    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        retake: Some(RetakeRequest {
            start_s: input.start_s,
            end_s: input.end_s,
            source_video: Some(source_video),
        }),
        dim_overrides,
        requested_turbo: input.turbo,
        quality: input.quality.clone(),
        seed: input.seed.unwrap_or(42),
        ..Default::default()
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`Fl2vaSegmentInput`].
pub fn prepare_fl2va_segment_request(
    input: &Fl2vaSegmentInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let canvas_wh = parse_positive_canvas_pair(&input.canvas)?;
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.clone(),
        first_frame: MediaSource::from_opt_staged("first_frame", input.first_frame.as_ref()),
        last_frame: MediaSource::from_opt_staged("last_frame", input.last_frame.as_ref()),
        explicit_duration_s: Some(input.duration_s as f64),
        canvas_wh,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality.clone(),
        seed: input.seed,
        export_av_context: input.next_context_frames > 0 || input.latents,
        successor_carry_frames: carry_frames_or_default(input.next_context_frames),
        successor_carry_audio: input.next_context_audio,
        ..Default::default()
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`Ref2vaSegmentInput`].
pub fn prepare_ref2va_segment_request(
    input: &Ref2vaSegmentInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let canvas_wh = parse_positive_canvas_pair(&input.canvas)?;
    let mut parsed_refs = Vec::with_capacity(input.assets.len());
    let mut anon_counts = [0usize; 3];
    let mut video_meta_idx = 0usize;
    for (idx, item) in input.assets.iter().enumerate() {
        let kind = resolved_media_kind(&item.asset);
        let is_anchor = if kind == MediaKind::Video {
            let anchor = input
                .videos
                .get(video_meta_idx)
                .and_then(|v| v.anchor)
                .unwrap_or(false);
            video_meta_idx += 1;
            anchor
        } else {
            false
        };
        let (ref_kind, prompt_kind, slot_idx, prefix, has_audio) =
            classify_media_kind(kind, PromptReferenceKind::Character, is_anchor);
        let name = match item
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(l) => l.to_owned(),
            None => {
                anon_counts[slot_idx] += 1;
                format!("{prefix} {}", anon_counts[slot_idx])
            }
        };
        parsed_refs.push(ParsedPromptRef {
            input: H3ReferenceInput {
                kind: ref_kind,
                source: MediaSource::from_staged_media(&format!("assets[{idx}].asset"), &item.asset),
                has_audio,
            },
            prompt_ref: PromptReference::new(name, prompt_kind),
            always_include: true,
        });
    }

    let carry_in = carry_frames_or_default(input.context_frames);
    let mut continuation = input
        .context
        .as_ref()
        .map(|ctx_file| -> ModelResult<ContinuationRequest> {
            Carry::new(carry_in, input.context_audio).map_err(|e| {
                ModelError::InvalidInput(format!("invalid continuation carry: {e}"))
            })?;
            Ok(ContinuationRequest {
                source: MediaSource::from_staged_media("context", &ctx_file.0),
                carry_frames: carry_in,
                carry_audio: input.context_audio,
            })
        })
        .transpose()?;
    let mut pickup = None;
    if let Some(ref held) = input.held {
        let carry = Carry::new(carry_in, input.context_audio)
            .map_err(|e| ModelError::InvalidInput(format!("invalid held carry: {e}")))?;
        let (asked, carried) = PickupRequest::new(
            Some(MediaSource::from_staged_media("held.video", &held.video)),
            MediaSource::from_opt_staged("held.latents", held.latents.as_ref()),
            held.at.max(1) as u32,
            carry,
            false,
        )?;
        pickup = Some(asked);
        continuation = continuation.or(carried);
    }

    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.clone(),
        parsed_refs,
        bound_count,
        first_frame: MediaSource::from_opt_staged("first_frame", input.first_frame.as_ref()),
        last_frame: MediaSource::from_opt_staged("last_frame", input.last_frame.as_ref()),
        continuation,
        pickup,
        explicit_frames: (input.frames > 0).then_some(input.frames as u32),
        explicit_duration_s: input.duration_s.map(|d| d as f64),
        canvas_wh,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality.clone(),
        seed: input.seed,
        export_av_context: input.next_context_frames > 0 || input.latents,
        successor_carry_frames: carry_frames_or_default(input.next_context_frames),
        successor_carry_audio: input.next_context_audio,
        ..Default::default()
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

impl MinimaxH3Request {
    #[allow(clippy::too_many_arguments)]
    pub fn for_orbit(
        caption: &str,
        subject_rgb: Vec<u8>,
        subject_w: u32,
        subject_h: u32,
        resized_frame_rgb: Vec<u8>,
        width: u32,
        height: u32,
        generated_frames: u32,
        seed: u64,
        turbo: bool,
        pin_last_frame: bool,
    ) -> Result<Self> {
        let num_frames =
            align_num_frames(generated_frames).map_err(|e| Error::Config(e.to_string()))?;
        let duration_s = num_frames.div_ceil(H3_FPS).max(1);
        let steps = if turbo {
            H3_DEFAULT_TURBO_STEPS
        } else {
            H3_DEFAULT_FULL_STEPS
        };
        let prompt_refs = vec![
            PromptReference::new("Image 1", PromptReferenceKind::Character).with_source_index(0),
        ];
        let mut forced = BTreeSet::new();
        forced.insert("Image 1".to_owned());
        let call = h3_prompt::segment_call(
            caption,
            &prompt_refs,
            &SegmentCallOptions {
                forced,
                keyframes: true,
                continues: false,
                generate_audio: true,
            },
        );
        let effective_prompt = h3_prompt::encoder_prompt(false, &call.prompt);
        let first_frame = Some(MediaSource::InlineRgb {
            width,
            height,
            rgb: resized_frame_rgb.clone(),
        });
        let last_frame = pin_last_frame.then_some(MediaSource::InlineRgb {
            width,
            height,
            rgb: resized_frame_rgb,
        });

        Ok(Self {
            prompt: caption.to_owned(),
            effective_prompt,
            references: vec![H3ReferenceInput {
                kind: RefKind::Image,
                source: MediaSource::InlineRgb {
                    width: subject_w,
                    height: subject_h,
                    rgb: subject_rgb,
                },
                has_audio: Some(false),
            }],
            first_frame,
            last_frame,
            plate: None,
            guide_video: None,
            has_ref_anchor: false,
            continuation: None,
            pickup: None,
            retake: None,
            turbo,
            audio_mode: H3AudioMode::Generate,
            duration_s,
            num_frames,
            explicit_duration: true,
            width,
            height,
            aspect_ratio: None,
            explicit_dimensions: true,
            steps,
            seed,
            export_av_context: true,
            successor_carry_frames: 22,
            successor_carry_audio: true,
            profile: InferenceProfile::Fast,
            attention_backend: None,
            warnings: call.warnings,
        })
    }

    pub fn execution_mode(&self) -> H3ExecutionMode {
        H3ExecutionMode::resolve(
            !self.references.is_empty(),
            self.plate.is_some() || self.has_ref_anchor,
            self.guide_video.is_some(),
            self.continuation.is_some(),
            self.pickup.is_some(),
            self.retake.is_some(),
            self.first_frame.is_some(),
            self.last_frame.is_some(),
        )
    }

    pub fn qwen3vl_mode_str(&self) -> &'static str {
        self.execution_mode().qwen3vl_mode_str()
    }

    pub fn target_trunk(&self) -> MinimaxH3Variant {
        self.execution_mode().target_trunk()
    }

    pub fn populate_hints_features(&self, hints: &mut EntrypointPrepareHints) {
        hints.set_feature("width", self.width);
        hints.set_feature("height", self.height);
        hints.set_feature("num_frames", self.num_frames);
        hints.set_feature("duration_s", self.duration_s);
        hints.set_feature("steps", self.steps);
        hints.set_feature("seed", self.seed);
        hints.set_feature("turbo", self.turbo);
        hints.set_feature("audio_mode", self.audio_mode.as_str());
        hints.set_feature("profile", self.profile.as_str());
        if let Some(backend) = self.attention_backend {
            hints.set_feature("attention_backend", backend.as_str());
        }
        hints.set_feature("qwen3vl_mode", self.qwen3vl_mode_str());
        hints.set_feature("trunk", self.target_trunk().component_name());
        hints.set_feature("num_references", self.references.len());
        hints.set_feature("has_first_frame", self.first_frame.is_some());
        hints.set_feature("has_last_frame", self.last_frame.is_some());
        hints.set_feature("has_guide_video", self.guide_video.is_some());
        hints.set_feature("has_continuation", self.continuation.is_some());
        hints.set_feature("has_pickup", self.pickup.is_some());
        if let Some(ref pick) = self.pickup {
            hints.set_feature("pickup_start_s", pick.start_s);
        }
        hints.set_feature("has_retake", self.retake.is_some());
        if let Some(mode) = self.plate {
            hints.set_feature("plate", mode.as_str());
            hints.set_feature("plate_trigger", mode.spec().trigger);
        }
        if let Some(ref ar) = self.aspect_ratio {
            hints.set_feature("aspect_ratio", ar.as_str());
        }
    }

    pub fn refresh_plate_frames_from_media(&mut self) {
        if !self.explicit_duration && self.retake.is_none() && self.guide_video.is_some() {
            let (dur, frames) = resolve_plate_default_frames(self.guide_video.as_ref());
            self.duration_s = dur;
            self.num_frames = frames;
        }
    }

    /// The take a pickup goes on from, or the video a retake is of.
    fn take(&self) -> Option<&MediaSource> {
        (self.pickup.as_ref().and_then(|p| p.take_video.as_ref()))
            .or_else(|| self.retake.as_ref().and_then(|r| r.source_video.as_ref()))
    }

    /// The file the new part is put into.
    pub(crate) fn spliced_into(&self) -> Option<&Path> {
        match self.take()? {
            MediaSource::Staged(path) => Some(path),
            _ => None,
        }
    }

    /// Source video whose original audio track is preserved when `audio_mode == H3AudioMode::Original`.
    pub(crate) fn original_audio_source(&self) -> Option<&Path> {
        if let Some(MediaSource::Staged(path)) = self.guide_video.as_ref() {
            return Some(path);
        }
        self.references.iter().find_map(|r| {
            if r.kind == RefKind::Video
                && let MediaSource::Staged(path) = &r.source
            {
                Some(path.as_path())
            } else {
                None
            }
        })
    }

    pub fn refresh_canvas_from_media(&mut self) {
        let holder = self.take().or(self.guide_video.as_ref());
        if let Some((vw, vh)) = holder.and_then(MediaSource::probe_video_dimensions)
            && let Ok(c) = clip_canvas_size(vw, vh)
        {
            self.width = c.width;
            self.height = c.height;
            return;
        }
        if self.explicit_dimensions {
            return;
        }
        if let Some((iw, ih)) = self
            .first_frame
            .as_ref()
            .and_then(MediaSource::probe_image_dimensions)
            .or_else(|| {
                self.last_frame
                    .as_ref()
                    .and_then(MediaSource::probe_image_dimensions)
            })
            && let Some((w, h)) = resolve_canvas_from_media_dims(iw, ih)
        {
            self.width = w;
            self.height = h;
        }
    }
}

// ============================================================================
// Open-H3-Regenerate-2K (`minimax-h3/upscale` & `regenerate_shot`) Request
// ============================================================================

/// Snap a requested 2K upscale strength onto the nearest served start sigma.
pub fn snap_upscale_strength(raw: f64) -> std::result::Result<(f64, Option<String>), String> {
    if !raw.is_finite() || raw <= 0.0 || raw >= 1.0 {
        return Err(format!(
            "minimax-h3/upscale `denoise` ({raw}) must be finite and in (0, 1) (supported: 0.7, 0.8, 0.909375)"
        ));
    }
    let nearest = H3_UPSCALE_STARTS
        .iter()
        .copied()
        .min_by(|a, b| (a - raw).abs().total_cmp(&(b - raw).abs()))
        .unwrap_or(H3_UPSCALE_DEFAULT_STRENGTH);
    let warn = ((raw * 1000.0).round() != (nearest * 1000.0).round())
        .then(|| format!("denoise {raw} runs at {nearest}, the nearest served"));
    Ok((nearest, warn))
}

fn upscale_resolution_str(res: UpscaleResolution) -> &'static str {
    match res {
        UpscaleResolution::R768p => "768p",
        UpscaleResolution::R1080p => "1080p",
        UpscaleResolution::R1440p => "1440p",
        UpscaleResolution::R2160p => "2160p",
    }
}

fn upscale_preset_str(preset: UpscalePreset) -> &'static str {
    match preset {
        UpscalePreset::Full => "full",
        UpscalePreset::Standard => "standard",
        UpscalePreset::Draft => "draft",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MinimaxH3UpscaleRequest {
    pub video: MediaSource,
    pub latents: Option<MediaSource>,
    pub prompt: String,
    pub resolution: UpscaleResolution,
    pub strength: f64,
    pub preset: UpscalePreset,
    pub seed: Option<u64>,
    pub warnings: Vec<String>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

#[allow(clippy::too_many_arguments)]
fn build_upscale_request(
    video: MediaSource,
    latents: Option<MediaSource>,
    raw_prompt: &str,
    fallback_description: Option<&str>,
    resolution_raw: &str,
    raw_strength: f64,
    quality_raw: &str,
    seed: Option<u64>,
) -> ModelResult<MinimaxH3PreparedRequest> {
    let mut warnings = Vec::new();
    let mut prompt = raw_prompt.trim().to_owned();
    if prompt.is_empty()
        && let Some(desc) = fallback_description
    {
        prompt = desc.trim().to_owned();
    }
    if prompt.is_empty() && latents.is_none() {
        warnings.push("no text to guide this upscale; add a prompt for a closer result".to_owned());
    }
    let resolution = UpscaleResolution::parse(resolution_raw)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let (strength, strength_warn) =
        snap_upscale_strength(raw_strength).map_err(ModelError::InvalidInput)?;
    if let Some(w) = strength_warn {
        warnings.push(w);
    }
    let preset = UpscalePreset::parse(quality_raw)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let profile = match preset {
        UpscalePreset::Full => InferenceProfile::Quality,
        UpscalePreset::Standard => InferenceProfile::Fast,
        UpscalePreset::Draft => InferenceProfile::Aggressive,
    };
    Ok(MinimaxH3PreparedRequest::Upscale(Box::new(
        MinimaxH3UpscaleRequest {
            video,
            latents,
            prompt,
            resolution,
            strength,
            preset,
            seed,
            warnings,
            profile,
            attention_backend: None,
        },
    )))
}

pub fn prepare_upscale_request(input: &UpscaleInput) -> ModelResult<MinimaxH3PreparedRequest> {
    if !input.prompt.references.is_empty() {
        return Err(ModelError::InvalidInput(
            "minimax-h3/upscale accepts only text in its prompt. Supply the source through `video` and remove prompt attachments.".into(),
        ));
    }
    let video = input
        .video
        .video
        .as_ref()
        .map(|m| MediaSource::from_staged_media("video", m))
        .ok_or_else(|| {
            ModelError::InvalidInput("minimax-h3/upscale requires a staged `video` input".into())
        })?;
    let latents = input
        .video
        .latents
        .as_ref()
        .map(|m| MediaSource::from_staged_media("video.latents", m));
    build_upscale_request(
        video,
        latents,
        &input.prompt.text,
        input.video.description.as_deref(),
        &input.to,
        input.denoise,
        "standard",
        None,
    )
}

pub fn prepare_regenerate_shot_request(
    input: &RegenerateShotInput,
) -> ModelResult<MinimaxH3PreparedRequest> {
    build_upscale_request(
        MediaSource::from_staged_media("video", &input.video),
        input
            .latents
            .as_ref()
            .map(|l| MediaSource::from_staged_media("latents", &l.0)),
        &input.prompt,
        None,
        &input.resolution,
        input.denoise,
        &input.quality,
        Some(input.seed),
    )
}

impl MinimaxH3UpscaleRequest {
    pub fn populate_hints_features(&self, hints: &mut EntrypointPrepareHints) {
        let (comp_h, comp_w, kept_h) = self.resolution.canonical_16_9();
        hints.set_feature("entrypoint", "upscale");
        hints.set_feature("resolution", upscale_resolution_str(self.resolution));
        hints.set_feature("strength", self.strength);
        hints.set_feature("preset", upscale_preset_str(self.preset));
        hints.set_feature("target_width", comp_w);
        hints.set_feature("target_height", kept_h);
        hints.set_feature("computed_height", comp_h);
        hints.set_feature("has_input_latents", self.latents.is_some());
        hints.set_feature("profile", self.profile.as_str());
        if let Some(backend) = self.attention_backend {
            hints.set_feature("attention_backend", backend.as_str());
        }
        if let Some(seed) = self.seed {
            hints.set_feature("seed", seed);
        }
    }

    pub fn effective_seed(&self) -> u64 {
        if let Some(s) = self.seed {
            return s;
        }
        let id_str = match &self.video {
            MediaSource::PlateOpening => "plate opening".to_owned(),
            MediaSource::Ref { value, .. } => value.clone(),
            MediaSource::Staged(p) => p.to_string_lossy().into_owned(),
            MediaSource::InlineBytes(b) => hex_digest(b),
            MediaSource::InlineRgb { width, height, .. } => format!("rgb:{width}x{height}"),
            MediaSource::InlineAudio {
                left, sample_rate, ..
            } => format!("audio:{}:{sample_rate}", left.len()),
        };
        let digest = hex_digest(format!("{id_str}/h3/upscale").as_bytes());
        u32::from_str_radix(&digest[..8], 16).map_or(42, u64::from)
    }
}

// ============================================================================
// Orbit (`orb360`) 360-Degree Turntable Request
// ============================================================================

pub fn is_orbit_request(application: &str, entrypoint: &str) -> bool {
    let app = application.trim();
    app.eq_ignore_ascii_case(cozy_model_catalog::models::orbit::SPEC.id)
        || app.eq_ignore_ascii_case(cozy_model_catalog::models::orbit::SPEC.application)
        || entrypoint.trim().eq_ignore_ascii_case("orbit")
}

pub fn resolve_orbit_subject_canvas(subject_w: u32, subject_h: u32) -> CanvasSize {
    let (width, height) = resolve_canvas_from_media_dims(subject_w, subject_h)
        .unwrap_or((H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT));
    CanvasSize { width, height }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrbitRequest {
    pub subject: MediaSource,
    pub subject_mention: String,
    pub prompt: String,
    pub loop_mode: OrbitLoopMode,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub seed: u64,
    pub turbo: bool,
    pub aspect_ratio: Option<String>,
}

pub fn prepare_orbit_request(
    input: &OrbitInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let first_ref = input
        .prompt
        .references
        .iter()
        .find(|r| {
            r.media
                .resolved()
                .map(|m| m.kind)
                .or_else(|| r.media.kind())
                .is_none_or(|k| k == MediaKind::Image)
        })
        .ok_or_else(|| {
            ModelError::InvalidInput(
                "orbit requires at least 1 image reference in `prompt.references`".into(),
            )
        })?;
    let subject = MediaSource::from_staged_media("prompt.references.0.file", &first_ref.media);
    let subject_mention = match first_ref.name.trim() {
        "" => "subject".to_owned(),
        trimmed => trimmed.to_owned(),
    };
    let fallback_wh = if input.aspect_ratio.is_none() {
        subject
            .probe_image_dimensions()
            .map(|(sw, sh)| {
                let c = resolve_orbit_subject_canvas(sw, sh);
                (c.width, c.height)
            })
            .unwrap_or((H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT))
    } else {
        (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT)
    };
    let (width, height, aspect_ratio, explicit_dimensions) = resolve_h3_dimensions(
        "orbit",
        input.aspect_ratio.as_ref(),
        fallback_wh,
        None,
        dim_overrides,
        64,
        None,
    )?;

    Ok(MinimaxH3PreparedRequest::Orbit(Box::new(OrbitRequest {
        subject,
        subject_mention,
        prompt: input.prompt.text.clone(),
        loop_mode: OrbitLoopMode::Pinned,
        width,
        height,
        explicit_dimensions,
        seed: input.seed.unwrap_or(42),
        turbo: true,
        aspect_ratio,
    })))
}

impl OrbitRequest {
    pub fn populate_hints_features(&self, hints: &mut EntrypointPrepareHints) {
        hints.set_feature("mode", "orbit");
        hints.set_feature("width", self.width);
        hints.set_feature("height", self.height);
        hints.set_feature("generated_frames", ORBIT_GENERATED_FRAMES);
        hints.set_feature("loop_frames", ORBIT_LOOP_FRAMES);
        hints.set_feature("seed", self.seed);
        hints.set_feature("turbo", self.turbo);
        hints.set_feature("lora_ref", ORBIT_LORA_REF);
        hints.set_feature(
            "loop_mode",
            match self.loop_mode {
                OrbitLoopMode::Pinned => "pinned",
                OrbitLoopMode::Bridged => "bridged",
            },
        );
        if let Some(ref ar) = self.aspect_ratio {
            hints.set_feature("aspect_ratio", ar.as_str());
        }
        hints.set_feature("orbit", orbit_metadata_json()["orbit"].clone());
    }
}

pub fn prepare_orbit_plan(
    req: &OrbitRequest,
    decode_image: impl FnOnce(&MediaSource) -> Result<(u32, u32, Vec<u8>)>,
) -> Result<((u32, u32, Vec<u8>), OrbitOrchestrationPlan)> {
    let (sw, sh, srgb) = decode_image(&req.subject)?;
    let plan = plan_orbit_turn(
        &req.subject_mention,
        &req.prompt,
        &srgb,
        sw as usize,
        sh as usize,
        req.loop_mode,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    Ok(((sw, sh, srgb), plan))
}

pub fn build_orbit_h3_request(
    req: &OrbitRequest,
    plan: &OrbitOrchestrationPlan,
    subject_rgb: &[u8],
    subject_w: u32,
    subject_h: u32,
) -> Result<MinimaxH3Request> {
    let (target_w, target_h) = if req.explicit_dimensions {
        (req.width, req.height)
    } else {
        let canvas = resolve_orbit_subject_canvas(subject_w, subject_h);
        (canvas.width, canvas.height)
    };
    let fitted = strassen_media::fit::cover(subject_rgb, subject_w, subject_h, target_w, target_h)
        .map_err(|e| Error::Media(e.to_string()))?;
    MinimaxH3Request::for_orbit(
        &plan.caption,
        subject_rgb.to_vec(),
        subject_w,
        subject_h,
        fitted,
        target_w,
        target_h,
        plan.generated_frames,
        req.seed,
        req.turbo,
        req.loop_mode == OrbitLoopMode::Pinned,
    )
}

// ============================================================================
// Unified Prepared Request Enum
// ============================================================================

#[derive(Debug, Clone)]
pub enum MinimaxH3PreparedRequest {
    Standard(Box<MinimaxH3Request>),
    Upscale(Box<MinimaxH3UpscaleRequest>),
    Orbit(Box<OrbitRequest>),
}

impl MinimaxH3PreparedRequest {
    pub fn denoise_geometry(&self) -> DenoiseGeometry {
        match self {
            Self::Standard(r) => DenoiseGeometry::video(r.width, r.height, r.num_frames)
                .with_reference_tokens(r.references.len() as u32),
            Self::Upscale(r) => {
                let (comp_h, comp_w, _kept_h) = r.resolution.canonical_16_9();
                DenoiseGeometry::video(comp_w, comp_h, H3_MIN_FRAMES)
            }
            Self::Orbit(r) => DenoiseGeometry::video(r.width, r.height, ORBIT_GENERATED_FRAMES)
                .with_reference_tokens(1),
        }
    }

    pub fn default_profile(&self) -> InferenceProfile {
        match self {
            Self::Standard(r) => r.profile,
            Self::Upscale(r) => r.profile,
            Self::Orbit(_) => InferenceProfile::Fast,
        }
    }

    pub fn is_turbo(&self) -> bool {
        match self {
            Self::Standard(r) => r.turbo,
            Self::Upscale(_) => false,
            Self::Orbit(r) => r.turbo,
        }
    }

    pub fn populate_hints_features(&self, hints: &mut EntrypointPrepareHints) {
        match self {
            Self::Standard(r) => r.populate_hints_features(hints),
            Self::Upscale(r) => r.populate_hints_features(hints),
            Self::Orbit(r) => r.populate_hints_features(hints),
        }
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ModelInputs as _;
    use serde_json::json;
    use strassen_media::mux::{Mp4StreamWriter, Mp4StreamWriterConfig};
    use strassen_media::rational::Rational;

    use super::*;
    use crate::continuation::AVContextVideo;

    #[test]
    fn generate_edit_image_uses_partially_preserved_while_donors_stay_fully_preserved() {
        let input = GenerateInput::from_wire_value(json!({
            "prompt": {
                "text": "Replace the two people in <Scene> with <Woman1> and <Person2> talking over coffee.",
                "references": [
                    { "key": "Scene", "type": "image", "file": "scene_img", "role": "edit" },
                    { "key": "Woman1", "type": "image", "file": "woman1_img" },
                    { "key": "Person2", "type": "image", "file": "person2_img" }
                ]
            },
            "duration_s": 5
        }))
        .expect("parse GenerateInput");

        let prepared = prepare_generate_request(&input, (None, None)).expect("prepare generate");
        let MinimaxH3PreparedRequest::Standard(req) = prepared else {
            panic!("expected Standard prepared request");
        };

        assert!(req.warnings.is_empty(), "warnings: {:?}", req.warnings);
        assert_eq!(req.references.len(), 3);
        assert!(req.references.iter().all(|r| r.kind == RefKind::Image));
        assert!(!req.has_ref_anchor);
        assert!(req.guide_video.is_none());
        assert_eq!(req.target_trunk(), MinimaxH3Variant::Ref2va);

        let p = &req.effective_prompt;
        assert!(p.contains("<Scene> is the base image to edit shown in <Picture 1>."));
        assert!(!p.contains("<Scene> is the character"));
        assert!(p.contains(
            "<Scene>: partially_preserved - preserve the scene, background, framing, and lighting \
             from <Picture 1> while applying the requested edits and subject replacements."
        ));
        assert!(!p.contains("<Scene>: fully_preserved"));
        assert!(p.contains("<Woman1> is the character shown in <Picture 2>."));
        assert!(p.contains("<Person2> is the character shown in <Picture 3>."));
        assert!(p.contains(&format!("<Woman1>: {}", h3_prompt::KEEP_LOOK_RETENTION)));
        assert!(p.contains(&format!("<Person2>: {}", h3_prompt::KEEP_LOOK_RETENTION)));
        assert!(p.contains("[reference generation]"));
        assert!(!p.contains("[video editing"));
    }

    #[test]
    fn a_pickup_counts_in_its_takes_own_frames() {
        let dir = tempfile::tempdir().unwrap();
        // Three seconds at 30 fps: 90 frames, or 72 of H3's.
        let (take, latents) = (dir.path().join("take.mp4"), dir.path().join("context.safetensors"));
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&take, 64, 64).with_fps(30),
            None,
        )
        .unwrap();
        writer.push_rgb8_chunk(&vec![90; 64 * 64 * 3 * 90], 90).unwrap();
        writer.finish().unwrap();
        let context = AVContext::new(
            Some(AVContextVideo { shape: [1, 24, 12, 2, 2], data: vec![0.0; 24 * 12 * 4] }),
            None,
            Rational::from_int(0),
            r#"{"model_manifest":"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        )
        .unwrap();
        let held = context.carry().frames;
        assert_ne!(held, RETAKE_PREFIX_FRAMES);
        std::fs::write(&latents, context.encode_safetensors().unwrap()).unwrap();
        let pickup = |take: &PathBuf, out_frame| {
            let carry = Carry::new(RETAKE_PREFIX_FRAMES, true).unwrap();
            let staged = |path: &PathBuf| Some(MediaSource::Staged(path.clone()));
            PickupRequest::new(staged(take), staged(&latents), out_frame, carry, true).unwrap()
        };

        let (at_the_end, context) = pickup(&take, 90);
        assert!(context.is_some());
        assert_eq!((at_the_end.start_s, at_the_end.carry_frames), (3.0, held));
        // H3's own count of them is not their end: the saved latents belong 0.6 s later.
        let (inside, context) = pickup(&take, 72);
        assert_eq!(context, None);
        assert_eq!((inside.start_s, inside.carry_frames), (2.4, RETAKE_PREFIX_FRAMES));

        // Played at 30 fps, then at 15: Calcifer counts it at its average rate, some 20 a second.
        let phone = dir.path().join("phone.mp4");
        let slower = "settb=1/90000,setpts='if(lt(N,45),N/30,1.5+(N-45)/15)/TB'";
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"]).arg(&take)
            .args(["-vf", slower, "-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-c:v", "libx264"])
            .arg(&phone).status().unwrap();
        assert!(made.success());
        let counted = (3.0 * Mp4Reader::probe(&phone).unwrap().fps()).round() as u32;
        let (inside, _) = pickup(&phone, counted);
        assert!(counted < 65 && (inside.start_s - 3.0).abs() < 0.03, "frame {counted} is at {}", inside.start_s);
    }

    #[test]
    fn a_pickup_samples_its_carried_frames_on_top_of_its_length() {
        for (seconds, carried, sampled) in [(5.0, 22, 141), (10.0, 22, 260), (10.0, 39, 277), (15.0, 22, 362), (15.0, 56, 362)] {
            assert_eq!(pickup_sample_frames(seconds, carried), sampled);
            assert_eq!(sampled % H3_FRAMES_PER_CHUNK, 5);
        }
    }

    #[test]
    fn generate_edit_image_respects_author_retention_and_preserves_non_edit_character_behavior() {
        let authored_input = GenerateInput::from_wire_value(json!({
            "prompt": {
                "text": "retention_analysis:\n<Scene>: attribute_transfer - keep only the café lighting from <Picture 1>.\n\ndetailed_description:\n[Shot 1] <Woman1> sits at the counter in <Scene>.",
                "references": [
                    { "key": "Scene", "type": "image", "file": "scene_img", "role": "edit" },
                    { "key": "Woman1", "type": "image", "file": "woman1_img", "role": "reference" }
                ]
            }
        }))
        .expect("parse authored GenerateInput");

        let authored_prepared =
            prepare_generate_request(&authored_input, (None, None)).expect("prepare authored");
        let MinimaxH3PreparedRequest::Standard(authored_req) = authored_prepared else {
            panic!("expected Standard prepared request");
        };
        assert!(
            authored_req.warnings.is_empty(),
            "warnings: {:?}",
            authored_req.warnings
        );
        assert!(authored_req.effective_prompt.contains(
            "<Scene>: attribute_transfer - keep only the café lighting from <Picture 1>."
        ));
        assert!(!authored_req.effective_prompt.contains("partially_preserved"));
        assert!(!authored_req.effective_prompt.contains("<Scene>: fully_preserved"));
        assert!(
            authored_req
                .effective_prompt
                .contains(&format!("<Woman1>: {}", h3_prompt::KEEP_LOOK_RETENTION))
        );

        let donor_only = GenerateInput::from_wire_value(json!({
            "prompt": {
                "text": "<Woman1> laughs on a sunlit terrace.",
                "references": [
                    { "key": "Woman1", "type": "image", "file": "woman1_img" }
                ]
            }
        }))
        .expect("parse donor-only GenerateInput");

        let donor_prepared =
            prepare_generate_request(&donor_only, (None, None)).expect("prepare donor-only");
        let MinimaxH3PreparedRequest::Standard(donor_req) = donor_prepared else {
            panic!("expected Standard prepared request");
        };
        assert!(
            donor_req.warnings.is_empty(),
            "warnings: {:?}",
            donor_req.warnings
        );
        assert!(
            donor_req
                .effective_prompt
                .contains("<Woman1> is the character shown in <Picture 1>.")
        );
        assert!(
            donor_req
                .effective_prompt
                .contains(&format!("<Woman1>: {}", h3_prompt::KEEP_LOOK_RETENTION))
        );
        assert!(!donor_req.effective_prompt.contains("base image to edit"));
        assert!(!donor_req.effective_prompt.contains("partially_preserved"));
    }

    #[test]
    fn turbo_locks_steps_to_8_with_warning_and_non_turbo_honors_custom_steps() {
        let turbo_with_steps = GenerateInput::from_wire_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." },
            "turbo": true,
            "steps": 12
        }))
        .expect("parse turbo + steps");
        let MinimaxH3PreparedRequest::Standard(req) =
            prepare_generate_request(&turbo_with_steps, (None, None)).expect("prepare")
        else {
            panic!("expected Standard");
        };
        assert!(req.turbo, "turbo must stay true when steps is passed alongside turbo=true");
        assert_eq!(req.steps, H3_DEFAULT_TURBO_STEPS);
        assert!(
            req.warnings.iter().any(|w| w.contains("steps") && w.contains("not used")),
            "expected ignored-steps warning, got: {:?}",
            req.warnings
        );

        let full_with_steps = GenerateInput::from_wire_value(json!({
            "prompt": { "text": "A sailboat crossing calm turquoise water." },
            "turbo": false,
            "steps": 20
        }))
        .expect("parse turbo=false + steps");
        let MinimaxH3PreparedRequest::Standard(req_full) =
            prepare_generate_request(&full_with_steps, (None, None)).expect("prepare")
        else {
            panic!("expected Standard");
        };
        assert!(!req_full.turbo);
        assert_eq!(req_full.steps, 20);
        assert!(req_full.warnings.is_empty(), "warnings: {:?}", req_full.warnings);
    }

    #[test]
    fn edit_defaults_to_original_audio_and_enforces_silent_prompt_sections() {
        let edit_in = EditInput::from_wire_value(json!({
            "plate": "plate_vid",
            "edit": "character_swap",
            "prompt": {
                "text": "subject_definitions:\n<Subject 1> is the person from <Picture 1>.\nThe synchronized soundtrack of the guide plate is reused unchanged.\n\nsummary:\n[video editing + reference generation + audio reuse] Replace the dancer.\n\nretention_analysis:\nSoundtrack of the guide plate: fully_copy - reused.\n\ndetailed_description:\n[Shot 1] <Subject 1> dances.\n\noverall_soundscape:\nPreserve the original soundtrack.\n\nnon_diegetic_music:\nUpbeat pop music.",
                "references": [
                    { "key": "Picture 1", "type": "image", "file": "eve_face" }
                ]
            }
        }))
        .expect("parse EditInput");
        let MinimaxH3PreparedRequest::Standard(req) =
            prepare_edit_request(&edit_in, (None, None)).expect("prepare edit")
        else {
            panic!("expected Standard");
        };
        assert_eq!(req.audio_mode, H3AudioMode::Original);
        assert!(!req.successor_carry_audio);
        assert!(req.effective_prompt.starts_with("body_swap:\n\n"));
        assert!(req.effective_prompt.contains("overall_soundscape:\nN/A"));
        assert!(req.effective_prompt.contains("non_diegetic_music:\nN/A"));
        assert!(!req.effective_prompt.contains("Upbeat pop music"));
        assert!(!req.effective_prompt.contains("audio reuse"));
        assert!(!req.effective_prompt.contains("Soundtrack of the guide plate"));

        // Generate with `audio: "original"` + `<Video 1>` (Akatz flow) disables video ref audio
        // conditioning and suppresses dangling `<Audio 1>` warnings.
        let akatz_in = GenerateInput::from_wire_value(json!({
            "audio": "original",
            "prompt": {
                "text": "subject_definitions:\n<Subject 1> is from <Picture 1>.\n<Video 1> is the source clip.\n<Audio 1> is copied.\n\nsummary:\n[video editing + reference generation + audio reuse] Swap subject.\n\ndetailed_description:\n[Shot 1] <Subject 1> dances.\n\noverall_soundscape:\nThe soundtrack <Audio 1> is copied in full.\n\nnon_diegetic_music:\nN/A",
                "references": [
                    { "key": "Picture 1", "type": "image", "file": "eve_face" },
                    { "key": "Video 1", "type": "video", "file": "studio_vid" }
                ]
            }
        }))
        .expect("parse GenerateInput audio=original");
        let MinimaxH3PreparedRequest::Standard(akatz_req) =
            prepare_generate_request(&akatz_in, (None, None)).expect("prepare akatz")
        else {
            panic!("expected Standard");
        };
        assert_eq!(akatz_req.audio_mode, H3AudioMode::Original);
        assert!(akatz_req.warnings.is_empty(), "warnings: {:?}", akatz_req.warnings);
        assert_eq!(akatz_req.references[1].has_audio, Some(false));
        assert!(akatz_req.effective_prompt.contains("overall_soundscape:\nN/A"));
        assert!(akatz_req.effective_prompt.contains("non_diegetic_music:\nN/A"));
        assert!(!akatz_req.effective_prompt.contains("<Audio 1>"));

        // Explicit audio reference under `audio: "mute"` is dropped before `segment_call` with a
        // clear warning and leaves no dangling `<Audio 1>` tag in the prompt.
        let mute_with_audio_ref = GenerateInput::from_wire_value(json!({
            "audio": "mute",
            "prompt": {
                "text": "<Hero> dances to <BGM>.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "eve_face" },
                    { "key": "BGM", "type": "audio", "file": "song_wav" }
                ]
            }
        }))
        .expect("parse GenerateInput mute + audio ref");
        let MinimaxH3PreparedRequest::Standard(mute_req) =
            prepare_generate_request(&mute_with_audio_ref, (None, None)).expect("prepare mute")
        else {
            panic!("expected Standard");
        };
        assert_eq!(mute_req.references.len(), 1);
        assert!(
            mute_req.warnings.iter().any(|w| w.contains("<BGM>") && w.contains("ignores supplied audio")),
            "expected ignored audio ref warning, got: {:?}",
            mute_req.warnings
        );
        assert!(!mute_req.effective_prompt.contains("<Audio 1>"));
    }
}
