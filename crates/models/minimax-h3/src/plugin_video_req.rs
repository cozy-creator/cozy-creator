//! Pure-Rust typed request normalization, story/prompt assembly, and canvas/frame geometry for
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
use std::path::PathBuf;

use cozy_model_catalog::models::minimax_h3::{
    EditInput, Fl2vaSegmentInput, GenerateInput, Ref2vaSegmentInput, RegenerateShotInput,
    RetakeInput, UpscaleInput,
};
use cozy_model_catalog::models::orbit::OrbitInput;
use cozy_plugin_spec::{AspectRatio, MediaKind, PromptReference, StagedMedia};
use steppe_h3_video::SteppeUpscaleOptions;
use strassen::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload};
use strassen::{DenoiseGeometry, Error, Result, SmArch};
use strassen_media::mux::Mp4Reader;
use strassen_model::{
    EntrypointPrepareHints, ModelError, Result as ModelResult, TextEncodeRefMedia,
    TextEncodeRequest, TextEncodeVideoClip,
};
use tensorfs::sha256::hex_digest;

use crate::checkpoints::fit_cover_center_crop_rgb8;
use crate::continuation::{Carry, RETAKE_PREFIX_FRAMES};
use crate::orbit::{
    ORBIT_GENERATED_FRAMES, ORBIT_LOOP_FRAMES, ORBIT_LORA_REF, OrbitLoopMode,
    OrbitOrchestrationPlan, orbit_metadata_json, plan_orbit_turn,
};
use crate::plates::{H3AdapterKind, PlateMode, inject_plate_trigger};
use crate::ref2va::{RefKind, validate_reference_policy, within_ratio};
use crate::regenerate::{H3_REGENERATE_STARTS, RegeneratePreset, RegenerateResolution};
use crate::story::{self as h3_story, SegmentCallOptions, StoryReference, StoryReferenceKind};
use crate::{
    CanvasSize, H3_AUDIO_CHANNELS, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH,
    H3_FPS, H3_FRAMES_PER_CHUNK, H3_LATENTS_PER_CHUNK, H3_MAX_DURATION_S, H3_MAX_FRAMES,
    H3_MIN_DURATION_S, H3_MIN_FRAMES, MinimaxH3Variant, align_num_frames,
    audio_latent_num_frames, frames_for_duration, resolve_canvas_size, video_latent_num_frames,
};

/// Default video duration in seconds when omitted from the request payload.
pub const H3_DEFAULT_DURATION_S: u32 = 5;
/// Default full denoising steps for MiniMax-H3 (Owner decision 2026-12-13).
pub const H3_DEFAULT_FULL_STEPS: usize = 30;
/// Default PDD-8 Turbo denoising steps for MiniMax-H3.
pub const H3_DEFAULT_TURBO_STEPS: usize = 8;
/// Default reference image short edge for Ref2VA standard/draft profiles (`h3.py`).
pub const H3_DEFAULT_REF_IMAGE_SHORT_EDGE: u32 = 1024;
/// Default start noise strength for `minimax-h3/upscale`.
pub const H3_UPSCALE_DEFAULT_STRENGTH: f64 = 0.7;

/// Input media source carried in a prepared MiniMax-H3 request (already-resolved Engine staged
/// path, or internal in-memory buffers for Orbit orchestration and tests).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// Unresolved reference during `PrepareRequest` before `Invoke.inputs` arrives.
    Ref { field: String, value: String },
    /// Staged path resolved once at the runtime boundary from `Invoke.inputs`.
    Staged(PathBuf),
    /// First visible RGB frame of this edit's aligned guide. Resolved once at decode time.
    PlateOpening,
    InlineRgb {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    InlineVideo {
        width: u32,
        height: u32,
        /// Tightly-packed RGB8 frames (`num_frames * height * width * 3`).
        rgb_frames: Vec<u8>,
        num_frames: usize,
        fps: f64,
        audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
    },
    InlineAudio {
        left: Vec<f32>,
        right: Vec<f32>,
        sample_rate: u32,
    },
    InlineBytes(Vec<u8>),
}

impl MediaSource {
    /// Construct from a boundary-decoded [`StagedMedia`] handle (resolved in-place on `Invoke`).
    pub fn from_staged_media(field: &str, media: &StagedMedia) -> Self {
        if let Some(path) = media.resolved().and_then(|r| r.path()) {
            Self::Staged(path.to_path_buf())
        } else {
            Self::Ref {
                field: field.to_owned(),
                value: media.id().to_owned(),
            }
        }
    }

    /// Probe image `(width, height)` from inline RGB or a staged image file without full decode.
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

    /// Probe video `(width, height)` from inline video or a staged MP4 file.
    pub fn probe_video_dimensions(&self) -> Option<(u32, u32)> {
        match self {
            Self::InlineVideo { width, height, .. } => {
                (*width > 0 && *height > 0).then_some((*width, *height))
            }
            Self::Staged(path) => Mp4Reader::probe(path)
                .ok()
                .and_then(|p| (p.width > 0 && p.height > 0).then_some((p.width, p.height))),
            _ => None,
        }
    }

    /// Probe video total frame count on H3's 24 fps presentation clock, returning
    /// `(frames_at_24fps, is_exact_24fps_count)`.
    pub fn probe_video_24fps_frame_count(&self) -> Option<(usize, bool)> {
        match self {
            Self::InlineVideo {
                num_frames, fps, ..
            } => {
                if *num_frames == 0 {
                    return None;
                }
                if !fps.is_finite() || *fps <= 0.0 || (*fps - f64::from(H3_FPS)).abs() <= 0.05 {
                    Some((*num_frames, true))
                } else {
                    let frames = (((*num_frames as f64) / *fps) * f64::from(H3_FPS))
                        .round()
                        .max(1.0) as usize;
                    Some((frames, false))
                }
            }
            Self::Staged(path) => {
                let probe = Mp4Reader::probe(path).ok()?;
                let fps = probe.fps();
                if fps.is_finite()
                    && (fps - f64::from(H3_FPS)).abs() <= 0.05
                    && let Some(fc) = probe.frame_count
                    && fc > 0
                {
                    return Some((fc as usize, true));
                }
                if let Some(dur) = probe.duration_secs
                    && dur.is_finite()
                    && dur > 0.0
                {
                    let frames = (dur * f64::from(H3_FPS)).round().max(1.0) as usize;
                    return Some((frames, false));
                }
                if let Some(fc) = probe.frame_count
                    && fc > 0
                    && fps.is_finite()
                    && fps > 0.0
                {
                    let frames = (((fc as f64) / fps) * f64::from(H3_FPS)).round().max(1.0) as usize;
                    return Some((frames, false));
                }
                None
            }
            _ => None,
        }
    }

    /// Probe whether a video source carries a non-empty audio track (`None` when unprobed).
    pub fn probe_video_has_audio(&self) -> Option<bool> {
        match self {
            Self::InlineVideo { audio_stereo, .. } => Some(
                audio_stereo
                    .as_ref()
                    .is_some_and(|(l, r)| !l.is_empty() && !r.is_empty()),
            ),
            Self::Staged(path) => Mp4Reader::probe(path).ok().map(|p| p.has_audio),
            _ => None,
        }
    }
}

/// Ordered reference entry in a prepared [`MinimaxH3Request`].
#[derive(Debug, Clone, PartialEq)]
pub struct H3ReferenceInput {
    pub kind: RefKind,
    pub source: MediaSource,
    /// Optional explicit flag for whether a video reference carries audio (probed if `None`).
    pub has_audio: Option<bool>,
}

/// User or plate LoRA adapter descriptor from a MiniMax-H3 request.
#[derive(Debug, Clone, PartialEq)]
pub struct H3LoraRequest {
    pub name: String,
    pub path: Option<PathBuf>,
    pub model_ref: Option<String>,
    pub strength: f32,
    pub kind: H3AdapterKind,
}

/// Continuation (`AVContext` v3) request parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationRequest {
    pub source: MediaSource,
    pub carry_frames: u32,
    pub carry_audio: bool,
}

/// Retake (`[start_s, end_s]`) request parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct RetakeRequest {
    pub start_s: f64,
    pub end_s: f64,
    pub source_video: Option<MediaSource>,
    pub suffix_context: Option<MediaSource>,
}

/// Validated `minimax-h3/generate` `pickup` continuation (`{ take: { file, latents, own }, out_frame }`).
#[derive(Debug, Clone, PartialEq)]
pub struct PickupRequest {
    pub take_video: Option<MediaSource>,
    pub latents: Option<MediaSource>,
    pub own: bool,
    pub out_frame: u32,
    pub carry_frames: u32,
}

/// Normalized, validated MiniMax-H3 video+audio generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimaxH3Request {
    pub prompt: String,
    /// Prompt after exact-case plate trigger injection (identical to `prompt` if `plate` is `None`).
    pub effective_prompt: String,
    pub references: Vec<H3ReferenceInput>,
    pub first_frame: Option<MediaSource>,
    pub last_frame: Option<MediaSource>,
    pub plate: Option<PlateMode>,
    pub guide_video: Option<MediaSource>,
    /// A video edit reference is moved into `guide_video` during binding. A
    /// dedicated plate or source video uses the same slot without being a reference.
    pub has_ref_anchor: bool,
    pub continuation: Option<ContinuationRequest>,
    pub pickup: Option<PickupRequest>,
    pub retake: Option<RetakeRequest>,
    pub turbo: bool,
    pub duration_s: u32,
    pub num_frames: u32,
    /// Whether the caller explicitly pinned `duration_s` / `duration` or `num_frames` / `frames`.
    pub explicit_duration: bool,
    pub width: u32,
    pub height: u32,
    pub aspect_ratio: Option<String>,
    /// Whether the caller explicitly pinned `aspect_ratio`, `width`, or `height`.
    pub explicit_dimensions: bool,
    pub steps: usize,
    pub seed: u64,
    /// Runtime LoRAs populated strictly from trusted internal bindings (e.g. Orbit's worker-extracted
    /// `orb360` LoRA slot); never populated from raw filesystem paths in request JSON.
    pub loras: Vec<H3LoraRequest>,
    pub export_av_context: bool,
    pub successor_carry_frames: u32,
    pub successor_carry_audio: bool,
    /// Optional Steppe-H3-Video latent 2× spatial / 2× temporal upscaling applied directly to
    /// normalized `[1, 24, T, H, W]` video latents right before `H3ViTDecoder`.
    pub steppe_upscale: Option<SteppeUpscaleOptions>,
    /// Quality-to-speed inference profile (`exact | quality | fast [default] | aggressive`).
    /// Owner decision (2026-12-11): defaults to `Fast` (4+4 Sol on Turbo, 10+20 on Regular).
    pub profile: InferenceProfile,
    /// Optional explicit attention backend override (populated by host envelope on Invoke).
    pub attention_backend: Option<AttentionBackend>,
    /// Non-fatal prompt/reference normalization warnings emitted during request preparation.
    pub warnings: Vec<String>,
}

/// Resolve default `(duration_s, num_frames)` for a plate edit when `duration_s` is omitted:
/// probe the plate's 24 fps frame count and clamp onto H3's `17n + 5` grid
/// (`H3_MIN_FRAMES..=H3_MAX_FRAMES`), falling back to `(H3_MAX_DURATION_S, H3_MAX_FRAMES)` only
/// when the plate is not yet staged or unreadable.
pub(crate) fn resolve_plate_default_frames(guide_video: Option<&MediaSource>) -> (u32, u32) {
    if let Some((probed_frames, _exact)) =
        guide_video.and_then(MediaSource::probe_video_24fps_frame_count)
        && let Ok(probed_u32) = u32::try_from(probed_frames)
        && probed_u32 > 0
    {
        let aligned = align_num_frames(probed_u32)
            .unwrap_or(H3_MAX_FRAMES)
            .clamp(H3_MIN_FRAMES, H3_MAX_FRAMES);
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
        let cap = align_num_frames(requested_target_frames.max(H3_MIN_FRAMES))
            .unwrap_or(H3_MAX_FRAMES)
            .clamp(H3_MIN_FRAMES, H3_MAX_FRAMES);
        let (target_frames, guide_frames) = match source_frames_24fps.filter(|&n| n > 0) {
            Some(src_f) => {
                let src_u32 = u32::try_from(src_f).unwrap_or(u32::MAX);
                let aligned = align_num_frames(src_u32)
                    .unwrap_or(H3_MAX_FRAMES)
                    .clamp(H3_MIN_FRAMES, H3_MAX_FRAMES);
                let target = aligned.min(cap);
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

/// Single-authority execution mode for a [`MinimaxH3Request`], shared across prompt formatting,
/// Qwen3-VL encoder routing, and DiT trunk selection.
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

/// Resolve H3 video canvas dimensions `(width, height)` on the 32px grid from arbitrary source
/// media dimensions (clamping aspect ratios past 4:1 via `within_ratio`).
pub(crate) fn resolve_canvas_from_media_dims(raw_w: u32, raw_h: u32) -> Option<(u32, u32)> {
    if raw_w == 0 || raw_h == 0 {
        return None;
    }
    let (cw, ch) = within_ratio(raw_w, raw_h);
    resolve_canvas_size(f64::from(cw), f64::from(ch))
        .ok()
        .map(|c| (c.width, c.height))
}

struct ParsedStoryRef {
    input: H3ReferenceInput,
    story: StoryReference,
    always_include: bool,
}

fn inject_plate_trigger_preserving_sections(prompt: &str, mode: PlateMode) -> String {
    let trimmed = prompt.trim();
    if h3_story::starts_with_section_header(trimmed) {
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

fn parse_quality_profile(quality: &str) -> ModelResult<InferenceProfile> {
    match quality.trim().to_ascii_lowercase().as_str() {
        "" | "standard" => Ok(InferenceProfile::Fast),
        "full" => Ok(InferenceProfile::Quality),
        "draft" => Ok(InferenceProfile::Aggressive),
        other => Err(ModelError::InvalidInput(format!(
            "minimax-h3 `quality` must be full|standard|draft, got {other:?}"
        ))),
    }
}

fn validate_retake_bounds(start_s: f64, end_s: f64) -> ModelResult<()> {
    if !start_s.is_finite() || !end_s.is_finite() || start_s < 0.0 || end_s <= start_s {
        return Err(ModelError::InvalidInput(format!(
            "`retake` bounds [{start_s}, {end_s}] must be finite with 0 <= start_s < end_s"
        )));
    }
    Ok(())
}

fn parse_typed_prompt_references(refs: &[PromptReference]) -> Vec<ParsedStoryRef> {
    let mut out = Vec::with_capacity(refs.len());
    let mut dedup: BTreeSet<(String, u8, String)> = BTreeSet::new();
    let mut anon_counts = [0usize; 3];
    for (idx, r) in refs.iter().enumerate() {
        let media_kind = r
            .media
            .resolved()
            .map(|m| m.kind)
            .or_else(|| r.media.kind())
            .unwrap_or(MediaKind::Image);
        let is_edit = r
            .role
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("edit"));
        let asset_type = r.asset_type.as_deref().unwrap_or("");
        let (ref_kind, story_kind, slot_idx, prefix, has_audio) = match media_kind {
            MediaKind::Image => (
                RefKind::Image,
                if is_edit {
                    StoryReferenceKind::EditImage
                } else {
                    StoryReferenceKind::from_image_asset_type(asset_type, false)
                },
                0usize,
                "Image",
                Some(false),
            ),
            MediaKind::Video => (
                RefKind::Video,
                if is_edit {
                    StoryReferenceKind::AnchorVideo
                } else {
                    StoryReferenceKind::Video
                },
                1usize,
                "Video",
                None,
            ),
            MediaKind::Audio => (
                RefKind::Audio,
                StoryReferenceKind::Audio,
                2usize,
                "Audio",
                Some(true),
            ),
        };
        let trimmed_name = r.name.trim();
        let (name, always_include) = if !trimmed_name.is_empty() {
            (trimmed_name.to_owned(), false)
        } else {
            anon_counts[slot_idx] += 1;
            (format!("{prefix} {}", anon_counts[slot_idx]), true)
        };
        let dedup_key = (
            h3_story::name_key(&name),
            slot_idx as u8,
            r.media.id().to_owned(),
        );
        if !dedup.insert(dedup_key) {
            continue;
        }
        let field_label = format!("prompt.references.{idx}.file");
        let source = MediaSource::from_staged_media(&field_label, &r.media);
        let story = StoryReference::new(name, story_kind)
            .with_description(r.description.as_deref().unwrap_or("").trim().to_owned());
        out.push(ParsedStoryRef {
            input: H3ReferenceInput {
                kind: ref_kind,
                source,
                has_audio,
            },
            story,
            always_include,
        });
    }
    out
}

fn resolve_h3_dimensions(
    aspect_ratio_opt: Option<&AspectRatio>,
    canvas_wh: Option<(u32, u32)>,
    dim_overrides: (Option<u32>, Option<u32>),
    warnings: &mut Vec<String>,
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
        None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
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
        let rule = strassen_media::fit::SizeRule::new(
            H3_CANVAS_MULTIPLE,
            H3_CANVAS_MULTIPLE,
            4096,
        );
        let (w, h, warn) = rule.snap_explicit_size(
            explicit_w.unwrap_or(u64::from(default_w)),
            explicit_h.unwrap_or(u64::from(default_h)),
        );
        if let Some(msg) = warn {
            tracing::warn!(model = "minimax-h3", "{msg}");
            warnings.push(msg);
        }
        (w, h)
    } else {
        (default_w, default_h)
    };
    Ok((width, height, aspect_ratio, explicit_dimensions))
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
        let bounded = if aligned < H3_MIN_FRAMES {
            warnings.push(format!(
                "requested {raw_f} frames is below MiniMax-H3's trained {H3_MIN_DURATION_S} s \
                 minimum ({H3_MIN_FRAMES} frames); sampling {H3_MIN_FRAMES} frames"
            ));
            H3_MIN_FRAMES
        } else {
            aligned
        };
        let dur = bounded.div_ceil(H3_FPS).max(1);
        return Ok((dur, bounded, explicit_duration));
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
        let aligned =
            frames_for_duration(d).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let bounded = if aligned < H3_MIN_FRAMES {
            warnings.push(format!(
                "requested duration {d} s is below MiniMax-H3's trained {H3_MIN_DURATION_S} s \
                 minimum ({H3_MIN_FRAMES} frames); sampling {H3_MIN_FRAMES} frames"
            ));
            H3_MIN_FRAMES
        } else {
            aligned
        };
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
        let dur = bounded.div_ceil(H3_FPS).max(1);
        return Ok((dur, bounded, false));
    }
    if is_plate_edit {
        let (dur, frames) = resolve_plate_default_frames(guide_video);
        return Ok((dur, frames, false));
    }
    let dur = H3_DEFAULT_DURATION_S;
    let aligned = frames_for_duration(dur).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    Ok((dur, aligned, false))
}

struct StandardH3Plan {
    prompt: String,
    parsed_refs: Vec<ParsedStoryRef>,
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
    quality: String,
    seed: u64,
    export_av_context: bool,
    successor_carry_frames: u32,
    successor_carry_audio: bool,
}

fn build_standard_h3_request(plan: StandardH3Plan) -> ModelResult<MinimaxH3Request> {
    let mut warnings = Vec::new();
    let mut guide_video = plan.guide_video;
    let anchor_ref_indices: Vec<usize> = plan
        .parsed_refs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.story.kind == StoryReferenceKind::AnchorVideo)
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
    if !plan.parsed_refs.is_empty()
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
        let mut story_refs: Vec<StoryReference> = plan
            .parsed_refs
            .iter()
            .enumerate()
            .map(|(idx, r)| r.story.clone().with_source_index(idx))
            .collect();
        if is_plate_edit && !has_ref_anchor {
            story_refs.push(StoryReference::new("Plate", StoryReferenceKind::AnchorVideo));
        }
        warnings.extend(h3_story::unique_names(&mut story_refs));

        let mut forced = BTreeSet::new();
        for sref in &story_refs {
            if sref.kind == StoryReferenceKind::AnchorVideo {
                forced.insert(sref.name.clone());
            } else if let Some(idx) = sref.source_index
                && (idx < plan.bound_count || plan.parsed_refs[idx].always_include)
            {
                forced.insert(sref.name.clone());
            }
        }

        let opts = SegmentCallOptions {
            forced,
            keyframes: plan.first_frame.is_some() || plan.last_frame.is_some(),
            continues: plan.continuation.is_some() || plan.pickup.is_some(),
        };
        let call = h3_story::segment_call(&plan.prompt, &story_refs, &opts);
        warnings.extend(call.warnings);

        for (idx, bound) in story_refs.iter().take(plan.bound_count).enumerate() {
            let selected = call
                .references
                .iter()
                .any(|r| r.source_index == Some(idx) && r.voice_owner.is_none());
            if !selected {
                return Err(ModelError::InvalidInput(format!(
                    "H3 could not include all media bound to <{}>. Check the reference limits and include a visual reference with audio.",
                    bound.name
                )));
            }
        }

        let mut final_refs = Vec::with_capacity(call.references.len());
        for sref in &call.references {
            if sref.kind == StoryReferenceKind::AnchorVideo {
                continue;
            }
            if let Some(idx) = sref.source_index {
                final_refs.push(plan.parsed_refs[idx].input.clone());
            }
        }
        if !final_refs.is_empty() {
            let kinds: Vec<RefKind> = final_refs.iter().map(|r| r.kind).collect();
            validate_reference_policy(&kinds)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        }
        let active_call_prompt = (!call.references.is_empty()).then_some(call.prompt);
        (final_refs, active_call_prompt)
    } else {
        (Vec::new(), None)
    };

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
    let synthesized_prompt = if execution_mode.is_base_mode() {
        h3_story::fl2va_prompt(
            &plan.prompt,
            plan.first_frame.is_some(),
            plan.last_frame.is_some(),
            f64::from(duration_s),
        )
    } else if let Some(call_prompt) = call_prompt_opt {
        h3_story::encoder_prompt(false, &call_prompt)
    } else {
        let normalized = h3_story::normalize_prompt_headers(&plan.prompt);
        h3_story::encoder_prompt(false, &normalized)
    };
    let effective_prompt = match plan.plate {
        Some(mode) => inject_plate_trigger_preserving_sections(&synthesized_prompt, mode),
        None => synthesized_prompt,
    };

    let (width, height, aspect_ratio, explicit_dimensions) = resolve_h3_dimensions(
        plan.aspect_ratio.as_ref(),
        plan.canvas_wh,
        plan.dim_overrides,
        &mut warnings,
    )?;

    let turbo = plan.requested_turbo && plan.explicit_steps.is_none();
    let default_steps = if turbo {
        H3_DEFAULT_TURBO_STEPS
    } else {
        H3_DEFAULT_FULL_STEPS
    };
    let steps = match plan.explicit_steps {
        None => default_steps,
        Some(s) if (1..=200).contains(&s) => s as usize,
        Some(_) => return Err(ModelError::InvalidInput("`steps` must be in 1..=200".into())),
    };

    if plan.export_av_context {
        Carry::new(plan.successor_carry_frames, plan.successor_carry_audio)
            .map_err(|e| ModelError::InvalidInput(format!("invalid carry config: {e}")))?;
    }
    let profile = parse_quality_profile(&plan.quality)?;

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
        duration_s,
        num_frames,
        explicit_duration,
        width,
        height,
        aspect_ratio,
        explicit_dimensions,
        steps,
        seed: plan.seed,
        loras: Vec::new(),
        export_av_context: plan.export_av_context,
        successor_carry_frames: plan.successor_carry_frames,
        successor_carry_audio: plan.successor_carry_audio,
        steppe_upscale: None,
        profile,
        attention_backend: None,
        warnings,
    };
    req.refresh_canvas_from_media();
    req.refresh_plate_frames_from_media();
    Ok(req)
}

fn parse_canvas_vec(canvas: &[i64]) -> ModelResult<Option<(u32, u32)>> {
    if canvas.is_empty() {
        return Ok(None);
    }
    if canvas.len() != 2 || canvas[0] <= 0 || canvas[1] <= 0 {
        return Err(ModelError::InvalidInput(format!(
            "`canvas` must be `[width, height]` with positive integers, got {canvas:?}"
        )));
    }
    Ok(Some((canvas[0] as u32, canvas[1] as u32)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`GenerateInput`].
pub fn prepare_generate_request(
    input: &GenerateInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let parsed_refs = parse_typed_prompt_references(&input.prompt.references);
    let bound_count = parsed_refs.len();
    let carry_frames = u32::try_from(input.carried_frames).map_err(|_| {
        ModelError::InvalidInput(format!(
            "invalid `carried_frames`: {}",
            input.carried_frames
        ))
    })?;
    let mut continuation = None;
    let pickup = if let Some(ref p) = input.pickup {
        Carry::new(carry_frames, true)
            .map_err(|e| ModelError::InvalidInput(format!("invalid pickup carry_frames: {e}")))?;
        let take_video = p
            .take
            .video
            .as_ref()
            .map(|m| MediaSource::from_staged_media("pickup.take.file", m));
        let latents = p
            .take
            .latents
            .as_ref()
            .map(|m| MediaSource::from_staged_media("pickup.take.latents", m));
        if let Some(ref lat) = latents {
            continuation = Some(ContinuationRequest {
                source: lat.clone(),
                carry_frames,
                carry_audio: true,
            });
        }
        Some(PickupRequest {
            take_video,
            latents,
            own: p.take.own,
            out_frame: p.out_frame,
            carry_frames,
        })
    } else {
        None
    };

    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        first_frame: input
            .first_frame
            .as_ref()
            .map(|m| MediaSource::from_staged_media("first_frame", m)),
        last_frame: input
            .last_frame
            .as_ref()
            .map(|m| MediaSource::from_staged_media("last_frame", m)),
        plate: None,
        guide_video: None,
        continuation,
        pickup,
        retake: None,
        explicit_frames: None,
        explicit_duration_s: Some(input.duration_s),
        aspect_ratio: input.aspect_ratio.clone(),
        canvas_wh: None,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality.clone(),
        seed: input.seed.unwrap_or(42),
        export_av_context: true,
        successor_carry_frames: carry_frames,
        successor_carry_audio: true,
    })?;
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
    // opening visible to both encoders as a scene, never a fixed keyframe.
    if !parsed_refs.iter().any(|r| r.input.kind == RefKind::Image) {
        parsed_refs.push(ParsedStoryRef {
            input: H3ReferenceInput {
                kind: RefKind::Image,
                source: MediaSource::PlateOpening,
                has_audio: Some(false),
            },
            story: StoryReference::new("Plate opening", StoryReferenceKind::WorldState),
            always_include: true,
        });
    }
    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        first_frame: None,
        last_frame: None,
        plate: Some(mode),
        guide_video: Some(MediaSource::from_staged_media("plate", &input.plate)),
        continuation: None,
        pickup: None,
        retake: None,
        explicit_frames: None,
        explicit_duration_s: input.duration_s,
        aspect_ratio: None,
        canvas_wh: None,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: None,
        quality: input.quality.clone(),
        seed: input.seed.unwrap_or(42),
        export_av_context: true,
        successor_carry_frames: 22,
        successor_carry_audio: true,
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`RetakeInput`].
pub fn prepare_retake_request(
    input: &RetakeInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    validate_retake_bounds(input.start_s, input.end_s)?;
    let source_video = input
        .video
        .video
        .as_ref()
        .map(|m| MediaSource::from_staged_media("video", m))
        .ok_or_else(|| {
            ModelError::InvalidInput("minimax-h3/retake requires a staged `video` input".into())
        })?;
    let parsed_refs = parse_typed_prompt_references(&input.prompt.references);
    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        first_frame: None,
        last_frame: None,
        plate: None,
        guide_video: None,
        continuation: None,
        pickup: None,
        retake: Some(RetakeRequest {
            start_s: input.start_s,
            end_s: input.end_s,
            source_video: Some(source_video),
            suffix_context: None,
        }),
        explicit_frames: None,
        explicit_duration_s: None,
        aspect_ratio: None,
        canvas_wh: None,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: None,
        quality: input.quality.clone(),
        seed: input.seed.unwrap_or(42),
        export_av_context: true,
        successor_carry_frames: 22,
        successor_carry_audio: true,
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`Fl2vaSegmentInput`].
pub fn prepare_fl2va_segment_request(
    input: &Fl2vaSegmentInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let canvas_wh = parse_canvas_vec(&input.canvas)?;
    let export_av_context = input.next_context_frames > 0 || input.latents;
    let successor_carry_frames = if input.next_context_frames > 0 {
        input.next_context_frames as u32
    } else {
        22
    };
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.clone(),
        parsed_refs: Vec::new(),
        bound_count: 0,
        first_frame: input
            .first_frame
            .as_ref()
            .map(|m| MediaSource::from_staged_media("first_frame", m)),
        last_frame: input
            .last_frame
            .as_ref()
            .map(|m| MediaSource::from_staged_media("last_frame", m)),
        plate: None,
        guide_video: None,
        continuation: None,
        pickup: None,
        retake: None,
        explicit_frames: None,
        explicit_duration_s: Some(input.duration_s as f64),
        aspect_ratio: None,
        canvas_wh,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality.clone(),
        seed: input.seed,
        export_av_context,
        successor_carry_frames,
        successor_carry_audio: input.next_context_audio,
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`Ref2vaSegmentInput`].
pub fn prepare_ref2va_segment_request(
    input: &Ref2vaSegmentInput,
    dim_overrides: (Option<u32>, Option<u32>),
) -> ModelResult<MinimaxH3PreparedRequest> {
    let canvas_wh = parse_canvas_vec(&input.canvas)?;
    let mut parsed_refs = Vec::with_capacity(input.assets.len());
    let mut anon_counts = [0usize; 3];
    let mut video_meta_idx = 0usize;
    for (idx, item) in input.assets.iter().enumerate() {
        let media_kind = item
            .asset
            .resolved()
            .map(|m| m.kind)
            .or_else(|| item.asset.kind())
            .unwrap_or(MediaKind::Image);
        let (ref_kind, story_kind, slot_idx, prefix, has_audio) = match media_kind {
            MediaKind::Image => (
                RefKind::Image,
                StoryReferenceKind::Character,
                0usize,
                "Image",
                Some(false),
            ),
            MediaKind::Video => {
                let is_anchor = input
                    .videos
                    .get(video_meta_idx)
                    .and_then(|v| v.anchor)
                    .unwrap_or(false);
                video_meta_idx += 1;
                (
                    RefKind::Video,
                    if is_anchor {
                        StoryReferenceKind::AnchorVideo
                    } else {
                        StoryReferenceKind::Video
                    },
                    1usize,
                    "Video",
                    None,
                )
            }
            MediaKind::Audio => (
                RefKind::Audio,
                StoryReferenceKind::Audio,
                2usize,
                "Audio",
                Some(true),
            ),
        };
        let explicit_label = item
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let (name, always_include) = match explicit_label {
            Some(l) => (l.to_owned(), true),
            None => {
                anon_counts[slot_idx] += 1;
                (format!("{prefix} {}", anon_counts[slot_idx]), true)
            }
        };
        let field_label = format!("assets[{idx}].asset");
        let source = MediaSource::from_staged_media(&field_label, &item.asset);
        parsed_refs.push(ParsedStoryRef {
            input: H3ReferenceInput {
                kind: ref_kind,
                source,
                has_audio,
            },
            story: StoryReference::new(name, story_kind),
            always_include,
        });
    }

    let carry_in = if input.context_frames > 0 {
        input.context_frames as u32
    } else {
        22
    };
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
    let pickup = if let Some(ref held) = input.held {
        let take_video = Some(MediaSource::from_staged_media("held.video", &held.video));
        let latents = held
            .latents
            .as_ref()
            .map(|l| MediaSource::from_staged_media("held.latents", l));
        if continuation.is_none()
            && let Some(ref lat) = latents
        {
            continuation = Some(ContinuationRequest {
                source: lat.clone(),
                carry_frames: carry_in,
                carry_audio: input.context_audio,
            });
        }
        Some(PickupRequest {
            take_video,
            latents,
            own: false,
            out_frame: held.at.max(1) as u32,
            carry_frames: carry_in,
        })
    } else {
        None
    };

    let explicit_frames = (input.frames > 0).then_some(input.frames as u32);
    let explicit_duration_s = input.duration_s.map(|d| d as f64);
    let export_av_context = input.next_context_frames > 0 || input.latents;
    let successor_carry_frames = if input.next_context_frames > 0 {
        input.next_context_frames as u32
    } else {
        22
    };
    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.clone(),
        parsed_refs,
        bound_count,
        first_frame: input
            .first_frame
            .as_ref()
            .map(|m| MediaSource::from_staged_media("first_frame", m)),
        last_frame: input
            .last_frame
            .as_ref()
            .map(|m| MediaSource::from_staged_media("last_frame", m)),
        plate: None,
        guide_video: None,
        continuation,
        pickup,
        retake: None,
        explicit_frames,
        explicit_duration_s,
        aspect_ratio: None,
        canvas_wh,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality.clone(),
        seed: input.seed,
        export_av_context,
        successor_carry_frames,
        successor_carry_audio: input.next_context_audio,
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

impl MinimaxH3Request {
    /// Construct a `MinimaxH3Request` internally for the `orbit` (`orb360`) orchestrator.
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
        orb360_lora_path: Option<PathBuf>,
    ) -> Result<Self> {
        let num_frames =
            align_num_frames(generated_frames).map_err(|e| Error::Config(e.to_string()))?;
        let duration_s = num_frames.div_ceil(H3_FPS).max(1);
        let steps = if turbo {
            H3_DEFAULT_TURBO_STEPS
        } else {
            H3_DEFAULT_FULL_STEPS
        };
        let story_refs = vec![
            StoryReference::new("Image 1", StoryReferenceKind::Character).with_source_index(0),
        ];
        let mut forced = BTreeSet::new();
        forced.insert("Image 1".to_owned());
        let opts = SegmentCallOptions {
            forced,
            keyframes: true,
            continues: false,
        };
        let call = h3_story::segment_call(caption, &story_refs, &opts);
        let effective_prompt = h3_story::encoder_prompt(false, &call.prompt);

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
        let loras = orb360_lora_path
            .map(|path| {
                vec![H3LoraRequest {
                    name: "orb360".to_owned(),
                    path: Some(path),
                    model_ref: None,
                    strength: 1.0,
                    kind: H3AdapterKind::Orb360,
                }]
            })
            .unwrap_or_default();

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
            duration_s,
            num_frames,
            explicit_duration: true,
            width,
            height,
            aspect_ratio: None,
            explicit_dimensions: true,
            steps,
            seed,
            loras,
            export_av_context: true,
            successor_carry_frames: 22,
            successor_carry_audio: true,
            steppe_upscale: None,
            profile: InferenceProfile::Fast,
            attention_backend: None,
            warnings: call.warnings,
        })
    }

    pub fn resolve_attention_policy(&self, arch: SmArch) -> Result<AttentionPolicy> {
        let workload = if self.turbo {
            ModelWorkload::H3Turbo
        } else {
            ModelWorkload::H3Regular
        };
        let base = AttentionPolicy::from_table(workload, self.profile, arch);
        match self.attention_backend {
            Some(backend) => base.with_validated_backend(backend, arch),
            None => Ok(base),
        }
    }

    pub fn resolve_decoder_attention_policy(&self, arch: SmArch) -> Result<AttentionPolicy> {
        let base = AttentionPolicy::from_table(ModelWorkload::VaeOrDecoder, self.profile, arch);
        match self.attention_backend {
            Some(backend) => base.with_validated_backend(backend, arch),
            None => Ok(base),
        }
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
            hints.set_feature("pickup_out_frame", pick.out_frame);
        }
        hints.set_feature("has_retake", self.retake.is_some());
        hints.set_feature("lora_count", self.loras.len());
        if let Some(mode) = self.plate {
            hints.set_feature("plate", mode.as_str());
            hints.set_feature("plate_trigger", mode.spec().trigger);
        }
        if let Some(ref ar) = self.aspect_ratio {
            hints.set_feature("aspect_ratio", ar.as_str());
        }
        if let Some(ref steppe) = self.steppe_upscale {
            hints.set_feature("steppe_upscale", steppe.upscale_mode.as_str());
        }
    }

    /// Re-probe a plate edit's 24 fps frame count once staged media paths are resolved so
    /// Stage-2 admission plans the actual plate length (clamped to `H3_MIN_FRAMES..=H3_MAX_FRAMES`)
    /// instead of assuming the 15 s (362-frame) worst case.
    pub fn refresh_plate_frames_from_media(&mut self) {
        if !self.explicit_duration && self.retake.is_none() && self.guide_video.is_some() {
            let (dur, frames) = resolve_plate_default_frames(self.guide_video.as_ref());
            self.duration_s = dur;
            self.num_frames = frames;
        }
    }

    pub fn refresh_canvas_from_media(&mut self) {
        let holder = self
            .pickup
            .as_ref()
            .and_then(|p| p.take_video.as_ref())
            .or_else(|| self.retake.as_ref().and_then(|r| r.source_video.as_ref()))
            .or(self.guide_video.as_ref());
        if let Some((vw, vh)) = holder.and_then(MediaSource::probe_video_dimensions)
            && let Some((w, h)) = resolve_canvas_from_media_dims(vw, vh)
        {
            self.width = w;
            self.height = h;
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

/// Return `true` when `entrypoint` selects the `minimax-h3/upscale` (Open-H3-Regenerate-2K) path.
pub fn is_minimax_h3_upscale_entrypoint(entrypoint: &str) -> bool {
    matches!(
        entrypoint.trim().to_ascii_lowercase().as_str(),
        "upscale" | "regenerate" | "regenerate_shot" | "regenerate_2k"
    )
}

/// Snap a requested Regenerate-2K strength onto the nearest served start sigma in
/// [`H3_REGENERATE_STARTS`] (`[0.7, 0.8, 0.909375]`).
pub fn snap_regenerate_strength(raw: f64) -> std::result::Result<(f64, Option<String>), String> {
    if !raw.is_finite() || raw <= 0.0 || raw >= 1.0 {
        return Err(format!(
            "minimax-h3/upscale `strength` ({raw}) must be finite and in (0, 1) (supported: 0.7, 0.8, 0.909375)"
        ));
    }
    let nearest = H3_REGENERATE_STARTS
        .iter()
        .copied()
        .min_by(|a, b| (a - raw).abs().total_cmp(&(b - raw).abs()))
        .unwrap_or(H3_UPSCALE_DEFAULT_STRENGTH);
    let warn = if (raw * 1000.0).round() != (nearest * 1000.0).round() {
        Some(format!(
            "strength {raw} runs at {nearest}, the nearest served"
        ))
    } else {
        None
    };
    Ok((nearest, warn))
}

fn regenerate_resolution_str(res: RegenerateResolution) -> &'static str {
    match res {
        RegenerateResolution::R768p => "768p",
        RegenerateResolution::R1080p => "1080p",
        RegenerateResolution::R1440p => "1440p",
        RegenerateResolution::R2160p => "2160p",
    }
}

fn regenerate_preset_str(preset: RegeneratePreset) -> &'static str {
    match preset {
        RegeneratePreset::Full => "full",
        RegeneratePreset::Standard => "standard",
        RegeneratePreset::Draft => "draft",
    }
}

/// Validated `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K) request.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimaxH3UpscaleRequest {
    pub video: MediaSource,
    pub latents: Option<MediaSource>,
    pub prompt: String,
    pub resolution: RegenerateResolution,
    pub strength: f64,
    pub preset: RegeneratePreset,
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
    let resolution = RegenerateResolution::parse(resolution_raw)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let (strength, strength_warn) =
        snap_regenerate_strength(raw_strength).map_err(ModelError::InvalidInput)?;
    if let Some(w) = strength_warn {
        warnings.push(w);
    }
    let preset = RegeneratePreset::parse(quality_raw)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let profile = match preset {
        RegeneratePreset::Full => InferenceProfile::Quality,
        RegeneratePreset::Standard => InferenceProfile::Fast,
        RegeneratePreset::Draft => InferenceProfile::Aggressive,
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

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`UpscaleInput`].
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
        input.strength,
        "standard",
        None,
    )
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`RegenerateShotInput`].
pub fn prepare_regenerate_shot_request(
    input: &RegenerateShotInput,
) -> ModelResult<MinimaxH3PreparedRequest> {
    let video = MediaSource::from_staged_media("video", &input.video);
    let latents = input
        .latents
        .as_ref()
        .map(|l| MediaSource::from_staged_media("latents", &l.0));
    build_upscale_request(
        video,
        latents,
        &input.prompt,
        None,
        &input.resolution,
        input.strength,
        &input.quality,
        Some(input.seed),
    )
}

impl MinimaxH3UpscaleRequest {
    pub fn resolve_attention_policy(&self, arch: SmArch) -> Result<AttentionPolicy> {
        let base = AttentionPolicy::from_table(ModelWorkload::H3Regenerate, self.profile, arch);
        match self.attention_backend {
            Some(backend) => base.with_validated_backend(backend, arch),
            None => Ok(base),
        }
    }

    pub fn resolve_decoder_attention_policy(&self, arch: SmArch) -> Result<AttentionPolicy> {
        let base = AttentionPolicy::from_table(ModelWorkload::VaeOrDecoder, self.profile, arch);
        match self.attention_backend {
            Some(backend) => base.with_validated_backend(backend, arch),
            None => Ok(base),
        }
    }

    pub fn populate_hints_features(&self, hints: &mut EntrypointPrepareHints) {
        let (comp_h, comp_w, kept_h) = self.resolution.canonical_16_9();
        hints.set_feature("entrypoint", "upscale");
        hints.set_feature("resolution", regenerate_resolution_str(self.resolution));
        hints.set_feature("strength", self.strength);
        hints.set_feature("preset", regenerate_preset_str(self.preset));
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
            MediaSource::InlineVideo {
                width,
                height,
                num_frames,
                ..
            } => format!("inline:{width}x{height}x{num_frames}"),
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

/// Detect whether an incoming request targets the `orbit` (`orb360`) turntable orchestrator.
///
/// Routes strictly by canonical catalog ID (`_/orbit`), built-in application ID (`orbit:app`),
/// or exact entrypoint (`orbit`) — never by substring heuristics or payload flags.
pub fn is_orbit_request(application: &str, entrypoint: &str) -> bool {
    let app = application.trim();
    if app.eq_ignore_ascii_case(cozy_model_catalog::models::orbit::SPEC.id)
        || app.eq_ignore_ascii_case(cozy_model_catalog::models::orbit::SPEC.application)
    {
        return true;
    }
    entrypoint.trim().eq_ignore_ascii_case("orbit")
}

/// Resolve default MiniMax-H3 canvas for an `orbit` turn from the subject image dimensions.
pub fn resolve_orbit_subject_canvas(subject_w: u32, subject_h: u32) -> CanvasSize {
    if subject_w == 0 || subject_h == 0 {
        return CanvasSize {
            width: H3_DEFAULT_WIDTH,
            height: H3_DEFAULT_HEIGHT,
        };
    }
    let (cw, ch) = within_ratio(subject_w, subject_h);
    resolve_canvas_size(f64::from(cw), f64::from(ch)).unwrap_or(CanvasSize {
        width: H3_DEFAULT_WIDTH,
        height: H3_DEFAULT_HEIGHT,
    })
}

/// Validated `orbit` turntable request prepared during `PrepareRequest` / `Invoke`.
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
    pub orb360_lora_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

/// Build a prepared [`MinimaxH3PreparedRequest`] from a typed [`OrbitInput`].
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
    let subject_mention = {
        let trimmed = first_ref.name.trim();
        if trimmed.is_empty() {
            "subject".to_owned()
        } else {
            trimmed.to_owned()
        }
    };
    let aspect_ratio = input
        .aspect_ratio
        .as_ref()
        .map(|ar| ar.as_str().trim().to_owned())
        .filter(|s| !s.is_empty());
    let (default_w, default_h) = match input.aspect_ratio.as_ref() {
        Some(ar) => {
            let canvas = resolve_canvas_size(ar.width_part(), ar.height_part())
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            (canvas.width, canvas.height)
        }
        None => match subject.probe_image_dimensions() {
            Some((sw, sh)) => {
                let canvas = resolve_orbit_subject_canvas(sw, sh);
                (canvas.width, canvas.height)
            }
            None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
        },
    };
    let explicit_w = dim_overrides.0.map(u64::from);
    let explicit_h = dim_overrides.1.map(u64::from);
    if explicit_w == Some(0) || explicit_h == Some(0) {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }
    let explicit_dimensions =
        explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();
    let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
        let rule = strassen_media::fit::SizeRule::new(H3_CANVAS_MULTIPLE, 64, 4096);
        let (w, h, warn) = rule.snap_explicit_size(
            explicit_w.unwrap_or(u64::from(default_w)),
            explicit_h.unwrap_or(u64::from(default_h)),
        );
        if let Some(msg) = warn {
            tracing::warn!(model = "orbit", "{msg}");
        }
        (w, h)
    } else {
        (default_w, default_h)
    };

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
        orb360_lora_path: None,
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

/// Decoded RGB8 subject image `(width, height, rgb_bytes)`.
pub type DecodedRgb8 = (u32, u32, Vec<u8>);

/// Decode subject image and produce the exact [`OrbitOrchestrationPlan`].
pub fn prepare_orbit_plan(
    req: &OrbitRequest,
    decode_image: impl FnOnce(&MediaSource) -> Result<DecodedRgb8>,
) -> Result<(DecodedRgb8, OrbitOrchestrationPlan)> {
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

/// Build the underlying [`MinimaxH3Request`] used to drive MiniMax-H3 for an `orbit` turn.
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
    let fitted = fit_cover_center_crop_rgb8(subject_rgb, subject_w, subject_h, target_w, target_h);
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
        req.orb360_lora_path.clone(),
    )
}

// ============================================================================
// Unified Prepared Request Enum (Passed via `req.prepared::<MinimaxH3PreparedRequest>()`)
// ============================================================================

/// Unified typed request enum prepared once in `TypedEntrypointPackage` and retrieved inside
/// `#[entrypoint]` via `req.prepared::<MinimaxH3PreparedRequest>()` with zero JSON round-trip.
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

/// Build a Qwen3-VL `l_out-49` [`TextEncodeRequest`] matching `LlmHiddenStateQuery::minimax_h3_qwen3_vl`.
pub fn build_minimax_h3_qwen3vl_text_request(
    prompt: impl Into<String>,
    qwen3vl_mode: &str,
    references: Vec<TextEncodeRefMedia>,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(prompt, 0)
        .with_layer_indices(vec![49])
        .with_max_layer(50)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode(qwen3vl_mode)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Helper for constructing `TextEncodeVideoClip` values for Ref2VA video references.
pub fn make_text_encode_video_clip(
    frames: Vec<strassen_model::TextEncodeRgbImage>,
    has_audio: bool,
    source_fps: Option<f64>,
    sample_fps: f64,
    temporal_patch: usize,
) -> TextEncodeVideoClip {
    TextEncodeVideoClip {
        frames,
        has_audio,
        source_fps,
        sample_fps,
        temporal_patch,
        timestamps_sec: None,
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ModelInputs as _;
    use serde_json::json;

    use super::*;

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
        assert!(p.contains(&format!("<Woman1>: {}", h3_story::KEEP_LOOK_RETENTION)));
        assert!(p.contains(&format!("<Person2>: {}", h3_story::KEEP_LOOK_RETENTION)));
        assert!(p.contains("[reference generation]"));
        assert!(!p.contains("[video editing"));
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
                .contains(&format!("<Woman1>: {}", h3_story::KEEP_LOOK_RETENTION))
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
                .contains(&format!("<Woman1>: {}", h3_story::KEEP_LOOK_RETENTION))
        );
        assert!(!donor_req.effective_prompt.contains("base image to edit"));
        assert!(!donor_req.effective_prompt.contains("partially_preserved"));
    }
}
