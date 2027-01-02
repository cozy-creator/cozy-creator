//! Pure-Rust typed request normalization, prompt formatting, and canvas/frame geometry for
//! **MiniMax-H3** (`_/minimax-h3`: `generate`, `edit`, `retake`, `upscale`, `fl2va_segment`,
//! `ref2va_segment`, `regenerate_shot`) and **Orbit** (`_/orbit`: `orbit`).
//!
//! ZERO raw request JSON parsing — Calcifer and `gpu-worker` decode and stage-resolve
//! all `#[derive(ModelInputs)]` structs once at the runtime boundary (`Owner decision 2026-12-22`,
//! `cr-455`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use cozy_model_catalog::models::minimax_h3::{
    EditInput, Fl2vaSegmentInput, GenerateInput, H3EditMode, H3KeyframeInput, H3Quality, Ref2vaSegmentInput,
    RegenerateShotInput, RetakeInput, UpscaleInput, VideoCompositeMode,
};
use cozy_model_catalog::models::orbit::OrbitInput;
use cozy_plugin_spec::{AspectRatio, MediaKind, StagedMedia};
use strassen::adapter::{AttentionBackend, InferenceProfile, SparseAttentionSchedule};
use strassen::{DenoiseGeometry, Error, Result};
use strassen_media::fit::{FrameGrid, SizeRule, resample_frame_count_at_fps};
use strassen_media::mux::{Mp4Probe, Mp4Reader};
use strassen_model::{EntrypointPrepareHints, ModelError, Result as ModelResult};

use crate::continuation::{AVContext, CONTEXT_FRAMES, Carry, RETAKE_PREFIX_FRAMES};
use crate::orbit::{
    ORBIT_GENERATED_FRAMES, ORBIT_LOOP_FRAMES, ORBIT_LORA_REF, OrbitOrchestrationPlan,
    orbit_metadata_json, plan_orbit_turn,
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
    H3_MIN_DURATION_S, H3_MIN_FRAMES, KeyframeAnchor, MinimaxH3Variant, align_num_frames,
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

/// A picture that the video shows at one of its frames: it moves towards it and on from it. The first and the last one are such pictures too.
#[derive(Debug, Clone, PartialEq)]
pub struct PinnedPicture {
    pub at: KeyframeAnchor,
    pub picture: MediaSource,
}

impl PinnedPicture {
    fn ends(first: Option<&StagedMedia>, last: Option<&StagedMedia>) -> Vec<Self> {
        let end = |field, at, media: Option<&StagedMedia>| MediaSource::from_opt_staged(field, media).map(|picture| Self { at, picture });
        end("first_frame", KeyframeAnchor::First, first).into_iter().chain(end("last_frame", KeyframeAnchor::Last, last)).collect()
    }

    /// Its frame in a video of `frames`.
    fn frame(&self, frames: u32) -> u32 {
        match self.at {
            KeyframeAnchor::First => 0,
            KeyframeAnchor::At(frame) => frame,
            KeyframeAnchor::Last => frames - 1,
        }
    }

    /// `keyframes` by their times in a video that really shows `frames`, the first `carried` of them from the take it goes on from. Each by
    /// its number, also one at an end: that a request has any means Ref2VA, and `GENERATE_CALLS` brings its model by that alone.
    fn at_times(keyframes: &[H3KeyframeInput], frames: u32, carried: u32) -> ModelResult<Vec<Self>> {
        let last = frames.saturating_sub(1 + carried);
        keyframes.iter().enumerate().map(|(n, keyframe)| {
            let frame = (keyframe.at_s * f64::from(H3_FPS)).round();
            if frame > f64::from(last) {
                let part = if carried > 0 { "new part" } else { "video" };
                let most = f64::from(last) / f64::from(H3_FPS);
                return Err(ModelError::InvalidInput(format!("`keyframes[{n}].at_s`: {} s is past the {part}'s last picture, at {most:.2} s", keyframe.at_s)));
            }
            Ok(Self { at: KeyframeAnchor::At(carried + frame as u32), picture: MediaSource::from_staged_media(&format!("keyframes[{n}].image"), &keyframe.image) })
        }).collect()
    }
}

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

    /// Whether it's the same file as `other`, whatever field each came in.
    fn is_file_of(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Ref { value, .. }, Self::Ref { value: other, .. }) => value == other,
            (Self::Staged(path), Self::Staged(other)) => path == other,
            _ => false,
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

    /// What a video's header says, and how many frames it shows.
    pub(crate) fn probe_video(&self) -> Option<(Mp4Probe, usize)> {
        let Self::Staged(path) = self else { return None };
        let (probe, times) = Mp4Reader::probe_frame_times(path).ok()?;
        (probe.width > 0 && probe.height > 0 && probe.fps() > 0.0 && !times.is_empty()).then(|| (probe, times.len()))
    }

    /// A video's frames and its frame rate.
    fn video_frames(&self) -> Option<(usize, f64)> {
        self.probe_video().map(|(probe, frames)| (frames, probe.fps()))
    }

    /// A video's frames on H3's 24 fps clock.
    pub fn video_frames_at_24fps(&self) -> Option<usize> {
        let (frames, fps) = self.video_frames()?;
        resample_frame_count_at_fps(frames, fps, H3_FPS)
    }

    /// Whether a staged video container has an audio stream (`None` if unstaged or unreadable).
    pub fn probe_video_has_audio(&self) -> Option<bool> {
        let Self::Staged(path) = self else { return None };
        Mp4Reader::probe(path).ok().map(|p| p.has_audio)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct H3ReferenceInput {
    pub kind: RefKind,
    pub source: MediaSource,
    pub has_audio: Option<bool>,
    /// A sound that only lends a character its voice (`voice_owner`): it's never the video's own.
    pub lends_voice: bool,
    /// `true` when this reference carries `role == "edit"` (must NEVER have white-margin token
    /// pruning applied).
    pub is_edit: bool,
    /// `true` when a studio white backdrop is an intentional visual constraint that must be
    /// preserved verbatim (e.g. `_/orbit` `<Picture 1>` with `OrbitBackdrop::White`, `cr-710`).
    pub preserve_white_margin: bool,
    /// Of a sound that the take it goes on from has already: the second of the take at which it began.
    pub began_s: Option<f64>,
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
    pub carry_audio: bool,
    /// Whether the result is the take up to there and the new part, or the new part alone.
    pub joined: bool,
}

impl PickupRequest {
    /// The take's frames before the pickup that are read, on H3's clock. They end exactly at it, wherever that falls
    /// between two of H3's frames.
    pub(crate) fn frames_before(&self) -> usize {
        ((self.start_s * f64::from(H3_FPS) + 1e-3) as usize).clamp(1, CONTEXT_FRAMES[2] as usize)
    }

    /// How many of `there` frames before the pickup are carried in; `None` if they're fewer than H3 can carry.
    pub(crate) fn frames_carried(&self, there: usize) -> Option<u32> {
        CONTEXT_FRAMES.into_iter().filter(|&c| c <= self.carry_frames && c as usize <= there).max()
    }

    /// How many come from the take's video.
    pub(crate) fn frames_from_video(&self) -> u32 {
        self.frames_carried(self.frames_before()).unwrap_or(CONTEXT_FRAMES[0])
    }

    /// How many the new part begins after: its `latents` hold them, or they come from the take's video.
    fn frames_at_its_start(&self, latents: bool) -> u32 {
        if self.take_video.is_none() || (latents && CONTEXT_FRAMES.contains(&self.carry_frames)) { self.carry_frames } else { self.frames_from_video() }
    }

    /// Whether a take's latents hold its picture at the size the pickup works at. Sound that they lack, as an edit's that keeps
    /// its source's, comes from the take.
    fn holds_picture(held: &AVContext, take: Option<&MediaSource>) -> bool {
        let size = take.and_then(MediaSource::probe_video_dimensions).and_then(|(width, height)| clip_canvas_size(width, height).ok());
        size.is_none_or(|size| held.canvas() == Some((size.height, size.width)))
    }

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
        let carry_audio = carry.audio;
        let (frames, fps) = (take_video.as_ref())
            .and_then(MediaSource::video_frames)
            .unwrap_or((out_frame as usize, f64::from(H3_FPS)));
        let mut continuation = None;
        if let Some(source) = latents.filter(|_| out_frame as usize >= frames) {
            let held = match &source {
                MediaSource::Staged(path) => {
                    let bytes = std::fs::read(path).map_err(|e| {
                        ModelError::InvalidInput(format!("couldn't read the take's latents: {e}"))
                    })?;
                    Some(AVContext::decode_safetensors(&bytes).map_err(|e| ModelError::InvalidInput(e.to_string()))?)
                }
                _ => None,
            };
            if held.as_ref().is_none_or(|held| Self::holds_picture(held, take_video.as_ref())) {
                carry_frames = held.map_or(carry_frames, |held| held.carry().head_frames());
                continuation = Some(ContinuationRequest { source, carry_frames, carry_audio });
            }
        }
        let start_s = (out_frame as usize).min(frames) as f64 / fps;
        if start_s * f64::from(H3_FPS) < 1.0 {
            return Err(ModelError::InvalidInput(format!("a pickup at frame {out_frame} has nothing to go on from")));
        }
        let joined = joined && take_video.is_some();
        Ok((Self { take_video, start_s, carry_frames, carry_audio, joined }, continuation))
    }
}

const fn plate_mode_from_edit(edit: H3EditMode) -> PlateMode {
    match edit {
        H3EditMode::CharacterSwap => PlateMode::CharacterSwap,
        H3EditMode::HeadSwap => PlateMode::HeadSwap,
        H3EditMode::MotionTransfer => PlateMode::MotionTransfer,
        H3EditMode::Previs => PlateMode::Previs,
        H3EditMode::StyleTransfer => PlateMode::StyleTransfer,
        H3EditMode::VfxEdit => PlateMode::VfxEdit,
    }
}

/// A person's `fast` isn't the runtime's: their `fast`, `standard` and `full` are its `Aggressive`, `Fast` and `Quality`.
const fn profile_from_quality(quality: H3Quality) -> InferenceProfile {
    match quality {
        H3Quality::Fast => InferenceProfile::Aggressive,
        H3Quality::Standard => InferenceProfile::Fast,
        H3Quality::Full => InferenceProfile::Quality,
    }
}

const fn upscale_preset_from_quality(quality: H3Quality) -> UpscalePreset {
    match quality {
        H3Quality::Fast => UpscalePreset::Fast,
        H3Quality::Standard => UpscalePreset::Standard,
        H3Quality::Full => UpscalePreset::Full,
    }
}

/// Normalized, validated MiniMax-H3 video+audio generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimaxH3Request {
    pub prompt: String,
    pub effective_prompt: String,
    pub references: Vec<H3ReferenceInput>,
    /// The pictures it holds to on its way, its first and last one among them.
    pub keyframes: Vec<PinnedPicture>,
    pub plate: Option<PlateMode>,
    pub guide_video: Option<MediaSource>,
    pub has_ref_anchor: bool,
    pub continuation: Option<ContinuationRequest>,
    pub pickup: Option<PickupRequest>,
    pub retake: Option<RetakeRequest>,
    pub turbo: bool,
    /// Input audio axis (`cr-611`): feed source video / `<Audio 1>` conditioning audio into the
    /// DiT (clean `t = 1.0`), and copy it verbatim onto the output when `generate_audio == false`.
    pub hear_source_audio: bool,
    /// Output audio axis (`cr-611`): denoise target audio tokens and decode through `AudioVAE`.
    pub generate_audio: bool,
    /// Layered VFX compositing mode against the untouched native source plate (`xs-293` Phase 1).
    pub composite: VideoCompositeMode,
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
    /// The fewest and the most tokens of a step, as admission was told, for the log.
    pub counted_tokens: Option<(u32, u32)>,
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

/// Latent frames the VAE encoder makes of `frames`, the last chunk padded.
pub(crate) fn encoded_latent_frames(frames: u32) -> u32 {
    if frames <= 1 {
        return 1;
    }
    (frames.div_ceil(H3_FRAMES_PER_CHUNK).saturating_mul(H3_LATENTS_PER_CHUNK))
        .saturating_sub(crate::video_vae::TOKEN_DROP as u32)
        .max(1)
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
        let guide_video_latents = encoded_latent_frames(guide_frames).min(target_video_latents);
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
    pub fn resolve(
        has_references: bool,
        is_plate_edit: bool,
        has_guide_video: bool,
        has_continuation: bool,
        has_pickup: bool,
        has_retake: bool,
        keyframes: &[PinnedPicture],
    ) -> Self {
        if has_references
            || is_plate_edit
            || has_guide_video
            || has_continuation
            || has_pickup
            || has_retake
            || keyframes.iter().any(|pinned| matches!(pinned.at, KeyframeAnchor::At(_)))
        {
            Self::Ref2va
        } else if !keyframes.is_empty() {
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
    explicit_use_audio: bool,
    explicit_voice_owner: Option<String>,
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
        let mut prompt_ref = PromptReference::new(name, prompt_kind)
            .with_description(r.description.as_deref().unwrap_or("").trim().to_owned())
            .with_returns(ref_kind == RefKind::Image && r.role.as_deref().is_some_and(|role| role.trim().eq_ignore_ascii_case("returns")));
        if ref_kind == RefKind::Video {
            prompt_ref = prompt_ref.with_use_audio(r.use_audio);
        } else if ref_kind == RefKind::Audio
            && let Some(ref owner) = r.voice_owner
        {
            prompt_ref = prompt_ref.with_voice_owner(owner.clone());
        }
        out.push(ParsedPromptRef {
            input: H3ReferenceInput {
                kind: ref_kind,
                source,
                has_audio,
                lends_voice: prompt_ref.voice_owner.is_some(),
                is_edit,
                preserve_white_margin: false,
                began_s: r.began_s,
            },
            prompt_ref,
            always_include,
            explicit_use_audio: r.use_audio,
            explicit_voice_owner: r.voice_owner.clone(),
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
        // By its frames, not its whole seconds: a go of a longer shot ends where the next one begins.
        let aligned = align_num_frames((raw_d * f64::from(H3_FPS)).round() as u32).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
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

struct StandardH3Plan<'a> {
    prompt: String,
    parsed_refs: Vec<ParsedPromptRef>,
    bound_count: usize,
    keyframes: Vec<PinnedPicture>,
    /// More of them, by their times.
    timed_keyframes: &'a [H3KeyframeInput],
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
    hear_source_audio: bool,
    generate_audio: bool,
    composite: VideoCompositeMode,
    quality: H3Quality,
    seed: u64,
    export_av_context: bool,
    successor_carry_frames: u32,
    successor_carry_audio: bool,
}

impl Default for StandardH3Plan<'_> {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            parsed_refs: Vec::new(),
            bound_count: 0,
            keyframes: Vec::new(),
            timed_keyframes: &[],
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
            hear_source_audio: false,
            generate_audio: true,
            composite: VideoCompositeMode::Off,
            quality: H3Quality::Standard,
            seed: 42,
            export_av_context: true,
            successor_carry_frames: 22,
            successor_carry_audio: true,
        }
    }
}

fn build_standard_h3_request(mut plan: StandardH3Plan<'_>) -> ModelResult<MinimaxH3Request> {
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
    let clip_is_a_reference = plan.plate.is_some_and(PlateMode::clip_is_a_reference);
    let hear_source_audio = plan.hear_source_audio;
    let generate_audio = plan.generate_audio;
    let allow_any_audio = hear_source_audio || generate_audio;
    // What it goes on from shows who's heard, so a sound needs no picture beside it.
    let picked_up = plan.continuation.is_some() || plan.pickup.is_some();
    if allow_any_audio
        && !picked_up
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
    let carried = plan.pickup.as_ref().map_or(0, |pickup| pickup.frames_at_its_start(plan.continuation.is_some()));
    // A clip that's edited says how long the video is: made to H3's next length, and shown as far as the clip goes.
    let clip = guide_video.as_ref().filter(|_| plan.retake.is_none());
    let (frames, shown) = clip.map_or((num_frames, num_frames), |clip| {
        let window = H3GuideWindow::resolve(num_frames, clip.video_frames_at_24fps(), false);
        (window.target_frames, window.guide_frames)
    });
    plan.keyframes.extend(PinnedPicture::at_times(plan.timed_keyframes, shown, carried)?);
    if (1..plan.keyframes.len()).any(|n| plan.keyframes[..n].iter().any(|earlier| earlier.frame(frames) == plan.keyframes[n].frame(frames))) {
        return Err(ModelError::InvalidInput("two pictures are pinned to the same moment: `keyframes`, `first_frame` and `last_frame` count together".into()));
    }

    let (references, call_prompt_opt) = if !plan.parsed_refs.is_empty() || is_plate_edit {
        let mut ignored_audio_names: Vec<String> = Vec::new();
        let guide_probed_silent = guide_video
            .as_ref()
            .is_some_and(|g| g.probe_video_has_audio() == Some(false));
        let has_explicit_audio_ref = allow_any_audio
            && plan
                .parsed_refs
                .iter()
                .any(|r| r.prompt_ref.kind == PromptReferenceKind::Audio && !r.input.lends_voice);
        let mut prompt_refs: Vec<PromptReference> = Vec::with_capacity(plan.parsed_refs.len() + 1);
        for (idx, r) in plan.parsed_refs.iter().enumerate() {
            if !allow_any_audio && r.prompt_ref.kind == PromptReferenceKind::Audio {
                ignored_audio_names.push(format!("<{}>", r.prompt_ref.name));
                continue;
            }
            if r.prompt_ref.kind != PromptReferenceKind::Audio && r.explicit_voice_owner.is_some() {
                warnings.push(format!(
                    "reference <{}> sets `voice_owner` on a non-audio attachment; ignoring `voice_owner`",
                    r.prompt_ref.name
                ));
            }
            // A file that came before under another name is that one: both names mean it, and it's attached once. A sound that's heard and the same
            // one as somebody's voice are two.
            let same = |other: &ParsedPromptRef| other.input.kind == r.input.kind && other.input.lends_voice == r.input.lends_voice && other.input.source.is_file_of(&r.input.source);
            let mut pr = r.prompt_ref.clone().with_source_index(plan.parsed_refs.iter().position(same).unwrap_or(idx));
            if r.prompt_ref.kind == PromptReferenceKind::Video {
                // On plate edits with an audio-bearing plate, do not auto-enable an auxiliary
                // `<Video N>`'s soundtrack unless the user explicitly requested `use_audio=true`
                // or the plate itself is probed silent.
                let auto_video_audio = hear_source_audio
                    && !has_explicit_audio_ref
                    && (!is_plate_edit || guide_probed_silent);
                let want_video_audio =
                    allow_any_audio && (r.explicit_use_audio || auto_video_audio);
                pr.use_audio =
                    want_video_audio && r.input.source.probe_video_has_audio() != Some(false);
            }
            if !allow_any_audio {
                pr.use_audio = false;
                pr.has_voice = false;
            }
            prompt_refs.push(pr);
        }
        if !ignored_audio_names.is_empty() {
            warnings.push(format!(
                "hear_source_audio=false with generate_audio=false ignores supplied audio reference(s) ({}); enable hear_source_audio or generate_audio to use them",
                ignored_audio_names.join(", "),
            ));
        }
        if is_plate_edit && !has_ref_anchor && !clip_is_a_reference {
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
                    keyframes: !plan.keyframes.is_empty(),
                    continues: picked_up || plan.retake.is_some(),
                    picked_up,
                    allow_audio_conditioning: allow_any_audio,
                    generate_audio,
                },
            );
            warnings.extend(call.warnings);

            for bound in prompt_refs
                .iter()
                .filter(|p| p.source_index.is_some_and(|i| i < plan.bound_count))
            {
                let selected = call.references.iter().any(|r| {
                    r.source_index == bound.source_index
                        && (bound.voice_owner.is_some() || r.voice_owner.is_none())
                });
                if !selected {
                    return Err(ModelError::InvalidInput(format!(
                        "H3 could not include all media bound to <{}>. Check the reference limits and include a visual reference with audio.",
                        bound.name
                    )));
                }
            }
            let attached = |at: usize, pref: &PromptReference| !call.references[..at].iter().any(|other| other.source_index.is_some() && other.source_index == pref.source_index && other.kind.ref_kind() == pref.kind.ref_kind());
            let final_refs: Vec<H3ReferenceInput> = call
                .references
                .iter()
                .enumerate()
                .filter(|(at, pref)| attached(*at, pref))
                .map(|(_, pref)| pref)
                .filter(|pref| pref.kind != PromptReferenceKind::AnchorVideo)
                .filter(|pref| allow_any_audio || pref.kind != PromptReferenceKind::Audio)
                .filter_map(|pref| {
                    pref.source_index.and_then(|i| {
                        let mut input_ref = plan.parsed_refs[i].input.clone();
                        if pref.kind.ref_kind() != input_ref.kind {
                            return None;
                        }
                        if input_ref.kind == RefKind::Video {
                            input_ref.has_audio = Some(call.references.iter().any(|one| one.source_index == pref.source_index && one.use_audio));
                        }
                        Some(input_ref)
                    })
                })
                .collect();
            let sounds_only = final_refs.iter().all(|r| r.kind == RefKind::Audio);
            if !(final_refs.is_empty() || picked_up && sounds_only) {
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

    if hear_source_audio && !generate_audio {
        for voice in plan.parsed_refs.iter().filter(|r| r.input.lends_voice) {
            warnings.push(format!(
                "<{}> isn't used: `voice_owner` needs generate_audio=true, and this video gets no new sound",
                voice.prompt_ref.name
            ));
        }
    }
    if hear_source_audio
        && !generate_audio
        && guide_video.is_none()
        && !references
            .iter()
            .any(|r| matches!(r.kind, RefKind::Video | RefKind::Audio) && !r.lends_voice)
    {
        warnings.push(
            "hear_source_audio=true with generate_audio=false requires a source video or audio reference; rendering silent video"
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
        &plan.keyframes,
    );
    let pinned_at = |at| plan.keyframes.iter().any(|pinned| pinned.at == at);
    let raw_synthesized_prompt = if execution_mode.is_base_mode() {
        h3_prompt::fl2va_prompt(
            &plan.prompt,
            pinned_at(KeyframeAnchor::First),
            pinned_at(KeyframeAnchor::Last),
            f64::from(duration_s),
        )
    } else if let Some(call_prompt) = call_prompt_opt {
        h3_prompt::encoder_prompt(false, &call_prompt)
    } else {
        h3_prompt::encoder_prompt(false, &h3_prompt::normalize_prompt_headers(&plan.prompt))
    };
    let has_active_public_audio = references.iter().any(|r| {
        r.kind == RefKind::Audio && !r.lends_voice || r.kind == RefKind::Video && r.has_audio == Some(true)
    });
    let guide_may_have_audio = guide_video
        .as_ref()
        .filter(|_| !clip_is_a_reference)
        .is_some_and(|g| g.probe_video_has_audio() != Some(false));
    let has_active_locked_audio =
        hear_source_audio && (has_active_public_audio || guide_may_have_audio);
    // Only force `overall_soundscape: N/A` / `non_diegetic_music: N/A` when no audio is being
    // generated AND no active locked audio is heard (Q3 mute, or Q1 on a silent plate/video).
    // When Q1 has active locked audio (`plate` audio, `<Audio 1>`, or `<Video 1>` audio), forcing
    // `overall_soundscape: N/A` tells H3 the clip is silent and suppresses lip-sync / beat motion!
    let synthesized_prompt = if generate_audio || has_active_locked_audio {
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
    let profile = profile_from_quality(plan.quality);

    let mut req = MinimaxH3Request {
        prompt: plan.prompt,
        effective_prompt,
        references,
        keyframes: plan.keyframes,
        plate: plan.plate,
        guide_video,
        has_ref_anchor,
        continuation: plan.continuation,
        pickup: plan.pickup,
        retake: plan.retake,
        turbo,
        hear_source_audio,
        generate_audio,
        composite: plan.composite,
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
        counted_tokens: None,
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
    let mut continuation = None;
    let mut pickup = None;
    let mut pickup_frames = None;
    if let Some(ref p) = input.pickup {
        let carry = Carry::new(carry_frames, input.generate_audio || input.hear_source_audio)
            .map_err(|e| ModelError::InvalidInput(format!("invalid pickup carry_frames: {e}")))?;
        let (asked, carried) = PickupRequest::new(
            MediaSource::from_opt_staged("pickup.take.file", p.take.video.as_ref()),
            MediaSource::from_opt_staged("pickup.take.latents", p.take.latents.as_ref()),
            p.out_frame,
            carry,
            p.take.own,
        )?;
        pickup_frames = Some(pickup_sample_frames(input.duration_s, asked.carry_frames));
        (pickup, continuation) = (Some(asked), carried);
    }

    let mut req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        keyframes: PinnedPicture::ends(input.first_frame.as_ref(), input.last_frame.as_ref()),
        timed_keyframes: &input.keyframes,
        continuation,
        pickup,
        explicit_frames: pickup_frames,
        explicit_duration_s: Some(input.duration_s),
        aspect_ratio: input.aspect_ratio.clone(),
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        hear_source_audio: input.hear_source_audio,
        generate_audio: input.generate_audio,
        quality: input.quality,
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
        if !pickup.joined && pickup.take_video.is_none() {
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
    let mode = plate_mode_from_edit(input.edit);
    let mut parsed_refs = parse_typed_prompt_references(&input.prompt.references);
    let clip = MediaSource::from_staged_media("plate", &input.plate);
    if mode.clip_is_a_reference() {
        // After the pictures and before other clips, so that it's `<Video 1>`.
        let at = parsed_refs.iter().position(|r| r.input.kind != RefKind::Image).unwrap_or(parsed_refs.len());
        parsed_refs.insert(at, ParsedPromptRef {
            input: H3ReferenceInput {
                kind: RefKind::Video,
                source: clip.clone(),
                has_audio: Some(false),
                lends_voice: false,
                is_edit: true,
                preserve_white_margin: false,
                began_s: None,
            },
            prompt_ref: PromptReference::new("Video 1", PromptReferenceKind::SourceVideo),
            always_include: true,
            explicit_use_audio: false,
            explicit_voice_owner: None,
        });
    }
    // A plate supplies motion privately. Without a separate picture, make its
    // opening visible to both encoders as a scene, never a fixed keyframe (#5492).
    if !mode.clip_is_a_reference() && !parsed_refs.iter().any(|r| r.input.kind == RefKind::Image) {
        parsed_refs.push(ParsedPromptRef {
            input: H3ReferenceInput {
                kind: RefKind::Image,
                source: MediaSource::PlateOpening,
                has_audio: Some(false),
                lends_voice: false,
                is_edit: true,
                preserve_white_margin: false,
                began_s: None,
            },
            prompt_ref: PromptReference::new("Plate opening", PromptReferenceKind::WorldState),
            always_include: true,
            explicit_use_audio: false,
            explicit_voice_owner: None,
        });
    }
    let bound_count = parsed_refs.len();
    let req = build_standard_h3_request(StandardH3Plan {
        prompt: input.prompt.text.clone(),
        parsed_refs,
        bound_count,
        plate: Some(mode),
        guide_video: Some(clip),
        explicit_duration_s: input.duration_s,
        dim_overrides,
        requested_turbo: input.turbo,
        hear_source_audio: input.hear_source_audio,
        generate_audio: input.generate_audio,
        composite: input.composite,
        quality: input.quality,
        seed: input.seed.unwrap_or(42),
        ..Default::default()
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

/// Parse an optional `[width, height]` integer canvas override pair, refusing non-positive or
/// non-2-element arrays.
fn parse_positive_canvas_pair(canvas: &[i64]) -> ModelResult<Option<(u32, u32)>> {
    if canvas.is_empty() {
        return Ok(None);
    }
    if canvas.len() != 2 || canvas[0] <= 0 || canvas[1] <= 0 {
        return Err(ModelError::InvalidInput(format!(
            "`canvas` must be `[width, height]` with positive integers, got {canvas:?}"
        )));
    }
    let w = u32::try_from(canvas[0])
        .map_err(|_| ModelError::InvalidInput(format!("`canvas` width {} out of range", canvas[0])))?;
    let h = u32::try_from(canvas[1])
        .map_err(|_| ModelError::InvalidInput(format!("`canvas` height {} out of range", canvas[1])))?;
    Ok(Some((w, h)))
}

/// Validate a finite half-open time range `[start_s, end_s)` with `0 <= start_s < end_s`.
fn validate_time_range(label: &str, start_s: f64, end_s: f64) -> ModelResult<()> {
    if !start_s.is_finite() || !end_s.is_finite() || start_s < 0.0 || end_s <= start_s {
        return Err(ModelError::InvalidInput(format!(
            "`{label}` bounds [{start_s}, {end_s}] must be finite with 0 <= start_s < end_s"
        )));
    }
    Ok(())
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
        quality: input.quality,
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
        keyframes: PinnedPicture::ends(input.first_frame.as_ref(), input.last_frame.as_ref()),
        explicit_duration_s: Some(input.duration_s as f64),
        canvas_wh,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality,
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
            classify_media_kind(kind, PromptReferenceKind::Subject, is_anchor);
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
                lends_voice: false,
                is_edit: false,
                preserve_white_margin: false,
                began_s: None,
            },
            prompt_ref: PromptReference::new(name, prompt_kind),
            always_include: true,
            explicit_use_audio: false,
            explicit_voice_owner: None,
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
        keyframes: PinnedPicture::ends(input.first_frame.as_ref(), input.last_frame.as_ref()),
        continuation,
        pickup,
        explicit_frames: (input.frames > 0).then_some(input.frames as u32),
        explicit_duration_s: input.duration_s.map(|d| d as f64),
        canvas_wh,
        dim_overrides,
        requested_turbo: input.turbo,
        explicit_steps: input.steps,
        quality: input.quality,
        seed: input.seed,
        export_av_context: input.next_context_frames > 0 || input.latents,
        successor_carry_frames: carry_frames_or_default(input.next_context_frames),
        successor_carry_audio: input.next_context_audio,
        ..Default::default()
    })?;
    Ok(MinimaxH3PreparedRequest::Standard(Box::new(req)))
}

impl MinimaxH3Request {
    /// One turn around `subject_rgb`, which is its first and last frame too. H3 computes its sound with the picture, as it was trained and as
    /// Diffusers always does: without it the picture is another. Nobody hears it, so it's never decoded (`execute_orbit_on_request`).
    #[allow(clippy::too_many_arguments)]
    pub fn for_orbit(
        caption: &str,
        subject_mention: &str,
        subject_rgb: Vec<u8>,
        subject_w: u32,
        subject_h: u32,
        resized_frame_rgb: Vec<u8>,
        width: u32,
        height: u32,
        generated_frames: u32,
        seed: u64,
        turbo: bool,
        profile: InferenceProfile,
    ) -> Result<Self> {
        let num_frames =
            align_num_frames(generated_frames).map_err(|e| Error::Config(e.to_string()))?;
        let duration_s = num_frames.div_ceil(H3_FPS).max(1);
        let steps = if turbo {
            H3_DEFAULT_TURBO_STEPS
        } else {
            H3_DEFAULT_FULL_STEPS
        };
        let prompt_refs = [
            PromptReference::new(subject_mention, PromptReferenceKind::Subject).with_source_index(0),
        ];
        let forced = BTreeSet::from([subject_mention.to_owned()]);
        let call = h3_prompt::segment_call(
            caption,
            &prompt_refs,
            &SegmentCallOptions {
                forced,
                keyframes: true,
                continues: false,
                picked_up: false,
                allow_audio_conditioning: true,
                generate_audio: true,
            },
        );
        let effective_prompt = h3_prompt::encoder_prompt(false, &call.prompt);
        let frame = MediaSource::InlineRgb {
            width,
            height,
            rgb: resized_frame_rgb,
        };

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
                lends_voice: false,
                is_edit: false,
                preserve_white_margin: false,
                began_s: None,
            }],
            keyframes: [KeyframeAnchor::First, KeyframeAnchor::Last].map(|at| PinnedPicture { at, picture: frame.clone() }).into(),
            plate: None,
            guide_video: None,
            has_ref_anchor: false,
            continuation: None,
            pickup: None,
            retake: None,
            turbo,
            hear_source_audio: false,
            generate_audio: true,
            composite: VideoCompositeMode::Off,
            duration_s,
            num_frames,
            explicit_duration: true,
            width,
            height,
            aspect_ratio: None,
            explicit_dimensions: true,
            steps,
            seed,
            export_av_context: false,
            successor_carry_frames: 22,
            successor_carry_audio: false,
            profile,
            attention_backend: None,
            warnings: call.warnings,
            counted_tokens: None,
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
            &self.keyframes,
        )
    }

    pub fn qwen3vl_mode_str(&self) -> &'static str {
        self.execution_mode().qwen3vl_mode_str()
    }

    pub fn target_trunk(&self) -> MinimaxH3Variant {
        self.execution_mode().target_trunk()
    }

    #[inline]
    pub const fn preserves_source_audio(&self) -> bool {
        self.hear_source_audio && !self.generate_audio
    }

    #[inline]
    pub fn has_explicit_audio_ref(&self) -> bool {
        self.references.iter().any(|r| r.kind == RefKind::Audio && !r.lends_voice)
    }

    #[inline]
    pub fn has_video_audio_ref(&self) -> bool {
        self.references
            .iter()
            .any(|r| r.kind == RefKind::Video && r.has_audio == Some(true))
    }

    /// Whether the clip that's edited is among `references`. Its sound then isn't given to H3, only put back on the result.
    pub fn clip_is_a_reference(&self) -> bool {
        self.plate.is_some_and(PlateMode::clip_is_a_reference)
    }

    /// Whether H3 makes sound beside the picture, which is what it was trained to do. Motion transfer's maker lets it too, and the
    /// film keeps the clip's own (cr-804).
    pub fn samples_sound(&self) -> bool {
        self.generate_audio || self.clip_is_a_reference()
    }

    /// Whether an edit plate (`guide_video`) should decode & pack its own audio into the DiT.
    /// True only when `hear_source_audio` is enabled and neither an explicit `<Audio N>` nor an
    /// audio-enabled `<Video N>` reference overrides the plate's soundtrack.
    #[inline]
    pub fn should_encode_guide_audio(&self) -> bool {
        self.keeps_guide_sound() && !self.clip_is_a_reference()
    }

    /// Whether the film has the clip's own sound, which H3 needn't hear for that.
    fn keeps_guide_sound(&self) -> bool {
        self.hear_source_audio && !self.has_explicit_audio_ref() && !self.has_video_audio_ref()
    }

    /// How many of its frames H3 gets of a clip that's a reference: as many as the film is long.
    pub(crate) fn clip_frames(&self) -> Option<usize> {
        let clip = self.guide_video.as_ref().filter(|_| self.clip_is_a_reference())?;
        Some(H3GuideWindow::resolve(self.num_frames, clip.video_frames_at_24fps(), false).guide_frames as usize)
    }

    /// Whether this request may invoke `AudioVAE` (for target audio decode or conditioning encode).
    pub fn needs_audio_vae(&self) -> bool {
        if self.generate_audio {
            return true;
        }
        if !self.hear_source_audio {
            return false;
        }
        if self.references.iter().any(|r| r.kind == RefKind::Audio) || self.has_video_audio_ref() {
            return true;
        }
        if let Some(ref guide) = self.guide_video
            && !self.clip_is_a_reference()
            && guide.probe_video_has_audio().unwrap_or(true)
        {
            return true;
        }
        if self.continuation.as_ref().is_some_and(|c| c.carry_audio) {
            return true;
        }
        if let Some(ref pick) = self.pickup
            && pick.carry_audio
            && pick
                .take_video
                .as_ref()
                .is_none_or(|v| v.probe_video_has_audio().unwrap_or(true))
        {
            return true;
        }
        self.retake.is_some()
    }

    pub fn populate_hints_features(&self, hints: &mut EntrypointPrepareHints) {
        hints.set_feature("width", self.width);
        hints.set_feature("height", self.height);
        hints.set_feature("num_frames", self.num_frames);
        hints.set_feature("duration_s", self.duration_s);
        hints.set_feature("steps", self.steps);
        hints.set_feature("seed", self.seed);
        hints.set_feature("turbo", self.turbo);
        hints.set_feature("hear_source_audio", self.hear_source_audio);
        hints.set_feature("generate_audio", self.generate_audio);
        hints.set_feature("composite", self.composite.as_wire_str());
        hints.set_feature("profile", self.profile.as_str());
        if let Some(backend) = self.attention_backend {
            hints.set_feature("attention_backend", backend.as_str());
        }
        hints.set_feature("qwen3vl_mode", self.qwen3vl_mode_str());
        hints.set_feature("trunk", self.target_trunk().component_name());
        hints.set_feature("num_references", self.references.len());
        hints.set_feature("keyframes", self.keyframes.len());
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

    /// Of a pickup whose sound its take has already: the second of that sound at which the new part begins. None: the sound is new and
    /// begins with the part, or nothing is picked up. Only the request says which it is, never how long the sound lasts.
    pub(crate) fn sound_goes_on_at(&self) -> Option<f64> {
        let pickup = self.pickup.as_ref()?;
        let explicit = self.references.iter().find(|r| r.kind == RefKind::Audio && !r.lends_voice);
        let heard = explicit.or_else(|| self.references.iter().find(|r| r.kind == RefKind::Video && r.has_audio == Some(true)))?;
        Some(pickup.start_s - heard.began_s?).filter(|at| *at > 0.0)
    }

    /// Whether a locked sound takes the place of the one carried from before, so that no moment has two. A pickup's new sound doesn't: it
    /// begins with the part, and before it the take's own is heard.
    pub(crate) fn replaces_carried_sound(&self) -> bool {
        let new_with_the_part = self.pickup.is_some() && self.sound_goes_on_at().is_none();
        self.preserves_source_audio()
            && (self.has_explicit_audio_ref() || self.has_video_audio_ref())
            && !new_with_the_part
    }

    /// Source audio or video file whose original audio track is muxed verbatim when
    /// `hear_source_audio == true && generate_audio == false`.
    /// Priority: explicit `<Audio 1>` > non-silent edit `plate` (`guide_video`, when not overridden
    /// by an explicit `<Video N>` audio ref) > audio-enabled `<Video N>`.
    pub(crate) fn original_audio_source(&self) -> Option<&Path> {
        if let Some(path) = self.references.iter().find_map(|r| {
            if r.kind == RefKind::Audio
                && !r.lends_voice
                && let MediaSource::Staged(path) = &r.source
            {
                Some(path.as_path())
            } else {
                None
            }
        }) {
            return Some(path);
        }
        if self.keeps_guide_sound()
            && let Some(ref guide) = self.guide_video
            && let MediaSource::Staged(path) = guide
            && guide.probe_video_has_audio() != Some(false)
        {
            return Some(path.as_path());
        }
        self.references.iter().find_map(|r| {
            if r.kind == RefKind::Video
                && r.has_audio == Some(true)
                && let MediaSource::Staged(path) = &r.source
                && r.source.probe_video_has_audio() != Some(false)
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
        if let Some((iw, ih)) = self.keyframes.iter().find_map(|pinned| pinned.picture.probe_image_dimensions())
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
        UpscalePreset::Fast => "fast",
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
    pub seed: u64,
    pub warnings: Vec<String>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    /// As in [`MinimaxH3Request`].
    pub counted_tokens: Option<(u32, u32)>,
}

#[allow(clippy::too_many_arguments)]
fn build_upscale_request(
    video: MediaSource,
    latents: Option<MediaSource>,
    raw_prompt: &str,
    fallback_description: Option<&str>,
    resolution_raw: &str,
    raw_strength: f64,
    preset: UpscalePreset,
    seed: u64,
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
    let profile = match preset {
        UpscalePreset::Full => InferenceProfile::Quality,
        UpscalePreset::Standard => InferenceProfile::Fast,
        UpscalePreset::Fast => InferenceProfile::Aggressive,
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
            counted_tokens: None,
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
        UpscalePreset::Standard,
        input.seed.unwrap_or(42),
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
        upscale_preset_from_quality(input.quality),
        input.seed,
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
        hints.set_feature("seed", self.seed);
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
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub seed: u64,
    pub turbo: bool,
    pub profile: InferenceProfile,
    pub aspect_ratio: Option<String>,
    /// As in [`MinimaxH3Request`].
    pub counted_tokens: Option<(u32, u32)>,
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
        width,
        height,
        explicit_dimensions,
        seed: input.seed.unwrap_or(42),
        turbo: true,
        profile: profile_from_quality(input.quality),
        aspect_ratio,
        counted_tokens: None,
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
        hints.set_feature("profile", self.profile.as_str());
        hints.set_feature("lora_ref", ORBIT_LORA_REF);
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
    let mut built = MinimaxH3Request::for_orbit(
        &plan.caption,
        &req.subject_mention,
        subject_rgb.to_vec(),
        subject_w,
        subject_h,
        fitted,
        target_w,
        target_h,
        plan.generated_frames,
        req.seed,
        req.turbo,
        req.profile,
    )?;
    if let Some(first_ref) = built.references.first_mut() {
        first_ref.preserve_white_margin =
            plan.backdrop == crate::orbit::OrbitBackdrop::White;
    }
    built.counted_tokens = req.counted_tokens;
    Ok(built)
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
    /// `pinned` is the profile the request asks for beside its quality: then it runs in that one.
    pub fn denoise_geometry(&self, pinned: Option<InferenceProfile>) -> DenoiseGeometry {
        let profile = pinned.unwrap_or_else(|| self.default_profile());
        let (geometry, rows) = match self {
            Self::Standard(r) => {
                (DenoiseGeometry::video(r.width, r.height, r.num_frames), r.step_rows(profile).ok())
            }
            Self::Upscale(r) => {
                let (comp_h, comp_w, _kept_h) = r.resolution.canonical_16_9();
                let (rows, latents) = r.needs().unzip();
                (DenoiseGeometry::video(comp_w, comp_h, H3_MIN_FRAMES).with_beside_steps_bytes(latents.unwrap_or(0)), rows)
            }
            Self::Orbit(r) => (
                DenoiseGeometry::video(r.width, r.height, ORBIT_GENERATED_FRAMES),
                r.step_rows(profile).ok(),
            ),
        };
        // 5 s is the shortest video, and an orbit always has the same length. An upscale computes its windows one by one, some
        // 39 KB for each of their rows, but enlarges the latents of all frames before that.
        let length_counts = match self {
            Self::Standard(r) => r.num_frames > H3_MIN_FRAMES || r.references.iter().any(|reference| matches!(reference.kind, RefKind::Video)),
            Self::Upscale(_) => rows.is_some_and(|rows| geometry.beside_steps_bytes > rows.most as u64 * 39_000),
            Self::Orbit(_) => false,
        };
        let geometry = geometry.with_length_counts(length_counts);
        // An upscale has two or three steps, by windows too, and only the first is dense.
        let sol_steps = match self {
            Self::Standard(r) => {
                let schedule = if r.turbo { h3_turbo_sparse_schedule } else { h3_regular_sparse_schedule };
                r.steps > schedule(profile).dense_first_steps
            }
            Self::Upscale(_) => true,
            Self::Orbit(_) => true,
        };
        match rows.map(|rows| (u32::try_from(rows.fewest), u32::try_from(rows.most), u32::try_from(rows.fewest - rows.made), rows.stretches)) {
            Some((Ok(fewest), Ok(most), Ok(read), stretches)) => {
                geometry.with_sequence_tokens(fewest, most).with_reference_tokens(read).with_sol_steps(sol_steps).with_tables_bytes(crate::runner::modulation_bytes(&crate::MinimaxH3Config::fl2va(), stretches))
            }
            _ => geometry,
        }
    }

    pub fn default_profile(&self) -> InferenceProfile {
        match self {
            Self::Standard(r) => r.profile,
            Self::Upscale(r) => r.profile,
            Self::Orbit(r) => r.profile,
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
    use serde_json::{Value, json};
    use strassen_media::mux::{Mp4StreamWriter, Mp4StreamWriterConfig};
    use strassen_media::rational::Rational;

    use super::*;
    use crate::continuation::AVContextVideo;
    use crate::ref2va::{Ref2VaPackedPlan, RefLayoutEntry};
    use crate::{H3_PATCH_SIZE, H3_TEXT_TAG};

    #[test]
    fn a_steps_tokens_are_counted_as_they_are_laid_out() {
        let dir = tempfile::tempdir().unwrap();
        let (clip, picture) = (dir.path().join("clip.mp4"), dir.path().join("picture.png"));
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&clip, 640, 352).with_fps(24),
            None,
        )
        .unwrap();
        writer.push_rgb8_chunk(&vec![90; 640 * 352 * 3 * 48], 48).unwrap();
        writer.finish().unwrap();
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=gray:size=1280x640", "-frames:v", "1"])
            .arg(&picture).status().unwrap();
        assert!(made.success());

        let input = GenerateInput::from_wire_value(json!({ "prompt": "They dance.", "duration_s": 5 })).unwrap();
        let MinimaxH3PreparedRequest::Standard(mut req) = prepare_generate_request(&input, (None, None)).unwrap() else {
            panic!("expected a standard request");
        };
        (req.width, req.height, req.num_frames) = (1344, 768, 124);
        let reference = |kind, path: &PathBuf| H3ReferenceInput {
            kind,
            source: MediaSource::Staged(path.clone()),
            has_audio: Some(false),
            lends_voice: false,
            is_edit: false,
            preserve_white_margin: false,
            began_s: None,
        };
        req.references = vec![reference(RefKind::Video, &clip), reference(RefKind::Image, &picture)];
        let range = |req: &MinimaxH3Request| {
            let prepared = MinimaxH3PreparedRequest::Standard(Box::new(req.clone()));
            let (fewest, most) = prepared.denoise_geometry(None).sequence_tokens.expect("H3 says its tokens");
            (fewest as usize, most as usize)
        };
        let tokens = |req: &MinimaxH3Request| {
            let (fewest, most) = range(req);
            assert_eq!(fewest, most);
            fewest
        };

        // Two pairs of the clip's frames and the picture go to the text encoder as well.
        let (clip_rows, picture_rows) = (20 * 11, 40 * 20);
        let text = 128 + 2 * clip_rows + picture_rows;
        let laid_out = Ref2VaPackedPlan::build(
            &vec![H3_TEXT_TAG; text],
            &[RefLayoutEntry::video(12, 22, 40, 0), RefLayoutEntry::image(40, 80)],
            1344,
            768,
            124,
            H3_PATCH_SIZE,
            96,
            32,
        )
        .unwrap()
        .total_tokens();
        for profile in [InferenceProfile::Exact, InferenceProfile::Quality, InferenceProfile::Fast] {
            req.profile = profile;
            assert_eq!(tokens(&req), laid_out);
        }
        // Turbo's last four of eight steps use Sol; without it the first ten don't.
        let has_sol = |turbo, steps| {
            let mut req = req.clone();
            (req.turbo, req.steps) = (turbo, steps);
            MinimaxH3PreparedRequest::Standard(req).denoise_geometry(None).sol_steps
        };
        assert_eq!([has_sol(true, 8), has_sol(true, 4), has_sol(false, 10), has_sol(false, 11)], [true, false, false, true]);
        // `fast` keeps 20 to 65 % of a clip, depending on what moves in it, also if only the profile is pinned.
        let pinned = |profile| MinimaxH3PreparedRequest::Standard(req.clone()).denoise_geometry(Some(profile)).sequence_tokens;
        let beside = (laid_out - 12 * clip_rows) as u32;
        assert_eq!(pinned(InferenceProfile::Aggressive), Some((beside + 528, beside + 1716)));
        req.profile = InferenceProfile::Aggressive;
        assert_eq!(range(&req), ((beside + 528) as usize, (beside + 1716) as usize));
        req.profile = InferenceProfile::Fast;

        // Beside the clip's own rows cr-595 measured 38,228: the same but for the prompt's words.
        req.references.truncate(1);
        let with_clip = req.clone();
        assert_eq!(tokens(&req) - 12 * clip_rows, 38_278);

        // A context counts with the frames its file holds, here 39, whatever was asked for.
        let context = dir.path().join("context.safetensors");
        let held = AVContext::new(
            Some(AVContextVideo { shape: [1, 24, 12, 48, 84], data: vec![0.0; 24 * 12 * 48 * 84] }),
            None,
            Rational::from_int(0),
            r#"{"model_manifest":"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        )
        .unwrap();
        std::fs::write(&context, held.encode_safetensors().unwrap()).unwrap();
        req.references.clear();
        let plain = req.clone();
        let alone = tokens(&req);
        req.continuation = Some(ContinuationRequest {
            source: MediaSource::Staged(context),
            carry_frames: 56,
            carry_audio: false,
        });
        assert_eq!(tokens(&req), alone + 12 * 1008);
        req.continuation = None;

        // A redo of a part renders whole chunks and carries frames in from before and after it. One that ends close to the
        // take's end runs on to it, and then nothing comes after.
        let mut redone = |frames: usize, start_s, end_s| {
            let take = dir.path().join(format!("take-{frames}.mp4"));
            let mut writer =
                Mp4StreamWriter::start(Mp4StreamWriterConfig::new(&take, 64, 64).with_fps(24), None).unwrap();
            writer.push_rgb8_chunk(&vec![90; 64 * 64 * 3 * frames], frames).unwrap();
            writer.finish().unwrap();
            req.retake = Some(RetakeRequest { start_s, end_s, source_video: Some(MediaSource::Staged(take)) });
            tokens(&req)
        };
        // 192 frames, so 57 latent ones; 22 frames before it are 7, 39 after it 12, and the last one stands by itself.
        assert_eq!(redone(243, 1.0, 6.0), (57 + 7 + 12 + 1) * 1008 + 2 * 320 + 128);
        // 277 frames, so 82 latent ones.
        assert_eq!(redone(362, 5.0, 15.0), (82 + 7) * 1008 + 2 * 462 + 128);

        // An upscale pads the clip's 48 frames to 56, so 17 latent ones.
        let input = UpscaleInput::from_wire_value(json!({ "video": { "file": "clip" } })).unwrap();
        let MinimaxH3PreparedRequest::Upscale(mut upscale) = prepare_upscale_request(&input).unwrap() else {
            panic!("expected an upscale");
        };
        (upscale.video, upscale.resolution) = (MediaSource::Staged(clip), UpscaleResolution::R768p);
        let geometry = MinimaxH3PreparedRequest::Upscale(upscale.clone()).denoise_geometry(None);
        let window = 17 * clip_rows as u32;
        assert_eq!(geometry.sequence_tokens, Some((window, window)));
        assert!(!geometry.length_counts, "a shorter video has the same windows");
        // To more than 768p its latents are upscaled before that, all 17 at once.
        assert_eq!(geometry.beside_steps_bytes, 0);
        upscale.resolution = UpscaleResolution::R1440p;
        let geometry = MinimaxH3PreparedRequest::Upscale(upscale.clone()).denoise_geometry(None);
        assert!(geometry.beside_steps_bytes > 0 && !geometry.length_counts, "{geometry:?}");
        assert!(geometry.sol_steps, "all its steps but the first use Sol");
        // Those of 15 s to 2160p need more than any window, and a shorter video has fewer.
        (upscale.video, upscale.resolution) = (MediaSource::Staged(dir.path().join("take-362.mp4")), UpscaleResolution::R2160p);
        let geometry = MinimaxH3PreparedRequest::Upscale(upscale).denoise_geometry(None);
        assert!(geometry.beside_steps_bytes > 4 << 30 && geometry.length_counts && geometry.sol_steps, "{geometry:?}");
        // 5 s is the shortest video, so only its clip can be shorter.
        let shorter = |req: &MinimaxH3Request| MinimaxH3PreparedRequest::Standard(Box::new(req.clone())).denoise_geometry(None).length_counts;
        assert!(!shorter(&plain) && shorter(&with_clip));
    }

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
        assert!(p.contains("<Woman1> is the subject shown in <Picture 2>."));
        assert!(p.contains("<Person2> is the subject shown in <Picture 3>."));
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
            Some(AVContextVideo { shape: [1, 24, 12, 4, 4], data: vec![0.0; 24 * 12 * 16] }),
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

        // Latents of another size than the pickup works at aren't gone on from.
        let context = AVContext::decode_safetensors(&std::fs::read(&latents).unwrap()).unwrap();
        let of = |name: &str, args: &[&str]| {
            let made = dir.path().join(name);
            let run = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i"]).args(args).arg(&made).status();
            assert!(run.unwrap().success());
            MediaSource::Staged(made)
        };
        let heard = of("heard.mp4", &["color=s=64x64:r=24:d=2", "-f", "lavfi", "-i", "sine=d=2"]);
        assert!(PickupRequest::holds_picture(&context, Some(&heard)));
        assert!(!PickupRequest::holds_picture(&context, Some(&of("wide.mp4", &["color=s=128x64:r=24:d=2"]))));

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
                .contains("<Woman1> is the subject shown in <Picture 1>.")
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
    fn orthogonal_audio_quadrants_video_use_audio_and_voice_timbre_wiring() {
        use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};

        let dir = tempfile::tempdir().unwrap();
        let silent_plate_path = dir.path().join("silent_plate.mp4");
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&silent_plate_path, 64, 64).with_fps(24),
            None,
        )
        .unwrap();
        writer
            .push_rgb8_chunk(&vec![64u8; 64 * 64 * 3 * 24], 24)
            .unwrap();
        writer.finish().unwrap();

        let staged_silent = StagedInputs::new().with(ResolvedStagedMedia::from_path(
            "silent_plate",
            MediaKind::Video,
            silent_plate_path.clone(),
        ));

        // Q1 (EditInput default: hear_source_audio=true, generate_audio=false) on a PROBED-SILENT
        // plate: zero audio heard, so `needs_audio_vae() == false`, `overall_soundscape` /
        // `non_diegetic_music` are enforced `N/A`, and dangling audio-copy directives are stripped!
        let mut edit_q1_silent = EditInput::from_wire_value(json!({
            "plate": "silent_plate",
            "edit": "character_swap",
            "prompt": {
                "text": "subject_definitions:\n<Subject 1> (S1) is the person from <Picture 1>.\nThe synchronized soundtrack of the guide plate is reused unchanged.\n\nsummary:\n[video editing + reference generation + audio reuse] Replace the dancer.\n\nretention_analysis:\nSoundtrack of the guide plate: fully_copy - reused.\n\ndetailed_description:\n[Shot 1] <Subject 1> (S1) dances and says <d>[English] Check this out!</d>\n\noverall_soundscape:\nPreserve the original soundtrack.\n\nnon_diegetic_music:\nUpbeat pop music.",
                "references": [
                    { "key": "Picture 1", "type": "image", "file": "eve_face" }
                ]
            }
        }))
        .expect("parse EditInput Q1 silent");
        edit_q1_silent
            .plate
            .resolve_any_of("plate", &[MediaKind::Video], &staged_silent)
            .unwrap();
        let MinimaxH3PreparedRequest::Standard(req_q1_silent) =
            prepare_edit_request(&edit_q1_silent, (None, None)).expect("prepare edit Q1 silent")
        else {
            panic!("expected Standard");
        };
        assert!(req_q1_silent.hear_source_audio);
        assert!(!req_q1_silent.generate_audio);
        assert!(req_q1_silent.preserves_source_audio());
        assert!(!req_q1_silent.needs_audio_vae());
        assert_eq!(req_q1_silent.original_audio_source(), None);
        assert!(!req_q1_silent.successor_carry_audio);
        assert!(req_q1_silent.effective_prompt.starts_with("body_swap:\n\n"));
        assert!(req_q1_silent.effective_prompt.contains("overall_soundscape:\nN/A"));
        assert!(req_q1_silent.effective_prompt.contains("non_diegetic_music:\nN/A"));
        assert!(!req_q1_silent.effective_prompt.contains("Upbeat pop music"));
        assert!(!req_q1_silent.effective_prompt.contains("audio reuse"));
        assert!(!req_q1_silent.effective_prompt.contains("Soundtrack of the guide plate"));
        // The spoken line stays as it was written, though the clip has no sound.
        assert!(req_q1_silent.effective_prompt.contains("<Subject 1> (S1) is the person from <Picture 1>."));
        assert!(req_q1_silent.effective_prompt.contains("[Shot 1] <Subject 1> (S1) dances and says <d>[English] Check this out!</d>\n"));

        // Motion transfer takes the same clip as a reference: H3 makes sound beside the picture, and the clip's rows count once.
        // A previs stays on the film's clock, frame by frame, as the first version of its LoRA was made for.
        // H3 isn't told of the sound of a clip it doesn't hear; a shot that speaks of it stays.
        let sound = json!({"plate": "plate_vid", "edit": "motion_transfer", "prompt": {"references": [{"key": "Hero", "type": "image", "file": "eve_face"}], "text":
            "subject_definitions:\n<Subject 1> is the person in <Hero>.\n\nsummary:\n[video editing] <Subject 1> replaces the dancer.\n\nretention_analysis:\n<Subject 1>: attribute_transfer\nGuide video: partially_preserved - the room.\nSoundtrack of the guide video: fully_preserved\n\n\
             detailed_description:\n[Shot 1] <Subject 1> kneels and turns to the soundtrack of the guide plate.\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A"}});
        let MinimaxH3PreparedRequest::Standard(sound) = prepare_edit_request(&EditInput::from_wire_value(sound).unwrap(), (None, None)).unwrap() else { panic!("expected Standard") };
        assert!(sound.effective_prompt.contains("[Shot 1] <Subject 1> kneels and turns to the soundtrack of <Video 1>."), "{}", sound.effective_prompt);
        assert!(!sound.effective_prompt.contains("fully_preserved"), "{}", sound.effective_prompt);
        // Its words may call the clip the guide video too, as a box that names it twice does.
        assert!(sound.effective_prompt.contains("<Video 1>: partially_preserved - the room."), "{}", sound.effective_prompt);
        // A request may name the clip among its references too: H3 gets it once, and both names mean it. Another clip is one of its own.
        let twice = json!({"plate": "plate_vid", "edit": "motion_transfer", "prompt": {"text": "<Hero> dances like the woman in <Street>, the guide video's room stays, and it rains as in <Rain>.", "references": [
            {"key": "Hero", "type": "image", "file": "eve_face"}, {"key": "Street", "type": "video", "file": "plate_vid"}, {"key": "Rain", "type": "video", "file": "rain_vid"}]}});
        let MinimaxH3PreparedRequest::Standard(twice) = prepare_edit_request(&EditInput::from_wire_value(twice).unwrap(), (None, None)).unwrap() else { panic!("expected Standard") };
        assert_eq!(twice.references.iter().map(|r| (r.kind, r.is_edit)).collect::<Vec<_>>(), [(RefKind::Image, false), (RefKind::Video, true), (RefKind::Video, false)]);
        for told in ["<Street> is the video reference in <Video 1>.", "<Video 1> is the source video to edit.", "<Rain> is the video reference in <Video 2>.", "the woman in <Street>, <Video 1>'s room stays"] {
            assert!(twice.effective_prompt.contains(told) && !twice.effective_prompt.contains("<Video 3>"), "{told}: {}", twice.effective_prompt);
        }

        let mut edit = edit_q1_silent;
        for (kind, reference) in [(H3EditMode::MotionTransfer, true), (H3EditMode::Previs, false)] {
            edit.edit = kind;
            let MinimaxH3PreparedRequest::Standard(moves) = prepare_edit_request(&edit, (None, None)).expect("prepare an edit") else {
                panic!("expected Standard");
            };
            assert!(moves.samples_sound() == reference && !moves.generate_audio && !req_q1_silent.samples_sound(), "{kind:?}");
            let mut without = moves.clone();
            without.guide_video = None;
            let rows = |r: &MinimaxH3Request| r.step_rows(InferenceProfile::Fast).unwrap();
            assert_eq!(rows(&moves) == rows(&without), reference, "{kind:?}");
            // The film keeps the clip's own sound, whether H3 hears it or not.
            let mut sounds = moves.clone();
            sounds.guide_video = Some(MediaSource::Staged("plate.mp4".into()));
            assert_eq!(sounds.original_audio_source(), Some(Path::new("plate.mp4")), "{kind:?}");
            assert_eq!((sounds.should_encode_guide_audio(), sounds.needs_audio_vae()), (!reference, !reference), "{kind:?}");
        }

        // Q1 with active locked audio (audio-bearing plate OR explicit `<Audio 1>`): MUST NOT
        // overwrite `overall_soundscape` to `N/A`, because H3 treats `overall_soundscape: N/A`
        // as silence and suppresses lip-sync / beat motion!
        let edit_q1_aud = EditInput::from_wire_value(json!({
            "plate": "plate_vid",
            "edit": "vfx_edit",
            "prompt": {
                "text": "detailed_description:\n<Hero> dances to <Beat>.\n\noverall_soundscape:\nUpbeat electronic beat and rhythm.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "eve_face" },
                    { "key": "Beat", "type": "audio", "file": "song_wav" }
                ]
            }
        }))
        .expect("parse EditInput Q1 + Audio 1");
        let MinimaxH3PreparedRequest::Standard(req_q1_aud) =
            prepare_edit_request(&edit_q1_aud, (None, None)).expect("prepare edit Q1 + Audio 1")
        else {
            panic!("expected Standard");
        };
        assert!(req_q1_aud.hear_source_audio);
        assert!(!req_q1_aud.generate_audio);
        assert!(!req_q1_aud.should_encode_guide_audio());
        assert!(req_q1_aud.has_explicit_audio_ref());
        assert!(req_q1_aud.needs_audio_vae());
        assert!(req_q1_aud.effective_prompt.contains("<Audio 1> is the supplied audio reference for <Beat>."));
        assert!(req_q1_aud.effective_prompt.contains("Upbeat electronic beat and rhythm."));
        assert!(!req_q1_aud.effective_prompt.contains("overall_soundscape:\nN/A"));

        // Edit + auxiliary `<Video 1>` (without explicit `use_audio: true`) on a non-silent plate:
        // does NOT auto-enable `<Video 1>` audio (no soundtrack collision with the plate!).
        let edit_aux_vid = EditInput::from_wire_value(json!({
            "plate": "plate_vid",
            "edit": "vfx_edit",
            "prompt": {
                "text": "Apply the motion style from <RefClip>.",
                "references": [
                    { "key": "RefClip", "type": "video", "file": "ref_vid" }
                ]
            }
        }))
        .expect("parse EditInput + aux video");
        let MinimaxH3PreparedRequest::Standard(req_aux_vid) =
            prepare_edit_request(&edit_aux_vid, (None, None)).expect("prepare edit aux video")
        else {
            panic!("expected Standard");
        };
        assert!(req_aux_vid.should_encode_guide_audio());
        assert_eq!(
            req_aux_vid.references.iter().find(|r| r.kind == RefKind::Video).unwrap().has_audio,
            Some(false)
        );

        // Edit + auxiliary `<Video 1>` WITH explicit `use_audio: true`: yields plate audio cleanly!
        let edit_override_vid = EditInput::from_wire_value(json!({
            "plate": "plate_vid",
            "edit": "vfx_edit",
            "prompt": {
                "text": "Use the audio from <RefClip>.",
                "references": [
                    { "key": "RefClip", "type": "video", "file": "ref_vid", "use_audio": true }
                ]
            }
        }))
        .expect("parse EditInput + override video");
        let MinimaxH3PreparedRequest::Standard(req_override_vid) =
            prepare_edit_request(&edit_override_vid, (None, None)).expect("prepare edit override")
        else {
            panic!("expected Standard");
        };
        assert!(!req_override_vid.should_encode_guide_audio());
        assert_eq!(
            req_override_vid.references.iter().find(|r| r.kind == RefKind::Video).unwrap().has_audio,
            Some(true)
        );

        // Q4 on edit (hear_source_audio=false, generate_audio=true): drops plate guide audio
        // so DiT synthesizes fresh audio from scratch.
        let edit_q4 = EditInput::from_wire_value(json!({
            "plate": "plate_vid",
            "edit": "vfx_edit",
            "hear_source_audio": false,
            "generate_audio": true,
            "prompt": {
                "text": "The street floods with roaring water."
            }
        }))
        .expect("parse EditInput Q4");
        let MinimaxH3PreparedRequest::Standard(req_q4) =
            prepare_edit_request(&edit_q4, (None, None)).expect("prepare edit Q4")
        else {
            panic!("expected Standard");
        };
        assert!(!req_q4.hear_source_audio);
        assert!(req_q4.generate_audio);
        assert!(!req_q4.should_encode_guide_audio());
        assert!(!req_q4.effective_prompt.contains("overall_soundscape:\nN/A"));

        // Q3 (mute: hear_source_audio=false, generate_audio=false) drops explicit audio refs
        // with a warning and disables <Video 1> audio cleanly.
        let mute_in = GenerateInput::from_wire_value(json!({
            "hear_source_audio": false,
            "generate_audio": false,
            "prompt": {
                "text": "<Hero> dances to <BGM>.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "eve_face" },
                    { "key": "BGM", "type": "audio", "file": "song_wav" }
                ]
            }
        }))
        .expect("parse GenerateInput Q3 mute");
        let MinimaxH3PreparedRequest::Standard(mute_req) =
            prepare_generate_request(&mute_in, (None, None)).expect("prepare mute")
        else {
            panic!("expected Standard");
        };
        assert!(!mute_req.hear_source_audio);
        assert!(!mute_req.generate_audio);
        assert!(!mute_req.needs_audio_vae());
        assert_eq!(mute_req.references.len(), 1);
        assert!(
            mute_req.warnings.iter().any(|w| w.contains("<BGM>") && w.contains("ignores supplied audio")),
            "expected ignored audio ref warning, got: {:?}",
            mute_req.warnings
        );
        assert!(!mute_req.effective_prompt.contains("<Audio 1>"));
        assert!(mute_req.effective_prompt.contains("overall_soundscape:\nN/A"));
        assert!(mute_req.effective_prompt.contains("non_diegetic_music:\nN/A"));

        // <Video 1> use_audio wiring: enabled via explicit PromptReference.use_audio=true OR
        // via hear_source_audio=true, and disabled by default on GenerateInput.
        let vid_explicit = GenerateInput::from_wire_value(json!({
            "prompt": {
                "text": "<Hero> dances like <Clip>.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "eve_face" },
                    { "key": "Clip", "type": "video", "file": "dance_vid", "use_audio": true }
                ]
            }
        }))
        .expect("parse GenerateInput video use_audio=true");
        let MinimaxH3PreparedRequest::Standard(vid_req) =
            prepare_generate_request(&vid_explicit, (None, None)).expect("prepare video use_audio")
        else {
            panic!("expected Standard");
        };
        assert_eq!(vid_req.references[1].has_audio, Some(true));
        assert!(vid_req.effective_prompt.contains("<Audio 1> is the synchronized audio track of <Video 1>."));
        assert!(vid_req.effective_prompt.contains("audio reference"));

        // Voice-timbre cloning on wire PromptReference: <Audio 1> with voice_owner (both canonical
        // name AND slot label `"Picture 1"`) + `(S1)`.
        for owner in ["Hero", "Picture 1"] {
            let voice_in = GenerateInput::from_wire_value(json!({
                "prompt": {
                    "text": "<Hero> (S1) looks into the camera and says <d>Welcome aboard.</d>",
                    "references": [
                        { "key": "Hero", "type": "image", "file": "eve_face" },
                        { "key": "HeroVoice", "type": "audio", "file": "eve_voice_wav", "voice_owner": owner }
                    ]
                }
            }))
            .expect("parse GenerateInput voice_owner");
            let MinimaxH3PreparedRequest::Standard(voice_req) =
                prepare_generate_request(&voice_in, (None, None)).expect("prepare voice_owner")
            else {
                panic!("expected Standard");
            };
            assert!(voice_req.warnings.is_empty(), "owner={owner} warnings: {:?}", voice_req.warnings);
            assert_eq!(voice_req.references.len(), 2);
            assert_eq!(voice_req.references[1].kind, RefKind::Audio);
            assert!(
                voice_req.effective_prompt.contains("<Audio 1> is the voice-timbre reference for <Hero> (S1)."),
                "owner={owner} prompt:\n{}",
                voice_req.effective_prompt
            );
            assert!(voice_req.effective_prompt.contains("[reference generation + audio reference]"));
        }
    }

    #[test]
    fn a_voice_sample_leaves_a_clip_its_own_sound() {
        let staged = |name: &str| MediaSource::Staged(PathBuf::from(name));
        let edit = |owner: Option<&str>| {
            let mut sample = json!({ "key": "Sample", "type": "audio", "file": "voice_wav" });
            if let Some(owner) = owner {
                sample["voice_owner"] = json!(owner);
            }
            let input = EditInput::from_wire_value(json!({
                "plate": "plate_vid",
                "edit": "character_swap",
                "prompt": {
                    "text": "<Hero> takes the speaker's place.",
                    "references": [{ "key": "Hero", "type": "image", "file": "eve_face" }, sample]
                }
            }))
            .unwrap();
            let Ok(MinimaxH3PreparedRequest::Standard(mut req)) = prepare_edit_request(&input, (None, None)) else { panic!() };
            assert!(req.preserves_source_audio());
            req.guide_video = Some(staged("plate.mp4"));
            req.references[1].source = staged("sample.wav");
            req
        };
        let voice = edit(Some("Hero"));
        assert_eq!(voice.original_audio_source(), Some(Path::new("plate.mp4")));
        assert!(voice.should_encode_guide_audio(), "H3 hears the clip's sound");
        assert!(voice.references[1].lends_voice && voice.needs_audio_vae());
        assert!(voice.effective_prompt.contains("<Audio 1> is the voice-timbre reference for <Hero>."), "{}", voice.effective_prompt);
        assert!(voice.warnings.iter().any(|said| said.starts_with("<Sample> isn't used: `voice_owner` needs generate_audio=true")), "{:?}", voice.warnings);

        let music = edit(None);
        assert_eq!(music.original_audio_source(), Some(Path::new("sample.wav")));
        assert!(!music.should_encode_guide_audio() && music.warnings.is_empty(), "{:?}", music.warnings);
    }

    /// `fast` is what `draft` was, by another name (xs-222): each quality keeps its profile, its schedules and what it leaves out of a clip.
    #[test]
    fn each_quality_asks_the_engine_for_the_same_as_before() {
        for (quality, profile, dense_steps, upscale_tau, thins_clips) in [
            ("fast", InferenceProfile::Aggressive, [2, 6, 0], 175, true),
            ("standard", InferenceProfile::Fast, [4, 10, 1], 100, false),
            ("full", InferenceProfile::Quality, [4, 10, 1], 100, false),
        ] {
            let video = GenerateInput::from_wire_value(json!({ "prompt": { "text": "A fox runs." }, "quality": quality })).unwrap();
            assert_eq!(prepare_generate_request(&video, (None, None)).unwrap().default_profile(), profile);
            let shot = json!({ "video": "take_vid", "latents": null, "prompt": "A fox runs.", "seed": 7, "quality": quality });
            let shot = prepare_regenerate_shot_request(&RegenerateShotInput::from_wire_value(shot).unwrap()).unwrap();
            assert_eq!(shot.default_profile(), profile);
            let schedules = [h3_turbo_sparse_schedule(profile), h3_regular_sparse_schedule(profile), h3_upscale_sparse_schedule(profile)];
            assert_eq!((schedules.map(|schedule| schedule.dense_first_steps), schedules[2].tau_x100), (dense_steps, upscale_tau), "{quality}");
            assert_eq!(crate::ref2va::thins_clips(profile), thins_clips, "{quality}");
        }
        let draft = GenerateInput::from_wire_value(json!({ "prompt": { "text": "A fox runs." }, "quality": "draft" })).unwrap_err();
        assert!(draft.to_string().contains(r#"["fast", "standard", "full"]"#), "{draft}");
    }

    /// Its noise came from the name of its input's folder, which is another one in every run.
    #[test]
    fn an_upscale_repeats_itself_with_its_seed() {
        use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
        let seed_of = |folder: &str, seed: Value| {
            let mut input = UpscaleInput::from_wire_value(json!({ "video": "take", "prompt": { "text": "A fox runs." }, "seed": seed })).unwrap();
            let file = std::path::PathBuf::from(format!("/{folder}/inputs/000-video"));
            input.resolve_staged(&StagedInputs::new().with(ResolvedStagedMedia::from_path("take", MediaKind::Video, file.clone()))).unwrap();
            let MinimaxH3PreparedRequest::Upscale(upscale) = prepare_upscale_request(&input).unwrap() else { unreachable!() };
            assert_eq!(upscale.video, MediaSource::Staged(file));
            upscale.seed
        };
        assert_eq!((seed_of("one", json!(7)), seed_of("other", json!(7)), seed_of("one", json!(8))), (7, 7, 8));
        assert_eq!(seed_of("one", Value::Null), seed_of("other", Value::Null));
    }

    #[test]
    fn canvas_pair_and_time_range_validation() {
        assert_eq!(parse_positive_canvas_pair(&[]).unwrap(), None);
        assert_eq!(parse_positive_canvas_pair(&[1344, 768]).unwrap(), Some((1344, 768)));
        assert!(parse_positive_canvas_pair(&[0, 768]).is_err());
        assert!(parse_positive_canvas_pair(&[1344]).is_err());

        assert!(validate_time_range("retake", 1.0, 5.0).is_ok());
        assert!(validate_time_range("retake", 5.0, 5.0).is_err());
        assert!(validate_time_range("retake", -0.5, 2.0).is_err());
    }

    /// `keyframes` are pinned to their own frames, beside the first and last picture, and a time without a picture of its own is refused.
    #[test]
    fn a_picture_with_a_time_is_pinned_to_that_frame() {
        let asked = |keyframes: serde_json::Value| {
            let input = GenerateInput::from_wire_value(json!({ "prompt": "She crosses the hall.", "duration_s": 5, "last_frame": "end_img", "keyframes": keyframes })).unwrap();
            match prepare_generate_request(&input, (None, None)) {
                Ok(MinimaxH3PreparedRequest::Standard(req)) => Ok(req),
                Ok(_) => unreachable!(),
                Err(refused) => Err(refused.to_string()),
            }
        };
        let req = asked(json!([{ "image": "door_img", "at_s": 2.5 }])).unwrap();
        assert_eq!(req.keyframes.iter().map(|pinned| pinned.at).collect::<Vec<_>>(), [KeyframeAnchor::Last, KeyframeAnchor::At(60)]);
        assert_eq!(req.target_trunk(), MinimaxH3Variant::Ref2va);
        assert!(asked(json!([{ "image": "door_img", "at_s": 5.125 }])).unwrap_err().contains("same moment"));
        assert!(asked(json!([{ "image": "door_img", "at_s": 9 }])).unwrap_err().contains("past the video's last picture, at 5.12 s"));
        assert_eq!(asked(json!([{ "image": "door_img", "at_s": 0 }])).unwrap().target_trunk(), MinimaxH3Variant::Ref2va);
        assert_eq!(asked(json!([])).unwrap().target_trunk(), MinimaxH3Variant::Fl2va);
    }

    /// By the length and the carried frames that the video really has: a clip to edit may be shorter than what's asked for, and a take may
    /// have fewer frames before the pickup than are asked for.
    #[test]
    fn a_picture_with_a_time_goes_by_the_videos_real_length() {
        use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("clip.mp4");
        let mut writer = Mp4StreamWriter::start(Mp4StreamWriterConfig::new(&clip, 64, 64).with_fps(24), None).unwrap();
        writer.push_rgb8_chunk(&vec![90; 64 * 64 * 3 * 96], 96).unwrap();
        writer.finish().unwrap();
        let asked = |mut wire: serde_json::Value, at_s: f64| {
            wire["keyframes"] = json!([{ "image": "door_img", "at_s": at_s }]);
            let mut input = GenerateInput::from_wire_value(wire).unwrap();
            let staged = StagedInputs::new()
                .with(ResolvedStagedMedia::from_path("clip", MediaKind::Video, clip.clone()))
                .with(ResolvedStagedMedia::from_path("door_img", MediaKind::Image, dir.path().join("door.png")));
            input.resolve_staged(&staged).unwrap();
            match prepare_generate_request(&input, (None, None)) {
                Ok(MinimaxH3PreparedRequest::Standard(req)) => Ok(req.keyframes[0].at),
                Ok(_) => unreachable!(),
                Err(refused) => Err(refused.to_string()),
            }
        };
        // Ten seconds are asked for, and the clip has 96 frames. H3 makes 124 of it, and the rest is cut off.
        let edit = json!({ "prompt": { "text": "The door of <Plate> is red.", "references": [{ "key": "Plate", "type": "video", "file": "clip", "role": "edit" }] }, "duration_s": 10 });
        assert_eq!(asked(edit.clone(), 3.5).unwrap(), KeyframeAnchor::At(84));
        assert!(asked(edit, 4.5).unwrap_err().contains("past the video's last picture, at 3.96 s"));
        // 56 are to be carried in: before frame 30 there are 22 that H3 can take, before 60 all of them.
        let pickup = |out_frame: u32| json!({ "prompt": "She goes on.", "duration_s": 5, "carried_frames": 56, "pickup": { "take": { "type": "video", "file": "clip", "own": true }, "out_frame": out_frame } });
        assert_eq!(asked(pickup(30), 2.0).unwrap(), KeyframeAnchor::At(22 + 48));
        assert_eq!(asked(pickup(60), 2.0).unwrap(), KeyframeAnchor::At(56 + 48));
        assert!(asked(pickup(60), 1e9).unwrap_err().contains("past the new part's last picture"));
    }

    /// A picture or a clip under two names is attached once, and the words of both point to it: two people found in one frame, a box and its copy.
    #[test]
    fn a_file_under_two_names_is_attached_once() {
        let asked = |references: Value, text: &str| {
            let input = GenerateInput::from_wire_value(json!({ "prompt": { "text": text, "references": references }, "duration_s": 5 })).unwrap();
            let MinimaxH3PreparedRequest::Standard(req) = prepare_generate_request(&input, (None, None)).unwrap() else { panic!("expected Standard") };
            req
        };
        let found = |name: &str, looks: &str, file: &str| json!({ "key": name, "type": "image", "file": file, "asset_type": "character", "role": "returns", "description": looks });
        let both = asked(json!([found("Mara", "a tall woman in a red coat", "frame"), found("Joe", "a boy with a cap", "frame"), found("Ute", "a woman with a dog", "other")]), "<Mara> waves, <Joe> and <Ute> wave back.");
        assert_eq!(both.references.len(), 2, "{:?}", both.references);
        for told in ["a tall woman in a red coat", "a boy with a cap", "a woman with a dog"] {
            let line = both.effective_prompt.lines().find(|line| line.contains(told)).unwrap_or_else(|| panic!("{}", both.effective_prompt));
            assert!(line.contains(if told.contains("dog") { "<Picture 2>" } else { "<Picture 1>" }), "{line}");
        }
        assert!(!both.effective_prompt.contains("<Picture 3>"), "{}", both.effective_prompt);
        let clip = |name: &str, sound: bool| json!({ "key": name, "type": "video", "file": "clip", "use_audio": sound });
        let twice = asked(json!([clip("Walk", false), clip("Walk_copy", true)]), "As in <Walk>, with the steps of <Walk_copy>.");
        assert_eq!((twice.references.len(), twice.references[0].has_audio), (1, Some(true)));
        assert!(!twice.effective_prompt.contains("<Video 2>"), "{}", twice.effective_prompt);
        // One voice for two people goes once. The same file as the song that's heard goes beside it.
        let sound = |name: &str, owner: Option<&str>| json!({ "key": name, "type": "audio", "file": "sound", "voice_owner": owner });
        let people = || vec![found("Mara", "a tall woman in a red coat", "frame"), found("Joe", "a boy with a cap", "other")];
        let heard = |sounds: [Value; 2]| {
            let req = asked(Value::Array(people().into_iter().chain(sounds).collect()), "<Mara> and <Joe> sing <song>.");
            let voices: Vec<bool> = req.references.iter().filter(|one| one.kind == RefKind::Audio).map(|one| one.lends_voice).collect();
            (voices, req.effective_prompt)
        };
        let (voices, told) = heard([sound("low", Some("Mara")), sound("lower", Some("Joe"))]);
        assert!(voices == [true] && !told.contains("<Audio 2>"), "{voices:?} {told}");
        for sounds in [[sound("low", Some("Mara")), sound("song", None)], [sound("song", None), sound("low", Some("Mara"))]] {
            let (mut voices, told) = heard(sounds);
            voices.sort();
            assert!(voices == [false, true] && told.contains("<Audio 2>"), "{voices:?} {told}");
        }
    }

    /// One turn, pinned to its picture at both ends, under its caption alone. Its sound is computed with it: without that the picture is another.
    #[test]
    fn an_orbit_computes_its_sound_and_begins_and_ends_on_its_picture() {
        let input = OrbitInput::from_wire_value(json!({
            "prompt": {"text": "<hero>", "references": [{"key": "hero", "type": "image", "file": "sha256:hero1"}]},
            "quality": "full",
            "seed": 99
        }))
        .unwrap();
        let MinimaxH3PreparedRequest::Orbit(req) = prepare_orbit_request(&input, (None, None)).unwrap() else {
            panic!("not an Orbit");
        };
        let picture = vec![240u8; 64 * 64 * 3];
        let (_, plan) = prepare_orbit_plan(&req, |_| Ok((64, 64, picture.clone()))).unwrap();
        let turn = build_orbit_h3_request(&req, &plan, &picture, 64, 64).unwrap();
        assert!(turn.generate_audio && !turn.export_av_context);
        let [first, last] = turn.keyframes.as_slice() else { panic!("{:?}", turn.keyframes) };
        assert_eq!((first.at, last.at), (KeyframeAnchor::First, KeyframeAnchor::Last));
        assert_eq!(first.picture, last.picture);
        assert_eq!((turn.references.len(), turn.num_frames, turn.profile), (1, ORBIT_GENERATED_FRAMES, InferenceProfile::Quality));
        assert_eq!(turn.warnings, Vec::<String>::new());
        let tasks = "[keyframe completion + reference generation] ";
        assert!(turn.effective_prompt.contains(tasks), "{}", turn.effective_prompt);
        assert_eq!(turn.effective_prompt.replace(tasks, ""), plan.caption);
        assert!(
            turn.references[0].preserve_white_margin,
            "white-backdrop orbit <Picture 1> must set preserve_white_margin=true"
        );

        // Textured scene backdrop (`OrbitBackdrop::Scene`) and non-white plain backdrop
        // (`OrbitBackdrop::Plain`) keep `preserve_white_margin = false`.
        let plain_gray = vec![120u8; 64 * 64 * 3];
        let (_, plain_plan) = prepare_orbit_plan(&req, |_| Ok((64, 64, plain_gray.clone()))).unwrap();
        assert_eq!(plain_plan.backdrop, crate::orbit::OrbitBackdrop::Plain);
        let plain_turn = build_orbit_h3_request(&req, &plain_plan, &plain_gray, 64, 64).unwrap();
        assert!(!plain_turn.references[0].preserve_white_margin);

        let mut scene_rgb = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let p = (y * 64 + x) * 3;
                scene_rgb[p] = ((x * 4) % 256) as u8;
                scene_rgb[p + 1] = ((y * 4) % 256) as u8;
                scene_rgb[p + 2] = (((x + y) * 3) % 256) as u8;
            }
        }
        let (_, scene_plan) = prepare_orbit_plan(&req, |_| Ok((64, 64, scene_rgb.clone()))).unwrap();
        assert_eq!(scene_plan.backdrop, crate::orbit::OrbitBackdrop::Scene);
        let scene_turn = build_orbit_h3_request(&req, &scene_plan, &scene_rgb, 64, 64).unwrap();
        assert!(!scene_turn.references[0].preserve_white_margin);
    }

    #[test]
    fn without_references_a_pickup_and_a_retake_are_told_only_what_was_written() {
        // A long shot's second segment, in `GoesOnSpec.words`.
        let pickup_input = GenerateInput::from_wire_value(json!({
            "prompt": "integrated_multimodal_description: [Shot 1] The same take goes on without a cut. The train enters a tunnel.\noverall_soundscape: Wheels clacking.\nnon_diegetic_music: N/A",
            "duration_s": 12.0,
            "pickup": { "take": { "type": "video", "file": "take_vid", "own": true }, "out_frame": 294 }
        }))
        .unwrap();
        let MinimaxH3PreparedRequest::Standard(pickup_req) =
            prepare_generate_request(&pickup_input, (None, None)).unwrap()
        else {
            panic!("expected Standard");
        };
        assert_eq!(pickup_req.target_trunk(), MinimaxH3Variant::Ref2va);
        assert_eq!(
            pickup_req.effective_prompt,
            "detailed_description:\n[Shot 1] The same take goes on without a cut. The train enters a tunnel.\noverall_soundscape: Wheels clacking.\nnon_diegetic_music: N/A"
        );

        // Its last one, which ends on a picture.
        let seg5_input = GenerateInput::from_wire_value(json!({
            "prompt": "The train emerges into sunlight.",
            "duration_s": 12.0,
            "last_frame": "end_img",
            "pickup": { "take": { "type": "video", "file": "take_vid", "own": true }, "out_frame": 1161 }
        }))
        .unwrap();
        let MinimaxH3PreparedRequest::Standard(seg5_req) =
            prepare_generate_request(&seg5_input, (None, None)).unwrap()
        else {
            panic!("expected Standard");
        };
        assert_eq!(seg5_req.effective_prompt, "The train emerges into sunlight.\n\nnon_diegetic_music:\nN/A");

        let retake_input = RetakeInput::from_wire_value(json!({
            "video": "take_vid",
            "start_s": 2.0,
            "end_s": 5.0,
            "prompt": "She pauses and looks up at the clock tower."
        }))
        .unwrap();
        let MinimaxH3PreparedRequest::Standard(retake_req) =
            prepare_retake_request(&retake_input, (None, None)).unwrap()
        else {
            panic!("expected Standard");
        };
        assert_eq!(retake_req.target_trunk(), MinimaxH3Variant::Ref2va);
        assert_eq!(retake_req.effective_prompt, "She pauses and looks up at the clock tower.\n\nnon_diegetic_music:\nN/A");
    }

    /// A pickup needs no picture beside a sound: neither a new line for a take, whether it's heard itself or is an example, nor a later segment
    /// of a long shot in which nobody is that the request has a picture of (`Goes::shows`). Without a take, and in a retake, it still does.
    #[test]
    fn a_pickup_takes_a_sound_alone() {
        let prompt = json!({"text": "She says the words of <Line>.", "references": [{"key": "Line", "type": "audio", "file": "line"}]});
        let sound = json!({"prompt": prompt, "duration_s": 5.0});
        let refused = prepare_generate_request(&GenerateInput::from_wire_value(sound.clone()).unwrap(), (None, None)).unwrap_err();
        let retake = json!({"video": "take", "start_s": 2.0, "end_s": 5.0, "prompt": prompt});
        let retaken = prepare_retake_request(&RetakeInput::from_wire_value(retake).unwrap(), (None, None)).unwrap_err();
        for refused in [refused, retaken] {
            assert!(refused.to_string().contains("audio-only"), "{refused}");
        }

        for (more, itself) in [
            (json!({"hear_source_audio": true, "generate_audio": false}), true),
            (json!({}), false),
            (json!({"prompt": {"text": "The street is empty.", "references": [{"key": "Song", "type": "audio", "file": "song", "began_s": 0.0}]}, "hear_source_audio": true, "generate_audio": false}), true),
        ] {
            let mut asked = sound.clone();
            asked["pickup"] = json!({"take": {"type": "video", "file": "take", "own": true}, "out_frame": 120});
            more.as_object().unwrap().iter().for_each(|(field, value)| asked[field] = value.clone());
            let prepared = prepare_generate_request(&GenerateInput::from_wire_value(asked).unwrap(), (None, None));
            let MinimaxH3PreparedRequest::Standard(req) = prepared.unwrap_or_else(|why| panic!("{more}: {why}")) else { panic!("expected Standard") };
            assert_eq!((req.references.iter().map(|r| r.kind).collect::<Vec<_>>(), req.preserves_source_audio()), (vec![RefKind::Audio], itself), "{more}");
        }
    }

    #[test]
    fn edit_composite_mode_threads_through_request_and_hints() {
        for (raw, expected) in [
            (None, VideoCompositeMode::Off),
            (Some("off"), VideoCompositeMode::Off),
            (Some("auto"), VideoCompositeMode::Auto),
            (Some("on"), VideoCompositeMode::On),
        ] {
            let mut payload = json!({
                "plate": "plate_vid",
                "edit": "character_swap",
                "prompt": "Replace the dancer on the right."
            });
            if let Some(mode) = raw {
                payload["composite"] = json!(mode);
            }
            let input = EditInput::from_wire_value(payload).expect("parse EditInput");
            let MinimaxH3PreparedRequest::Standard(req) =
                prepare_edit_request(&input, (None, None)).expect("prepare edit")
            else {
                panic!("expected Standard");
            };
            assert_eq!(req.composite, expected);
            let mut hints = EntrypointPrepareHints::typed("edit");
            req.populate_hints_features(&mut hints);
            assert_eq!(
                hints.features.get("composite"),
                Some(&serde_json::json!(expected.as_wire_str()))
            );
        }
    }
}
