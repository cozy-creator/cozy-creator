//! Request parsing, strict wire schemas, staged media resolution, and Qwen3-VL prompt/reference
//! assembly for `MinimaxH3Plugin` (covering standard `generate`/`edit`/`retake`, segment
//! `fl2va_segment`/`ref2va_segment`, Regenerate-2K `upscale`/`regenerate_shot`, and `orbit`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use cozy_plugin_spec::{InputFieldSpec, MediaKind, SchemaError, StagedInputs};
use serde::Deserialize;
use serde_json::{Value, json};
use steppe_h3_video::{
    SpatialTilingConfig as SteppeSpatialTilingConfig, SteppeMode, SteppeUpscaleMode,
    SteppeUpscaleOptions, TemporalTilingConfig as SteppeTemporalTilingConfig,
};
use strassen::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload};
use strassen::{DenoiseGeometry, Error, Result, SmArch};
use strassen_media::mux::Mp4Reader;
use strassen_model::{TextEncodeRefMedia, TextEncodeRequest, TextEncodeVideoClip};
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
use crate::story::{
    self as h3_story, SegmentCallOptions, StoryReference, StoryReferenceKind,
};
use crate::{
    CanvasSize, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_FPS, H3_MAX_DURATION_S,
    H3_MAX_FRAMES, H3_MIN_DURATION_S, H3_MIN_FRAMES, MinimaxH3Variant, align_num_frames,
    frames_for_duration, resolve_canvas_size, video_latent_num_frames,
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

/// Parse optional `"profile"` (`exact | quality | fast | aggressive`) and
/// `"attention_backend"` / `"attention_kernel"` with explicit `default_profile`.
pub fn parse_profile_and_attention_with_default(
    obj: &serde_json::Map<String, Value>,
    default_profile: InferenceProfile,
) -> std::result::Result<(InferenceProfile, Option<AttentionBackend>), String> {
    let profile = match obj.get("profile").filter(|v| !v.is_null()) {
        None => default_profile,
        Some(Value::String(s)) if s.trim().is_empty() => default_profile,
        Some(Value::String(s)) => InferenceProfile::parse(s).map_err(|e| e.to_string())?,
        Some(_) => {
            return Err(
                "`profile` must be a string (exact | quality | fast | aggressive)".to_owned(),
            );
        }
    };
    let attention_backend = match obj
        .get("attention_backend")
        .or_else(|| obj.get("attention_kernel"))
        .filter(|v| !v.is_null())
    {
        None => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(Value::String(s)) => {
            Some(AttentionBackend::parse(s).map_err(|e| e.to_string())?)
        }
        Some(_) => return Err("`attention_backend` must be a string".to_owned()),
    };
    Ok((profile, attention_backend))
}

/// Look up a staged file path by exact field key or `sha256:<64-hex>` / bare 64-hex digest.
/// Never interprets `key` as a host filesystem path.
pub(crate) fn lookup_staged_path(staged: &StagedInputs, key: &str) -> Option<PathBuf> {
    let trimmed = key.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    if let Some(p) = staged.get(trimmed).and_then(|m| m.path.clone()) {
        return Some(p);
    }
    if let Some(hex) = trimmed.strip_prefix("sha256:") {
        if let Some(p) = staged.get(hex).and_then(|m| m.path.clone()) {
            return Some(p);
        }
        let lower = hex.to_ascii_lowercase();
        if let Some(p) = staged.get(&lower).and_then(|m| m.path.clone()) {
            return Some(p);
        }
        if let Some(p) = staged
            .get(&format!("sha256:{lower}"))
            .and_then(|m| m.path.clone())
        {
            return Some(p);
        }
    } else if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        let lower = trimmed.to_ascii_lowercase();
        if let Some(p) = staged
            .get(&format!("sha256:{lower}"))
            .and_then(|m| m.path.clone())
        {
            return Some(p);
        }
    }
    None
}

/// Input media source accepted in MiniMax-H3 requests (staged Engine asset input, or internal
/// in-memory buffers for Orbit orchestration and tests — never parsed from untrusted JSON).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// Unresolved reference parsed during `PrepareRequest` before `Invoke.inputs` arrives.
    Ref { field: String, value: String },
    /// Staged path verified against `Invoke.inputs`.
    Staged(PathBuf),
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
    /// Resolve an unresolved `MediaSource::Ref` against Engine's staged `StagedInputs`.
    pub fn resolve_staged(
        &mut self,
        staged: &StagedInputs,
        expected_kind: MediaKind,
    ) -> std::result::Result<(), SchemaError> {
        if let Self::Ref { field, value } = self {
            if let Some(path) = lookup_staged_path(staged, value) {
                *self = Self::Staged(path);
                return Ok(());
            }
            if let Some(entry) = staged.get(value.trim()) {
                if entry.kind != expected_kind {
                    return Err(SchemaError::StagedMediaKindMismatch {
                        field: field.clone(),
                        id: value.clone(),
                        expected: expected_kind,
                        actual: entry.kind,
                    });
                }
                *self = Self::Staged(entry.path.clone().unwrap_or_default());
                return Ok(());
            }
            return Err(SchemaError::UnresolvedStagedMedia {
                field: field.clone(),
                id: value.clone(),
                expected_kind,
            });
        }
        Ok(())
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
}

/// Ordered reference entry in a parsed [`MinimaxH3Request`].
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

/// Validated `minimax-h3/generate` `pickup` continuation (`{ take: { file, latents, own }, out_frame, beats_from }`).
#[derive(Debug, Clone, PartialEq)]
pub struct PickupRequest {
    pub take_video: Option<MediaSource>,
    pub latents: Option<MediaSource>,
    pub own: bool,
    pub out_frame: u32,
    pub beats_from: Option<f64>,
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
    /// Optional explicit attention backend override (validated against GPU arch; retired keys fail loudly).
    pub attention_backend: Option<AttentionBackend>,
    /// Non-fatal prompt/reference normalization warnings emitted during request parsing.
    pub warnings: Vec<String>,
    /// Raw wire JSON retained ONLY for offline weightless `LocalRunHarness` `run_wire` fallback
    /// (never used on live GPU `MinimaxH3Session` runs).
    pub(crate) offline_wire_payload: Option<Value>,
}

#[derive(Clone, Copy)]
enum MediaKindHint {
    Image,
    Video,
    Audio,
    Binary,
}

fn parse_staged_ref_str<'a>(
    val: &'a Value,
    field_name: &str,
) -> std::result::Result<&'a str, String> {
    let raw = match val {
        Value::String(s) => s.trim(),
        Value::Object(obj) => obj
            .get("file")
            .or_else(|| obj.get("asset"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!(
                    "`{field_name}` must be a staged input reference string or `{{\"file\": ...}}` / `{{\"asset\": ...}}` object"
                )
            })?,
        _ => {
            return Err(format!(
                "`{field_name}` must be a staged input reference string or `{{\"file\": ...}}` / `{{\"asset\": ...}}` object"
            ));
        }
    };
    if raw.is_empty() {
        return Err(format!("`{field_name}` must not be empty"));
    }
    if raw.starts_with("data:") {
        return Err(format!(
            "`{field_name}` inline data URIs are not supported; pass a staged input reference"
        ));
    }
    Ok(raw)
}

fn extract_prompt_value_text(
    val: &Value,
    field_name: &str,
) -> std::result::Result<String, String> {
    match val {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Object(map) => match map.get("text") {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(format!("`{field_name}.text` must be a string")),
        },
        _ => Err(format!(
            "`{field_name}` must be a string or `{{\"text\": ...}}` object"
        )),
    }
}

fn extract_prompt_text_only(
    obj: &serde_json::Map<String, Value>,
) -> std::result::Result<String, String> {
    if let Some(v) = obj.get("prompt").filter(|v| !v.is_null()) {
        extract_prompt_value_text(v, "prompt")
    } else if let Some(v) = obj.get("instructions").filter(|v| !v.is_null()) {
        extract_prompt_value_text(v, "instructions")
    } else {
        Ok(String::new())
    }
}

fn parse_media_source(
    value: &Value,
    hint: MediaKindHint,
    staged_inputs: &StagedInputs,
    field_name: &str,
) -> std::result::Result<MediaSource, String> {
    let raw = match value {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(format!("`{field_name}` reference must not be empty"));
            }
            if trimmed.starts_with("data:") {
                return Err(format!(
                    "`{field_name}` inline data URIs are not supported; pass a staged input reference"
                ));
            }
            trimmed.to_owned()
        }
        Value::Object(obj) => {
            let kind_field = match hint {
                MediaKindHint::Image => obj.get("image"),
                MediaKindHint::Video => obj.get("video"),
                MediaKindHint::Audio => obj.get("audio"),
                MediaKindHint::Binary => None,
            };
            let inner = obj
                .get("file")
                .or_else(|| obj.get("asset"))
                .or(kind_field)
                .filter(|v| !v.is_null())
                .ok_or_else(|| {
                    format!(
                        "`{field_name}` must be a staged asset reference string or `{{\"file\": ...}}` / `{{\"asset\": ...}}` object"
                    )
                })?;
            parse_staged_ref_str(inner, field_name)?.to_owned()
        }
        _ => {
            return Err(format!(
                "`{field_name}` must be a staged asset reference string or object"
            ));
        }
    };
    if let Some(resolved) = lookup_staged_path(staged_inputs, &raw) {
        return Ok(MediaSource::Staged(resolved));
    }
    Ok(MediaSource::Ref {
        field: field_name.to_owned(),
        value: raw,
    })
}

fn resolve_h3_aspect_ratio(raw: &str) -> std::result::Result<(u32, u32), String> {
    let Some((w_s, h_s)) = raw.split_once(':') else {
        return Err(format!("invalid `aspect_ratio` {raw:?}; expected `W:H`"));
    };
    let w: f64 = w_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` width in {raw:?}"))?;
    let h: f64 = h_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` height in {raw:?}"))?;
    let canvas = resolve_canvas_size(w, h).map_err(|e| e.to_string())?;
    Ok((canvas.width, canvas.height))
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
    voice_source: Option<MediaSource>,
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

fn media_source_dedup_key(source: &MediaSource) -> String {
    match source {
        MediaSource::Ref { field, value } => format!("ref:{field}:{value}"),
        MediaSource::Staged(p) => format!("staged:{}", p.to_string_lossy()),
        MediaSource::InlineRgb { width, height, rgb } => {
            format!("rgb:{width}x{height}:{}", hex_digest(rgb))
        }
        MediaSource::InlineVideo {
            width,
            height,
            rgb_frames,
            num_frames,
            ..
        } => format!(
            "vid:{width}x{height}x{num_frames}:{}",
            hex_digest(rgb_frames)
        ),
        MediaSource::InlineAudio {
            left,
            right,
            sample_rate,
        } => format!("aud:{sample_rate}:{}:{}", left.len(), right.len()),
        MediaSource::InlineBytes(b) => format!("bytes:{}", hex_digest(b)),
    }
}

fn parse_story_reference_entry(
    item: &Value,
    obj: &serde_json::Map<String, Value>,
    fallback_key: Option<&str>,
    inputs_field_key: Option<&str>,
    staged_inputs: &StagedInputs,
    anon_counts: &mut [usize; 3],
) -> std::result::Result<ParsedStoryRef, String> {
    let follow_loose = obj
        .get("follow")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("loose"));
    let is_edit_role = obj
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("edit"));
    let asset_type = obj
        .get("asset_type")
        .or_else(|| obj.get("metadata").and_then(|m| m.get("asset_type")))
        .and_then(Value::as_str)
        .unwrap_or("");
    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let use_audio_flag = obj
        .get("use_audio")
        .or_else(|| obj.get("has_audio"))
        .and_then(Value::as_bool);

    let has_video_field = obj.get("video").is_some_and(|v| !v.is_null());
    let has_image_field = obj.get("image").is_some_and(|v| !v.is_null());
    let has_audio_field = obj.get("audio").is_some_and(|v| !v.is_null());

    let (ref_kind, story_kind, hint) = if let Some(kind_str) = obj
        .get("kind")
        .or_else(|| obj.get("type"))
        .and_then(Value::as_str)
    {
        match kind_str.trim().to_ascii_lowercase().as_str() {
            "character" => (
                RefKind::Image,
                if follow_loose {
                    StoryReferenceKind::WorldState
                } else {
                    StoryReferenceKind::Character
                },
                MediaKindHint::Image,
            ),
            "prop" => (
                RefKind::Image,
                if follow_loose {
                    StoryReferenceKind::WorldState
                } else {
                    StoryReferenceKind::Prop
                },
                MediaKindHint::Image,
            ),
            "background" | "environment" => (
                RefKind::Image,
                if follow_loose {
                    StoryReferenceKind::WorldState
                } else {
                    StoryReferenceKind::Background
                },
                MediaKindHint::Image,
            ),
            "world_state" | "world-state" => (
                RefKind::Image,
                StoryReferenceKind::WorldState,
                MediaKindHint::Image,
            ),
            "image" | "picture" => (
                RefKind::Image,
                StoryReferenceKind::from_image_asset_type(asset_type, follow_loose),
                MediaKindHint::Image,
            ),
            "video" | "clip" => (
                RefKind::Video,
                if is_edit_role {
                    StoryReferenceKind::AnchorVideo
                } else {
                    StoryReferenceKind::Video
                },
                MediaKindHint::Video,
            ),
            "anchor_video" | "plate" => (
                RefKind::Video,
                StoryReferenceKind::AnchorVideo,
                MediaKindHint::Video,
            ),
            "audio" | "sound" => (RefKind::Audio, StoryReferenceKind::Audio, MediaKindHint::Audio),
            other => {
                return Err(format!(
                    "unsupported reference kind {other:?} (expected `image`, `video`, `audio`, `character`, `prop`, `background`, or `world_state`)"
                ));
            }
        }
    } else if has_video_field {
        (
            RefKind::Video,
            if is_edit_role {
                StoryReferenceKind::AnchorVideo
            } else {
                StoryReferenceKind::Video
            },
            MediaKindHint::Video,
        )
    } else if has_image_field {
        (
            RefKind::Image,
            StoryReferenceKind::from_image_asset_type(asset_type, follow_loose),
            MediaKindHint::Image,
        )
    } else if has_audio_field {
        (RefKind::Audio, StoryReferenceKind::Audio, MediaKindHint::Audio)
    } else {
        return Err(
            "reference entry requires string `kind` (`image`, `video`, or `audio`) or a media field (`image`, `video`, `audio`)"
                .to_owned(),
        );
    };

    let explicit_name = obj
        .get("name")
        .or_else(|| obj.get("key"))
        .or_else(|| obj.get("id"))
        .and_then(Value::as_str)
        .or(fallback_key)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (name, always_include) = match explicit_name {
        Some(n) => (n.to_owned(), false),
        None => {
            let (slot_idx, prefix) = match ref_kind {
                RefKind::Image => (0usize, "Image"),
                RefKind::Video => (1usize, "Video"),
                RefKind::Audio => (2usize, "Audio"),
            };
            anon_counts[slot_idx] += 1;
            (format!("{prefix} {}", anon_counts[slot_idx]), true)
        }
    };

    let field_label = inputs_field_key.unwrap_or("references");
    let source = if let Some(fkey) = inputs_field_key
        && let Some(path) = lookup_staged_path(staged_inputs, fkey)
    {
        MediaSource::Staged(path)
    } else {
        let dedicated = match ref_kind {
            RefKind::Image => obj.get("image"),
            RefKind::Video => obj.get("video"),
            RefKind::Audio => obj.get("audio"),
        }
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("file").filter(|v| !v.is_null()));
        match dedicated {
            Some(sub) => parse_media_source(sub, hint, staged_inputs, field_label)?,
            None => parse_media_source(item, hint, staged_inputs, field_label)?,
        }
    };

    let voice_source = if story_kind == StoryReferenceKind::Character {
        let voice_val = obj
            .get("voice")
            .filter(|v| !v.is_null())
            .or_else(|| {
                if ref_kind == RefKind::Image {
                    obj.get("audio").filter(|v| !v.is_null())
                } else {
                    None
                }
            });
        let voice_field = format!("{field_label}.voice");
        voice_val
            .map(|v| parse_media_source(v, MediaKindHint::Audio, staged_inputs, &voice_field))
            .transpose()?
    } else {
        None
    };

    let has_audio = match ref_kind {
        RefKind::Image => Some(false),
        RefKind::Video => use_audio_flag,
        RefKind::Audio => Some(true),
    };
    let story = StoryReference::new(name, story_kind)
        .with_description(description)
        .with_use_audio(ref_kind == RefKind::Video && use_audio_flag.unwrap_or(false))
        .with_voice(voice_source.is_some());

    Ok(ParsedStoryRef {
        input: H3ReferenceInput {
            kind: ref_kind,
            source,
            has_audio,
        },
        story,
        voice_source,
        always_include,
    })
}

fn parse_continuation_request(
    val: &Value,
    staged_inputs: &StagedInputs,
) -> std::result::Result<ContinuationRequest, String> {
    if val.is_string() {
        let source = parse_media_source(val, MediaKindHint::Binary, staged_inputs, "continuation")?;
        return Ok(ContinuationRequest {
            source,
            carry_frames: 22,
            carry_audio: true,
        });
    }
    let obj = val.as_object().ok_or_else(|| {
        "`continuation`/`av_context` must be a staged asset reference string or JSON object"
            .to_owned()
    })?;
    let source = if let Some(inner) = obj.get("av_context").or_else(|| obj.get("context")) {
        parse_media_source(inner, MediaKindHint::Binary, staged_inputs, "continuation")?
    } else {
        parse_media_source(val, MediaKindHint::Binary, staged_inputs, "continuation")?
    };
    let carry_frames = obj
        .get("carry_frames")
        .or_else(|| obj.get("carried_frames"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(22);
    let carry_audio = obj
        .get("carry_audio")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    Carry::new(carry_frames, carry_audio).map_err(|e| format!("invalid continuation carry: {e}"))?;
    Ok(ContinuationRequest {
        source,
        carry_frames,
        carry_audio,
    })
}

fn parse_pickup_request(
    val: &Value,
    default_carry_frames: u32,
    staged_inputs: &StagedInputs,
) -> std::result::Result<PickupRequest, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "minimax-h3 `pickup` must be an object `{ take, out_frame }`".to_owned())?;
    let take_val = obj
        .get("take")
        .filter(|v| !v.is_null())
        .ok_or_else(|| "minimax-h3 `pickup.take` is required".to_owned())?;
    let (take_video, latents, own) = if let Some(tobj) = take_val.as_object() {
        let latents = tobj
            .get("latents")
            .filter(|v| !v.is_null())
            .map(|v| {
                parse_media_source(v, MediaKindHint::Binary, staged_inputs, "pickup.take.latents")
            })
            .transpose()?;
        let take_video = if let Some(f) = tobj
            .get("file")
            .or_else(|| tobj.get("video"))
            .filter(|v| !v.is_null())
        {
            Some(parse_media_source(
                f,
                MediaKindHint::Video,
                staged_inputs,
                "pickup.take.file",
            )?)
        } else if latents.is_none() {
            Some(parse_media_source(
                take_val,
                MediaKindHint::Video,
                staged_inputs,
                "pickup.take.file",
            )?)
        } else {
            None
        };
        let own = tobj.get("own").and_then(Value::as_bool).unwrap_or(false);
        (take_video, latents, own)
    } else {
        let take_video = Some(parse_media_source(
            take_val,
            MediaKindHint::Video,
            staged_inputs,
            "pickup.take.file",
        )?);
        (take_video, None, false)
    };
    if take_video.is_none() && latents.is_none() {
        return Err(
            "minimax-h3 `pickup.take` must provide a staged video `file` or `latents`".into(),
        );
    }
    let out_frame = obj
        .get("out_frame")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n >= 1)
        .ok_or_else(|| "minimax-h3 `pickup.out_frame` must be an integer >= 1".to_owned())?;
    let beats_from = match obj.get("beats_from").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let b = v
                .as_f64()
                .ok_or_else(|| "minimax-h3 `pickup.beats_from` must be a number".to_owned())?;
            if !b.is_finite() || b < 0.0 {
                return Err(format!(
                    "minimax-h3 `pickup.beats_from` ({b}) must be finite and >= 0"
                ));
            }
            Some(b)
        }
    };
    Carry::new(default_carry_frames, true)
        .map_err(|e| format!("invalid pickup carry_frames: {e}"))?;
    Ok(PickupRequest {
        take_video,
        latents,
        own,
        out_frame,
        beats_from,
        carry_frames: default_carry_frames,
    })
}

fn validate_retake_bounds(start_s: f64, end_s: f64) -> std::result::Result<(), String> {
    if !start_s.is_finite() || !end_s.is_finite() || start_s < 0.0 || end_s <= start_s {
        return Err(format!(
            "`retake` bounds [{start_s}, {end_s}] must be finite with 0 <= start_s < end_s"
        ));
    }
    Ok(())
}

fn parse_retake_request(
    val: &Value,
    fallback_video: Option<&MediaSource>,
    staged_inputs: &StagedInputs,
) -> std::result::Result<RetakeRequest, String> {
    if let Some(arr) = val.as_array() {
        if arr.len() != 2 {
            return Err("`retake` array must be `[start_s, end_s]`".into());
        }
        let start_s = arr[0]
            .as_f64()
            .ok_or_else(|| "`retake[0]` (`start_s`) must be a number".to_owned())?;
        let end_s = arr[1]
            .as_f64()
            .ok_or_else(|| "`retake[1]` (`end_s`) must be a number".to_owned())?;
        validate_retake_bounds(start_s, end_s)?;
        return Ok(RetakeRequest {
            start_s,
            end_s,
            source_video: fallback_video.cloned(),
            suffix_context: None,
        });
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "`retake` must be `[start_s, end_s]` or an object".to_owned())?;
    let start_s = obj
        .get("start_s")
        .or_else(|| obj.get("start"))
        .and_then(Value::as_f64)
        .ok_or_else(|| "`retake.start_s` must be a number".to_owned())?;
    let end_s = obj
        .get("end_s")
        .or_else(|| obj.get("end"))
        .and_then(Value::as_f64)
        .ok_or_else(|| "`retake.end_s` must be a number".to_owned())?;
    validate_retake_bounds(start_s, end_s)?;
    let source_video = obj
        .get("source_video")
        .or_else(|| obj.get("video"))
        .filter(|v| !v.is_null())
        .map(|v| parse_media_source(v, MediaKindHint::Video, staged_inputs, "retake.source_video"))
        .transpose()?
        .or_else(|| fallback_video.cloned());
    let suffix_context = obj
        .get("suffix_av_context")
        .or_else(|| obj.get("suffix"))
        .filter(|v| !v.is_null())
        .map(|v| {
            parse_media_source(
                v,
                MediaKindHint::Binary,
                staged_inputs,
                "retake.suffix_av_context",
            )
        })
        .transpose()?;
    Ok(RetakeRequest {
        start_s,
        end_s,
        source_video,
        suffix_context,
    })
}

fn parse_steppe_upscale_options(
    val: &Value,
    num_frames: u32,
    default_seed: u64,
) -> std::result::Result<Option<SteppeUpscaleOptions>, String> {
    let f_lat = video_latent_num_frames(num_frames).map_err(|e| e.to_string())? as usize;
    match val {
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => {
            let mode = if f_lat >= 7 {
                SteppeUpscaleMode::Spatiotemporal
            } else {
                SteppeUpscaleMode::Spatial
            };
            let mut opts = SteppeUpscaleOptions::fast_4step(mode);
            opts.seed = default_seed;
            opts.spatial_tiling = SteppeSpatialTilingConfig::consumer_gpu_default();
            opts.temporal_tiling = SteppeTemporalTilingConfig::consumer_gpu_default();
            Ok(Some(opts))
        }
        Value::String(s) => {
            let mode = SteppeUpscaleMode::parse(s).map_err(|e| e.to_string())?;
            steppe_h3_video::validate_source_frames(f_lat, mode.is_temporal())
                .map_err(|e| e.to_string())?;
            let mut opts = SteppeUpscaleOptions::fast_4step(mode);
            opts.seed = default_seed;
            opts.spatial_tiling = SteppeSpatialTilingConfig::consumer_gpu_default();
            opts.temporal_tiling = SteppeTemporalTilingConfig::consumer_gpu_default();
            Ok(Some(opts))
        }
        Value::Object(map) => {
            if map.get("enabled").and_then(Value::as_bool) == Some(false) {
                return Ok(None);
            }
            let upscale_mode = if let Some(m) = map.get("mode").and_then(Value::as_str) {
                SteppeUpscaleMode::parse(m).map_err(|e| e.to_string())?
            } else {
                let spatial = map.get("spatial").and_then(Value::as_bool).unwrap_or(true);
                let temporal = map
                    .get("temporal")
                    .and_then(Value::as_bool)
                    .unwrap_or(f_lat >= 7);
                SteppeUpscaleMode::from_flags(spatial, temporal).map_err(|e| e.to_string())?
            };
            steppe_h3_video::validate_source_frames(f_lat, upscale_mode.is_temporal())
                .map_err(|e| e.to_string())?;
            let sampling_mode = match map
                .get("sampling_mode")
                .or_else(|| map.get("preset"))
                .and_then(Value::as_str)
            {
                Some(s) => SteppeMode::parse(s).map_err(|e| e.to_string())?,
                None => SteppeMode::Fast4Step,
            };
            let mut opts = match sampling_mode {
                SteppeMode::Fast4Step => SteppeUpscaleOptions::fast_4step(upscale_mode),
                SteppeMode::Base => SteppeUpscaleOptions::base_30step(upscale_mode),
            };
            opts.seed = map
                .get("seed")
                .and_then(Value::as_u64)
                .unwrap_or(default_seed);
            if let Some(steps) = map
                .get("steps")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
            {
                opts.steps = Some(steps);
            }
            if let Some(shift) = map.get("shift").and_then(Value::as_f64) {
                opts.shift = Some(shift);
            }
            if let Some(hff) = map.get("hff").and_then(Value::as_f64) {
                opts.hff = if hff < 0.0 { None } else { Some(hff as f32) };
            }
            if let Some(guidance) = map.get("guidance").and_then(Value::as_f64) {
                opts.guidance = guidance as f32;
            }
            if let Some(ns) = map.get("noise_scale").and_then(Value::as_f64) {
                opts.noise_scale = ns as f32;
            }
            let tile_rows = map
                .get("tile_rows")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(SteppeSpatialTilingConfig::consumer_gpu_default().tile_rows);
            let tile_cols = map
                .get("tile_cols")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(SteppeSpatialTilingConfig::consumer_gpu_default().tile_cols);
            opts.spatial_tiling = SteppeSpatialTilingConfig::new(tile_rows, tile_cols);

            let tw = map
                .get("temporal_window")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(SteppeTemporalTilingConfig::consumer_gpu_default().window_frames);
            let tc = map
                .get("temporal_context")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(SteppeTemporalTilingConfig::consumer_gpu_default().context_frames);
            let tb = map
                .get("temporal_blend")
                .and_then(Value::as_bool)
                .unwrap_or(SteppeTemporalTilingConfig::consumer_gpu_default().blend_overlap);
            opts.temporal_tiling = SteppeTemporalTilingConfig {
                window_frames: tw,
                context_frames: tc,
                blend_overlap: tb,
            };
            Ok(Some(opts))
        }
        _ => Err("`steppe_upscale` must be a boolean, mode string, or JSON object".into()),
    }
}

impl MinimaxH3Request {
    /// Parse and validate a Cozy `minimax-h3` JSON payload + staged inputs allowlist.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("minimax-h3 request payload must be a JSON object".into()),
        };

        let mut prompt = extract_prompt_text_only(obj)?;
        let mut story_base_text = prompt.clone();
        let mut beats_duration_s: Option<u32> = None;
        let mut used_beats_schema = false;

        let extract_text_field = |val: &Value| -> String {
            match val {
                Value::String(s) => s.trim().to_owned(),
                Value::Object(m) => m
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned(),
                _ => String::new(),
            }
        };

        let ref_kind_tag = |k: RefKind| -> u8 {
            match k {
                RefKind::Image => 0,
                RefKind::Video => 1,
                RefKind::Audio => 2,
            }
        };
        let embedded_dedup_source =
            |rmap: &serde_json::Map<String, Value>, parsed: &ParsedStoryRef| -> String {
                let raw_file_id = rmap
                    .get("file")
                    .or_else(|| rmap.get("image"))
                    .or_else(|| rmap.get("video"))
                    .or_else(|| rmap.get("audio"))
                    .or_else(|| rmap.get("path"))
                    .or_else(|| rmap.get("sha256"))
                    .or_else(|| rmap.get("digest"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if !parsed.always_include {
                    raw_file_id.unwrap_or("").to_owned()
                } else {
                    raw_file_id
                        .map(str::to_owned)
                        .unwrap_or_else(|| media_source_dedup_key(&parsed.input.source))
                }
            };
        let mut embedded_ref_entries: Vec<ParsedStoryRef> = Vec::new();
        let mut embedded_dedup: BTreeSet<(String, u8, String)> = BTreeSet::new();
        let mut anon_counts: [usize; 3] = [0; 3];
        let mut collect_prompt_refs =
            |val: &Value, prefix: &str| -> std::result::Result<(), String> {
                let Some(refs_val) = val.as_object().and_then(|m| m.get("references")) else {
                    return Ok(());
                };
                match refs_val {
                    Value::Array(refs) => {
                        for (idx, item) in refs.iter().enumerate() {
                            let Some(rmap) = item.as_object() else {
                                continue;
                            };
                            let field_key = format!("{prefix}.references.{idx}.file");
                            let parsed = parse_story_reference_entry(
                                item,
                                rmap,
                                None,
                                Some(&field_key),
                                staged_inputs,
                                &mut anon_counts,
                            )?;
                            let dedup_key = (
                                h3_story::name_key(&parsed.story.name),
                                ref_kind_tag(parsed.input.kind),
                                embedded_dedup_source(rmap, &parsed),
                            );
                            if embedded_dedup.insert(dedup_key) {
                                embedded_ref_entries.push(parsed);
                            }
                        }
                    }
                    Value::Object(refs_map) => {
                        for (key, item) in refs_map {
                            let Some(rmap) = item.as_object() else {
                                continue;
                            };
                            let field_key = format!("{prefix}.references.{key}.file");
                            let parsed = parse_story_reference_entry(
                                item,
                                rmap,
                                Some(key.as_str()),
                                Some(&field_key),
                                staged_inputs,
                                &mut anon_counts,
                            )?;
                            let dedup_key = (
                                h3_story::name_key(&parsed.story.name),
                                ref_kind_tag(parsed.input.kind),
                                embedded_dedup_source(rmap, &parsed),
                            );
                            if embedded_dedup.insert(dedup_key) {
                                embedded_ref_entries.push(parsed);
                            }
                        }
                    }
                    _ => {}
                }
                Ok(())
            };

        for field in ["prompt", "instructions", "summary"] {
            if let Some(value) = obj.get(field) {
                collect_prompt_refs(value, field)?;
            }
        }
        if let Some(beats) = obj.get("beats").and_then(Value::as_array) {
            for (idx, beat) in beats.iter().enumerate() {
                if let Some(desc) = beat.get("description") {
                    collect_prompt_refs(desc, &format!("beats.{idx}.description"))?;
                }
            }
        }
        for field in ["soundscape", "music"] {
            if let Some(value) = obj.get(field) {
                collect_prompt_refs(value, field)?;
            }
        }
        drop(collect_prompt_refs);
        let bound_count = embedded_ref_entries.len();

        let soundscape_txt = match obj.get("soundscape") {
            Some(v) if !v.is_null() => extract_text_field(v),
            _ => String::new(),
        };
        let music_txt = match obj.get("music") {
            Some(v) if !v.is_null() => extract_text_field(v),
            _ => String::new(),
        };

        if prompt.trim().is_empty()
            && (obj.get("beats").is_some()
                || obj.get("summary").is_some()
                || obj.get("soundscape").is_some()
                || obj.get("music").is_some())
        {
            used_beats_schema = true;
            let summary_txt = match obj.get("summary") {
                Some(v) if !v.is_null() => extract_text_field(v),
                _ => String::new(),
            };

            let mut beat_lines: Vec<String> = Vec::new();
            let mut total_dur_s: u32 = 0;
            let mut raw_single_beat: Option<String> = None;
            if let Some(beats) = obj.get("beats").and_then(Value::as_array) {
                for beat in beats {
                    let Some(bmap) = beat.as_object() else {
                        continue;
                    };
                    let dur_s = bmap
                        .get("duration")
                        .and_then(|v| {
                            v.as_u64().or_else(|| {
                                v.as_f64().filter(|f| *f > 0.0).map(|f| f.round() as u64)
                            })
                        })
                        .and_then(|n| u32::try_from(n).ok())
                        .filter(|&d| d > 0)
                        .unwrap_or(15);
                    if let Some(desc) = bmap.get("description") {
                        let txt = extract_text_field(desc);
                        if !txt.is_empty() {
                            if beats.len() == 1 && summary_txt.is_empty() {
                                raw_single_beat = Some(txt.clone());
                            }
                            let prefix = if beat_lines.is_empty() && !txt.starts_with("[Shot ") {
                                "[Shot 1] "
                            } else {
                                ""
                            };
                            if total_dur_s > 0 {
                                let mins = total_dur_s / 60;
                                let secs = total_dur_s % 60;
                                beat_lines
                                    .push(format!("{prefix}At {mins:02}:{secs:02}.000, {txt}"));
                            } else {
                                beat_lines.push(format!("{prefix}{txt}"));
                            }
                        }
                    }
                    total_dur_s = total_dur_s.saturating_add(dur_s);
                }
            }
            if total_dur_s > H3_MAX_DURATION_S {
                return Err(format!(
                    "minimax-h3 single-pass generation supports at most {H3_MAX_DURATION_S} s \
                     ({H3_MAX_FRAMES} frames), got {total_dur_s} s across beats; \
                     chain shots longer than {H3_MAX_DURATION_S} s with `pickup`"
                ));
            }
            if total_dur_s > 0 {
                beats_duration_s = Some(total_dur_s);
            }

            let raw_body = if let Some(single) = raw_single_beat {
                single
            } else {
                let mut sections = Vec::new();
                if !summary_txt.is_empty() {
                    if h3_story::starts_with_section_header(&summary_txt) {
                        sections.push(summary_txt.trim().to_owned());
                    } else {
                        sections.push(format!("summary:\n{summary_txt}"));
                    }
                }
                if !beat_lines.is_empty() {
                    let beats_joined = beat_lines.join("\n");
                    if let Some(first) = sections.first_mut()
                        && let Some(merged) = h3_story::append_to_explicit_section(
                            first,
                            "detailed_description",
                            &beats_joined,
                        )
                    {
                        *first = merged;
                    } else {
                        sections.push(format!("detailed_description:\n{beats_joined}"));
                    }
                }
                sections.join("\n\n")
            };
            story_base_text = raw_body.clone();
            if !raw_body.is_empty() {
                let mut body = raw_body;
                let lower = body.to_ascii_lowercase();
                if !soundscape_txt.is_empty()
                    && !lower.contains("audio:")
                    && !lower.contains("overall_soundscape:")
                {
                    body.push_str(&format!("\n\naudio: {soundscape_txt}"));
                }
                if !music_txt.is_empty() && !lower.contains("non_diegetic_music") {
                    body.push_str(&format!("\n\nnon_diegetic_music: {music_txt}"));
                }
                prompt = body;
            }
        }

        let is_edit_entrypoint = entrypoint.eq_ignore_ascii_case("edit")
            || entrypoint.to_ascii_lowercase().starts_with("edit_");
        let explicit_edit_raw = obj
            .get("edit")
            .or_else(|| obj.get("edit_mode"))
            .filter(|v| !v.is_null());
        let plate_raw = obj.get("plate").filter(|v| !v.is_null());
        let explicit_guide_raw = obj
            .get("guide_video")
            .or_else(|| obj.get("plate_video"))
            .or_else(|| obj.get("source_video"))
            .filter(|v| !v.is_null());

        let (plate, mut guide_video) = if let Some(edit_val) = explicit_edit_raw {
            let mode = match edit_val {
                Value::String(s) if s.trim().is_empty() => {
                    if is_edit_entrypoint {
                        Some(PlateMode::VfxEdit)
                    } else {
                        None
                    }
                }
                Value::String(s) => Some(
                    PlateMode::parse(s).map_err(|e| format!("invalid edit/edit_mode: {e}"))?,
                ),
                _ => return Err("`edit`/`edit_mode` must be a string".into()),
            };
            let guide = match explicit_guide_raw.or(plate_raw) {
                Some(v) => Some(parse_media_source(
                    v,
                    MediaKindHint::Video,
                    staged_inputs,
                    "plate",
                )?),
                None => lookup_staged_path(staged_inputs, "plate").map(MediaSource::Staged),
            };
            (mode, guide)
        } else if let Some(p_val) = plate_raw {
            let legacy_mode = match p_val {
                Value::String(s) if s.trim().is_empty() => Some(None),
                Value::String(s)
                    if (!is_edit_entrypoint
                        || explicit_guide_raw.is_some()
                        || (lookup_staged_path(staged_inputs, "plate").is_none()
                            && lookup_staged_path(staged_inputs, s).is_none())) =>
                {
                    PlateMode::parse(s).ok().map(Some)
                }
                _ => None,
            };
            if let Some(mode) = legacy_mode {
                let guide = explicit_guide_raw
                    .map(|v| {
                        parse_media_source(v, MediaKindHint::Video, staged_inputs, "guide_video")
                    })
                    .transpose()?;
                (mode, guide)
            } else if is_edit_entrypoint || p_val.is_object() {
                let guide = match explicit_guide_raw {
                    Some(v) => Some(parse_media_source(
                        v,
                        MediaKindHint::Video,
                        staged_inputs,
                        "guide_video",
                    )?),
                    None => Some(parse_media_source(
                        p_val,
                        MediaKindHint::Video,
                        staged_inputs,
                        "plate",
                    )?),
                };
                let mode = if is_edit_entrypoint {
                    Some(PlateMode::VfxEdit)
                } else {
                    None
                };
                (mode, guide)
            } else {
                return Err(match p_val {
                    Value::String(s) => format!(
                        "invalid plate/edit_mode: {}",
                        PlateMode::parse(s).unwrap_err()
                    ),
                    _ => "`plate`/`edit_mode` must be a string".into(),
                });
            }
        } else {
            let guide = explicit_guide_raw
                .map(|v| parse_media_source(v, MediaKindHint::Video, staged_inputs, "guide_video"))
                .transpose()?
                .or_else(|| {
                    if is_edit_entrypoint {
                        lookup_staged_path(staged_inputs, "plate").map(MediaSource::Staged)
                    } else {
                        None
                    }
                });
            let mode = if is_edit_entrypoint && guide.is_some() {
                Some(PlateMode::VfxEdit)
            } else {
                None
            };
            (mode, guide)
        };

        if let Some(mode) = plate
            && guide_video.is_none()
        {
            return Err(format!(
                "plate edit mode {:?} requires `plate` / `guide_video` / `plate_video` / `source_video`",
                mode.spec().mode
            ));
        }

        let mut parsed_refs = embedded_ref_entries;
        if let Some(refs_val) = obj.get("references").filter(|v| !v.is_null()) {
            let arr = refs_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                let rmap = item
                    .as_object()
                    .ok_or_else(|| "each entry in `references` must be a JSON object".to_owned())?;
                let field_key = format!("references.{idx}.file");
                parsed_refs.push(parse_story_reference_entry(
                    item,
                    rmap,
                    None,
                    Some(&field_key),
                    staged_inputs,
                    &mut anon_counts,
                )?);
            }
        } else {
            for key in ["images", "image_references"] {
                if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| format!("`{key}` must be a JSON array"))?;
                    for (idx, item) in arr.iter().enumerate() {
                        let source = parse_media_source(
                            item,
                            MediaKindHint::Image,
                            staged_inputs,
                            &format!("{key}.{idx}"),
                        )?;
                        anon_counts[0] += 1;
                        let name = format!("Image {}", anon_counts[0]);
                        parsed_refs.push(ParsedStoryRef {
                            input: H3ReferenceInput {
                                kind: RefKind::Image,
                                source,
                                has_audio: Some(false),
                            },
                            story: StoryReference::new(name, StoryReferenceKind::Character),
                            voice_source: None,
                            always_include: true,
                        });
                    }
                }
            }
            for key in ["videos", "video_references"] {
                if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| format!("`{key}` must be a JSON array"))?;
                    for (idx, item) in arr.iter().enumerate() {
                        let has_audio = item
                            .get("use_audio")
                            .or_else(|| item.get("has_audio"))
                            .and_then(Value::as_bool);
                        let source = parse_media_source(
                            item,
                            MediaKindHint::Video,
                            staged_inputs,
                            &format!("{key}.{idx}"),
                        )?;
                        anon_counts[1] += 1;
                        let name = format!("Video {}", anon_counts[1]);
                        parsed_refs.push(ParsedStoryRef {
                            input: H3ReferenceInput {
                                kind: RefKind::Video,
                                source,
                                has_audio,
                            },
                            story: StoryReference::new(name, StoryReferenceKind::Video)
                                .with_use_audio(has_audio.unwrap_or(false)),
                            voice_source: None,
                            always_include: true,
                        });
                    }
                }
            }
            for key in ["audios", "audio_references"] {
                if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| format!("`{key}` must be a JSON array"))?;
                    for (idx, item) in arr.iter().enumerate() {
                        let source = parse_media_source(
                            item,
                            MediaKindHint::Audio,
                            staged_inputs,
                            &format!("{key}.{idx}"),
                        )?;
                        anon_counts[2] += 1;
                        let name = format!("Audio {}", anon_counts[2]);
                        parsed_refs.push(ParsedStoryRef {
                            input: H3ReferenceInput {
                                kind: RefKind::Audio,
                                source,
                                has_audio: Some(true),
                            },
                            story: StoryReference::new(name, StoryReferenceKind::Audio),
                            voice_source: None,
                            always_include: true,
                        });
                    }
                }
            }
        }

        let first_frame = obj
            .get("first_frame")
            .filter(|v| !v.is_null())
            .map(|v| parse_media_source(v, MediaKindHint::Image, staged_inputs, "first_frame"))
            .transpose()?;
        let last_frame = obj
            .get("last_frame")
            .filter(|v| !v.is_null())
            .map(|v| parse_media_source(v, MediaKindHint::Image, staged_inputs, "last_frame"))
            .transpose()?;

        let mut continuation = obj
            .get("continuation")
            .or_else(|| obj.get("av_context"))
            .filter(|v| !v.is_null())
            .map(|v| parse_continuation_request(v, staged_inputs))
            .transpose()?;

        let pickup = if let Some(pickup_val) = obj.get("pickup").filter(|v| !v.is_null()) {
            if continuation.is_some() {
                return Err(
                    "minimax-h3 cannot combine `pickup` and `continuation`/`av_context` in the same request"
                        .into(),
                );
            }
            let carry_frames_default = obj
                .get("carried_frames")
                .or_else(|| obj.get("carry_frames"))
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(22);
            let parsed_pickup =
                parse_pickup_request(pickup_val, carry_frames_default, staged_inputs)?;
            if let Some(ref lat) = parsed_pickup.latents {
                continuation = Some(ContinuationRequest {
                    source: lat.clone(),
                    carry_frames: parsed_pickup.carry_frames,
                    carry_audio: true,
                });
            }
            Some(parsed_pickup)
        } else {
            None
        };

        let anchor_ref_indices: Vec<usize> = parsed_refs
            .iter()
            .enumerate()
            .filter(|(_, r)| r.story.kind == StoryReferenceKind::AnchorVideo)
            .map(|(i, _)| i)
            .collect();
        if anchor_ref_indices.len() > 1
            || (!anchor_ref_indices.is_empty() && guide_video.is_some())
        {
            return Err(
                "at most one `plate` / `anchor_video` reference is allowed per call".to_owned(),
            );
        }
        if let Some(&anchor_idx) = anchor_ref_indices.first() {
            guide_video = Some(parsed_refs[anchor_idx].input.source.clone());
        }

        let has_ref_anchor = !anchor_ref_indices.is_empty();
        let is_plate_edit = plate.is_some()
            || has_ref_anchor
            || (guide_video.is_some()
                && obj.get("retake").filter(|v| !v.is_null()).is_none()
                && !entrypoint.eq_ignore_ascii_case("retake"));
        if !parsed_refs.is_empty()
            && !is_plate_edit
            && parsed_refs.iter().all(|r| r.input.kind == RefKind::Audio)
        {
            let kinds: Vec<RefKind> = parsed_refs.iter().map(|r| r.input.kind).collect();
            validate_reference_policy(&kinds).map_err(|e| e.to_string())?;
        }

        let mut warnings: Vec<String> = Vec::new();
        let (references, synthesized_prompt) = if !parsed_refs.is_empty() || is_plate_edit {
            let mut story_refs: Vec<StoryReference> = parsed_refs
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
                    && (idx < bound_count || parsed_refs[idx].always_include)
                {
                    forced.insert(sref.name.clone());
                }
            }

            let opts = SegmentCallOptions {
                soundscape: soundscape_txt.clone(),
                music: music_txt.clone(),
                index: 0,
                forced,
                retained: BTreeMap::new(),
                added: BTreeSet::new(),
                keyframes: first_frame.is_some() || last_frame.is_some(),
                continues: continuation.is_some() || pickup.is_some(),
            };
            let call = h3_story::segment_call(&story_base_text, &story_refs, &opts);
            warnings.extend(call.warnings);

            for (idx, bound) in story_refs.iter().take(bound_count).enumerate() {
                let selected = |voice: bool| {
                    call.references.iter().any(|r| {
                        r.source_index == Some(idx) && r.voice_owner.is_some() == voice
                    })
                };
                if !selected(false) || (bound.has_voice && !selected(true)) {
                    return Err(format!(
                        "H3 could not include all media bound to <{}>. Check the reference limits and include a visual reference with audio.",
                        bound.name
                    ));
                }
            }

            let mut final_refs = Vec::with_capacity(call.references.len());
            for sref in &call.references {
                if sref.kind == StoryReferenceKind::AnchorVideo {
                    continue;
                }
                let Some(idx) = sref.source_index else {
                    continue;
                };
                if sref.voice_owner.is_some() {
                    if let Some(ref voice_src) = parsed_refs[idx].voice_source {
                        final_refs.push(H3ReferenceInput {
                            kind: RefKind::Audio,
                            source: voice_src.clone(),
                            has_audio: Some(true),
                        });
                    }
                } else {
                    final_refs.push(parsed_refs[idx].input.clone());
                }
            }
            if !final_refs.is_empty() {
                let kinds: Vec<RefKind> = final_refs.iter().map(|r| r.kind).collect();
                validate_reference_policy(&kinds).map_err(|e| e.to_string())?;
            }
            let is_fl2va = final_refs.is_empty()
                && !is_plate_edit
                && continuation.is_none()
                && pickup.is_none();
            let enc = h3_story::encoder_prompt(is_fl2va, &call.prompt);
            (final_refs, enc)
        } else {
            let is_fl2va = continuation.is_none() && pickup.is_none();
            let base = if used_beats_schema
                || !soundscape_txt.is_empty()
                || !music_txt.is_empty()
            {
                h3_story::fl2va_text(&story_base_text, &soundscape_txt, &music_txt)
            } else {
                h3_story::encoder_prompt(is_fl2va, &prompt)
            };
            (Vec::new(), base)
        };

        let effective_prompt = match plate {
            Some(mode) => inject_plate_trigger_preserving_sections(&synthesized_prompt, mode),
            None => synthesized_prompt,
        };

        let retake = if let Some(retake_val) = obj.get("retake").filter(|v| !v.is_null()) {
            Some(parse_retake_request(
                retake_val,
                guide_video.as_ref(),
                staged_inputs,
            )?)
        } else if entrypoint.eq_ignore_ascii_case("retake") {
            let start_s = obj
                .get("start_s")
                .or_else(|| obj.get("start"))
                .and_then(Value::as_f64)
                .ok_or_else(|| "minimax-h3/retake requires numeric `start_s`".to_owned())?;
            let end_s = obj
                .get("end_s")
                .or_else(|| obj.get("end"))
                .and_then(Value::as_f64)
                .ok_or_else(|| "minimax-h3/retake requires numeric `end_s`".to_owned())?;
            validate_retake_bounds(start_s, end_s)?;
            let source_video = obj
                .get("video")
                .or_else(|| obj.get("source_video"))
                .filter(|v| !v.is_null())
                .map(|v| parse_media_source(v, MediaKindHint::Video, staged_inputs, "video"))
                .transpose()?
                .or_else(|| guide_video.clone())
                .or_else(|| {
                    lookup_staged_path(staged_inputs, "video.file")
                        .or_else(|| lookup_staged_path(staged_inputs, "video"))
                        .map(MediaSource::Staged)
                });
            let suffix_context = obj
                .get("suffix_av_context")
                .or_else(|| obj.get("suffix"))
                .filter(|v| !v.is_null())
                .map(|v| {
                    parse_media_source(
                        v,
                        MediaKindHint::Binary,
                        staged_inputs,
                        "suffix_av_context",
                    )
                })
                .transpose()?;
            Some(RetakeRequest {
                start_s,
                end_s,
                source_video,
                suffix_context,
            })
        } else {
            None
        };

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };
        let (default_w, default_h) = match aspect_ratio.as_deref() {
            Some(ar) => resolve_h3_aspect_ratio(ar)?,
            None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
        };
        let explicit_w = match obj.get("width") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
            ),
        };
        let explicit_h = match obj.get("height") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
            ),
        };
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

        let explicit_frames = obj
            .get("num_frames")
            .or_else(|| obj.get("frames"))
            .filter(|v| !v.is_null());
        let (duration_s, num_frames) = if let Some(fv) = explicit_frames {
            let raw_f = fv
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`num_frames`/`frames` must be a positive integer".to_owned())?;
            let aligned = align_num_frames(raw_f).map_err(|e| e.to_string())?;
            if aligned > H3_MAX_FRAMES {
                return Err(format!(
                    "minimax-h3 single-pass generation supports at most {H3_MAX_DURATION_S} s \
                     ({H3_MAX_FRAMES} aligned frames), got {aligned} frames ({raw_f} requested); \
                     use `pickup` continuation for shots longer than {H3_MAX_DURATION_S} s"
                ));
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
            (dur, bounded)
        } else if let Some(v) = obj
            .get("duration_s")
            .or_else(|| obj.get("duration"))
            .filter(|v| !v.is_null())
        {
            let d = v
                .as_u64()
                .or_else(|| v.as_f64().filter(|f| *f > 0.0).map(|f| f.round() as u64))
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`duration_s` must be a positive number".to_owned())?;
            if d == 0 || d > H3_MAX_DURATION_S {
                return Err(format!(
                    "minimax-h3 single-pass `duration_s` must be in 1..={H3_MAX_DURATION_S} \
                     (got {d}); use `pickup` continuation for shots longer than {H3_MAX_DURATION_S} s"
                ));
            }
            let aligned = frames_for_duration(d).map_err(|e| e.to_string())?;
            let bounded = if aligned < H3_MIN_FRAMES {
                warnings.push(format!(
                    "requested duration {d} s is below MiniMax-H3's trained {H3_MIN_DURATION_S} s \
                     minimum ({H3_MIN_FRAMES} frames); sampling {H3_MIN_FRAMES} frames"
                ));
                H3_MIN_FRAMES
            } else {
                aligned
            };
            (d, bounded)
        } else if let Some(d) = beats_duration_s {
            let aligned = frames_for_duration(d).map_err(|e| e.to_string())?;
            let bounded = if aligned < H3_MIN_FRAMES {
                warnings.push(format!(
                    "requested beats duration {d} s is below MiniMax-H3's trained \
                     {H3_MIN_DURATION_S} s minimum ({H3_MIN_FRAMES} frames); sampling {H3_MIN_FRAMES} frames"
                ));
                H3_MIN_FRAMES
            } else {
                aligned
            };
            (d, bounded)
        } else if let Some(ref ret) = retake {
            let start_f = (ret.start_s * f64::from(H3_FPS)).round() as u32;
            let end_f = (ret.end_s * f64::from(H3_FPS)).round() as u32;
            let span_f = end_f.saturating_sub(start_f).max(1);
            let est = align_num_frames(span_f.saturating_add(RETAKE_PREFIX_FRAMES))
                .map_err(|e| e.to_string())?;
            if est > H3_MAX_FRAMES {
                return Err(format!(
                    "minimax-h3 single-pass retake window [{:.2}s, {:.2}s] ({span_f} frames + \
                     {RETAKE_PREFIX_FRAMES} prefix) exceeds single-pass ceiling ({H3_MAX_FRAMES} \
                     frames / {H3_MAX_DURATION_S} s); narrow the retake range",
                    ret.start_s, ret.end_s
                ));
            }
            let bounded = est.max(H3_MIN_FRAMES);
            let dur = bounded.div_ceil(H3_FPS).max(1);
            (dur, bounded)
        } else {
            let dur = H3_DEFAULT_DURATION_S;
            let aligned = frames_for_duration(dur).map_err(|e| e.to_string())?;
            (dur, aligned)
        };

        let explicit_steps = obj
            .get("num_inference_steps")
            .or_else(|| obj.get("steps"))
            .filter(|v| !v.is_null());
        let requested_turbo = obj.get("turbo").and_then(Value::as_bool).unwrap_or(true);
        let turbo = if entrypoint.contains("turbo") {
            true
        } else {
            requested_turbo && explicit_steps.is_none()
        };
        let default_steps = if turbo {
            H3_DEFAULT_TURBO_STEPS
        } else {
            H3_DEFAULT_FULL_STEPS
        };
        let steps = match explicit_steps {
            None => default_steps,
            Some(v) => {
                let s = v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| "`steps` must be a positive integer".to_owned())?;
                if s == 0 || s > 200 {
                    return Err("`steps` must be in 1..=200".into());
                }
                s
            }
        };

        let seed = match obj.get("seed") {
            None | Some(Value::Null) => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let export_av_context = obj
            .get("export_av_context")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let successor_carry_frames = obj
            .get("carry_frames")
            .or_else(|| obj.get("carried_frames"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(22);
        let successor_carry_audio = obj
            .get("carry_audio")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if export_av_context {
            Carry::new(successor_carry_frames, successor_carry_audio)
                .map_err(|e| format!("invalid carry config: {e}"))?;
        }

        let steppe_upscale = obj
            .get("steppe_upscale")
            .or_else(|| obj.get("steppe"))
            .filter(|v| !v.is_null())
            .map(|v| parse_steppe_upscale_options(v, num_frames, seed))
            .transpose()?
            .flatten();

        let default_profile = match obj.get("quality").filter(|v| !v.is_null()) {
            None => InferenceProfile::Fast,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "" | "standard" => InferenceProfile::Fast,
                "full" => InferenceProfile::Quality,
                "draft" => InferenceProfile::Aggressive,
                other => {
                    return Err(format!(
                        "minimax-h3 `quality` must be full|standard|draft, got {other:?}"
                    ));
                }
            },
            Some(_) => {
                return Err("minimax-h3 `quality` must be a string (full|standard|draft)".into());
            }
        };
        let (profile, attention_backend) =
            parse_profile_and_attention_with_default(obj, default_profile)?;

        let mut req = Self {
            prompt,
            effective_prompt,
            references,
            first_frame,
            last_frame,
            plate,
            guide_video,
            has_ref_anchor,
            continuation,
            pickup,
            retake,
            turbo,
            duration_s,
            num_frames,
            width,
            height,
            aspect_ratio,
            explicit_dimensions,
            steps,
            seed,
            loras: Vec::new(),
            export_av_context,
            successor_carry_frames,
            successor_carry_audio,
            steppe_upscale,
            profile,
            attention_backend,
            warnings,
            offline_wire_payload: None,
        };
        req.refresh_canvas_from_media();
        Ok(req)
    }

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
            soundscape: String::new(),
            music: String::new(),
            index: 0,
            forced,
            retained: BTreeMap::new(),
            added: BTreeSet::new(),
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
            offline_wire_payload: None,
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

    pub fn qwen3vl_mode_str(&self) -> &'static str {
        if !self.references.is_empty()
            || self.plate.is_some()
            || (self.guide_video.is_some() && self.retake.is_none())
            || self.continuation.is_some()
            || self.pickup.is_some()
            || self.retake.is_some()
        {
            "ref2va"
        } else if self.first_frame.is_some() || self.last_frame.is_some() {
            "fl2va"
        } else {
            "t2va"
        }
    }

    pub fn target_trunk(&self) -> MinimaxH3Variant {
        if !self.references.is_empty()
            || self.plate.is_some()
            || self.guide_video.is_some()
            || self.continuation.is_some()
            || self.pickup.is_some()
            || self.retake.is_some()
        {
            MinimaxH3Variant::Ref2va
        } else {
            MinimaxH3Variant::Fl2va
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), json!(self.width));
        f.insert("height".into(), json!(self.height));
        f.insert("num_frames".into(), json!(self.num_frames));
        f.insert("duration_s".into(), json!(self.duration_s));
        f.insert("steps".into(), json!(self.steps));
        f.insert("seed".into(), json!(self.seed));
        f.insert("turbo".into(), json!(self.turbo));
        f.insert("profile".into(), json!(self.profile.as_str()));
        if let Some(backend) = self.attention_backend {
            f.insert("attention_backend".into(), json!(backend.as_str()));
        }
        f.insert("qwen3vl_mode".into(), json!(self.qwen3vl_mode_str()));
        f.insert("trunk".into(), json!(self.target_trunk().component_name()));
        f.insert("num_references".into(), json!(self.references.len()));
        f.insert("has_first_frame".into(), json!(self.first_frame.is_some()));
        f.insert("has_last_frame".into(), json!(self.last_frame.is_some()));
        f.insert("has_guide_video".into(), json!(self.guide_video.is_some()));
        f.insert(
            "has_continuation".into(),
            json!(self.continuation.is_some()),
        );
        f.insert("has_pickup".into(), json!(self.pickup.is_some()));
        if let Some(ref pick) = self.pickup {
            f.insert("pickup_out_frame".into(), json!(pick.out_frame));
            if let Some(bf) = pick.beats_from {
                f.insert("pickup_beats_from".into(), json!(bf));
            }
        }
        f.insert("has_retake".into(), json!(self.retake.is_some()));
        f.insert("lora_count".into(), json!(self.loras.len()));
        if let Some(mode) = self.plate {
            f.insert("plate".into(), json!(mode));
            f.insert("plate_trigger".into(), json!(mode.spec().trigger));
        }
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), json!(ar));
        }
        if let Some(ref steppe) = self.steppe_upscale {
            f.insert(
                "steppe_upscale".into(),
                json!({
                    "mode": steppe.upscale_mode.as_str(),
                    "sampling_mode": match steppe.sampling_mode {
                        SteppeMode::Fast4Step => "fast4step",
                        SteppeMode::Base => "base",
                    },
                    "spatial": steppe.upscale_mode.is_spatial(),
                    "temporal": steppe.upscale_mode.is_temporal(),
                }),
            );
        }
        f
    }

    pub fn resolve_staged(&mut self, staged: &StagedInputs) -> std::result::Result<(), SchemaError> {
        for r in &mut self.references {
            let expected = match r.kind {
                RefKind::Image => MediaKind::Image,
                RefKind::Video => MediaKind::Video,
                RefKind::Audio => MediaKind::Audio,
            };
            r.source.resolve_staged(staged, expected)?;
        }
        if let Some(ref mut src) = self.first_frame {
            src.resolve_staged(staged, MediaKind::Image)?;
        }
        if let Some(ref mut src) = self.last_frame {
            src.resolve_staged(staged, MediaKind::Image)?;
        }
        if let Some(ref mut src) = self.guide_video {
            src.resolve_staged(staged, MediaKind::Video)?;
        }
        if let Some(ref mut cont) = self.continuation {
            cont.source.resolve_staged(staged, MediaKind::Video)?;
        }
        if let Some(ref mut pick) = self.pickup {
            if let Some(ref mut vid) = pick.take_video {
                vid.resolve_staged(staged, MediaKind::Video)?;
            }
            if let Some(ref mut lat) = pick.latents {
                lat.resolve_staged(staged, MediaKind::Video)?;
            }
        }
        if let Some(ref mut retake) = self.retake {
            if let Some(ref mut src) = retake.source_video {
                src.resolve_staged(staged, MediaKind::Video)?;
            }
            if let Some(ref mut suf) = retake.suffix_context {
                suf.resolve_staged(staged, MediaKind::Video)?;
            }
        }
        self.refresh_canvas_from_media();
        Ok(())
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
// Open-H3-Regenerate-2K (`minimax-h3/upscale`) Request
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

impl MinimaxH3UpscaleRequest {
    pub fn from_payload(
        payload: &Value,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("minimax-h3/upscale request payload must be a JSON object".into()),
        };

        let video_val = obj
            .get("video")
            .or_else(|| obj.get("source_video"))
            .or_else(|| obj.get("input_video"))
            .filter(|v| !v.is_null())
            .ok_or_else(|| "minimax-h3/upscale requires `video` input".to_owned())?;

        let (video, shot_latents, shot_description) = if let Some(vobj) = video_val.as_object()
            && vobj.contains_key("file")
        {
            let file_val = vobj
                .get("file")
                .filter(|v| !v.is_null())
                .ok_or_else(|| "`video.file` must be non-null".to_owned())?;
            let vid =
                parse_media_source(file_val, MediaKindHint::Video, staged_inputs, "video.file")?;
            let lats = vobj
                .get("latents")
                .filter(|v| !v.is_null())
                .map(|v| {
                    parse_media_source(v, MediaKindHint::Binary, staged_inputs, "video.latents")
                })
                .transpose()?;
            let desc = vobj
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned);
            (vid, lats, desc)
        } else {
            let vid = parse_media_source(video_val, MediaKindHint::Video, staged_inputs, "video")?;
            (vid, None, None)
        };

        let top_latents = obj
            .get("latents")
            .or_else(|| obj.get("input_latents"))
            .filter(|v| !v.is_null())
            .map(|v| parse_media_source(v, MediaKindHint::Binary, staged_inputs, "latents"))
            .transpose()?;
        let latents = top_latents.or(shot_latents);

        for field in [Some(payload), obj.get("prompt"), obj.get("instructions")]
            .into_iter()
            .flatten()
        {
            if let Some(refs) = field.get("references") {
                match refs {
                    Value::Null => {}
                    Value::Array(items) if items.is_empty() => {}
                    Value::Object(items) if items.is_empty() => {}
                    _ => {
                        return Err(
                            "minimax-h3/upscale accepts only text in its prompt. Supply the source through `video` and remove prompt attachments.".into(),
                        );
                    }
                }
            }
        }
        let raw_prompt = extract_prompt_text_only(obj)?;

        let mut warnings = Vec::new();
        let mut prompt = raw_prompt.trim().to_owned();
        if prompt.is_empty()
            && let Some(ref desc) = shot_description
        {
            prompt = desc.trim().to_owned();
        }
        if prompt.is_empty() && latents.is_none() {
            warnings.push(
                "no text to guide this upscale; add a prompt for a closer result".to_owned(),
            );
        }

        let resolution = match obj
            .get("to")
            .or_else(|| obj.get("resolution"))
            .filter(|v| !v.is_null())
        {
            None => RegenerateResolution::R1440p,
            Some(Value::String(s)) if s.trim().is_empty() => RegenerateResolution::R1440p,
            Some(Value::String(s)) => RegenerateResolution::parse(s).map_err(|e| e.to_string())?,
            Some(_) => {
                return Err(
                    "minimax-h3/upscale `to`/`resolution` must be a string (1080p|1440p|2160p)"
                        .into(),
                );
            }
        };

        let raw_strength = match obj.get("strength").filter(|v| !v.is_null()) {
            None => H3_UPSCALE_DEFAULT_STRENGTH,
            Some(v) => v
                .as_f64()
                .ok_or_else(|| "minimax-h3/upscale `strength` must be a number".to_owned())?,
        };
        let (strength, strength_warn) = snap_regenerate_strength(raw_strength)?;
        if let Some(w) = strength_warn {
            warnings.push(w);
        }

        let preset = match obj
            .get("quality")
            .or_else(|| obj.get("preset"))
            .filter(|v| !v.is_null())
        {
            None => RegeneratePreset::Standard,
            Some(Value::String(s)) => RegeneratePreset::parse(s).map_err(|e| e.to_string())?,
            Some(_) => {
                return Err(
                    "minimax-h3/upscale `quality`/`preset` must be a string (full|standard|draft)"
                        .into(),
                );
            }
        };

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                    .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
            ),
        };

        let default_profile = match preset {
            RegeneratePreset::Full => InferenceProfile::Quality,
            RegeneratePreset::Standard => InferenceProfile::Fast,
            RegeneratePreset::Draft => InferenceProfile::Aggressive,
        };
        let (profile, attention_backend) =
            parse_profile_and_attention_with_default(obj, default_profile)?;

        Ok(Self {
            video,
            latents,
            prompt,
            resolution,
            strength,
            preset,
            seed,
            warnings,
            profile,
            attention_backend,
        })
    }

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

    pub fn resolve_staged(&mut self, staged: &StagedInputs) -> std::result::Result<(), SchemaError> {
        self.video.resolve_staged(staged, MediaKind::Video)?;
        if let Some(ref mut lats) = self.latents {
            lats.resolve_staged(staged, MediaKind::Video)?;
        }
        Ok(())
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        let (comp_h, comp_w, kept_h) = self.resolution.canonical_16_9();
        f.insert("entrypoint".into(), Value::from("upscale"));
        f.insert("resolution".into(), json!(self.resolution));
        f.insert("strength".into(), Value::from(self.strength));
        f.insert("preset".into(), json!(self.preset));
        f.insert("target_width".into(), Value::from(comp_w));
        f.insert("target_height".into(), Value::from(kept_h));
        f.insert("computed_height".into(), Value::from(comp_h));
        f.insert(
            "has_input_latents".into(),
            Value::from(self.latents.is_some()),
        );
        f.insert("profile".into(), json!(self.profile.as_str()));
        if let Some(backend) = self.attention_backend {
            f.insert("attention_backend".into(), json!(backend.as_str()));
        }
        if let Some(seed) = self.seed {
            f.insert("seed".into(), Value::from(seed));
        }
        f
    }

    pub fn effective_seed(&self) -> u64 {
        if let Some(s) = self.seed {
            return s;
        }
        let id_str = match &self.video {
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
pub fn is_orbit_request(application: &str, entrypoint: &str, payload: &Value) -> bool {
    if application.to_ascii_lowercase().contains("orbit") {
        return true;
    }
    let ep = entrypoint.trim().to_ascii_lowercase();
    if matches!(ep.as_str(), "orbit" | "orb360" | "turntable" | "turn") || ep.contains("orbit") {
        return true;
    }
    if let Some(obj) = payload.as_object() {
        if obj.get("orbit").and_then(Value::as_bool) == Some(true) {
            return true;
        }
        if obj
            .get("mode")
            .and_then(Value::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("orbit"))
        {
            return true;
        }
    }
    false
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

/// Validated `orbit` turntable request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitRequest {
    pub subject: MediaSource,
    pub subject_mention: String,
    pub instructions: String,
    pub loop_mode: OrbitLoopMode,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub seed: u64,
    pub turbo: bool,
    pub orb360_lora_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

fn extract_first_prompt_image_ref(
    obj: &serde_json::Map<String, Value>,
    staged: &StagedInputs,
) -> std::result::Result<Option<(String, MediaSource)>, String> {
    let (prefix, val) = if let Some(v) = obj.get("prompt").filter(|v| !v.is_null()) {
        ("prompt", v)
    } else if let Some(v) = obj.get("instructions").filter(|v| !v.is_null()) {
        ("instructions", v)
    } else {
        return Ok(None);
    };
    let Some(refs_val) = val
        .as_object()
        .and_then(|m| m.get("references"))
        .filter(|v| !v.is_null())
    else {
        return Ok(None);
    };
    match refs_val {
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                let placeholder_key = format!("{prefix}.references.{i}.file");
                if let Some(s) = item.as_str() {
                    if !s.trim().is_empty() {
                        let src =
                            parse_media_source(item, MediaKindHint::Image, staged, &placeholder_key)?;
                        return Ok(Some((format!("image_{}", i + 1), src)));
                    }
                    continue;
                }
                let Some(item_obj) = item.as_object() else {
                    continue;
                };
                if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                    && !ty.eq_ignore_ascii_case("image")
                {
                    continue;
                }
                let key = item_obj
                    .get("key")
                    .or_else(|| item_obj.get("name"))
                    .or_else(|| item_obj.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("image_{}", i + 1));
                let src = if let Some(file_val) = item_obj
                    .get("file")
                    .or_else(|| item_obj.get("image"))
                    .filter(|v| !v.is_null())
                {
                    if file_val.as_str().is_some_and(|s| s.trim().is_empty()) {
                        continue;
                    }
                    parse_media_source(file_val, MediaKindHint::Image, staged, &placeholder_key)?
                } else if let Some(mapped) = lookup_staged_path(staged, &placeholder_key) {
                    MediaSource::Staged(mapped)
                } else {
                    MediaSource::Ref {
                        field: placeholder_key.clone(),
                        value: placeholder_key,
                    }
                };
                return Ok(Some((key, src)));
            }
        }
        Value::Object(refs_obj) => {
            for (key, item) in refs_obj {
                if item.is_null() {
                    continue;
                }
                let placeholder_key = format!("{prefix}.references.{key}.file");
                let src = if let Some(item_obj) = item.as_object() {
                    if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                        && !ty.eq_ignore_ascii_case("image")
                    {
                        continue;
                    }
                    if let Some(file_val) = item_obj
                        .get("file")
                        .or_else(|| item_obj.get("image"))
                        .filter(|v| !v.is_null())
                    {
                        if file_val.as_str().is_some_and(|s| s.trim().is_empty()) {
                            continue;
                        }
                        parse_media_source(
                            file_val,
                            MediaKindHint::Image,
                            staged,
                            &placeholder_key,
                        )?
                    } else if let Some(mapped) = lookup_staged_path(staged, &placeholder_key) {
                        MediaSource::Staged(mapped)
                    } else {
                        MediaSource::Ref {
                            field: placeholder_key.clone(),
                            value: placeholder_key,
                        }
                    }
                } else {
                    parse_media_source(item, MediaKindHint::Image, staged, &placeholder_key)?
                };
                return Ok(Some((key.clone(), src)));
            }
        }
        _ => {}
    }
    Ok(None)
}

impl OrbitRequest {
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "orbit request payload must be a JSON object".to_owned())?;

        let instructions = extract_prompt_text_only(obj)?;
        let (subject, default_mention) = if let Some(subject_val) = obj
            .get("subject")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("first_frame"))
            .or_else(|| obj.get("reference"))
            .filter(|v| !v.is_null())
        {
            (
                parse_media_source(subject_val, MediaKindHint::Image, staged_inputs, "subject")?,
                None,
            )
        } else if let Some((ref_key, ref_src)) = extract_first_prompt_image_ref(obj, staged_inputs)?
        {
            (ref_src, Some(ref_key))
        } else {
            return Err(
                "orbit requires a subject image (`subject`, `image`, `first_frame`, `reference`, or `instructions.references`)"
                    .to_owned(),
            );
        };

        let subject_mention = obj
            .get("subject_mention")
            .or_else(|| obj.get("subject_name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                default_mention
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "subject".to_owned());

        let loop_mode = match obj.get("loop_mode").and_then(Value::as_str) {
            None | Some("") | Some("pinned") => OrbitLoopMode::Pinned,
            Some("bridged") => OrbitLoopMode::Bridged,
            Some(other) => {
                return Err(format!(
                    "unsupported orbit `loop_mode` {other:?} (expected `pinned` or `bridged`)"
                ));
            }
        };

        let subject_wh = subject.probe_image_dimensions();
        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };

        let (default_w, default_h) = match aspect_ratio.as_deref() {
            Some(ar) => {
                let (aw, ah) =
                    strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
                let canvas = resolve_canvas_size(aw, ah).map_err(|e| e.to_string())?;
                (canvas.width, canvas.height)
            }
            None => match subject_wh {
                Some((sw, sh)) => {
                    let canvas = resolve_orbit_subject_canvas(sw, sh);
                    (canvas.width, canvas.height)
                }
                None => (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT),
            },
        };

        let explicit_w = match obj.get("width").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
            ),
        };
        let explicit_h = match obj.get("height").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
            ),
        };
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

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };
        let turbo = obj.get("turbo").and_then(Value::as_bool).unwrap_or(true);

        Ok(Self {
            subject,
            subject_mention,
            instructions,
            loop_mode,
            width,
            height,
            explicit_dimensions,
            seed,
            turbo,
            orb360_lora_path: None,
            aspect_ratio,
        })
    }

    pub fn resolve_staged(&mut self, staged: &StagedInputs) -> std::result::Result<(), SchemaError> {
        self.subject.resolve_staged(staged, MediaKind::Image)?;
        if !self.explicit_dimensions
            && let Some((sw, sh)) = self.subject.probe_image_dimensions()
        {
            let canvas = resolve_orbit_subject_canvas(sw, sh);
            self.width = canvas.width;
            self.height = canvas.height;
        }
        Ok(())
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("mode".into(), Value::from("orbit"));
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("generated_frames".into(), Value::from(ORBIT_GENERATED_FRAMES));
        f.insert("loop_frames".into(), Value::from(ORBIT_LOOP_FRAMES));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("turbo".into(), Value::from(self.turbo));
        f.insert("lora_ref".into(), Value::from(ORBIT_LORA_REF));
        f.insert(
            "loop_mode".into(),
            Value::from(match self.loop_mode {
                OrbitLoopMode::Pinned => "pinned",
                OrbitLoopMode::Bridged => "bridged",
            }),
        );
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), json!(ar));
        }
        f.insert("orbit".into(), orbit_metadata_json()["orbit"].clone());
        f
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
        &req.instructions,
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
// Unified Prepared Request Enum & Strict Wire Schemas (`#[serde(deny_unknown_fields)]`)
// ============================================================================

/// Unified typed request enum prepared by `MinimaxH3Plugin::prepare`.
#[derive(Debug, Clone)]
pub enum MinimaxH3PreparedRequest {
    Standard(Box<MinimaxH3Request>),
    Upscale(Box<MinimaxH3UpscaleRequest>),
    Orbit(Box<OrbitRequest>),
}

impl MinimaxH3PreparedRequest {
    pub fn resolve_staged(&mut self, staged: &StagedInputs) -> std::result::Result<(), SchemaError> {
        match self {
            Self::Standard(r) => r.resolve_staged(staged),
            Self::Upscale(r) => r.resolve_staged(staged),
            Self::Orbit(r) => r.resolve_staged(staged),
        }
    }

    pub fn denoise_geometry(&self) -> DenoiseGeometry {
        match self {
            Self::Standard(r) => DenoiseGeometry::video(r.width, r.height, r.num_frames)
                .with_reference_tokens(r.references.len() as u32),
            Self::Upscale(r) => {
                let (comp_h, comp_w, _kept_h) = r.resolution.canonical_16_9();
                DenoiseGeometry::video(comp_w, comp_h, H3_MIN_FRAMES)
            }
            Self::Orbit(r) => {
                DenoiseGeometry::video(r.width, r.height, ORBIT_GENERATED_FRAMES)
                    .with_reference_tokens(1)
            }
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

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        match self {
            Self::Standard(r) => r.summary_features(),
            Self::Upscale(r) => r.summary_features(),
            Self::Orbit(r) => r.summary_features(),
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

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct MinimaxH3WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    summary: Option<Value>,
    #[serde(default)]
    beats: Option<Value>,
    #[serde(default)]
    soundscape: Option<Value>,
    #[serde(default)]
    music: Option<Value>,
    #[serde(default)]
    plate: Option<Value>,
    #[serde(default)]
    edit: Option<Value>,
    #[serde(default)]
    edit_mode: Option<Value>,
    #[serde(default)]
    guide_video: Option<Value>,
    #[serde(default)]
    plate_video: Option<Value>,
    #[serde(default)]
    source_video: Option<Value>,
    #[serde(default)]
    video: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    images: Option<Value>,
    #[serde(default)]
    image_references: Option<Value>,
    #[serde(default)]
    videos: Option<Value>,
    #[serde(default)]
    video_references: Option<Value>,
    #[serde(default)]
    audios: Option<Value>,
    #[serde(default)]
    audio_references: Option<Value>,
    #[serde(default)]
    first_frame: Option<Value>,
    #[serde(default)]
    last_frame: Option<Value>,
    #[serde(default)]
    continuation: Option<Value>,
    #[serde(default)]
    av_context: Option<Value>,
    #[serde(default)]
    pickup: Option<Value>,
    #[serde(default)]
    retake: Option<Value>,
    #[serde(default)]
    start_s: Option<Value>,
    #[serde(default)]
    start: Option<Value>,
    #[serde(default)]
    end_s: Option<Value>,
    #[serde(default)]
    end: Option<Value>,
    #[serde(default)]
    suffix_av_context: Option<Value>,
    #[serde(default)]
    suffix: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    num_frames: Option<Value>,
    #[serde(default)]
    frames: Option<Value>,
    #[serde(default)]
    duration_s: Option<Value>,
    #[serde(default)]
    duration: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    quality: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    num_inference_steps: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    export_av_context: Option<Value>,
    #[serde(default)]
    carry_frames: Option<Value>,
    #[serde(default)]
    carried_frames: Option<Value>,
    #[serde(default)]
    carry_audio: Option<Value>,
    #[serde(default)]
    steppe_upscale: Option<Value>,
    #[serde(default)]
    steppe: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
    #[serde(default)]
    guidance_scale: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct MinimaxH3SegmentWireRequest {
    #[serde(flatten)]
    base: MinimaxH3WireRequest,
    #[serde(default)]
    canvas: Option<Value>,
    #[serde(default)]
    next_context_frames: Option<Value>,
    #[serde(default)]
    next_context_audio: Option<Value>,
    #[serde(default)]
    latents: Option<Value>,
    #[serde(default)]
    context_frames: Option<Value>,
    #[serde(default)]
    context_audio: Option<Value>,
    #[serde(default)]
    previous_provenance: Option<Value>,
    #[serde(default)]
    context: Option<Value>,
    #[serde(default)]
    held: Option<Value>,
    #[serde(default)]
    new_frames: Option<Value>,
    #[serde(default)]
    suffix_frames: Option<Value>,
    #[serde(default)]
    suffix_audio: Option<Value>,
    #[serde(default)]
    tail: Option<Value>,
    #[serde(default)]
    lead: Option<Value>,
    #[serde(default)]
    closes: Option<Value>,
    #[serde(default)]
    picture_edges: Option<Value>,
    #[serde(default)]
    characters: Option<Value>,
    #[serde(default)]
    earlier_latents: Option<Value>,
    #[serde(default)]
    earlier_videos: Option<Value>,
    #[serde(default)]
    assets: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct MinimaxH3UpscaleWireRequest {
    #[serde(default)]
    video: Option<Value>,
    #[serde(default)]
    source_video: Option<Value>,
    #[serde(default)]
    input_video: Option<Value>,
    #[serde(default)]
    latents: Option<Value>,
    #[serde(default)]
    input_latents: Option<Value>,
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    to: Option<Value>,
    #[serde(default)]
    resolution: Option<Value>,
    #[serde(default)]
    strength: Option<Value>,
    #[serde(default)]
    quality: Option<Value>,
    #[serde(default)]
    preset: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct OrbitWireRequest {
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    subject: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    first_frame: Option<Value>,
    #[serde(default)]
    reference: Option<Value>,
    #[serde(default)]
    subject_mention: Option<Value>,
    #[serde(default)]
    subject_name: Option<Value>,
    #[serde(default)]
    loop_mode: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    orbit: Option<Value>,
    #[serde(default)]
    mode: Option<Value>,
}

/// Validate wire fields strictly and parse into [`MinimaxH3PreparedRequest`].
pub fn parse_minimax_h3_wire_request(
    entrypoint: &str,
    payload: &Value,
    staged: &StagedInputs,
    application: &str,
) -> std::result::Result<(MinimaxH3PreparedRequest, Option<TextEncodeRequest>), String> {
    let ep_lower = entrypoint.trim().to_ascii_lowercase();
    let normalized = if payload.is_null() {
        json!({})
    } else {
        payload.clone()
    };

    if is_orbit_request(application, entrypoint, &normalized) {
        let _wire: OrbitWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid orbit request: {e}"))?;
        let req = OrbitRequest::from_payload(&normalized, entrypoint, staged)?;
        return Ok((MinimaxH3PreparedRequest::Orbit(Box::new(req)), None));
    }

    if is_minimax_h3_upscale_entrypoint(entrypoint) {
        let _wire: MinimaxH3UpscaleWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid minimax-h3/upscale request: {e}"))?;
        let req = MinimaxH3UpscaleRequest::from_payload(&normalized, staged)?;
        return Ok((MinimaxH3PreparedRequest::Upscale(Box::new(req)), None));
    }

    if matches!(ep_lower.as_str(), "fl2va_segment" | "ref2va_segment") {
        let _wire: MinimaxH3SegmentWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid minimax-h3 segment request: {e}"))?;
    } else if matches!(
        ep_lower.as_str(),
        "" | "generate" | "generate_turbo" | "edit" | "retake"
    ) {
        let _wire: MinimaxH3WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid minimax-h3 request: {e}"))?;
    } else {
        return Err(format!("unknown minimax-h3 entrypoint `{entrypoint}`"));
    }

    let req = MinimaxH3Request::from_payload(&normalized, entrypoint, staged)?;
    let pre_encode = if req.qwen3vl_mode_str() == "t2va" && req.references.is_empty() {
        Some(build_minimax_h3_qwen3vl_text_request(
            req.effective_prompt.clone(),
            "t2va",
            Vec::new(),
            None,
        ))
    } else {
        None
    };
    Ok((MinimaxH3PreparedRequest::Standard(Box::new(req)), pre_encode))
}

const fn wf(name: &'static str) -> InputFieldSpec {
    InputFieldSpec {
        name,
        ..InputFieldSpec::__PLACEHOLDER
    }
}

pub const MINIMAX_H3_COMMON_WIRE_FIELDS: &[InputFieldSpec] = &[
    wf("prompt"),
    wf("instructions"),
    wf("summary"),
    wf("beats"),
    wf("soundscape"),
    wf("music"),
    wf("plate"),
    wf("edit"),
    wf("edit_mode"),
    wf("guide_video"),
    wf("plate_video"),
    wf("source_video"),
    wf("video"),
    wf("references"),
    wf("images"),
    wf("image_references"),
    wf("videos"),
    wf("video_references"),
    wf("audios"),
    wf("audio_references"),
    wf("first_frame"),
    wf("last_frame"),
    wf("continuation"),
    wf("av_context"),
    wf("pickup"),
    wf("retake"),
    wf("start_s"),
    wf("start"),
    wf("end_s"),
    wf("end"),
    wf("suffix_av_context"),
    wf("suffix"),
    wf("aspect_ratio"),
    wf("width"),
    wf("height"),
    wf("num_frames"),
    wf("frames"),
    wf("duration_s"),
    wf("duration"),
    wf("turbo"),
    wf("quality"),
    wf("steps"),
    wf("num_inference_steps"),
    wf("seed"),
    wf("export_av_context"),
    wf("carry_frames"),
    wf("carried_frames"),
    wf("carry_audio"),
    wf("steppe_upscale"),
    wf("steppe"),
    wf("profile"),
    wf("attention_backend"),
    wf("attention_kernel"),
    wf("guidance_scale"),
    wf("negative_prompt"),
];

pub const MINIMAX_H3_FL2VA_SEGMENT_WIRE_FIELDS: &[InputFieldSpec] = &[
    wf("prompt"),
    wf("seed"),
    wf("duration_s"),
    wf("steps"),
    wf("turbo"),
    wf("quality"),
    wf("first_frame"),
    wf("last_frame"),
    wf("canvas"),
    wf("next_context_frames"),
    wf("next_context_audio"),
    wf("latents"),
    wf("profile"),
    wf("attention_backend"),
    wf("attention_kernel"),
];

pub const MINIMAX_H3_REF2VA_SEGMENT_WIRE_FIELDS: &[InputFieldSpec] = &[
    wf("prompt"),
    wf("seed"),
    wf("duration_s"),
    wf("steps"),
    wf("turbo"),
    wf("frames"),
    wf("videos"),
    wf("canvas"),
    wf("context_frames"),
    wf("context_audio"),
    wf("next_context_frames"),
    wf("next_context_audio"),
    wf("previous_provenance"),
    wf("context"),
    wf("held"),
    wf("new_frames"),
    wf("suffix"),
    wf("suffix_frames"),
    wf("suffix_audio"),
    wf("tail"),
    wf("lead"),
    wf("closes"),
    wf("first_frame"),
    wf("last_frame"),
    wf("picture_edges"),
    wf("characters"),
    wf("latents"),
    wf("earlier_latents"),
    wf("earlier_videos"),
    wf("quality"),
    wf("assets"),
    wf("profile"),
    wf("attention_backend"),
    wf("attention_kernel"),
];

pub const MINIMAX_H3_UPSCALE_WIRE_FIELDS: &[InputFieldSpec] = &[
    wf("video"),
    wf("source_video"),
    wf("input_video"),
    wf("latents"),
    wf("input_latents"),
    wf("prompt"),
    wf("instructions"),
    wf("to"),
    wf("resolution"),
    wf("strength"),
    wf("quality"),
    wf("preset"),
    wf("seed"),
    wf("profile"),
    wf("attention_backend"),
    wf("attention_kernel"),
];

pub const MINIMAX_H3_ORBIT_WIRE_FIELDS: &[InputFieldSpec] = &[
    wf("instructions"),
    wf("prompt"),
    wf("subject"),
    wf("image"),
    wf("first_frame"),
    wf("reference"),
    wf("subject_mention"),
    wf("subject_name"),
    wf("loop_mode"),
    wf("aspect_ratio"),
    wf("width"),
    wf("height"),
    wf("seed"),
    wf("turbo"),
    wf("orbit"),
    wf("mode"),
];

/// Return the accepted wire fields for any MiniMax-H3 (or Orbit) entrypoint.
pub fn wire_fields_for_h3_entrypoint(entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
    match entrypoint.trim().to_ascii_lowercase().as_str() {
        "" | "generate" | "generate_turbo" | "edit" | "retake" => {
            Some(MINIMAX_H3_COMMON_WIRE_FIELDS)
        }
        "upscale" | "regenerate" | "regenerate_2k" | "regenerate_shot" => {
            Some(MINIMAX_H3_UPSCALE_WIRE_FIELDS)
        }
        "orbit" | "orb360" | "turntable" | "turn" => Some(MINIMAX_H3_ORBIT_WIRE_FIELDS),
        "fl2va_segment" => Some(MINIMAX_H3_FL2VA_SEGMENT_WIRE_FIELDS),
        "ref2va_segment" => Some(MINIMAX_H3_REF2VA_SEGMENT_WIRE_FIELDS),
        _ => None,
    }
}
