//! End-to-end MiniMax-H3 video+audio generation handler (`xs-238` Track E).
//!
//! Orchestrates the complete zero-Python MiniMax-H3 pipeline inside `cozy-runtime`:
//! 1. Request validation (`validate_reference_policy`, 32px canvas resolution, exact-case plate
//!    trigger injection, retake/continuation clock planning).
//! 2. Reference media decoding (`Mp4Reader` for videos/audio/plates + RGB/PPM/FFmpeg image
//!    decoding) and condition encoding (`H3VaeEncoder::encode_condition` with `seed = 42` + FP16
//!    round-trip; `H3AudioVae::encode_stereo` strict FP32 `.mode()`).
//! 3. Qwen3-VL `l_out-49` multimodal hidden-state extraction via `cozy-llama` IPC (`llm_client`)
//!    using `build_ref2va_qwen_presentation` (strictly excluding plate `guide_video` since
//!    `qwen_sees_plate == false`) or precomputed `.safetensors` override.
//! 4. `Ref2VaPackedPlan` assembly (`pack_ref2va_noised_latents` exact 5-stage RNG order,
//!    `guide_rows` + `unprotect_guide`, `anchor_rows`, `AVContext` v3 `align_context_rows` +
//!    `unprotect_carried`, and `ClipRows::thin` / mid-loop `release`).
//! 5. Adapter stacking (`Pdd8TurboOverlay` + `PlateMode` LoRA + user LoRAs via `H3AdapterStack`).
//! 6. `MinimaxH3Pipeline::denoise_ref2va` (4-slot deduplicated timesteps, hard-locked condition
//!    rows, `StepGraph`, optional Ulysses SP `ProcessGroup`, live progress + cooperative cancel).
//! 7. Streaming video decode (`H3ViTDecoder::decode_video_streaming_rgb8`) + 32 kHz stereo audio
//!    decode (`H3AudioVae::decode_stereo`) -> playable BT.709 H.264+AAC MP4 via `Mp4StreamWriter`
//!    (or `splice_retake_mp4` for `retake`), plus `AVContext` v3 `.safetensors` sidecar export!

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use minimax_h3::audio_vae::{H3AudioVae, H3AudioVaeConfig};
use minimax_h3::continuation::{
    AVContext, Carry, ContinuationPlan, RenderProvenance, RetakePlan, align_context_rows, carries,
    export_context, unprotect_carried,
};
use minimax_h3::mux::splice_retake_mp4;
use strassen_media::image::RgbImage;
use strassen_media::mux::{
    Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available, try_decode_wav_stereo_f32,
};
use minimax_h3::pdd::{AdalnPrunedHostTables, AdalnTableLayout, Pdd8TurboOverlay, PddOutputHeads};
use minimax_h3::plates::{
    H3AdapterKind, H3AdapterStack, PlateMode, inject_plate_trigger, load_h3_adapter_safetensors,
};
use minimax_h3::ref2va::{
    AnchorLatentInput, ClipRows, DeterministicNormalRng, GaussianRng, GuideLatentInput,
    H3_QWEN_TEMPORAL_PATCH_SIZE, H3_QWEN_VIDEO_SAMPLE_FPS, Ref2VaPackedPlan, RefKind,
    RefLayoutEntry, VisualConditionLatent, clip_latent_frames, clip_size,
    pack_ref2va_noised_latents, validate_reference_policy, within_ratio,
};
use minimax_h3::regenerate::{
    H3_REGENERATE_STARTS, H3_VIDEO_LATENT_MEAN, H3_VIDEO_LATENT_STD, LatentResizer3D,
    Regenerate2kPlan, RegeneratePreset, RegenerateResolution, blend_temporal_windows,
    interpolate_trilinear_f32,
};
#[cfg(feature = "cuda")]
use minimax_h3::regenerate::LatentResizer3DConfig;
use minimax_h3::runner::MinimaxH3Pipeline;
#[cfg(feature = "cuda")]
use minimax_h3::runner::MinimaxH3Weights;
use minimax_h3::story::{
    self as h3_story, SegmentCallOptions, StoryReference, StoryReferenceKind,
};
use minimax_h3::video_vae::decoder::{
    H3ViTDecoder, Rgb8FrameChunk, estimate_h3_video_decode_working_set_bytes,
    select_h3_video_decode_tiling,
};
#[cfg(feature = "cuda")]
use minimax_h3::video_vae::decoder::H3ViTDecoderConfig;
use minimax_h3::video_vae::encoder::H3VaeEncoder;
#[cfg(feature = "cuda")]
use minimax_h3::video_vae::encoder::H3VaeEncoderConfig;
use minimax_h3::video_vae::tiling::{
    CONDITION_POSTERIOR_SEED, H3SpatialDecodePlan, LatentStats, normalize_rgb8_frames_to_ncthw,
};
use minimax_h3::{
    H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT,
    H3_DEFAULT_WIDTH, H3_FPS, H3_VAE_SPATIAL_COMPRESSION, H3DualSchedule, KeyframeAnchor,
    MinimaxH3Config, MinimaxH3Variant, align_num_frames, audio_latent_num_frames,
    frames_for_duration, patchify_video_latents, resolve_canvas_size, unpatchify_video_latents,
    video_latent_num_frames,
};
use serde_json::{Value, json};
use steppe_h3_video::{
    SpatialTilingConfig as SteppeSpatialTilingConfig, SteppeH3VideoPipeline, SteppeMode,
    SteppeUpscaleMode, SteppeUpscaleOptions, TemporalTilingConfig as SteppeTemporalTilingConfig,
};
#[cfg(feature = "cuda")]
use steppe_h3_video::{
    SteppeH3VideoConfig, SteppeH3VideoTransformer, looks_like_steppe_h3_video_component,
};
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, ModelWorkload, QuantPolicy,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
#[cfg(feature = "cuda")]
use strassen::engine::ProcessGroup;
use strassen::{QuantLane, SmArch};
use strassen::model::RunCallbacks;
use crate::dispatch::ModelFamily;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::{Error, Result};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_video_face_identity_post_pass_flat_rgb,
};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRefMedia, LlmRgbImage,
    LlmVideoClip, Qwen3VlMode, SharedLlmClientCache, decode_base64, resolve_hidden_states_cached,
};
use crate::server::{send_progress_frame, send_stage_frame};
#[cfg(feature = "cuda")]
use crate::ulysses_runtime::{FollowerDitRunner, UlyssesRuntime};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey, local_file_fingerprint};
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

/// Default video duration in seconds when omitted from the request payload.
pub const H3_DEFAULT_DURATION_S: u32 = 5;
/// Default full denoising steps for MiniMax-H3 (Owner decision 2026-12-13: matches
/// `packages/minimax-h3/minimax_h3/official.py:415-419`).
pub const H3_DEFAULT_FULL_STEPS: usize = 30;
/// Default PDD-8 Turbo denoising steps for MiniMax-H3.
pub const H3_DEFAULT_TURBO_STEPS: usize = 8;

/// Input media source accepted in MiniMax-H3 requests (local path / Engine asset input, or
/// inline decoded buffers for deterministic tests).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    Path(PathBuf),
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
    /// Resolve any asset reference key stored as a `MediaSource::Path` against Engine's
    /// `Invoke.inputs` map (where `PrepareRequest` had an empty map and `Invoke` supplies the
    /// materialized local file paths).
    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Self::Path(path) = self {
            *path = crate::media_io::resolve_media_input_path(path, Some(inputs_map), None);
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
    pub continuation: Option<ContinuationRequest>,
    pub retake: Option<RetakeRequest>,
    pub turbo: bool,
    pub pdd8_overlay_path: Option<PathBuf>,
    pub duration_s: u32,
    pub num_frames: u32,
    pub width: u32,
    pub height: u32,
    pub aspect_ratio: Option<String>,
    pub steps: usize,
    pub seed: u64,
    pub loras: Vec<H3LoraRequest>,
    pub export_av_context: bool,
    pub successor_carry_frames: u32,
    pub successor_carry_audio: bool,
    pub precomputed_hidden_states: Option<PathBuf>,
    /// Optional Steppe-H3-Video latent 2× spatial / 2× temporal upscaling applied directly to
    /// normalized `[1, 24, T, H, W]` video latents right before `H3ViTDecoder`.
    pub steppe_upscale: Option<SteppeUpscaleOptions>,
    /// Quality-to-speed inference profile (`exact | quality | fast [default] | aggressive`).
    /// Owner decision (2026-12-11): defaults to `Fast` (4+4 Sol on Turbo, 10+20 on Regular).
    pub profile: InferenceProfile,
    /// Optional explicit attention backend override (validated against GPU arch; retired keys fail loudly).
    pub attention_backend: Option<AttentionBackend>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
    /// Non-fatal prompt/reference normalization warnings emitted during request parsing
    /// (e.g. duplicate reference names, dropped references, or rewritten summary task tags).
    pub warnings: Vec<String>,
}

impl MinimaxH3Request {
    /// Parse and validate a Cozy `minimax-h3` JSON payload + optional Engine `invoke.inputs` map.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("minimax-h3 request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        let mut prompt = extracted_prompt.text;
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
                                inputs_map,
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
                                inputs_map,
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

        if let Some(p_val) = obj.get("prompt").filter(|v| !v.is_null()) {
            collect_prompt_refs(p_val, "prompt")?;
        } else if let Some(i_val) = obj.get("instructions").filter(|v| !v.is_null()) {
            collect_prompt_refs(i_val, "instructions")?;
        }

        let soundscape_txt = match obj.get("soundscape") {
            Some(v) if !v.is_null() => extract_text_field(v),
            _ => String::new(),
        };
        let music_txt = match obj.get("music") {
            Some(v) if !v.is_null() => extract_text_field(v),
            _ => String::new(),
        };

        // Official `minimax-h3.json` `generate` schema passes `summary`, `beats: [{duration,
        // description}]`, `soundscape`, and `music` instead of flat `prompt` / `duration_s`.
        if prompt.trim().is_empty()
            && (obj.get("beats").is_some()
                || obj.get("summary").is_some()
                || obj.get("soundscape").is_some()
                || obj.get("music").is_some())
        {
            used_beats_schema = true;
            let summary_txt = match obj.get("summary") {
                Some(v) if !v.is_null() => {
                    collect_prompt_refs(v, "summary")?;
                    extract_text_field(v)
                }
                _ => String::new(),
            };

            let mut beat_lines: Vec<String> = Vec::new();
            let mut total_dur_s: u32 = 0;
            let mut raw_single_beat: Option<String> = None;
            if let Some(beats) = obj.get("beats").and_then(Value::as_array) {
                for (bidx, beat) in beats.iter().enumerate() {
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
                        collect_prompt_refs(desc, &format!("beats.{bidx}.description"))?;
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
                                beat_lines.push(format!("{prefix}At {mins:02}:{secs:02}.000, {txt}"));
                            } else {
                                beat_lines.push(format!("{prefix}{txt}"));
                            }
                        }
                    }
                    total_dur_s = total_dur_s.saturating_add(dur_s);
                }
            }
            if total_dur_s > 0 {
                beats_duration_s = Some(total_dur_s.clamp(1, 60));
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
        // Collect `soundscape` and `music` refs AFTER `prompt`/`summary`/`beats` so primary visual
        // references in `summary`/`beats` always claim `<Picture 1>`, `<Picture 2>`, ... first.
        if let Some(v) = obj.get("soundscape").filter(|v| !v.is_null()) {
            collect_prompt_refs(v, "soundscape")?;
        }
        if let Some(v) = obj.get("music").filter(|v| !v.is_null()) {
            collect_prompt_refs(v, "music")?;
        }
        drop(collect_prompt_refs);

        // Plate / video-edit mode (`character_swap | head_swap | style_transfer | vfx_edit | motion_transfer`).
        // Supports BOTH the official `minimax-h3.json` `edit` schema (`edit`: mode string defaulting
        // to `vfx_edit` on `entrypoint == "edit"`, `plate`: guide video asset) AND backwards-compatible
        // legacy payloads (`plate` / `edit_mode`: mode string + `guide_video` / `plate_video` / `source_video`).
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
                Value::String(s) => {
                    Some(PlateMode::parse(s).map_err(|e| format!("invalid edit/edit_mode: {e}"))?)
                }
                _ => return Err("`edit`/`edit_mode` must be a string".into()),
            };
            let guide = match explicit_guide_raw.or(plate_raw) {
                Some(v) => Some(parse_media_source(v, MediaKindHint::Video, inputs_map)?),
                None => inputs_map.get("plate").map(|p| MediaSource::Path(p.clone())),
            };
            (mode, guide)
        } else if let Some(p_val) = plate_raw {
            let legacy_mode = match p_val {
                Value::String(s) if s.trim().is_empty() => Some(None),
                Value::String(s)
                    if (!is_edit_entrypoint
                        || explicit_guide_raw.is_some()
                        || (!inputs_map.contains_key("plate") && !inputs_map.contains_key(s))) =>
                {
                    PlateMode::parse(s).ok().map(Some)
                }
                _ => None,
            };
            if let Some(mode) = legacy_mode {
                let guide = explicit_guide_raw
                    .map(|v| parse_media_source(v, MediaKindHint::Video, inputs_map))
                    .transpose()?;
                (mode, guide)
            } else if is_edit_entrypoint || p_val.is_object() {
                let guide = match explicit_guide_raw {
                    Some(v) => Some(parse_media_source(v, MediaKindHint::Video, inputs_map)?),
                    None => Some(parse_media_source(p_val, MediaKindHint::Video, inputs_map)?),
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
                .map(|v| parse_media_source(v, MediaKindHint::Video, inputs_map))
                .transpose()?
                .or_else(|| {
                    if is_edit_entrypoint {
                        inputs_map.get("plate").map(|p| MediaSource::Path(p.clone()))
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

        // Ordered references: embedded `prompt`/`summary`/`beats`/`soundscape`/`music` refs,
        // plus either unified `references` array or flat `images`/`videos`/`audios`.
        let mut parsed_refs = embedded_ref_entries;
        if let Some(refs_val) = obj.get("references").filter(|v| !v.is_null()) {
            let arr = refs_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            for item in arr {
                let rmap = item
                    .as_object()
                    .ok_or_else(|| "each entry in `references` must be a JSON object".to_owned())?;
                parsed_refs.push(parse_story_reference_entry(
                    item,
                    rmap,
                    None,
                    None,
                    inputs_map,
                    &mut anon_counts,
                )?);
            }
        } else {
            for key in ["images", "image_references"] {
                if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| format!("`{key}` must be a JSON array"))?;
                    for item in arr {
                        let source = parse_media_source(item, MediaKindHint::Image, inputs_map)?;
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
                    for item in arr {
                        let has_audio = item
                            .get("use_audio")
                            .or_else(|| item.get("has_audio"))
                            .and_then(Value::as_bool);
                        let source = parse_media_source(item, MediaKindHint::Video, inputs_map)?;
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
                    for item in arr {
                        let source = parse_media_source(item, MediaKindHint::Audio, inputs_map)?;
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
            .map(|v| parse_media_source(v, MediaKindHint::Image, inputs_map))
            .transpose()?;
        let last_frame = obj
            .get("last_frame")
            .filter(|v| !v.is_null())
            .map(|v| parse_media_source(v, MediaKindHint::Image, inputs_map))
            .transpose()?;

        // Continuation (`AVContext` v3).
        let continuation = obj
            .get("continuation")
            .or_else(|| obj.get("av_context"))
            .filter(|v| !v.is_null())
            .map(|v| parse_continuation_request(v, inputs_map))
            .transpose()?;

        // Wire any `kind: "anchor_video" | "plate"` entry from `references[]` into `guide_video`
        // (refusing duplicate plates loudly so an anchor video is never silently dropped).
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

        // Synthesize canonical prompt & ordered references via `minimax_h3::story`
        // (`cozy-creator#4408` Phase 1, Owner decision 2026-12-13).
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
                    && parsed_refs[idx].always_include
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
                continues: continuation.is_some(),
            };
            let call = h3_story::segment_call(&story_base_text, &story_refs, &opts);
            warnings.extend(call.warnings);

            let mut final_refs = Vec::with_capacity(call.references.len());
            for sref in &call.references {
                // `AnchorVideo` travels via `req.guide_video` (`guide_rows`), NEVER in
                // `req.references` or Qwen3-VL (`qwen_sees_plate == false`).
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
            let is_fl2va = final_refs.is_empty() && !is_plate_edit && continuation.is_none();
            let enc = h3_story::encoder_prompt(is_fl2va, &call.prompt);
            (final_refs, enc)
        } else {
            let is_fl2va = continuation.is_none();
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

        // Retake (`[start_s, end_s]`, nested object, or top-level `video` + `start_s` + `end_s`
        // matching `minimax-h3.json` `retake` entrypoint).
        let retake = if let Some(retake_val) = obj.get("retake").filter(|v| !v.is_null()) {
            Some(parse_retake_request(retake_val, guide_video.as_ref(), inputs_map)?)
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
                .map(|v| parse_media_source(v, MediaKindHint::Video, inputs_map))
                .transpose()?
                .or_else(|| guide_video.clone())
                .or_else(|| {
                    inputs_map
                        .get("video.file")
                        .or_else(|| inputs_map.get("video"))
                        .map(|p| MediaSource::Path(p.clone()))
                });
            let suffix_context = obj
                .get("suffix_av_context")
                .or_else(|| obj.get("suffix"))
                .filter(|v| !v.is_null())
                .map(|v| parse_media_source(v, MediaKindHint::Binary, inputs_map))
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

        // Canvas resolution: default 1344x768 (16:9 on 32px grid).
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
        let width = match obj.get("width") {
            None | Some(Value::Null) => default_w,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
        };
        let height = match obj.get("height") {
            None | Some(Value::Null) => default_h,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
        };
        if width < H3_CANVAS_MULTIPLE
            || height < H3_CANVAS_MULTIPLE
            || width > 4096
            || height > 4096
            || !width.is_multiple_of(H3_CANVAS_MULTIPLE)
            || !height.is_multiple_of(H3_CANVAS_MULTIPLE)
        {
            return Err(format!(
                "MiniMax-H3 `width` ({width}) and `height` ({height}) must be multiples of {H3_CANVAS_MULTIPLE} within {H3_CANVAS_MULTIPLE}..=4096"
            ));
        }

        // Duration & aligned frame count (`17k + 5` grid).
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
            let dur = aligned.div_ceil(H3_FPS).max(1);
            (dur, aligned)
        } else {
            let dur = match obj.get("duration_s").or_else(|| obj.get("duration")) {
                None | Some(Value::Null) => beats_duration_s.unwrap_or(H3_DEFAULT_DURATION_S),
                Some(v) => {
                    let d = v
                        .as_u64()
                        .or_else(|| v.as_f64().filter(|f| *f > 0.0).map(|f| f.round() as u64))
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| "`duration_s` must be a positive number".to_owned())?;
                    if d == 0 || d > 60 {
                        return Err("`duration_s` must be in 1..=60".into());
                    }
                    d
                }
            };
            let aligned = frames_for_duration(dur).map_err(|e| e.to_string())?;
            (dur, aligned)
        };

        // Owner decision (2026-12-13): match `packages/minimax-h3/h3.py:2035` and `minimax-h3.json`:
        // `turbo` defaults to `true` when omitted or null, explicit `steps` switches to the full
        // model (`turbo = false`) unless the entrypoint explicitly forces turbo (`*turbo*`), and
        // non-turbo defaults to 30 steps (`H3_DEFAULT_FULL_STEPS`).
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

        let pdd8_overlay_path = obj
            .get("pdd8_overlay_path")
            .or_else(|| obj.get("turbo_lora_path"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let mut loras = Vec::new();
        if let Some(loras_val) = obj.get("loras").filter(|v| !v.is_null()) {
            let arr = loras_val
                .as_array()
                .ok_or_else(|| "`loras` must be an array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                loras.push(parse_lora_entry(item, idx, plate)?);
            }
        }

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

        let precomputed_hidden_states = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let steppe_upscale = obj
            .get("steppe_upscale")
            .or_else(|| obj.get("steppe"))
            .filter(|v| !v.is_null())
            .map(|v| parse_steppe_upscale_options(v, num_frames, seed))
            .transpose()?
            .flatten();

        // Owner decision (2026-12-11): `minimax-h3` defaults to `InferenceProfile::Fast`
        // (4+4 Hybrid Sol on Turbo, 10+20 on Regular); callers can opt into lossless 16-bit via
        // `profile = "quality"` / `"exact"`, or via the `"quality"` alias (`"full"` -> `Quality`,
        // `"standard"` -> `Fast`, `"draft"` -> `Aggressive`) when explicit `"profile"` is absent.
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
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention_with_default(
            obj,
            default_profile,
        )?;

        let face_identity = FaceIdentityMode::parse_field(obj)?;

        Ok(Self {
            prompt,
            effective_prompt,
            references,
            first_frame,
            last_frame,
            plate,
            guide_video,
            continuation,
            retake,
            turbo,
            pdd8_overlay_path,
            duration_s,
            num_frames,
            width,
            height,
            aspect_ratio,
            steps,
            seed,
            loras,
            export_av_context,
            successor_carry_frames,
            successor_carry_audio,
            precomputed_hidden_states,
            steppe_upscale,
            profile,
            attention_backend,
            face_identity,
            warnings,
        })
    }

    /// Resolve the effective MiniMax-H3 [`AttentionPolicy`] for `arch` from the declarative
    /// [`strassen::adapter::AttentionTable`] (`profile` + optional explicit `attention_backend`
    /// override).
    ///
    /// Defaults to [`InferenceProfile::Fast`] (`4+4` Hybrid Sol on Turbo, `10+20` on Regular;
    /// `SolInt8` on SM80–89/120–121, native Hopper `SolWgmma` on SM90, native Blackwell `SolFp8`
    /// on SM100/103). Callers can opt into 100% lossless dense via `profile = "quality"` or `"exact"`.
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

    /// Which Qwen3-VL prompt presentation mode this request uses.
    pub fn qwen3vl_mode(&self) -> Qwen3VlMode {
        if !self.references.is_empty()
            || self.plate.is_some()
            || (self.guide_video.is_some() && self.retake.is_none())
            || self.continuation.is_some()
        {
            Qwen3VlMode::Ref2va
        } else if self.first_frame.is_some() || self.last_frame.is_some() {
            Qwen3VlMode::Fl2va
        } else {
            Qwen3VlMode::T2va
        }
    }

    /// Whether this request routes to `transformer_ref` (`Ref2va`) vs `transformer` (`Fl2va`).
    pub fn target_trunk(&self) -> MinimaxH3Variant {
        if !self.references.is_empty()
            || self.plate.is_some()
            || self.guide_video.is_some()
            || self.continuation.is_some()
            || self.retake.is_some()
        {
            MinimaxH3Variant::Ref2va
        } else {
            MinimaxH3Variant::Fl2va
        }
    }

    /// Machine-readable feature summary attached to `PrepareRequest` reply.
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
        f.insert("qwen3vl_mode".into(), json!(self.qwen3vl_mode().as_str()));
        f.insert("trunk".into(), json!(self.target_trunk().component_name()));
        f.insert("num_references".into(), json!(self.references.len()));
        f.insert("has_first_frame".into(), json!(self.first_frame.is_some()));
        f.insert("has_last_frame".into(), json!(self.last_frame.is_some()));
        f.insert("has_guide_video".into(), json!(self.guide_video.is_some()));
        f.insert("has_continuation".into(), json!(self.continuation.is_some()));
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

    /// Resolve all media/context/adapter asset keys in this request against Engine's
    /// `Invoke.inputs` path map (and active TensorFS store root for `sha256:<64-hex>` refs).
    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for r in &mut self.references {
            r.source.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.first_frame {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.last_frame {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.guide_video {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut cont) = self.continuation {
            cont.source.resolve_inputs(inputs_map);
        }
        if let Some(ref mut retake) = self.retake {
            if let Some(ref mut src) = retake.source_video {
                src.resolve_inputs(inputs_map);
            }
            if let Some(ref mut suf) = retake.suffix_context {
                suf.resolve_inputs(inputs_map);
            }
        }
        if let Some(ref mut path) = self.pdd8_overlay_path
            && let Some(key) = path.to_str()
            && let Some(resolved) = inputs_map.get(key)
        {
            *path = resolved.clone();
        }
        for lora in &mut self.loras {
            if let Some(ref mut path) = lora.path
                && let Some(key) = path.to_str()
                && let Some(resolved) = inputs_map.get(key)
            {
                *path = resolved.clone();
            } else if lora.path.is_none()
                && let Some(ref r) = lora.model_ref
                && let Some(resolved) = inputs_map.get(r)
            {
                lora.path = Some(resolved.clone());
            }
        }
    }
}

/// Output produced by [`execute_minimax_h3_with_components`] / [`run_minimax_h3_synthetic_pipeline`].
#[derive(Debug, Clone)]
pub struct MinimaxH3Output {
    /// Playable BT.709 H.264+AAC MP4 bytes (empty if `cancelled == true`).
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub duration_s: f64,
    /// Optional exported `AVContext` v3 `.safetensors` bytes for zero-roundtrip continuations.
    pub av_context_safetensors: Option<Vec<u8>>,
    pub av_context_provenance: Option<String>,
    pub effective_prompt: String,
    pub plate_mode: Option<PlateMode>,
    /// Bound TensorFS plate adapter present in the actual denoising stack.
    pub plate_adapter: Option<Value>,
    pub turbo: bool,
    pub steps: usize,
    pub seed: u64,
    pub adapter_names: Vec<String>,
    pub peak_vram_bytes: u64,
    pub cancelled: bool,
    pub used_ffmpeg_mux: bool,
    /// Non-fatal operational warnings (e.g. `minimax-h3/upscale` already-at-target or strength snap).
    pub warnings: Vec<String>,
    /// Present for `minimax-h3/upscale` (Open-H3-Regenerate-2K) outputs.
    pub upscale_resolution: Option<RegenerateResolution>,
    /// Effective Regenerate-2K start noise strength when upscaling.
    pub upscale_strength: Option<f64>,
}

/// Optional companion checkpoints discovered during `Command::Load` for MiniMax-H3.
#[derive(Clone, Default)]
pub struct MinimaxH3Checkpoints {
    pub primary: Option<Arc<Checkpoint>>,
    /// Selected edit-mode Weights parameter from this invoke only.
    pub plate_lora: Option<Arc<Checkpoint>>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub pdd8_overlay_bytes: Option<Vec<u8>>,
    pub pdd8_checkpoint: Option<Arc<Checkpoint>>,
    /// Open-H3-Regenerate-2K refine overlay (`fl2va_regenerate` component).
    pub regenerate_lora: Option<Arc<Checkpoint>>,
    /// 345M `LatentResizer3D` spatial latent upscaler (`upscaler` / `latent_upsampler` component).
    pub latent_upscaler: Option<Arc<Checkpoint>>,
}

/// Live progress + cooperative cancellation adapter implementing `strassen::model::RunCallbacks`.
struct IpcStepCallbacks<'a, W: Write> {
    request_id: String,
    cancel_flag: Arc<AtomicBool>,
    writer: &'a mut W,
    last_step_instant: Instant,
    io_error: Option<std::io::Error>,
}

impl<'a, W: Write> IpcStepCallbacks<'a, W> {
    fn new(request_id: &str, cancel_flag: Arc<AtomicBool>, writer: &'a mut W) -> Self {
        Self {
            request_id: request_id.to_owned(),
            cancel_flag,
            writer,
            last_step_instant: Instant::now(),
            io_error: None,
        }
    }

    fn take_io_error(&mut self) -> Option<std::io::Error> {
        self.io_error.take()
    }
}

// `IpcStepCallbacks` is only ever called synchronously on the current thread inside
// `denoise_ref2va`, while `RunCallbacks` requires `Send`. We wrap the writer callback cleanly
// via an `FnMut` closure or only implement `RunCallbacks` when `W: Send`.
impl<W: Write + Send> RunCallbacks for IpcStepCallbacks<'_, W> {
    fn on_progress(&mut self, step: usize, total_steps: usize, _sigma: f64) {
        let now = Instant::now();
        let step_ms = now.duration_since(self.last_step_instant).as_secs_f64() * 1000.0;
        self.last_step_instant = now;
        if self.io_error.is_none()
            && !self.cancel_flag.load(Ordering::Acquire)
            && let Err(e) = send_progress_frame(
                self.writer,
                &self.request_id,
                "denoising",
                (step + 1) as u64,
                total_steps.max(1) as u64,
                step_ms,
                (step + 1) as u64,
            )
        {
            self.io_error = Some(e);
            self.cancel_flag.store(true, Ordering::Release);
        }
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }
}

/// Validated, ready-to-apply MiniMax-H3 adapter bundle (`LoraSet` + optional PDD-8 Turbo
/// collapsed FP32 output heads + optional `AdalnTableLayout` + optional `AdalnPrunedHostTables` +
/// optional `sha256:<hex>` manifest of the loaded PDD-8 overlay bytes + list of applied names).
pub struct BuiltH3Adapters {
    pub stack: H3AdapterStack,
    pub lora_set: Option<Arc<LoraSet>>,
    pub pdd8_heads: Option<Arc<PddOutputHeads>>,
    pub adaln_layout: Option<AdalnTableLayout>,
    pub adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub pdd8_manifest_sha256: Option<String>,
    pub applied_names: Vec<String>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn resolve_effective_trunk(
    primary_ck: &Checkpoint,
    requested: MinimaxH3Variant,
) -> (&'static str, MinimaxH3Variant) {
    let req_name = requested.component_name();
    if primary_ck.header().component(req_name).is_some() {
        (req_name, requested)
    } else if primary_ck.header().component("transformer_ref").is_some() {
        ("transformer_ref", MinimaxH3Variant::Ref2va)
    } else {
        ("transformer", MinimaxH3Variant::Fl2va)
    }
}

fn pdd8_component_name(trunk: MinimaxH3Variant) -> &'static str {
    match trunk {
        MinimaxH3Variant::Ref2va => "ref2va_turbo",
        MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => "fl2va_turbo",
    }
}

fn strip_pdd8_trunk_prefix(key: &str) -> &str {
    key.strip_prefix("fl2va_turbo.")
        .or_else(|| key.strip_prefix("ref2va_turbo."))
        .unwrap_or(key)
}

fn is_pdd8_overlay_tensor_key(key: &str) -> bool {
    let stripped = strip_pdd8_trunk_prefix(key);
    matches!(
        stripped,
        "proj_out.weight"
            | "proj_out.bias"
            | "audio_proj_out.weight"
            | "audio_proj_out.bias"
            | "adaln_t_table"
            | "norm_out.table"
    ) || stripped.ends_with(".adaln_t_table")
        || stripped.ends_with(".adaln_proj.table")
        || minimax_h3::plates::parse_h3_adapter_key(stripped).is_some()
}

fn safetensors_has_key(bytes: &[u8], target: &str) -> bool {
    if bytes.len() < 8 {
        return false;
    }
    let Ok(hdr_len) = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap())) else {
        return false;
    };
    let Some(data_start) = 8usize.checked_add(hdr_len) else {
        return false;
    };
    if bytes.len() < data_start {
        return false;
    }
    let Ok(hdr) = serde_json::from_slice::<serde_json::Map<String, Value>>(&bytes[8..data_start])
    else {
        return false;
    };
    hdr.contains_key(target)
}

/// Parse `AdalnPrunedHostTables` from raw PDD-8 Turbo `.safetensors` bytes, supporting both
/// unprefixed (`norm_out.table` / `transformer_blocks.{i}.adaln_proj.table`) and dual-trunk
/// prefixed (`{fl2va_turbo|ref2va_turbo}.norm_out.table` / `...adaln_proj.table`) layouts.
fn parse_pdd8_adaln_tables_from_safetensors(
    bytes: &[u8],
    trunk: MinimaxH3Variant,
    layout: AdalnTableLayout,
    cfg: &MinimaxH3Config,
) -> Result<Option<Arc<AdalnPrunedHostTables>>> {
    let comp_name = pdd8_component_name(trunk);
    if safetensors_has_key(bytes, "norm_out.table") {
        let tables = AdalnPrunedHostTables::from_safetensors_bytes(
            comp_name,
            bytes,
            layout,
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo AdaLN tables: {e}")))?;
        return Ok(Some(Arc::new(tables)));
    }

    let prefix = format!("{comp_name}.");
    let prefixed_norm = format!("{prefix}norm_out.table");
    if !safetensors_has_key(bytes, &prefixed_norm) {
        return Ok(None);
    }

    // Rewrite only the matching trunk's AdaLN table entries with `{comp_name}.` stripped so
    // `AdalnPrunedHostTables::from_safetensors_bytes` validates exact shapes cleanly.
    let hdr_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))
        .map_err(|_| Error::Config("PDD-8 Turbo safetensors header length overflows usize".into()))?;
    let data_start = 8usize
        .checked_add(hdr_len)
        .ok_or_else(|| Error::Config("PDD-8 Turbo safetensors header offset overflow".into()))?;
    let hdr: serde_json::Map<String, Value> = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo safetensors header: {e}")))?;
    let data = &bytes[data_start..];

    let mut out_hdr = BTreeMap::<String, Value>::new();
    let mut payload = Vec::new();
    let mut cursor = 0usize;

    for (key, meta) in &hdr {
        let Some(stripped) = key.strip_prefix(&prefix) else {
            continue;
        };
        if stripped != "norm_out.table" && !stripped.ends_with(".adaln_proj.table") {
            continue;
        }
        let offsets = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                Error::Config(format!("PDD-8 Turbo tensor {key:?} missing data_offsets"))
            })?;
        let src_start = offsets[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| Error::Config(format!("invalid start offset for {key:?}")))?;
        let src_end = offsets[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| Error::Config(format!("invalid end offset for {key:?}")))?;
        if src_start > src_end || src_end > data.len() {
            return Err(Error::Config(format!(
                "PDD-8 Turbo tensor {key:?} data_offsets [{src_start}, {src_end}) out of bounds ({} B)",
                data.len()
            )));
        }
        let raw = &data[src_start..src_end];
        let dst_start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Config("PDD-8 Turbo AdaLN table payload overflow".into()))?;
        let mut entry = meta.clone();
        if let Some(obj) = entry.as_object_mut() {
            obj.insert("data_offsets".into(), json!([dst_start, cursor]));
        }
        out_hdr.insert(stripped.to_owned(), entry);
        payload.extend_from_slice(raw);
    }

    let out_hdr_bytes = serde_json::to_vec(&out_hdr)?;
    let mut st_bytes = Vec::with_capacity(8 + out_hdr_bytes.len() + payload.len());
    st_bytes.extend_from_slice(&(out_hdr_bytes.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&out_hdr_bytes);
    st_bytes.extend_from_slice(&payload);

    let tables = AdalnPrunedHostTables::from_safetensors_bytes(
        comp_name,
        &st_bytes,
        layout,
        cfg.num_layers,
        cfg.hidden_size as usize,
    )
    .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo AdaLN tables: {e}")))?;
    Ok(Some(Arc::new(tables)))
}

fn json_has_adaln_layout_keys(val: &Value) -> bool {
    val.get("final_normalization").is_some()
        || val.get("adaln_tables").is_some()
        || val.get("table_keys").is_some()
        || val
            .get("cozy_h3")
            .and_then(|c| c.get("table_keys"))
            .is_some()
}

fn parse_pdd8_adaln_layout(
    checkpoint: &Checkpoint,
    comp_name: &str,
) -> Result<Option<AdalnTableLayout>> {
    if let Ok(raw) = checkpoint.asset(comp_name, "timestep-plan.json") {
        let doc: Value = serde_json::from_slice(&raw).map_err(|e| {
            Error::Config(format!("invalid {comp_name}/timestep-plan.json JSON: {e}"))
        })?;
        if json_has_adaln_layout_keys(&doc) {
            let layout = AdalnTableLayout::from_config_json(&doc).map_err(|e| {
                Error::Config(format!("invalid {comp_name}/timestep-plan.json layout: {e}"))
            })?;
            return Ok(Some(layout));
        }
    }
    if let Ok(comp) = checkpoint.component(comp_name)
        && let Ok(cfg_val) =
            serde_json::from_slice::<Value>(&tensorfs::format::config_json(&comp.config))
        && json_has_adaln_layout_keys(&cfg_val)
    {
        let layout = AdalnTableLayout::from_config_json(&cfg_val).map_err(|e| {
            Error::Config(format!("invalid {comp_name} config AdaLN layout: {e}"))
        })?;
        return Ok(Some(layout));
    }
    Ok(None)
}

/// Extract a PDD-8 Turbo trunk component (`"ref2va_turbo"` or `"fl2va_turbo"`) from a TensorFS
/// `Checkpoint` into an in-memory `.safetensors` buffer + optional `AdalnTableLayout` parsed from
/// `"timestep-plan.json"` or component config.
fn extract_pdd8_component_safetensors(
    checkpoint: &Checkpoint,
    trunk: MinimaxH3Variant,
) -> Result<(Vec<u8>, Option<AdalnTableLayout>)> {
    let comp_name = pdd8_component_name(trunk);
    let comp = checkpoint.component(comp_name).map_err(|_| {
        let avail: Vec<&str> = checkpoint
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        Error::Weights(format!(
            "PDD-8 Turbo checkpoint is missing required `{comp_name}` component (available: {avail:?})"
        ))
    })?;

    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?;

    let mut header = BTreeMap::<String, Value>::new();
    let mut payload = Vec::new();
    let mut cursor = 0usize;

    for tensor in &comp.tensors {
        if !is_pdd8_overlay_tensor_key(&tensor.key) {
            continue;
        }
        let raw = checkpoint
            .read(comp_name, &tensor.key)
            .map_err(|e| Error::Weights(format!("read {comp_name}.{}: {e}", tensor.key)))?;
        let start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Weights("PDD-8 Turbo safetensors payload overflow".into()))?;
        header.insert(
            strip_pdd8_trunk_prefix(&tensor.key).to_owned(),
            json!({
                "dtype": tensor.dtype.name(),
                "shape": tensor.shape,
                "data_offsets": [start, cursor],
            }),
        );
        payload.extend_from_slice(&raw);
    }

    if header.is_empty() {
        return Err(Error::Weights(format!(
            "PDD-8 Turbo component `{comp_name}` contains no overlay LoRA or output head tensors"
        )));
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok((out, layout))
}

/// Load a [`Pdd8TurboOverlay`] for `trunk` directly from a companion TensorFS `Checkpoint`
/// (e.g. `alibaba-pai/minimax-h3-turbo-lora@1.0.2` with `"fl2va_turbo"` and `"ref2va_turbo"`
/// components and optional `"timestep-plan.json"` asset).
pub fn load_pdd8_overlay_from_checkpoint(
    checkpoint: &Checkpoint,
    trunk: MinimaxH3Variant,
    adaln_layout: Option<AdalnTableLayout>,
) -> Result<Pdd8TurboOverlay> {
    let (st_bytes, ck_layout) = extract_pdd8_component_safetensors(checkpoint, trunk)?;
    let layout = match adaln_layout.or(ck_layout) {
        Some(l) => l,
        None => {
            let sched = minimax_h3::pdd::Pdd8Schedule::canonical()
                .map_err(|e| Error::Config(e.to_string()))?;
            sched
                .default_table_layout(false, true)
                .map_err(|e| Error::Config(e.to_string()))?
        }
    };
    Pdd8TurboOverlay::from_safetensors_bytes(trunk, &st_bytes, layout, 1.0)
        .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo TensorFS checkpoint: {e}")))
}

/// Load baked `AdalnPrunedHostTables` directly from a base TensorFS transformer component
/// (e.g. `transformer_ref` or `transformer` in `minimaxai/minimax-h3@1.0.0-rc.8`) when
/// `norm_out.table` is present so non-turbo `AdaLN-Pruned` checkpoints receive full AdaLN
/// conditioning.
pub fn load_base_adaln_tables_from_checkpoint(
    checkpoint: &Checkpoint,
    comp_name: &str,
    cfg: &MinimaxH3Config,
) -> Result<Option<Arc<AdalnPrunedHostTables>>> {
    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    if !comp.tensors.iter().any(|t| t.key == "norm_out.table") {
        return Ok(None);
    }
    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?.ok_or_else(|| {
        Error::Config(format!(
            "AdaLN-pruned component `{comp_name}` has `norm_out.table` but is missing AdaLN table layout metadata (`timestep-plan.json` or component config)"
        ))
    })?;

    let mut header = BTreeMap::<String, Value>::new();
    let mut payload = Vec::new();
    let mut cursor = 0usize;
    for tensor in &comp.tensors {
        if tensor.key != "norm_out.table" && !tensor.key.ends_with(".adaln_proj.table") {
            continue;
        }
        let raw = checkpoint
            .read(comp_name, &tensor.key)
            .map_err(|e| Error::Weights(format!("read {comp_name}.{}: {e}", tensor.key)))?;
        let start = cursor;
        cursor = cursor
            .checked_add(raw.len())
            .ok_or_else(|| Error::Weights("base AdaLN safetensors payload overflow".into()))?;
        header.insert(
            tensor.key.clone(),
            json!({
                "dtype": tensor.dtype.name(),
                "shape": tensor.shape,
                "data_offsets": [start, cursor],
            }),
        );
        payload.extend_from_slice(&raw);
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&header_bytes);
    st_bytes.extend_from_slice(&payload);

    let tables = AdalnPrunedHostTables::from_safetensors_bytes(
        comp_name,
        &st_bytes,
        layout,
        cfg.num_layers,
        cfg.hidden_size as usize,
    )
    .map_err(|e| Error::Config(format!("invalid base AdaLN tables in `{comp_name}`: {e}")))?;
    Ok(Some(Arc::new(tables)))
}

fn default_h3_config_for_trunk(trunk: MinimaxH3Variant) -> MinimaxH3Config {
    match trunk {
        MinimaxH3Variant::Ref2va => MinimaxH3Config::ref2va(),
        MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => MinimaxH3Config::fl2va(),
    }
}

/// Assemble and validate an [`H3AdapterStack`] (`Pdd8TurboOverlay` + `PlateMode` LoRA + user LoRAs)
/// ready to apply onto `MinimaxH3Pipeline` via `set_loras` + `set_pdd8_heads` + `set_adaln_tables`.
///
/// Refuses loudly if:
/// - A requested adapter has no resolved file path (never silently skips or fakes `"adapters"`).
/// - An adapter contains LoKr factors or AdaLN curve deltas that cannot be applied via runtime
///   `LoraSet` yet (never silently drops them).
pub fn build_h3_adapter_stack(
    req: &MinimaxH3Request,
    pdd8_overlay_bytes: Option<&[u8]>,
    adaln_layout: Option<AdalnTableLayout>,
) -> Result<BuiltH3Adapters> {
    build_h3_adapter_stack_with_checkpoint(req, pdd8_overlay_bytes, None, adaln_layout)
}

/// Variant of [`build_h3_adapter_stack`] that also resolves PDD-8 Turbo (`fl2va_turbo` /
/// `ref2va_turbo`) directly from a companion TensorFS `Checkpoint` when `req.turbo == true` and
/// no explicit `pdd8_overlay_path` or `pdd8_overlay_bytes` override was supplied.
pub fn build_h3_adapter_stack_with_checkpoint(
    req: &MinimaxH3Request,
    pdd8_overlay_bytes: Option<&[u8]>,
    pdd8_checkpoint: Option<&Checkpoint>,
    adaln_layout: Option<AdalnTableLayout>,
) -> Result<BuiltH3Adapters> {
    build_h3_adapter_stack_for_trunk(
        req,
        req.target_trunk(),
        None,
        pdd8_overlay_bytes,
        pdd8_checkpoint,
        adaln_layout,
        None,
    )
}

/// The public edit slot stores a standalone PEFT adapter under `transformer`.
/// Its targets are layers of the active Ref2VA trunk (`transformer_ref`).
#[derive(Clone, Copy)]
struct BoundH3Plate<'a> {
    mode: PlateMode,
    checkpoint: &'a Checkpoint,
    primary: &'a Checkpoint,
}

impl BoundH3Plate<'_> {
    fn name(self) -> String {
        format!(
            "{}:sha256:{}",
            self.mode.as_str(),
            self.checkpoint.id().sha256
        )
    }

    fn push(self, stack: &mut H3AdapterStack) -> Result<()> {
        let adapter = crate::lora_slots::load_standalone_transformer_lora(
            self.checkpoint,
            "H3 edit",
            &self.name(),
            self.mode.default_strength(),
        )?;
        // A valid PEFT pair for the wrong model otherwise silently matches no linears.
        for target in adapter.target_modules() {
            let layer = adapter.get(target).ok_or_else(|| {
                Error::Weights(format!("invalid H3 edit adapter target {target:?}"))
            })?;
            let base = self
                .primary
                .tensor("transformer_ref", &format!("{target}.weight"))
                .map_err(|e| {
                    Error::Weights(format!(
                        "H3 edit adapter {} target {target:?} missing from transformer_ref: {e}",
                        self.mode.as_str()
                    ))
                })?;
            if base.shape != [layer.out_features as u64, layer.in_features as u64] {
                return Err(Error::Weights(format!(
                    "H3 edit adapter {} target {target:?} expects [{}, {}], got {:?}",
                    self.mode.as_str(),
                    layer.out_features,
                    layer.in_features,
                    base.shape
                )));
            }
        }
        stack.push_lora_adapter(H3AdapterKind::Plate(self.mode), adapter);
        Ok(())
    }

    #[cfg(any(feature = "cuda", test))]
    fn receipt(self, set: Option<&LoraSet>) -> Result<Value> {
        let name = self.name();
        let adapter = set
            .and_then(|set| set.adapters().iter().find(|a| a.name == name))
            .ok_or_else(|| {
                Error::Weights(format!("H3 edit adapter {name} absent from active stack"))
            })?;
        Ok(json!({
            "slot": self.mode.as_str(),
            "header": format!("sha256:{}", self.checkpoint.id().sha256),
            "strength": adapter.strength,
            "targets": adapter.len(),
        }))
    }
}

fn build_h3_adapter_stack_for_trunk(
    req: &MinimaxH3Request,
    trunk: MinimaxH3Variant,
    model_cfg: Option<&MinimaxH3Config>,
    pdd8_overlay_bytes: Option<&[u8]>,
    pdd8_checkpoint: Option<&Checkpoint>,
    adaln_layout: Option<AdalnTableLayout>,
    plate: Option<BoundH3Plate<'_>>,
) -> Result<BuiltH3Adapters> {
    let mut stack = H3AdapterStack::new();
    let mut applied_names = Vec::new();
    let mut pdd8_heads: Option<Arc<PddOutputHeads>> = None;
    let mut resolved_adaln_layout: Option<AdalnTableLayout> = None;
    let mut resolved_adaln_tables: Option<Arc<AdalnPrunedHostTables>> = None;
    let mut pdd8_manifest_sha256: Option<String> = None;

    if req.turbo {
        let owned_pdd8_bytes: Vec<u8>;
        let mut ck_layout: Option<AdalnTableLayout> = None;
        let raw_bytes: Option<&[u8]> = if let Some(ref path) = req.pdd8_overlay_path {
            owned_pdd8_bytes = fs::read(path).map_err(|e| {
                Error::Config(format!(
                    "failed to read PDD-8 Turbo overlay {}: {e}",
                    path.display()
                ))
            })?;
            Some(owned_pdd8_bytes.as_slice())
        } else if let Some(bytes) = pdd8_overlay_bytes {
            Some(bytes)
        } else if let Some(ck) = pdd8_checkpoint {
            let (st_bytes, layout) = extract_pdd8_component_safetensors(ck, trunk)?;
            owned_pdd8_bytes = st_bytes;
            ck_layout = layout;
            Some(owned_pdd8_bytes.as_slice())
        } else {
            None
        };

        if let Some(bytes) = raw_bytes {
            let layout = match adaln_layout.or(ck_layout) {
                Some(l) => l,
                None => {
                    let sched = minimax_h3::pdd::Pdd8Schedule::canonical()
                        .map_err(|e| Error::Config(e.to_string()))?;
                    sched
                        .default_table_layout(false, true)
                        .map_err(|e| Error::Config(e.to_string()))?
                }
            };
            let mut overlay = Pdd8TurboOverlay::from_safetensors_bytes(trunk, bytes, layout, 1.0)
                .map_err(|e| Error::Config(format!("invalid PDD-8 Turbo overlay: {e}")))?;

            let default_cfg = default_h3_config_for_trunk(trunk);
            let cfg = model_cfg.unwrap_or(&default_cfg);
            resolved_adaln_tables = parse_pdd8_adaln_tables_from_safetensors(
                bytes,
                trunk,
                overlay.adaln_layout.clone(),
                cfg,
            )?;

            let digest = hex_digest(bytes);
            applied_names.push(overlay.lora.name.clone());
            // Content-address `overlay.lora.name` so `Engine::lora_cache` never collides across
            // swapped PDD-8 overlays on the same warm base runner.
            overlay.lora.name = format!("{}:{digest}", overlay.lora.name);
            pdd8_heads = Some(Arc::new(overlay.heads.clone()));
            resolved_adaln_layout = Some(overlay.adaln_layout.clone());
            pdd8_manifest_sha256 = Some(format!("sha256:{digest}"));
            stack = overlay.compose_with_stack(&stack);
        }
    }

    if let Some(plate) = plate {
        if trunk != MinimaxH3Variant::Ref2va || req.plate != Some(plate.mode) {
            return Err(Error::Config(
                "H3 edit adapter requires the matching Ref2VA mode".into(),
            ));
        }
        if req
            .loras
            .iter()
            .any(|lora| matches!(lora.kind, H3AdapterKind::Plate(_)))
        {
            return Err(Error::Config(format!(
                "duplicate H3 edit adapter for {}: cannot combine bound TensorFS plate slot with explicit `loras` plate adapter",
                plate.mode.as_str()
            )));
        }
        plate.push(&mut stack)?;
        applied_names.push(plate.mode.as_str().to_owned());
    }

    for lora in &req.loras {
        let Some(ref path) = lora.path else {
            return Err(Error::Config(format!(
                "H3 adapter {:?} (ref={:?}) has no resolved local safetensors path; refusing to silently skip adapter",
                lora.name, lora.model_ref
            )));
        };
        let bytes = fs::read(path).map_err(|e| {
            Error::Config(format!(
                "failed to read H3 adapter {} ({}): {e}",
                lora.name,
                path.display()
            ))
        })?;
        let mut loaded = load_h3_adapter_safetensors(&lora.name, lora.kind, &bytes, lora.strength)
            .map_err(|e| Error::Config(format!("invalid H3 adapter {}: {e}", lora.name)))?;
        if !loaded.lokr_layers.is_empty() {
            return Err(Error::Unsupported(format!(
                "H3 adapter {:?} contains {} LyCORIS LoKr layers which require eager weight baking and cannot yet be applied via runtime LoraSet",
                loaded.name,
                loaded.lokr_layers.len()
            )));
        }
        if !loaded.adaln_curves.is_empty() {
            return Err(Error::Unsupported(format!(
                "H3 adapter {:?} contains {} AdaLN curve deltas which cannot yet be applied via runtime LoraSet",
                loaded.name,
                loaded.adaln_curves.len()
            )));
        }
        applied_names.push(loaded.name.clone());
        // Content-address the runtime `LoraAdapter.name` so `Engine::lora_cache` never collides
        // when a local LoRA file is swapped/modified under the same logical name, while reusing
        // cached `(A, B)` GPU tensors when only `strength` changes.
        let lora_sha = hex_digest(&bytes);
        loaded.adapter.name = format!("{}:{lora_sha}", loaded.name);
        stack.push(loaded);
    }

    let lora_set = (!stack.is_empty()).then(|| Arc::new(stack.to_lora_set()));
    Ok(BuiltH3Adapters {
        stack,
        lora_set,
        pdd8_heads,
        adaln_layout: resolved_adaln_layout,
        adaln_tables: resolved_adaln_tables,
        pdd8_manifest_sha256,
        applied_names,
    })
}

/// Initial scratch slab reservation (256 MiB) for strict-FP32 CUDA Audio VAE execution.
pub const H3_AUDIO_VAE_CUDA_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
/// Initial scratch slab reservation (64 MiB) for strict-FP32 CPU Audio VAE fallback.
pub const H3_AUDIO_VAE_CPU_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

/// Build the strict-FP32 [`StepCtx`] for `H3AudioVae`:
/// - When `engine.is_cuda()` (under `--features cuda`), binds to `engine` via
///   [`StepCtx::with_engine`] with a 256 MiB initial scratch slab so `H3AudioVae` weights and
///   ops execute natively on GPU (`strassen_audio_f32.cu`) in strict `DType::F32` (never BF16/FP16).
/// - When `!engine.is_cuda()`, falls back to a dedicated strict-FP32 CPU [`StepCtx::new`].
pub fn build_audio_vae_step_ctx(engine: &Arc<Engine>) -> Result<StepCtx> {
    #[cfg(feature = "cuda")]
    if engine.is_cuda() {
        return StepCtx::with_engine(Arc::clone(engine), H3_AUDIO_VAE_CUDA_SCRATCH_BYTES);
    }
    let _ = engine;
    Ok(StepCtx::new(H3_AUDIO_VAE_CPU_SCRATCH_BYTES))
}

/// Load `H3AudioVae` (strict `DType::F32` on `audio_ctx`'s CUDA or CPU engine) from a TensorFS
/// `Checkpoint`'s `"audio_vae"` component.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn load_audio_vae_from_checkpoint(
    checkpoint: &Checkpoint,
    audio_ctx: &StepCtx,
) -> Result<H3AudioVae> {
    let comp = checkpoint
        .component("audio_vae")
        .map_err(|e| Error::Weights(format!("missing `audio_vae` component: {e}")))?;
    let mut weights = BTreeMap::<String, Vec<f32>>::new();
    for tensor in &comp.tensors {
        let raw = checkpoint
            .read("audio_vae", &tensor.key)
            .map_err(|e| Error::Weights(format!("read audio_vae.{}: {e}", tensor.key)))?;
        let dtype_str = match &tensor.dtype {
            tensorfs::format::Dtype::F32 => "F32",
            tensorfs::format::Dtype::BF16 => "BF16",
            tensorfs::format::Dtype::F16 => "F16",
            other => {
                return Err(Error::Weights(format!(
                    "unsupported audio_vae tensor {} dtype {other:?} (expected F32/BF16/F16)",
                    tensor.key
                )));
            }
        };
        let vals = sdxl::png::convert_bytes_to_f32(dtype_str, &raw)
            .map_err(|e| Error::Weights(format!("decode audio_vae.{}: {e}", tensor.key)))?;
        weights.insert(tensor.key.clone(), vals);
    }
    H3AudioVae::from_f32_weights(H3AudioVaeConfig::canonical(), &weights, audio_ctx)
        .map_err(|e| Error::Config(format!("H3AudioVae::from_f32_weights failed: {e}")))
}

/// Decoded visual + optional audio buffers for one reference or guide/anchor input.
struct DecodedRefMedia {
    kind: RefKind,
    width: u32,
    height: u32,
    num_frames: usize,
    fps: f64,
    rgb_frames: Vec<u8>,
    audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
}

/// Core end-to-end MiniMax-H3 orchestrator over any `MinimaxH3Pipeline` + `H3VaeEncoder` /
/// `H3ViTDecoder` / `H3AudioVae` + `cozy-llama` IPC client!
///
/// - Uses `StepCtx::with_engine(Arc::clone(pipeline.engine()), ...)` for GPU-resident Video VAE
///   encoding/decoding and downloading DiT outputs.
/// - Uses `audio_ctx` (strict-FP32 CUDA `StepCtx` backed by `pipeline.engine()` on GPU, or CPU
///   `StepCtx` fallback when `!engine.is_cuda()`) matching the exact context that loaded
///   `audio_vae` for strict-FP32 `H3AudioVae::encode_stereo` / `decode_stereo`.
/// - When `allow_synthetic_fallbacks == false` (live GPU mode), refuses loudly if required VAE
///   components are missing instead of silently emitting all-zero audio or placeholder frames.
#[allow(clippy::too_many_arguments)]
pub fn execute_minimax_h3_with_components<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3Request,
    pipeline: &mut MinimaxH3Pipeline,
    video_encoder: Option<&H3VaeEncoder>,
    video_decoder: Option<&mut H3ViTDecoder>,
    audio_vae: Option<&H3AudioVae>,
    audio_ctx: &StepCtx,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    pdd8_overlay_bytes: Option<&[u8]>,
    allow_synthetic_fallbacks: bool,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    execute_minimax_h3_with_components_inner(
        request_id,
        req,
        pipeline,
        video_encoder,
        video_decoder,
        audio_vae,
        audio_ctx,
        &FaceIdentityBindings::default(),
        llm_cfg,
        llm_cache,
        pdd8_overlay_bytes,
        None,
        allow_synthetic_fallbacks,
        None,
        #[cfg(feature = "cuda")]
        None,
        work_dir,
        cancel_flag,
        writer,
    )
}

/// Execute MiniMax-H3 with an optional [`SteppeH3VideoPipeline`] hook applied directly to the
/// normalized `[1, 24, T, H, W]` video latents right before `H3ViTDecoder`.
#[allow(clippy::too_many_arguments)]
pub fn execute_minimax_h3_with_components_and_steppe<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3Request,
    pipeline: &mut MinimaxH3Pipeline,
    video_encoder: Option<&H3VaeEncoder>,
    video_decoder: Option<&mut H3ViTDecoder>,
    audio_vae: Option<&H3AudioVae>,
    audio_ctx: &StepCtx,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    pdd8_overlay_bytes: Option<&[u8]>,
    allow_synthetic_fallbacks: bool,
    steppe_upscaler: Option<&SteppeH3VideoPipeline>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    execute_minimax_h3_with_components_inner(
        request_id,
        req,
        pipeline,
        video_encoder,
        video_decoder,
        audio_vae,
        audio_ctx,
        &FaceIdentityBindings::default(),
        llm_cfg,
        llm_cache,
        pdd8_overlay_bytes,
        None,
        allow_synthetic_fallbacks,
        steppe_upscaler,
        #[cfg(feature = "cuda")]
        None,
        work_dir,
        cancel_flag,
        writer,
    )
}

/// Cancellation-only [`RunCallbacks`] used by multi-GPU Ulysses follower ranks (`1..P-1`) so
/// only rank 0 emits progress frames over the executor IPC seam.
#[cfg(feature = "cuda")]
struct FollowerCancelCallbacks {
    cancel: Arc<AtomicBool>,
}

#[cfg(feature = "cuda")]
impl RunCallbacks for FollowerCancelCallbacks {
    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}
}

/// Multi-GPU Ulysses dispatch parameters passed from `run_minimax_h3_gpu_pipeline_cached` into
/// `execute_minimax_h3_with_components_inner`.
#[cfg(feature = "cuda")]
struct H3MultiGpuConfig<'a> {
    target_devices: &'a [i32],
    ulysses_runtime: Arc<UlyssesRuntime>,
    primary_ck: Arc<Checkpoint>,
    trunk_name: &'static str,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &'a Path,
    quant_policy: QuantPolicy,
    requested_adapters: Vec<WarmAdapterKey>,
    turbo: bool,
}

#[allow(clippy::too_many_arguments)]
fn execute_minimax_h3_with_components_inner<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3Request,
    pipeline: &mut MinimaxH3Pipeline,
    video_encoder: Option<&H3VaeEncoder>,
    mut video_decoder: Option<&mut H3ViTDecoder>,
    audio_vae: Option<&H3AudioVae>,
    audio_ctx: &StepCtx,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    pdd8_overlay_bytes: Option<&[u8]>,
    prebuilt_adapters: Option<BuiltH3Adapters>,
    allow_synthetic_fallbacks: bool,
    steppe_upscaler: Option<&SteppeH3VideoPipeline>,
    #[cfg(feature = "cuda")] multi_gpu: Option<&H3MultiGpuConfig<'_>>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(cancelled_h3_output(req));
    }

    if !allow_synthetic_fallbacks {
        if audio_vae.is_none() {
            return Err(Error::Config(
                "MiniMax-H3 live execution requires loaded `H3AudioVae` weights (`audio_vae` component); refusing silent zero-audio fallback".into(),
            ));
        }
        if video_decoder.is_none() {
            return Err(Error::Config(
                "MiniMax-H3 live execution requires loaded `H3ViTDecoder` weights (`video_vae`/`vae` component); refusing synthetic frame fallback".into(),
            ));
        }
    }

    let engine = Arc::clone(pipeline.engine());
    let cfg = pipeline.config().clone();
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let text_dim = cfg.text_dim as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];
    let device_ctx = StepCtx::with_engine(Arc::clone(&engine), 128 * 1024 * 1024)?;

    // 1. Decode all public references, guide video, anchors, and continuation AVContext v3.
    let mut decoded_refs: Vec<DecodedRefMedia> = Vec::with_capacity(req.references.len());
    for r in &req.references {
        decoded_refs.push(decode_reference_media(r, req.width, req.height)?);
    }

    let decoded_guide = match req.guide_video.as_ref() {
        Some(src) => Some(decode_video_source(src, req.width, req.height, true, true)?),
        None => None,
    };

    let decoded_first = match req.first_frame.as_ref() {
        Some(src) => Some(decode_and_resize_image(src, req.width, req.height)?),
        None => None,
    };
    let decoded_last = match req.last_frame.as_ref() {
        Some(src) => Some(decode_and_resize_image(src, req.width, req.height)?),
        None => None,
    };

    let carried_context: Option<AVContext> = match req.continuation.as_ref() {
        Some(cont) => {
            let bytes = read_media_raw_bytes(&cont.source)?;
            Some(
                AVContext::decode_safetensors(&bytes)
                    .map_err(|e| Error::Config(format!("invalid AVContext v3: {e}")))?,
            )
        }
        None => None,
    };

    let suffix_context: Option<AVContext> = match req
        .retake
        .as_ref()
        .and_then(|r| r.suffix_context.as_ref())
    {
        Some(src) => {
            let bytes = read_media_raw_bytes(src)?;
            Some(
                AVContext::decode_safetensors(&bytes)
                    .map_err(|e| Error::Config(format!("invalid retake suffix AVContext v3: {e}")))?,
            )
        }
        None => None,
    };

    // Validate retake plan when requested.
    let _retake_plan = if let Some(ref retake) = req.retake {
        let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
        let total_f = end_f.max(req.num_frames).max(start_f + 40);
        Some(
            RetakePlan::plan(start_f, end_f, total_f, true, None)
                .map_err(|e| Error::Config(format!("invalid retake window: {e}")))?,
        )
    } else {
        None
    };

    // 2. Encode visual & audio references via `H3VaeEncoder` (`seed = 42` + FP16 round-trip, on
    //    `device_ctx`) and `H3AudioVae::encode_stereo` (strict FP32 `.mode()` on `audio_ctx`).
    let mut ref_entries: Vec<RefLayoutEntry> = Vec::new();
    let mut owned_vis_conds: Vec<([usize; 5], Vec<f32>)> = Vec::new();
    let mut owned_aud_conds: Vec<Vec<f32>> = Vec::new();
    let mut llm_refs: Vec<LlmRefMedia> = Vec::new();

    if !decoded_refs.is_empty() {
        let _ = send_stage_frame(writer, request_id, "encoding reference images");
    }
    for dr in &decoded_refs {
        let aud_rows_vec: Option<Vec<f32>> = if let Some((ref l, ref r)) = dr.audio_stereo {
            Some(encode_audio_condition_rows(
                audio_vae,
                audio_ctx,
                l,
                r,
                a_channels,
                allow_synthetic_fallbacks,
            )?)
        } else {
            None
        };
        let audio_rows = aud_rows_vec
            .as_ref()
            .map_or(0, |v| v.len() / a_channels);

        match dr.kind {
            RefKind::Image => {
                let (shape, latents) = encode_visual_condition_latents(
                    video_encoder,
                    &device_ctx,
                    &dr.rgb_frames,
                    1,
                    dr.height,
                    dr.width,
                    v_channels,
                    allow_synthetic_fallbacks,
                )?;
                ref_entries.push(RefLayoutEntry::image(shape[3] as u32, shape[4] as u32));
                owned_vis_conds.push((shape, latents));
                llm_refs.push(LlmRefMedia::Image(LlmRgbImage::new(
                    dr.width,
                    dr.height,
                    dr.rgb_frames.clone(),
                )?));
            }
            RefKind::Video => {
                let (shape, latents) = encode_visual_condition_latents(
                    video_encoder,
                    &device_ctx,
                    &dr.rgb_frames,
                    dr.num_frames,
                    dr.height,
                    dr.width,
                    v_channels,
                    allow_synthetic_fallbacks,
                )?;
                let has_audio = audio_rows > 0;
                ref_entries.push(RefLayoutEntry::video(
                    shape[2] as u32,
                    shape[3] as u32,
                    shape[4] as u32,
                    audio_rows,
                ));
                owned_vis_conds.push((shape, latents));
                if let Some(a) = aud_rows_vec {
                    owned_aud_conds.push(a);
                }
                let frame_bytes = (dr.width as usize) * (dr.height as usize) * 3;
                let mut frames = Vec::with_capacity(dr.num_frames);
                for f in 0..dr.num_frames {
                    frames.push(LlmRgbImage::new(
                        dr.width,
                        dr.height,
                        dr.rgb_frames[f * frame_bytes..(f + 1) * frame_bytes].to_vec(),
                    )?);
                }
                llm_refs.push(LlmRefMedia::Video(LlmVideoClip {
                    frames,
                    has_audio,
                    source_fps: Some(dr.fps),
                    sample_fps: H3_QWEN_VIDEO_SAMPLE_FPS,
                    temporal_patch: H3_QWEN_TEMPORAL_PATCH_SIZE,
                    timestamps_sec: None,
                }));
            }
            RefKind::Audio => {
                let a = aud_rows_vec.ok_or_else(|| {
                    Error::Config("audio reference decoded with no audio samples".into())
                })?;
                ref_entries.push(RefLayoutEntry::audio(a.len() / a_channels));
                owned_aud_conds.push(a);
                llm_refs.push(LlmRefMedia::Audio);
            }
        }
    }

    // Append private AVContext v3 carried rows (and optional retake suffix rows) as the LAST
    // reference entries so `align_context_rows` locates them immediately before targets.
    if let Some(ref ctx_v3) = carried_context {
        let vis_shape = ctx_v3
            .video
            .as_ref()
            .map(|v| [v.shape[2] as u32, v.shape[3] as u32, v.shape[4] as u32]);
        let aud_rows = ctx_v3.audio.as_ref().map_or(0, |a| a.shape[0]);
        ref_entries.push(RefLayoutEntry::context(vis_shape, aud_rows));
        if let Some(ref v) = ctx_v3.video {
            owned_vis_conds.push((v.shape, v.data.clone()));
        }
        if let Some(ref a) = ctx_v3.audio {
            owned_aud_conds.push(a.data.clone());
        }
    }
    if let Some(ref suf_v3) = suffix_context {
        let vis_shape = suf_v3
            .video
            .as_ref()
            .map(|v| [v.shape[2] as u32, v.shape[3] as u32, v.shape[4] as u32]);
        let aud_rows = suf_v3.audio.as_ref().map_or(0, |a| a.shape[0]);
        ref_entries.push(RefLayoutEntry::context(vis_shape, aud_rows));
        if let Some(ref v) = suf_v3.video {
            owned_vis_conds.push((v.shape, v.data.clone()));
        }
        if let Some(ref a) = suf_v3.audio {
            owned_aud_conds.push(a.data.clone());
        }
    }

    // 3. Fetch Qwen3-VL `l_out-49` hidden states + `token_tags` from `cozy-llama`.
    //    - Pass raw `&req.effective_prompt` (NOT a pre-wrapped presentation string) so
    //      `crates/llm/src/vision.rs::build_qwen3vl_multimodal_prompt` adds `<Picture i>:` /
    //      `<Video k>:` / `<Audio j>:` / `<__media__>` exactly once!
    //    - In `Fl2va` mode (`first_frame` / `last_frame` with no public `references`), include the
    //      decoded keyframes in `llm_refs`.
    //    - Plate `guide_video` is NEVER sent to Qwen3-VL (`qwen_sees_plate == false`).
    let qwen_mode = req.qwen3vl_mode();
    if qwen_mode == Qwen3VlMode::Fl2va {
        if let Some(ref img) = decoded_first {
            llm_refs.push(LlmRefMedia::Image(img.clone()));
        }
        if let Some(ref img) = decoded_last {
            llm_refs.push(LlmRefMedia::Image(img.clone()));
        }
    }

    let hs: ExtractedHiddenStates = crate::llm_client::resolve_hidden_states_cached_with_stage(
        llm_cfg,
        llm_cache,
        req.precomputed_hidden_states.as_deref(),
        &LlmHiddenStateQuery::minimax_h3_qwen3_vl(
            &req.effective_prompt,
            qwen_mode,
            llm_refs,
            Some(text_dim),
        ),
        "MiniMax-H3 Qwen3-VL hidden states",
        |stage| {
            let _ = send_stage_frame(writer, request_id, stage);
        },
    )?;

    if cancel_flag.load(Ordering::Acquire) {
        return Ok(cancelled_h3_output(req));
    }

    struct EncodedGuide {
        shape: [usize; 5],
        video: Vec<f32>,
        audio: Option<Vec<f32>>,
    }

    // Encode guide video (plate) and first/last keyframe anchors.
    let owned_guide: Option<EncodedGuide> =
        if let Some(ref g) = decoded_guide {
            let (g_shape, g_lat) = encode_visual_condition_latents(
                video_encoder,
                &device_ctx,
                &g.rgb_frames,
                g.num_frames,
                g.height,
                g.width,
                v_channels,
                allow_synthetic_fallbacks,
            )?;
            let g_aud = if let Some((ref l, ref r)) = g.audio_stereo {
                let max_pcm_samples =
                    ((req.num_frames as usize) * (H3_AUDIO_SAMPLING_RATE as usize))
                        / (H3_FPS as usize);
                let l_trim = &l[..l.len().min(max_pcm_samples)];
                let r_trim = &r[..r.len().min(max_pcm_samples)];
                let encoded = encode_audio_condition_rows(
                    audio_vae,
                    audio_ctx,
                    l_trim,
                    r_trim,
                    a_channels,
                    allow_synthetic_fallbacks,
                )?;
                let target_ticks = audio_latent_num_frames(req.num_frames) as usize;
                Some(trim_stereo_audio_latent_ticks(
                    encoded,
                    a_channels,
                    target_ticks,
                ))
            } else {
                None
            };
            Some(EncodedGuide {
                shape: g_shape,
                video: g_lat,
                audio: g_aud,
            })
        } else {
            None
        };

    let mut owned_anchors: Vec<([usize; 5], Vec<f32>, KeyframeAnchor)> = Vec::new();
    if let Some(ref img) = decoded_first {
        let (shape, lat) = encode_visual_condition_latents(
            video_encoder,
            &device_ctx,
            &img.rgb,
            1,
            img.height,
            img.width,
            v_channels,
            allow_synthetic_fallbacks,
        )?;
        owned_anchors.push((shape, lat, KeyframeAnchor::First));
    }
    if let Some(ref img) = decoded_last {
        let (shape, lat) = encode_visual_condition_latents(
            video_encoder,
            &device_ctx,
            &img.rgb,
            1,
            img.height,
            img.width,
            v_channels,
            allow_synthetic_fallbacks,
        )?;
        owned_anchors.push((shape, lat, KeyframeAnchor::Last));
    }

    // 4. Assemble `Ref2VaPackedPlan` with exact 5-stage RNG draw order, guide/anchor/context
    //    alignment, and `ClipRows::thin()`.
    let mut plan = Ref2VaPackedPlan::build(
        &hs.token_tags,
        &ref_entries,
        req.width,
        req.height,
        req.num_frames,
        patch_u32,
        cfg.video_patch_dim() as usize,
        a_channels,
    )
    .map_err(|e| Error::Config(format!("Ref2VaPackedPlan::build failed: {e}")))?;

    let vis_views: Vec<VisualConditionLatent<'_>> = owned_vis_conds
        .iter()
        .map(|(shape, data)| VisualConditionLatent {
            shape: *shape,
            data: data.as_slice(),
        })
        .collect();
    let aud_views: Vec<&[f32]> = owned_aud_conds.iter().map(Vec::as_slice).collect();
    let guide_view = owned_guide.as_ref().map(|g| GuideLatentInput {
        video: VisualConditionLatent {
            shape: g.shape,
            data: g.video.as_slice(),
        },
        audio_rows: g.audio.as_deref(),
    });
    let anchor_views: Vec<AnchorLatentInput<'_>> = owned_anchors
        .iter()
        .map(|(shape, lat, anchor)| AnchorLatentInput {
            video: VisualConditionLatent {
                shape: *shape,
                data: lat.as_slice(),
            },
            anchor: *anchor,
        })
        .collect();

    let mut rng = DeterministicNormalRng::new(req.seed);
    let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
        &mut plan,
        &mut rng,
        &vis_views,
        &aud_views,
        guide_view,
        &anchor_views,
        v_channels,
    )
    .map_err(|e| Error::Config(format!("pack_ref2va_noised_latents failed: {e}")))?;

    if guide_rows > 0 {
        plan.unprotect_guide(anchor_rows, guide_rows)
            .map_err(|e| Error::Config(format!("unprotect_guide failed: {e}")))?;
    }
    if let Some(ref ctx_v3) = carried_context {
        align_context_rows(
            &mut plan,
            ctx_v3,
            patch_u32,
            suffix_context.as_ref(),
            req.num_frames,
        )
        .map_err(|e| Error::Config(format!("align_context_rows failed: {e}")))?;
        unprotect_carried(&mut plan, ctx_v3, patch_u32, suffix_context.as_ref())
            .map_err(|e| Error::Config(format!("unprotect_carried failed: {e}")))?;
    }

    let mut clip_rows = ClipRows::new(&plan, &ref_entries, guide_rows + anchor_rows)
        .map_err(|e| Error::Config(format!("ClipRows::new failed: {e}")))?;
    if clip_rows.releases() {
        clip_rows
            .thin(&mut plan)
            .map_err(|e| Error::Config(format!("ClipRows::thin failed: {e}")))?;
    }

    let schedule =
        H3DualSchedule::build(req.steps, req.turbo).map_err(|e| Error::Config(e.to_string()))?;
    plan.build_timestep_plan(&schedule)
        .map_err(|e| Error::Config(format!("build_timestep_plan failed: {e}")))?;

    // 5. Compose & actually apply adapters (`Pdd8TurboOverlay` LoRA + 8 collapsed FP32 heads +
    //    Plate LoRA + user LoRAs) onto `pipeline` BEFORE denoising! When `prebuilt_adapters` is
    //    supplied by `run_minimax_h3_gpu_pipeline`, reuse it directly so `AdalnTableLayout` from
    //    `timestep-plan.json` and post-bake `validated_loras` are preserved with zero double-parse.
    let built_adapters = match prebuilt_adapters {
        Some(built) => built,
        None => build_h3_adapter_stack(req, pdd8_overlay_bytes, None)?,
    };
    let adapter_names = built_adapters.applied_names;
    let pdd8_manifest_sha256 = built_adapters.pdd8_manifest_sha256;
    let active_lora_set = built_adapters.lora_set;
    let active_pdd8_heads = built_adapters.pdd8_heads;
    let active_adaln_tables = built_adapters.adaln_tables;
    pipeline.set_loras(active_lora_set.clone());
    pipeline.set_pdd8_heads(active_pdd8_heads.clone());
    pipeline.set_adaln_tables(active_adaln_tables.clone());

    // 6. Execute `MinimaxH3Pipeline::denoise_ref2va` (single-GPU or multi-GPU Ulysses SP).
    // Emit `"denoising"` 0/N immediately before Step 1 so phase telemetry separates preparation
    // from Step 1 denoising cleanly.
    let total_denoise_steps = schedule.num_evaluations().max(1) as u64;
    if !cancel_flag.load(Ordering::Acquire) {
        let _ = send_progress_frame(
            writer,
            request_id,
            "denoising",
            0,
            total_denoise_steps,
            0.0,
            0,
        );
    }
    let attn_policy = req.resolve_attention_policy(engine.arch())?;

    let (
        target_video_packed_f32,
        target_audio_packed_f32,
        target_audio_rows,
        target_audio_cols,
    ) = {
        #[cfg(feature = "cuda")]
        let multi_gpu_active = multi_gpu.filter(|mg| mg.target_devices.len() > 1);
        #[cfg(not(feature = "cuda"))]
        let multi_gpu_active: Option<()> = None;

        #[cfg(feature = "cuda")]
        if let Some(mg) = multi_gpu_active {
            let shared_plan = Arc::new(plan.clone());
            let shared_clips = Arc::new(clip_rows.clone());
            let shared_schedule = Arc::new(schedule.clone());
            let shared_hs_bf16 = Arc::new(hs.hidden_states_bf16.clone());
            let shared_loras = active_lora_set.clone();
            let shared_pdd8 = active_pdd8_heads.clone();
            let shared_adaln = active_adaln_tables.clone();
            let follower_runtime = Arc::clone(&mg.ulysses_runtime);
            let follower_ck = Arc::clone(&mg.primary_ck);
            let follower_trunk = mg.trunk_name;
            let follower_vram_budget = mg.vram_budget_bytes;
            let follower_vram_cap = mg.vram_cap_bytes;
            let follower_sidecar = mg.sidecar_path.to_path_buf();
            let follower_quant = mg.quant_policy.clone();
            let follower_adapters = mg.requested_adapters.clone();
            let follower_turbo = mg.turbo;
            let follower_cancel = Arc::clone(&cancel_flag);
            let follower_attn_policy = attn_policy.clone();

            let rank0_gather_res = mg.ulysses_runtime.run_rank0_and_followers(
                mg.target_devices,
                Arc::clone(&cancel_flag),
                |_dev0, pg0| {
                    pipeline.engine().make_current()?;
                    pipeline.set_dist(Some(pg0));
                    let mut cb =
                        IpcStepCallbacks::new(request_id, Arc::clone(&cancel_flag), writer);
                    let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
                    let denoise_res = pipeline.denoise_ref2va(
                        &mut plan,
                        clips_opt,
                        &schedule,
                        &hs.hidden_states_bf16,
                        QuantPolicy::auto(),
                        attn_policy.clone(),
                        &mut cb,
                    );
                    if let Some(io_err) = cb.io_error {
                        return Err(Error::Io(io_err));
                    }
                    if cancel_flag.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let denoise = denoise_res?;
                    let gathered = pipeline.gather_ref2va_targets_to_rank0(&plan, &denoise)?;
                    drop(denoise);
                    Ok(gathered)
                },
                move |_rank, dev, pg| {
                    use strassen::engine::EngineConfig;
                    let slot = follower_runtime.follower_warm_cache(dev, ModelFamily::MinimaxH3);
                    let follower_key = WarmRunnerKey::new(
                        ModelFamily::MinimaxH3,
                        dev,
                        follower_vram_budget,
                        &follower_ck.id().sha256,
                        "dit-only-follower",
                        follower_quant.clone(),
                    )
                    .with_flag("trunk", follower_trunk);
                    let (cached, evicted_dev) = slot.take_matching_or_evict(&follower_key);
                    if let Some(ev) = evicted_dev {
                        let _ = strassen::internal::alloc::reclaim_idle(ev, true);
                    }
                    let (f_engine, mut f_pipeline, f_adapters, f_turbo) = match cached {
                        Some(FollowerDitRunner::MinimaxH3 {
                            engine,
                            pipeline,
                            active_adapters,
                            active_turbo,
                        }) => (engine, *pipeline, active_adapters, active_turbo),
                        _ => {
                            let f_eng = Engine::cuda(
                                EngineConfig::new()
                                    .with_device(dev)
                                    .with_sidecar_path(&follower_sidecar)
                                    .with_optional_vram_budget_bytes(follower_vram_cap),
                            )?;
                            let comp = follower_ck
                                .component(follower_trunk)
                                .map_err(|e| Error::Weights(e.to_string()))?;
                            let f_cfg = MinimaxH3Config::from_component(comp)
                                .map_err(|e| Error::Config(e.to_string()))?;
                            let loader = WeightLoader::from_checkpoint_live(
                                Arc::clone(&f_eng),
                                Arc::clone(&follower_ck),
                                follower_trunk,
                                follower_quant.clone(),
                            )?
                            .with_vram_budget(f_eng.vram_budget_bytes(), 512 * 1024 * 1024);
                            let (weights, _) =
                                MinimaxH3Weights::load_with_loras(&f_cfg, &loader, None)?;
                            let pipe = MinimaxH3Pipeline::new(Arc::clone(&f_eng), weights, true);
                            (f_eng, pipe, follower_adapters.clone(), follower_turbo)
                        }
                    };

                    f_engine.make_current()?;
                    f_pipeline.set_dist(Some(pg));
                    f_pipeline.set_loras(shared_loras.clone());
                    f_pipeline.set_pdd8_heads(shared_pdd8.clone());
                    f_pipeline.set_adaln_tables(shared_adaln.clone());

                    let mut local_plan = (*shared_plan).clone();
                    let mut local_clips = (*shared_clips).clone();
                    let clips_opt = local_clips.releases().then_some(&mut local_clips);
                    let mut cb = FollowerCancelCallbacks {
                        cancel: Arc::clone(&follower_cancel),
                    };
                    let denoise_res = f_pipeline.denoise_ref2va(
                        &mut local_plan,
                        clips_opt,
                        &shared_schedule,
                        &shared_hs_bf16,
                        QuantPolicy::auto(),
                        follower_attn_policy.clone(),
                        &mut cb,
                    );
                    f_pipeline.set_loras(None);
                    f_pipeline.set_pdd8_heads(None);
                    f_pipeline.set_adaln_tables(None);
                    let res = match denoise_res {
                        Ok(denoise) => {
                            let g = if follower_cancel.load(Ordering::Acquire) {
                                Ok(())
                            } else {
                                f_pipeline
                                    .gather_ref2va_targets_to_rank0(&local_plan, &denoise)
                                    .map(|_| ())
                            };
                            drop(denoise);
                            g
                        }
                        Err(e) => Err(e),
                    };
                    f_pipeline.set_dist(None);
                    f_pipeline.clear_cached_ctx();
                    f_engine.release_ephemeral_buffers();
                    if res.is_ok() {
                        slot.insert(
                            follower_key,
                            FollowerDitRunner::MinimaxH3 {
                                engine: f_engine,
                                pipeline: Box::new(f_pipeline),
                                active_adapters: f_adapters,
                                active_turbo: f_turbo,
                            },
                        );
                    }
                    res
                },
            );
            pipeline.set_dist(None);
            pipeline.set_loras(None);
            pipeline.set_pdd8_heads(None);
            pipeline.set_adaln_tables(None);
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(cancelled_h3_output(req));
            }
            let gathered = rank0_gather_res?.ok_or_else(|| {
                Error::Schedule("MiniMax-H3 rank 0 gather returned None".into())
            })?;
            gathered
        } else {
            let _ = multi_gpu_active;
            pipeline.set_dist(None);
            let mut cb = IpcStepCallbacks::new(request_id, Arc::clone(&cancel_flag), writer);
            let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
            let denoise_res = pipeline.denoise_ref2va(
                &mut plan,
                clips_opt,
                &schedule,
                &hs.hidden_states_bf16,
                QuantPolicy::auto(),
                attn_policy,
                &mut cb,
            );
            // Clear per-request adapters cleanly so they never leak to a subsequent request on the same pipeline.
            pipeline.set_loras(None);
            pipeline.set_pdd8_heads(None);
            pipeline.set_adaln_tables(None);

            if let Some(io_err) = cb.io_error {
                return Err(Error::Io(io_err));
            }
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(cancelled_h3_output(req));
            }
            let denoise = denoise_res?;
            let v_f32 = device_ctx.to_host_f32(&denoise.target_video)?;
            let a_f32 = device_ctx.to_host_f32(&denoise.target_audio)?;
            let a_rows = denoise.target_audio.dim(0)?;
            let a_cols = denoise.target_audio.dim(1)?;
            drop(denoise);
            (v_f32, a_f32, a_rows, a_cols)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = multi_gpu_active;
            let mut cb = IpcStepCallbacks::new(request_id, Arc::clone(&cancel_flag), writer);
            let clips_opt = clip_rows.releases().then_some(&mut clip_rows);
            let denoise_res = pipeline.denoise_ref2va(
                &mut plan,
                clips_opt,
                &schedule,
                &hs.hidden_states_bf16,
                QuantPolicy::auto(),
                attn_policy,
                &mut cb,
            );
            pipeline.set_loras(None);
            pipeline.set_pdd8_heads(None);
            pipeline.set_adaln_tables(None);

            if let Some(io_err) = cb.io_error {
                return Err(Error::Io(io_err));
            }
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(cancelled_h3_output(req));
            }
            let denoise = denoise_res?;
            let v_f32 = device_ctx.to_host_f32(&denoise.target_video)?;
            let a_f32 = device_ctx.to_host_f32(&denoise.target_audio)?;
            let a_rows = denoise.target_audio.dim(0)?;
            let a_cols = denoise.target_audio.dim(1)?;
            drop(denoise);
            (v_f32, a_f32, a_rows, a_cols)
        }
    };

    let f_lat = video_latent_num_frames(req.num_frames).map_err(|e| Error::Config(e.to_string()))?
        as usize;
    let h_lat = (req.height / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let w_lat = (req.width / H3_VAE_SPATIAL_COMPRESSION) as usize;
    let video_ncthw_f32 =
        unpatchify_video_latents(&target_video_packed_f32, v_channels, f_lat, h_lat, w_lat)
            .map_err(|e| Error::Config(format!("unpatchify_video_latents failed: {e}")))?;
    // Release DiT scratch & persistent step slab before allocating Video VAE decode scratch
    // so peak VRAM stays bounded below the 56 GiB budget on 80–96 GiB GPUs.
    drop(device_ctx);
    pipeline.clear_cached_ctx();
    engine.release_ephemeral_buffers();

    // 7. Decode 32 kHz stereo audio (`H3AudioVae::decode_stereo` strict FP32 on `audio_ctx`),
    //    rewinding scratch cleanly before and after so guide-encode intermediates never linger.
    let decode_t0 = Instant::now();
    let (audio_left, audio_right) = if let Some(avae) = audio_vae {
        let rows = target_audio_rows;
        let cols = target_audio_cols;
        audio_ctx.begin_step();
        let decoded_stereo = audio_ctx.scope(|s| {
            let aud_f32 = s.from_host_f32(&target_audio_packed_f32, [rows, cols])?;
            let pcm = avae
                .decode_stereo(s, &aud_f32)
                .map_err(|e| Error::Config(format!("H3AudioVae::decode_stereo failed: {e}")))?;
            let pcm_f32 = s.to_host_f32(&pcm)?;
            let samples = pcm.dim(1)?;
            Ok((
                pcm_f32[..samples].to_vec(),
                pcm_f32[samples..2 * samples].to_vec(),
            ))
        })?;
        audio_ctx.begin_step();
        decoded_stereo
    } else if allow_synthetic_fallbacks {
        let samples = ((req.num_frames as usize) * (H3_AUDIO_SAMPLING_RATE as usize))
            / (H3_FPS as usize);
        (vec![0.0f32; samples], vec![0.0f32; samples])
    } else {
        return Err(Error::Config(
            "MiniMax-H3 Audio VAE is missing; refusing silent zero-audio fallback".into(),
        ));
    };

    // 7b. Optional Steppe-H3-Video latent 2× spatial / 2× temporal upscaling directly on the
    //     normalized `[1, 24, f_lat, h_lat, w_lat]` H3 video latents right before `H3ViTDecoder`
    //     (audio track preserved untouched; output FPS doubles to 48 fps when temporal 2× is active).
    let (
        decode_latents_f32,
        decode_f_lat,
        decode_h_lat,
        decode_w_lat,
        out_width,
        out_height,
        out_num_frames,
        out_fps,
    ) = if let Some(ref steppe_opts) = req.steppe_upscale {
        let Some(steppe) = steppe_upscaler else {
            return Err(Error::Config(
                "Steppe-H3-Video latent upscaling was requested, but no `steppe-h3-video` upscaler pipeline/checkpoint is loaded".into(),
            ));
        };
        let up = steppe
            .upscale(
                &video_ncthw_f32,
                [1, v_channels, f_lat, h_lat, w_lat],
                steppe_opts,
            )
            .map_err(|e| Error::Config(format!("Steppe-H3-Video latent upscale failed: {e}")))?;
        // Release Steppe's transient buffers / captured CUDA graphs before allocating `dec_ctx`
        // so 1536p / 48 fps `H3ViTDecoder` decode gets maximum VRAM headroom.
        engine.release_ephemeral_buffers();
        let up_w = (up.w_out as u32) * H3_VAE_SPATIAL_COMPRESSION;
        let up_h = (up.h_out as u32) * H3_VAE_SPATIAL_COMPRESSION;
        let up_frames = up.pixel_frames_out as u32;
        let up_fps = if steppe_opts.upscale_mode.is_temporal() {
            H3_FPS * 2
        } else {
            H3_FPS
        };
        (
            Some(up.latents_f32),
            up.t_out,
            up.h_out,
            up.w_out,
            up_w,
            up_h,
            up_frames,
            up_fps,
        )
    } else {
        (
            None,
            f_lat,
            h_lat,
            w_lat,
            req.width,
            req.height,
            req.num_frames,
            H3_FPS,
        )
    };
    let decode_video_ref: &[f32] = decode_latents_f32.as_deref().unwrap_or(&video_ncthw_f32);

    // 8. Stream decoded video frames into BT.709 H.264+AAC MP4 via `Mp4StreamWriter`
    //    (and splice via `splice_retake_mp4` if `retake` has a source video).
    fs::create_dir_all(work_dir)?;
    let raw_mp4_path = work_dir.join(format!("{request_id}-out.mp4"));
    if !ffmpeg_available() {
        return Err(Error::Config(
            "ffmpeg is required on PATH for MiniMax-H3 BT.709 H.264+AAC MP4 muxing".into(),
        ));
    }

    let mut mp4_cfg = Mp4StreamWriterConfig::new(&raw_mp4_path, out_width, out_height)
        .with_metadata_tag("title", "cozy-runtime minimax-h3")
        .with_preset("ultrafast");
    mp4_cfg.fps = out_fps;
    if req.retake.is_some() {
        mp4_cfg = mp4_cfg.with_keyframe_interval(1);
    }
    let mut mp4_writer = Some(
        Mp4StreamWriter::start(mp4_cfg.clone())
            .map_err(|e| Error::Config(format!("Mp4StreamWriter::start failed: {e}")))?,
    );

    let face_refs: Vec<RgbImage> = if req.face_identity.is_enabled() {
        let mut refs = Vec::new();
        for r in &req.references {
            if r.kind == RefKind::Image {
                let (rw, rh, rrgb) = decode_image_source(&r.source)?;
                refs.push(
                    RgbImage::new(rw as usize, rh as usize, rrgb)
                        .map_err(|e| Error::Media(format!("minimax-h3 face reference: {e}")))?,
                );
            }
        }
        if refs.is_empty()
            && let Some(ref first) = req.first_frame
        {
            let (rw, rh, rrgb) = decode_image_source(first)?;
            refs.push(
                RgbImage::new(rw as usize, rh as usize, rrgb)
                    .map_err(|e| Error::Media(format!("minimax-h3 first_frame face ref: {e}")))?,
            );
        }
        refs
    } else {
        Vec::new()
    };
    let apply_face_pass = req.face_identity.is_enabled() && !face_refs.is_empty();

    if let Some(ref mut vdec) = video_decoder {
        let latent_shape = [1, v_channels, decode_f_lat, decode_h_lat, decode_w_lat];
        if apply_face_pass {
            let mut face_buf: (Vec<u8>, usize) = (Vec::new(), 0usize);
            decode_h3_video_with_canonical_tiling_and_oom_retry(
                &engine,
                vdec,
                decode_video_ref,
                latent_shape,
                req.profile,
                llm_cache,
                &mp4_cfg,
                &mut mp4_writer,
                &mut face_buf,
                |(rgb, total)| {
                    rgb.clear();
                    *total = 0;
                },
                |(rgb, total), _writer, chunk| {
                    rgb.extend_from_slice(&chunk.data);
                    *total = total.saturating_add(chunk.num_frames);
                    Ok(())
                },
            )?;
            let (all_rgb, total_frames) = face_buf;
            let processed = apply_video_face_identity_post_pass_flat_rgb(
                req.face_identity,
                all_rgb,
                total_frames as u32,
                out_width,
                out_height,
                &face_refs,
                face_identity_bindings,
                Some(Arc::clone(&engine)),
                "minimax-h3",
            )?;
            mp4_writer
                .as_mut()
                .expect("mp4_writer initialized")
                .push_rgb8_chunk(&processed, total_frames)
                .map_err(|e| Error::Config(format!("Mp4StreamWriter::push_rgb8_chunk failed: {e}")))?;
        } else {
            let mut stream_state = ();
            decode_h3_video_with_canonical_tiling_and_oom_retry(
                &engine,
                vdec,
                decode_video_ref,
                latent_shape,
                req.profile,
                llm_cache,
                &mp4_cfg,
                &mut mp4_writer,
                &mut stream_state,
                |()| {},
                |(), writer, chunk| {
                    writer.push_rgb8_chunk(&chunk.data, chunk.num_frames)?;
                    Ok(())
                },
            )?;
        }
    } else if allow_synthetic_fallbacks {
        // Synthetic CPU fallback frame synthesis directly from denoised latents (used in
        // tiny-model CPU E2E tests where full 703-tensor Video VAE weights are not loaded).
        let mut rgb_frames = synthesize_rgb8_frames_from_latents(
            decode_video_ref,
            out_num_frames as usize,
            out_width,
            out_height,
        );
        if apply_face_pass {
            rgb_frames = apply_video_face_identity_post_pass_flat_rgb(
                req.face_identity,
                rgb_frames,
                out_num_frames,
                out_width,
                out_height,
                &face_refs,
                face_identity_bindings,
                Some(Arc::clone(&engine)),
                "minimax-h3",
            )?;
        }
        mp4_writer
            .as_mut()
            .expect("mp4_writer initialized")
            .push_rgb8_chunk(&rgb_frames, out_num_frames as usize)
            .map_err(|e| Error::Config(format!("Mp4StreamWriter::push_rgb8_chunk failed: {e}")))?;
    } else {
        return Err(Error::Config(
            "MiniMax-H3 Video VAE decoder is missing; refusing synthetic frame fallback".into(),
        ));
    }

    let mut mp4_writer = mp4_writer.take().expect("mp4_writer initialized");

    mp4_writer
        .push_audio_stereo_f32(&audio_left, &audio_right)
        .map_err(|e| Error::Config(format!("Mp4StreamWriter::push_audio_stereo_f32 failed: {e}")))?;
    let _summary = mp4_writer
        .finish()
        .map_err(|e| Error::Config(format!("Mp4StreamWriter::finish failed: {e}")))?;

    let final_mp4_path = if let Some(ref retake) = req.retake
        && let Some(MediaSource::Path(ref src_video)) = retake.source_video
    {
        let spliced_path = work_dir.join(format!("{request_id}-spliced.mp4"));
        let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
        splice_retake_mp4(
            src_video,
            &raw_mp4_path,
            &spliced_path,
            start_f,
            end_f,
            H3_FPS,
        )
        .map_err(|e| Error::Config(format!("splice_retake_mp4 failed: {e}")))?;
        spliced_path
    } else {
        raw_mp4_path.clone()
    };

    let mp4_bytes = fs::read(&final_mp4_path)?;
    let used_ffmpeg_mux = true;

    let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(
        writer,
        request_id,
        "decoding",
        1,
        1,
        decode_ms,
        (schedule.num_evaluations() + 1) as u64,
    )?;

    // 9. Export `AVContext` v3 `.safetensors` sidecar when enabled & canvas/frame geometry permits.
    let (av_context_safetensors, av_context_provenance) = if req.export_av_context
        && carries(req.height, req.width)
        && v_channels == 24
        && a_channels == 32
        && req.num_frames > req.successor_carry_frames
    {
        let carried_in = carried_context
            .as_ref()
            .map(AVContext::carry)
            .unwrap_or(Carry::NONE);
        let successor = Carry::new(req.successor_carry_frames, req.successor_carry_audio)
            .map_err(|e| Error::Config(e.to_string()))?;
        let delivered_frames = req.num_frames.saturating_sub(carried_in.frames);
        if let Ok(cont_plan) =
            ContinuationPlan::new(delivered_frames, carried_in, successor, Carry::NONE, 0)
        {
            // Reshape target audio `[2 * N_aud, 32]` -> `[2, 32, N_aud]` for `export_context`.
            let n_aud = target_audio_packed_f32.len() / (2 * a_channels);
            let mut audio_c_t = vec![0.0f32; 2 * a_channels * n_aud];
            for ch in 0..2 {
                for t in 0..n_aud {
                    let row = ch * n_aud + t;
                    for c in 0..a_channels {
                        audio_c_t[(ch * a_channels + c) * n_aud + t] =
                            target_audio_packed_f32[row * a_channels + c];
                    }
                }
            }
            let model_manifest = format!(
                "sha256:{}",
                tensorfs::sha256::hex_digest(
                    format!(
                        "minimax-h3:{}:{}:{}",
                        req.target_trunk().component_name(),
                        cfg.hidden_size,
                        cfg.num_layers
                    )
                    .as_bytes()
                )
            );
            let turbo_manifest = if req.turbo {
                if let Some(ref manifest) = pdd8_manifest_sha256 {
                    manifest.clone()
                } else if let Some(b) = pdd8_overlay_bytes {
                    format!("sha256:{}", hex_digest(b))
                } else {
                    format!(
                        "sha256:{}",
                        hex_digest(minimax_h3::pdd::H3_PDD8_DEFAULT_REF.as_bytes())
                    )
                }
            } else {
                String::new()
            };
            let provenance = RenderProvenance::new(model_manifest, turbo_manifest)
            .map_err(|e| Error::Config(e.to_string()))?
            .to_json_string()
            .map_err(|e| Error::Config(e.to_string()))?;
            if let Ok(Some(exported)) = export_context(
                &video_ncthw_f32,
                [1, v_channels, f_lat, h_lat, w_lat],
                &audio_c_t,
                [2, a_channels, n_aud],
                &cont_plan,
                provenance.clone(),
            ) {
                let encoded = exported
                    .encode_safetensors()
                    .map_err(|e| Error::Config(format!("AVContext encode failed: {e}")))?;
                (Some(encoded), Some(provenance))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(MinimaxH3Output {
        mp4_bytes,
        width: out_width,
        height: out_height,
        num_frames: out_num_frames,
        fps: out_fps,
        duration_s: f64::from(out_num_frames) / f64::from(out_fps),
        av_context_safetensors,
        av_context_provenance,
        effective_prompt: req.effective_prompt.clone(),
        plate_mode: req.plate,
        plate_adapter: None,
        turbo: req.turbo,
        steps: schedule.num_evaluations(),
        seed: req.seed,
        adapter_names,
        peak_vram_bytes: 0,
        cancelled: false,
        used_ffmpeg_mux,
        warnings: req.warnings.clone(),
        upscale_resolution: None,
        upscale_strength: None,
    })
}

/// Tiny synthetic CPU MiniMax-H3 config for fast deterministic E2E IPC & pipeline tests
/// (24 video latent channels, 32 audio latent channels, 1 transformer block, 1 refiner block,
/// `hidden_size = 64`, `text_dim = 64`).
pub fn tiny_synthetic_h3_config() -> MinimaxH3Config {
    let mut cfg = MinimaxH3Config::ref2va();
    cfg.num_layers = 1;
    cfg.num_refiner_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.attention_head_dim = 32; // hidden_size = 64, rotary_dim = 32
    cfg.hidden_size = 64;
    cfg.ffn_dim = 128;
    cfg.text_dim = 64;
    cfg.freq_dim = 32;
    cfg.time_embed_hidden_dim = 64;
    cfg.time_embed_dim = 64;
    cfg.rope_freq_dim = 4; // rotary_dim = 6 * 4 = 24 <= head_dim = 32
    cfg
}

/// Run a real end-to-end synthetic CPU MiniMax-H3 pipeline (real `MinimaxH3Pipeline::synthetic` +
/// real `H3AudioVae::synthetic` + real `Ref2VaPackedPlan` + real `cozy-llama` IPC client + real
/// `Mp4StreamWriter` + `AVContext` v3 export). Used by `cpu_smoke_mode` and deterministic E2E tests.
#[allow(clippy::too_many_arguments)]
pub fn run_minimax_h3_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_synthetic_h3_config();
    let mut pipeline =
        MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, req.seed, false)?;
    let audio_ctx = StepCtx::new(32 * 1024 * 1024);
    let audio_cfg = H3AudioVaeConfig {
        sampling_rate: H3_AUDIO_SAMPLING_RATE,
        encoder_dim: 1,
        encoder_rates: vec![2, 4, 4, 5, 5],
        latent_dim: 64,
        latent_channels: 32,
        num_attention_heads: 2,
        mlp_ratio: 2,
        decoder_dim: 32,
        decoder_rates: vec![5, 5, 4, 4, 2],
        decoder_kernel_sizes: vec![9, 9, 8, 8, 4],
        resblock_kernel_sizes: vec![3],
        resblock_dilation_sizes: vec![vec![1]],
        activation_upsample_ratio: 2,
        activation_kernel_size: 6,
        latents_mean: minimax_h3::audio_vae::H3_AUDIO_LATENTS_MEAN.to_vec(),
        latents_std: minimax_h3::audio_vae::H3_AUDIO_LATENTS_STD.to_vec(),
    };
    let audio_vae = H3AudioVae::synthetic(audio_cfg, req.seed, &audio_ctx)
        .map_err(|e| Error::Config(format!("synthetic H3AudioVae failed: {e}")))?;

    execute_minimax_h3_with_components(
        request_id,
        req,
        &mut pipeline,
        None,
        None,
        Some(&audio_vae),
        &audio_ctx,
        llm_cfg,
        llm_cache,
        None,
        true,
        work_dir,
        cancel_flag,
        writer,
    )
}

/// Build the deterministic runtime adapter fingerprint list (PDD-8 Turbo overlay + caller/plate/
/// `orb360` LoRAs + canonical strength bits) for hot-swapping adapters on a warm
/// [`WarmMinimaxH3Runner`] without reloading the 30 GB base DiT, Video VAE, or Audio VAE.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn minimax_h3_adapter_keys(
    effective_trunk: MinimaxH3Variant,
    pdd8_checkpoint_sha256: Option<&str>,
    pdd8_overlay_bytes: Option<&[u8]>,
    plate_lora_sha256: Option<&str>,
    req: &MinimaxH3Request,
) -> Vec<WarmAdapterKey> {
    let mut out = Vec::new();
    if req.turbo {
        let pdd8_identity = if let Some(ref path) = req.pdd8_overlay_path {
            Some(local_file_fingerprint(path))
        } else if let Some(bytes) = pdd8_overlay_bytes {
            Some(format!("bytes:{}", hex_digest(bytes)))
        } else {
            pdd8_checkpoint_sha256.map(|sha| format!("checkpoint:{sha}"))
        };
        if let Some(identity) = pdd8_identity {
            out.push(WarmAdapterKey::new(
                format!("pdd8:{effective_trunk:?}"),
                identity,
                "pdd8_overlay",
                1.0,
            ));
        }
    }
    if let (Some(mode), Some(sha)) = (req.plate, plate_lora_sha256) {
        out.push(WarmAdapterKey::new(
            mode.as_str(),
            sha,
            "plate_lora",
            mode.default_strength(),
        ));
    }
    for lora in &req.loras {
        let identity = if let Some(ref path) = lora.path {
            local_file_fingerprint(path)
        } else if let Some(ref mref) = lora.model_ref {
            format!("ref:{mref}")
        } else {
            "unresolved".to_owned()
        };
        out.push(WarmAdapterKey::new(
            lora.name.clone(),
            identity,
            format!("{:?}", lora.kind),
            lora.strength,
        ));
    }
    out
}

/// Build the base-only [`WarmRunnerKey`] for MiniMax-H3 & Orbit (`MinimaxH3Pipeline` + Video VAE +
/// Audio VAE).
///
/// Owner decision (2026-12-10, #4296): runtime LoRAs (`req.loras`, strengths) and PDD-8 Turbo
/// overlay (`req.turbo`) are intentionally decoupled from `WarmRunnerKey` because base DiT,
/// Video VAE, and Audio VAE weights are immutable and adapters hot-swap in-place via
/// `pipeline.set_loras` / `set_pdd8_heads` / `set_adaln_tables`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_minimax_h3_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    trunk_name: &str,
    effective_trunk: MinimaxH3Variant,
    video_vae_sha256: &str,
    video_vae_comp_name: &str,
    audio_vae_sha256: &str,
    _pdd8_checkpoint_sha256: Option<&str>,
    _pdd8_overlay_bytes: Option<&[u8]>,
    _req: &MinimaxH3Request,
    dist_tag: Option<(usize, usize)>,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    let mut key = WarmRunnerKey::new(
        ModelFamily::MinimaxH3,
        device,
        vram_budget_bytes,
        primary_sha256,
        video_vae_sha256,
        quant_policy,
    )
    .with_companion("video_vae_comp", video_vae_comp_name)
    .with_companion("audio_vae", audio_vae_sha256)
    .with_flag("trunk_name", trunk_name)
    .with_flag("effective_trunk", format!("{effective_trunk:?}"))
    .with_flag(
        "vae_int8",
        if _req.profile.allows_consumer_int8_vae() {
            "1"
        } else {
            "0"
        },
    );

    if let Some((rank, world_size)) = dist_tag {
        key = key.with_flag("dist", format!("{rank}/{world_size}"));
    }

    key
}

#[cfg(feature = "cuda")]
struct CachedH3Adapters {
    lora_set: Option<Arc<LoraSet>>,
    pdd8_heads: Option<Arc<PddOutputHeads>>,
    adaln_layout: Option<AdalnTableLayout>,
    adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pdd8_manifest_sha256: Option<String>,
    applied_names: Vec<String>,
}

#[cfg(feature = "cuda")]
impl CachedH3Adapters {
    fn from_built(built: BuiltH3Adapters) -> Self {
        Self {
            lora_set: built.lora_set,
            pdd8_heads: built.pdd8_heads,
            adaln_layout: built.adaln_layout,
            adaln_tables: built.adaln_tables,
            pdd8_manifest_sha256: built.pdd8_manifest_sha256,
            applied_names: built.applied_names,
        }
    }

    fn to_built(&self) -> BuiltH3Adapters {
        BuiltH3Adapters {
            stack: H3AdapterStack::new(),
            lora_set: self.lora_set.clone(),
            pdd8_heads: self.pdd8_heads.clone(),
            adaln_layout: self.adaln_layout.clone(),
            adaln_tables: self.adaln_tables.clone(),
            pdd8_manifest_sha256: self.pdd8_manifest_sha256.clone(),
            applied_names: self.applied_names.clone(),
        }
    }
}

/// Resident GPU runner for `ModelFamily::MinimaxH3` (shared by `minimax-h3` and `orbit`) cached
/// across warm invokes.
#[cfg(feature = "cuda")]
pub(crate) struct WarmMinimaxH3Runner {
    engine: Arc<Engine>,
    model_cfg: MinimaxH3Config,
    pipeline: MinimaxH3Pipeline,
    video_encoder: Option<H3VaeEncoder>,
    video_decoder: H3ViTDecoder,
    audio_ctx: StepCtx,
    audio_vae: H3AudioVae,
    active_turbo: bool,
    active_vae_quant_policy: QuantPolicy,
    active_adapters: Vec<WarmAdapterKey>,
    adapters: CachedH3Adapters,
}

#[cfg(feature = "cuda")]
impl WarmMinimaxH3Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.video_decoder.clear_graph_state();
        self.pipeline.clear_cached_ctx();
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

#[cfg(feature = "cuda")]
fn minimax_h3_request_needs_video_encoder(req: &MinimaxH3Request) -> bool {
    req.first_frame.is_some()
        || req.last_frame.is_some()
        || req.guide_video.is_some()
        || req.references.iter().any(|r| r.kind != RefKind::Audio)
        || req.retake.as_ref().is_some_and(|r| r.source_video.is_some())
}

/// Live CUDA GPU execution entrypoint for `ModelFamily::MinimaxH3` (uncached convenience wrapper).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn run_minimax_h3_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3Request,
    checkpoints: &MinimaxH3Checkpoints,
    device: i32,
    vram_budget_bytes: u64,
    sidecar_path: &Path,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    dist: Option<Arc<ProcessGroup>>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    run_minimax_h3_gpu_pipeline_cached(
        request_id,
        req,
        checkpoints,
        None,
        device,
        &[device],
        None,
        vram_budget_bytes,
        Some(vram_budget_bytes),
        sidecar_path,
        &FaceIdentityBindings::default(),
        llm_cfg,
        llm_cache,
        dist,
        work_dir,
        cancel_flag,
        writer,
    )
}

/// Live CUDA GPU execution entrypoint for `ModelFamily::MinimaxH3` (and `orbit`) with unified
/// Guard invoked at the MiniMax-H3 GPU execution boundary: when `req.turbo == true`, at least one
/// PDD-8 overlay source (`pdd8_overlay_path`, `pdd8_overlay_bytes`, or `pdd8_checkpoint`) MUST be
/// bound so we never silently run the 8-step PDD-8 schedule on the un-distilled base model.
pub(crate) fn ensure_h3_turbo_overlay_present(
    req: &MinimaxH3Request,
    has_overlay_bytes: bool,
    has_pdd8_checkpoint: bool,
) -> Result<()> {
    if req.turbo
        && req.pdd8_overlay_path.is_none()
        && !has_overlay_bytes
        && !has_pdd8_checkpoint
    {
        return Err(Error::Config(
            "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                .into(),
        ));
    }
    Ok(())
}

/// [`ConstructionWarmCache`] residency reuse.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_minimax_h3_gpu_pipeline_cached<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3Request,
    checkpoints: &MinimaxH3Checkpoints,
    warm_cache: Option<&ConstructionWarmCache>,
    device: i32,
    target_devices: &[i32],
    ulysses_runtime: Option<Arc<UlyssesRuntime>>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    dist: Option<Arc<ProcessGroup>>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    use strassen::engine::EngineConfig;

    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        Error::Config("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
    })?;
    let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, req.target_trunk());

    // Resolve Video VAE & Audio VAE checkpoints upfront so the cache key is exact before allocation.
    let vae_ck = checkpoints
        .video_vae
        .as_ref()
        .or_else(|| {
            (primary_ck.header().component("vae").is_some()
                || primary_ck.header().component("video_vae").is_some())
            .then_some(primary_ck)
        })
        .ok_or_else(|| {
            Error::Config(
                "MiniMax-H3 GPU invoke missing required Video VAE checkpoint (`video_vae` / `vae` component)".into(),
            )
        })?;
    let vae_comp_name = if vae_ck.header().component("video_vae").is_some() {
        "video_vae"
    } else {
        "vae"
    };

    let audio_vae_ck = checkpoints
        .audio_vae
        .as_ref()
        .or_else(|| {
            primary_ck
                .header()
                .component("audio_vae")
                .is_some()
                .then_some(primary_ck)
        })
        .ok_or_else(|| {
            Error::Config(
                "MiniMax-H3 GPU invoke missing required `audio_vae` checkpoint component; refusing silent zero-audio fallback".into(),
            )
        })?;

    let quant_policy = QuantPolicy::auto();
    let dist_tag = dist.as_ref().map(|pg| (pg.rank(), pg.world_size()));
    let pdd8_sha = checkpoints
        .pdd8_checkpoint
        .as_ref()
        .map(|ck| ck.id().sha256.as_str());
    let plate = match (req.plate, checkpoints.plate_lora.as_deref()) {
        (Some(mode), Some(checkpoint)) => Some(BoundH3Plate {
            mode,
            checkpoint,
            primary: primary_ck,
        }),
        (Some(mode), None)
            if req
                .loras
                .iter()
                .any(|lora| lora.kind == H3AdapterKind::Plate(mode)) =>
        {
            None
        }
        (Some(mode), None) => {
            return Err(Error::Weights(format!(
                "missing H3 edit adapter for {}",
                mode.as_str()
            )));
        }
        (None, _) => None,
    };

    let plate_sha = plate.map(|p| p.checkpoint.id().sha256.as_str());
    let requested_adapters = minimax_h3_adapter_keys(
        effective_trunk,
        pdd8_sha,
        checkpoints.pdd8_overlay_bytes.as_deref(),
        plate_sha,
        req,
    );
    let warm_key = build_minimax_h3_warm_key(
        device,
        vram_budget_bytes,
        &primary_ck.id().sha256,
        trunk_name,
        effective_trunk,
        &vae_ck.id().sha256,
        vae_comp_name,
        &audio_vae_ck.id().sha256,
        pdd8_sha,
        checkpoints.pdd8_overlay_bytes.as_deref(),
        req,
        dist_tag,
        quant_policy.clone(),
    );

    ensure_h3_turbo_overlay_present(
        req,
        checkpoints.pdd8_overlay_bytes.is_some(),
        checkpoints.pdd8_checkpoint.is_some(),
    )?;

    let build_runtime_h3_adapters = |cfg: &MinimaxH3Config| -> Result<BuiltH3Adapters> {
        let (extracted_pdd8_bytes, extracted_adaln_layout) = if req.turbo
            && req.pdd8_overlay_path.is_none()
            && checkpoints.pdd8_overlay_bytes.is_none()
            && let Some(ref pdd8_ck) = checkpoints.pdd8_checkpoint
        {
            let (bytes, layout) = extract_pdd8_component_safetensors(pdd8_ck, effective_trunk)?;
            (Some(bytes), layout)
        } else {
            (None, None)
        };
        let effective_pdd8_bytes = checkpoints
            .pdd8_overlay_bytes
            .as_deref()
            .or(extracted_pdd8_bytes.as_deref());
        let mut built = build_h3_adapter_stack_for_trunk(
            req,
            effective_trunk,
            Some(cfg),
            effective_pdd8_bytes,
            None,
            extracted_adaln_layout,
            plate,
        )?;
        if !req.turbo && built.adaln_tables.is_none() {
            built.adaln_tables =
                load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, cfg)?;
        }
        if let Some(ref set) = built.lora_set
            && set.has_dora()
        {
            return Err(Error::Unsupported(
                "runtime MiniMax-H3 adapter contains DoRA magnitude requiring offline weight baking"
                    .into(),
            ));
        }
        Ok(built)
    };

    let cached = if let Some(cache) = warm_cache {
        let (hit, evicted_device) = cache.take_matching_or_evict(&warm_key);
        if let Some(ev_dev) = evicted_device {
            let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
        }
        hit
    } else {
        None
    };

    let mut warm = match cached {
        Some(WarmRunner::MinimaxH3(mut runner)) => {
            if runner.active_turbo != req.turbo || runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let pre_adapters = build_runtime_h3_adapters(&runner.model_cfg)?;
                runner.adapters = CachedH3Adapters::from_built(pre_adapters);
                runner.active_turbo = req.turbo;
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    turbo = req.turbo,
                    adapters = requested_adapters.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "MiniMax-H3 hot-swapped runtime adapters/PDD-8 on warm base runner (0 base weight reload)"
                );
            }
            let desired_vae_quant_policy = minimax_h3::video_vae::resolve_h3_vae_quant_policy(
                minimax_h3::video_vae::H3DecoderMode::Video3d,
                minimax_h3::video_vae::H3_VAE_INT8_MIN_TILE_TOKENS,
                req.profile,
                runner.engine.arch(),
            );
            if runner.active_vae_quant_policy != desired_vae_quant_policy {
                let v_dec_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&runner.engine),
                    Arc::clone(vae_ck),
                    vae_comp_name,
                    desired_vae_quant_policy.clone(),
                )?;
                runner.video_decoder =
                    H3ViTDecoder::load(H3ViTDecoderConfig::video_3d(), &v_dec_loader)
                        .map_err(|e| Error::Config(format!("H3ViTDecoder::load failed: {e}")))?;
                runner.active_vae_quant_policy = desired_vae_quant_policy;
            }
            *runner
        }
        _ => {
            let _ = send_stage_frame(writer, request_id, &format!("loading transformer on GPU {device}"));
            let comp = primary_ck
                .component(trunk_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let cfg =
                MinimaxH3Config::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;
            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(primary_ck),
                trunk_name,
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);

            let mut pre_adapters = build_runtime_h3_adapters(&cfg)?;
            let (weights, validated_loras) =
                MinimaxH3Weights::load_with_loras(&cfg, &loader, pre_adapters.lora_set.take())?;
            pre_adapters.lora_set = validated_loras;
            let mut pipeline = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, true);
            if let Some(ref pg) = dist {
                pipeline = pipeline.with_dist(Arc::clone(pg));
            }

            let _ = send_stage_frame(writer, request_id, &format!("loading video decoder on GPU {device}"));
            let vae_quant_policy = minimax_h3::video_vae::resolve_h3_vae_quant_policy(
                minimax_h3::video_vae::H3DecoderMode::Video3d,
                minimax_h3::video_vae::H3_VAE_INT8_MIN_TILE_TOKENS,
                req.profile,
                engine.arch(),
            );
            let v_dec_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(vae_ck),
                vae_comp_name,
                vae_quant_policy.clone(),
            )?;
            let video_decoder = H3ViTDecoder::load(H3ViTDecoderConfig::video_3d(), &v_dec_loader)
                .map_err(|e| Error::Config(format!("H3ViTDecoder::load failed: {e}")))?;

            let _ = send_stage_frame(writer, request_id, &format!("loading audio decoder on GPU {device}"));
            let audio_ctx = build_audio_vae_step_ctx(&engine)?;
            let audio_vae = load_audio_vae_from_checkpoint(audio_vae_ck, &audio_ctx)?;

            WarmMinimaxH3Runner {
                engine,
                model_cfg: cfg,
                pipeline,
                video_encoder: None,
                video_decoder,
                audio_ctx,
                audio_vae,
                active_turbo: req.turbo,
                active_vae_quant_policy: vae_quant_policy,
                active_adapters: requested_adapters.clone(),
                adapters: CachedH3Adapters::from_built(pre_adapters),
            }
        }
    };

    let plate_adapter = plate
        .map(|plate| plate.receipt(warm.adapters.lora_set.as_deref()))
        .transpose()?;

    // Lazily load `H3VaeEncoder` ONLY when the request supplies visual conditioning inputs.
    if minimax_h3_request_needs_video_encoder(req) && warm.video_encoder.is_none() {
        let v_enc_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(&warm.engine),
            Arc::clone(vae_ck),
            vae_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let video_encoder = H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &v_enc_loader)
            .map_err(|e| Error::Config(format!("H3VaeEncoder::load failed: {e}")))?;
        warm.video_encoder = Some(video_encoder);
    }

    // Lazily load `SteppeH3VideoPipeline` ONLY when Steppe upscaling is requested on this call.
    let steppe_pipeline = if req.steppe_upscale.is_some() {
        let steppe_ck = checkpoints.latent_upscaler.as_ref().ok_or_else(|| {
            Error::Config(
                "Steppe-H3-Video upscaling requested, but no `latent_upscaler` checkpoint containing `steppe-h3-video` weights is loaded".into(),
            )
        })?;
        let steppe_comp_name = ["upscaler", "transformer", "latent_upscaler", "model"]
            .into_iter()
            .find(|name| {
                steppe_ck
                    .header()
                    .component(name)
                    .is_some_and(looks_like_steppe_h3_video_component)
            })
            .map(str::to_owned)
            .or_else(|| {
                steppe_ck
                    .header()
                    .components()
                    .iter()
                    .find(|c| looks_like_steppe_h3_video_component(c))
                    .map(|c| c.name.clone())
            })
            .ok_or_else(|| {
                Error::Config(
                    "loaded `latent_upscaler` checkpoint does not contain a `steppe-h3-video` component".into(),
                )
            })?;
        let steppe_comp = steppe_ck
            .component(&steppe_comp_name)
            .map_err(|e| Error::Weights(e.to_string()))?;
        let steppe_cfg = SteppeH3VideoConfig::from_component(steppe_comp)
            .map_err(|e| Error::Config(format!("SteppeH3VideoConfig::from_component failed: {e}")))?;
        let steppe_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(&warm.engine),
            Arc::clone(steppe_ck),
            &steppe_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let steppe_model = SteppeH3VideoTransformer::load(steppe_cfg, &steppe_loader)
            .map_err(|e| Error::Config(format!("SteppeH3VideoTransformer::load failed: {e}")))?;
        Some(SteppeH3VideoPipeline::new(
            Arc::clone(&warm.engine),
            steppe_model,
        ))
    } else {
        None
    };

    // Register the active engine (including freshly built cold runners) while held out of
    // `warm_cache` so `ensure_vram_for_llm_load` and `LlmClientCheckout::drop` account for its
    // live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard =
        llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&warm.engine)));

    let multi_gpu_cfg = if target_devices.len() > 1 {
        ulysses_runtime.map(|rt| H3MultiGpuConfig {
            target_devices,
            ulysses_runtime: rt,
            primary_ck: Arc::clone(primary_ck),
            trunk_name,
            vram_budget_bytes,
            vram_cap_bytes,
            sidecar_path,
            quant_policy: QuantPolicy::auto(),
            requested_adapters: requested_adapters.clone(),
            turbo: req.turbo,
        })
    } else {
        warm.pipeline.set_dist(dist);
        None
    };

    let res = execute_minimax_h3_with_components_inner(
        request_id,
        req,
        &mut warm.pipeline,
        warm.video_encoder.as_ref(),
        Some(&mut warm.video_decoder),
        Some(&warm.audio_vae),
        &warm.audio_ctx,
        face_identity_bindings,
        llm_cfg,
        llm_cache,
        checkpoints.pdd8_overlay_bytes.as_deref(),
        Some(warm.adapters.to_built()),
        false,
        steppe_pipeline.as_ref(),
        multi_gpu_cfg.as_ref(),
        work_dir,
        cancel_flag,
        writer,
    )
    .map(|mut out| {
        if !out.cancelled {
            out.plate_adapter = plate_adapter;
        }
        if let Some((used, _)) = warm.engine.mem_info() {
            out.peak_vram_bytes = out.peak_vram_bytes.max(used);
        }
        out
    });

    if res.is_ok()
        && let Some(cache) = warm_cache
    {
        cache.insert(warm_key, WarmRunner::MinimaxH3(Box::new(warm)));
    }
    res
}

// ============================================================================
// Internal Parsing, Media Decoding, Resizing, & Conditioning Helpers
// ============================================================================

#[derive(Clone, Copy)]
enum MediaKindHint {
    Image,
    Video,
    Audio,
    Binary,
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
    // `resolve_canvas_size(aspect_w, aspect_h)` returns `(height, width)`; swap to `(width, height)`.
    let (rh, rw) = resolve_canvas_size(w, h).map_err(|e| e.to_string())?;
    Ok((rw, rh))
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
        MediaSource::Path(p) => format!("path:{}", p.to_string_lossy()),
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
    inputs_map: &BTreeMap<String, PathBuf>,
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

    let source = if let Some(fkey) = inputs_field_key
        && let Some(path) = inputs_map.get(fkey)
    {
        MediaSource::Path(path.clone())
    } else {
        let dedicated = match ref_kind {
            RefKind::Image => obj.get("image"),
            RefKind::Video => obj.get("video"),
            RefKind::Audio => obj.get("audio"),
        }
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("file").filter(|v| !v.is_null()));
        match dedicated {
            Some(sub) => parse_media_source(sub, hint, inputs_map)?,
            None => parse_media_source(item, hint, inputs_map)?,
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
        voice_val
            .map(|v| parse_media_source(v, MediaKindHint::Audio, inputs_map))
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

fn parse_media_source(
    value: &Value,
    hint: MediaKindHint,
    inputs_map: &BTreeMap<String, PathBuf>,
) -> std::result::Result<MediaSource, String> {
        if let Some(s) = value.as_str() {
            if s.trim().is_empty() {
                return Err("media path/asset_ref must not be empty".into());
            }
            let resolved = crate::media_io::resolve_media_input_path(
                Path::new(s),
                Some(inputs_map),
                None,
            );
            return Ok(MediaSource::Path(resolved));
        }
    let obj = value
        .as_object()
        .ok_or_else(|| "media reference must be a path string or JSON object".to_owned())?;

    if let Some(b64) = obj.get("rgb_base64").and_then(Value::as_str) {
        let width = obj
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "inline image with `rgb_base64` requires integer `width`".to_owned())?;
        let height = obj
            .get("height")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "inline image with `rgb_base64` requires integer `height`".to_owned())?;
        let rgb = decode_base64(b64).map_err(|e| format!("invalid `rgb_base64`: {e}"))?;
        let expected = (width as usize) * (height as usize) * 3;
        if rgb.len() != expected {
            return Err(format!(
                "inline `rgb_base64` byte len ({}) != {width}x{height}x3 ({expected})",
                rgb.len()
            ));
        }
        return Ok(MediaSource::InlineRgb { width, height, rgb });
    }

    if let Some(frames_arr) = obj.get("frames").and_then(Value::as_array) {
        if frames_arr.is_empty() {
            return Err("inline video `frames` array must not be empty".into());
        }
        let mut width = 0u32;
        let mut height = 0u32;
        let mut all_rgb = Vec::new();
        for (idx, f_val) in frames_arr.iter().enumerate() {
            let MediaSource::InlineRgb {
                width: fw,
                height: fh,
                rgb,
            } = parse_media_source(f_val, MediaKindHint::Image, inputs_map)?
            else {
                return Err("inline video `frames` entries must contain `rgb_base64`".into());
            };
            if idx == 0 {
                width = fw;
                height = fh;
            } else if fw != width || fh != height {
                return Err("all frames in an inline video must share identical dimensions".into());
            }
            all_rgb.extend_from_slice(&rgb);
        }
        let fps = obj
            .get("fps")
            .or_else(|| obj.get("source_fps"))
            .and_then(Value::as_f64)
            .unwrap_or(f64::from(H3_FPS));
        let audio_stereo = parse_inline_stereo_audio(obj)?;
        return Ok(MediaSource::InlineVideo {
            width,
            height,
            rgb_frames: all_rgb,
            num_frames: frames_arr.len(),
            fps,
            audio_stereo,
        });
    }

    if matches!(hint, MediaKindHint::Audio)
        && let Some((left, right)) = parse_inline_stereo_audio(obj)?
    {
        let sr = obj
            .get("sample_rate")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(H3_AUDIO_SAMPLING_RATE);
        return Ok(MediaSource::InlineAudio {
            left,
            right,
            sample_rate: sr,
        });
    }

    if let Some(b64) = obj
        .get("bytes_base64")
        .or_else(|| obj.get("safetensors_base64"))
        .and_then(Value::as_str)
    {
        let raw = decode_base64(b64).map_err(|e| format!("invalid base64 bytes: {e}"))?;
        return Ok(MediaSource::InlineBytes(raw));
    }

    let path_str = obj
        .get("path")
        .or_else(|| obj.get("asset_ref"))
        .or_else(|| obj.get("sha256"))
        .or_else(|| obj.get("digest"))
        .or_else(|| obj.get("file"))
        .or_else(|| obj.get("url"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| match hint {
            MediaKindHint::Binary => {
                "binary source requires `path`, `asset_ref`, `sha256`, `digest`, or `safetensors_base64`".to_owned()
            }
            _ => "media object requires `path`, `asset_ref`, `sha256`, `digest`, `file`, `rgb_base64`, or `frames`".to_owned(),
        })?;
    let resolved = crate::media_io::resolve_media_input_path(
        Path::new(path_str),
        Some(inputs_map),
        None,
    );
    Ok(MediaSource::Path(resolved))
}

type StereoPcmF32 = (Vec<f32>, Vec<f32>);

fn parse_inline_stereo_audio(
    obj: &serde_json::Map<String, Value>,
) -> std::result::Result<Option<StereoPcmF32>, String> {
    let Some(left_arr) = obj.get("pcm_left").and_then(Value::as_array) else {
        return Ok(None);
    };
    let left: Vec<f32> = left_arr
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| "`pcm_left` entries must be numbers".to_owned())
        })
        .collect::<std::result::Result<_, _>>()?;
    let right = if let Some(right_arr) = obj.get("pcm_right").and_then(Value::as_array) {
        right_arr
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| "`pcm_right` entries must be numbers".to_owned())
            })
            .collect::<std::result::Result<_, _>>()?
    } else {
        left.clone()
    };
    if left.len() != right.len() {
        return Err("`pcm_left` and `pcm_right` must have equal length".into());
    }
    Ok(Some((left, right)))
}

fn parse_continuation_request(
    val: &Value,
    inputs_map: &BTreeMap<String, PathBuf>,
) -> std::result::Result<ContinuationRequest, String> {
    if val.is_string() {
        let source = parse_media_source(val, MediaKindHint::Binary, inputs_map)?;
        return Ok(ContinuationRequest {
            source,
            carry_frames: 22,
            carry_audio: true,
        });
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "`continuation`/`av_context` must be a path string or JSON object".to_owned())?;
    let source = if let Some(inner) = obj.get("av_context").or_else(|| obj.get("context")) {
        parse_media_source(inner, MediaKindHint::Binary, inputs_map)?
    } else {
        parse_media_source(val, MediaKindHint::Binary, inputs_map)?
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

fn parse_retake_request(
    val: &Value,
    fallback_video: Option<&MediaSource>,
    inputs_map: &BTreeMap<String, PathBuf>,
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
        .map(|v| parse_media_source(v, MediaKindHint::Video, inputs_map))
        .transpose()?
        .or_else(|| fallback_video.cloned());
    let suffix_context = obj
        .get("suffix_av_context")
        .or_else(|| obj.get("suffix"))
        .filter(|v| !v.is_null())
        .map(|v| parse_media_source(v, MediaKindHint::Binary, inputs_map))
        .transpose()?;
    Ok(RetakeRequest {
        start_s,
        end_s,
        source_video,
        suffix_context,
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

fn parse_lora_entry(
    val: &Value,
    idx: usize,
    plate: Option<PlateMode>,
) -> std::result::Result<H3LoraRequest, String> {
    if let Some(s) = val.as_str() {
        return Ok(H3LoraRequest {
            name: format!("lora-{idx}"),
            path: Some(PathBuf::from(s)),
            model_ref: None,
            strength: 1.0,
            kind: H3AdapterKind::User,
        });
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "each `loras` entry must be a string or object".to_owned())?;
    let path = obj
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let model_ref = obj
        .get("ref")
        .or_else(|| obj.get("model_ref"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| model_ref.clone())
        .or_else(|| {
            path.as_ref()
                .and_then(|p| p.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| format!("lora-{idx}"));
    let strength = obj
        .get("strength")
        .or_else(|| obj.get("scale"))
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    if !strength.is_finite() || strength < 0.0 || strength > 4.0 {
        return Err(format!(
            "LoRA {name:?} strength ({strength}) must be finite and in 0.0..=4.0"
        ));
    }
    let kind = match obj.get("kind").and_then(Value::as_str) {
        Some("pdd8_turbo") | Some("turbo") => H3AdapterKind::Pdd8Turbo,
        Some("orb360") => H3AdapterKind::Orb360,
        Some("regenerate_2k") => H3AdapterKind::Regenerate2k,
        Some("plate") => H3AdapterKind::Plate(
            plate.ok_or_else(|| "LoRA with kind=`plate` requires request `plate` mode".to_owned())?,
        ),
        Some("user") | None => H3AdapterKind::User,
        Some(other) => {
            if let Ok(pm) = PlateMode::parse(other) {
                H3AdapterKind::Plate(pm)
            } else {
                return Err(format!("unsupported LoRA kind {other:?}"));
            }
        }
    };
    Ok(H3LoraRequest {
        name,
        path,
        model_ref,
        strength,
        kind,
    })
}

fn read_media_raw_bytes(src: &MediaSource) -> Result<Vec<u8>> {
    match src {
        MediaSource::Path(p) => fs::read(p).map_err(|e| {
            Error::Config(format!("failed to read media file {}: {e}", p.display()))
        }),
        MediaSource::InlineBytes(b) => Ok(b.clone()),
        _ => Err(Error::Config(
            "expected binary file path or inline bytes for AVContext v3".into(),
        )),
    }
}

/// Compute a Ref2VA image reference's aspect-preserving 32px-grid dimensions bounded by H3's
/// canvas envelope (`resolve_canvas_size`: short edge `768`, max pixels `768 * 1344`), without
/// upscaling small inputs that already fit within the resolved canvas.
fn resolve_reference_image_grid(raw_w: u32, raw_h: u32) -> Result<(u32, u32)> {
    if raw_w == 0 || raw_h == 0 {
        return Err(Error::Config(format!(
            "reference image must have positive dimensions, got {raw_w}x{raw_h}"
        )));
    }
    let (cw, ch) = within_ratio(raw_w, raw_h);
    let (canvas_h, canvas_w) = resolve_canvas_size(f64::from(cw), f64::from(ch))
        .map_err(|e| Error::Config(format!("invalid reference image geometry: {e}")))?;
    if cw <= canvas_w && ch <= canvas_h {
        Ok((snap_to_32(cw), snap_to_32(ch)))
    } else {
        Ok((canvas_w, canvas_h))
    }
}

/// Center-crop an RGB8 frame to `within_ratio(src_w, src_h)` when its aspect ratio exceeds 4:1,
/// then uniformly cover-scale and center-crop to `(dst_w, dst_h)` without stretching.
fn fit_within_ratio_and_cover_rgb8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    let (cw, ch) = within_ratio(src_w, src_h);
    if cw != src_w || ch != src_h {
        let cropped = strassen_media::resize::center_crop_rgb_u8(src, src_w, src_h, cw, ch)
            .map_err(|e| Error::Config(format!("center-crop to 4:1 aspect failed: {e}")))?;
        Ok(fit_cover_center_crop_rgb8(&cropped, cw, ch, dst_w, dst_h))
    } else {
        Ok(fit_cover_center_crop_rgb8(src, src_w, src_h, dst_w, dst_h))
    }
}

fn decode_reference_media(
    r: &H3ReferenceInput,
    target_width: u32,
    target_height: u32,
) -> Result<DecodedRefMedia> {
    match r.kind {
        RefKind::Image => {
            let (raw_w, raw_h, raw_rgb) = decode_image_source(&r.source)?;
            let (grid_w, grid_h) = resolve_reference_image_grid(raw_w, raw_h)?;
            let rgb = fit_within_ratio_and_cover_rgb8(&raw_rgb, raw_w, raw_h, grid_w, grid_h)?;
            Ok(DecodedRefMedia {
                kind: RefKind::Image,
                width: grid_w,
                height: grid_h,
                num_frames: 1,
                fps: f64::from(H3_FPS),
                rgb_frames: rgb,
                audio_stereo: None,
            })
        }
        RefKind::Video => decode_video_source(
            &r.source,
            target_width,
            target_height,
            false,
            r.has_audio.unwrap_or(false),
        ),
        RefKind::Audio => {
            let (left, right) = decode_audio_source(&r.source)?;
            Ok(DecodedRefMedia {
                kind: RefKind::Audio,
                width: 0,
                height: 0,
                num_frames: 0,
                fps: f64::from(H3_FPS),
                rgb_frames: Vec::new(),
                audio_stereo: Some((left, right)),
            })
        }
    }
}

fn decode_and_resize_image(src: &MediaSource, target_w: u32, target_h: u32) -> Result<LlmRgbImage> {
    if target_w == 0 || target_h == 0 {
        return Err(Error::Config(format!(
            "target image dimensions must be positive, got {target_w}x{target_h}"
        )));
    }
    let (w, h, rgb) = decode_image_source(src)?;
    let resized = fit_cover_center_crop_rgb8(&rgb, w, h, target_w, target_h);
    LlmRgbImage::new(target_w, target_h, resized)
}

fn decode_image_source(src: &MediaSource) -> Result<(u32, u32, Vec<u8>)> {
    match src {
        MediaSource::InlineRgb { width, height, rgb } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| Error::Config("inline RGB dimensions overflow".into()))?;
            if *width == 0 || *height == 0 || rgb.len() != expected {
                return Err(Error::Config(format!(
                    "inline RGB image invalid dims {width}x{height} for {} bytes",
                    rgb.len()
                )));
            }
            Ok((*width, *height, rgb.clone()))
        }
        MediaSource::Path(path) => {
            let (w, h, rgba) = strassen_media::image::decode_image_file_rgba(path).map_err(|e| {
                Error::Config(format!("failed to decode image {}: {e}", path.display()))
            })?;
            Ok((w, h, composite_rgba_over_white(&rgba)))
        }
        _ => Err(Error::Config(
            "image reference must be an image file path or inline RGB buffer".into(),
        )),
    }
}

/// Convert packed RGBA8 to RGB8, alpha-compositing any pixel with `alpha < 255` onto pure
/// white `[255, 255, 255]` (`out = (rgb * a + 255 * (255 - a) + 127) / 255`).
/// Opaque pixels (`alpha == 255`) remain bit-identical.
fn composite_rgba_over_white(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.as_chunks::<4>().0 {
        let a = u16::from(px[3]);
        if a == 255 {
            rgb.extend_from_slice(&px[..3]);
        } else {
            let inv = 255 - a;
            rgb.push(((u16::from(px[0]) * a + 255 * inv + 127) / 255) as u8);
            rgb.push(((u16::from(px[1]) * a + 255 * inv + 127) / 255) as u8);
            rgb.push(((u16::from(px[2]) * a + 255 * inv + 127) / 255) as u8);
        }
    }
    rgb
}

fn resolve_video_source_grid(
    src_w: u32,
    src_h: u32,
    target_width: u32,
    target_height: u32,
    is_guide: bool,
) -> Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(Error::Config(format!(
            "video source must have positive dimensions, got {src_w}x{src_h}"
        )));
    }
    if is_guide {
        if target_width == 0 || target_height == 0 {
            return Err(Error::Config(format!(
                "plate guide video target must have positive dimensions, got {target_width}x{target_height}"
            )));
        }
        // Plate guide videos align 1:1 with the render's target spatial grid.
        Ok((target_width, target_height))
    } else if src_w <= 64 && src_h <= 64 {
        // Keep tiny synthetic test videos at their own aspect-preserving 32px-snapped size
        // without upscaling them to full H3 `motion_size` canvases.
        let (cw, ch) = within_ratio(src_w, src_h);
        Ok((snap_to_32(cw), snap_to_32(ch)))
    } else {
        // Public Ref2VA video references use Cozy Cut 1 `clip_size(src_w, src_h, false)`
        // (`motion_size` of the source clip's own aspect canvas), matching `official.py:709`.
        let (mh, mw) = clip_size(src_w, src_h, false)
            .map_err(|e| Error::Config(format!("invalid reference video geometry: {e}")))?;
        Ok((mw, mh))
    }
}

fn fit_video_frames_rgb8(
    raw_frames: &[u8],
    num_frames: usize,
    src_size: (u32, u32),
    dst_size: (u32, u32),
    is_guide: bool,
) -> Result<Vec<u8>> {
    let (src_w, src_h) = src_size;
    let (dst_w, dst_h) = dst_size;
    let src_frame_len = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("video frame dimensions overflow".into()))?;
    let expected_len = num_frames
        .checked_mul(src_frame_len)
        .ok_or_else(|| Error::Config("video buffer length overflow".into()))?;
    if raw_frames.len() != expected_len {
        return Err(Error::Config(format!(
            "video RGB buffer length {} != expected {} ({num_frames} frames of {src_w}x{src_h}x3)",
            raw_frames.len(),
            expected_len
        )));
    }
    let dst_frame_len = (dst_w as usize) * (dst_h as usize) * 3;
    let mut resized = Vec::with_capacity(num_frames * dst_frame_len);
    for f in 0..num_frames {
        let slice = &raw_frames[f * src_frame_len..(f + 1) * src_frame_len];
        let fitted = if is_guide {
            fit_cover_center_crop_rgb8(slice, src_w, src_h, dst_w, dst_h)
        } else {
            fit_within_ratio_and_cover_rgb8(slice, src_w, src_h, dst_w, dst_h)?
        };
        resized.extend_from_slice(&fitted);
    }
    Ok(resized)
}

fn decode_video_source(
    src: &MediaSource,
    target_width: u32,
    target_height: u32,
    is_guide: bool,
    include_audio: bool,
) -> Result<DecodedRefMedia> {
    match src {
        MediaSource::InlineVideo {
            width,
            height,
            rgb_frames,
            num_frames,
            fps,
            audio_stereo,
        } => {
            let (dst_w, dst_h) =
                resolve_video_source_grid(*width, *height, target_width, target_height, is_guide)?;
            let resized = fit_video_frames_rgb8(
                rgb_frames,
                *num_frames,
                (*width, *height),
                (dst_w, dst_h),
                is_guide,
            )?;
            Ok(DecodedRefMedia {
                kind: RefKind::Video,
                width: dst_w,
                height: dst_h,
                num_frames: *num_frames,
                fps: *fps,
                rgb_frames: resized,
                audio_stereo: if include_audio {
                    audio_stereo.clone()
                } else {
                    None
                },
            })
        }
        MediaSource::Path(path) => {
            let probe = Mp4Reader::probe(path).map_err(|e| {
                Error::Config(format!("Mp4Reader::probe {} failed: {e}", path.display()))
            })?;
            let decoded = Mp4Reader::read_video_frames_rgb8(path, 0, None).map_err(|e| {
                Error::Config(format!(
                    "Mp4Reader video decode {} failed: {e}",
                    path.display()
                ))
            })?;
            let (dst_w, dst_h) = resolve_video_source_grid(
                decoded.width,
                decoded.height,
                target_width,
                target_height,
                is_guide,
            )?;
            let resized = fit_video_frames_rgb8(
                &decoded.data,
                decoded.frame_count,
                (decoded.width, decoded.height),
                (dst_w, dst_h),
                is_guide,
            )?;
            let audio_stereo = if include_audio && probe.has_audio {
                let aud =
                    Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                        .map_err(|e| {
                            Error::Config(format!("Mp4Reader audio decode failed: {e}"))
                        })?;
                Some((aud.left, aud.right))
            } else {
                None
            };
            Ok(DecodedRefMedia {
                kind: RefKind::Video,
                width: dst_w,
                height: dst_h,
                num_frames: decoded.frame_count,
                fps: probe.fps().max(1.0),
                rgb_frames: resized,
                audio_stereo,
            })
        }
        _ => Err(Error::Config(
            "video reference must be a video file path or inline video frames".into(),
        )),
    }
}

fn decode_audio_source(src: &MediaSource) -> Result<(Vec<f32>, Vec<f32>)> {
    match src {
        MediaSource::InlineAudio { left, right, .. } => Ok((left.clone(), right.clone())),
        MediaSource::Path(path) => {
            let raw = fs::read(path).map_err(|e| {
                Error::Config(format!("failed to read audio file {}: {e}", path.display()))
            })?;
            if let Some(wav) = try_decode_wav_stereo_f32(&raw) {
                return Ok(wav);
            }
            let aud = Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                .map_err(|e| Error::Config(format!("audio decode {} failed: {e}", path.display())))?;
            Ok((aud.left, aud.right))
        }
        _ => Err(Error::Config(
            "audio reference must be an audio file path or inline stereo PCM".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_visual_condition_latents(
    encoder: Option<&H3VaeEncoder>,
    ctx: &StepCtx,
    rgb_frames: &[u8],
    num_frames: usize,
    height: u32,
    width: u32,
    v_channels: usize,
    allow_synthetic_fallbacks: bool,
) -> Result<([usize; 5], Vec<f32>)> {
    let ncthw = normalize_rgb8_frames_to_ncthw(rgb_frames, num_frames, height as usize, width as usize)
        .map_err(|e| Error::Config(format!("normalize_rgb8_frames_to_ncthw failed: {e}")))?;
    if let Some(enc) = encoder {
        let shape = [1, 3, num_frames, height as usize, width as usize];
        let x = if ctx.engine().is_cuda() {
            ctx.from_host_f32_as_bf16(&ncthw, shape)?
        } else {
            ctx.from_host_f32(&ncthw, shape)?
        };
        let z = enc
            .encode_condition(ctx, &x, true, Some(CONDITION_POSTERIOR_SEED))
            .map_err(|e| Error::Config(format!("H3VaeEncoder::encode_condition failed: {e}")))?;
        let shape = [z.dim(0)?, z.dim(1)?, z.dim(2)?, z.dim(3)?, z.dim(4)?];
        let vals = ctx.to_host_f32(&z.contiguous(ctx)?)?;
        return Ok((shape, vals));
    }
    if !allow_synthetic_fallbacks {
        return Err(Error::Config(
            "MiniMax-H3 visual reference encoding requires loaded `H3VaeEncoder` weights; refusing synthetic latent placeholder".into(),
        ));
    }

    // Deterministic latent projection for synthetic CPU tests without full 703-tensor VAE weights.
    let f_lat = if num_frames <= 1 {
        1usize
    } else {
        clip_latent_frames(num_frames as u32).unwrap_or(2) as usize
    };
    let h_lat = (height / H3_VAE_SPATIAL_COMPRESSION).max(2) as usize;
    let w_lat = (width / H3_VAE_SPATIAL_COMPRESSION).max(2) as usize;
    let total = v_channels * f_lat * h_lat * w_lat;
    let mut out = vec![0.0f32; total];
    let stride = ncthw.len().max(1);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = ncthw[(i * 7) % stride] * 0.1;
    }
    Ok(([1, v_channels, f_lat, h_lat, w_lat], out))
}

/// Trim trailing Conv1d / AAC-padding latent ticks evenly across BOTH stereo channels
/// (`[0..target_ticks]` for L and `[src_ticks..src_ticks + target_ticks]` for R) so real MP4
/// guide soundtracks align cleanly with `target_ticks` without channel drift.
fn trim_stereo_audio_latent_ticks(
    rows: Vec<f32>,
    a_channels: usize,
    target_ticks: usize,
) -> Vec<f32> {
    let stereo_channels = H3_AUDIO_CHANNELS as usize;
    if a_channels == 0 || stereo_channels == 0 {
        return rows;
    }
    let stereo_stride = stereo_channels * a_channels;
    if !rows.len().is_multiple_of(stereo_stride) {
        return rows;
    }
    let src_ticks = rows.len() / stereo_stride;
    if src_ticks <= target_ticks {
        return rows;
    }
    let mut trimmed = Vec::with_capacity(stereo_channels * target_ticks * a_channels);
    for ch in 0..stereo_channels {
        let start = ch * src_ticks * a_channels;
        let end = start + target_ticks * a_channels;
        trimmed.extend_from_slice(&rows[start..end]);
    }
    trimmed
}

fn encode_audio_condition_rows(
    audio_vae: Option<&H3AudioVae>,
    ctx: &StepCtx,
    left: &[f32],
    right: &[f32],
    a_channels: usize,
    allow_synthetic_fallbacks: bool,
) -> Result<Vec<f32>> {
    let n_samples = left.len().min(right.len());
    if let Some(avae) = audio_vae {
        let hop = avae.config().hop_length();
        let padded = n_samples.max(hop).div_ceil(hop) * hop;
        let mut stereo = vec![0.0f32; 2 * padded];
        stereo[..n_samples].copy_from_slice(&left[..n_samples]);
        stereo[padded..padded + n_samples].copy_from_slice(&right[..n_samples]);
        ctx.begin_step();
        let encoded = ctx.scope(|s| {
            let pcm = s.from_host_f32(&stereo, [2, padded])?;
            let packed = avae
                .encode_stereo(s, &pcm)
                .map_err(|e| Error::Config(format!("H3AudioVae::encode_stereo failed: {e}")))?;
            s.to_host_f32(&packed)
        });
        ctx.begin_step();
        return encoded;
    }
    if !allow_synthetic_fallbacks {
        return Err(Error::Config(
            "MiniMax-H3 audio reference encoding requires loaded `H3AudioVae` weights; refusing synthetic audio placeholder".into(),
        ));
    }

    // Fallback when no audio VAE weights are loaded (synthetic tests only).
    let n_aud = (n_samples / 800).max(1);
    let mut out = vec![0.0f32; (H3_AUDIO_CHANNELS as usize) * n_aud * a_channels];
    for i in 0..out.len() {
        let s = if i < out.len() / 2 {
            left.get(i % n_samples.max(1)).copied().unwrap_or(0.0)
        } else {
            right.get(i % n_samples.max(1)).copied().unwrap_or(0.0)
        };
        out[i] = s * 0.1;
    }
    Ok(out)
}

fn synthesize_rgb8_frames_from_latents(
    latents: &[f32],
    num_frames: usize,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut rgb = vec![0u8; num_frames * h * w * 3];
    let n = latents.len().max(1);
    for f in 0..num_frames {
        let base_r = ((latents[f % n].tanh() * 0.5 + 0.5) * 200.0) as u8;
        let base_g = ((latents[(f * 3 + 1) % n].tanh() * 0.5 + 0.5) * 200.0) as u8;
        let base_b = ((latents[(f * 5 + 2) % n].tanh() * 0.5 + 0.5) * 200.0) as u8;
        let frame_off = f * h * w * 3;
        for y in 0..h {
            let gy = ((y * 55) / h.max(1)) as u8;
            for x in 0..w {
                let gx = ((x * 55) / w.max(1)) as u8;
                let off = frame_off + (y * w + x) * 3;
                rgb[off] = base_r.saturating_add(gx);
                rgb[off + 1] = base_g.saturating_add(gy);
                rgb[off + 2] = base_b.saturating_add((gx + gy) / 2);
            }
        }
    }
    rgb
}

fn snap_to_32(v: u32) -> u32 {
    strassen_media::aspect::snap_to_multiple(v, H3_CANVAS_MULTIPLE)
}

/// Bilinear RGB8 image resize (`src_w x src_h` -> `dst_w x dst_h`).
pub fn resize_rgb8(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    strassen_media::resize::resize_bilinear_rgb8(
        src,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        strassen_media::resize::RoundingMode::HalfAwayFromZero,
    )
    .expect("validated bilinear RGB8 resize dimensions")
}

/// Uniformly scale an RGB8 image (`src_w x src_h`) to cover `(dst_w, dst_h)` without aspect-ratio
/// distortion, then center-crop to exact `(dst_w, dst_h)` (matching `official.py::_fitted`).
pub fn fit_cover_center_crop_rgb8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    assert!(
        src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0,
        "fit_cover_center_crop_rgb8 requires positive dimensions: {src_w}x{src_h} -> {dst_w}x{dst_h}"
    );
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let scale = (f64::from(dst_w) / f64::from(src_w)).max(f64::from(dst_h) / f64::from(src_h));
    let rw = dst_w.max((f64::from(src_w) * scale).round() as u32);
    let rh = dst_h.max((f64::from(src_h) * scale).round() as u32);
    let resized = resize_rgb8(src, src_w, src_h, rw, rh);
    if rw == dst_w && rh == dst_h {
        return resized;
    }
    strassen_media::resize::center_crop_rgb_u8(&resized, rw, rh, dst_w, dst_h)
        .expect("validated cover resize dimensions for center crop")
}

fn cancelled_h3_output(req: &MinimaxH3Request) -> MinimaxH3Output {
    MinimaxH3Output {
        mp4_bytes: Vec::new(),
        width: req.width,
        height: req.height,
        num_frames: req.num_frames,
        fps: H3_FPS,
        duration_s: 0.0,
        av_context_safetensors: None,
        av_context_provenance: None,
        effective_prompt: req.effective_prompt.clone(),
        plate_mode: req.plate,
        plate_adapter: None,
        turbo: req.turbo,
        steps: req.steps,
        seed: req.seed,
        adapter_names: Vec::new(),
        peak_vram_bytes: 0,
        cancelled: true,
        used_ffmpeg_mux: false,
        warnings: req.warnings.clone(),
        upscale_resolution: None,
        upscale_strength: None,
    }
}

/// Write a `minimax-h3` video artifact (`attempt:<id>/video/0` -> `<spool>/video-0`, `video/mp4`),
/// optional `AVContext` v3 sidecar (`<spool>/tensor-av_context.safetensors`), and `result.canonical`
/// matching Engine's exact `device_executor::read_result` + `spool_name` custody contract.
pub fn write_minimax_h3_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    out: &MinimaxH3Output,
) -> std::io::Result<(executor_api::ResultRef, Vec<executor_api::Output>)> {
    use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
    use tensorfs::sha256::hex_digest;

    crate::server::validate_spool_dir_pub(&invoke.spool)?;

    let video_size = out.mp4_bytes.len() as u64;
    let ctx_size = out
        .av_context_safetensors
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let total_bytes = video_size.saturating_add(ctx_size);
    if invoke.max_output_bytes > 0 && total_bytes > invoke.max_output_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "encoded video+av_context bytes ({total_bytes}) exceed max_output_bytes ({})",
                invoke.max_output_bytes
            ),
        ));
    }

    let video_asset_ref = format!("attempt:{}/video/0", invoke.request_id);
    let video_file = invoke.spool.join("video-0");
    crate::server::write_spool_file_checked_pub(&video_file, &out.mp4_bytes)?;
    let video_digest = format!("sha256:{}", hex_digest(&out.mp4_bytes));

    let mut outputs = vec![Output {
        output_id: "video".into(),
        asset_ref: video_asset_ref.clone(),
        kind: "video".into(),
        media_type: "video/mp4".into(),
        size_bytes: Some(video_size),
    }];

    let mut doc = serde_json::Map::new();
    doc.insert(
        "video".into(),
        json!({
            "asset_ref": video_asset_ref,
            "kind": "video",
            "media_type": "video/mp4",
            "width": out.width,
            "height": out.height,
            "num_frames": out.num_frames,
            "fps": out.fps,
            "duration_s": out.duration_s,
            "digest": video_digest,
            "length": video_size,
            "seed": out.seed,
        }),
    );

    if let Some(ref ctx_bytes) = out.av_context_safetensors {
        let ctx_asset_ref = format!("attempt:{}/tensor/av_context.safetensors", invoke.request_id);
        let ctx_file = invoke.spool.join("tensor-av_context.safetensors");
        crate::server::write_spool_file_checked_pub(&ctx_file, ctx_bytes)?;
        let ctx_digest = format!("sha256:{}", hex_digest(ctx_bytes));
        outputs.push(Output {
            output_id: "av_context".into(),
            asset_ref: ctx_asset_ref.clone(),
            kind: "tensor".into(),
            media_type: "application/x-safetensors".into(),
            size_bytes: Some(ctx_bytes.len() as u64),
        });
        doc.insert(
            "av_context".into(),
            json!({
                "asset_ref": ctx_asset_ref,
                "kind": "tensor",
                "media_type": "application/x-safetensors",
                "filename": "tensor-av_context.safetensors",
                "digest": ctx_digest,
                "length": ctx_bytes.len(),
                "version": 3,
                "provenance": out.av_context_provenance,
            }),
        );
    }

    doc.insert("model".into(), json!(variant_name));
    doc.insert("prompt".into(), json!(out.effective_prompt));
    doc.insert("width".into(), json!(out.width));
    doc.insert("height".into(), json!(out.height));
    doc.insert("num_frames".into(), json!(out.num_frames));
    doc.insert("fps".into(), json!(out.fps));
    doc.insert("turbo".into(), json!(out.turbo));
    doc.insert("steps".into(), json!(out.steps));
    doc.insert("seed".into(), json!(out.seed));
    if let Some(mode) = out.plate_mode {
        doc.insert("plate".into(), json!(mode));
    }
    if let Some(receipt) = &out.plate_adapter {
        doc.insert("plate_adapter".into(), receipt.clone());
    }
    if !out.adapter_names.is_empty() {
        doc.insert("adapters".into(), json!(out.adapter_names));
    }
    if !out.warnings.is_empty() {
        doc.insert("warnings".into(), json!(out.warnings));
    }
    if let Some(res) = out.upscale_resolution {
        doc.insert("resolution".into(), json!(res));
    }
    if let Some(st) = out.upscale_strength {
        doc.insert("strength".into(), json!(st));
    }

    let doc_bytes = serde_json::to_vec(&Value::Object(doc))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let doc_path = invoke.spool.join(RESULT_DOCUMENT);
    crate::server::write_spool_file_checked_pub(&doc_path, &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

// ============================================================================
// Open-H3-Regenerate-2K (`minimax-h3/upscale`) Wiring
// ============================================================================

/// Default start noise strength for `minimax-h3/upscale` (`packages/minimax-h3/UPSCALE.md`).
pub const H3_UPSCALE_DEFAULT_STRENGTH: f64 = 0.7;

/// Return `true` when `entrypoint` selects the `minimax-h3/upscale` (Open-H3-Regenerate-2K) path.
pub fn is_minimax_h3_upscale_entrypoint(entrypoint: &str) -> bool {
    matches!(
        entrypoint.trim().to_ascii_lowercase().as_str(),
        "upscale" | "regenerate" | "regenerate_shot" | "regenerate_2k"
    )
}

/// Strip mention angle-brackets (`<Ada>` -> `Ada`) matching `packages/minimax-h3/h3.py::_names`.
pub fn strip_h3_mention_brackets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(rel_end) = text[i + 1..].find('>')
        {
            let inner = &text[i + 1..i + 1 + rel_end];
            if !inner.contains('<') && !inner.is_empty() {
                out.push_str(inner);
                i += rel_end + 2;
                continue;
            }
        }
        let ch = text[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out.trim().to_owned()
}

/// Snap a requested Regenerate-2K strength onto the nearest served start sigma in
/// [`H3_REGENERATE_STARTS`] (`[0.7, 0.8, 0.909375]`), returning `(snapped, optional_warning)`
/// matching `packages/minimax-h3/h3.py::upscale`.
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
    pub precomputed_hidden_states: Option<PathBuf>,
    pub regenerate_lora_path: Option<PathBuf>,
    /// Quality-to-speed inference profile (`exact | quality | fast [default] | aggressive`).
    /// Owner decision (2026-12-11): defaults to `Fast` (1+rest Sol on Regenerate-2K).
    pub profile: InferenceProfile,
    /// Optional explicit attention backend override (validated against GPU arch; retired keys fail loudly).
    pub attention_backend: Option<AttentionBackend>,
}

impl MinimaxH3UpscaleRequest {
    /// Parse and validate a `minimax-h3/upscale` JSON payload (matching `UPSCALE.md` and `h3.py`):
    /// - `video` (required: path/asset_ref string, media object, or `ShotVideo` `{file, latents, description}`)
    /// - `latents` (optional `.safetensors` latent input, overriding `video.latents`)
    /// - `prompt` (optional string; falls back to `video.description`; strips `<Name>` mentions)
    /// - `to` / `resolution` (`768p` | `1080p` | `1440p` [default] | `2160p`)
    /// - `strength` (default `0.7`, snapped to `[0.7, 0.8, 0.909375]` with warning if snapped)
    /// - `quality` / `preset` (`full` | `standard` [default] | `draft`)
    /// - `seed` (optional; deterministic sha256 of video identifier when omitted)
    pub fn from_payload(
        payload: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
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

        // Support `ShotVideo` objects (`{file, latents, description}`) as well as standard MediaSource.
        let (video, shot_latents, shot_description) = if let Some(vobj) = video_val.as_object()
            && vobj.contains_key("file")
        {
            let file_val = vobj
                .get("file")
                .filter(|v| !v.is_null())
                .ok_or_else(|| "`video.file` must be non-null".to_owned())?;
            let vid = parse_media_source(file_val, MediaKindHint::Video, inputs_map)?;
            let lats = vobj
                .get("latents")
                .filter(|v| !v.is_null())
                .map(|v| parse_media_source(v, MediaKindHint::Binary, inputs_map))
                .transpose()?;
            let desc = vobj
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned);
            (vid, lats, desc)
        } else {
            let vid = parse_media_source(video_val, MediaKindHint::Video, inputs_map)?;
            (vid, None, None)
        };

        let top_latents = obj
            .get("latents")
            .or_else(|| obj.get("input_latents"))
            .filter(|v| !v.is_null())
            .map(|v| parse_media_source(v, MediaKindHint::Binary, inputs_map))
            .transpose()?;
        let latents = top_latents.or(shot_latents);

        let raw_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?.text;

        let mut warnings = Vec::new();
        let mut prompt = strip_h3_mention_brackets(&raw_prompt);
        if prompt.is_empty()
            && let Some(ref desc) = shot_description
        {
            prompt = strip_h3_mention_brackets(desc);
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
            Some(Value::String(s)) => {
                RegenerateResolution::parse(s).map_err(|e| e.to_string())?
            }
            Some(_) => {
                return Err("minimax-h3/upscale `to`/`resolution` must be a string (1080p|1440p|2160p)".into());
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
                return Err("minimax-h3/upscale `quality`/`preset` must be a string (full|standard|draft)".into());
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

        let precomputed_hidden_states = obj
            .get("precomputed_hidden_states")
            .or_else(|| obj.get("hidden_states_path"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let regenerate_lora_path = obj
            .get("regenerate_lora_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        // Owner decision (2026-12-11): `minimax-h3` upscale/regenerate defaults to
        // `InferenceProfile::Fast` (`1+rest` Hybrid Sol); `"quality": "full"|"standard"|"draft"`
        // maps cleanly when explicit `"profile"` is absent, and explicit `"profile"` overrides it.
        let default_profile = match preset {
            RegeneratePreset::Full => InferenceProfile::Quality,
            RegeneratePreset::Standard => InferenceProfile::Fast,
            RegeneratePreset::Draft => InferenceProfile::Aggressive,
        };
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention_with_default(
            obj,
            default_profile,
        )?;

        Ok(Self {
            video,
            latents,
            prompt,
            resolution,
            strength,
            preset,
            seed,
            warnings,
            precomputed_hidden_states,
            regenerate_lora_path,
            profile,
            attention_backend,
        })
    }

    /// Resolve the Regenerate-2K [`AttentionPolicy`] for `arch` (`1+rest` under default `Fast`,
    /// `0+all tau=1.75` under `Aggressive`, 100% lossless under `Quality`/`Exact`).
    pub fn resolve_attention_policy(&self, arch: SmArch) -> Result<AttentionPolicy> {
        let base = AttentionPolicy::from_table(ModelWorkload::H3Regenerate, self.profile, arch);
        match self.attention_backend {
            Some(backend) => base.with_validated_backend(backend, arch),
            None => Ok(base),
        }
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        self.video.resolve_inputs(inputs_map);
        if let Some(ref mut lats) = self.latents {
            lats.resolve_inputs(inputs_map);
        }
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
        f.insert("has_input_latents".into(), Value::from(self.latents.is_some()));
        f.insert("profile".into(), json!(self.profile.as_str()));
        if let Some(backend) = self.attention_backend {
            f.insert("attention_backend".into(), json!(backend.as_str()));
        }
        if let Some(seed) = self.seed {
            f.insert("seed".into(), Value::from(seed));
        }
        f
    }

    /// Derive the deterministic upscale seed when none was supplied explicitly, matching
    /// `packages/minimax-h3/h3.py::upscale`.
    pub fn effective_seed(&self) -> u64 {
        if let Some(s) = self.seed {
            return s;
        }
        let id_str = match &self.video {
            MediaSource::Path(p) => p.to_string_lossy().into_owned(),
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

fn target_short_edge_for_resolution(res: RegenerateResolution) -> u32 {
    match res {
        RegenerateResolution::R768p => 0,
        RegenerateResolution::R1080p => 1080,
        RegenerateResolution::R1440p => 1440,
        RegenerateResolution::R2160p => 2160,
    }
}

/// Resolve the 32px-aligned draft canvas `(draft_h, draft_w)` for `minimax-h3/upscale` from the
/// input video's `(in_h, in_w)` and requested target `resolution`.
///
/// Matches `packages/minimax-h3/h3.py::_read_draft`: when spatial latent upscaling will run
/// (`R1080p | R1440p | R2160p`), inputs smaller than 768p are scaled **up** (and larger inputs
/// scaled down) to H3's canonical `768 * 1344` draft pixel budget snapped to `32px` multiples so
/// `LatentResizer3D` always operates near the center of its trained `[1.0, 4.0]` scale range
/// (e.g. `1.875x` for 1440p) instead of an out-of-distribution `>= 5x` jump that produces severe
/// latent-grid striping. Refine-only (`R768p`, zero resizer passes) preserves small aligned canvases.
fn resolve_upscale_draft_hw(
    in_h: u32,
    in_w: u32,
    resolution: RegenerateResolution,
) -> (u32, u32) {
    if (720..=784).contains(&in_h) && (1280..=1376).contains(&in_w) {
        return (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH);
    }
    if (720..=784).contains(&in_w) && (1280..=1376).contains(&in_h) {
        return (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT);
    }
    let grid = H3_CANVAS_MULTIPLE;
    let max_area = f64::from(H3_DEFAULT_HEIGHT) * f64::from(H3_DEFAULT_WIDTH);
    let area = (f64::from(in_h.max(1)) * f64::from(in_w.max(1))).max(1.0);
    if resolution == RegenerateResolution::R768p {
        if in_h >= grid
            && in_w >= grid
            && in_h.is_multiple_of(grid)
            && in_w.is_multiple_of(grid)
            && u64::from(in_h) * u64::from(in_w)
                <= u64::from(H3_DEFAULT_HEIGHT) * u64::from(H3_DEFAULT_WIDTH)
        {
            return (in_h, in_w);
        }
        let scale = (max_area / area).sqrt().min(1.0);
        let dh = (((f64::from(in_h) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
        let dw = (((f64::from(in_w) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
        return (dh, dw);
    }
    let scale = (max_area / area).sqrt();
    let dh = (((f64::from(in_h) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
    let dw = (((f64::from(in_w) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
    (dh, dw)
}

/// Center-crop `num_frames` RGB8 frames from `(src_w, src_h)` to `(dst_w, dst_h)`.
fn center_crop_rgb8_frames(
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

/// Convert H3 latent frame count (`5 * n + 2`) back to its exact aligned pixel frame count
/// (`17 * n + 5`).
fn pixel_frames_for_latent_frames(latent_frames: usize) -> u32 {
    if latent_frames <= 2 {
        return 5;
    }
    let chunks = (latent_frames - 2).div_ceil(5);
    (chunks as u32) * 17 + 5
}

/// Decoded source video for `minimax-h3/upscale` with preserved original frame timing and audio.
struct UpscaleSourceVideo {
    orig_width: u32,
    orig_height: u32,
    orig_frames: usize,
    fps: u32,
    rgb_frames: Vec<u8>,
    audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
    raw_mp4_bytes: Option<Vec<u8>>,
}

fn decode_upscale_source_video(src: &MediaSource) -> Result<UpscaleSourceVideo> {
    match src {
        MediaSource::InlineVideo {
            width,
            height,
            rgb_frames,
            num_frames,
            fps,
            audio_stereo,
        } => {
            if *width == 0 || *height == 0 || *num_frames == 0 {
                return Err(Error::Config(
                    "minimax-h3/upscale inline video must have positive dimensions and frames".into(),
                ));
            }
            Ok(UpscaleSourceVideo {
                orig_width: *width,
                orig_height: *height,
                orig_frames: *num_frames,
                fps: fps.round().max(1.0) as u32,
                rgb_frames: rgb_frames.clone(),
                audio_stereo: audio_stereo.clone(),
                raw_mp4_bytes: None,
            })
        }
        MediaSource::Path(path) => {
            let probe = Mp4Reader::probe(path).map_err(|e| {
                Error::Config(format!(
                    "minimax-h3/upscale Mp4Reader::probe {} failed: {e}",
                    path.display()
                ))
            })?;
            let decoded = Mp4Reader::read_video_frames_rgb8(path, 0, None).map_err(|e| {
                Error::Config(format!(
                    "minimax-h3/upscale Mp4Reader video decode {} failed: {e}",
                    path.display()
                ))
            })?;
            let audio_stereo = if probe.has_audio {
                let aud =
                    Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                        .map_err(|e| {
                            Error::Config(format!(
                                "minimax-h3/upscale audio decode {} failed: {e}",
                                path.display()
                            ))
                        })?;
                Some((aud.left, aud.right))
            } else {
                None
            };
            let raw_mp4_bytes = fs::read(path).ok();
            Ok(UpscaleSourceVideo {
                orig_width: decoded.width,
                orig_height: decoded.height,
                orig_frames: decoded.frame_count,
                fps: probe.fps().round().max(1.0) as u32,
                rgb_frames: decoded.data,
                audio_stereo,
                raw_mp4_bytes,
            })
        }
        _ => Err(Error::Config(
            "minimax-h3/upscale `video` must be a video file path, asset_ref, or inline video".into(),
        )),
    }
}

/// Parse optional 5D normalized `[1, C, T, H, W]` latents from a `.safetensors` file (matching
/// `shot_latents` / NVIDIA `--input-latents`), returning `(shape, values_f32, optional_text)`.
fn load_upscale_input_latents(
    bytes: &[u8],
    expected_channels: usize,
) -> Result<([usize; 5], Vec<f32>, Option<String>)> {
    if bytes.len() < 8 {
        return Err(Error::Config(
            "minimax-h3/upscale latents safetensors buffer too short".into(),
        ));
    }
    let hdr_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))
        .map_err(|_| Error::Config("latents safetensors header length overflow".into()))?;
    let data_start = 8usize
        .checked_add(hdr_len)
        .ok_or_else(|| Error::Config("latents safetensors header offset overflow".into()))?;
    if data_start > bytes.len() {
        return Err(Error::Config(
            "latents safetensors header exceeds file length".into(),
        ));
    }
    let hdr: serde_json::Map<String, Value> = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| Error::Config(format!("invalid latents safetensors header: {e}")))?;
    let text_meta = hdr
        .get("__metadata__")
        .and_then(|m| m.get("text"))
        .and_then(Value::as_str)
        .map(strip_h3_mention_brackets)
        .filter(|s| !s.is_empty());

    let entry = hdr
        .get("latents")
        .ok_or_else(|| Error::Config("latents safetensors missing `latents` tensor".into()))?;
    let dtype = entry
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Config("`latents` entry missing dtype".into()))?;
    let shape_arr = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Config("`latents` entry missing shape".into()))?;
    if shape_arr.len() != 5 {
        return Err(Error::Config(format!(
            "expected 5D [1, {expected_channels}, T, H, W] latents, got rank {}",
            shape_arr.len()
        )));
    }
    let mut shape = [0usize; 5];
    for (i, v) in shape_arr.iter().enumerate() {
        shape[i] = v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| Error::Config("invalid latents shape dimension".into()))?;
    }
    if shape[0] != 1 || shape[1] != expected_channels || shape[2] == 0 || shape[3] == 0 || shape[4] == 0 {
        return Err(Error::Config(format!(
            "unexpected input latents shape {shape:?} (expected [1, {expected_channels}, T>0, H>0, W>0])"
        )));
    }
    let offsets = entry
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| Error::Config("`latents` missing data_offsets".into()))?;
    let s0 = offsets[0].as_u64().unwrap_or(0) as usize;
    let s1 = offsets[1].as_u64().unwrap_or(0) as usize;
    let data = &bytes[data_start..];
    if s0 > s1 || s1 > data.len() {
        return Err(Error::Config("`latents` data_offsets out of bounds".into()));
    }
    let vals = sdxl::png::convert_bytes_to_f32(dtype, &data[s0..s1])
        .map_err(|e| Error::Config(format!("failed to decode `latents` tensor: {e}")))?;
    Ok((shape, vals, text_meta))
}

/// Loaded Open-H3-Regenerate-2K overlay (`LoraSet` + baked `AdalnPrunedHostTables` + name).
pub struct LoadedRegenerate2kOverlay {
    pub lora_set: Option<Arc<LoraSet>>,
    pub adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub adapter_name: String,
}

/// Extract and load the Open-H3-Regenerate-2K refine overlay (`fl2va_regenerate` component:
/// rank-576 merged LoRA + baked LMS Sharp AdaLN curve tables) from a TensorFS `Checkpoint`.
pub fn load_regenerate_2k_overlay_from_checkpoint(
    checkpoint: &Checkpoint,
    cfg: &MinimaxH3Config,
    fallback_layout: &AdalnTableLayout,
) -> Result<LoadedRegenerate2kOverlay> {
    let comp_name = if checkpoint.header().component("fl2va_regenerate").is_some() {
        "fl2va_regenerate"
    } else {
        let avail: Vec<&str> = checkpoint
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        return Err(Error::Weights(format!(
            "Regenerate-2K overlay checkpoint is missing required `fl2va_regenerate` component (available: {avail:?})"
        )));
    };
    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let layout = parse_pdd8_adaln_layout(checkpoint, comp_name)?
        .unwrap_or_else(|| fallback_layout.clone());

    let mut lora_hdr = BTreeMap::<String, Value>::new();
    let mut lora_data = Vec::new();
    let mut tbl_hdr = BTreeMap::<String, Value>::new();
    let mut tbl_data = Vec::new();

    for tensor in &comp.tensors {
        let stripped = tensor
            .key
            .strip_prefix("fl2va_regenerate.")
            .unwrap_or(&tensor.key);
        let raw = checkpoint
            .read(comp_name, &tensor.key)
            .map_err(|e| Error::Weights(format!("read {comp_name}.{}: {e}", tensor.key)))?;
        if stripped == "norm_out.table" || stripped.ends_with(".adaln_proj.table") {
            let start = tbl_data.len();
            tbl_data.extend_from_slice(&raw);
            let end = tbl_data.len();
            tbl_hdr.insert(
                stripped.to_owned(),
                json!({
                    "dtype": tensor.dtype.name(),
                    "shape": tensor.shape,
                    "data_offsets": [start, end],
                }),
            );
        } else if minimax_h3::plates::parse_h3_adapter_key(stripped).is_some() {
            let start = lora_data.len();
            lora_data.extend_from_slice(&raw);
            let end = lora_data.len();
            lora_hdr.insert(
                stripped.to_owned(),
                json!({
                    "dtype": tensor.dtype.name(),
                    "shape": tensor.shape,
                    "data_offsets": [start, end],
                }),
            );
        }
    }

    let build_st = |hdr: &BTreeMap<String, Value>, payload: &[u8]| -> Result<Vec<u8>> {
        let hdr_bytes = serde_json::to_vec(hdr)?;
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(payload);
        Ok(out)
    };

    let lora_set = if !lora_hdr.is_empty() {
        let lora_st = build_st(&lora_hdr, &lora_data)?;
        let loaded = load_h3_adapter_safetensors(
            comp_name,
            H3AdapterKind::Regenerate2k,
            &lora_st,
            1.0,
        )
        .map_err(|e| Error::Config(format!("invalid Regenerate-2K LoRA: {e}")))?;
        let mut stack = H3AdapterStack::new();
        stack.push(loaded);
        Some(Arc::new(stack.to_lora_set()))
    } else {
        None
    };

    let adaln_tables = if tbl_hdr.contains_key("norm_out.table") {
        let tbl_st = build_st(&tbl_hdr, &tbl_data)?;
        let tables = AdalnPrunedHostTables::from_safetensors_bytes(
            comp_name,
            &tbl_st,
            layout,
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .map_err(|e| Error::Config(format!("invalid Regenerate-2K AdaLN tables: {e}")))?;
        Some(Arc::new(tables))
    } else {
        None
    };

    Ok(LoadedRegenerate2kOverlay {
        lora_set,
        adaln_tables,
        adapter_name: comp_name.to_owned(),
    })
}

fn cancelled_h3_upscale_output(req: &MinimaxH3UpscaleRequest) -> MinimaxH3Output {
    let (_comp_h, comp_w, kept_h) = req.resolution.canonical_16_9();
    MinimaxH3Output {
        mp4_bytes: Vec::new(),
        width: comp_w,
        height: kept_h,
        num_frames: 0,
        fps: H3_FPS,
        duration_s: 0.0,
        av_context_safetensors: None,
        av_context_provenance: None,
        effective_prompt: req.prompt.clone(),
        plate_mode: None,
        plate_adapter: None,
        turbo: false,
        steps: 0,
        seed: req.effective_seed(),
        adapter_names: Vec::new(),
        peak_vram_bytes: 0,
        cancelled: true,
        used_ffmpeg_mux: false,
        warnings: req.warnings.clone(),
        upscale_resolution: Some(req.resolution),
        upscale_strength: Some(req.strength),
    }
}

/// Core end-to-end `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K) orchestrator over
/// pre-built `MinimaxH3Pipeline` + `LatentResizer3D` + `H3VaeEncoder` + `H3ViTDecoder` +
/// `H3AudioVae` (works identically on both CPU and CUDA engines!).
#[allow(clippy::too_many_arguments)]
pub fn execute_minimax_h3_upscale_with_components<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3UpscaleRequest,
    pipeline: &mut MinimaxH3Pipeline,
    resizer: Option<&LatentResizer3D>,
    video_encoder: Option<&H3VaeEncoder>,
    mut video_decoder: Option<&mut H3ViTDecoder>,
    audio_vae: Option<&H3AudioVae>,
    audio_ctx: &StepCtx,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    prebuilt_overlay: Option<LoadedRegenerate2kOverlay>,
    allow_synthetic_fallbacks: bool,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(cancelled_h3_upscale_output(req));
    }

    let seed = req.effective_seed();
    let mut warnings = req.warnings.clone();
    let src = decode_upscale_source_video(&req.video)?;

    // 1. Short-circuit if the video is already at or above the requested resolution (matching `h3.py`).
    let target_short = target_short_edge_for_resolution(req.resolution);
    if target_short > 0 && src.orig_width.min(src.orig_height) >= target_short {
        warnings.push(format!(
            "this video is {}x{}, already {:?}: it comes back as it is",
            src.orig_width, src.orig_height, req.resolution
        ));
        let mp4_bytes = if let Some(raw) = src.raw_mp4_bytes {
            raw
        } else {
            let passthrough_path = work_dir.join(format!("{request_id}-passthrough.mp4"));
            let mut mp4_cfg =
                Mp4StreamWriterConfig::new(&passthrough_path, src.orig_width, src.orig_height)
                    .with_preset("ultrafast");
            mp4_cfg.fps = src.fps.max(1);
            if src.audio_stereo.is_none() {
                mp4_cfg.audio = None;
            }
            let mut mp4_writer = Mp4StreamWriter::start(mp4_cfg)
                .map_err(|e| Error::Config(format!("passthrough Mp4StreamWriter failed: {e}")))?;
            mp4_writer
                .push_rgb8_chunk(&src.rgb_frames, src.orig_frames)
                .map_err(|e| Error::Config(format!("passthrough push_rgb8_chunk failed: {e}")))?;
            if let Some((ref l, ref r)) = src.audio_stereo {
                mp4_writer
                    .push_audio_stereo_f32(l, r)
                    .map_err(|e| Error::Config(format!("passthrough audio push failed: {e}")))?;
            }
            let _ = mp4_writer
                .finish()
                .map_err(|e| Error::Config(format!("passthrough finish failed: {e}")))?;
            fs::read(&passthrough_path)?
        };
        return Ok(MinimaxH3Output {
            mp4_bytes,
            width: src.orig_width,
            height: src.orig_height,
            num_frames: src.orig_frames as u32,
            fps: src.fps,
            duration_s: (src.orig_frames as f64) / f64::from(src.fps.max(1)),
            av_context_safetensors: None,
            av_context_provenance: None,
            effective_prompt: req.prompt.clone(),
            plate_mode: None,
            plate_adapter: None,
            turbo: false,
            steps: 0,
            seed,
            adapter_names: Vec::new(),
            peak_vram_bytes: 0,
            cancelled: false,
            used_ffmpeg_mux: true,
            warnings,
            upscale_resolution: Some(req.resolution),
            upscale_strength: Some(req.strength),
        });
    }

    if !allow_synthetic_fallbacks {
        if video_decoder.is_none() {
            return Err(Error::Config(
                "minimax-h3/upscale live execution requires loaded `H3ViTDecoder` weights".into(),
            ));
        }
        if resizer.is_none() && req.resolution != RegenerateResolution::R768p {
            return Err(Error::Config(
                "minimax-h3/upscale live execution requires loaded `LatentResizer3D` (`upscaler`) checkpoint".into(),
            ));
        }
    }

    let engine = Arc::clone(pipeline.engine());
    let cfg = pipeline.config().clone();
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let patch_dim = cfg.video_patch_dim() as usize;
    let patch_u32 = [
        cfg.patch_size[0] as u32,
        cfg.patch_size[1] as u32,
        cfg.patch_size[2] as u32,
    ];
    let mut draft_hw = resolve_upscale_draft_hw(src.orig_height, src.orig_width, req.resolution);

    // 2. Obtain draft normalized latents `[1, C, T, H_lat, W_lat]` (preferring supplied latents,
    //    falling back cleanly to encoding the video's frames via `H3VaeEncoder`).
    let mut effective_prompt = req.prompt.clone();
    let run_encode_draft =
        |writer: &mut W, draft_hw: (u32, u32)| -> Result<([usize; 5], Vec<f32>)> {
            send_progress_frame(writer, request_id, "encoding_draft", 0, 1, 0.0, 0)?;
            let enc_t0 = Instant::now();
            let encoded = encode_upscale_draft_video(
                video_encoder,
                &engine,
                &src,
                draft_hw,
                v_channels,
                allow_synthetic_fallbacks,
            )?;
            let enc_ms = enc_t0.elapsed().as_secs_f64() * 1000.0;
            send_progress_frame(writer, request_id, "encoding_draft", 1, 1, enc_ms, 1)?;
            Ok(encoded)
        };
    let (mut lat_shape, mut lat_vals): ([usize; 5], Vec<f32>) = if let Some(ref lat_src) = req.latents {
        match read_media_raw_bytes(lat_src)
            .and_then(|b| load_upscale_input_latents(&b, v_channels))
        {
            Ok((shape, vals, lat_text)) => {
                if effective_prompt.is_empty()
                    && let Some(t) = lat_text
                {
                    effective_prompt = t;
                }
                if shape[3] > 0 && shape[4] > 0 {
                    draft_hw = (
                        (shape[3] * H3_VAE_SPATIAL_COMPRESSION as usize) as u32,
                        (shape[4] * H3_VAE_SPATIAL_COMPRESSION as usize) as u32,
                    );
                }
                (shape, vals)
            }
            Err(err) => {
                warnings.push(format!(
                    "these latents can't be used, so it works from the video: {err}"
                ));
                run_encode_draft(writer, draft_hw)?
            }
        }
    } else {
        run_encode_draft(writer, draft_hw)?
    };

    // 3. Build `Regenerate2kPlan` (resolution target, 1-or-2-pass latent upscale ceiling, shifted
    //    refine sigmas, and chunk-aligned overlapping temporal windows).
    let plan = Regenerate2kPlan::build(
        lat_shape[2],
        draft_hw,
        req.resolution,
        req.strength,
        req.preset,
    )
    .map_err(|e| Error::Config(format!("Regenerate2kPlan::build failed: {e}")))?;

    // 4. Spatial latent upscaling via `LatentResizer3D` across `plan.upscale_passes_latent_hw`.
    let total_upscale_passes = plan.upscale_passes_latent_hw.len() as u64;
    if total_upscale_passes > 0 {
        send_progress_frame(
            writer,
            request_id,
            "upscaling_latents",
            0,
            total_upscale_passes,
            0.0,
            0,
        )?;
    }
    for (pass_idx, &(dst_h_lat, dst_w_lat)) in plan.upscale_passes_latent_hw.iter().enumerate() {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(cancelled_h3_upscale_output(req));
        }
        let pass_t0 = Instant::now();
        let target_thw = (lat_shape[2], dst_h_lat, dst_w_lat);
        if let Some(rz) = resizer {
            let (next_shape, next_vals) = run_latent_resizer_pass(
                &engine,
                rz,
                &lat_vals,
                lat_shape,
                dst_h_lat,
                dst_w_lat,
            )?;
            lat_shape = next_shape;
            lat_vals = next_vals;
        } else if allow_synthetic_fallbacks {
            lat_vals = interpolate_trilinear_f32(
                &lat_vals,
                lat_shape[0],
                lat_shape[1],
                (lat_shape[2], lat_shape[3], lat_shape[4]),
                target_thw,
            )
            .map_err(|e| Error::Kernel(format!("trilinear latent upscale failed: {e}")))?;
            lat_shape[3] = dst_h_lat;
            lat_shape[4] = dst_w_lat;
        } else {
            return Err(Error::Config(
                "minimax-h3/upscale missing `LatentResizer3D` for spatial latent upscaling".into(),
            ));
        }
        let pass_ms = pass_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "upscaling_latents",
            (pass_idx + 1) as u64,
            total_upscale_passes,
            pass_ms,
            (pass_idx + 1) as u64,
        )?;
    }

    let [_, _, latent_frames, target_lat_h, target_lat_w] = lat_shape;
    let rows_per_frame = (target_lat_h / 2) * (target_lat_w / 2);

    // 5. Extract text-only Qwen3-VL conditioning (`[text | clean silent audio | video]`).
    send_progress_frame(writer, request_id, "encoding prompt", 0, 1, 0.0, 0)?;
    let prompt_t0 = Instant::now();
    let encoder_prompt = h3_story::encoder_prompt(true, &effective_prompt);
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        req.precomputed_hidden_states.as_deref(),
        &LlmHiddenStateQuery::minimax_h3_qwen3_vl(
            &encoder_prompt,
            Qwen3VlMode::Fl2va,
            Vec::new(),
            Some(cfg.text_dim as usize),
        ),
        "MiniMax-H3 Qwen3-VL hidden states",
    )?;
    let prompt_ms = prompt_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(writer, request_id, "encoding prompt", 1, 1, prompt_ms, 1)?;

    // 6. Apply Regenerate-2K LoRA + baked AdaLN curve tables onto the FL2VA pipeline (clearing
    //    any stale PDD-8 heads, LoRAs, and AdaLN tables first so reused pipelines never leak).
    let mut adapter_names = Vec::new();
    pipeline.set_pdd8_heads(None);
    pipeline.set_loras(None);
    pipeline.set_adaln_tables(None);
    let mut overlay_had_lora = false;
    if let Some(overlay) = prebuilt_overlay {
        if !overlay.adapter_name.is_empty() {
            adapter_names.push(overlay.adapter_name);
        }
        if let Some(loras) = overlay.lora_set {
            pipeline.set_loras(Some(loras));
            overlay_had_lora = true;
        }
        if let Some(tables) = overlay.adaln_tables {
            pipeline.set_adaln_tables(Some(tables));
        }
    }
    if !overlay_had_lora && let Some(ref lora_path) = req.regenerate_lora_path {
        let bytes = fs::read(lora_path).map_err(|e| {
            Error::Config(format!(
                "failed to read Regenerate-2K LoRA {}: {e}",
                lora_path.display()
            ))
        })?;
        let loaded = load_h3_adapter_safetensors(
            "fl2va_regenerate",
            H3AdapterKind::Regenerate2k,
            &bytes,
            1.0,
        )
        .map_err(|e| Error::Config(format!("invalid Regenerate-2K LoRA: {e}")))?;
        let mut stack = H3AdapterStack::new();
        stack.push(loaded);
        pipeline.set_loras(Some(Arc::new(stack.to_lora_set())));
        adapter_names.push("fl2va_regenerate".to_owned());
    }

    // 7. Patchify upscaled latents and mix with deterministic Gaussian start noise:
    //    `video = (1 - start) * low + start * noise` (matching `regenerate.py::refine`).
    let low_rows = patchify_video_latents(
        &lat_vals,
        v_channels,
        latent_frames,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| Error::Config(format!("patchify_video_latents failed: {e}")))?;
    let mut rng = DeterministicNormalRng::new(seed);
    let noise_rows = rng.draw_normal("regenerate_video_noise", &[low_rows.len()]);
    let start = plan.start_sigma as f32;
    let one_minus_start = 1.0_f32 - start;
    let mut video_rows: Vec<f32> = low_rows
        .iter()
        .zip(noise_rows.iter())
        .map(|(&lo, &eps)| one_minus_start * lo + start * eps)
        .collect();

    // Pre-encode clean silent audio conditioning for one window length.
    let win_latent_frames = plan.windows[0].num_frames;
    let win_pix_frames = pixel_frames_for_latent_frames(win_latent_frames);
    let win_aud_latents = audio_latent_num_frames(win_pix_frames) as usize;
    let silence_samples = ((f64::from(win_pix_frames) / f64::from(H3_FPS))
        * f64::from(H3_AUDIO_SAMPLING_RATE))
    .round()
    .max(1.0) as usize;
    let silent_audio_rows: Vec<f32> = if audio_vae.is_some() {
        let zeros = vec![0.0_f32; silence_samples];
        let raw = encode_audio_condition_rows(
            audio_vae,
            audio_ctx,
            &zeros,
            &zeros,
            a_channels,
            true,
        )?;
        trim_stereo_audio_latent_ticks(raw, a_channels, win_aud_latents)
    } else {
        vec![0.0_f32; 2 * win_aud_latents * a_channels]
    };

    // 8. Execute FL2VA refine across `plan.windows` (single-window runs all steps in one call;
    //    multi-window blends overlapping windows with `blend_temporal_windows` after every step!).
    let (comp_h, comp_w) = plan.computed_hw;
    let (kept_h, kept_w) = plan.kept_hw;
    let frame_stride = rows_per_frame * patch_dim;
    let mut cbs = IpcStepCallbacks::new(request_id, Arc::clone(&cancel_flag), writer);

    if plan.windows.len() == 1 {
        let mut packed_plan = Ref2VaPackedPlan::build(
            &hs.token_tags,
            &[],
            comp_w,
            comp_h,
            win_pix_frames,
            patch_u32,
            patch_dim,
            a_channels,
        )
        .map_err(|e| Error::Config(format!("Regenerate-2K Ref2VaPackedPlan::build failed: {e}")))?;
        let schedule = H3DualSchedule::regenerate_2k(&plan)
            .map_err(|e| Error::Config(format!("H3DualSchedule::regenerate_2k failed: {e}")))?;
        packed_plan.video_latents = video_rows;
        packed_plan.audio_latents = silent_audio_rows;
        packed_plan
            .build_timestep_plan(&schedule)
            .map_err(|e| Error::Config(format!("build_timestep_plan failed: {e}")))?;

        let attn_policy = req.resolve_attention_policy(engine.arch())?;
        let out = pipeline.denoise_ref2va(
            &mut packed_plan,
            None,
            &schedule,
            &hs.hidden_states_bf16,
            QuantPolicy::auto(),
            attn_policy,
            &mut cbs,
        )?;
        if let Some(io_err) = cbs.take_io_error() {
            return Err(Error::Io(io_err));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(cancelled_h3_upscale_output(req));
        }
        let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        video_rows = dl_ctx.to_host_f32(&out.target_video.contiguous(&dl_ctx)?)?;
    } else {
        let total_steps = plan.num_steps();
        for step_idx in 0..total_steps {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(cancelled_h3_upscale_output(req));
            }
            let step_sched = H3DualSchedule::regenerate_2k_step(&plan, step_idx)
                .map_err(|e| Error::Config(format!("H3DualSchedule::regenerate_2k_step: {e}")))?;
            let mut win_outputs: Vec<Vec<f32>> = Vec::with_capacity(plan.windows.len());
            for win in &plan.windows {
                let mut packed_plan = Ref2VaPackedPlan::build(
                    &hs.token_tags,
                    &[],
                    comp_w,
                    comp_h,
                    win_pix_frames,
                    patch_u32,
                    patch_dim,
                    a_channels,
                )
                .map_err(|e| {
                    Error::Config(format!("Regenerate-2K window plan failed: {e}"))
                })?;
                let row_lo = win.start_frame * frame_stride;
                let row_hi = (win.start_frame + win.num_frames) * frame_stride;
                packed_plan.video_latents = video_rows[row_lo..row_hi].to_vec();
                packed_plan.audio_latents = silent_audio_rows.clone();
                packed_plan
                    .build_timestep_plan(&step_sched)
                    .map_err(|e| Error::Config(format!("window build_timestep_plan: {e}")))?;

                let mut noop = strassen::model::NoopCallbacks::new();
                let attn_policy = req.resolve_attention_policy(engine.arch())?;
                let out = pipeline.denoise_ref2va(
                    &mut packed_plan,
                    None,
                    &step_sched,
                    &hs.hidden_states_bf16,
                    QuantPolicy::auto(),
                    attn_policy,
                    &mut noop,
                )?;
                let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                win_outputs.push(dl_ctx.to_host_f32(&out.target_video.contiguous(&dl_ctx)?)?);
            }
            let win_slices: Vec<&[f32]> = win_outputs.iter().map(Vec::as_slice).collect();
            video_rows = blend_temporal_windows(&plan.windows, &win_slices, latent_frames, frame_stride)
                .map_err(|e| Error::Kernel(format!("blend_temporal_windows failed: {e}")))?;
            cbs.on_progress(step_idx, total_steps, f64::from(plan.sigmas[step_idx]));
            if let Some(io_err) = cbs.take_io_error() {
                return Err(Error::Io(io_err));
            }
        }
    }

    // 9. Fail loudly on any non-finite refined latent before VAE decode, then unpatchify ->
    //    stream decode via `H3ViTDecoder` -> center-crop `(comp_h, comp_w) -> (kept_h, kept_w)` ->
    //    trim to `src.orig_frames` -> mux MP4 with original stereo audio and original fps!
    if let Some((bad_idx, bad_val)) = video_rows
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, v)| !v.is_finite())
    {
        return Err(Error::Kernel(format!(
            "minimax-h3/upscale produced non-finite refined video latent ({bad_val}) at index {bad_idx} before VAE decode"
        )));
    }
    let refined_ncthw = unpatchify_video_latents(
        &video_rows,
        v_channels,
        latent_frames,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| Error::Kernel(format!("unpatchify_video_latents failed: {e}")))?;

    let decode_t0 = Instant::now();
    let out_mp4_path = work_dir.join(format!("{request_id}-upscale.mp4"));
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&out_mp4_path, kept_w, kept_h)
        .with_metadata_tag("title", "cozy-runtime minimax-h3/upscale")
        .with_preset("ultrafast");
    mp4_cfg.fps = src.fps.max(1);
    if src.audio_stereo.is_none() {
        mp4_cfg.audio = None;
    }
    let mut mp4_writer = Some(
        Mp4StreamWriter::start(mp4_cfg.clone())
            .map_err(|e| Error::Config(format!("upscale Mp4StreamWriter::start failed: {e}")))?,
    );

    let target_frames = src.orig_frames.max(1);
    let mut delivered = 0usize;
    if let Some(ref mut vdec) = video_decoder {
        let latent_shape = [1, v_channels, latent_frames, target_lat_h, target_lat_w];
        decode_h3_video_with_canonical_tiling_and_oom_retry(
            &engine,
            vdec,
            &refined_ncthw,
            latent_shape,
            req.profile,
            llm_cache,
            &mp4_cfg,
            &mut mp4_writer,
            &mut delivered,
            |del| {
                *del = 0;
            },
            |del, writer, chunk| {
                let take = chunk.num_frames.min(target_frames.saturating_sub(*del));
                if take == 0 {
                    return Ok(());
                }
                let cropped = center_crop_rgb8_frames(
                    &chunk.data,
                    take,
                    chunk.width,
                    chunk.height,
                    kept_w as usize,
                    kept_h as usize,
                );
                writer.push_rgb8_chunk(&cropped, take)?;
                *del += take;
                Ok(())
            },
        )?;
    } else if allow_synthetic_fallbacks {
        let rgb_full = synthesize_rgb8_frames_from_latents(
            &refined_ncthw,
            target_frames,
            comp_w,
            comp_h,
        );
        let cropped = center_crop_rgb8_frames(
            &rgb_full,
            target_frames,
            comp_w as usize,
            comp_h as usize,
            kept_w as usize,
            kept_h as usize,
        );
        mp4_writer
            .as_mut()
            .expect("upscale mp4_writer initialized")
            .push_rgb8_chunk(&cropped, target_frames)
            .map_err(|e| Error::Config(format!("upscale push_rgb8_chunk failed: {e}")))?;
        delivered = target_frames;
    } else {
        return Err(Error::Config(
            "minimax-h3/upscale missing `H3ViTDecoder`; refusing synthetic frame fallback".into(),
        ));
    }

    let mut mp4_writer = mp4_writer.take().expect("upscale mp4_writer initialized");

    if let Some((ref left, ref right)) = src.audio_stereo {
        mp4_writer
            .push_audio_stereo_f32(left, right)
            .map_err(|e| Error::Config(format!("upscale audio mux failed: {e}")))?;
    }
    let _summary = mp4_writer
        .finish()
        .map_err(|e| Error::Config(format!("upscale Mp4StreamWriter::finish failed: {e}")))?;
    let mp4_bytes = fs::read(&out_mp4_path)?;

    let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(
        writer,
        request_id,
        "decoding",
        1,
        1,
        decode_ms,
        (plan.num_steps() + 1) as u64,
    )?;

    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
    Ok(MinimaxH3Output {
        mp4_bytes,
        width: kept_w,
        height: kept_h,
        num_frames: delivered.max(1) as u32,
        fps: src.fps,
        duration_s: (delivered.max(1) as f64) / f64::from(src.fps.max(1)),
        av_context_safetensors: None,
        av_context_provenance: None,
        effective_prompt,
        plate_mode: None,
        plate_adapter: None,
        turbo: false,
        steps: plan.num_steps(),
        seed,
        adapter_names,
        peak_vram_bytes,
        cancelled: false,
        used_ffmpeg_mux: true,
        warnings,
        upscale_resolution: Some(req.resolution),
        upscale_strength: Some(req.strength),
    })
}

/// Execute one Stage-4 spatial latent upscaling pass through `LatentResizer3D`, matching
/// `packages/minimax-h3/minimax_h3/latent_upscaler/__init__.py` 1:1:
/// 1. Compute `scale = ((dst_h / src_h) + (dst_w / src_w)) * 0.5` for the scale embedding.
/// 2. Normalize `[1, C, T, H, W]` latents in FP32 with `H3_VIDEO_LATENT_MEAN` / `H3_VIDEO_LATENT_STD`
///    when `C == 24` (`(z - mean) / std`), run `LatentResizer3D::forward(..., Some(scale), Some(target_thw))`,
///    and denormalize the output in FP32 (`y * std + mean`).
fn run_latent_resizer_pass(
    engine: &Arc<Engine>,
    resizer: &LatentResizer3D,
    lat_vals: &[f32],
    lat_shape: [usize; 5],
    dst_h_lat: usize,
    dst_w_lat: usize,
) -> Result<([usize; 5], Vec<f32>)> {
    let v_channels = lat_shape[1];
    let target_thw = (lat_shape[2], dst_h_lat, dst_w_lat);
    let scale = (((dst_h_lat as f32) / (lat_shape[3] as f32))
        + ((dst_w_lat as f32) / (lat_shape[4] as f32)))
        * 0.5_f32;
    let normalize_stats = (v_channels == H3_VIDEO_LATENT_MEAN.len()).then(|| {
        LatentStats::new(
            H3_VIDEO_LATENT_MEAN.to_vec(),
            H3_VIDEO_LATENT_STD.to_vec(),
        )
        .expect("canonical 24-channel H3_VIDEO_LATENT_MEAN/STD are valid")
    });

    let mut input_vals = lat_vals.to_vec();
    if let Some(ref stats) = normalize_stats {
        stats
            .normalize_slice_in_place(&mut input_vals, lat_shape[0])
            .map_err(|e| Error::Kernel(format!("LatentResizer3D normalize failed: {e}")))?;
    }

    let up_ctx = StepCtx::with_engine(Arc::clone(engine), 128 * 1024 * 1024)?;
    let x_t = if engine.is_cuda() {
        up_ctx.from_host_f32_as_bf16(&input_vals, lat_shape)?
    } else {
        up_ctx.from_host_f32(&input_vals, lat_shape)?
    };
    let y_t = resizer
        .forward(&up_ctx, &x_t, Some(scale), Some(target_thw))
        .map_err(|e| Error::Kernel(format!("LatentResizer3D::forward failed: {e}")))?;
    let out_shape = [y_t.dim(0)?, y_t.dim(1)?, y_t.dim(2)?, y_t.dim(3)?, y_t.dim(4)?];
    let mut out_vals = up_ctx.to_host_f32(&y_t.contiguous(&up_ctx)?)?;
    if let Some(ref stats) = normalize_stats {
        stats
            .denormalize_slice_in_place(&mut out_vals, out_shape[0])
            .map_err(|e| Error::Kernel(format!("LatentResizer3D denormalize failed: {e}")))?;
    }
    Ok((out_shape, out_vals))
}

fn encode_upscale_draft_video(
    video_encoder: Option<&H3VaeEncoder>,
    engine: &Arc<Engine>,
    src: &UpscaleSourceVideo,
    draft_hw: (u32, u32),
    v_channels: usize,
    allow_synthetic_fallbacks: bool,
) -> Result<([usize; 5], Vec<f32>)> {
    let (draft_h, draft_w) = draft_hw;
    let aligned_frames = align_num_frames(src.orig_frames.max(1) as u32)
        .map_err(|e| Error::Config(e.to_string()))? as usize;
    let src_frame_bytes = (src.orig_width as usize) * (src.orig_height as usize) * 3;
    let mut draft_rgb = Vec::with_capacity(aligned_frames * (draft_w as usize) * (draft_h as usize) * 3);
    for f in 0..aligned_frames {
        let clamped_f = f.min(src.orig_frames.saturating_sub(1));
        let slice = &src.rgb_frames[clamped_f * src_frame_bytes..(clamped_f + 1) * src_frame_bytes];
        if src.orig_width == draft_w && src.orig_height == draft_h {
            draft_rgb.extend_from_slice(slice);
        } else {
            draft_rgb.extend_from_slice(&resize_rgb8(
                slice,
                src.orig_width,
                src.orig_height,
                draft_w,
                draft_h,
            ));
        }
    }
    let enc_ctx = StepCtx::with_engine(Arc::clone(engine), 128 * 1024 * 1024)?;
    encode_visual_condition_latents(
        video_encoder,
        &enc_ctx,
        &draft_rgb,
        aligned_frames,
        draft_h,
        draft_w,
        v_channels,
        allow_synthetic_fallbacks,
    )
}

/// Synthetic CPU pipeline for `minimax-h3/upscale` (used in `cpu_smoke_mode` and unit tests).
#[allow(clippy::too_many_arguments)]
pub fn run_minimax_h3_upscale_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3UpscaleRequest,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    let engine = Engine::cpu(SmArch::Sm120);
    let mut cfg = tiny_synthetic_h3_config();
    cfg.variant = MinimaxH3Variant::Fl2va;
    let mut pipeline =
        MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg, QuantLane::Bf16, 42, false)?
            .with_scratch_bytes(32 * 1024 * 1024);
    let audio_ctx = build_audio_vae_step_ctx(&engine)?;
    execute_minimax_h3_upscale_with_components(
        request_id,
        req,
        &mut pipeline,
        None,
        None,
        None,
        None,
        &audio_ctx,
        llm_cfg,
        llm_cache,
        None,
        true,
        work_dir,
        cancel_flag,
        writer,
    )
}

/// Live CUDA GPU execution entrypoint for `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_minimax_h3_upscale_gpu_pipeline_cached<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3UpscaleRequest,
    checkpoints: &MinimaxH3Checkpoints,
    device: i32,
    _vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<MinimaxH3Output> {
    use strassen::engine::EngineConfig;

    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        Error::Config("minimax-h3/upscale GPU invoke missing primary FL2VA DiT checkpoint".into())
    })?;
    let trunk_name = if primary_ck.header().component("transformer").is_some() {
        "transformer"
    } else {
        return Err(Error::Config(
            "minimax-h3/upscale requires the FL2VA `transformer` component on primary checkpoint".into(),
        ));
    };

    let vae_ck = checkpoints
        .video_vae
        .as_ref()
        .or_else(|| {
            (primary_ck.header().component("vae").is_some()
                || primary_ck.header().component("video_vae").is_some())
            .then_some(primary_ck)
        })
        .ok_or_else(|| {
            Error::Config(
                "minimax-h3/upscale GPU invoke missing Video VAE (`video_vae` / `vae` component)".into(),
            )
        })?;
    let vae_comp_name = if vae_ck.header().component("video_vae").is_some() {
        "video_vae"
    } else {
        "vae"
    };

    let audio_vae_ck = checkpoints
        .audio_vae
        .as_ref()
        .or_else(|| {
            primary_ck
                .header()
                .component("audio_vae")
                .is_some()
                .then_some(primary_ck)
        });

    let engine = Engine::cuda(
        EngineConfig::new()
            .with_device(device)
            .with_sidecar_path(sidecar_path)
            .with_optional_vram_budget_bytes(vram_cap_bytes),
    )?;
    let quant_policy = QuantPolicy::auto();

    let comp = primary_ck
        .component(trunk_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let cfg = MinimaxH3Config::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
    let loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        Arc::clone(primary_ck),
        trunk_name,
        quant_policy,
    )?
    .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
    let weights = MinimaxH3Weights::load(&cfg, &loader)?;
    let mut pipeline = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, true);

    // Load Open-H3-Regenerate-2K LoRA + baked AdaLN tables from companion checkpoint if present,
    // falling back to base trunk `norm_out.table` when the regenerate overlay is absent or lacks
    // baked AdaLN tables (matching `run_minimax_h3_gpu_pipeline_cached`).
    let mut prebuilt_overlay = if let Some(ref reg_ck) = checkpoints.regenerate_lora {
        let fallback_plan = Regenerate2kPlan::build(
            2,
            (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH),
            req.resolution,
            req.strength,
            req.preset,
        )
        .map_err(|e| Error::Config(e.to_string()))?;
        Some(load_regenerate_2k_overlay_from_checkpoint(
            reg_ck,
            &cfg,
            &fallback_plan.adaln_layout,
        )?)
    } else {
        None
    };
    let needs_base_adaln = prebuilt_overlay
        .as_ref()
        .is_none_or(|ov| ov.adaln_tables.is_none());
    if needs_base_adaln
        && let Some(base_tables) =
            load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, &cfg)?
    {
        if let Some(ref mut ov) = prebuilt_overlay {
            ov.adaln_tables = Some(base_tables);
        } else {
            prebuilt_overlay = Some(LoadedRegenerate2kOverlay {
                adapter_name: String::new(),
                lora_set: None,
                adaln_tables: Some(base_tables),
            });
        }
    }

    // Load 345M `LatentResizer3D` from companion `upscaler` / `latent_upsampler` / `upsampler` checkpoint.
    let resizer = if let Some(ref up_ck) = checkpoints.latent_upscaler {
        let up_comp_name = if up_ck.header().component("upscaler").is_some() {
            "upscaler"
        } else if up_ck.header().component("latent_upsampler").is_some() {
            "latent_upsampler"
        } else if up_ck.header().component("upsampler").is_some() {
            "upsampler"
        } else {
            return Err(Error::Weights(
                "minimax-h3/upscale latent_upscaler checkpoint missing `upscaler` component".into(),
            ));
        };
        let up_comp = up_ck
            .component(up_comp_name)
            .map_err(|e| Error::Weights(e.to_string()))?;
        let up_cfg = LatentResizer3DConfig::from_component(up_comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        let up_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            Arc::clone(up_ck),
            up_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        Some(
            LatentResizer3D::load(&up_cfg, &up_loader)
                .map_err(|e| Error::Config(format!("LatentResizer3D::load failed: {e}")))?,
        )
    } else {
        None
    };

    let video_encoder = if req.latents.is_none() {
        let vae_enc_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            Arc::clone(vae_ck),
            vae_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        Some(
            H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &vae_enc_loader)
                .map_err(|e| Error::Config(format!("upscale H3VaeEncoder init failed: {e}")))?,
        )
    } else {
        None
    };

    let vae_dec_comp = vae_ck
        .component(vae_comp_name)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let vae_dec_cfg = H3ViTDecoderConfig::from_component(
        vae_dec_comp,
        minimax_h3::video_vae::decoder::H3DecoderMode::Video3d,
    )
    .map_err(|e| Error::Config(format!("upscale H3ViTDecoder config failed: {e}")))?;
    let vae_quant_policy = minimax_h3::video_vae::resolve_h3_vae_quant_policy(
        minimax_h3::video_vae::H3DecoderMode::Video3d,
        minimax_h3::video_vae::H3_VAE_INT8_MIN_TILE_TOKENS,
        req.profile,
        engine.arch(),
    );
    let vae_dec_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        Arc::clone(vae_ck),
        vae_comp_name,
        vae_quant_policy,
    )?;
    let mut video_decoder = H3ViTDecoder::load(vae_dec_cfg, &vae_dec_loader)
        .map_err(|e| Error::Config(format!("upscale H3ViTDecoder init failed: {e}")))?;

    let audio_ctx = build_audio_vae_step_ctx(&engine)?;
    let audio_vae = match audio_vae_ck {
        Some(ck) => Some(load_audio_vae_from_checkpoint(ck, &audio_ctx)?),
        None => None,
    };

    let _incoming_engine_guard =
        llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&engine)));

    execute_minimax_h3_upscale_with_components(
        request_id,
        req,
        &mut pipeline,
        resizer.as_ref(),
        video_encoder.as_ref(),
        Some(&mut video_decoder),
        audio_vae.as_ref(),
        &audio_ctx,
        llm_cfg,
        llm_cache,
        prebuilt_overlay,
        false,
        work_dir,
        cancel_flag,
        writer,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_h3_video_decode_attempt<S>(
    engine: &Arc<Engine>,
    vdec: &mut H3ViTDecoder,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    profile: InferenceProfile,
    plan: H3SpatialDecodePlan,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    on_frames: &mut impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> minimax_h3::Result<()>,
) -> Result<usize> {
    let mut dec_ctx = StepCtx::with_engine(Arc::clone(engine), 128 * 1024 * 1024)?
        .with_attn_policy(AttentionPolicy::auto().with_profile(profile));
    let z_tensor = if engine.is_cuda() {
        dec_ctx.from_host_f32_as_bf16(z_host_f32, latent_shape)?
    } else {
        dec_ctx.from_host_f32(z_host_f32, latent_shape)?
    };
    let writer = mp4_writer_slot
        .as_mut()
        .expect("mp4_writer initialized before H3ViTDecoder streaming decode");
    vdec.decode_video_streaming_rgb8_with_plan(&mut dec_ctx, &z_tensor, plan, |chunk| {
        on_frames(state, writer, chunk)
    })
    .map_err(|err| match err {
        minimax_h3::MinimaxH3Error::Strassen(Error::OutOfMemory(msg)) => {
            Error::OutOfMemory(format!("H3ViTDecoder streaming decode failed: {msg}"))
        }
        other => Error::Kernel(format!("H3ViTDecoder streaming decode failed: {other}")),
    })
}

/// Decode `H3ViTDecoder(Video3d)` latents using canonical `256×256` spatial tiling (`64` px min
/// overlap; untiled ONLY for `<= 256×256` frames) with non-evicting Stage-1 ephemera trim and a
/// single duplicate-frame-safe OOM retry after aggressive VRAM + `cozy-llama` reclaim.
///
/// `H3ViTDecoder` was trained strictly on fixed `256×256` spatial tiles across all modes; untiled
/// or `512×512` decoding on frames larger than `256×256` produces severe `16×16` pixel
/// checkerboard artifacts.
#[allow(clippy::too_many_arguments)]
fn decode_h3_video_with_canonical_tiling_and_oom_retry<S>(
    engine: &Arc<Engine>,
    vdec: &mut H3ViTDecoder,
    z_host_f32: &[f32],
    latent_shape: [usize; 5],
    profile: InferenceProfile,
    llm_cache: Option<&SharedLlmClientCache>,
    mp4_cfg: &Mp4StreamWriterConfig,
    mp4_writer_slot: &mut Option<Mp4StreamWriter>,
    state: &mut S,
    mut on_reset: impl FnMut(&mut S),
    mut on_frames: impl FnMut(&mut S, &mut Mp4StreamWriter, Rgb8FrameChunk) -> minimax_h3::Result<()>,
) -> Result<usize> {
    let pix_h = latent_shape[3].saturating_mul(vdec.config.patch_size_s.max(1));
    let pix_w = latent_shape[4].saturating_mul(vdec.config.patch_size_s.max(1));

    let mut free_vram = crate::media_io::query_engine_free_vram(engine).unwrap_or(0);
    let plan = select_h3_video_decode_tiling(&vdec.config, pix_h, pix_w, free_vram);
    let needed_bytes =
        estimate_h3_video_decode_working_set_bytes(&vdec.config, pix_h, pix_w, plan, free_vram);
    let min_tiled_bytes =
        estimate_h3_video_decode_working_set_bytes(&vdec.config, pix_h, pix_w, plan, 0);
    if engine.is_cuda() && free_vram > 0 && free_vram < needed_bytes {
        crate::media_io::release_engine_ephemera_only(engine);
        free_vram = crate::media_io::query_engine_free_vram(engine).unwrap_or(free_vram);
        if free_vram < min_tiled_bytes {
            crate::media_io::reclaim_vram_for_vae_decode(engine, min_tiled_bytes, llm_cache, false);
            free_vram = crate::media_io::query_engine_free_vram(engine).unwrap_or(free_vram);
        }
    }

    tracing::info!(
        pix_h,
        pix_w,
        free_mib = free_vram >> 20,
        needed_mib = needed_bytes >> 20,
        min_tiled_mib = min_tiled_bytes >> 20,
        plan = ?plan,
        "H3ViTDecoder selected spatial video decode plan"
    );

    match run_h3_video_decode_attempt(
        engine,
        vdec,
        z_host_f32,
        latent_shape,
        profile,
        plan,
        mp4_writer_slot,
        state,
        &mut on_frames,
    ) {
        Ok(frames) => Ok(frames),
        Err(err) if crate::media_io::is_vram_oom_error(&err) => {
            tracing::warn!(
                error = %err,
                plan = ?plan,
                "H3ViTDecoder hit VRAM OOM; aggressively reclaiming VRAM + cozy-llama and restarting MP4 writer on canonical tiling"
            );
            vdec.clear_graph_state();
            on_reset(state);
            drop(mp4_writer_slot.take());
            *mp4_writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone()).map_err(|e| {
                Error::Config(format!("Mp4StreamWriter::start retry failed: {e}"))
            })?);
            crate::media_io::reclaim_vram_for_vae_decode(
                engine,
                min_tiled_bytes,
                llm_cache,
                true,
            );
            run_h3_video_decode_attempt(
                engine,
                vdec,
                z_host_f32,
                latent_shape,
                profile,
                plan,
                mp4_writer_slot,
                state,
                &mut on_frames,
            )
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use strassen_media::mux::Mp4Reader;
    use platform::ipc::LocalListener;

    use super::*;
    use crate::llm_client::{H3_QWEN3_VL_LAYER_OUT, encode_base64};

    #[test]
    fn parse_minimax_h3_request_all_modes_and_audio_only_refusal() {
        let empty_inputs = BTreeMap::new();

        // 1. T2VA default canvas (1344x768, 5s -> 124 aligned frames).
        // Owner decision (2026-12-13): omitted `turbo` defaults to `true` (8 steps); explicit
        // `turbo: false` selects the 30-step full schedule (`H3_DEFAULT_FULL_STEPS`).
        let t2va = MinimaxH3Request::from_payload(
            &json!({ "prompt": "a quiet mountain lake at dusk" }),
            "generate",
            &empty_inputs,
        )
        .unwrap();
        assert_eq!((t2va.width, t2va.height), (1344, 768));
        assert_eq!(t2va.num_frames, frames_for_duration(5).unwrap());
        assert_eq!(t2va.steps, 8);
        assert!(t2va.turbo);
        assert_eq!(t2va.qwen3vl_mode(), Qwen3VlMode::T2va);
        assert_eq!(t2va.target_trunk(), MinimaxH3Variant::Fl2va);

        let t2va_full = MinimaxH3Request::from_payload(
            &json!({ "prompt": "a quiet mountain lake at dusk", "turbo": false }),
            "generate",
            &empty_inputs,
        )
        .unwrap();
        assert!(!t2va_full.turbo);
        assert_eq!(t2va_full.steps, 30);

        // 2. Ref2VA (image + video + audio refs).
        let ref2va = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "the character from <Picture 1> sings in <Video 1>",
                "image_references": ["/tmp/hero.png"],
                "video_references": [{"path": "/tmp/bg.mp4", "has_audio": true}],
                "audio_references": ["/tmp/voice.wav"],
                "aspect_ratio": "1:1",
                "duration_s": 3,
                "seed": 99
            }),
            "generate",
            &empty_inputs,
        )
        .unwrap();
        assert_eq!(ref2va.references.len(), 3);
        assert_eq!(ref2va.references[0].kind, RefKind::Image);
        assert_eq!(ref2va.references[1].kind, RefKind::Video);
        assert_eq!(ref2va.references[2].kind, RefKind::Audio);
        assert_eq!((ref2va.width, ref2va.height), (768, 768));
        assert_eq!(ref2va.qwen3vl_mode(), Qwen3VlMode::Ref2va);
        assert_eq!(ref2va.target_trunk(), MinimaxH3Variant::Ref2va);

        // 3. All 5 plate edit modes with exact-case trigger injection & guide_video requirement!
        let plate_cases = [
            ("character_swap", PlateMode::CharacterSwap),
            ("head_swap", PlateMode::HeadSwap),
            ("style_transfer", PlateMode::StyleTransfer),
            ("vfx_edit", PlateMode::VfxEdit),
            ("motion_transfer", PlateMode::MotionTransfer),
        ];
        for (name, expected_mode) in plate_cases {
            // Missing guide_video must be refused.
            let missing = MinimaxH3Request::from_payload(
                &json!({ "prompt": "edit scene", "plate": name }),
                "edit",
                &empty_inputs,
            );
            assert!(missing.is_err(), "plate {name} without guide_video must fail");

            let req = MinimaxH3Request::from_payload(
                &json!({
                    "prompt": "replace protagonist with <Picture 1>",
                    "edit_mode": name,
                    "guide_video": "/tmp/plate.mp4",
                    "images": ["/tmp/char.png"]
                }),
                "edit",
                &empty_inputs,
            )
            .unwrap();
            assert_eq!(req.plate, Some(expected_mode));
            let expected_trigger = expected_mode.spec().trigger;
            assert!(
                req.effective_prompt.contains(&expected_trigger),
                "plate {name} missing exact-case trigger {expected_trigger:?} in {:?}",
                req.effective_prompt
            );
            assert!(!expected_mode.spec().qwen_sees_plate);
            assert_eq!(req.target_trunk(), MinimaxH3Variant::Ref2va);
        }

        // 4. AVContext v3 continuation + retake + PDD-8 Turbo!
        let cont_retake = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "continue tracking shot",
                "av_context": { "path": "/tmp/prev_av_context.safetensors", "carry_frames": 39, "carry_audio": true },
                "retake": [1.5, 3.5],
                "source_video": "/tmp/original.mp4",
                "turbo": true,
                "loras": [{"name": "film-grain", "ref": "cozy/film-grain@1.0.0", "strength": 0.75}]
            }),
            "generate_turbo",
            &empty_inputs,
        )
        .unwrap();
        assert!(cont_retake.turbo);
        assert_eq!(cont_retake.steps, 8);
        assert_eq!(cont_retake.continuation.as_ref().unwrap().carry_frames, 39);
        assert_eq!(cont_retake.retake.as_ref().unwrap().start_s, 1.5);
        assert_eq!(cont_retake.retake.as_ref().unwrap().end_s, 3.5);
        assert_eq!(cont_retake.loras.len(), 1);

        // 5. Audio-only Ref2VA MUST be refused loudly!
        let audio_only = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "only audio ref",
                "audio_references": ["/tmp/song.wav"]
            }),
            "generate",
            &empty_inputs,
        );
        assert!(audio_only.is_err());
        assert!(
            audio_only.unwrap_err().contains("audio-only"),
            "expected explicit audio-only refusal"
        );
    }

    #[test]
    fn e2e_minimax_h3_synthetic_pipeline_with_mock_cozy_llama_and_mp4_av_context_export() {
        if !ffmpeg_available() {
            // Skip MP4 mux verification cleanly only on hosts lacking ffmpeg.
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("mock-qwen3vl.ipc");
        let listener = LocalListener::bind(&socket).unwrap();

        let tiny_dim = tiny_synthetic_h3_config().text_dim as usize;
        let server = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            tiny_dim,
            6,
            vec![1, 0, 0, 1, 1, 1],
            vec![H3_QWEN3_VL_LAYER_OUT],
        );

        let img_b64 = encode_base64(&vec![180u8; 32 * 32 * 3]);
        let req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "a red balloon rises over <Picture 1>",
                "images": [{ "width": 32, "height": 32, "rgb_base64": img_b64 }],
                "width": 64,
                "height": 64,
                "num_frames": 124,
                "steps": 2,
                "turbo": false,
                "seed": 123,
                "carry_frames": 22,
                "carry_audio": true,
                "export_av_context": true
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();

        let llm_cfg = LlmClientConfig {
            endpoint: Some(socket),
            construction: "qwen3-vl".into(),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut progress_buf = Vec::new();
        let out = run_minimax_h3_synthetic_pipeline(
            "req-h3-synth-1",
            &req,
            &llm_cfg,
            None,
            dir.path(),
            cancel,
            &mut progress_buf,
        )
        .unwrap();
        server.join().unwrap();

        assert!(!out.cancelled);
        assert!(out.used_ffmpeg_mux);
        assert!(!out.mp4_bytes.is_empty());
        assert_eq!((out.width, out.height), (64, 64));
        assert_eq!(out.num_frames, 124);

        // Verify the emitted MP4 is genuinely probeable by ffprobe!
        let mp4_path = dir.path().join("verify.mp4");
        fs::write(&mp4_path, &out.mp4_bytes).unwrap();
        let probe = Mp4Reader::probe(&mp4_path).unwrap();
        assert_eq!((probe.width, probe.height), (64, 64));
        assert!(probe.has_audio);

        // Verify exported AVContext v3 `.safetensors` decodes cleanly!
        let ctx_bytes = out
            .av_context_safetensors
            .as_ref()
            .expect("AVContext v3 must be exported");
        let decoded_ctx = AVContext::decode_safetensors(ctx_bytes).unwrap();
        assert!(decoded_ctx.video.is_some());
        assert!(decoded_ctx.audio.is_some());
        assert_eq!(decoded_ctx.carry().frames, 22);

        // Now feed the exported AVContext v3 + a plate `guide_video` + `first_frame` anchor +
        // PDD-8 Turbo into a second E2E pass to verify continuation (`align_context_rows` +
        // `unprotect_carried`), plate `guide_rows` + `unprotect_guide`, and `anchor_rows`!
        let ctx_path = dir.path().join("carry_ctx.safetensors");
        fs::write(&ctx_path, ctx_bytes).unwrap();

        let socket2 = dir.path().join("mock-qwen3vl-2.ipc");
        let listener2 = LocalListener::bind(&socket2).unwrap();
        let server2 = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener2,
            tiny_dim,
            5,
            vec![1, 1, 1, 1, 1],
            vec![H3_QWEN3_VL_LAYER_OUT],
        );
        let frame_b64 = encode_base64(&vec![110u8; 64 * 64 * 3]);
        let cont_plate_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "transform background lighting smoothly",
                "plate": "vfx_edit",
                "guide_video": {
                    "frames": [
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 }
                    ],
                    "fps": 24.0
                },
                "first_frame": { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                "av_context": {
                    "path": ctx_path.to_string_lossy(),
                    "carry_frames": 22,
                    "carry_audio": true
                },
                "width": 64,
                "height": 64,
                "num_frames": 124,
                "turbo": true,
                "steps": 2,
                "seed": 456
            }),
            "edit_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(cont_plate_req.plate, Some(PlateMode::VfxEdit));
        assert!(cont_plate_req.effective_prompt.contains("vfx_edit:"));

        let llm_cfg2 = LlmClientConfig {
            endpoint: Some(socket2),
            construction: "qwen3-vl".into(),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let mut progress_buf2 = Vec::new();
        let out2 = run_minimax_h3_synthetic_pipeline(
            "req-h3-cont-plate-2",
            &cont_plate_req,
            &llm_cfg2,
            None,
            dir.path(),
            Arc::new(AtomicBool::new(false)),
            &mut progress_buf2,
        )
        .unwrap();
        server2.join().unwrap();
        assert!(!out2.cancelled);
        assert!(out2.turbo);
        assert_eq!(out2.plate_mode, Some(PlateMode::VfxEdit));
        assert!(!out2.mp4_bytes.is_empty());
        assert!(out2.av_context_safetensors.is_some());
    }

    #[test]
    fn qwen3vl_ipc_sends_raw_effective_prompt_excludes_plate_and_includes_fl2va_keyframes() {
        use executor_api::{Command, Frame, Outcome, RESULT_DOCUMENT, read_frame, write_frame};
        use platform::process::{Birth, Exact};

        if !ffmpeg_available() {
            // Skip cleanly before binding the IPC socket / spawning `srv` so hosts without
            // `ffmpeg` (e.g., macOS CI runners) never deadlock waiting on `srv.join()`.
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("inspect-qwen.ipc");
        let listener = LocalListener::bind(&socket).unwrap();

        let captured = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let cap_clone = Arc::clone(&captured);
        let tiny_dim = tiny_synthetic_h3_config().text_dim as usize;

        let srv = std::thread::spawn(move || {
            let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
            let Some(mut stream) = listener.accept_unless(&own).unwrap() else {
                return;
            };
            while let Some(raw) = read_frame(&mut stream).unwrap() {
                let cmd = Command::decode(&raw).unwrap();
                let reply = match cmd {
                    Command::Hello => Frame {
                        reply: "hello".into(),
                        ok: true,
                        ..Frame::default()
                    },
                    Command::Start(_) => Frame {
                        reply: "start".into(),
                        ok: true,
                        quiescent: true,
                        ..Frame::default()
                    },
                    Command::PrepareRequest(prep) => {
                        cap_clone.lock().unwrap().push(prep.payload.0);
                        Frame {
                            reply: "prepare_request".into(),
                            ok: true,
                            request_id: prep.request_id,
                            ..Frame::default()
                        }
                    }
                    Command::Invoke(inv) => {
                        let hs = ExtractedHiddenStates {
                            hidden_states_bf16: [0x3c, 0x3f].repeat(4 * tiny_dim),
                            seq_len: 4,
                            hidden_dim: tiny_dim,
                            token_tags: vec![1, 0, 1, 1],
                            attention_mask: Some(vec![1; 4]),
                            image_pad_mask: None,
                            captured_layers: vec!["l_out-49".into()],
                        };
                        let st = crate::llm_client::encode_hidden_states_safetensors(&hs).unwrap();
                        fs::write(inv.spool.join("tensor-hidden_states.safetensors"), &st).unwrap();
                        let doc = json!({
                            "mode": "encode_hidden_states",
                            "artifact": { "filename": "tensor-hidden_states.safetensors" }
                        });
                        fs::write(inv.spool.join(RESULT_DOCUMENT), serde_json::to_vec(&doc).unwrap())
                            .unwrap();
                        Frame {
                            reply: "invoke".into(),
                            ok: true,
                            request_id: inv.request_id,
                            quiescent: true,
                            outcome: Some(Outcome {
                                terminal: "succeeded".into(),
                                origin: String::new(),
                                code: String::new(),
                                message: String::new(),
                                traceback: String::new(),
                            }),
                            ..Frame::default()
                        }
                    }
                    _ => Frame {
                        reply: "ok".into(),
                        ok: true,
                        ..Frame::default()
                    },
                };
                write_frame(&mut stream, &reply).unwrap();
            }
        });

        let llm_cfg = LlmClientConfig {
            endpoint: Some(socket),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let llm_cache = SharedLlmClientCache::new();
        let frame_b64 = encode_base64(&vec![90u8; 64 * 64 * 3]);

        // Case 1: Ref2VA + plate `vfx_edit` -> prompt must NOT be double-wrapped with `<Picture 1>:`
        // or `<|image_pad|>`, and `references` must contain ONLY the 1 public image (plate excluded!).
        let ref_plate_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "add sparks around hero",
                "plate": "vfx_edit",
                "images": [{ "width": 32, "height": 32, "rgb_base64": encode_base64(&vec![70u8; 32 * 32 * 3]) }],
                "guide_video": {
                    "frames": [
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                        { "width": 64, "height": 64, "rgb_base64": frame_b64 }
                    ]
                },
                "width": 64,
                "height": 64,
                "num_frames": 124,
                "steps": 1,
                "export_av_context": false
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();

        // Case 2: FL2VA (`first_frame` + `last_frame`, no public `references`) -> both keyframes
        // MUST be included in `references` with `qwen3vl_mode == "fl2va"`!
        let fl2va_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "camera glides from dawn to dusk",
                "first_frame": { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                "last_frame": { "width": 64, "height": 64, "rgb_base64": frame_b64 },
                "width": 64,
                "height": 64,
                "num_frames": 124,
                "steps": 1,
                "export_av_context": false
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();

        let mut sink = Vec::new();
        run_minimax_h3_synthetic_pipeline(
            "req-qwen-1",
            &ref_plate_req,
            &llm_cfg,
            Some(&llm_cache),
            dir.path(),
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        run_minimax_h3_synthetic_pipeline(
            "req-qwen-2",
            &fl2va_req,
            &llm_cfg,
            Some(&llm_cache),
            dir.path(),
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        drop(llm_cache);
        srv.join().unwrap();

        let payloads = captured.lock().unwrap();
        assert_eq!(payloads.len(), 2);

        // Verify Ref2VA + plate payload:
        let p1 = &payloads[0];
        assert_eq!(p1["qwen3vl_mode"], json!("ref2va"));
        let prompt1 = p1["prompt"].as_str().unwrap();
        assert_eq!(prompt1, ref_plate_req.effective_prompt);
        assert!(prompt1.contains("vfx_edit:"));
        assert!(!prompt1.contains("<Picture 1>:"));
        assert!(!prompt1.contains("<|image_pad|>"));
        let refs1 = p1["references"].as_array().unwrap();
        assert_eq!(refs1.len(), 1, "plate guide_video must NOT be sent to Qwen3-VL");
        assert_eq!(refs1[0]["kind"], json!("image"));

        // Verify FL2VA payload: raw `effective_prompt` (with `encoder_prompt` `non_diegetic_music: N/A`
        // suppression, and zero `<Picture 1>:` double-wrapping) + both keyframes in `references`.
        let p2 = &payloads[1];
        assert_eq!(p2["qwen3vl_mode"], json!("fl2va"));
        assert_eq!(p2["prompt"], json!(fl2va_req.effective_prompt));
        assert_eq!(
            fl2va_req.effective_prompt,
            "camera glides from dawn to dusk\n\nnon_diegetic_music: N/A"
        );
        assert!(!p2["prompt"].as_str().unwrap().contains("<Picture 1>:"));
        let refs2 = p2["references"].as_array().unwrap();
        assert_eq!(refs2.len(), 2, "FL2VA first_frame + last_frame must be sent to Qwen3-VL");
        assert_eq!(refs2[0]["kind"], json!("image"));
        assert_eq!(refs2[1]["kind"], json!("image"));
    }

    #[test]
    fn resolve_inputs_maps_invoke_asset_refs_for_minimax_h3_and_sdxl() {
        let mut req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "swap character",
                "plate": "character_swap",
                "images": ["asset:img-ref"],
                "guide_video": "asset:plate-vid",
                "first_frame": "asset:first-kf",
                "last_frame": "asset:last-kf",
                "av_context": "asset:prev-ctx",
                "retake": { "start_s": 1.0, "end_s": 2.0, "source_video": "asset:src-vid", "suffix_av_context": "asset:suf-ctx" },
                "pdd8_overlay_path": "asset:pdd8",
                "loras": [{ "name": "plate-lora", "ref": "asset:plate-lora", "kind": "plate", "strength": 1.0 }]
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();

        let mut inputs = BTreeMap::new();
        inputs.insert("asset:img-ref".into(), PathBuf::from("/spool/in/hero.png"));
        inputs.insert("asset:plate-vid".into(), PathBuf::from("/spool/in/plate.mp4"));
        inputs.insert("asset:first-kf".into(), PathBuf::from("/spool/in/first.png"));
        inputs.insert("asset:last-kf".into(), PathBuf::from("/spool/in/last.png"));
        inputs.insert("asset:prev-ctx".into(), PathBuf::from("/spool/in/prev.safetensors"));
        inputs.insert("asset:src-vid".into(), PathBuf::from("/spool/in/src.mp4"));
        inputs.insert("asset:suf-ctx".into(), PathBuf::from("/spool/in/suf.safetensors"));
        inputs.insert("asset:pdd8".into(), PathBuf::from("/spool/in/pdd8.safetensors"));
        inputs.insert("asset:plate-lora".into(), PathBuf::from("/spool/in/char_swap.safetensors"));

        req.resolve_inputs(&inputs);

        assert_eq!(req.references[0].source, MediaSource::Path(PathBuf::from("/spool/in/hero.png")));
        assert_eq!(req.guide_video, Some(MediaSource::Path(PathBuf::from("/spool/in/plate.mp4"))));
        assert_eq!(req.first_frame, Some(MediaSource::Path(PathBuf::from("/spool/in/first.png"))));
        assert_eq!(req.last_frame, Some(MediaSource::Path(PathBuf::from("/spool/in/last.png"))));
        assert_eq!(
            req.continuation.as_ref().unwrap().source,
            MediaSource::Path(PathBuf::from("/spool/in/prev.safetensors"))
        );
        assert_eq!(
            req.retake.as_ref().unwrap().source_video,
            Some(MediaSource::Path(PathBuf::from("/spool/in/src.mp4")))
        );
        assert_eq!(
            req.retake.as_ref().unwrap().suffix_context,
            Some(MediaSource::Path(PathBuf::from("/spool/in/suf.safetensors")))
        );
        assert_eq!(req.pdd8_overlay_path, Some(PathBuf::from("/spool/in/pdd8.safetensors")));
        assert_eq!(req.loras[0].path, Some(PathBuf::from("/spool/in/char_swap.safetensors")));

        // Also verify `SdxlRequestExtras::resolve_inputs`.
        let mut sdxl_ex = crate::sdxl_app::SdxlRequestExtras::from_payload(
            &json!({ "init_image": "asset:img-ref", "strength": 0.6 }),
            &BTreeMap::new(),
        )
        .unwrap();
        sdxl_ex.resolve_inputs(&inputs);
        assert_eq!(
            sdxl_ex.init_image,
            Some(MediaSource::Path(PathBuf::from("/spool/in/hero.png")))
        );
    }

    fn build_tiny_plate_lora_safetensors(dim: usize, rank: usize, scale_val: f32) -> Vec<u8> {
        // Build a valid safetensors LoRA targeting `transformer_blocks.0.attn.to_q` (`lora_A` [rank, dim],
        // `lora_B` [dim, rank], `alpha` scalar) matching `load_h3_adapter_safetensors`.
        let a_vals: Vec<f32> = (0..rank * dim)
            .map(|i| (((i % 7) as f32) - 3.0) * scale_val)
            .collect();
        let b_vals: Vec<f32> = (0..dim * rank)
            .map(|i| (((i % 5) as f32) - 2.0) * scale_val)
            .collect();
        let alpha_val = [rank as f32];

        let mut a_bytes = Vec::with_capacity(a_vals.len() * 4);
        for v in a_vals {
            a_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(b_vals.len() * 4);
        for v in b_vals {
            b_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut alpha_bytes = Vec::with_capacity(4);
        for v in alpha_val {
            alpha_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let o0 = 0usize;
        let o1 = o0 + a_bytes.len();
        let o2 = o1 + b_bytes.len();
        let o3 = o2 + alpha_bytes.len();

        let header = json!({
            "transformer_blocks.0.attn.to_q.lora_A.weight": {
                "dtype": "F32",
                "shape": [rank, dim],
                "data_offsets": [o0, o1]
            },
            "transformer_blocks.0.attn.to_q.lora_B.weight": {
                "dtype": "F32",
                "shape": [dim, rank],
                "data_offsets": [o1, o2]
            },
            "transformer_blocks.0.attn.to_q.alpha": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [o2, o3]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + o3);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&a_bytes);
        out.extend_from_slice(&b_bytes);
        out.extend_from_slice(&alpha_bytes);
        out
    }

    /// One BF16 PEFT target in TensorFS with the same exactly representable matrices as
    /// build_tiny_plate_lora_safetensors(dim, 4, 0.5). Alpha comes from adapter_config.
    fn tiny_h3_plate_checkpoints(dir: &Path, dim: usize) -> (Checkpoint, Checkpoint) {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
        };
        use tensorfs::store::Store;

        let store = Store::open(dir).unwrap();
        let mut bytes = Vec::new();
        let mut tensor = |key: &str, rows: usize, cols: usize, period: usize| {
            let offset = bytes
                .len()
                .next_multiple_of(tensorfs::format::layout::ALIGN as usize);
            bytes.resize(offset, 0);
            for i in 0..rows * cols {
                let val = ((i % period) as f32 - (period / 2) as f32) * 0.5;
                bytes.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
            }
            Tensor {
                key: format!("transformer_blocks.0.attn.to_q.{key}"),
                dtype: Dtype::BF16,
                shape: vec![rows as u64, cols as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: offset as u64,
                    length: (2 * rows * cols) as u64,
                }),
            }
        };
        let target = tensor("weight", dim, dim, 1);
        let a = tensor("lora_A.weight", 4, dim, 7);
        let b = tensor("lora_B.weight", dim, 4, 5);
        let obj = store.put_bytes(&bytes).unwrap();
        let checkpoint = |name: &str, config, tensors| {
            let component = Component {
                name: name.to_owned(),
                class: ClassRef::new("", "", ""),
                config,
                tensors,
                ..Default::default()
            };
            let header =
                Header::new(vec![obj.clone()], None, vec![component], Metadata::new()).unwrap();
            let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            store.checkpoint_by_digest(&id.sha256).unwrap()
        };
        let mut config = Config::new();
        config.insert("lora_alpha".into(), json!(4));
        config.insert("r".into(), json!(4));
        (
            checkpoint("transformer_ref", Config::new(), vec![target]),
            checkpoint("transformer", config, vec![a, b]),
        )
    }

    #[test]
    fn plate_lora_via_h3_adapter_stack_actually_changes_denoise_ref2va_output() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = tiny_synthetic_h3_config();
        let h = cfg.hidden_size as usize;
        let lora_path = dir.path().join("vfx_edit_plate.safetensors");
        fs::write(&lora_path, build_tiny_plate_lora_safetensors(h, 4, 0.5)).unwrap();

        let base_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "dramatic lightning",
                "width": 64,
                "height": 64,
                "num_frames": 22,
                "steps": 2,
                "seed": 77,
                "export_av_context": false
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        let lora_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "dramatic lightning",
                "width": 64,
                "height": 64,
                "num_frames": 22,
                "steps": 2,
                "seed": 77,
                "loras": [{
                    "name": "vfx-plate-test",
                    "path": lora_path.to_string_lossy(),
                    "kind": "vfx_edit",
                    "strength": 1.0
                }],
                "export_av_context": false
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();

        // Refuses unresolved LoRA without a local safetensors path!
        let unresolved = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "x",
                "loras": [{ "name": "ghost", "ref": "cozy/ghost@1.0.0", "strength": 1.0 }]
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(build_h3_adapter_stack(&unresolved, None, None).is_err());

        let built = build_h3_adapter_stack(&lora_req, None, None).unwrap();
        assert_eq!(built.applied_names, vec!["vfx-plate-test"]);
        assert!(built.lora_set.is_some());

        let engine = Engine::cpu(SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let schedule = H3DualSchedule::build(2, false).unwrap();
        let prompt_bf16 = [0x3c, 0x3f].repeat(4 * (cfg.text_dim as usize));
        let patch_u32 = [
            cfg.patch_size[0] as u32,
            cfg.patch_size[1] as u32,
            cfg.patch_size[2] as u32,
        ];

        let run_once = |lora_set: Option<Arc<LoraSet>>| -> Vec<f32> {
            let mut pipe =
                MinimaxH3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 77, false)
                    .unwrap();
            pipe.set_loras(lora_set);
            let mut plan = Ref2VaPackedPlan::build(
                &[1, 1, 1, 1],
                &[],
                base_req.width,
                base_req.height,
                base_req.num_frames,
                patch_u32,
                cfg.video_patch_dim() as usize,
                cfg.audio_in_channels as usize,
            )
            .unwrap();
            let mut rng = DeterministicNormalRng::new(77);
            pack_ref2va_noised_latents(
                &mut plan,
                &mut rng,
                &[],
                &[],
                None,
                &[],
                cfg.in_channels as usize,
            )
            .unwrap();
            plan.build_timestep_plan(&schedule).unwrap();
            let mut cb = strassen::model::NoopCallbacks::new();
            let out = pipe
                .denoise_ref2va(
                    &mut plan,
                    None,
                    &schedule,
                    &prompt_bf16,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap();
            ctx.to_host_f32(&out.target_video).unwrap()
        };

        let (primary, checkpoint) = tiny_h3_plate_checkpoints(dir.path(), h);
        let edit = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "follow the guide", "plate": "guide.mp4",
                "edit": "motion_transfer", "turbo": false
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(edit.loras.is_empty());
        let plate = BoundH3Plate {
            mode: PlateMode::MotionTransfer,
            checkpoint: &checkpoint,
            primary: &primary,
        };
        let resolved = build_h3_adapter_stack_for_trunk(
            &edit,
            edit.target_trunk(),
            Some(&cfg),
            None,
            None,
            None,
            Some(plate),
        )
        .unwrap();
        assert_eq!(resolved.applied_names, ["motion_transfer"]);
        let set = resolved.lora_set.as_deref().unwrap();
        let layer = set.adapters()[0]
            .get("transformer_blocks.0.attn.to_q")
            .unwrap();
        assert_eq!((layer.rank, layer.alpha), (4, 4.0));
        assert_eq!(layer.down[0], -1.5);
        assert_eq!(layer.up[0], -1.0);
        assert_eq!(
            plate.receipt(Some(set)).unwrap(),
            json!({
                "slot": "motion_transfer", "header": format!("sha256:{}", checkpoint.id().sha256),
                "strength": 1.0, "targets": 1,
            })
        );
        assert!(plate.receipt(built.lora_set.as_deref()).is_err());
        let mut style_edit = edit.clone();
        style_edit.plate = Some(PlateMode::StyleTransfer);
        assert_ne!(
            minimax_h3_adapter_keys(
                edit.target_trunk(),
                None,
                None,
                Some(&checkpoint.id().sha256),
                &edit,
            ),
            minimax_h3_adapter_keys(
                style_edit.target_trunk(),
                None,
                None,
                Some(&checkpoint.id().sha256),
                &style_edit,
            )
        );
        let wrong = BoundH3Plate {
            checkpoint: &primary,
            ..plate
        };
        assert_ne!(
            minimax_h3_adapter_keys(
                edit.target_trunk(),
                None,
                None,
                Some(&checkpoint.id().sha256),
                &edit,
            ),
            minimax_h3_adapter_keys(
                edit.target_trunk(),
                None,
                None,
                Some(&primary.id().sha256),
                &edit,
            )
        );
        assert!(wrong.push(&mut H3AdapterStack::new()).is_err());
        assert!(
            BoundH3Plate {
                primary: &checkpoint,
                ..plate
            }
            .push(&mut H3AdapterStack::new())
            .is_err()
        );
        let base_out = run_once(None);
        let lora_out = run_once(built.lora_set);
        let slot_out = run_once(resolved.lora_set);
        assert_eq!(
            slot_out, lora_out,
            "TensorFS plate must apply the same delta as the explicit file"
        );
        let max_diff = base_out
            .iter()
            .zip(lora_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "non-zero Plate LoRA must measurably change denoise_ref2va output (max_diff={max_diff})"
        );
    }

    #[test]
    fn h3_duplicate_plate_adapter_refused_and_legacy_generate_edit_mode_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let dim = 16usize;
        let (primary, plate_ck) = tiny_h3_plate_checkpoints(dir.path(), dim);
        let local_plate = dir.path().join("local-plate.safetensors");
        fs::write(&local_plate, build_tiny_plate_lora_safetensors(dim, 4, 0.5)).unwrap();

        let plate = BoundH3Plate {
            mode: PlateMode::MotionTransfer,
            checkpoint: &plate_ck,
            primary: &primary,
        };

        // Bound TensorFS plate + explicit `kind: "plate"` in `req.loras` must be refused.
        let dup_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "follow",
                "plate": "guide.mp4",
                "edit": "motion_transfer",
                "turbo": false,
                "loras": [{
                    "name": "local-plate",
                    "path": &local_plate,
                    "kind": "plate",
                    "strength": 1.0
                }]
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();
        let err = build_h3_adapter_stack_for_trunk(
            &dup_req,
            dup_req.target_trunk(),
            None,
            None,
            None,
            None,
            Some(plate),
        )
        .err()
        .expect("duplicate plate adapter must be refused");
        assert!(
            err.to_string().contains("duplicate H3 edit adapter"),
            "unexpected error: {err}"
        );

        // Bound TensorFS plate + explicit mismatched plate mode in `req.loras` must also be refused.
        let mismatch_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "follow",
                "plate": "guide.mp4",
                "edit": "motion_transfer",
                "turbo": false,
                "loras": [{
                    "name": "other-plate",
                    "path": &local_plate,
                    "kind": "style_transfer",
                    "strength": 1.0
                }]
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();
        let err = build_h3_adapter_stack_for_trunk(
            &mismatch_req,
            mismatch_req.target_trunk(),
            None,
            None,
            None,
            None,
            Some(plate),
        )
        .err()
        .expect("conflicting explicit plate adapter must be refused");
        assert!(
            err.to_string().contains("duplicate H3 edit adapter"),
            "unexpected error: {err}"
        );

        // Legacy `generate` + `edit_mode` with an explicit local `req.loras` plate adapter
        // (and no bound TensorFS plate) must remain supported.
        let legacy_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "follow",
                "edit_mode": "motion_transfer",
                "guide_video": "guide.mp4",
                "turbo": false,
                "loras": [{
                    "name": "local-plate",
                    "path": &local_plate,
                    "kind": "plate",
                    "strength": 1.0
                }]
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(legacy_req.plate, Some(PlateMode::MotionTransfer));
        assert_eq!(legacy_req.loras.len(), 1);
        assert_eq!(
            legacy_req.loras[0].kind,
            H3AdapterKind::Plate(PlateMode::MotionTransfer)
        );
        let built = build_h3_adapter_stack_for_trunk(
            &legacy_req,
            legacy_req.target_trunk(),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(built.applied_names, ["local-plate"]);
        assert_eq!(built.lora_set.as_deref().unwrap().adapters().len(), 1);
    }

    #[test]
    fn minimax_h3_adapter_keys_distinguish_plate_and_turbo_transitions() {
        let empty = BTreeMap::new();
        let mk_req = |payload: Value, ep: &str| {
            MinimaxH3Request::from_payload(&payload, ep, &empty).unwrap()
        };
        let req_turbo = mk_req(json!({ "prompt": "scene", "turbo": true }), "generate");
        let req_turbo_motion = mk_req(
            json!({
                "prompt": "scene",
                "plate": "guide.mp4",
                "edit": "motion_transfer",
                "turbo": true
            }),
            "edit",
        );
        let req_turbo_style = mk_req(
            json!({
                "prompt": "scene",
                "plate": "guide.mp4",
                "edit": "style_transfer",
                "turbo": true
            }),
            "edit",
        );
        let req_base_motion = mk_req(
            json!({
                "prompt": "scene",
                "plate": "guide.mp4",
                "edit": "motion_transfer",
                "turbo": false
            }),
            "edit",
        );

        // Transition chain: (Turbo) -> (Turbo+motion) -> (Turbo+style) -> (non-Turbo+motion) -> (Turbo)
        let k_turbo_0 = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            None,
            &req_turbo,
        );
        let k_turbo_motion = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            Some("motion-sha-1"),
            &req_turbo_motion,
        );
        let k_turbo_style = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            Some("style-sha-1"),
            &req_turbo_style,
        );
        let k_base_motion = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            Some("motion-sha-1"),
            &req_base_motion,
        );
        let k_turbo_1 = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            None,
            &req_turbo,
        );

        assert_ne!(k_turbo_0, k_turbo_motion);
        assert_ne!(k_turbo_motion, k_turbo_style);
        assert_ne!(k_turbo_style, k_base_motion);
        assert_ne!(k_base_motion, k_turbo_1);
        assert_eq!(k_turbo_0, k_turbo_1);

        let distinct = [&k_turbo_0, &k_turbo_motion, &k_turbo_style, &k_base_motion];
        for i in 0..distinct.len() {
            for j in (i + 1)..distinct.len() {
                assert_ne!(
                    distinct[i], distinct[j],
                    "warm adapter key states {i} and {j} must be pairwise distinct"
                );
            }
        }

        // Swapping plate checkpoint digest for the same mode also invalidates the adapter key.
        let k_turbo_motion_v2 = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            Some("motion-sha-2"),
            &req_turbo_motion,
        );
        assert_ne!(k_turbo_motion, k_turbo_motion_v2);

        // Single-source-of-truth order matches stack composition: Turbo -> Plate -> User.
        let mut req_with_user = req_turbo_motion.clone();
        req_with_user.loras.push(H3LoraRequest {
            name: "user-style".into(),
            path: None,
            model_ref: Some("cozy/user@1.0".into()),
            strength: 0.5,
            kind: H3AdapterKind::User,
        });
        let k_stack = minimax_h3_adapter_keys(
            MinimaxH3Variant::Ref2va,
            Some("pdd8-sha"),
            None,
            Some("motion-sha-1"),
            &req_with_user,
        );
        assert_eq!(k_stack.len(), 3);
        assert_eq!(k_stack[0].kind, "pdd8_overlay");
        assert_eq!(k_stack[1].kind, "plate_lora");
        assert_eq!(k_stack[1].name, "motion_transfer");
        assert_eq!(k_stack[2].name, "user-style");

        // All transitions on Ref2va still share the same resident base `WarmRunnerKey`.
        let warm_key_for = |req: &MinimaxH3Request| {
            build_minimax_h3_warm_key(
                0,
                48 << 30,
                "prim",
                "transformer_ref",
                MinimaxH3Variant::Ref2va,
                "vvae",
                "video_vae",
                "avae",
                Some("pdd8-sha"),
                None,
                req,
                None,
                QuantPolicy::auto(),
            )
        };
        assert_eq!(warm_key_for(&req_turbo), warm_key_for(&req_turbo_motion));
        assert_eq!(warm_key_for(&req_turbo_motion), warm_key_for(&req_turbo_style));
        assert_eq!(warm_key_for(&req_turbo_style), warm_key_for(&req_base_motion));
    }

    #[test]
    fn pdd8_turbo_loads_matching_trunk_component_from_tensorfs_checkpoint() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("store")).unwrap();
        let align = tensorfs::format::layout::ALIGN as usize;

        let mut chunk_bytes = Vec::new();
        let mut push_f32_tensor = |key: &str, shape: Vec<u64>, vals: &[f32]| -> Tensor {
            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let offset = chunk_bytes.len() as u64;
            for &v in vals {
                chunk_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let length = (vals.len() * 4) as u64;
            Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length,
                }),
            }
        };

        let dim = 8usize;
        let rank = 2usize;
        let sched = minimax_h3::pdd::Pdd8Schedule::canonical().unwrap();
        let layout = sched.default_table_layout(true, true).unwrap();
        let plan_json = serde_json::to_vec(&layout.to_config_json().unwrap()).unwrap();
        let plan_obj = store.put_bytes(&plan_json).unwrap();

        type PushF32Fn<'a> = &'a mut dyn FnMut(&str, Vec<u64>, &[f32]) -> Tensor;
        let make_component = |comp_name: &str,
                              fill_lora: f32,
                              fill_head: f32,
                              push_fn: PushF32Fn<'_>|
         -> Component {
            let tensors = vec![
                push_fn(
                    "transformer_blocks.0.attn.to_q.lora_down",
                    vec![rank as u64, dim as u64],
                    &vec![fill_lora; rank * dim],
                ),
                push_fn(
                    "transformer_blocks.0.attn.to_q.lora_up",
                    vec![dim as u64, rank as u64],
                    &vec![fill_lora; dim * rank],
                ),
                // Baked AdaLN table present in real `alibaba-pai/minimax-h3-turbo-lora@1.0.2`:
                // must be cleanly ignored by the LoRA/head extractor!
                push_fn(
                    "transformer_blocks.0.adaln_proj.table",
                    vec![layout.num_block_rows() as u64, 6, dim as u64],
                    &vec![0.0; layout.num_block_rows() * 6 * dim],
                ),
                push_fn(
                    "proj_out.weight",
                    vec![8, 4, dim as u64],
                    &vec![fill_head; 8 * 4 * dim],
                ),
                push_fn("proj_out.bias", vec![8, 4], &[fill_head; 8 * 4]),
                push_fn(
                    "audio_proj_out.weight",
                    vec![8, 2, dim as u64],
                    &vec![fill_head; 8 * 2 * dim],
                ),
                push_fn("audio_proj_out.bias", vec![8, 2], &[fill_head; 8 * 2]),
            ];
            let mut assets = BTreeMap::new();
            assets.insert("timestep-plan.json".into(), plan_obj.clone());
            Component {
                name: comp_name.to_owned(),
                class: ClassRef::new("cozy", "1.0.0", "MiniMaxH3TurboOverlay"),
                config: Config::new(),
                tensors,
                assets,
                config_file: None,
            }
        };

        let fl2va_comp = make_component("fl2va_turbo", 0.25, 1.5, &mut push_f32_tensor);
        let ref2va_comp = make_component("ref2va_turbo", 0.75, 2.5, &mut push_f32_tensor);
        let pad = (align - (chunk_bytes.len() % align)) % align;
        chunk_bytes.resize(chunk_bytes.len() + pad, 0);
        let chunk_obj = store.put_bytes(&chunk_bytes).unwrap();
        let header = Header::new(
            vec![chunk_obj.clone()],
            None,
            vec![fl2va_comp, ref2va_comp],
            Metadata::new(),
        )
        .unwrap();
        let header_obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_obj).unwrap();

        // 1. FL2VA turbo request loads `fl2va_turbo` component + 8 FP32 heads + exact
        //    `timestep-plan.json` AdaLN layout (with `include_condition_video = true`)!
        let fl_req = MinimaxH3Request::from_payload(
            &json!({ "prompt": "calm ocean", "turbo": true }),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(fl_req.target_trunk(), MinimaxH3Variant::Fl2va);
        let fl_built = build_h3_adapter_stack_with_checkpoint(&fl_req, None, Some(&ck), None).unwrap();
        assert_eq!(fl_built.applied_names, vec!["transformer_turbo"]);
        assert_eq!(fl_built.adaln_layout.as_ref(), Some(&layout));
        let fl_heads = fl_built.pdd8_heads.expect("fl2va pdd8 heads");
        assert_eq!(fl_heads.evaluations(), 8);
        assert!((fl_heads.video.bias[0] - 1.5).abs() < 1e-6);
        assert!(fl_built.lora_set.is_some());

        // 2. Ref2VA turbo request loads `ref2va_turbo` component and isolates from `fl2va_turbo`!
        let img_b64 = encode_base64(&vec![120u8; 32 * 32 * 3]);
        let ref_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "subject in <Picture 1>",
                "images": [{ "width": 32, "height": 32, "rgb_base64": img_b64 }],
                "turbo": true
            }),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(ref_req.target_trunk(), MinimaxH3Variant::Ref2va);
        let ref_built =
            build_h3_adapter_stack_with_checkpoint(&ref_req, None, Some(&ck), None).unwrap();
        assert_eq!(ref_built.applied_names, vec!["transformer_ref_turbo"]);
        assert_eq!(ref_built.adaln_layout.as_ref(), Some(&layout));
        let ref_heads = ref_built.pdd8_heads.expect("ref2va pdd8 heads");
        assert_eq!(ref_heads.evaluations(), 8);
        assert!((ref_heads.video.bias[0] - 2.5).abs() < 1e-6);
        assert!(ref_built.lora_set.is_some());

        let (base, plate_ck) = tiny_h3_plate_checkpoints(dir.path(), dim);
        let user_path = dir.path().join("user.safetensors");
        fs::write(&user_path, build_tiny_plate_lora_safetensors(dim, 4, 0.25)).unwrap();
        let edit = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "follow", "edit": "motion_transfer", "plate": "guide.mp4", "turbo": true,
                "loras": [{"name": "user", "path": user_path, "strength": 0.5}]
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();
        let plate = BoundH3Plate {
            mode: PlateMode::MotionTransfer,
            checkpoint: &plate_ck,
            primary: &base,
        };
        let stack = build_h3_adapter_stack_for_trunk(
            &edit,
            edit.target_trunk(),
            None,
            None,
            Some(&ck),
            None,
            Some(plate),
        )
        .unwrap();
        assert_eq!(
            stack.applied_names,
            ["transformer_ref_turbo", "motion_transfer", "user"]
        );
        let set = stack.lora_set.unwrap();
        assert_eq!(set.adapters().len(), 3);
        assert_eq!(set.adapters()[1].name, plate.name());
        assert_eq!(set.adapters()[2].strength, 0.5);
        assert!(stack.pdd8_heads.is_some());

        // 3. Single-trunk `transformer_ref` primary checkpoint resolves `effective_trunk = Ref2va`
        //    even for a FL2VA request, selecting `ref2va_turbo` cleanly!
        let ref_only_header = Header::new(
            vec![chunk_obj],
            None,
            vec![Component {
                name: "transformer_ref".into(),
                class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                config: Config::new(),
                tensors: vec![],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ref_only_obj = store.put_bytes(&ref_only_header.to_cbor().unwrap()).unwrap();
        let ref_only_ck = store.checkpoint(&ref_only_obj).unwrap();
        let (resolved_name, resolved_trunk) =
            resolve_effective_trunk(&ref_only_ck, fl_req.target_trunk());
        assert_eq!(resolved_name, "transformer_ref");
        assert_eq!(resolved_trunk, MinimaxH3Variant::Ref2va);
        let single_trunk_built =
            build_h3_adapter_stack_for_trunk(&fl_req, resolved_trunk, None, None, Some(&ck), None, None)
                .unwrap();
        assert_eq!(single_trunk_built.applied_names, vec!["transformer_ref_turbo"]);
        assert!((single_trunk_built.pdd8_heads.unwrap().video.bias[0] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn pdd8_overlay_key_filter_accepts_adaln_tables_and_loads_base_and_turbo_tables() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
        };
        use tensorfs::store::Store;

        // 1. Key filter accepts `norm_out.table` and `*.adaln_proj.table` with and without prefix.
        assert!(is_pdd8_overlay_tensor_key("norm_out.table"));
        assert!(is_pdd8_overlay_tensor_key("ref2va_turbo.norm_out.table"));
        assert!(is_pdd8_overlay_tensor_key("fl2va_turbo.norm_out.table"));
        assert!(is_pdd8_overlay_tensor_key(
            "transformer_blocks.0.adaln_proj.table"
        ));
        assert!(is_pdd8_overlay_tensor_key(
            "ref2va_turbo.transformer_blocks.0.adaln_proj.table"
        ));
        assert!(is_pdd8_overlay_tensor_key(
            "fl2va_turbo.transformer_blocks.49.adaln_proj.table"
        ));

        // 2. End-to-end extraction from a synthetic TensorFS checkpoint strips `ref2va_turbo.`
        //    prefix and parses `AdalnPrunedHostTables` cleanly for both turbo and non-turbo base!
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("store")).unwrap();
        let align = tensorfs::format::layout::ALIGN as usize;
        let mut chunk_bytes = Vec::new();
        let mut push_f32_tensor = |key: &str, shape: Vec<u64>, vals: &[f32]| -> Tensor {
            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let offset = chunk_bytes.len() as u64;
            for &v in vals {
                chunk_bytes.extend_from_slice(&v.to_le_bytes());
            }
            Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: (vals.len() * 4) as u64,
                }),
            }
        };

        let mut tiny_cfg = MinimaxH3Config::ref2va();
        tiny_cfg.num_layers = 2;
        tiny_cfg.hidden_size = 8;
        let h = tiny_cfg.hidden_size as usize;

        let sched = minimax_h3::pdd::Pdd8Schedule::canonical().unwrap();
        let layout = sched.default_table_layout(true, true).unwrap();
        let plan_json = serde_json::to_vec(&layout.to_config_json().unwrap()).unwrap();
        let plan_obj = store.put_bytes(&plan_json).unwrap();
        let block_rows = layout.num_block_rows();
        let ts_rows = layout.num_timesteps();

        let turbo_tensors = vec![
            push_f32_tensor(
                "ref2va_turbo.transformer_blocks.0.attn.to_q.lora_down",
                vec![2, h as u64],
                &vec![0.1; 2 * h],
            ),
            push_f32_tensor(
                "ref2va_turbo.transformer_blocks.0.attn.to_q.lora_up",
                vec![h as u64, 2],
                &vec![0.1; h * 2],
            ),
            push_f32_tensor(
                "ref2va_turbo.transformer_blocks.0.adaln_proj.table",
                vec![block_rows as u64, 6, h as u64],
                &vec![0.25; block_rows * 6 * h],
            ),
            push_f32_tensor(
                "ref2va_turbo.transformer_blocks.1.adaln_proj.table",
                vec![block_rows as u64, 6, h as u64],
                &vec![0.5; block_rows * 6 * h],
            ),
            push_f32_tensor(
                "ref2va_turbo.norm_out.table",
                vec![ts_rows as u64, 2, h as u64],
                &vec![0.75; ts_rows * 2 * h],
            ),
            push_f32_tensor("ref2va_turbo.proj_out.weight", vec![8, 4, h as u64], &vec![1.0; 8 * 4 * h]),
            push_f32_tensor("ref2va_turbo.proj_out.bias", vec![8, 4], &[0.5; 8 * 4]),
            push_f32_tensor("ref2va_turbo.audio_proj_out.weight", vec![8, 2, h as u64], &vec![1.0; 8 * 2 * h]),
            push_f32_tensor("ref2va_turbo.audio_proj_out.bias", vec![8, 2], &[0.5; 8 * 2]),
        ];

        let base_tensors = vec![
            push_f32_tensor(
                "transformer_blocks.0.adaln_proj.table",
                vec![block_rows as u64, 6, h as u64],
                &vec![0.125; block_rows * 6 * h],
            ),
            push_f32_tensor(
                "transformer_blocks.1.adaln_proj.table",
                vec![block_rows as u64, 6, h as u64],
                &vec![0.375; block_rows * 6 * h],
            ),
            push_f32_tensor(
                "norm_out.table",
                vec![ts_rows as u64, 2, h as u64],
                &vec![0.625; ts_rows * 2 * h],
            ),
        ];

        let pad = (align - (chunk_bytes.len() % align)) % align;
        chunk_bytes.resize(chunk_bytes.len() + pad, 0);
        let chunk_obj = store.put_bytes(&chunk_bytes).unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("timestep-plan.json".into(), plan_obj);
        let header = Header::new(
            vec![chunk_obj],
            None,
            vec![
                Component {
                    name: "ref2va_turbo".into(),
                    class: ClassRef::new("cozy", "1.0.0", "MiniMaxH3TurboOverlay"),
                    config: Config::new(),
                    tensors: turbo_tensors,
                    assets: assets.clone(),
                    config_file: None,
                },
                Component {
                    name: "transformer_ref".into(),
                    class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                    config: Config::new(),
                    tensors: base_tensors,
                    assets,
                    config_file: None,
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let header_obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_obj).unwrap();

        let turbo_req = MinimaxH3Request::from_payload(
            &json!({ "prompt": "city skyline", "turbo": true }),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        let built = build_h3_adapter_stack_for_trunk(
            &turbo_req,
            MinimaxH3Variant::Ref2va,
            Some(&tiny_cfg),
            None,
            Some(&ck),
            None,
            None,
        )
        .unwrap();
        let turbo_tables = built
            .adaln_tables
            .expect("PDD-8 turbo overlay with norm_out.table must populate adaln_tables");
        assert_eq!(turbo_tables.block_tables.len(), 2);
        assert_eq!(turbo_tables.hidden_size, h);
        assert!((turbo_tables.block_tables[0][0] - 0.25).abs() < 1e-6);
        assert!((turbo_tables.block_tables[1][0] - 0.5).abs() < 1e-6);
        assert!((turbo_tables.norm_out_table[0] - 0.75).abs() < 1e-6);

        // 3. Base non-turbo `AdaLN-Pruned` checkpoint loader.
        let base_tables =
            load_base_adaln_tables_from_checkpoint(&ck, "transformer_ref", &tiny_cfg)
                .unwrap()
                .expect("base component with norm_out.table must load AdalnPrunedHostTables");
        assert_eq!(base_tables.block_tables.len(), 2);
        assert!((base_tables.block_tables[0][0] - 0.125).abs() < 1e-6);
        assert!((base_tables.block_tables[1][0] - 0.375).abs() < 1e-6);
        assert!((base_tables.norm_out_table[0] - 0.625).abs() < 1e-6);

        // 4. Dual-trunk prefixed raw `.safetensors` bytes (passed directly via `pdd8_overlay_bytes`)
        //    strip `{trunk_prefix}` cleanly and parse `AdalnPrunedHostTables`!
        let mut raw_hdr = BTreeMap::<String, Value>::new();
        let mut raw_payload = Vec::<u8>::new();
        let mut push_st = |k: &str, shape: &[usize], vals: &[f32]| {
            let start = raw_payload.len();
            for &v in vals {
                raw_payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = raw_payload.len();
            raw_hdr.insert(
                k.to_owned(),
                json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };
        push_st("ref2va_turbo.transformer_blocks.0.attn.to_q.lora_down", &[2, h], &vec![0.1; 2 * h]);
        push_st("ref2va_turbo.transformer_blocks.0.attn.to_q.lora_up", &[h, 2], &vec![0.1; h * 2]);
        push_st("ref2va_turbo.transformer_blocks.0.adaln_proj.table", &[block_rows, 6, h], &vec![0.3; block_rows * 6 * h]);
        push_st("ref2va_turbo.transformer_blocks.1.adaln_proj.table", &[block_rows, 6, h], &vec![0.6; block_rows * 6 * h]);
        push_st("ref2va_turbo.norm_out.table", &[ts_rows, 2, h], &vec![0.9; ts_rows * 2 * h]);
        push_st("ref2va_turbo.proj_out.weight", &[8, 4, h], &vec![1.0; 8 * 4 * h]);
        push_st("ref2va_turbo.proj_out.bias", &[8, 4], &[0.5; 8 * 4]);
        push_st("ref2va_turbo.audio_proj_out.weight", &[8, 2, h], &vec![1.0; 8 * 2 * h]);
        push_st("ref2va_turbo.audio_proj_out.bias", &[8, 2], &[0.5; 8 * 2]);
        let raw_hdr_bytes = serde_json::to_vec(&raw_hdr).unwrap();
        let mut prefixed_st = Vec::with_capacity(8 + raw_hdr_bytes.len() + raw_payload.len());
        prefixed_st.extend_from_slice(&(raw_hdr_bytes.len() as u64).to_le_bytes());
        prefixed_st.extend_from_slice(&raw_hdr_bytes);
        prefixed_st.extend_from_slice(&raw_payload);

        let raw_built = build_h3_adapter_stack_for_trunk(
            &turbo_req,
            MinimaxH3Variant::Ref2va,
            Some(&tiny_cfg),
            Some(&prefixed_st),
            None,
            Some(layout),
            None,
        )
        .unwrap();
        let raw_tables = raw_built
            .adaln_tables
            .expect("prefixed raw PDD-8 safetensors must populate adaln_tables");
        assert!((raw_tables.block_tables[0][0] - 0.3).abs() < 1e-6);
        assert!((raw_tables.block_tables[1][0] - 0.6).abs() < 1e-6);
        assert!((raw_tables.norm_out_table[0] - 0.9).abs() < 1e-6);
    }

    #[test]
    fn stereo_guide_audio_trim_aligns_both_channels_evenly() {
        let a_channels = 4usize;
        let src_ticks = 5usize;
        let target_ticks = 3usize;
        // Build distinct per-channel, per-tick rows:
        // Left channel ticks 0..5 -> 100 + tick*10 + c
        // Right channel ticks 0..5 -> 200 + tick*10 + c
        let mut rows = Vec::with_capacity(2 * src_ticks * a_channels);
        for t in 0..src_ticks {
            for c in 0..a_channels {
                rows.push((100 + t * 10 + c) as f32);
            }
        }
        for t in 0..src_ticks {
            for c in 0..a_channels {
                rows.push((200 + t * 10 + c) as f32);
            }
        }

        // No-op when already <= target_ticks.
        let untouched = trim_stereo_audio_latent_ticks(rows.clone(), a_channels, src_ticks);
        assert_eq!(untouched, rows);

        // Trim 5 -> 3 ticks evenly across L and R.
        let trimmed = trim_stereo_audio_latent_ticks(rows, a_channels, target_ticks);
        assert_eq!(trimmed.len(), 2 * target_ticks * a_channels);
        let left = &trimmed[..target_ticks * a_channels];
        let right = &trimmed[target_ticks * a_channels..];
        for t in 0..target_ticks {
            for c in 0..a_channels {
                assert_eq!(left[t * a_channels + c], (100 + t * 10 + c) as f32);
                assert_eq!(right[t * a_channels + c], (200 + t * 10 + c) as f32);
            }
        }
    }

    #[test]
    fn audio_vae_context_selection_falls_back_to_cpu_when_engine_is_not_cuda_and_rewinds_scratch() {
        assert_eq!(H3_AUDIO_VAE_CUDA_SCRATCH_BYTES, 256 * 1024 * 1024);
        assert_eq!(H3_AUDIO_VAE_CPU_SCRATCH_BYTES, 64 * 1024 * 1024);

        let cpu_engine = Engine::cpu(SmArch::Sm120);
        assert!(!cpu_engine.is_cuda());
        let audio_ctx = build_audio_vae_step_ctx(&cpu_engine).expect("build CPU audio_ctx");
        assert!(
            !audio_ctx.engine().is_cuda(),
            "non-CUDA engine must fall back to CPU StepCtx"
        );
        assert_eq!(
            audio_ctx.scratch().capacity_bytes(),
            H3_AUDIO_VAE_CPU_SCRATCH_BYTES
        );

        // Verify encode_audio_condition_rows rewinds audio_ctx scratch to 0 across calls.
        let tiny_cfg = H3AudioVaeConfig::tiny_hop800();
        let lc = tiny_cfg.latent_channels;
        let vae = H3AudioVae::synthetic(tiny_cfg, 77, &audio_ctx).expect("synthetic tiny audio VAE");
        let left = vec![0.25f32; 800];
        let right = vec![-0.25f32; 800];
        let rows = encode_audio_condition_rows(Some(&vae), &audio_ctx, &left, &right, lc, false)
            .expect("encode_audio_condition_rows");
        assert_eq!(rows.len(), 2 * lc);
        assert_eq!(
            audio_ctx.scratch().cursor(),
            0,
            "encode_audio_condition_rows must rewind audio_ctx scratch cursor to 0"
        );
        let step_after_encode = audio_ctx.step_index();
        assert!(step_after_encode >= 2);
    }

    #[test]
    fn load_base_adaln_tables_parses_layout_from_component_config_without_timestep_plan_asset() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let mut tiny_cfg = MinimaxH3Config::fl2va();
        tiny_cfg.num_layers = 2;
        tiny_cfg.hidden_size = 16;
        let h = tiny_cfg.hidden_size as usize;

        let mut chunk_bytes = Vec::<u8>::new();
        let align = 4096usize;
        let mut push_f32 = |key: &str, shape: Vec<u64>, vals: &[f32]| -> Tensor {
            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let offset = chunk_bytes.len() as u64;
            for &v in vals {
                chunk_bytes.extend_from_slice(&v.to_le_bytes());
            }
            Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: (vals.len() * 4) as u64,
                }),
            }
        };

        let sched = minimax_h3::pdd::Pdd8Schedule::canonical().unwrap();
        let layout = sched.default_table_layout(true, true).unwrap();
        let block_rows = layout.num_block_rows();
        let ts_rows = layout.num_timesteps();

        let tensors = vec![
            push_f32(
                "transformer_blocks.0.adaln_proj.table",
                vec![block_rows as u64, 6, h as u64],
                &vec![0.25f32; block_rows * 6 * h],
            ),
            push_f32(
                "transformer_blocks.1.adaln_proj.table",
                vec![block_rows as u64, 6, h as u64],
                &vec![0.5f32; block_rows * 6 * h],
            ),
            push_f32(
                "norm_out.table",
                vec![ts_rows as u64, 2, h as u64],
                &vec![0.75f32; ts_rows * 2 * h],
            ),
        ];
        let pad = (align - (chunk_bytes.len() % align)) % align;
        chunk_bytes.resize(chunk_bytes.len() + pad, 0);
        let chunk_obj = store.put_bytes(&chunk_bytes).unwrap();

        // Put AdaLN layout keys ONLY inside `comp.config` (no `timestep-plan.json` asset!).
        let mut comp_cfg = Config::new();
        let layout_doc = layout.to_config_json().unwrap();
        for (k, v) in layout_doc.as_object().unwrap() {
            comp_cfg.insert(k.clone(), v.clone());
        }

        let header = Header::new(
            vec![chunk_obj],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                config: comp_cfg,
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .unwrap();

        let tables = load_base_adaln_tables_from_checkpoint(&ck, "transformer", &tiny_cfg)
            .expect("comp.config AdaLN layout must parse via tensorfs::format::config_json")
            .expect("component with norm_out.table must return Some(AdalnPrunedHostTables)");
        assert_eq!(tables.block_tables.len(), 2);
        assert_eq!(tables.hidden_size, h);
        assert!((tables.block_tables[0][0] - 0.25).abs() < 1e-6);
        assert!((tables.block_tables[1][0] - 0.5).abs() < 1e-6);
        assert!((tables.norm_out_table[0] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn pdd8_manifest_sha256_preserved_from_overlay_bytes_and_file_path() {
        let dir = tempfile::tempdir().unwrap();
        let dim = 8usize;
        let rank = 2usize;
        let mut data = Vec::new();
        let mut meta = serde_json::Map::new();
        let mut push = |name: &str, shape: Vec<usize>, vals: &[f32]| {
            let start = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            meta.insert(
                name.to_owned(),
                json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
            );
        };
        push("transformer_blocks.0.attn.to_q.lora_down", vec![rank, dim], &vec![0.1; rank * dim]);
        push("transformer_blocks.0.attn.to_q.lora_up", vec![dim, rank], &vec![0.2; dim * rank]);
        push("proj_out.weight", vec![8, 4, dim], &vec![0.5; 8 * 4 * dim]);
        push("proj_out.bias", vec![8, 4], &[0.5; 8 * 4]);
        push("audio_proj_out.weight", vec![8, 2, dim], &vec![0.5; 8 * 2 * dim]);
        push("audio_proj_out.bias", vec![8, 2], &[0.5; 8 * 2]);

        let hdr_bytes = serde_json::to_vec(&Value::Object(meta)).unwrap();
        let mut st_bytes = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
        st_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&hdr_bytes);
        st_bytes.extend_from_slice(&data);
        let expected_manifest = format!("sha256:{}", hex_digest(&st_bytes));

        // 1. Built from raw bytes -> exact `sha256:<hex>` manifest recorded.
        let req_bytes = MinimaxH3Request::from_payload(
            &json!({ "prompt": "calm ocean", "turbo": true }),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        let built_bytes = build_h3_adapter_stack(&req_bytes, Some(&st_bytes), None).unwrap();
        assert_eq!(
            built_bytes.pdd8_manifest_sha256.as_deref(),
            Some(expected_manifest.as_str())
        );

        // 2. Built from `pdd8_overlay_path` -> identical `sha256:<hex>` manifest recorded.
        let overlay_path = dir.path().join("pdd8_turbo.safetensors");
        fs::write(&overlay_path, &st_bytes).unwrap();
        let mut req_file = req_bytes.clone();
        req_file.pdd8_overlay_path = Some(overlay_path);
        let built_file = build_h3_adapter_stack(&req_file, None, None).unwrap();
        assert_eq!(
            built_file.pdd8_manifest_sha256.as_deref(),
            Some(expected_manifest.as_str())
        );

        // 3. Non-turbo request records `None`.
        let mut req_base = req_bytes;
        req_base.turbo = false;
        let built_base = build_h3_adapter_stack(&req_base, Some(&st_bytes), None).unwrap();
        assert!(built_base.pdd8_manifest_sha256.is_none());
    }

    #[test]
    fn minimax_h3_upscale_payload_parsing_plan_dispatch_and_e2e_cpu_refine() {
        use minimax_h3::regenerate::LatentResizer3DConfig;
        use strassen::weights::WeightLoader;

        // 1. Entrypoint detection & payload parsing (default 1440p, strength 0.7, ShotVideo, mention strip).
        assert!(is_minimax_h3_upscale_entrypoint("upscale"));
        assert!(is_minimax_h3_upscale_entrypoint("regenerate_shot"));
        assert!(!is_minimax_h3_upscale_entrypoint("generate"));

        let mut inputs = BTreeMap::new();
        inputs.insert("asset://take1".into(), PathBuf::from("/tmp/take1.mp4"));
        let req_default = MinimaxH3UpscaleRequest::from_payload(
            &json!({
                "video": {
                    "file": "asset://take1",
                    "description": "<Ada> walking through rain"
                }
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(req_default.resolution, RegenerateResolution::R1440p);
        assert_eq!(req_default.strength, 0.7);
        assert_eq!(req_default.prompt, "Ada walking through rain");
        assert!(req_default.warnings.is_empty());

        // 2. Strength snapping + 1080p / 2160p target resolution parsing.
        let req_4k = MinimaxH3UpscaleRequest::from_payload(
            &json!({
                "video": "asset://take1",
                "prompt": "crisp daylight",
                "to": "2160p",
                "strength": 0.76,
                "quality": "full",
                "seed": 1234
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(req_4k.resolution, RegenerateResolution::R2160p);
        assert_eq!(req_4k.strength, 0.8);
        assert_eq!(req_4k.preset, RegeneratePreset::Full);
        assert_eq!(req_4k.seed, Some(1234));
        assert!(
            req_4k.warnings.iter().any(|w| w.contains("nearest served")),
            "expected strength snap warning, got {:?}",
            req_4k.warnings
        );

        let plan_4k =
            Regenerate2kPlan::build(7, (768, 1344), req_4k.resolution, req_4k.strength, req_4k.preset)
                .unwrap();
        assert_eq!(plan_4k.computed_hw, (2176, 3840));
        assert_eq!(plan_4k.kept_hw, (2160, 3840));
        assert_eq!(plan_4k.upscale_passes_latent_hw.len(), 2); // 1440p ceiling -> 2160p

        // 3. Reject missing video loudly.
        assert!(MinimaxH3UpscaleRequest::from_payload(&json!({}), &inputs).is_err());

        // 4. End-to-end CPU `execute_minimax_h3_upscale_with_components` with real tiny
        //    `LatentResizer3D` + FL2VA `MinimaxH3Pipeline` + preserved stereo audio!
        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let engine = Engine::cpu(SmArch::Sm120);
        let mut h3_cfg = tiny_synthetic_h3_config();
        h3_cfg.variant = MinimaxH3Variant::Fl2va;
        let mut pipeline =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), h3_cfg, QuantLane::Bf16, 55, false)
                .unwrap()
                .with_scratch_bytes(32 * 1024 * 1024);

        let rz_cfg = LatentResizer3DConfig {
            in_channels: 24,
            channels: 8,
            in_blocks: 1,
            out_blocks: 1,
            embed_dim: 4,
            norm_num_groups: 4,
            norm_eps: 1e-5,
            temporal_every: 2,
            temporal_kernel: 3,
        };
        let rz_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let resizer = LatentResizer3D::load(&rz_cfg, &rz_loader).unwrap();
        let audio_ctx = build_audio_vae_step_ctx(&engine).unwrap();

        let sock = dir.path().join("h3-upscale-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            64,
            4,
            vec![1; 4],
            vec![H3_QWEN3_VL_LAYER_OUT],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        // 5-frame 64x64 inline source video with a real 32 kHz stereo sine tone to verify preservation.
        let src_w = 64u32;
        let src_h = 64u32;
        let src_frames = 5usize;
        let rgb_frames = vec![96u8; src_frames * (src_w as usize) * (src_h as usize) * 3];
        let aud_samples = 6667usize;
        let tone: Vec<f32> = (0..aud_samples)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 32000.0).sin())
            .collect();
        let up_req = MinimaxH3UpscaleRequest {
            video: MediaSource::InlineVideo {
                width: src_w,
                height: src_h,
                rgb_frames,
                num_frames: src_frames,
                fps: 24.0,
                audio_stereo: Some((tone.clone(), tone)),
            },
            latents: None,
            prompt: "studio lantern".into(),
            resolution: RegenerateResolution::R768p, // keep 64x64 refine fast on CPU
            strength: 0.7,
            preset: RegeneratePreset::Standard,
            seed: Some(99),
            warnings: Vec::new(),
            precomputed_hidden_states: None,
            regenerate_lora_path: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        };

        let mut progress_buf = Vec::new();
        let out = execute_minimax_h3_upscale_with_components(
            "req-h3-upscale-e2e",
            &up_req,
            &mut pipeline,
            Some(&resizer),
            None,
            None,
            None,
            &audio_ctx,
            &llm_cfg,
            None,
            None,
            true,
            dir.path(),
            Arc::new(AtomicBool::new(false)),
            &mut progress_buf,
        )
        .unwrap();
        srv.join().unwrap();

        assert!(!out.cancelled);
        assert_eq!((out.width, out.height), (64, 64));
        assert_eq!(out.num_frames, 5);
        assert_eq!(out.fps, 24);
        assert_eq!(out.steps, 2); // strength 0.7 -> 2 shifted Euler steps
        assert_eq!(out.upscale_resolution, Some(RegenerateResolution::R768p));
        assert_eq!(out.upscale_strength, Some(0.7));
        assert!(!out.mp4_bytes.is_empty());
        let mut cursor = std::io::Cursor::new(&progress_buf);
        let mut stages = Vec::new();
        while let Some(raw) = executor_api::read_frame(&mut cursor).unwrap() {
            let frame: executor_api::Frame = serde_json::from_slice(&raw).unwrap();
            stages.push(frame.stage);
        }
        assert!(
            stages.iter().any(|s| s == "encoding_draft"),
            "upscale must emit encoding_draft progress telemetry; got stages={stages:?}"
        );
        assert!(
            stages.iter().any(|s| s == "encoding prompt"),
            "upscale must emit encoding prompt progress telemetry; got stages={stages:?}"
        );
        assert!(
            stages.iter().any(|s| s == "decoding"),
            "upscale must emit decoding progress telemetry; got stages={stages:?}"
        );

        let out_mp4 = dir.path().join("verified_upscale.mp4");
        fs::write(&out_mp4, &out.mp4_bytes).unwrap();
        let probed = Mp4Reader::probe(&out_mp4).unwrap();
        assert_eq!((probed.width, probed.height), (64, 64));
        assert!(probed.has_audio, "upscaled MP4 must preserve original audio track");
        let decoded = Mp4Reader::read_video_frames_rgb8(&out_mp4, 0, None).unwrap();
        assert_eq!(decoded.frame_count, 5);
        let max_rgb = decoded.data.iter().copied().max().unwrap_or(0);
        assert!(
            max_rgb > 0,
            "upscaled MP4 frames must be non-black (regression guard for audio 0.0/0.0 NaN bomb)"
        );

        // 5. `load_regenerate_2k_overlay_from_checkpoint` preserves `.lora.down.weight` /
        //    `.lora.up.weight` / `.alpha` keys via `parse_h3_adapter_key`.
        let store = tensorfs::store::Store::open(dir.path().join("reg-overlay-store")).unwrap();
        let mut raw = Vec::<u8>::new();
        let mut tensors = Vec::<tensorfs::format::Tensor>::new();
        let mut add_t = |key: &str, shape: Vec<u64>, vals: &[f32]| {
            let align = tensorfs::format::layout::ALIGN as usize;
            let rem = raw.len() % align;
            if rem != 0 {
                raw.resize(raw.len() + (align - rem), 0);
            }
            let offset = raw.len() as u64;
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let length = (vals.len() * 4) as u64;
            tensors.push(tensorfs::format::Tensor {
                key: key.to_owned(),
                dtype: tensorfs::format::Dtype::F32,
                shape,
                body: tensorfs::format::Body::Data(tensorfs::format::Location {
                    chunk: 0,
                    offset,
                    length,
                }),
            });
        };
        let dim = pipeline.config().hidden_size as usize;
        add_t(
            "fl2va_regenerate.transformer_blocks.0.attn.to_q.lora.down.weight",
            vec![2, dim as u64],
            &vec![0.1_f32; 2 * dim],
        );
        add_t(
            "fl2va_regenerate.transformer_blocks.0.attn.to_q.lora.up.weight",
            vec![dim as u64, 2],
            &vec![0.2_f32; dim * 2],
        );
        add_t(
            "fl2va_regenerate.transformer_blocks.0.attn.to_q.alpha",
            vec![1],
            &[4.0_f32],
        );
        let chunk_ref = store.put_bytes(&raw).unwrap();
        let hdr = tensorfs::format::Header::new(
            vec![chunk_ref],
            None,
            vec![tensorfs::format::Component {
                name: "fl2va_regenerate".into(),
                class: tensorfs::format::ClassRef::new("cozy", "0.1.0", "H3Regenerate2kOverlay"),
                config: tensorfs::format::Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        let reg_ck = store
            .checkpoint(&store.put_bytes(&hdr.to_cbor().unwrap()).unwrap())
            .unwrap();
        let fallback_plan = Regenerate2kPlan::build(
            2,
            (64, 64),
            RegenerateResolution::R768p,
            0.7,
            RegeneratePreset::Standard,
        )
        .unwrap();
        let loaded_ov = load_regenerate_2k_overlay_from_checkpoint(
            &reg_ck,
            pipeline.config(),
            &fallback_plan.adaln_layout,
        )
        .expect("overlay with .lora.down.weight/.lora.up.weight/.alpha must load cleanly");
        let lora_set = loaded_ov
            .lora_set
            .expect("lora_set must preserve .lora.down/.lora.up/.alpha tensors");
        let deltas = lora_set.deltas_for("transformer_blocks.0.attn.to_q");
        assert_eq!(deltas.len(), 1);
        // alpha=4.0, rank=2 -> lora_scale = 4.0 / 2.0 = 2.0 (proves `.alpha` was NOT dropped!).
        assert!(
            (deltas[0].lora_scale - 2.0).abs() < 1e-5,
            "expected lora_scale=2.0 from preserved .alpha=4.0 / rank=2, got {}",
            deltas[0].lora_scale
        );
    }

    #[test]
    fn minimax_h3_upscale_stage4_latent_resizer_normalizes_and_passes_scale() {
        use minimax_h3::regenerate::LatentResizer3DConfig;
        use strassen::weights::WeightLoader;

        let engine = Engine::cpu(SmArch::Sm120);
        let rz_cfg = LatentResizer3DConfig {
            in_channels: 24,
            channels: 8,
            in_blocks: 1,
            out_blocks: 1,
            embed_dim: 4,
            norm_num_groups: 4,
            norm_eps: 1e-5,
            temporal_every: 2,
            temporal_kernel: 3,
        };
        let rz_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 131);
        let resizer = LatentResizer3D::load(&rz_cfg, &rz_loader).unwrap();

        let src_shape = [1usize, 24, 2, 2, 2];
        let (dst_h, dst_w) = (4usize, 6usize);
        let expected_scale = (((dst_h as f32) / (src_shape[3] as f32))
            + ((dst_w as f32) / (src_shape[4] as f32)))
            * 0.5_f32;
        assert!((expected_scale - 2.5_f32).abs() < 1e-6);

        let lat_vals: Vec<f32> = (0..24 * 2 * 2 * 2)
            .map(|i| 0.5 * ((i as f32) * 0.13).sin() - 0.1)
            .collect();

        let (got_shape, got_vals) =
            run_latent_resizer_pass(&engine, &resizer, &lat_vals, src_shape, dst_h, dst_w).unwrap();
        assert_eq!(got_shape, [1, 24, 2, dst_h, dst_w]);

        // Reference: explicit `(z - mean) / std` -> `resizer.forward(..., Some(scale), Some(target_thw))` -> `y * std + mean`.
        let stats =
            LatentStats::new(H3_VIDEO_LATENT_MEAN.to_vec(), H3_VIDEO_LATENT_STD.to_vec()).unwrap();
        let mut norm_in = lat_vals.clone();
        stats.normalize_slice_in_place(&mut norm_in, 1).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let x_norm = ctx.from_host_f32(&norm_in, src_shape).unwrap();
        let y_norm = resizer
            .forward(&ctx, &x_norm, Some(expected_scale), Some((2, dst_h, dst_w)))
            .unwrap();
        let mut ref_vals = ctx.to_host_f32(&y_norm.contiguous(&ctx).unwrap()).unwrap();
        stats.denormalize_slice_in_place(&mut ref_vals, 1).unwrap();

        let max_err = got_vals
            .iter()
            .zip(ref_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-6,
            "run_latent_resizer_pass must match explicit normalize -> forward(Some(scale)) -> denormalize (max_err={max_err})"
        );

        // Must diverge cleanly from BOTH the unnormalized-input bug AND the `scale = None` bug!
        let x_raw = ctx.from_host_f32(&lat_vals, src_shape).unwrap();
        let y_raw_no_scale = resizer
            .forward(&ctx, &x_raw, None, Some((2, dst_h, dst_w)))
            .unwrap();
        let raw_vals = ctx
            .to_host_f32(&y_raw_no_scale.contiguous(&ctx).unwrap())
            .unwrap();
        let diff_vs_unnorm = got_vals
            .iter()
            .zip(raw_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_vs_unnorm > 1e-3,
            "normalized+scaled pass must diverge cleanly from unnormalized/scale=None pass (diff={diff_vs_unnorm})"
        );

        let y_norm_no_scale = resizer
            .forward(&ctx, &x_norm, None, Some((2, dst_h, dst_w)))
            .unwrap();
        let mut norm_no_scale_vals = ctx
            .to_host_f32(&y_norm_no_scale.contiguous(&ctx).unwrap())
            .unwrap();
        stats
            .denormalize_slice_in_place(&mut norm_no_scale_vals, 1)
            .unwrap();
        let diff_vs_no_scale = got_vals
            .iter()
            .zip(norm_no_scale_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_vs_no_scale > 1e-5,
            "passing Some(scale) must measurably shift scale embedding vs None (diff={diff_vs_no_scale})"
        );
    }

    #[test]
    fn minimax_h3_upscale_draft_hw_scales_small_videos_to_768p_for_upscaling() {
        // Low-res 480x272 landscape input targeting 1440p must scale draft UP to canonical
        // (768, 1344) so `LatentResizer3D` runs at ~1.875x (inside trained [1.0, 4.0]) rather
        // than an OOD 5.0x pass that produces vertical/grid striping!
        let draft_1440 = resolve_upscale_draft_hw(272, 480, RegenerateResolution::R1440p);
        assert_eq!(draft_1440, (768, 1344));
        let plan_1440 = Regenerate2kPlan::build(
            7,
            draft_1440,
            RegenerateResolution::R1440p,
            0.7,
            RegeneratePreset::Standard,
        )
        .unwrap();
        assert_eq!(plan_1440.computed_hw, (1440, 2560));
        assert_eq!(plan_1440.upscale_passes_latent_hw, vec![(90, 160)]);

        // Portrait 272x480 input targeting 1440p scales draft UP to (1344, 768).
        let draft_portrait = resolve_upscale_draft_hw(480, 272, RegenerateResolution::R1440p);
        assert_eq!(draft_portrait, (1344, 768));
        let plan_portrait = Regenerate2kPlan::build(
            7,
            draft_portrait,
            RegenerateResolution::R1440p,
            0.7,
            RegeneratePreset::Standard,
        )
        .unwrap();
        assert_eq!(plan_portrait.computed_hw, (2560, 1440));
        assert_eq!(plan_portrait.upscale_passes_latent_hw, vec![(160, 90)]);

        // Square 512x512 input targeting 1440p scales draft UP to (1024, 1024) -> ~1.875x pass.
        let draft_sq = resolve_upscale_draft_hw(512, 512, RegenerateResolution::R1440p);
        assert_eq!(draft_sq, (1024, 1024));
        let plan_sq = Regenerate2kPlan::build(
            7,
            draft_sq,
            RegenerateResolution::R1440p,
            0.7,
            RegeneratePreset::Standard,
        )
        .unwrap();
        let (dst_h, dst_w) = plan_sq.upscale_passes_latent_hw[0];
        assert!(
            dst_h <= (draft_sq.0 as usize / 16) * 4 && dst_w <= (draft_sq.1 as usize / 16) * 4,
            "square 512x512 draft resizer hop must stay <= 4.0x"
        );

        // Refine-only `R768p` (zero resizer passes) preserves small aligned canvases.
        assert_eq!(
            resolve_upscale_draft_hw(64, 64, RegenerateResolution::R768p),
            (64, 64)
        );
    }

    #[test]
    fn minimax_h3_steppe_upscale_hook_doubles_resolution_and_fps_preserving_audio() {
        let inputs = BTreeMap::new();

        // 1. Default MiniMax-H3 request leaves Steppe disabled (`None`) — 100% unchanged behavior.
        let plain_req = MinimaxH3Request::from_payload(
            &json!({ "prompt": "a quiet mountain stream", "width": 64, "height": 64, "num_frames": 22 }),
            "minimax-h3",
            &inputs,
        )
        .unwrap();
        assert!(plain_req.steppe_upscale.is_none());
        assert!(!plain_req.summary_features().contains_key("steppe_upscale"));

        // 1b. Fail fast at `from_payload` when temporal 2x is requested with T_s < 7 (num_frames = 5 -> T_s = 2).
        for bad_steppe in [
            json!("temporal"),
            json!("spatiotemporal"),
            json!({ "mode": "temporal" }),
            json!({ "mode": "spatiotemporal" }),
            json!({ "spatial": true, "temporal": true }),
        ] {
            let err = MinimaxH3Request::from_payload(
                &json!({
                    "prompt": "short clip",
                    "width": 64,
                    "height": 64,
                    "num_frames": 5,
                    "steppe_upscale": bad_steppe
                }),
                "minimax-h3",
                &inputs,
            )
            .expect_err("temporal Steppe upscale with T_s=2 (num_frames=5) must fail fast at parse");
            assert!(
                err.contains("T_s >= 7"),
                "expected T_s >= 7 diagnostic, got {err}"
            );
        }

        // 2. Request with `steppe_upscale` parses mode, preset, HFF, and tiling options cleanly.
        let req_steppe = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "a golden eagle soaring",
                "width": 64,
                "height": 64,
                "num_frames": 22,
                "steps": 1,
                "seed": 17,
                "steppe_upscale": {
                    "mode": "spatiotemporal",
                    "preset": "4step",
                    "steps": 1,
                    "tile_rows": 0,
                    "tile_cols": 0,
                    "temporal_window": 0
                }
            }),
            "minimax-h3",
            &inputs,
        )
        .unwrap();
        let steppe_opts = req_steppe.steppe_upscale.as_ref().expect("steppe_upscale parsed");
        assert_eq!(steppe_opts.upscale_mode, SteppeUpscaleMode::Spatiotemporal);
        assert_eq!(steppe_opts.sampling_mode, SteppeMode::Fast4Step);
        assert!(req_steppe.summary_features().contains_key("steppe_upscale"));

        // 3. End-to-end CPU execution through `execute_minimax_h3_with_components_and_steppe`:
        //    64x64 @ 22 frames (7 latents, 24fps) -> 128x128 @ 39 frames (12 latents, 48fps) with audio preserved!
        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let engine = Engine::cpu(SmArch::Sm120);
        let mut h3_cfg = tiny_synthetic_h3_config();
        h3_cfg.variant = MinimaxH3Variant::Fl2va;
        let mut h3_pipe =
            MinimaxH3Pipeline::synthetic(Arc::clone(&engine), h3_cfg, QuantLane::Bf16, 19, false)
                .unwrap()
                .with_scratch_bytes(32 * 1024 * 1024);

        let steppe_cfg = steppe_h3_video::SteppeH3VideoConfig {
            in_channels: 24,
            width: 32,
            depth: 2,
            head_dim: 16,
            mlp_ratio: 2,
            condition_dim: 32,
            frequency_dim: 16,
            source_encoder_blocks: 1,
            source_encoder_groups: 8,
            spatiotemporal_every: 2,
            window_size: 8,
            rope_base: 100.0,
            norm_eps: 1e-6,
            guided: true,
        };
        let steppe_loader =
            strassen::weights::WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 23);
        let steppe_model =
            steppe_h3_video::SteppeH3VideoTransformer::load(steppe_cfg, &steppe_loader).unwrap();
        let steppe_pipe = SteppeH3VideoPipeline::new(Arc::clone(&engine), steppe_model);
        let audio_ctx = build_audio_vae_step_ctx(&engine).unwrap();

        let sock = dir.path().join("h3-steppe-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            64,
            4,
            vec![1; 4],
            vec![H3_QWEN3_VL_LAYER_OUT],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let mut progress_buf = Vec::new();
        let out = execute_minimax_h3_with_components_and_steppe(
            "req-h3-steppe-e2e",
            &req_steppe,
            &mut h3_pipe,
            None,
            None,
            None,
            &audio_ctx,
            &llm_cfg,
            None,
            None,
            true,
            Some(&steppe_pipe),
            dir.path(),
            Arc::new(AtomicBool::new(false)),
            &mut progress_buf,
        )
        .unwrap();
        srv.join().unwrap();

        assert!(!out.cancelled);
        assert!(!out.mp4_bytes.is_empty());
        assert_eq!(out.width, 128);
        assert_eq!(out.height, 128);
        assert_eq!(out.num_frames, 39);
        assert_eq!(out.fps, H3_FPS * 2);

        // Verify the muxed MP4 actually carries the doubled dimensions and audio stream!
        let probe_path = dir.path().join("steppe-probe.mp4");
        fs::write(&probe_path, &out.mp4_bytes).unwrap();
        let probed = Mp4Reader::probe(&probe_path).unwrap();
        assert_eq!(probed.width, 128);
        assert_eq!(probed.height, 128);
        assert!(probed.has_audio, "Steppe temporal 2x mux must preserve the stereo audio track");
    }

    #[test]
    fn opt_in_profile_and_attention_backend_request_parsing_and_loud_refusals() {
        let inputs = BTreeMap::new();

        // 1. Owner decision (2026-12-11) + Owner decision (2026-12-13): default MiniMax-H3
        //    `generate` request uses `turbo = true` + `InferenceProfile::Fast` (4+4 Hybrid Sol on
        //    Turbo, 10+20 on Regular when `turbo = false`, 1+rest on Regenerate-2K).
        let default_req =
            MinimaxH3Request::from_payload(&json!({"prompt": "cinematic neon"}), "generate", &inputs)
                .unwrap();
        assert!(default_req.turbo);
        assert_eq!(default_req.profile, InferenceProfile::Fast);
        assert_eq!(default_req.attention_backend, None);
        let default_pol_4090 = default_req.resolve_attention_policy(SmArch::Sm89).unwrap();
        assert_eq!(default_pol_4090.backend, AttentionBackend::SolInt8);
        assert_eq!(default_pol_4090.dense_first_steps, 4);
        assert_eq!(default_pol_4090.min_seq_len, 0);

        let regular_req = MinimaxH3Request::from_payload(
            &json!({"prompt": "cinematic neon", "turbo": false}),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(!regular_req.turbo);
        let regular_pol_4090 = regular_req.resolve_attention_policy(SmArch::Sm89).unwrap();
        assert_eq!(regular_pol_4090.backend, AttentionBackend::SolInt8);
        assert_eq!(regular_pol_4090.dense_first_steps, 10);
        assert_eq!(regular_pol_4090.min_seq_len, 0);
        let default_turbo_req = MinimaxH3Request::from_payload(
            &json!({"prompt": "cinematic neon"}),
            "generate_turbo",
            &inputs,
        )
        .unwrap();
        assert_eq!(default_turbo_req.profile, InferenceProfile::Fast);
        let default_turbo_4090 = default_turbo_req.resolve_attention_policy(SmArch::Sm89).unwrap();
        assert_eq!(default_turbo_4090.backend, AttentionBackend::SolInt8);
        assert_eq!(default_turbo_4090.dense_first_steps, 4);
        assert_eq!(default_turbo_4090.min_seq_len, 0);
        let default_pol_h100 = default_turbo_req.resolve_attention_policy(SmArch::Sm90).unwrap();
        assert_eq!(default_pol_h100.backend, AttentionBackend::SolWgmma);
        assert_eq!(default_pol_h100.dense_step_backend, AttentionBackend::Sage2Fp8);
        assert_eq!(
            default_pol_h100.min_seq_len,
            strassen::adapter::H3_DATACENTER_MIN_SOL_SEQ_LEN
        );
        // Hopper H100 uses native WGMMA Sage2Fp8 on dense warmup / short sequences (< 16k),
        // and native WGMMA SolWgmma on long 5s/15s clips (33k–99k tokens).
        assert_eq!(
            default_pol_h100
                .effective_backend(SmArch::Sm90, 5, 4, 8, 8_192, 512, false)
                .unwrap(),
            AttentionBackend::Sage2Fp8
        );
        for seq_len in [33_000usize, 99_000] {
            assert_eq!(
                default_pol_h100
                    .effective_backend(SmArch::Sm90, 5, 4, 8, seq_len, 1000, false)
                    .unwrap(),
                AttentionBackend::SolWgmma
            );
        }
        let default_pol_b300 = default_turbo_req.resolve_attention_policy(SmArch::Sm103).unwrap();
        assert_eq!(default_pol_b300.backend, AttentionBackend::SolFp8);
        assert_eq!(default_pol_b300.dense_step_backend, AttentionBackend::Fp8Dense);

        // Explicit `profile: "quality"` and `"exact"` opt into 100% lossless dense attention.
        for lossless in ["quality", "exact"] {
            let lossless_req = MinimaxH3Request::from_payload(
                &json!({"prompt": "cinematic neon", "profile": lossless}),
                "generate",
                &inputs,
            )
            .unwrap();
            let lossless_pol = lossless_req.resolve_attention_policy(SmArch::Sm89).unwrap();
            assert_eq!(lossless_pol.backend, AttentionBackend::Auto);
            assert_eq!(lossless_pol.dense_first_steps, 0);
        }

        // Default MiniMax-H3 upscale/regenerate also uses `InferenceProfile::Fast` (`1+rest`).
        let default_up = MinimaxH3UpscaleRequest::from_payload(
            &json!({"video": "/tmp/in.mp4", "prompt": "cinematic neon"}),
            &inputs,
        )
        .unwrap();
        assert_eq!(default_up.profile, InferenceProfile::Fast);
        let up_pol_5090 = default_up.resolve_attention_policy(SmArch::Sm120).unwrap();
        assert_eq!(up_pol_5090.backend, AttentionBackend::SolInt8);
        assert_eq!(up_pol_5090.dense_first_steps, 1);

        // 2. Explicit `profile: "fast"` on turbo resolves Sol 4+4 on SM89 and SolFp8 on SM103,
        //    and explicit `attention_backend: "sol-int8"` on SM90 clears `min_seq_len` to 0.
        let fast_turbo = MinimaxH3Request::from_payload(
            &json!({"prompt": "neon", "turbo": true, "profile": "fast"}),
            "generate_turbo",
            &inputs,
        )
        .unwrap();
        assert_eq!(fast_turbo.profile, InferenceProfile::Fast);
        let pol_4090 = fast_turbo.resolve_attention_policy(SmArch::Sm89).unwrap();
        assert_eq!(pol_4090.backend, AttentionBackend::SolInt8);
        assert_eq!(pol_4090.dense_first_steps, 4);
        let pol_b300 = fast_turbo.resolve_attention_policy(SmArch::Sm103).unwrap();
        assert_eq!(pol_b300.backend, AttentionBackend::SolFp8);
        let pinned_sol_h100 = MinimaxH3Request::from_payload(
            &json!({"prompt": "neon", "attention_backend": "sol-int8"}),
            "generate",
            &inputs,
        )
        .unwrap()
        .resolve_attention_policy(SmArch::Sm90)
        .unwrap();
        assert_eq!(pinned_sol_h100.min_seq_len, 0);
        assert_eq!(
            pinned_sol_h100
                .effective_backend(SmArch::Sm90, 5, 10, 30, 99_000, 1000, false)
                .unwrap(),
            AttentionBackend::SolInt8
        );

        // 3. Explicit `int8-dense` on Sm103 (B300) is refused loudly at policy resolution,
        //    and on supported arches (`Sm89`, `Sm120`) clears `dense_first_steps` to 0 so
        //    explicit dense pins never flip backends mid-denoise at step 5.
        let int8_pin = MinimaxH3Request::from_payload(
            &json!({"prompt": "neon", "attention_backend": "int8-dense"}),
            "generate_turbo",
            &inputs,
        )
        .unwrap();
        assert!(int8_pin.resolve_attention_policy(SmArch::Sm103).is_err());
        let int8_pol_4090 = int8_pin.resolve_attention_policy(SmArch::Sm89).unwrap();
        assert_eq!(int8_pol_4090.backend, AttentionBackend::Int8Dense);
        assert_eq!(int8_pol_4090.dense_first_steps, 0);
        let int8_pol_5090 = int8_pin.resolve_attention_policy(SmArch::Sm120).unwrap();
        assert_eq!(int8_pol_5090.backend, AttentionBackend::Int8Dense);
        assert_eq!(int8_pol_5090.dense_first_steps, 0);
        assert_eq!(
            int8_pol_5090
                .effective_backend(SmArch::Sm120, 5, 0, 8, 48000, 1000, false)
                .unwrap(),
            AttentionBackend::Int8Dense
        );
        assert_eq!(
            int8_pol_5090
                .effective_backend(SmArch::Sm120, 5, 4, 8, 48000, 1000, false)
                .unwrap(),
            AttentionBackend::Int8Dense
        );

        // 3b. `"quality"` shorthand maps to InferenceProfile when explicit `"profile"` is absent,
        //     explicit `"profile"` overrides `"quality"`, and invalid `"quality"` fails loudly.
        for (quality, expected_profile) in [
            ("full", InferenceProfile::Quality),
            ("standard", InferenceProfile::Fast),
            ("draft", InferenceProfile::Aggressive),
        ] {
            let q_req = MinimaxH3Request::from_payload(
                &json!({"prompt": "neon", "quality": quality}),
                "generate_turbo",
                &inputs,
            )
            .unwrap();
            assert_eq!(q_req.profile, expected_profile, "quality={quality}");
            let q_up = MinimaxH3UpscaleRequest::from_payload(
                &json!({"video": "/tmp/in.mp4", "prompt": "neon", "quality": quality}),
                &inputs,
            )
            .unwrap();
            assert_eq!(q_up.profile, expected_profile, "upscale quality={quality}");
        }
        let full_pol = MinimaxH3Request::from_payload(
            &json!({"prompt": "neon", "quality": "full"}),
            "generate_turbo",
            &inputs,
        )
        .unwrap()
        .resolve_attention_policy(SmArch::Sm120)
        .unwrap();
        assert_eq!(full_pol.backend, AttentionBackend::Auto);
        assert_eq!(full_pol.dense_first_steps, 0);

        let override_req = MinimaxH3Request::from_payload(
            &json!({"prompt": "neon", "quality": "full", "profile": "aggressive"}),
            "generate_turbo",
            &inputs,
        )
        .unwrap();
        assert_eq!(override_req.profile, InferenceProfile::Aggressive);

        assert!(
            MinimaxH3Request::from_payload(
                &json!({"prompt": "neon", "quality": "ultra"}),
                "generate_turbo",
                &inputs,
            )
            .is_err()
        );

        // 4. Retired backend names and unknown profiles fail loudly at `from_payload`.
        for retired in [
            "flash-attn3-fp8",
            "sageattention-fp16pv",
            "flashinfer-bf16-fp8",
            "sol-bf16-pv",
        ] {
            let err = MinimaxH3Request::from_payload(
                &json!({"prompt": "neon", "attention_backend": retired}),
                "generate",
                &inputs,
            )
            .expect_err("retired attention_backend must be refused loudly");
            assert!(err.contains("retired"), "expected retired error for {retired}: {err}");
        }
        assert!(
            MinimaxH3Request::from_payload(
                &json!({"prompt": "neon", "profile": "ultra"}),
                "generate",
                &inputs,
            )
            .is_err()
        );

        // 5. Image apps (`flux3_klein`, `qwen_image_2`, `moss_image`) default to Quality,
        //    accept opt-in `fast`/`aggressive`, and refuse retired backends loudly.
        let fk_def = crate::flux3_klein_app::Flux3KleinRequestExtras::from_payload(
            &json!({}),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!(fk_def.profile, InferenceProfile::Quality);
        assert!(
            crate::flux3_klein_app::Flux3KleinRequestExtras::from_payload(
                &json!({"attention_backend": "flash-attn3-fp8"}),
                "generate",
                &inputs,
            )
            .is_err()
        );
        let qi_fast = crate::qwen_image_2_app::QwenImage2RequestExtras::from_payload(
            &json!({"profile": "fast"}),
            &inputs,
        )
        .unwrap();
        assert_eq!(qi_fast.profile, InferenceProfile::Fast);
        let moss_agg = crate::moss_image_app::MossImageRequestExtras::from_payload(
            &json!({"profile": "aggressive"}),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!(moss_agg.profile, InferenceProfile::Aggressive);
        let img_pol = crate::resolve_image_attention_policy(
            moss_agg.profile,
            moss_agg.attention_backend,
            SmArch::Sm89,
        )
        .unwrap();
        assert_eq!(img_pol.backend, AttentionBackend::Int8Dense);
        assert_eq!(
            img_pol.min_seq_len,
            strassen::adapter::IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN
        );
        assert_eq!(img_pol.outlier_layers, vec![0]);
    }

    #[test]
    fn minimax_h3_aspect_ratio_is_not_transposed_and_parses_beats_schema() {
        let inputs = BTreeMap::new();
        let req_16_9 = MinimaxH3Request::from_payload(
            &json!({
                "beats": [
                    {"duration": 5, "description": {"text": "Barista pouring latte art"}}
                ],
                "soundscape": {"text": "Soft cafe ambience"},
                "music": {"text": "Acoustic jazz guitar"},
                "aspect_ratio": "16:9",
                "turbo": true,
                "seed": 801
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!((req_16_9.width, req_16_9.height), (1344, 768));
        assert_eq!(req_16_9.duration_s, 5);
        assert!(req_16_9.prompt.contains("Barista pouring latte art"));
        assert!(req_16_9.prompt.contains("audio: Soft cafe ambience"));
        assert!(req_16_9.prompt.contains("non_diegetic_music: Acoustic jazz guitar"));

        let req_9_16 = MinimaxH3Request::from_payload(
            &json!({
                "summary": {"text": "Neon rain in Tokyo"},
                "beats": [
                    {"duration": 4, "description": {"text": "Wide shot of wet crosswalk"}},
                    {"duration": 3, "description": {"text": "Close-up of ripples in a puddle"}}
                ],
                "aspect_ratio": "9:16"
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!((req_9_16.width, req_9_16.height), (768, 1344));
        assert_eq!(req_9_16.duration_s, 7);
        assert!(req_9_16.prompt.contains("summary:\nNeon rain in Tokyo"));
        assert!(req_9_16.prompt.contains("[Shot 1] Wide shot of wet crosswalk"));
        assert!(req_9_16.prompt.contains("At 00:04.000, Close-up of ripples in a puddle"));

        // A beat that already begins with `[Shot 1]` alongside a `summary` must not double-prefix `[Shot 1] [Shot 1]`.
        let req_prefixed = MinimaxH3Request::from_payload(
            &json!({
                "summary": {"text": "A sunlit harbor pier at golden hour"},
                "beats": [
                    {"duration": 15, "description": {"text": "[Shot 1] Medium shot of a sailor coiling rope."}}
                ]
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(req_prefixed.prompt.contains("[Shot 1] Medium shot of a sailor coiling rope."));
        assert!(!req_prefixed.prompt.contains("[Shot 1] [Shot 1]"));
    }

    #[test]
    fn minimax_h3_legacy_python_parity_defaults_edit_retake_and_carried_frames() {
        let empty = BTreeMap::new();

        // 1. Omitted or null `turbo` defaults to `true` (8 steps); explicit `turbo: false` -> 30 steps.
        let omitted = MinimaxH3Request::from_payload(
            &json!({ "prompt": "misty cedar ridge" }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(omitted.turbo);
        assert_eq!(omitted.steps, 8);

        let null_turbo = MinimaxH3Request::from_payload(
            &json!({ "prompt": "misty cedar ridge", "turbo": null }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(null_turbo.turbo);
        assert_eq!(null_turbo.steps, 8);

        let explicit_false = MinimaxH3Request::from_payload(
            &json!({ "prompt": "misty cedar ridge", "turbo": false }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(!explicit_false.turbo);
        assert_eq!(explicit_false.steps, 30);

        // 2. Explicit `steps` disables turbo (`packages/minimax-h3/h3.py:2035`), even if `turbo: true`
        //    is also passed on `generate`.
        let explicit_steps = MinimaxH3Request::from_payload(
            &json!({ "prompt": "misty cedar ridge", "steps": 40 }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(!explicit_steps.turbo);
        assert_eq!(explicit_steps.steps, 40);

        let turbo_with_steps = MinimaxH3Request::from_payload(
            &json!({ "prompt": "misty cedar ridge", "turbo": true, "steps": 50 }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(!turbo_with_steps.turbo);
        assert_eq!(turbo_with_steps.steps, 50);

        // Segment entrypoints honor explicit `turbo: false` and `turbo: true`.
        let seg_false = MinimaxH3Request::from_payload(
            &json!({ "prompt": "segment", "turbo": false }),
            "fl2va_segment",
            &empty,
        )
        .unwrap();
        assert!(!seg_false.turbo);
        assert_eq!(seg_false.steps, 30);

        let seg_true = MinimaxH3Request::from_payload(
            &json!({ "prompt": "segment", "turbo": true, "steps": null }),
            "ref2va_segment",
            &empty,
        )
        .unwrap();
        assert!(seg_true.turbo);
        assert_eq!(seg_true.steps, 8);

        // 3. `edit` schema form: `plate` is the guide video asset, `edit` defaults to `vfx_edit`.
        let edit_default = MinimaxH3Request::from_payload(
            &json!({
                "plate": "/tmp/source_plate.mp4",
                "beats": [{ "description": { "text": "add golden snow" } }]
            }),
            "edit",
            &empty,
        )
        .unwrap();
        assert_eq!(edit_default.plate, Some(PlateMode::VfxEdit));
        assert_eq!(
            edit_default.guide_video,
            Some(MediaSource::Path(PathBuf::from("/tmp/source_plate.mp4")))
        );
        assert!(edit_default.effective_prompt.contains("vfx_edit:"));
        assert!(edit_default.turbo);
        assert_eq!(edit_default.steps, 8);
        assert_eq!(edit_default.duration_s, 15);

        let edit_char_swap = MinimaxH3Request::from_payload(
            &json!({
                "plate": { "file": "/tmp/plate_obj.mp4" },
                "edit": "character_swap",
                "beats": [{ "duration": 6, "description": { "text": "swap hero" } }]
            }),
            "edit",
            &empty,
        )
        .unwrap();
        assert_eq!(edit_char_swap.plate, Some(PlateMode::CharacterSwap));
        assert_eq!(
            edit_char_swap.guide_video,
            Some(MediaSource::Path(PathBuf::from("/tmp/plate_obj.mp4")))
        );
        assert_eq!(edit_char_swap.duration_s, 6);

        // Empty `edit: ""` on `entrypoint == "edit"` defaults to `vfx_edit`.
        let edit_empty_mode = MinimaxH3Request::from_payload(
            &json!({
                "plate": "/tmp/plate_obj.mp4",
                "edit": "",
                "beats": [{ "duration": 5, "description": { "text": "fog rolls in" } }]
            }),
            "edit",
            &empty,
        )
        .unwrap();
        assert_eq!(edit_empty_mode.plate, Some(PlateMode::VfxEdit));
        assert_eq!(
            edit_empty_mode.guide_video,
            Some(MediaSource::Path(PathBuf::from("/tmp/plate_obj.mp4")))
        );

        // GPU boundary guard: turbo == true without any bound PDD-8 overlay MUST fail loudly!
        let err_no_pdd8 = ensure_h3_turbo_overlay_present(&omitted, false, false).unwrap_err();
        assert!(
            err_no_pdd8.to_string().contains("turbo_lora")
                && err_no_pdd8.to_string().contains("turbo=false"),
            "unexpected turbo overlay error: {err_no_pdd8}"
        );
        // With a bound overlay checkpoint/bytes or `turbo == false`, the guard succeeds cleanly.
        assert!(ensure_h3_turbo_overlay_present(&omitted, true, false).is_ok());
        assert!(ensure_h3_turbo_overlay_present(&omitted, false, true).is_ok());
        assert!(ensure_h3_turbo_overlay_present(&explicit_false, false, false).is_ok());

        // 4. `carried_frames` alias alongside `carry_frames`.
        let carried = MinimaxH3Request::from_payload(
            &json!({ "prompt": "carry test", "carried_frames": 39 }),
            "generate",
            &empty,
        )
        .unwrap();
        assert_eq!(carried.successor_carry_frames, 39);

        // 5. Top-level `retake` fields (`video`, `start_s`, `end_s`) matching `minimax-h3.json`.
        let top_retake = MinimaxH3Request::from_payload(
            &json!({
                "video": { "file": "/tmp/take.mp4", "latents": null, "own": false },
                "start_s": 2.0,
                "end_s": 4.5,
                "prompt": { "text": "rain starts falling", "references": [] }
            }),
            "retake",
            &empty,
        )
        .unwrap();
        let ret = top_retake.retake.as_ref().expect("top-level retake parsed");
        assert_eq!(ret.start_s, 2.0);
        assert_eq!(ret.end_s, 4.5);
        assert_eq!(
            ret.source_video,
            Some(MediaSource::Path(PathBuf::from("/tmp/take.mp4")))
        );
        assert!(top_retake.turbo);
        assert_eq!(top_retake.steps, 8);
    }

    #[test]
    fn minimax_h3_story_rs_end_to_end_payload_synthesis_and_plate_no_dangling_video_1() {
        let empty = BTreeMap::new();

        // 1. Multi-character + environment + loose world_state + character voice via `beats` + `references`.
        let req = MinimaxH3Request::from_payload(
            &json!({
                "summary": { "text": "<Theo> and <Juno> walk along <Dock> past <Layout>." },
                "beats": [
                    { "duration": 6, "description": { "text": "<Theo> (S1) hands a brass lantern to <Juno> on <Dock>." } }
                ],
                "soundscape": { "text": "Harbor gulls and creaking pilings." },
                "music": { "text": "" },
                "first_frame": "/tmp/opening.png",
                "references": [
                    {
                        "name": "Theo",
                        "asset_type": "character",
                        "description": "Grizzled captain in a navy wool coat.",
                        "image": "/tmp/theo.png",
                        "voice": "/tmp/theo_voice.wav"
                    },
                    {
                        "name": "Juno",
                        "asset_type": "character",
                        "description": "Biologist in yellow rain gear.",
                        "image": "/tmp/juno.png"
                    },
                    {
                        "name": "Dock",
                        "asset_type": "environment",
                        "description": "Foggy cedar pier at dawn.",
                        "image": "/tmp/dock.png"
                    },
                    {
                        "name": "Layout",
                        "asset_type": "environment",
                        "follow": "loose",
                        "image": "/tmp/layout.png"
                    },
                    {
                        "name": "UnmentionedProp",
                        "asset_type": "prop",
                        "image": "/tmp/unused.png"
                    }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();

        // Unmentioned prop dropped; Theo's voice expanded right after Theo (total 5: Theo, voice, Juno, Dock, Layout).
        assert_eq!(req.references.len(), 5);
        assert_eq!(req.references[0].kind, RefKind::Image);
        assert_eq!(req.references[1].kind, RefKind::Audio);
        assert_eq!(req.references[2].kind, RefKind::Image);
        assert_eq!(req.references[3].kind, RefKind::Image);
        assert_eq!(req.references[4].kind, RefKind::Image);
        assert_eq!(req.qwen3vl_mode(), Qwen3VlMode::Ref2va);

        let ep = &req.effective_prompt;
        let order: Vec<usize> = minimax_h3::story::STORY_SECTIONS
            .iter()
            .map(|sec| ep.find(&format!("{sec}:")).unwrap_or_else(|| panic!("missing {sec}: in:\n{ep}")))
            .collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]), "sections out of canonical order:\n{ep}");
        assert!(ep.contains("<Theo> is the character shown in <Picture 1>. Grizzled captain in a navy wool coat."));
        assert!(ep.contains("<Audio 1> is the voice-timbre reference for <Theo> (S1)."));
        assert!(ep.contains("<Juno> is the character shown in <Picture 2>. Biologist in yellow rain gear."));
        assert!(ep.contains("<Dock> is the background shown in <Picture 3>. Foggy cedar pier at dawn."));
        assert!(ep.contains("<Layout> is the world state shown in <Picture 4>:"));
        assert!(ep.contains("[keyframe completion + reference generation + audio reference] <Theo> and <Juno> walk along <Dock> past <Layout>."));
        assert!(ep.contains(&format!("<Theo>: {}", minimax_h3::story::KEEP_LOOK_RETENTION)));
        assert!(ep.contains("<Layout>: attribute_transfer - use the layout"));
        assert!(ep.contains("overall_soundscape:\nHarbor gulls and creaking pilings."));
        assert!(ep.contains("non_diegetic_music:\nN/A"));
        assert!(!ep.contains("UnmentionedProp"));

        // 2. Plate edit (`anchor_video`, `qwen_sees_plate == false`) MUST synthesize `[video editing + reference generation]`
        //    with exact-case trigger and ZERO dangling `<Video 1>` or `<Plate>`.
        let plate_req = MinimaxH3Request::from_payload(
            &json!({
                "plate": "/tmp/source_plate.mp4",
                "edit": "character_swap",
                "beats": [
                    { "duration": 5, "description": { "text": "Replace the runner with <Theo>." } }
                ],
                "references": [
                    { "name": "Theo", "asset_type": "character", "image": "/tmp/theo.png" }
                ]
            }),
            "edit",
            &empty,
        )
        .unwrap();
        assert_eq!(plate_req.references.len(), 1);
        assert_eq!(plate_req.references[0].kind, RefKind::Image);
        assert!(plate_req.guide_video.is_some());
        assert!(
            plate_req
                .effective_prompt
                .contains(PlateMode::CharacterSwap.prompt_trigger())
        );
        assert!(
            plate_req
                .effective_prompt
                .starts_with("body_swap:\n\nsubject_definitions:\n"),
            "plate trigger must preserve column-0 canonical section headers:\n{}",
            plate_req.effective_prompt
        );
        assert!(plate_req.effective_prompt.contains("[video editing + reference generation]"));
        assert!(plate_req.effective_prompt.contains("<Theo> is the character shown in <Picture 1>."));
        assert!(!plate_req.effective_prompt.contains("<Video 1>"));
        assert!(!plate_req.effective_prompt.contains("<Plate>"));

        // 2b. `kind: "anchor_video"` in top-level `references[]` wires into `guide_video` (never silently dropped)
        //     and refuses duplicate plates loudly.
        let anchor_ref_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "Replace subject with <Theo>.",
                "references": [
                    { "name": "Theo", "asset_type": "character", "image": "/tmp/theo.png" },
                    { "name": "SourcePlate", "kind": "anchor_video", "video": "/tmp/anchor.mp4" }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();
        assert_eq!(anchor_ref_req.references.len(), 1);
        assert_eq!(
            anchor_ref_req.guide_video,
            Some(MediaSource::Path(PathBuf::from("/tmp/anchor.mp4")))
        );
        assert!(anchor_ref_req.effective_prompt.contains("[video editing + reference generation]"));
        assert!(!anchor_ref_req.effective_prompt.contains("<Video 1>"));
        assert!(
            MinimaxH3Request::from_payload(
                &json!({
                    "plate": "/tmp/plate_a.mp4",
                    "beats": [{ "duration": 5, "description": { "text": "edit <Theo>" } }],
                    "references": [
                        { "name": "Theo", "asset_type": "character", "image": "/tmp/theo.png" },
                        { "name": "PlateB", "kind": "anchor_video", "video": "/tmp/plate_b.mp4" }
                    ]
                }),
                "edit",
                &empty,
            )
            .is_err(),
            "duplicate plate + anchor_video reference must fail loudly"
        );

        // 3. Embedded Calcifer `summary.references` + `beats[0].description.references` deduplicates
        //    repeated `<Theo>` cleanly even when `inputs_map` maps distinct per-field spool paths!
        let mut calcifer_inputs = BTreeMap::new();
        calcifer_inputs.insert(
            "summary.references.0.file".to_owned(),
            PathBuf::from("/spool/000-summary.references.0.file"),
        );
        calcifer_inputs.insert(
            "beats.0.description.references.0.file".to_owned(),
            PathBuf::from("/spool/001-beats.0.description.references.0.file"),
        );
        let calcifer_ref2va = MinimaxH3Request::from_payload(
            &json!({
                "summary": {
                    "text": "<Theo> crosses the pier.",
                    "references": [
                        { "key": "Theo", "type": "image", "file": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "description": "Navy wool coat." }
                    ]
                },
                "beats": [
                    {
                        "duration": 5,
                        "description": {
                            "text": "<Theo> waves toward the lighthouse.",
                            "references": [
                                { "key": "Theo", "type": "image", "file": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "description": "Navy wool coat." }
                            ]
                        }
                    }
                ]
            }),
            "generate",
            &calcifer_inputs,
        )
        .unwrap();
        assert_eq!(calcifer_ref2va.references.len(), 1);
        assert!(calcifer_ref2va.warnings.is_empty());
        assert!(calcifer_ref2va.effective_prompt.contains("<Theo> is the character shown in <Picture 1>. Navy wool coat."));
        assert!(!calcifer_ref2va.effective_prompt.contains("<Theo 2>"));

        // 3b. Video reference drops soundtrack when `use_audio == false` (matching `story.use_audio`)
        //     and keeps it when `use_audio == true`.
        let vid_frame = vec![40u8; 32 * 32 * 3];
        let inline_vid = MediaSource::InlineVideo {
            width: 32,
            height: 32,
            rgb_frames: vid_frame,
            num_frames: 1,
            fps: 24.0,
            audio_stereo: Some((vec![0.1f32; 16], vec![0.1f32; 16])),
        };
        let silent_ref = H3ReferenceInput {
            kind: RefKind::Video,
            source: inline_vid.clone(),
            has_audio: Some(false),
        };
        assert!(
            decode_reference_media(&silent_ref, 64, 64)
                .unwrap()
                .audio_stereo
                .is_none(),
            "non-use_audio video ref must drop soundtrack to match story.rs <Audio N> slots"
        );
        let audio_ref = H3ReferenceInput {
            kind: RefKind::Video,
            source: inline_vid,
            has_audio: Some(true),
        };
        assert!(
            decode_reference_media(&audio_ref, 64, 64)
                .unwrap()
                .audio_stereo
                .is_some(),
            "use_audio video ref must preserve soundtrack"
        );

        // 4. Duplicate names in top-level `references` rename to `<Bob 2>` with a warning.
        let dup_req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "<Bob> meets <Bob 2>.",
                "references": [
                    { "name": "Bob", "asset_type": "character", "image": "/tmp/bob_a.png" },
                    { "name": "Bob", "asset_type": "character", "image": "/tmp/bob_b.png" }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();
        assert_eq!(dup_req.references.len(), 2);
        assert!(dup_req.warnings.iter().any(|w| w.contains("<Bob 2>")));
        assert!(dup_req.effective_prompt.contains("<Bob> is the character shown in <Picture 1>."));
        assert!(dup_req.effective_prompt.contains("<Bob 2> is the character shown in <Picture 2>."));

        // 5. T2VA / FL2VA never injects Ref2VA `subject_definitions:` / `retention_analysis:` and
        //    always suppresses unwanted music with `non_diegetic_music: N/A`.
        let t2va_beats = MinimaxH3Request::from_payload(
            &json!({
                "summary": { "text": "Rain on a quiet alley." },
                "beats": [
                    { "duration": 5, "description": { "text": "Wide shot of glowing puddles." } }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(t2va_beats.references.is_empty());
        assert!(!t2va_beats.effective_prompt.contains("subject_definitions:"));
        assert!(!t2va_beats.effective_prompt.contains("retention_analysis:"));
        assert!(t2va_beats.effective_prompt.contains("audio: N/A"));
        assert!(t2va_beats.effective_prompt.contains("non_diegetic_music: N/A"));
    }

    #[test]
    fn minimax_h3_author_written_ref2va_headers_in_summary_pass_through_cleanly() {
        let empty = BTreeMap::new();

        // 1. Author writes canonical 3-block Ref2VA headers directly in `summary` (plus a second
        //    unlisted reference `<Dock>` mentioned in `beats` so `story.rs` auto-fills only what
        //    is missing). No bogus empty `summary:` header may appear before `subject_definitions:`.
        let req = MinimaxH3Request::from_payload(
            &json!({
                "summary": {
                    "text": "subject_definitions:\n<Theo> is the grizzled sailor shown in <Picture 1>.\nsummary:\n[reference generation] <Theo> walks across <Dock> at dusk.\nretention_analysis:\n<Theo>: fully_preserved - keep his weathered face and wool coat; place him on the pier."
                },
                "beats": [
                    {
                        "duration": 6,
                        "description": {
                            "text": "[Shot 1] Live-action, cinematic, <Theo> walks slowly along <Dock>."
                        }
                    }
                ],
                "soundscape": { "text": "Harbor gulls and creaking wood." },
                "references": [
                    {
                        "name": "Theo",
                        "asset_type": "character",
                        "image": "/tmp/theo.png"
                    },
                    {
                        "name": "Dock",
                        "asset_type": "environment",
                        "image": "/tmp/dock.png"
                    }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();

        assert!(
            req.warnings.is_empty(),
            "unexpected warnings: {:?}",
            req.warnings
        );
        assert_eq!(req.references.len(), 2);
        let ep = &req.effective_prompt;
        assert!(
            ep.starts_with("subject_definitions:\n"),
            "must not prepend empty `summary:` before author-written `subject_definitions:`:\n{ep}"
        );
        assert_eq!(
            ep.matches("summary:\n").count(),
            1,
            "must have exactly one `summary:` header:\n{ep}"
        );
        assert_eq!(
            ep.matches("<Theo> is the").count(),
            1,
            "author-written subject definition must not be duplicated:\n{ep}"
        );
        assert!(ep.contains("<Theo> is the grizzled sailor shown in <Picture 1>."));
        assert!(ep.contains("<Dock> is the background shown in <Picture 2>."));
        assert!(
            ep.contains("summary:\n[reference generation] <Theo> walks across <Dock> at dusk.")
        );
        assert_eq!(
            ep.matches("<Theo>:").count(),
            1,
            "author-written retention line must not be duplicated:\n{ep}"
        );
        assert!(ep.contains(
            "<Theo>: fully_preserved - keep his weathered face and wool coat; place him on the pier."
        ));
        assert!(ep.contains(&format!(
            "<Dock>: {}",
            minimax_h3::story::KEEP_LOOK_RETENTION
        )));
        assert!(ep.contains(
            "detailed_description:\n[Shot 1] Live-action, cinematic, <Theo> walks slowly along <Dock>."
        ));
        assert!(ep.contains("overall_soundscape:\nHarbor gulls and creaking wood."));
        assert!(ep.contains("non_diegetic_music:\nN/A"));

        // Canonical 6-section order preserved.
        let order: Vec<usize> = minimax_h3::story::STORY_SECTIONS
            .iter()
            .map(|sec| {
                ep.find(&format!("{sec}:"))
                    .unwrap_or_else(|| panic!("missing {sec}: in:\n{ep}"))
            })
            .collect();
        assert!(
            order.windows(2).all(|w| w[0] < w[1]),
            "sections out of canonical order:\n{ep}"
        );

        // 2. Case-insensitive leading `Summary:` header in `summary` field must not double-wrap.
        let summary_hdr = MinimaxH3Request::from_payload(
            &json!({
                "summary": { "text": "Summary:\n[reference generation] <Theo> stands on the pier." },
                "beats": [
                    { "duration": 5, "description": { "text": "[Shot 1] <Theo> looks out to sea." } }
                ],
                "references": [
                    { "name": "Theo", "asset_type": "character", "image": "/tmp/theo.png" }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(summary_hdr.warnings.is_empty());
        assert!(
            !summary_hdr.effective_prompt.contains("summary:\nSummary:"),
            "must not double-wrap leading `Summary:` header:\n{}",
            summary_hdr.effective_prompt
        );
        assert!(
            summary_hdr
                .effective_prompt
                .contains("Summary:\n[reference generation] <Theo> stands on the pier.")
        );

        // 3. Shared `story::starts_with_section_header` rejects non-header lines and matches
        //    case/separator variants.
        assert!(h3_story::starts_with_section_header(
            "subject_definitions:\nfoo"
        ));
        assert!(h3_story::starts_with_section_header(
            "  Subject Definitions:\nfoo"
        ));
        assert!(h3_story::starts_with_section_header(
            "Retention-Analysis:\nfoo"
        ));
        assert!(h3_story::starts_with_section_header("SUMMARY: inline"));
        assert!(!h3_story::starts_with_section_header(
            "[reference generation] foo"
        ));
        assert!(!h3_story::starts_with_section_header("At 00:05.000, foo"));
        assert!(!h3_story::starts_with_section_header(
            "- summary: bulleted line"
        ));

        // 4. Embedded references in `summary`/`beats` are collected BEFORE `soundscape`/`music`
        //    so primary visual references in `summary` always claim `<Picture 1>` first.
        let mut order_inputs = BTreeMap::new();
        order_inputs.insert(
            "summary.references.0.file".to_owned(),
            PathBuf::from("/spool/theo.png"),
        );
        order_inputs.insert(
            "soundscape.references.0.file".to_owned(),
            PathBuf::from("/spool/bell.png"),
        );
        let order_req = MinimaxH3Request::from_payload(
            &json!({
                "summary": {
                    "text": "subject_definitions:\n<Theo> is the character shown in <Picture 1>.\nsummary:\n[reference generation] <Theo> listens to <Bell>.",
                    "references": [
                        { "key": "Theo", "type": "image", "file": "sha256:1111111111111111111111111111111111111111111111111111111111111111" }
                    ]
                },
                "beats": [
                    { "duration": 5, "description": { "text": "[Shot 1] <Theo> turns toward the harbor." } }
                ],
                "soundscape": {
                    "text": "Brass chime from <Bell>.",
                    "references": [
                        { "key": "Bell", "type": "image", "file": "sha256:2222222222222222222222222222222222222222222222222222222222222222" }
                    ]
                }
            }),
            "generate",
            &order_inputs,
        )
        .unwrap();
        assert!(order_req.warnings.is_empty());
        assert_eq!(order_req.references.len(), 2);
        assert_eq!(
            order_req.references[0].source,
            MediaSource::Path(PathBuf::from("/spool/theo.png")),
            "summary reference must precede soundscape reference"
        );
        assert_eq!(
            order_req.references[1].source,
            MediaSource::Path(PathBuf::from("/spool/bell.png"))
        );
        assert!(
            order_req
                .effective_prompt
                .contains("<Theo> is the character shown in <Picture 1>.")
        );
        assert!(
            order_req
                .effective_prompt
                .contains("<Bell> is the character shown in <Picture 2>.")
        );

        // 5. Pasting a full prompt containing `detailed_description:` into `summary` while `beats`
        //    also has text merges into the existing `detailed_description:` without duplicating
        //    the header.
        let pasted_full = MinimaxH3Request::from_payload(
            &json!({
                "summary": {
                    "text": "subject_definitions:\n<Theo> is the character shown in <Picture 1>.\nsummary:\n[reference generation] <Theo> walks the pier.\nretention_analysis:\n<Theo>: fully_preserved - keep his coat.\ndetailed_description:\n[Shot 1] <Theo> steps onto the dock.\noverall_soundscape:\nWaves against pilings."
                },
                "beats": [
                    { "duration": 5, "description": { "text": "[Shot 2] At 00:03.000, <Theo> looks up." } }
                ],
                "references": [
                    { "name": "Theo", "asset_type": "character", "image": "/tmp/theo.png" }
                ]
            }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(pasted_full.warnings.is_empty());
        assert_eq!(
            pasted_full
                .effective_prompt
                .matches("detailed_description:")
                .count(),
            1,
            "must not emit duplicate detailed_description: header:\n{}",
            pasted_full.effective_prompt
        );
        let dd_pos = pasted_full
            .effective_prompt
            .find("detailed_description:")
            .unwrap();
        let shot2_pos = pasted_full
            .effective_prompt
            .find("[Shot 2] At 00:03.000, <Theo> looks up.")
            .unwrap();
        let sound_pos = pasted_full
            .effective_prompt
            .find("overall_soundscape:")
            .unwrap();
        assert!(
            dd_pos < shot2_pos && shot2_pos < sound_pos,
            "merged beat line must stay inside detailed_description before overall_soundscape:\n{}",
            pasted_full.effective_prompt
        );
    }

    #[test]
    fn decode_image_source_composites_rgba_cutouts_over_white_preserving_opaque_pixels() {
        // 2x2 RGBA cutout:
        // (0,0): fully transparent black [0, 0, 0, 0]       -> [255, 255, 255]
        // (1,0): opaque subject pixel   [17, 134, 241, 255] -> [17, 134, 241] (bit-identical)
        // (0,1): semi-transparent red   [100, 0, 200, 128]  -> [(100*128+255*127+127)/255, (0+255*127+127)/255, (200*128+255*127+127)/255] = [177, 127, 227]
        // (1,1): fully transparent dark [10, 20, 30, 0]     -> [255, 255, 255]
        let rgba: Vec<u8> = vec![
            0, 0, 0, 0,
            17, 134, 241, 255,
            100, 0, 200, 128,
            10, 20, 30, 0,
        ];
        let expected_rgb: Vec<u8> = vec![
            255, 255, 255,
            17, 134, 241,
            177, 127, 227,
            255, 255, 255,
        ];

        assert_eq!(composite_rgba_over_white(&rgba), expected_rgb);

        let dir = tempfile::tempdir().unwrap();
        let png_path = dir.path().join("cutout.png");
        let png_bytes = strassen_media::image::encode_png_rgba(&rgba, 2, 2).unwrap();
        fs::write(&png_path, &png_bytes).unwrap();

        let (w, h, decoded) = decode_image_source(&MediaSource::Path(png_path)).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(decoded, expected_rgb);
    }

    #[test]
    fn decode_reference_media_image_preserves_aspect_ratio_without_squashing() {
        let mk_img_ref = |w: u32, h: u32, rgb: Vec<u8>| H3ReferenceInput {
            kind: RefKind::Image,
            source: MediaSource::InlineRgb {
                width: w,
                height: h,
                rgb,
            },
            has_audio: Some(false),
        };

        // 1:1 (1024x1024 and 2048x2048) on 1344x768 (16:9) target canvas -> exact 1:1 (768x768),
        // never squashed into 1024x768.
        let sq1024 = decode_reference_media(
            &mk_img_ref(1024, 1024, vec![120u8; 1024 * 1024 * 3]),
            1344,
            768,
        )
        .unwrap();
        assert_eq!((sq1024.width, sq1024.height), (768, 768));

        let sq2048 = decode_reference_media(
            &mk_img_ref(2048, 2048, vec![120u8; 2048 * 2048 * 3]),
            1344,
            768,
        )
        .unwrap();
        assert_eq!((sq2048.width, sq2048.height), (768, 768));

        // 3:4 portrait (1536x2048) on 1344x768 target canvas -> exact 3:4 (768x1024),
        // never crushed into 1344x768.
        let portrait = decode_reference_media(
            &mk_img_ref(1536, 2048, vec![90u8; 1536 * 2048 * 3]),
            1344,
            768,
        )
        .unwrap();
        assert_eq!((portrait.width, portrait.height), (768, 1024));

        // 16:9 landscape (1920x1080) -> 1344x768.
        let landscape = decode_reference_media(
            &mk_img_ref(1920, 1080, vec![80u8; 1920 * 1080 * 3]),
            1344,
            768,
        )
        .unwrap();
        assert_eq!((landscape.width, landscape.height), (1344, 768));

        // Tiny synthetic 64x64 test reference stays 64x64 without upscaling.
        let tiny = decode_reference_media(&mk_img_ref(64, 64, vec![50u8; 64 * 64 * 3]), 1344, 768)
            .unwrap();
        assert_eq!((tiny.width, tiny.height), (64, 64));

        // Extreme 6:1 panorama (600x100) center-crops outer red strips to 4:1 (400x100) before
        // resizing to 416x96, so zero red outer-strip pixels leak into the decoded output.
        let mut pano = vec![0u8; 600 * 100 * 3];
        for y in 0..100usize {
            for x in 0..600usize {
                let off = (y * 600 + x) * 3;
                if !(100..500).contains(&x) {
                    pano[off] = 255;
                } else {
                    pano[off + 1] = 255;
                }
            }
        }
        let decoded_pano = decode_reference_media(&mk_img_ref(600, 100, pano), 1344, 768).unwrap();
        assert_eq!((decoded_pano.width, decoded_pano.height), (416, 96));
        assert!(
            decoded_pano
                .rgb_frames
                .chunks_exact(3)
                .all(|px| px == [0u8, 255, 0]),
            "extreme >4:1 panorama must center-crop outer strips instead of stretching"
        );
    }

    #[test]
    fn fit_cover_center_crop_and_keyframe_decode_preserve_square_geometry() {
        // 128x128 square image with blue top/bottom strips (cropped out when fitted to 2:1)
        // and a centered 32x32 white square at (48..80, 48..80).
        let mut square_rgb = vec![0u8; 128 * 128 * 3];
        for y in 0..128usize {
            for x in 0..128usize {
                let off = (y * 128 + x) * 3;
                if !(16..112).contains(&y) {
                    square_rgb[off + 2] = 255;
                } else if (48..80).contains(&x) && (48..80).contains(&y) {
                    square_rgb[off] = 255;
                    square_rgb[off + 1] = 255;
                    square_rgb[off + 2] = 255;
                }
            }
        }

        let fitted = decode_and_resize_image(
            &MediaSource::InlineRgb {
                width: 128,
                height: 128,
                rgb: square_rgb,
            },
            256,
            128,
        )
        .unwrap();
        assert_eq!((fitted.width, fitted.height), (256, 128));

        let h_white = (0..256usize)
            .filter(|&x| fitted.rgb[(64 * 256 + x) * 3] >= 128)
            .count();
        let v_white = (0..128usize)
            .filter(|&y| fitted.rgb[(y * 256 + 128) * 3] >= 128)
            .count();
        let leaked_blue = fitted
            .rgb
            .chunks_exact(3)
            .filter(|px| px[2] > 10 && px[0] < 10)
            .count();
        assert_eq!(h_white, 64, "center square horizontal span must stay 64px");
        assert_eq!(
            v_white, 64,
            "center square vertical span must stay 64px (not stretched)"
        );
        assert_eq!(
            leaked_blue, 0,
            "top/bottom strips must be cleanly cropped out"
        );

        // Reverse orientation: wide 256x128 image fitted into 128x128 square crops left/right
        // red strips cleanly while preserving a centered 32x32 white square.
        let mut wide_rgb = vec![0u8; 256 * 128 * 3];
        for y in 0..128usize {
            for x in 0..256usize {
                let off = (y * 256 + x) * 3;
                if !(32..224).contains(&x) {
                    wide_rgb[off] = 255;
                } else if (112..144).contains(&x) && (48..80).contains(&y) {
                    wide_rgb[off] = 255;
                    wide_rgb[off + 1] = 255;
                    wide_rgb[off + 2] = 255;
                }
            }
        }
        let cropped_sq = fit_cover_center_crop_rgb8(&wide_rgb, 256, 128, 128, 128);
        let sq_h_white = (0..128usize)
            .filter(|&x| cropped_sq[(64 * 128 + x) * 3] >= 128)
            .count();
        let sq_v_white = (0..128usize)
            .filter(|&y| cropped_sq[(y * 128 + 64) * 3] >= 128)
            .count();
        let leaked_red = cropped_sq
            .chunks_exact(3)
            .filter(|px| px[0] > 10 && px[1] < 10)
            .count();
        assert_eq!(sq_h_white, 32);
        assert_eq!(sq_v_white, 32);
        assert_eq!(leaked_red, 0);
    }

    #[test]
    fn decode_video_source_preserves_reference_aspect_and_center_crops_guide() {
        // 1. Portrait 3:4 Ref2VA video reference (192x256) on 1344x768 target -> clip_size(false)
        //    preserves 3:4 portrait (384x512), NOT stretched to 16:9 (672x384).
        let portrait_vid = MediaSource::InlineVideo {
            width: 192,
            height: 256,
            rgb_frames: vec![70u8; 2 * 192 * 256 * 3],
            num_frames: 2,
            fps: 24.0,
            audio_stereo: None,
        };
        let decoded_portrait = decode_video_source(&portrait_vid, 1344, 768, false, false).unwrap();
        assert_eq!(
            (decoded_portrait.width, decoded_portrait.height),
            (384, 512)
        );
        assert_eq!(decoded_portrait.rgb_frames.len(), 2 * 384 * 512 * 3);

        // 2. Square 1:1 Ref2VA video reference (128x128) on 1344x768 target -> 384x384.
        let square_vid = MediaSource::InlineVideo {
            width: 128,
            height: 128,
            rgb_frames: vec![60u8; 128 * 128 * 3],
            num_frames: 1,
            fps: 24.0,
            audio_stereo: None,
        };
        let decoded_square = decode_video_source(&square_vid, 1344, 768, false, false).unwrap();
        assert_eq!((decoded_square.width, decoded_square.height), (384, 384));

        // 3. Tiny synthetic video (32x64) keeps its aspect-preserving snapped size without upscaling.
        let tiny_vid = MediaSource::InlineVideo {
            width: 32,
            height: 64,
            rgb_frames: vec![40u8; 32 * 64 * 3],
            num_frames: 1,
            fps: 24.0,
            audio_stereo: None,
        };
        let decoded_tiny = decode_video_source(&tiny_vid, 1344, 768, false, false).unwrap();
        assert_eq!((decoded_tiny.width, decoded_tiny.height), (32, 64));

        // 4. Plate guide video (is_guide == true): 128x128 square fitted to 256x128 target
        //    must align 1:1 with target dims via center-crop cover (no horizontal stretching).
        let mut frame = vec![0u8; 128 * 128 * 3];
        for y in 0..128usize {
            for x in 0..128usize {
                let off = (y * 128 + x) * 3;
                if !(16..112).contains(&y) {
                    frame[off + 2] = 255;
                } else if (48..80).contains(&x) && (48..80).contains(&y) {
                    frame[off] = 255;
                    frame[off + 1] = 255;
                    frame[off + 2] = 255;
                }
            }
        }
        let mut two_frames = Vec::with_capacity(frame.len() * 2);
        two_frames.extend_from_slice(&frame);
        two_frames.extend_from_slice(&frame);
        let guide_src = MediaSource::InlineVideo {
            width: 128,
            height: 128,
            rgb_frames: two_frames,
            num_frames: 2,
            fps: 24.0,
            audio_stereo: None,
        };
        let decoded_guide = decode_video_source(&guide_src, 256, 128, true, false).unwrap();
        assert_eq!((decoded_guide.width, decoded_guide.height), (256, 128));
        let frame_bytes = 256 * 128 * 3;
        for f in 0..2 {
            let f_slice = &decoded_guide.rgb_frames[f * frame_bytes..(f + 1) * frame_bytes];
            let h_white = (0..256usize)
                .filter(|&x| f_slice[(64 * 256 + x) * 3] >= 128)
                .count();
            let v_white = (0..128usize)
                .filter(|&y| f_slice[(y * 256 + 128) * 3] >= 128)
                .count();
            let leaked_blue = f_slice
                .chunks_exact(3)
                .filter(|px| px[2] > 10 && px[0] < 10)
                .count();
            assert_eq!(
                h_white, 64,
                "guide frame {f}: center square width must stay 64px"
            );
            assert_eq!(
                v_white, 64,
                "guide frame {f}: center square height must stay 64px"
            );
            assert_eq!(
                leaked_blue, 0,
                "guide frame {f}: top/bottom strips must be cropped"
            );
        }
    }

    #[test]
    fn minimax_h3_video_edit_role_classifies_as_anchor_video_plate_and_excludes_from_qwen_refs() {
        let payload = serde_json::json!({
            "summary": {
                "text": "Turn <clip> into twilight with <hero>",
                "references": [
                    { "key": "clip", "type": "video", "file": "/tmp/plate.mp4", "role": "edit" },
                    { "key": "hero", "type": "image", "file": "/tmp/hero.png", "role": "reference" }
                ]
            },
            "duration": 5.0
        });
        let req = MinimaxH3Request::from_payload(&payload, "generate", &BTreeMap::new()).unwrap();
        assert!(
            matches!(req.guide_video, Some(MediaSource::Path(ref p)) if p == Path::new("/tmp/plate.mp4")),
            "expected `<edit:clip>` video wired into guide_video, got {:?}",
            req.guide_video
        );
        assert_eq!(req.references.len(), 1, "anchor video must be excluded from Qwen3-VL references");
        assert_eq!(req.references[0].kind, RefKind::Image);
    }
}
