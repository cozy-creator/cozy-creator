//! Real prompt-conditioned LTX-2.5 Audio+Video handler (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Ltx25` execution to:
//! - Live `cozy-llama` IPC Gemma-3/4 49-layer (`gemma4_all_layers = 48`,
//!   `packing = "gemma_ltx2_normalized"`) hidden-state extraction via [`crate::llm_client`]
//!   or precomputed `.safetensors` override (refusing silent fallback!).
//! - [`ltx_2_5::Ltx25TextConnectors`] -> [`ltx_2_5::runner::Ltx25Pipeline`] (Stage 1) ->
//!   [`ltx_2_5::LTX2LatentUpsamplerModel`] -> [`ltx_2_5::runner::Ltx25Pipeline`] (Stage 2 refine) ->
//!   [`ltx_2_5::AutoencoderKLLTX2Video`] + [`ltx_2_5::AutoencoderKLLTX2Audio`] +
//!   [`ltx_2_5::LTX2VocoderWithBWE`] (48 kHz stereo) via [`ltx_2_5::run_two_stage_av`].
//! - Streaming BT.709 H.264 + 48 kHz stereo AAC MP4 muxing via [`strassen_media::mux::Mp4StreamWriter`]
//!   and canonical `result.canonical` + `ResultRef` spooling.

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
#[cfg(any(feature = "cuda", test))]
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ltx_2_5::runner::Ltx25Pipeline;
#[cfg(feature = "cuda")]
use ltx_2_5::DFR_DETAILING_LORA_STRENGTH;
use ltx_2_5::{
    AudioSpliceSide, AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video,
    FrameEditCompositor, LTX25_AUDIO_CROSSFADE_SECS, LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR,
    LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS, LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR, LTX25_FPS,
    LTX25_MAX_DURATION_SECS, LTX25_MIN_DURATION_SECS,
    LTX25_SHOT_CUT_SNAP_RADIUS, LTX25_TWO_STAGE_SPATIAL_ALIGN, LTX25_VAE_SPATIAL_STRIDE,
    LTX25_VOCODER_OUTPUT_SAMPLE_RATE, LTX2LatentUpsamplerModel, LTX2VocoderWithBWE,
    Ltx25AudioInput, Ltx25CanvasScheduler, Ltx25DfrRequest, Ltx25ExtendedInputs,
    Ltx25IcLoraMetadata, Ltx25KeyframePixelInput, Ltx25LatentGrid, Ltx25MelConfig,
    Ltx25ReferenceVideoInput, Ltx25Resolution, Ltx25TextConnectors, Ltx25TwoStagePlan,
    Ltx25TwoStageRequest, TemporalRegionMask, detect_shot_changes, dfr_resolve_canvas,
    nearest_shot_cut, num_frames_from_audio_duration, plan_pickup, plan_retake, probe_mp4,
    resolve_canvas_dimensions, run_canvas_av, run_dfr_av, run_two_stage_av_extended,
    snap_duration_frames, splice_audio_waveform, temporal_subsample_video_frames,
    waveform_to_log_mel_tensor,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::tensor::{DType, Tensor};
use strassen::{DenoiseGeometry, Error, Result};
use strassen_media::mux::{
    Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, try_decode_wav_stereo_f32,
};
use tensorfs::store::Checkpoint;

use crate::dispatch::ModelFamily;
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, SharedLlmClientCache,
    resolve_hidden_states_cached,
};
use crate::media_io::{
    ImageInputSource, IpcStepCallbacks, StagedFileRef, StagedInputError, StagedInputs,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::send_progress_frame;
#[cfg(feature = "cuda")]
use crate::warm_cache::WarmAdapterKey;
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::ulysses_runtime::{FollowerDitRunner, UlyssesRuntime};

#[cfg(feature = "cuda")]
use ltx_2_5::read_ic_lora_metadata_from_component;
#[cfg(feature = "cuda")]
use ltx_2_5::runner::{
    ConditionedDenoiseOutput, Ltx25MultiRankDriver, Ltx25Weights, MaskedDenoiseOutput,
};
use ltx_2_5::Ltx25Error;
#[cfg(feature = "cuda")]
use ltx_2_5::{
    Ltx25AudioVaeConfig, Ltx25Config, Ltx25ConnectorsConfig, Ltx25ExtendedVideoState,
    Ltx25LatentUpsamplerConfig, Ltx25VideoVaeConfig, Ltx25VocoderWithBweConfig,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::model::RunCallbacks;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Default Gemma transformer layer count (`48` transformer layers + embedding = `49` stacked layers).
pub const LTX25_GEMMA_NUM_LAYERS: usize = LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR - 1;
/// Default maximum Gemma prompt token length for LTX-2.5.
pub const LTX25_GEMMA_MAX_TOKENS: usize = 1024;

/// Arbitrary keyframe conditioning specification (`frame_idx` supports negative indexing such as
/// `-1` for the final frame).
#[derive(Debug, Clone)]
pub struct Ltx25KeyframeSpec {
    pub image: ImageInputSource,
    pub frame_idx: i32,
    pub strength: f32,
    /// When `true` and `frame_idx == 0` or `1 + 8k`, replaces the latent frame in-place
    /// (`ImageReplace`); otherwise appends guiding tokens (`VideoConditionByKeyframeIndex`).
    pub replace_in_place: bool,
}

/// Which modality or modalities `ltx-2.5/retake` regenerates inside `[start_s, end_s)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ltx25RedoMode {
    Both,
    Sound,
    Video,
}

impl Ltx25RedoMode {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "both" => Ok(Self::Both),
            "sound" | "audio" => Ok(Self::Sound),
            "video" | "picture" => Ok(Self::Video),
            other => Err(format!(
                "unsupported LTX-2.5 retake `redo` {other:?} (expected `both`, `sound`, or `video`)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Sound => "sound",
            Self::Video => "video",
        }
    }
}

/// Validated `ltx-2.5/retake` parameters routed to [`ltx_2_5::edits::plan_retake`] and
/// [`ltx_2_5::run_canvas_av`].
#[derive(Debug, Clone)]
pub struct Ltx25RetakeRequest {
    pub video: StagedFileRef,
    pub start_s: f64,
    pub end_s: f64,
    pub redo: Ltx25RedoMode,
}

/// Validated `ltx-2.5/generate` `pickup` continuation parameters routed to
/// [`ltx_2_5::edits::plan_pickup`] and [`ltx_2_5::run_canvas_av`].
#[derive(Debug, Clone)]
pub struct Ltx25PickupRequest {
    pub take: StagedFileRef,
    pub out_frame: u32,
}

/// Validated LTX-2.5 request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct Ltx25Request {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub explicit_frame_count: bool,
    pub fps: f64,
    pub seed: u64,
    pub decode_audio: bool,
    pub first_frame: Option<ImageInputSource>,
    /// Optional final-frame guide (`VideoConditionByKeyframeIndex` at `num_frames - 1`, `strength = 1.0`).
    pub last_frame: Option<ImageInputSource>,
    /// Optional arbitrary keyframe guides `(image, frame_idx, strength, replace_in_place)`.
    pub keyframes: Vec<Ltx25KeyframeSpec>,
    /// Optional staged source audio file for `A2Vid` (`A2VidPipelineTwoStage`).
    pub audio_input: Option<StagedFileRef>,
    pub audio_start_time: f64,
    pub audio_max_duration: Option<f64>,
    /// When `false` (default for `A2Vid`), audio stays frozen across Stage 2 and ships the
    /// trimmed source waveform without lossy VAE decode.
    pub refine_audio: bool,
    /// Optional staged reference / control video file for IC-LoRA (`ICLoraPipeline`).
    pub video_input: Option<StagedFileRef>,
    pub video_conditioning_strength: f32,
    pub conditioning_attention_strength: f32,
    pub reference_downscale_factor: Option<u32>,
    pub reference_temporal_scale_factor: Option<u32>,
    pub stage_2_ic_lora: bool,
    /// Enables `DFRPipeline` (`VideoGeneratedKeyframeSlots` + detailing IC-LoRA + optional 4K
    /// spatially-tiled epilogue). Automatically enabled for `4k` / `spatial_upscalings = 2`.
    pub dfr: bool,
    /// `1` = 2-stage DFR (e.g. 1080p); `2` = 3-stage 4K UHD DFR with spatial epilogue.
    pub spatial_upscalings: u32,
    pub aspect_ratio: Option<String>,
    pub resolution: Ltx25Resolution,
    pub explicit_dimensions: bool,
    /// Populated when invoked via the `retake` entrypoint (`ltx-2.5/retake`).
    pub retake: Option<Ltx25RetakeRequest>,
    /// Populated when `generate` receives a `pickup` continuation (`{ take, out_frame }`).
    pub pickup: Option<Ltx25PickupRequest>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    pub warnings: Vec<String>,
}

impl Ltx25Request {
    /// Parse and validate an LTX-2.5 request payload (`generate` including `pickup`, or `retake`).
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("LTX-2.5 request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, staged_inputs)?;
        let prompt = extracted_prompt.text;
        // LTX-2.5 (`lightricks/ltx-2.5`) is strictly CFG-free distilled (single forward pass per
        // step, zero negative conditioning); refuse non-empty `negative_prompt` explicitly instead
        // of silently ignoring it.
        if let Some(v) = obj.get("negative_prompt").filter(|v| !v.is_null()) {
            let neg = crate::media_io::extract_prompt_value_text(v, "negative_prompt")?;
            if !neg.trim().is_empty() {
                return Err(
                    "LTX-2.5 is a CFG-free distilled model and does not support `negative_prompt`"
                        .into(),
                );
            }
        }

        // Default matches `crates/api/builtins/ltx-2.5.json` (`request/resolution = "1080p"`, `cl-1384`).
        let resolution = match obj.get("resolution").and_then(Value::as_str) {
            None | Some("") | Some("1080p") | Some("fhd") => Ltx25Resolution::P1080,
            Some("720p") | Some("hd") => Ltx25Resolution::P720,
            Some("4k") | Some("4K") | Some("uhd") | Some("UHD") => Ltx25Resolution::P4K,
            Some(other) => {
                return Err(format!(
                    "unsupported LTX-2.5 `resolution` {other:?} (expected `720p`, `1080p`, or `4k`)"
                ));
            }
        };

        let spatial_upscalings = match obj.get("spatial_upscalings").filter(|v| !v.is_null()) {
            None => {
                if resolution == Ltx25Resolution::P4K {
                    2
                } else {
                    1
                }
            }
            Some(v) => {
                let n = v
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .filter(|&x| matches!(x, 1 | 2))
                    .ok_or_else(|| "`spatial_upscalings` must be 1 or 2".to_owned())?;
                n
            }
        };

        let dfr = match obj.get("dfr").filter(|v| !v.is_null()) {
            Some(v) => {
                let flag = v
                    .as_bool()
                    .ok_or_else(|| "`dfr` must be a boolean".to_owned())?;
                if !flag && spatial_upscalings == 2 {
                    return Err(
                        "LTX-2.5 4K (`spatial_upscalings=2`) requires `dfr: true`".to_owned(),
                    );
                }
                flag
            }
            None => spatial_upscalings == 2 || resolution == Ltx25Resolution::P4K,
        };

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };

        let first_frame = obj
            .get("first_frame")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("init_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged_inputs, "first_frame"))
            .transpose()?;
        let first_frame_wh = first_frame.as_ref().and_then(ImageInputSource::probe_dimensions);

        let (default_w, default_h) = if let Some(ref ar) = aspect_ratio {
            let (aw, ah) =
                strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
            resolve_canvas_dimensions(resolution, Some((aw, ah)), first_frame_wh)
        } else {
            resolve_canvas_dimensions(resolution, None, first_frame_wh)
        };

        let explicit_w = match obj.get("width").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?;
                Some(n)
            }
        };
        let explicit_h = match obj.get("height").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?;
                Some(n)
            }
        };
        let explicit_dimensions =
            explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();
        let required_align = if dfr && spatial_upscalings == 2 {
            Ltx25Resolution::P4K.spatial_align()
        } else {
            LTX25_TWO_STAGE_SPATIAL_ALIGN
        };
        let mut warnings = Vec::new();
        let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
            let rule = strassen_media::fit::SizeRule::new(required_align, required_align, 4096);
            let (w, h, warn) = rule.snap_explicit_size(
                explicit_w.unwrap_or(u64::from(default_w)),
                explicit_h.unwrap_or(u64::from(default_h)),
            );
            if let Some(msg) = warn {
                tracing::warn!(model = "ltx-2.5", "{msg}");
                warnings.push(msg);
            }
            (w, h)
        } else {
            (default_w, default_h)
        };

        let fps = match obj.get("fps").filter(|v| !v.is_null()) {
            None => LTX25_FPS,
            Some(v) => {
                let f = v
                    .as_f64()
                    .ok_or_else(|| "`fps` must be a positive number".to_owned())?;
                if !f.is_finite() || f <= 0.0 || f > 120.0 {
                    return Err(format!("`fps` ({f}) must be finite and in (0, 120]"));
                }
                f
            }
        };

        let mut explicit_frame_count = false;
        let num_frames = if let Some(nf_val) = obj.get("num_frames").filter(|v| !v.is_null()) {
            explicit_frame_count = true;
            let nf = nf_val
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| (9..=481).contains(&n))
                .ok_or_else(|| "`num_frames` must be an integer in 9..=481".to_owned())?;
            Ltx25LatentGrid::snap_frames_up(nf)
        } else {
            let duration = match obj
                .get("duration")
                .or_else(|| obj.get("duration_s"))
                .filter(|v| !v.is_null())
            {
                None => 5.0,
                Some(v) => {
                    explicit_frame_count = true;
                    let d = v
                        .as_f64()
                        .ok_or_else(|| "`duration` must be a number in seconds".to_owned())?;
                    if !d.is_finite()
                        || d < LTX25_MIN_DURATION_SECS
                        || d > LTX25_MAX_DURATION_SECS
                    {
                        return Err(format!(
                            "LTX-2.5 `duration` ({d}s) must be within {}..={}s",
                            LTX25_MIN_DURATION_SECS, LTX25_MAX_DURATION_SECS
                        ));
                    }
                    d
                }
            };
            snap_duration_frames(duration, fps)
        };

        if obj.get("steps").is_some_and(|v| !v.is_null())
            || obj.get("num_inference_steps").is_some_and(|v| !v.is_null())
        {
            return Err(
                "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`"
                    .into(),
            );
        }

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        // Canonical field name is `audio` (cr-356: single name matching `ltx-2.5.json`).
        let decode_audio = match obj.get("audio").filter(|v| !v.is_null()) {
            None => true,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "`audio` must be a boolean".to_owned())?,
        };

        let last_frame = obj
            .get("last_frame")
            .or_else(|| obj.get("end_frame"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged_inputs, "last_frame"))
            .transpose()?;

        let mut keyframes = Vec::new();
        if let Some(kf_val) = obj.get("keyframes").filter(|v| !v.is_null()) {
            let arr = kf_val
                .as_array()
                .ok_or_else(|| "`keyframes` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                let kf_obj = item
                    .as_object()
                    .ok_or_else(|| format!("`keyframes[{idx}]` must be a JSON object"))?;
                let img_val = kf_obj
                    .get("image")
                    .or_else(|| kf_obj.get("frame"))
                    .ok_or_else(|| format!("`keyframes[{idx}]` is missing required `image`"))?;
                let image = ImageInputSource::from_json(
                    img_val,
                    staged_inputs,
                    &format!("keyframes.{idx}.image"),
                )?;
                let frame_idx = kf_obj
                    .get("frame_idx")
                    .or_else(|| kf_obj.get("frame_index"))
                    .or_else(|| kf_obj.get("index"))
                    .and_then(Value::as_i64)
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| {
                        format!("`keyframes[{idx}].frame_idx` must be an integer frame index")
                    })?;
                let strength = match kf_obj.get("strength").filter(|v| !v.is_null()) {
                    None => 1.0_f32,
                    Some(v) => {
                        let s = v.as_f64().ok_or_else(|| {
                            format!("`keyframes[{idx}].strength` must be a number in [0, 1]")
                        })? as f32;
                        if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                            return Err(format!(
                                "`keyframes[{idx}].strength` ({s}) must be finite in [0.0, 1.0]"
                            ));
                        }
                        s
                    }
                };
                let replace_in_place = kf_obj
                    .get("replace_in_place")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                keyframes.push(Ltx25KeyframeSpec {
                    image,
                    frame_idx,
                    strength,
                    replace_in_place,
                });
            }
        }

        let audio_input = obj
            .get("audio_input")
            .filter(|v| !v.is_null())
            .map(|v| StagedFileRef::from_json(v, staged_inputs, "audio_input"))
            .transpose()?;

        let audio_start_time = match obj.get("audio_start_time").filter(|v| !v.is_null()) {
            None => 0.0,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`audio_start_time` must be a non-negative number".to_owned())?;
                if !s.is_finite() || s < 0.0 {
                    return Err(format!("`audio_start_time` ({s}) must be finite and >= 0"));
                }
                s
            }
        };

        let audio_max_duration = match obj.get("audio_max_duration").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "`audio_max_duration` must be a positive number".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > LTX25_MAX_DURATION_SECS {
                    return Err(format!(
                        "`audio_max_duration` ({d}s) must be within (0, {}s]",
                        LTX25_MAX_DURATION_SECS
                    ));
                }
                Some(d)
            }
        };

        let refine_audio = match obj.get("refine_audio").filter(|v| !v.is_null()) {
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "`refine_audio` must be a boolean".to_owned())?,
            None => audio_input.is_none(),
        };

        let video_input = obj
            .get("video_input")
            .or_else(|| obj.get("reference_video"))
            .or_else(|| obj.get("control_video"))
            .or_else(|| obj.get("video_conditioning"))
            .filter(|v| !v.is_null())
            .map(|v| StagedFileRef::from_json(v, staged_inputs, "video_input"))
            .transpose()?;

        let video_conditioning_strength = match obj
            .get("video_conditioning_strength")
            .filter(|v| !v.is_null())
        {
            None => 1.0_f32,
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    "`video_conditioning_strength` must be a number in [0.0, 1.0]".to_owned()
                })? as f32;
                if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                    return Err(format!(
                        "`video_conditioning_strength` ({s}) must be finite in [0.0, 1.0]"
                    ));
                }
                s
            }
        };

        let conditioning_attention_strength = match obj
            .get("conditioning_attention_strength")
            .filter(|v| !v.is_null())
        {
            None => 1.0_f32,
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    "`conditioning_attention_strength` must be a number in [0.0, 1.0]".to_owned()
                })? as f32;
                if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                    return Err(format!(
                        "`conditioning_attention_strength` ({s}) must be finite in [0.0, 1.0]"
                    ));
                }
                s
            }
        };

        let reference_downscale_factor = match obj
            .get("reference_downscale_factor")
            .filter(|v| !v.is_null())
        {
            None => None,
            Some(v) => {
                let f = v
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| (1..=8).contains(&n))
                    .ok_or_else(|| "`reference_downscale_factor` must be an integer in 1..=8".to_owned())?;
                Some(f)
            }
        };

        let reference_temporal_scale_factor = match obj
            .get("reference_temporal_scale_factor")
            .filter(|v| !v.is_null())
        {
            None => None,
            Some(v) => {
                let f = v
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| (1..=8).contains(&n))
                    .ok_or_else(|| {
                        "`reference_temporal_scale_factor` must be an integer in 1..=8".to_owned()
                    })?;
                Some(f)
            }
        };

        let stage_2_ic_lora = obj
            .get("stage_2_ic_lora")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let is_retake_ep = entrypoint.trim().eq_ignore_ascii_case("retake");
        let retake = if is_retake_ep {
            let video_val = obj
                .get("video")
                .filter(|v| !v.is_null())
                .ok_or_else(|| "LTX-2.5 `retake` requires a staged `video` input".to_owned())?;
            let video = StagedFileRef::from_json(video_val, staged_inputs, "video")?;
            let start_s = obj
                .get("start_s")
                .and_then(Value::as_f64)
                .ok_or_else(|| "LTX-2.5 `retake` requires numeric `start_s`".to_owned())?;
            let end_s = obj
                .get("end_s")
                .and_then(Value::as_f64)
                .ok_or_else(|| "LTX-2.5 `retake` requires numeric `end_s`".to_owned())?;
            if !start_s.is_finite() || !end_s.is_finite() || start_s < 0.0 || end_s <= start_s {
                return Err(format!(
                    "LTX-2.5 `retake` range [{start_s}, {end_s}] must be finite with 0 <= start_s < end_s"
                ));
            }
            let redo = match obj.get("redo").filter(|v| !v.is_null()) {
                None => Ltx25RedoMode::Both,
                Some(Value::String(s)) => Ltx25RedoMode::parse(s)?,
                Some(_) => {
                    return Err("LTX-2.5 `retake` `redo` must be `both`, `sound`, or `video`".into());
                }
            };
            Some(Ltx25RetakeRequest {
                video,
                start_s,
                end_s,
                redo,
            })
        } else {
            None
        };

        let pickup = if let Some(pickup_val) = obj.get("pickup").filter(|v| !v.is_null()) {
            if retake.is_some() {
                return Err("LTX-2.5 cannot combine `retake` and `pickup` in the same request".into());
            }
            let pobj = pickup_val
                .as_object()
                .ok_or_else(|| "LTX-2.5 `pickup` must be an object `{ take, out_frame }`".to_owned())?;
            let take_val = pobj
                .get("take")
                .filter(|v| !v.is_null())
                .ok_or_else(|| "LTX-2.5 `pickup.take` is required".to_owned())?;
            let take = StagedFileRef::from_json(take_val, staged_inputs, "pickup.take.file")?;
            let out_frame = pobj
                .get("out_frame")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n >= 1)
                .ok_or_else(|| {
                    "LTX-2.5 `pickup.out_frame` must be an integer >= 1 (at least one carried take frame)"
                        .to_owned()
                })?;
            Some(Ltx25PickupRequest { take, out_frame })
        } else {
            None
        };

        if pickup.is_some() && last_frame.is_some() {
            return Err(
                "LTX-2.5 `pickup` continuation does not support `last_frame` conditioning; \
                 remove `last_frame` or run standard `generate` without `pickup`"
                    .into(),
            );
        }

        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            prompt,
            width,
            height,
            num_frames,
            explicit_frame_count,
            fps,
            seed,
            decode_audio,
            first_frame,
            last_frame,
            keyframes,
            audio_input,
            audio_start_time,
            audio_max_duration,
            refine_audio,
            video_input,
            video_conditioning_strength,
            conditioning_attention_strength,
            reference_downscale_factor,
            reference_temporal_scale_factor,
            stage_2_ic_lora,
            dfr,
            spatial_upscalings,
            aspect_ratio,
            resolution,
            explicit_dimensions,
            retake,
            pickup,
            profile,
            attention_backend,
            warnings,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged_inputs: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Some(ref mut src) = self.first_frame {
            src.resolve_inputs(staged_inputs)?;
            if !self.explicit_dimensions
                && let Some(wh) = src.probe_dimensions()
            {
                let (w, h) = resolve_canvas_dimensions(self.resolution, None, Some(wh));
                self.width = w;
                self.height = h;
            }
        }
        if let Some(ref mut src) = self.last_frame {
            src.resolve_inputs(staged_inputs)?;
        }
        for kf in &mut self.keyframes {
            kf.image.resolve_inputs(staged_inputs)?;
        }
        if let Some(ref mut audio) = self.audio_input {
            audio.resolve(staged_inputs)?;
        }
        if let Some(ref mut video) = self.video_input {
            video.resolve(staged_inputs)?;
        }
        if let Some(ref mut ret) = self.retake {
            ret.video.resolve(staged_inputs)?;
        }
        if let Some(ref mut pick) = self.pickup {
            pick.take.resolve(staged_inputs)?;
        }
        Ok(())
    }

    /// Resolve this request's [`AttentionPolicy`] from `(profile, attention_backend, arch)`.
    pub fn resolve_attention_policy(&self, arch: strassen::SmArch) -> Result<AttentionPolicy> {
        crate::resolve_image_attention_policy(self.profile, self.attention_backend, arch)
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        let mode = if self.retake.is_some() {
            "retake"
        } else if self.pickup.is_some() {
            "pickup"
        } else {
            "generate"
        };
        f.insert("mode".into(), Value::from(mode));
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("num_frames".into(), Value::from(self.num_frames));
        f.insert("fps".into(), Value::from(self.fps));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("i2v".into(), Value::from(self.first_frame.is_some()));
        f.insert("last_frame".into(), Value::from(self.last_frame.is_some()));
        f.insert("keyframe_count".into(), Value::from(self.keyframes.len() as u64));
        f.insert("a2vid".into(), Value::from(self.audio_input.is_some()));
        f.insert("ic_lora_video".into(), Value::from(self.video_input.is_some()));
        f.insert("dfr".into(), Value::from(self.dfr));
        f.insert("spatial_upscalings".into(), Value::from(self.spatial_upscalings));
        f.insert("audio".into(), Value::from(self.decode_audio));
        f.insert("profile".into(), Value::from(self.profile.as_str()));
        if let Some(backend) = self.attention_backend {
            f.insert("attention_backend".into(), Value::from(backend.as_str()));
        }
        if let Some(ref ret) = self.retake {
            f.insert("retake_start_s".into(), Value::from(ret.start_s));
            f.insert("retake_end_s".into(), Value::from(ret.end_s));
            f.insert("retake_redo".into(), Value::from(ret.redo.as_str()));
        }
        if let Some(ref pick) = self.pickup {
            f.insert("pickup_out_frame".into(), Value::from(pick.out_frame));
        }
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        f
    }
}

/// Output produced by an LTX-2.5 generation pass.
#[derive(Debug, Clone)]
pub struct Ltx25Output {
    pub mp4_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub has_audio: bool,
    pub audio_sample_rate: u32,
    pub seed: u64,
    pub cancelled: bool,
    pub peak_vram_bytes: u64,
    /// The text the Gemma text encoder received.
    pub effective_prompt: String,
}

/// Companion checkpoint bindings for live CUDA LTX-2.5 execution.
pub(crate) struct Ltx25Checkpoints {
    pub primary: Arc<Checkpoint>,
    pub connectors: Option<Arc<Checkpoint>>,
    pub latent_upsampler: Option<Arc<Checkpoint>>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub vocoder: Option<Arc<Checkpoint>>,
    /// Optional DFR detailing IC-LoRA checkpoint (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`).
    pub detailing_lora: Option<Arc<Checkpoint>>,
}

fn is_ltx25_detailing_slot(slot: &str) -> bool {
    matches!(
        slot.rsplit('.')
            .next()
            .unwrap_or(slot)
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_")
            .as_str(),
        "detailing_lora" | "dfr_lora" | "pixel_spatial_upscaler"
    )
}

fn resolve_ltx25_checkpoints_from_binding(bind: &AppBinding<'_>) -> Ltx25Checkpoints {
    let detailing_lora = bind
        .active_slots()
        .find(|(k, _)| is_ltx25_detailing_slot(k))
        .map(|(_, ck)| Arc::clone(ck));
    Ltx25Checkpoints {
        primary: Arc::clone(&bind.primary_checkpoint),
        connectors: bind.connectors_checkpoint.clone(),
        latent_upsampler: bind.latent_upsampler_checkpoint.clone(),
        video_vae: bind.vae_checkpoint.clone(),
        audio_vae: bind.audio_vae_checkpoint.clone(),
        vocoder: bind.vocoder_checkpoint.clone(),
        detailing_lora,
    }
}

struct ResolvedLtx25Companions {
    connectors: (Arc<Checkpoint>, String),
    upsampler: (Arc<Checkpoint>, String),
    video_vae: (Arc<Checkpoint>, String),
    audio_vae: (Arc<Checkpoint>, String),
    vocoder: (Arc<Checkpoint>, String),
}

fn resolve_ltx25_required_companions(
    checkpoints: &Ltx25Checkpoints,
) -> Result<ResolvedLtx25Companions> {
    let find_comp = |opt_ck: Option<&Arc<Checkpoint>>,
                     names: &[&str],
                     label: &str|
     -> Result<(Arc<Checkpoint>, String)> {
        if let Some(ck) = opt_ck {
            for &name in names {
                if ck.header().component(name).is_some() {
                    return Ok((Arc::clone(ck), name.to_owned()));
                }
            }
        }
        for &name in names {
            if checkpoints.primary.header().component(name).is_some() {
                return Ok((Arc::clone(&checkpoints.primary), name.to_owned()));
            }
        }
        Err(Error::Config(format!(
            "LTX-2.5 is missing required `{label}` component ({names:?}) in Load.models"
        )))
    };
    Ok(ResolvedLtx25Companions {
        connectors: find_comp(
            checkpoints.connectors.as_ref(),
            &["connectors", "text_connectors"],
            "connectors",
        )?,
        upsampler: find_comp(
            checkpoints.latent_upsampler.as_ref(),
            &["latent_upsampler", "upsampler"],
            "latent_upsampler",
        )?,
        video_vae: find_comp(
            checkpoints.video_vae.as_ref(),
            &["vae", "video_vae"],
            "video_vae",
        )?,
        audio_vae: find_comp(checkpoints.audio_vae.as_ref(), &["audio_vae"], "audio_vae")?,
        vocoder: find_comp(checkpoints.vocoder.as_ref(), &["vocoder"], "vocoder")?,
    })
}

/// Fetch and validate real LTX-2.5 Gemma-3/4 packed hidden states (`[S, text_encoder_dim]`) via
/// `cozy-llama` IPC or precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn prepare_ltx25_conditioning_cached(
    prompt: &str,
    num_transformer_layers: usize,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::ltx25_gemma(
            prompt,
            num_transformer_layers,
            LTX25_GEMMA_MAX_TOKENS,
            Some(expected_hidden_dim),
        ),
        "LTX-2.5 Gemma hidden states",
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "LTX-2.5 Gemma hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn lcm_usize(a: usize, b: usize) -> usize {
    let a = a.max(1);
    let b = b.max(1);
    (a / gcd_usize(a, b)).saturating_mul(b)
}

/// Resolve the target sequence length for LTX-2.5 `LTX2TextConnectors`, matching Diffusers
/// `LTX2Pipeline._get_gemma_prompt_embeds` (`padding="max_length", max_sequence_length=1024`):
/// - For canonical LTX-2.5 (`num_learnable_registers == Some(128)`), always targets `max_seq_len`
///   (`1024 = 8 * 128`) so `LTX2TextConnectors` tiles the exact same 8×128 register positions as
///   Diffusers and `packages/ltx-2.5/ltx_2_5/model.py`.
/// - For non-canonical custom/test configs (`reg_align != 128`), rounds `seq_len` up to the next
///   multiple of `lcm(video_regs, audio_regs)` (capped at `max_seq_len`).
pub fn resolve_ltx25_padded_seq_len(
    seq_len: usize,
    video_regs: Option<usize>,
    audio_regs: Option<usize>,
    max_seq_len: usize,
) -> usize {
    let reg_align = lcm_usize(video_regs.unwrap_or(1), audio_regs.unwrap_or(1));
    if reg_align <= 1 {
        return seq_len.clamp(1, max_seq_len.max(1));
    }
    if video_regs == Some(LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS)
        || audio_regs == Some(LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS)
    {
        let aligned_max = (max_seq_len / reg_align) * reg_align;
        return aligned_max.max(reg_align);
    }
    let aligned_max = ((max_seq_len / reg_align) * reg_align).max(reg_align);
    let clamped = seq_len.clamp(1, aligned_max);
    clamped.div_ceil(reg_align).saturating_mul(reg_align).min(aligned_max)
}

/// Left-pad (or truncate) Gemma extracted hidden states and attention mask to `target_seq_len`,
/// matching Diffusers `LTX2Pipeline._get_gemma_prompt_embeds` (`tokenizer.padding_side = "left"`,
/// `padding = "max_length"`, `truncation = True`).
///
/// Because Gemma is a causal decoder with attention masking, running `cozy-llama` on only the
/// `real_len` prompt tokens yields mathematically identical hidden states for valid tokens while
/// avoiding ~360 MiB of zero-row IPC transfer; left-padding `[false; pad_len] + real_mask` with
/// zero BF16 rows then feeds `Ltx25TextConnectors` with exact Diffusers layout so
/// `replace_padded_with_learnable_registers` packs valid tokens to `0..real_len` and fills
/// `real_len..target_seq_len` from tiled `learnable_registers`.
pub fn left_pad_ltx25_hidden_states(
    hs: &ExtractedHiddenStates,
    target_seq_len: usize,
) -> Result<(Vec<u8>, Vec<bool>, usize)> {
    if hs.seq_len == 0 || hs.hidden_dim == 0 || target_seq_len == 0 {
        return Err(Error::Config(format!(
            "invalid LTX-2.5 Gemma hidden-state padding dims: seq_len={}, hidden_dim={}, target_seq_len={target_seq_len}",
            hs.seq_len, hs.hidden_dim
        )));
    }
    let row_bytes = hs
        .hidden_dim
        .checked_mul(2)
        .ok_or_else(|| Error::Config("LTX-2.5 hidden_dim BF16 byte-width overflow".into()))?;
    let expected_bytes = hs
        .seq_len
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Config("LTX-2.5 hidden_states byte length overflow".into()))?;
    if hs.hidden_states_bf16.len() != expected_bytes {
        return Err(Error::Config(format!(
            "LTX-2.5 Gemma hidden_states_bf16 byte len ({}) != seq_len ({}) * hidden_dim ({}) * 2 ({expected_bytes})",
            hs.hidden_states_bf16.len(),
            hs.seq_len,
            hs.hidden_dim
        )));
    }
    let raw_mask: Vec<bool> = match hs.attention_mask {
        Some(ref mask) => {
            if mask.len() != hs.seq_len {
                return Err(Error::Config(format!(
                    "LTX-2.5 Gemma attention_mask length ({}) != seq_len ({})",
                    mask.len(),
                    hs.seq_len
                )));
            }
            mask.iter().map(|&b| b != 0).collect()
        }
        None => vec![true; hs.seq_len],
    };

    if hs.seq_len == target_seq_len {
        return Ok((hs.hidden_states_bf16.clone(), raw_mask, target_seq_len));
    }
    if hs.seq_len > target_seq_len {
        let keep_bytes = target_seq_len * row_bytes;
        return Ok((
            hs.hidden_states_bf16[..keep_bytes].to_vec(),
            raw_mask[..target_seq_len].to_vec(),
            target_seq_len,
        ));
    }

    let pad_len = target_seq_len - hs.seq_len;
    let total_bytes = target_seq_len
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Config("LTX-2.5 padded hidden_states byte length overflow".into()))?;
    let pad_bytes = pad_len * row_bytes;
    let mut padded_bf16 = vec![0u8; total_bytes];
    padded_bf16[pad_bytes..].copy_from_slice(&hs.hidden_states_bf16);

    let mut padded_mask = Vec::with_capacity(target_seq_len);
    padded_mask.resize(pad_len, false);
    padded_mask.extend_from_slice(&raw_mask);
    Ok((padded_bf16, padded_mask, target_seq_len))
}

fn rgb8_to_5d_tensor(
    ctx: &StepCtx,
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<Tensor> {
    rgb8_frames_to_5d_tensor(ctx, rgb, 1, width, height)
}

/// Default H.264 CRF applied to LTX-2.5 conditioning stills (`first_frame`, `last_frame`,
/// `keyframes`), matching Diffusers `ltx2/utils.py:269-311` (`apply_image_conditioning_crf`).
const LTX25_IMAGE_CONDITIONING_CRF: u8 = 18;

fn ffmpeg_safe_file_arg(path: &Path) -> String {
    let s = path.to_string_lossy();
    if s.starts_with('-') {
        format!("file:{s}")
    } else {
        s.into_owned()
    }
}

fn prepare_ltx25_conditioning_still_tensor(
    ctx: &StepCtx,
    irgb: &[u8],
    iw: u32,
    ih: u32,
    dst_w: u32,
    dst_h: u32,
    label: &str,
) -> Result<Tensor> {
    let covered = strassen_media::fit::cover(irgb, iw, ih, dst_w, dst_h)
        .map_err(|e| Error::Media(format!("LTX-2.5 {label} cover-crop failed: {e}")))?;
    let crf_rgb = strassen_media::apply_image_conditioning_crf_rgb8(
        &covered,
        dst_w,
        dst_h,
        LTX25_IMAGE_CONDITIONING_CRF,
    )
    .map_err(|e| Error::Media(format!("LTX-2.5 {label} CRF-18 conditioning failed: {e}")))?;
    rgb8_to_5d_tensor(ctx, &crf_rgb, dst_w, dst_h)
}

fn rgb8_frames_to_5d_tensor(
    ctx: &StepCtx,
    rgb: &[u8],
    num_frames: usize,
    width: u32,
    height: u32,
) -> Result<Tensor> {
    let w = width as usize;
    let h = height as usize;
    let hw = w * h;
    let fhw = num_frames * hw;
    if rgb.len() != fhw * 3 {
        return Err(Error::Config(format!(
            "rgb8_frames_to_5d_tensor byte len {} != {num_frames} * {h} * {w} * 3",
            rgb.len()
        )));
    }
    let mut ncthw = vec![0.0f32; 3 * fhw];
    for f in 0..num_frames {
        let frame_px_base = f * hw;
        for y in 0..h {
            for x in 0..w {
                let px_idx = frame_px_base + y * w + x;
                let src = px_idx * 3;
                ncthw[px_idx] = f32::from(rgb[src]) / 127.5 - 1.0;
                ncthw[fhw + px_idx] = f32::from(rgb[src + 1]) / 127.5 - 1.0;
                ncthw[2 * fhw + px_idx] = f32::from(rgb[src + 2]) / 127.5 - 1.0;
            }
        }
    }
    if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, num_frames, h, w])
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, num_frames, h, w])
    }
}

fn parse_wav_sample_rate(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(size)?;
        if body_end > bytes.len() {
            return None;
        }
        if id == b"fmt " && size >= 16 {
            return Some(u32::from_le_bytes(
                bytes[body_start + 4..body_start + 8].try_into().ok()?,
            ));
        }
        pos = body_end.checked_add(size & 1)?;
    }
    None
}

/// Decode an input audio file (WAV natively in pure Rust; MP3/AAC/FLAC/M4A/OGG/MP4 via `ffmpeg`)
/// into planar stereo F32 `[2 * samples]` plus sample rate, honoring `start_secs` and
/// `max_duration_secs`.
pub(crate) fn decode_ltx25_audio_input(
    path: &Path,
    start_secs: f64,
    max_duration_secs: Option<f64>,
) -> Result<(Vec<f32>, usize, u32)> {
    let raw_bytes = fs::read(path).map_err(|e| {
        Error::Media(format!(
            "failed to read LTX-2.5 audio_input {}: {e}",
            path.display()
        ))
    })?;
    if let (Some(sr), Some((left, right))) = (
        parse_wav_sample_rate(&raw_bytes),
        try_decode_wav_stereo_f32(&raw_bytes),
    ) && sr > 0
    {
        let total = left.len().min(right.len());
        let start_idx = ((start_secs.max(0.0) * f64::from(sr)).round() as usize).min(total);
        let avail = total.saturating_sub(start_idx);
        let take = match max_duration_secs {
            Some(dur) => ((dur.max(0.0) * f64::from(sr)).round() as usize).min(avail),
            None => avail,
        };
        if take == 0 {
            return Err(Error::Media(format!(
                "LTX-2.5 audio_input {} has 0 samples after start_time={start_secs}s",
                path.display()
            )));
        }
        let mut planar = Vec::with_capacity(take * 2);
        planar.extend_from_slice(&left[start_idx..start_idx + take]);
        planar.extend_from_slice(&right[start_idx..start_idx + take]);
        return Ok((planar, 2, sr));
    }

    let sample_rate = LTX25_VOCODER_OUTPUT_SAMPLE_RATE;
    let file_str = path.to_string_lossy();
    let file_arg = if file_str.starts_with('-') {
        format!("file:{file_str}")
    } else {
        file_str.into_owned()
    };
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-loglevel", "error", "-protocol_whitelist", "file,pipe"]);
    if start_secs > 0.0 {
        cmd.args(["-ss", &format!("{start_secs:.9}")]);
    }
    cmd.arg("-i").arg(&file_arg);
    if let Some(dur) = max_duration_secs {
        cmd.args(["-t", &format!("{dur:.9}")]);
    }
    cmd.args([
        "-vn",
        "-ar",
        &sample_rate.to_string(),
        "-ac",
        "2",
        "-f",
        "f32le",
        "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let out = cmd.output().map_err(|e| {
        Error::Media(format!(
            "failed to invoke ffmpeg for LTX-2.5 audio_input {}: {e}",
            path.display()
        ))
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Error::Media(format!(
            "ffmpeg audio decode failed for {} ({}): {}",
            path.display(),
            out.status,
            stderr.trim()
        )));
    }
    let raw = out.stdout;
    let sample_count = raw.len() / 8;
    if sample_count == 0 {
        return Err(Error::Media(format!(
            "LTX-2.5 audio_input {} decoded 0 audio samples",
            path.display()
        )));
    }
    let mut planar = vec![0.0_f32; sample_count * 2];
    for (i, chunk) in raw.as_chunks::<8>().0.iter().enumerate() {
        planar[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        planar[sample_count + i] = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    }
    Ok((planar, 2, sample_rate))
}

fn decode_reference_video_5d_tensor(
    ctx: &StepCtx,
    path: &Path,
    target_frames: u32,
    dst_w: u32,
    dst_h: u32,
    temporal_scale_factor: u32,
) -> Result<Tensor> {
    let decoded = Mp4Reader::read_video_frames_rgb8(path, 0, Some(target_frames as usize))
        .map_err(|e| {
            Error::Media(format!(
                "failed to decode LTX-2.5 video_input {}: {e}",
                path.display()
            ))
        })?;
    if decoded.frame_count == 0 {
        return Err(Error::Media(format!(
            "LTX-2.5 video_input {} contained 0 frames",
            path.display()
        )));
    }
    let indices = temporal_subsample_video_frames(decoded.frame_count, temporal_scale_factor);
    let src_frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
    let mut resized_all = Vec::with_capacity(indices.len() * (dst_w as usize) * (dst_h as usize) * 3);
    for idx in &indices {
        let start = idx * src_frame_bytes;
        let frame_rgb = &decoded.data[start..start + src_frame_bytes];
        let resized = strassen_media::fit::cover(frame_rgb, decoded.width, decoded.height, dst_w, dst_h)
            .map_err(|e| Error::Media(format!("LTX-2.5 video_input cover-crop failed: {e}")))?;
        resized_all.extend_from_slice(&resized);
    }
    rgb8_frames_to_5d_tensor(ctx, &resized_all, indices.len(), dst_w, dst_h)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn is_ic_lora_adapter(label: &str, meta: Ltx25IcLoraMetadata) -> bool {
    if meta.reference_downscale_factor > 1 || meta.reference_temporal_scale_factor > 1 {
        return true;
    }
    let lower = label.to_ascii_lowercase();
    lower.contains("ic-lora") || lower.contains("ic_lora") || lower.contains("iclora")
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn compose_lora_sets(base: &LoraSet, extra: &LoraSet) -> Arc<LoraSet> {
    if extra.is_empty() {
        return Arc::new(base.clone());
    }
    let mut combined = base.clone();
    for ad in extra.adapters() {
        combined.push(ad.clone());
    }
    Arc::new(combined)
}

fn decoded_video_f32_to_rgb8_frames(
    decoded: &[f32],
    shape: [usize; 5],
) -> Result<(u32, u32, u32, Vec<u8>)> {
    let [b, c, f, h, w] = shape;
    if b != 1 || c != 3 || f == 0 || h == 0 || w == 0 {
        return Err(Error::Kernel(format!(
            "unexpected LTX-2.5 decoded video shape {shape:?}"
        )));
    }
    let hw = h * w;
    let fhw = f * hw;
    let mut rgb_all = Vec::with_capacity(f * hw * 3);
    for t in 0..f {
        for y in 0..h {
            for x in 0..w {
                let idx = t * hw + y * w + x;
                for ch in 0..3 {
                    let v = decoded[ch * fhw + idx];
                    if !v.is_finite() {
                        return Err(Error::Kernel(format!(
                            "LTX-2.5 decoded video contains non-finite pixel at frame={t} ({x},{y}) ch={ch}"
                        )));
                    }
                    let u = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgb_all.push(u);
                }
            }
        }
    }
    Ok((f as u32, w as u32, h as u32, rgb_all))
}

fn mux_ltx25_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    fps: u32,
    num_frames: u32,
    rgb_all: &[u8],
    audio_waveform: Option<(&[f32], [usize; 3], u32)>,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("ltx25_out.mp4");
    let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, width, height).with_preset("ultrafast");
    cfg.fps = fps.max(1);
    cfg.audio = audio_waveform.map(|(_, _shape, sr)| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_all, num_frames as usize)
        .map_err(|e| Error::Kernel(format!("MP4 mux video push: {e}")))?;
    if let Some((wav, shape, _sr)) = audio_waveform {
        let channels = shape[1];
        let samples = shape[2];
        if channels == 2 && wav.len() >= 2 * samples {
            let (left, right) = wav[..2 * samples].split_at(samples);
            writer
                .push_audio_stereo_f32(left, right)
                .map_err(|e| Error::Kernel(format!("MP4 mux audio push: {e}")))?;
        } else if channels == 1 && wav.len() >= samples {
            let mono = &wav[..samples];
            writer
                .push_audio_stereo_f32(mono, mono)
                .map_err(|e| Error::Kernel(format!("MP4 mux mono audio push: {e}")))?;
        }
    }
    let _summary = writer
        .finish()
        .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
    let bytes = fs::read(&mp4_path)?;
    Ok(bytes)
}

/// Mux a newly generated stereo audio track onto the original source video via `-c:v copy` so
/// sound-only retakes never crop or re-encode the source video stream (e.g. preserving 1920x1080).
fn mux_ltx25_sound_retake_mp4(
    work_dir: &Path,
    source_video: &Path,
    audio_stereo: Option<(&[f32], &[f32], u32)>,
) -> Result<Vec<u8>> {
    let Some((left, right, sample_rate)) = audio_stereo else {
        return Ok(fs::read(source_video)?);
    };
    fs::create_dir_all(work_dir)?;
    let n = left.len().min(right.len());
    let tmp_audio = work_dir.join("ltx25_sound_retake.f32le");
    let mut raw_pcm = Vec::with_capacity(n * 8);
    for i in 0..n {
        let l = if left[i].is_finite() { left[i] } else { 0.0 };
        let r = if right[i].is_finite() { right[i] } else { 0.0 };
        raw_pcm.extend_from_slice(&l.to_le_bytes());
        raw_pcm.extend_from_slice(&r.to_le_bytes());
    }
    fs::write(&tmp_audio, &raw_pcm)?;

    let out_mp4 = work_dir.join("ltx25_out.mp4");
    let v_arg = ffmpeg_safe_file_arg(source_video);
    let a_arg = ffmpeg_safe_file_arg(&tmp_audio);
    let out_arg = ffmpeg_safe_file_arg(&out_mp4);
    let sr_str = sample_rate.to_string();
    let af = format!(
        "aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo"
    );

    let out = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i"])
        .arg(&v_arg)
        .args([
            "-protocol_whitelist",
            "file",
            "-f",
            "f32le",
            "-ar",
            &sr_str,
            "-ac",
            "2",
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
            "192k",
            "-af",
            &af,
            "-movflags",
            "+faststart",
        ])
        .arg(&out_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    let _ = fs::remove_file(&tmp_audio);

    let out = out.map_err(|e| {
        Error::Media(format!(
            "failed to invoke ffmpeg for LTX-2.5 sound-only retake stream-copy mux: {e}"
        ))
    })?;
    if !out.status.success() {
        let _ = fs::remove_file(&out_mp4);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Error::Media(format!(
            "ffmpeg sound-only retake stream-copy mux failed ({}): {}",
            out.status,
            stderr.trim()
        )));
    }
    Ok(fs::read(&out_mp4)?)
}

struct OwnedKeyframeTensors {
    frame_idx: i32,
    strength: f32,
    replace_in_place: bool,
    pixels_stage1: Tensor,
    pixels_stage2: Option<Tensor>,
    pixels_epilogue: Option<Tensor>,
}

/// Extended LTX-2.5 execution entry point supporting user LoRAs & IC-LoRAs, `last_frame` +
/// arbitrary multi-keyframe conditioning, `A2Vid`, `DFR` (1080p & 4K UHD), and optional Gemma-4
/// prompt upsampling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_ltx25_with_components_extended<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &Ltx25Request,
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    ic_lora_meta: Ltx25IcLoraMetadata,
    stage2_non_ic_loras: Option<Arc<LoraSet>>,
    detailing_loras: Option<Arc<LoraSet>>,
    detailing_ic_meta: Ltx25IcLoraMetadata,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(Ltx25Output {
            mp4_bytes: Vec::new(),
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            has_audio: false,
            audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
            seed: req.seed,
            cancelled: true,
            peak_vram_bytes: 0,
            effective_prompt: req.prompt.clone(),
        });
    }

    // Decode optional A2Vid source audio first so omitting `duration`/`num_frames` derives
    // `num_frames` directly from effective decoded audio length (verbatim `a2vid_two_stage.py`).
    // Always cap decode duration at `LTX25_MAX_DURATION_SECS` so long audio files don't waste
    // STFT/VAE time before truncation.
    let decoded_audio = if let Some(ref audio_ref) = req.audio_input {
        let audio_path = audio_ref.staged_path()?;
        let max_dur = Some(
            req.audio_max_duration
                .or_else(|| {
                    req.explicit_frame_count
                        .then(|| f64::from(req.num_frames) / req.fps.max(1.0))
                })
                .unwrap_or(LTX25_MAX_DURATION_SECS)
                .min(LTX25_MAX_DURATION_SECS),
        );
        Some(decode_ltx25_audio_input(
            audio_path,
            req.audio_start_time,
            max_dur,
        )?)
    } else {
        None
    };

    let effective_num_frames = if !req.explicit_frame_count
        && let Some((ref wav, channels, sr)) = decoded_audio
    {
        let samples = wav.len() / channels.max(1);
        let dur_secs = (samples as f64) / f64::from(sr.max(1));
        num_frames_from_audio_duration(dur_secs, req.fps).clamp(9, 481)
    } else {
        req.num_frames
    };

    let decoded_first_frame = if let Some(ref src) = req.first_frame {
        Some(src.decode_rgb()?)
    } else {
        None
    };
    let encoded_prompt = req.prompt.clone();
    let prompt_for_conditioning = encoded_prompt.as_str();

    let text_encoder_dim = connectors.config.text_encoder_dim();
    let num_gemma_layers = connectors.config.text_proj_in_factor.saturating_sub(1).max(1);
    let text_hs = prepare_ltx25_conditioning_cached(
        prompt_for_conditioning,
        num_gemma_layers,
        text_encoder_dim,
        llm_cfg,
        llm_cache,
        None,
    )?;

    let (s1_w, s1_h, s2_w, s2_h, epi_dims, total_steps, two_stage_plan, dfr_plan) = if req.dfr {
        let _ = dfr_resolve_canvas(effective_num_frames)
            .map_err(|e| Error::Config(e.to_string()))?;
        let spatial_div = 1u32 << req.spatial_upscalings;
        let sw1 = req.width / spatial_div;
        let sh1 = req.height / spatial_div;
        let sw2 = req.width / (spatial_div / 2);
        let sh2 = req.height / (spatial_div / 2);
        let epi = (req.spatial_upscalings == 2).then_some((req.width, req.height));
        let mut dfr_req = Ltx25DfrRequest::new(
            effective_num_frames,
            req.width,
            req.height,
            req.fps,
            req.seed,
        );
        dfr_req.spatial_upscalings = req.spatial_upscalings;
        let steps = dfr_req.total_steps().max(1) as u64;
        (sw1, sh1, sw2, sh2, epi, steps, None, Some(dfr_req))
    } else {
        let plan = Ltx25TwoStagePlan::for_canvas_two_stage(
            effective_num_frames,
            req.height,
            req.width,
            req.fps,
        )
        .map_err(|e| Error::Config(e.to_string()))?;
        let sw1 = (plan.stage1_grid.latent_width as u32) * LTX25_VAE_SPATIAL_STRIDE;
        let sh1 = (plan.stage1_grid.latent_height as u32) * LTX25_VAE_SPATIAL_STRIDE;
        let steps = plan.total_steps().max(1) as u64;
        (sw1, sh1, req.width, req.height, None, steps, Some(plan), None)
    };

    let target_seq_len = resolve_ltx25_padded_seq_len(
        text_hs.seq_len,
        connectors.config.video_connector_num_learnable_registers,
        connectors.config.audio_connector_num_learnable_registers,
        LTX25_GEMMA_MAX_TOKENS,
    );
    let (padded_text_bf16, text_mask, padded_seq_len) =
        left_pad_ltx25_hidden_states(&text_hs, target_seq_len)?;

    let engine = Arc::clone(pipeline.engine());
    let input_scratch = padded_text_bf16
        .len()
        .saturating_add(16 * 1024 * 1024)
        .max(64 * 1024 * 1024);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), input_scratch)?;

    let text_tensor = ctx.from_host_bf16(
        &padded_text_bf16,
        [1, padded_seq_len, text_encoder_dim],
    )?;
    // Free ~367 MiB host staging buffer now that `text_tensor` is uploaded.
    drop(padded_text_bf16);
    drop(text_hs);

    let attn_policy = req.resolve_attention_policy(engine.arch())?;

    if let Some(ref retake) = req.retake {
        return execute_ltx25_retake(
            request_id,
            req,
            retake,
            connectors,
            pipeline,
            video_vae,
            audio_vae,
            vocoder,
            &text_tensor,
            &text_mask,
            encoded_prompt,
            attn_policy,
            work_dir,
            cancel_flag,
            writer,
        );
    }
    if let Some(ref pickup) = req.pickup {
        return execute_ltx25_pickup(
            request_id,
            req,
            pickup,
            effective_num_frames,
            connectors,
            pipeline,
            video_vae,
            audio_vae,
            vocoder,
            &text_tensor,
            &text_mask,
            encoded_prompt,
            attn_policy,
            work_dir,
            cancel_flag,
            writer,
        );
    }

    let (first_low, first_s2, first_epi) = if let Some((iw, ih, ref irgb)) = decoded_first_frame {
        let low_t = prepare_ltx25_conditioning_still_tensor(
            &ctx,
            irgb,
            iw,
            ih,
            s1_w,
            s1_h,
            "first_frame",
        )?;
        let s2_t = prepare_ltx25_conditioning_still_tensor(
            &ctx,
            irgb,
            iw,
            ih,
            s2_w,
            s2_h,
            "first_frame",
        )?;
        let epi_t = if let Some((ew, eh)) = epi_dims {
            Some(prepare_ltx25_conditioning_still_tensor(
                &ctx,
                irgb,
                iw,
                ih,
                ew,
                eh,
                "first_frame",
            )?)
        } else {
            None
        };
        (Some(low_t), Some(s2_t), epi_t)
    } else {
        (None, None, None)
    };

    // Build `last_frame` + arbitrary `keyframes` pixel tensors.
    let mut owned_keyframes: Vec<OwnedKeyframeTensors> =
        Vec::with_capacity(req.keyframes.len() + usize::from(req.last_frame.is_some()));
    for kf in &req.keyframes {
        let resolved_idx = if kf.frame_idx < 0 {
            (effective_num_frames as i32) + kf.frame_idx
        } else {
            kf.frame_idx
        };
        if resolved_idx < 0 || (resolved_idx as u32) >= effective_num_frames {
            return Err(Error::Config(format!(
                "LTX-2.5 keyframe frame_idx={} resolves to {resolved_idx} outside [0, {effective_num_frames})",
                kf.frame_idx
            )));
        }
        let (iw, ih, irgb) = kf.image.decode_rgb()?;
        let s1_t = prepare_ltx25_conditioning_still_tensor(
            &ctx,
            &irgb,
            iw,
            ih,
            s1_w,
            s1_h,
            "keyframe",
        )?;
        let s2_t = prepare_ltx25_conditioning_still_tensor(
            &ctx,
            &irgb,
            iw,
            ih,
            s2_w,
            s2_h,
            "keyframe",
        )?;
        let epi_t = if let Some((ew, eh)) = epi_dims {
            Some(prepare_ltx25_conditioning_still_tensor(
                &ctx,
                &irgb,
                iw,
                ih,
                ew,
                eh,
                "keyframe",
            )?)
        } else {
            None
        };
        owned_keyframes.push(OwnedKeyframeTensors {
            frame_idx: resolved_idx,
            strength: kf.strength,
            replace_in_place: kf.replace_in_place,
            pixels_stage1: s1_t,
            pixels_stage2: Some(s2_t),
            pixels_epilogue: epi_t,
        });
    }
    if let Some(ref last_src) = req.last_frame {
        let (iw, ih, irgb) = last_src.decode_rgb()?;
        let s1_t = prepare_ltx25_conditioning_still_tensor(
            &ctx,
            &irgb,
            iw,
            ih,
            s1_w,
            s1_h,
            "last_frame",
        )?;
        let s2_t = prepare_ltx25_conditioning_still_tensor(
            &ctx,
            &irgb,
            iw,
            ih,
            s2_w,
            s2_h,
            "last_frame",
        )?;
        let epi_t = if let Some((ew, eh)) = epi_dims {
            Some(prepare_ltx25_conditioning_still_tensor(
                &ctx,
                &irgb,
                iw,
                ih,
                ew,
                eh,
                "last_frame",
            )?)
        } else {
            None
        };
        owned_keyframes.push(OwnedKeyframeTensors {
            frame_idx: (effective_num_frames as i32) - 1,
            strength: 1.0,
            replace_in_place: false,
            pixels_stage1: s1_t,
            pixels_stage2: Some(s2_t),
            pixels_epilogue: epi_t,
        });
    }

    // Decode optional IC-LoRA reference video (`video_input`).
    let eff_downscale = req
        .reference_downscale_factor
        .unwrap_or(ic_lora_meta.reference_downscale_factor)
        .max(1);
    let eff_temporal_scale = req
        .reference_temporal_scale_factor
        .unwrap_or(ic_lora_meta.reference_temporal_scale_factor)
        .max(1);
    let align_down_32 = |v: u32| -> u32 {
        ((v / LTX25_VAE_SPATIAL_STRIDE) * LTX25_VAE_SPATIAL_STRIDE).max(LTX25_VAE_SPATIAL_STRIDE)
    };
    let owned_ref_video = if let Some(ref video_ref) = req.video_input {
        let video_path = video_ref.staged_path()?;
        let ref_s1_w = align_down_32(s1_w / eff_downscale);
        let ref_s1_h = align_down_32(s1_h / eff_downscale);
        let t1 = decode_reference_video_5d_tensor(
            &ctx,
            video_path,
            effective_num_frames,
            ref_s1_w,
            ref_s1_h,
            eff_temporal_scale,
        )?;
        let t2 = if req.stage_2_ic_lora {
            let ref_s2_w = align_down_32(s2_w / eff_downscale);
            let ref_s2_h = align_down_32(s2_h / eff_downscale);
            Some(decode_reference_video_5d_tensor(
                &ctx,
                video_path,
                effective_num_frames,
                ref_s2_w,
                ref_s2_h,
                eff_temporal_scale,
            )?)
        } else {
            None
        };
        Some((t1, t2))
    } else {
        None
    };

    let keyframe_inputs: Vec<Ltx25KeyframePixelInput<'_>> = owned_keyframes
        .iter()
        .map(|k| Ltx25KeyframePixelInput {
            frame_idx: k.frame_idx,
            strength: k.strength,
            replace_in_place: k.replace_in_place,
            pixels_stage1: &k.pixels_stage1,
            pixels_stage2: k.pixels_stage2.as_ref(),
            pixels_epilogue: k.pixels_epilogue.as_ref(),
        })
        .collect();
    let audio_input = decoded_audio
        .as_ref()
        .map(|(wav, channels, sr)| Ltx25AudioInput {
            waveform_planar: wav.as_slice(),
            channels: *channels,
            sample_rate: *sr,
            freeze_in_stage2: !req.refine_audio,
        });
    // Verbatim `ICLoraPipeline` (`DEFAULT_IC_LORA_STAGES = [1]`): when `stage_2_ic_lora == false`,
    // swap Stage 2 to the non-IC-LoRA user adapter set (or empty when only IC-LoRA(s) are loaded)
    // so an IC-LoRA never runs in Stage 2 without its reference video tokens.
    let ic_stage2_loras = if owned_ref_video.is_some()
        && !req.stage_2_ic_lora
        && !pipeline.loras().is_empty()
    {
        Some(match stage2_non_ic_loras {
            Some(ref non_ic) if non_ic.len() < pipeline.loras().len() => Arc::clone(non_ic),
            _ => LoraSet::empty_arc(),
        })
    } else {
        None
    };
    let reference_video = owned_ref_video
        .as_ref()
        .map(|(t1, t2)| Ltx25ReferenceVideoInput {
            pixels_stage1: t1,
            pixels_stage2: t2.as_ref(),
            downscale_factor: eff_downscale,
            temporal_scale_factor: eff_temporal_scale,
            strength: req.video_conditioning_strength,
            attention_strength: req.conditioning_attention_strength,
            apply_stage2_ic_lora: req.stage_2_ic_lora,
            stage2_loras: ic_stage2_loras,
        });

    let ext_inputs = Ltx25ExtendedInputs {
        first_frame_low_res: first_low.as_ref(),
        first_frame_full_res: first_s2.as_ref(),
        first_frame_epilogue: first_epi.as_ref(),
        keyframes: keyframe_inputs,
        audio_input,
        reference_video,
    };

    let mut cbs = IpcStepCallbacks::new(
        request_id,
        "denoising",
        0,
        Some(total_steps),
        Arc::clone(&cancel_flag),
        writer,
    );
    let ts_res = if req.dfr {
        let mut dfr_req = dfr_plan.expect("DFR plan initialized");
        dfr_req.i2v = req.first_frame.is_some();
        dfr_req.decode_audio = req.decode_audio;
        dfr_req.detailing_downscale_factor = detailing_ic_meta.reference_downscale_factor.max(2);
        dfr_req.detailing_loras = detailing_loras;
        dfr_req.quant_policy = QuantPolicy::auto();
        dfr_req.attn_policy = attn_policy.clone();
        run_dfr_av(
            connectors,
            pipeline,
            upsampler,
            video_vae,
            audio_vae,
            vocoder,
            &text_tensor,
            &text_mask,
            &ext_inputs,
            &dfr_req,
            &mut cbs,
        )
    } else {
        let plan = two_stage_plan.expect("non-DFR path always builds Ltx25TwoStagePlan");
        let mut ts_req = Ltx25TwoStageRequest::new(plan, req.seed);
        ts_req.i2v = req.first_frame.is_some();
        ts_req.decode_audio = req.decode_audio;
        ts_req.quant_policy = QuantPolicy::auto();
        ts_req.attn_policy = attn_policy.clone();
        run_two_stage_av_extended(
            connectors,
            pipeline,
            upsampler,
            video_vae,
            audio_vae,
            vocoder,
            &text_tensor,
            &text_mask,
            &ext_inputs,
            &ts_req,
            &mut cbs,
        )
    };
    if let Some(io_err) = cbs.take_io_error() {
        return Err(Error::Io(io_err));
    }
    let ts_out = match ts_res.map_err(ltx25_err_to_strassen) {
        Ok(out) => {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(Ltx25Output {
                    mp4_bytes: Vec::new(),
                    width: req.width,
                    height: req.height,
                    num_frames: effective_num_frames,
                    fps: req.fps,
                    has_audio: false,
                    audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
                    seed: req.seed,
                    cancelled: true,
                    peak_vram_bytes: 0,
                    effective_prompt: encoded_prompt,
                });
            }
            out
        }
        Err(Error::Cancelled) => {
            return Ok(Ltx25Output {
                mp4_bytes: Vec::new(),
                width: req.width,
                height: req.height,
                num_frames: effective_num_frames,
                fps: req.fps,
                has_audio: false,
                audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes: 0,
                effective_prompt: encoded_prompt,
            });
        }
        Err(err) => return Err(err),
    };

    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
    let mux_t0 = Instant::now();
    let (decoded_frames, decoded_w, decoded_h, rgb_all) =
        decoded_video_f32_to_rgb8_frames(&ts_out.decoded_video_f32, ts_out.decoded_video_shape)?;
    let audio_tuple = match (
        ts_out.decoded_audio_waveform_f32.as_deref(),
        ts_out.decoded_audio_shape,
    ) {
        (Some(wav), Some(shape)) if req.decode_audio => {
            Some((wav, shape, ts_out.audio_output_sample_rate))
        }
        _ => None,
    };
    let has_audio = audio_tuple.is_some();
    let mp4_bytes = mux_ltx25_mp4(
        work_dir,
        decoded_w,
        decoded_h,
        req.fps.round() as u32,
        decoded_frames,
        &rgb_all,
        audio_tuple,
    )?;
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(
        writer,
        request_id,
        "muxing",
        1,
        1,
        mux_ms,
        total_steps + 1,
    )?;

    Ok(Ltx25Output {
        mp4_bytes,
        width: decoded_w,
        height: decoded_h,
        num_frames: decoded_frames,
        fps: req.fps,
        has_audio,
        audio_sample_rate: ts_out.audio_output_sample_rate,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes,
        effective_prompt: encoded_prompt,
    })
}

fn align_ltx25_canvas_side(side: u32) -> u32 {
    ((side / LTX25_VAE_SPATIAL_STRIDE) * LTX25_VAE_SPATIAL_STRIDE).max(LTX25_VAE_SPATIAL_STRIDE)
}

fn encode_ltx25_canvas_video_latents(
    engine: &Arc<Engine>,
    video_vae: &AutoencoderKLLTX2Video,
    frames_rgb: &[u8],
    num_frames: usize,
    width: u32,
    height: u32,
) -> Result<Vec<f32>> {
    let scratch = (num_frames * (width as usize) * (height as usize) * 3 * 4)
        .saturating_add(64 * 1024 * 1024);
    let ctx = StepCtx::with_engine(Arc::clone(engine), scratch)?;
    ctx.scope(|s| {
        let pixels = rgb8_frames_to_5d_tensor(s, frames_rgb, num_frames, width, height)?;
        let lat = video_vae
            .encode_unnormalized(s, &pixels, None)
            .map_err(|e| Error::Config(format!("LTX-2.5 video VAE encode failed: {e}")))?;
        s.to_host_f32(&lat)
    })
}

fn encode_ltx25_canvas_audio_latents(
    engine: &Arc<Engine>,
    audio_vae: &AutoencoderKLLTX2Audio,
    planar_stereo: &[f32],
    channels: usize,
    sample_rate: u32,
    target_audio_tokens: usize,
) -> Result<Vec<f32>> {
    let a_c = audio_vae.config().latent_channels;
    let a_m = audio_vae.config().mel_bins / LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR;
    let ctx = StepCtx::with_engine(Arc::clone(engine), 64 * 1024 * 1024)?;
    let (enc_t, enc_host) = ctx.scope(|s| {
        let mel_t = waveform_to_log_mel_tensor(
            s,
            planar_stereo,
            channels,
            sample_rate,
            &Ltx25MelConfig::ltx25(),
        )
        .map_err(|e| Error::Config(format!("LTX-2.5 audio mel spectrogram failed: {e}")))?;
        let post = audio_vae
            .encode(s, &mel_t)
            .map_err(|e| Error::Config(format!("LTX-2.5 audio VAE encode failed: {e}")))?;
        let t_lat = post.mode().dim(2)?;
        Ok((t_lat, s.to_host_f32(post.mode())?))
    })?;

    // Conform [1, C, enc_t, M] -> [1, C, target_audio_tokens, M] (truncate or zero-pad).
    let mut out = vec![0.0_f32; a_c * target_audio_tokens * a_m];
    let copy_t = enc_t.min(target_audio_tokens);
    for c in 0..a_c {
        for t in 0..copy_t {
            let src_off = (c * enc_t + t) * a_m;
            let dst_off = (c * target_audio_tokens + t) * a_m;
            out[dst_off..dst_off + a_m].copy_from_slice(&enc_host[src_off..src_off + a_m]);
        }
    }
    Ok(out)
}

fn decode_ltx25_canvas_audio_stereo(
    engine: &Arc<Engine>,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    audio_latents_4d: &[f32],
    audio_tokens: usize,
) -> Result<([Vec<f32>; 2], u32)> {
    let a_c = audio_vae.config().latent_channels;
    let a_m = audio_vae.config().mel_bins / LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR;
    let ctx = StepCtx::with_engine(Arc::clone(engine), 64 * 1024 * 1024)?;
    let (w_shape, w_host) = ctx.scope(|s| {
        let a_4d = s.from_host_f32(audio_latents_4d, [1, a_c, audio_tokens, a_m])?;
        let mel_t = audio_vae
            .decode(s, &a_4d)
            .map_err(|e| Error::Config(format!("LTX-2.5 audio VAE decode failed: {e}")))?;
        let wav_t = vocoder
            .forward(s, &mel_t)
            .map_err(|e| Error::Config(format!("LTX-2.5 vocoder failed: {e}")))?;
        let shp = [wav_t.dim(0)?, wav_t.dim(1)?, wav_t.dim(2)?];
        Ok((shp, s.to_host_f32(&wav_t)?))
    })?;
    let channels = w_shape[1].max(1);
    let samples = w_shape[2];
    let left = w_host[..samples].to_vec();
    let right = if channels >= 2 && w_host.len() >= 2 * samples {
        w_host[samples..2 * samples].to_vec()
    } else {
        left.clone()
    };
    Ok(([left, right], vocoder.config().output_sampling_rate))
}

fn slice_planar_audio_window(
    planar: &[f32],
    channels: usize,
    sample_rate: u32,
    start_s: f64,
    duration_s: f64,
) -> Vec<f32> {
    let ch = channels.max(1);
    let total_samples = planar.len() / ch;
    let start_idx = ((start_s.max(0.0) * f64::from(sample_rate)).round() as usize).min(total_samples);
    let target_len = ((duration_s.max(0.0) * f64::from(sample_rate)).round() as usize).max(1);
    let mut out = vec![0.0_f32; ch * target_len];
    let avail = total_samples.saturating_sub(start_idx).min(target_len);
    for c in 0..ch {
        let src_base = c * total_samples + start_idx;
        let dst_base = c * target_len;
        if avail > 0 {
            out[dst_base..dst_base + avail].copy_from_slice(&planar[src_base..src_base + avail]);
        }
    }
    out
}

/// Execute `ltx-2.5/retake` over a staged take MP4 using [`ltx_2_5::edits::plan_retake`],
/// [`ltx_2_5::TemporalRegionMask::retake`], [`ltx_2_5::run_canvas_av`],
/// [`ltx_2_5::FrameEditCompositor`], and [`ltx_2_5::splice_audio_waveform`].
#[allow(clippy::too_many_arguments)]
fn execute_ltx25_retake<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &Ltx25Request,
    retake: &Ltx25RetakeRequest,
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    text_tensor: &Tensor,
    text_mask: &[bool],
    encoded_prompt: String,
    attn_policy: AttentionPolicy,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    let video_path = retake.video.staged_path()?;
    let probe = probe_mp4(video_path)
        .map_err(|e| Error::Media(format!("failed to probe LTX-2.5 retake video: {e}")))?;
    let probe_fps = probe.fps();
    let fps = if probe_fps.is_finite() && probe_fps > 0.0 {
        probe_fps
    } else {
        req.fps
    };
    let decoded = Mp4Reader::read_video_frames_rgb8(video_path, 0, None).map_err(|e| {
        Error::Media(format!(
            "failed to decode LTX-2.5 retake video {}: {e}",
            video_path.display()
        ))
    })?;
    if decoded.frame_count < 9 {
        return Err(Error::Config(format!(
            "LTX-2.5 retake requires a take with at least 9 frames (got {})",
            decoded.frame_count
        )));
    }
    let canvas_w = align_ltx25_canvas_side(decoded.width);
    let canvas_h = align_ltx25_canvas_side(decoded.height);
    let src_frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
    let dst_frame_bytes = (canvas_w as usize) * (canvas_h as usize) * 3;
    let total_frames = decoded.frame_count;

    // Normalize source frames to the VAE 32px grid only when needed; otherwise borrow zero-copy.
    let aligned_frames: Vec<Vec<u8>> = (0..total_frames)
        .map(|i| {
            let src = &decoded.data[i * src_frame_bytes..(i + 1) * src_frame_bytes];
            if decoded.width == canvas_w && decoded.height == canvas_h {
                Ok(src.to_vec())
            } else {
                strassen_media::fit::cover(src, decoded.width, decoded.height, canvas_w, canvas_h)
                    .map_err(|e| Error::Media(format!("LTX-2.5 retake frame cover-crop failed: {e}")))
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let start_frame = ((retake.start_s * fps).round() as usize).min(total_frames.saturating_sub(1));
    let end_frame = ((retake.end_s * fps).round() as usize).min(total_frames);
    if end_frame <= start_frame {
        return Err(Error::Config(format!(
            "LTX-2.5 retake range [{:.3}s, {:.3}s] resolves to empty frame span [{start_frame}, {end_frame}) on a {total_frames}-frame take at {fps:.2} fps",
            retake.start_s, retake.end_s
        )));
    }

    let frame_refs: Vec<&[u8]> = aligned_frames.iter().map(Vec::as_slice).collect();
    let shot_cuts = detect_shot_changes(&frame_refs, canvas_w, canvas_h)
        .map_err(|e| Error::Media(format!("LTX-2.5 retake shot-change detection failed: {e}")))?;
    let cut_before = nearest_shot_cut(&shot_cuts, start_frame, LTX25_SHOT_CUT_SNAP_RADIUS)
        .filter(|&c| c <= start_frame)
        .or_else(|| shot_cuts.iter().copied().rfind(|&c| c <= start_frame));
    let cut_after = nearest_shot_cut(&shot_cuts, end_frame, LTX25_SHOT_CUT_SNAP_RADIUS)
        .filter(|&c| c >= end_frame)
        .or_else(|| shot_cuts.iter().copied().find(|&c| c >= end_frame));
    let before_avail = cut_before.map_or(start_frame, |c| start_frame.saturating_sub(c));
    let after_avail = cut_after.map_or(total_frames.saturating_sub(end_frame), |c| {
        c.saturating_sub(end_frame)
    });

    let pieces = plan_retake(start_frame, end_frame, before_avail, after_avail)
        .map_err(|e| Error::Config(format!("LTX-2.5 retake planning failed: {e}")))?;

    let src_audio = decode_ltx25_audio_input(video_path, 0.0, None).ok();
    let out_sr = vocoder.config().output_sampling_rate;
    let total_audio_samples = ((total_frames as f64 / fps) * f64::from(out_sr)).round() as usize;
    let mut spliced_audio: Option<[Vec<f32>; 2]> = match (&src_audio, retake.redo) {
        (Some((planar, ch, sr)), _) if *sr == out_sr => {
            let n = (planar.len() / (*ch).max(1)).max(total_audio_samples);
            let mut l = vec![0.0_f32; n];
            let mut r = vec![0.0_f32; n];
            let src_n = planar.len() / (*ch).max(1);
            l[..src_n].copy_from_slice(&planar[..src_n]);
            if *ch >= 2 && planar.len() >= 2 * src_n {
                r[..src_n].copy_from_slice(&planar[src_n..2 * src_n]);
            } else {
                r[..src_n].copy_from_slice(&planar[..src_n]);
            }
            Some([l, r])
        }
        (None, Ltx25RedoMode::Video) => None,
        _ => Some([
            vec![0.0_f32; total_audio_samples],
            vec![0.0_f32; total_audio_samples],
        ]),
    };

    let engine = Arc::clone(pipeline.engine());
    let mut compositor = FrameEditCompositor::new();
    let steps_per_piece = Ltx25CanvasScheduler::distilled_canvas(req.seed).total_steps() as u64;
    let total_steps = (pieces.len() as u64).saturating_mul(steps_per_piece).max(1);
    let mut peak_vram_bytes = 0u64;

    for (piece_idx, piece) in pieces.iter().enumerate() {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(Ltx25Output {
                mp4_bytes: Vec::new(),
                width: canvas_w,
                height: canvas_h,
                num_frames: total_frames as u32,
                fps,
                has_audio: false,
                audio_sample_rate: out_sr,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes,
                effective_prompt: encoded_prompt,
            });
        }
        let mut piece_rgb = Vec::with_capacity(piece.frames * dst_frame_bytes);
        for offset in 0..piece.frames {
            let idx = (piece.first + offset).min(total_frames - 1);
            piece_rgb.extend_from_slice(&aligned_frames[idx]);
        }
        let grid = Ltx25LatentGrid::from_pixels(piece.frames as u32, canvas_h, canvas_w, fps)
            .map_err(|e| Error::Config(format!("LTX-2.5 retake grid invalid: {e}")))?;
        let clean_v_5d = encode_ltx25_canvas_video_latents(
            &engine,
            video_vae,
            &piece_rgb,
            piece.frames,
            canvas_w,
            canvas_h,
        )?;
        let clean_a_4d = if let Some((ref planar, ch, sr)) = src_audio {
            let win_start_s = piece.first as f64 / fps;
            let win_dur_s = piece.frames as f64 / fps;
            let slice = slice_planar_audio_window(planar, ch, sr, win_start_s, win_dur_s);
            Some(encode_ltx25_canvas_audio_latents(
                &engine,
                audio_vae,
                &slice,
                ch,
                sr,
                grid.audio_tokens(),
            )?)
        } else {
            None
        };

        let span = piece.span_seconds(fps);
        let (video_span, audio_span) = match retake.redo {
            Ltx25RedoMode::Both => (Some(span), Some(span)),
            Ltx25RedoMode::Video => (Some(span), None),
            Ltx25RedoMode::Sound => (None, Some(span)),
        };
        let mask = TemporalRegionMask::retake(pipeline.config(), grid, video_span, audio_span);
        let sched = Ltx25CanvasScheduler::distilled_canvas(req.seed.wrapping_add(piece_idx as u64));

        let mut cbs = IpcStepCallbacks::new(
            request_id,
            "denoising",
            (piece_idx as u64) * steps_per_piece,
            Some(total_steps),
            Arc::clone(&cancel_flag),
            writer,
        );
        let canvas_res = run_canvas_av(
            connectors,
            pipeline,
            video_vae,
            audio_vae,
            text_tensor,
            text_mask,
            &clean_v_5d,
            clean_a_4d.as_deref(),
            &mask,
            &sched,
            QuantPolicy::auto(),
            attn_policy.clone(),
            64 * 1024 * 1024,
            &mut cbs,
        );
        if let Some(io_err) = cbs.take_io_error() {
            return Err(Error::Io(io_err));
        }
        let canvas_out = canvas_res.map_err(ltx25_err_to_strassen)?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        if retake.redo != Ltx25RedoMode::Sound {
            let _ = crate::server::send_stage_frame_with_phase(
                writer,
                request_id,
                "decoding",
                executor_api::StagePhase::PeakDecode,
            );
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            let v_shape = [
                1,
                pipeline.config().in_channels as usize,
                grid.latent_frames,
                grid.latent_height,
                grid.latent_width,
            ];
            let (dec_shape, dec_f32) = video_vae
                .decode_denormalized_host_f32_adaptive(
                    &dec_ctx,
                    &canvas_out.video_latents_5d,
                    v_shape,
                    DType::Bf16,
                    None,
                )
                .map_err(|e| Error::Config(format!("LTX-2.5 retake video decode failed: {e}")))?;
            let (dec_frames, dec_w, dec_h, dec_rgb) =
                decoded_video_f32_to_rgb8_frames(&dec_f32, dec_shape)?;
            let made_fb = (dec_w as usize) * (dec_h as usize) * 3;
            let made_slices: Vec<&[u8]> = (0..dec_frames as usize)
                .map(|i| &dec_rgb[i * made_fb..(i + 1) * made_fb])
                .collect();
            compositor
                .put(piece, &made_slices)
                .map_err(|e| Error::Media(format!("LTX-2.5 retake frame composite failed: {e}")))?;
        }

        if retake.redo != Ltx25RedoMode::Video
            && let Some(ref mut stereo_out) = spliced_audio
        {
            let ([made_l, made_r], made_sr) = decode_ltx25_canvas_audio_stereo(
                &engine,
                audio_vae,
                vocoder,
                &canvas_out.audio_latents_4d,
                grid.audio_tokens(),
            )?;
            let at = ((piece.first as f64 / fps) * f64::from(made_sr)).round() as usize;
            let s_start = ((piece.start as f64 / fps) * f64::from(made_sr)).round() as usize;
            let s_end = ((piece.end as f64 / fps) * f64::from(made_sr))
                .round()
                .min(stereo_out[0].len() as f64) as usize;
            let fade = (LTX25_AUDIO_CROSSFADE_SECS * f64::from(made_sr)).round() as usize;
            let lead = if piece.before() > 0 {
                AudioSpliceSide::Context
            } else {
                AudioSpliceSide::None
            };
            let tail = if piece.after() > 0 {
                AudioSpliceSide::Context
            } else {
                AudioSpliceSide::None
            };
            if s_end > s_start {
                splice_audio_waveform(
                    stereo_out.as_mut_slice(),
                    &[made_l.as_slice(), made_r.as_slice()],
                    at,
                    s_start,
                    s_end,
                    lead,
                    tail,
                    fade,
                )
                .map_err(|e| Error::Media(format!("LTX-2.5 retake audio splice failed: {e}")))?;
            }
        }
    }

    let mux_t0 = Instant::now();
    let (mp4_bytes, out_w, out_h, has_audio) = if retake.redo == Ltx25RedoMode::Sound {
        // Sound-only retake: stream-copy the original video track untouched (`-c:v copy`) so
        // non-32-aligned sources (e.g. 1920x1080) are never cropped or re-encoded.
        let audio_ref = spliced_audio
            .as_ref()
            .map(|[l, r]| (l.as_slice(), r.as_slice(), out_sr));
        let bytes = mux_ltx25_sound_retake_mp4(work_dir, video_path, audio_ref)?;
        (bytes, decoded.width, decoded.height, audio_ref.is_some())
    } else {
        let mut final_rgb = Vec::with_capacity(total_frames * dst_frame_bytes);
        for (idx, own) in aligned_frames.iter().enumerate() {
            let blended = compositor
                .at(idx, own)
                .map_err(|e| Error::Media(format!("LTX-2.5 retake frame blend failed: {e}")))?;
            final_rgb.extend_from_slice(&blended);
        }

        let planar_audio_buf: Option<(Vec<f32>, [usize; 3], u32)> = spliced_audio.map(|[l, r]| {
            let n = l.len().min(r.len());
            let mut flat = Vec::with_capacity(2 * n);
            flat.extend_from_slice(&l[..n]);
            flat.extend_from_slice(&r[..n]);
            (flat, [1, 2, n], out_sr)
        });
        let audio_tuple = planar_audio_buf
            .as_ref()
            .map(|(w, s, sr)| (w.as_slice(), *s, *sr));
        let has_audio = audio_tuple.is_some();
        let bytes = mux_ltx25_mp4(
            work_dir,
            canvas_w,
            canvas_h,
            fps.round() as u32,
            total_frames as u32,
            &final_rgb,
            audio_tuple,
        )?;
        (bytes, canvas_w, canvas_h, has_audio)
    };
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(writer, request_id, "muxing", 1, 1, mux_ms, total_steps + 1)?;

    Ok(Ltx25Output {
        mp4_bytes,
        width: out_w,
        height: out_h,
        num_frames: total_frames as u32,
        fps,
        has_audio,
        audio_sample_rate: out_sr,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes,
        effective_prompt: encoded_prompt,
    })
}

/// Execute `ltx-2.5/generate` with a `pickup` continuation (`{ take, out_frame }`) using
/// [`ltx_2_5::edits::plan_pickup`], [`ltx_2_5::TemporalRegionMask::retake`], and
/// [`ltx_2_5::run_canvas_av`], returning the newly generated continuation frames from `out_frame`.
#[allow(clippy::too_many_arguments)]
fn execute_ltx25_pickup<W: Write + Send + ?Sized>(
    request_id: &str,
    req: &Ltx25Request,
    pickup: &Ltx25PickupRequest,
    new_frames: u32,
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    text_tensor: &Tensor,
    text_mask: &[bool],
    encoded_prompt: String,
    attn_policy: AttentionPolicy,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    if req.last_frame.is_some() {
        return Err(Error::Config(
            "LTX-2.5 `pickup` continuation does not support `last_frame` conditioning; \
             remove `last_frame` or run standard `generate` without `pickup`"
                .into(),
        ));
    }
    let take_path = pickup.take.staged_path()?;
    let probe = probe_mp4(take_path)
        .map_err(|e| Error::Media(format!("failed to probe LTX-2.5 pickup take: {e}")))?;
    let probe_fps = probe.fps();
    let fps = if probe_fps.is_finite() && probe_fps > 0.0 {
        probe_fps
    } else {
        req.fps
    };
    let decoded = Mp4Reader::read_video_frames_rgb8(take_path, 0, Some(pickup.out_frame as usize))
        .map_err(|e| {
            Error::Media(format!(
                "failed to decode LTX-2.5 pickup take {}: {e}",
                take_path.display()
            ))
        })?;
    let done = (pickup.out_frame as usize).min(decoded.frame_count);
    if done == 0 {
        return Err(Error::Config(
            "LTX-2.5 pickup take decoded 0 frames before `out_frame`".into(),
        ));
    }
    let piece = plan_pickup(done, new_frames as usize)
        .map_err(|e| Error::Config(format!("LTX-2.5 pickup planning failed: {e}")))?;
    let carry = piece.before();

    let canvas_w = align_ltx25_canvas_side(decoded.width);
    let canvas_h = align_ltx25_canvas_side(decoded.height);
    let src_frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
    let dst_frame_bytes = (canvas_w as usize) * (canvas_h as usize) * 3;

    let mut piece_rgb = Vec::with_capacity(piece.frames * dst_frame_bytes);
    let mut last_carried_aligned: Option<Vec<u8>> = None;
    for offset in 0..piece.frames {
        let abs_idx = piece.first + offset;
        if abs_idx < done {
            let src = &decoded.data[abs_idx * src_frame_bytes..(abs_idx + 1) * src_frame_bytes];
            let frame = if decoded.width == canvas_w && decoded.height == canvas_h {
                src.to_vec()
            } else {
                strassen_media::fit::cover(src, decoded.width, decoded.height, canvas_w, canvas_h)
                    .map_err(|e| Error::Media(format!("LTX-2.5 pickup frame cover-crop failed: {e}")))?
            };
            piece_rgb.extend_from_slice(&frame);
            if abs_idx + 1 == done {
                last_carried_aligned = Some(frame);
            }
        } else if let Some(ref pad) = last_carried_aligned {
            piece_rgb.extend_from_slice(pad);
        }
    }

    let grid = Ltx25LatentGrid::from_pixels(piece.frames as u32, canvas_h, canvas_w, fps)
        .map_err(|e| Error::Config(format!("LTX-2.5 pickup grid invalid: {e}")))?;
    let engine = Arc::clone(pipeline.engine());
    let clean_v_5d = encode_ltx25_canvas_video_latents(
        &engine,
        video_vae,
        &piece_rgb,
        piece.frames,
        canvas_w,
        canvas_h,
    )?;

    let src_audio = decode_ltx25_audio_input(take_path, 0.0, Some(done as f64 / fps)).ok();
    let clean_a_4d = if let Some((ref planar, ch, sr)) = src_audio {
        let win_start_s = piece.first as f64 / fps;
        let win_dur_s = piece.frames as f64 / fps;
        let slice = slice_planar_audio_window(planar, ch, sr, win_start_s, win_dur_s);
        Some(encode_ltx25_canvas_audio_latents(
            &engine,
            audio_vae,
            &slice,
            ch,
            sr,
            grid.audio_tokens(),
        )?)
    } else {
        None
    };

    let span = piece.span_seconds(fps);
    let mask = TemporalRegionMask::retake(
        pipeline.config(),
        grid,
        Some(span),
        req.decode_audio.then_some(span),
    );
    let sched = Ltx25CanvasScheduler::distilled_canvas(req.seed);
    let total_steps = sched.total_steps().max(1) as u64;
    let mut cbs = IpcStepCallbacks::new(
        request_id,
        "denoising",
        0,
        Some(total_steps),
        Arc::clone(&cancel_flag),
        writer,
    );
    let canvas_res = run_canvas_av(
        connectors,
        pipeline,
        video_vae,
        audio_vae,
        text_tensor,
        text_mask,
        &clean_v_5d,
        clean_a_4d.as_deref(),
        &mask,
        &sched,
        QuantPolicy::auto(),
        attn_policy,
        64 * 1024 * 1024,
        &mut cbs,
    );
    if let Some(io_err) = cbs.take_io_error() {
        return Err(Error::Io(io_err));
    }
    let out_sr = vocoder.config().output_sampling_rate;
    let canvas_out = match canvas_res.map_err(ltx25_err_to_strassen) {
        Ok(out) => {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(Ltx25Output {
                    mp4_bytes: Vec::new(),
                    width: canvas_w,
                    height: canvas_h,
                    num_frames: piece.frames.saturating_sub(carry) as u32,
                    fps,
                    has_audio: false,
                    audio_sample_rate: out_sr,
                    seed: req.seed,
                    cancelled: true,
                    peak_vram_bytes: 0,
                    effective_prompt: encoded_prompt,
                });
            }
            out
        }
        Err(Error::Cancelled) => {
            return Ok(Ltx25Output {
                mp4_bytes: Vec::new(),
                width: canvas_w,
                height: canvas_h,
                num_frames: piece.frames.saturating_sub(carry) as u32,
                fps,
                has_audio: false,
                audio_sample_rate: out_sr,
                seed: req.seed,
                cancelled: true,
                peak_vram_bytes: 0,
                effective_prompt: encoded_prompt,
            });
        }
        Err(err) => return Err(err),
    };
    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);

    let _ = crate::server::send_stage_frame_with_phase(
        writer,
        request_id,
        "decoding",
        executor_api::StagePhase::PeakDecode,
    );
    let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
    let v_shape = [
        1,
        pipeline.config().in_channels as usize,
        grid.latent_frames,
        grid.latent_height,
        grid.latent_width,
    ];
    let (dec_shape, dec_f32) = video_vae
        .decode_denormalized_host_f32_adaptive(
            &dec_ctx,
            &canvas_out.video_latents_5d,
            v_shape,
            DType::Bf16,
            None,
        )
        .map_err(|e| Error::Config(format!("LTX-2.5 pickup video decode failed: {e}")))?;
    let (dec_frames, dec_w, dec_h, dec_rgb) =
        decoded_video_f32_to_rgb8_frames(&dec_f32, dec_shape)?;
    let drop_frames = carry.min((dec_frames as usize).saturating_sub(1));
    let out_frames = (dec_frames as usize) - drop_frames;
    let out_fb = (dec_w as usize) * (dec_h as usize) * 3;
    let cont_rgb = &dec_rgb[drop_frames * out_fb..];

    let planar_audio_buf: Option<(Vec<f32>, [usize; 3], u32)> = if req.decode_audio {
        let ([made_l, made_r], made_sr) = decode_ltx25_canvas_audio_stereo(
            &engine,
            audio_vae,
            vocoder,
            &canvas_out.audio_latents_4d,
            grid.audio_tokens(),
        )?;
        let skip = ((drop_frames as f64 / fps) * f64::from(made_sr)).round() as usize;
        let len = made_l.len().min(made_r.len());
        let start = skip.min(len);
        let n = len - start;
        let mut flat = Vec::with_capacity(2 * n);
        flat.extend_from_slice(&made_l[start..len]);
        flat.extend_from_slice(&made_r[start..len]);
        Some((flat, [1, 2, n], made_sr))
    } else {
        None
    };
    let audio_tuple = planar_audio_buf
        .as_ref()
        .map(|(w, s, sr)| (w.as_slice(), *s, *sr));
    let has_audio = audio_tuple.is_some();

    let mux_t0 = Instant::now();
    let mp4_bytes = mux_ltx25_mp4(
        work_dir,
        dec_w,
        dec_h,
        fps.round() as u32,
        out_frames as u32,
        cont_rgb,
        audio_tuple,
    )?;
    let mux_ms = mux_t0.elapsed().as_secs_f64() * 1000.0;
    send_progress_frame(writer, request_id, "muxing", 1, 1, mux_ms, total_steps + 1)?;

    Ok(Ltx25Output {
        mp4_bytes,
        width: dec_w,
        height: dec_h,
        num_frames: out_frames as u32,
        fps,
        has_audio,
        audio_sample_rate: out_sr,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes,
        effective_prompt: encoded_prompt,
    })
}

/// Build the exact [`WarmRunnerKey`] for LTX-2.5 (`Ltx25Pipeline` + connectors + latent upsampler
/// + video VAE + audio VAE + vocoder).
///
/// Caller PEFT / IC-LoRA adapters are intentionally excluded from `WarmRunnerKey` and tracked in
/// `WarmLtx25Runner::active_adapters` so LoRAs hot-swap in milliseconds without reloading the 22B
/// base transformer or VAEs.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_ltx25_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    connectors_sha256: &str,
    connectors_comp: &str,
    upsampler_sha256: &str,
    upsampler_comp: &str,
    video_vae_sha256: &str,
    video_vae_comp: &str,
    audio_vae_sha256: &str,
    audio_vae_comp: &str,
    vocoder_sha256: &str,
    vocoder_comp: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Ltx25,
        device,
        primary_sha256,
        video_vae_sha256,
        quant_policy,
    )
    .with_companion("connectors", format!("{connectors_sha256}:{connectors_comp}"))
    .with_companion("latent_upsampler", format!("{upsampler_sha256}:{upsampler_comp}"))
    .with_companion("video_vae_comp", video_vae_comp)
    .with_companion("audio_vae", format!("{audio_vae_sha256}:{audio_vae_comp}"))
    .with_companion("vocoder", format!("{vocoder_sha256}:{vocoder_comp}"))
}

/// Resident GPU runner for `ModelFamily::Ltx25` cached across warm invokes.
pub struct WarmLtx25Runner {
    #[cfg(feature = "cuda")]
    connectors: Ltx25TextConnectors,
    #[cfg(feature = "cuda")]
    pipeline: Ltx25Pipeline,
    #[cfg(feature = "cuda")]
    upsampler: LTX2LatentUpsamplerModel,
    #[cfg(feature = "cuda")]
    video_vae: AutoencoderKLLTX2Video,
    #[cfg(feature = "cuda")]
    audio_vae: AutoencoderKLLTX2Audio,
    #[cfg(feature = "cuda")]
    vocoder: LTX2VocoderWithBWE,
    #[cfg(feature = "cuda")]
    active_adapters: Vec<WarmAdapterKey>,
    #[cfg(feature = "cuda")]
    active_ic_meta: Ltx25IcLoraMetadata,
    #[cfg(feature = "cuda")]
    active_non_ic_loras: Arc<LoraSet>,
}

impl Runner for WarmLtx25Runner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        #[cfg(feature = "cuda")]
        {
            vec![Arc::clone(self.pipeline.engine())]
        }
        #[cfg(not(feature = "cuda"))]
        {
            Vec::new()
        }
    }

    fn supports_host_ram_demotion(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.engine().use_vmm_streaming()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn set_loras(&mut self, set: Option<Arc<LoraSet>>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.set_loras(set.unwrap_or_else(LoraSet::empty_arc));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.deactivate_plan();
            self.pipeline.engine().release_ephemeral_buffers();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

#[cfg(feature = "cuda")]
fn build_ltx25_follower_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Ltx25,
        device,
        primary_sha256,
        "dit-only",
        quant_policy,
    )
}

#[cfg(feature = "cuda")]
struct FollowerCancelCallbacks {
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<strassen::yield_gate::StepYieldGate>>,
}

#[cfg(feature = "cuda")]
impl RunCallbacks for FollowerCancelCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<strassen::yield_gate::StepYieldGate>> {
        self.yield_gate.clone()
    }
}

/// Returns `true` when an LTX-2.5 follower error is recoverable (`Cancelled` / transient OOM) and
/// NOT a sticky CUDA/NCCL device fault, so its warm DiT runner stays cached (`cr-396` UL-7).
#[cfg(feature = "cuda")]
fn is_recoverable_ltx25_follower_error(err: &Ltx25Error) -> bool {
    match err {
        Ltx25Error::Dit(e) => {
            !crate::warm_cache::is_sticky_device_fault_error(e)
                && matches!(e, Error::Cancelled | Error::OutOfMemory(_))
        }
        _ => false,
    }
}

fn ltx25_err_to_strassen(err: Ltx25Error) -> Error {
    match err {
        Ltx25Error::Dit(e) => e,
        Ltx25Error::Config(m) => Error::Config(m),
        Ltx25Error::Io(e) => Error::Io(e),
        other => Error::Kernel(other.to_string()),
    }
}

/// Multi-rank Ulysses Sequence Parallelism driver for [`Ltx25Pipeline`].
///
/// Connectors, upsampler, Video VAE, Audio VAE, and BigVGAN vocoder stay resident on rank 0
/// only; follower ranks `1..P-1` cache strictly DiT-only [`Ltx25Pipeline`] instances in
/// [`UlyssesRuntime::follower_warm_cache`] and mirror rank 0's active [`LoraSet`] on every stage
/// (Stage 1 user LoRAs, Stage 2 non-IC LoRAs, and DFR detailing IC-LoRA).
#[cfg(feature = "cuda")]
struct UlyssesLtx25Driver {
    target_devices: Vec<i32>,
    ulysses_runtime: Arc<UlyssesRuntime>,
    primary_checkpoint: Arc<Checkpoint>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: PathBuf,
    quant_policy: QuantPolicy,
}

#[cfg(feature = "cuda")]
impl UlyssesLtx25Driver {
    fn acquire_follower_pipeline(
        &self,
        device: i32,
        active_loras: &Arc<LoraSet>,
    ) -> Result<(
        Arc<crate::warm_cache::WarmRunnerCache<FollowerDitRunner>>,
        WarmRunnerKey,
        Box<Ltx25Pipeline>,
    )> {
        let f_cache = self
            .ulysses_runtime
            .follower_warm_cache(device, ModelFamily::Ltx25);
        let f_key = build_ltx25_follower_warm_key(
            device,
            self.vram_budget_bytes,
            &self.primary_checkpoint.id().sha256,
            self.quant_policy.clone(),
        );
        let (cached, evicted_dev) = f_cache.take_matching_or_evict(&f_key);
        if let Some(ev_dev) = evicted_dev {
            let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
        }
        let mut pipeline = match cached {
            Some(FollowerDitRunner::Ltx25 { pipeline }) => pipeline,
            _ => {
                let engine = Engine::cuda(
                    EngineConfig::new()
                        .with_device(device)
                        .with_sidecar_path(&self.sidecar_path)
                        .with_optional_vram_budget_bytes(self.vram_cap_bytes),
                )?;
                let dit_comp = self
                    .primary_checkpoint
                    .component("transformer")
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let dit_cfg = Ltx25Config::from_component(dit_comp)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let dit_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&self.primary_checkpoint),
                    "transformer",
                    self.quant_policy.clone(),
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                let dit_weights = Ltx25Weights::load(&dit_cfg, &dit_loader)?;
                Box::new(Ltx25Pipeline::new(Arc::clone(&engine), dit_weights, false))
            }
        };
        pipeline.set_loras(Arc::clone(active_loras));
        Ok((f_cache, f_key, pipeline))
    }
}

#[cfg(feature = "cuda")]
impl Ltx25MultiRankDriver for UlyssesLtx25Driver {
    fn denoise_masked(
        &self,
        rank0: &mut Ltx25Pipeline,
        mask: &TemporalRegionMask,
        clean_video_f32: &[f32],
        clean_audio_f32: &[f32],
        initial_video_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> ltx_2_5::Result<MaskedDenoiseOutput> {
        let cancel_flag = cb.cancel_token();
        let yield_gate_f = cb.yield_gate();
        let active_loras = Arc::clone(rank0.loras());
        let mask_f = Arc::new(mask.clone());
        let clean_v_f = Arc::new(clean_video_f32.to_vec());
        let clean_a_f = Arc::new(clean_audio_f32.to_vec());
        let init_v_f = Arc::new(initial_video_f32.to_vec());
        let init_a_f = Arc::new(initial_audio_f32.to_vec());
        let text_v_f = Arc::new(text_video_f32.to_vec());
        let text_a_f = Arc::new(text_audio_f32.to_vec());
        let sigmas_f = Arc::new(sigmas.to_vec());
        let ulysses_for_f = Arc::clone(&self.ulysses_runtime);
        let primary_for_f = Arc::clone(&self.primary_checkpoint);
        let sidecar_for_f = self.sidecar_path.clone();
        let vram_budget = self.vram_budget_bytes;
        let vram_cap = self.vram_cap_bytes;
        let driver_qp = self.quant_policy.clone();
        let call_qp = quant_policy.clone();
        let call_ap = attn_policy.clone();
        let cancel_for_f = Arc::clone(&cancel_flag);
        let target_devices_f = self.target_devices.clone();

        self.ulysses_runtime
            .run_rank0_and_followers_with_yield_gate(
                &self.target_devices,
                cancel_flag,
                yield_gate_f.clone(),
                move |_dev0, pg0| {
                    rank0.engine().make_current()?;
                    rank0.set_dist(Some(pg0));
                    let res = rank0.denoise_masked_rank(
                        mask,
                        clean_video_f32,
                        clean_audio_f32,
                        initial_video_f32,
                        initial_audio_f32,
                        text_video_f32,
                        text_audio_f32,
                        text_tokens,
                        sigmas,
                        eta,
                        seed,
                        step_offset,
                        quant_policy,
                        attn_policy,
                        cb,
                    );
                    rank0.set_dist(None);
                    res.map_err(ltx25_err_to_strassen)
                },
                move |_rank, f_dev, f_pg| {
                    let helper = UlyssesLtx25Driver {
                        target_devices: target_devices_f.clone(),
                        ulysses_runtime: Arc::clone(&ulysses_for_f),
                        primary_checkpoint: Arc::clone(&primary_for_f),
                        vram_budget_bytes: vram_budget,
                        vram_cap_bytes: vram_cap,
                        sidecar_path: sidecar_for_f.clone(),
                        quant_policy: driver_qp.clone(),
                    };
                    let (f_cache, f_key, mut pipeline) =
                        helper.acquire_follower_pipeline(f_dev, &active_loras)?;
                    pipeline.engine().make_current()?;
                    pipeline.set_dist(Some(f_pg));
                    let mut f_cb = FollowerCancelCallbacks {
                        cancel: Arc::clone(&cancel_for_f),
                        yield_gate: yield_gate_f.clone(),
                    };
                    let res = pipeline.denoise_masked_rank(
                        &mask_f,
                        &clean_v_f,
                        &clean_a_f,
                        &init_v_f,
                        &init_a_f,
                        &text_v_f,
                        &text_a_f,
                        text_tokens,
                        &sigmas_f,
                        eta,
                        seed,
                        step_offset,
                        call_qp.clone(),
                        call_ap.clone(),
                        &mut f_cb,
                    );
                    pipeline.set_dist(None);
                    pipeline.deactivate_plan();
                    pipeline.engine().release_ephemeral_buffers();
                    let keep_cached = match &res {
                        Ok(_) => true,
                        Err(e) => is_recoverable_ltx25_follower_error(e),
                    };
                    if keep_cached {
                        f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                    }
                    res.map(|_| ()).map_err(ltx25_err_to_strassen)
                },
            )
            .map_err(Ltx25Error::Dit)
    }

    fn denoise_conditioned(
        &self,
        rank0: &mut Ltx25Pipeline,
        video_state: &Ltx25ExtendedVideoState,
        audio_token_mask: &[f32],
        clean_audio_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> ltx_2_5::Result<ConditionedDenoiseOutput> {
        let cancel_flag = cb.cancel_token();
        let yield_gate_f = cb.yield_gate();
        let active_loras = Arc::clone(rank0.loras());
        let video_state_f = Arc::new(video_state.clone());
        let audio_mask_f = Arc::new(audio_token_mask.to_vec());
        let clean_a_f = Arc::new(clean_audio_f32.to_vec());
        let init_a_f = Arc::new(initial_audio_f32.to_vec());
        let text_v_f = Arc::new(text_video_f32.to_vec());
        let text_a_f = Arc::new(text_audio_f32.to_vec());
        let sigmas_f = Arc::new(sigmas.to_vec());
        let ulysses_for_f = Arc::clone(&self.ulysses_runtime);
        let primary_for_f = Arc::clone(&self.primary_checkpoint);
        let sidecar_for_f = self.sidecar_path.clone();
        let vram_budget = self.vram_budget_bytes;
        let vram_cap = self.vram_cap_bytes;
        let driver_qp = self.quant_policy.clone();
        let call_qp = quant_policy.clone();
        let call_ap = attn_policy.clone();
        let cancel_for_f = Arc::clone(&cancel_flag);
        let target_devices_f = self.target_devices.clone();

        self.ulysses_runtime
            .run_rank0_and_followers_with_yield_gate(
                &self.target_devices,
                cancel_flag,
                yield_gate_f.clone(),
                move |_dev0, pg0| {
                    rank0.engine().make_current()?;
                    rank0.set_dist(Some(pg0));
                    let res = rank0.denoise_conditioned_rank(
                        video_state,
                        audio_token_mask,
                        clean_audio_f32,
                        initial_audio_f32,
                        text_video_f32,
                        text_audio_f32,
                        text_tokens,
                        sigmas,
                        eta,
                        seed,
                        step_offset,
                        ancestral_seed_offset,
                        quant_policy,
                        attn_policy,
                        cb,
                    );
                    rank0.set_dist(None);
                    res.map_err(ltx25_err_to_strassen)
                },
                move |_rank, f_dev, f_pg| {
                    let helper = UlyssesLtx25Driver {
                        target_devices: target_devices_f.clone(),
                        ulysses_runtime: Arc::clone(&ulysses_for_f),
                        primary_checkpoint: Arc::clone(&primary_for_f),
                        vram_budget_bytes: vram_budget,
                        vram_cap_bytes: vram_cap,
                        sidecar_path: sidecar_for_f.clone(),
                        quant_policy: driver_qp.clone(),
                    };
                    let (f_cache, f_key, mut pipeline) =
                        helper.acquire_follower_pipeline(f_dev, &active_loras)?;
                    pipeline.engine().make_current()?;
                    pipeline.set_dist(Some(f_pg));
                    let mut f_cb = FollowerCancelCallbacks {
                        cancel: Arc::clone(&cancel_for_f),
                        yield_gate: yield_gate_f.clone(),
                    };
                    let res = pipeline.denoise_conditioned_rank(
                        &video_state_f,
                        &audio_mask_f,
                        &clean_a_f,
                        &init_a_f,
                        &text_v_f,
                        &text_a_f,
                        text_tokens,
                        &sigmas_f,
                        eta,
                        seed,
                        step_offset,
                        ancestral_seed_offset,
                        call_qp.clone(),
                        call_ap.clone(),
                        &mut f_cb,
                    );
                    pipeline.set_dist(None);
                    pipeline.deactivate_plan();
                    pipeline.engine().release_ephemeral_buffers();
                    let keep_cached = match &res {
                        Ok(_) => true,
                        Err(e) => is_recoverable_ltx25_follower_error(e),
                    };
                    if keep_cached {
                        f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                    }
                    res.map(|_| ()).map_err(ltx25_err_to_strassen)
                },
            )
            .map_err(Ltx25Error::Dit)
    }
}

/// Strict serde wire schema for `ltx25` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Ltx25WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    first_frame: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    init_image: Option<Value>,
    #[serde(default)]
    last_frame: Option<Value>,
    #[serde(default)]
    end_frame: Option<Value>,
    #[serde(default)]
    keyframes: Option<Value>,
    #[serde(default)]
    duration_s: Option<Value>,
    #[serde(default)]
    duration: Option<Value>,
    #[serde(default)]
    num_frames: Option<Value>,
    #[serde(default)]
    fps: Option<Value>,
    #[serde(default)]
    resolution: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    audio: Option<Value>,
    #[serde(default)]
    audio_input: Option<Value>,
    #[serde(default)]
    audio_start_time: Option<Value>,
    #[serde(default)]
    audio_max_duration: Option<Value>,
    #[serde(default)]
    refine_audio: Option<Value>,
    #[serde(default)]
    video_input: Option<Value>,
    #[serde(default)]
    reference_video: Option<Value>,
    #[serde(default)]
    control_video: Option<Value>,
    #[serde(default)]
    video_conditioning: Option<Value>,
    #[serde(default)]
    video_conditioning_strength: Option<Value>,
    #[serde(default)]
    conditioning_attention_strength: Option<Value>,
    #[serde(default)]
    reference_downscale_factor: Option<Value>,
    #[serde(default)]
    reference_temporal_scale_factor: Option<Value>,
    #[serde(default)]
    stage_2_ic_lora: Option<Value>,
    #[serde(default)]
    dfr: Option<Value>,
    #[serde(default)]
    spatial_upscalings: Option<Value>,
    #[serde(default)]
    pickup: Option<Value>,
    #[serde(default)]
    video: Option<Value>,
    #[serde(default)]
    start_s: Option<Value>,
    #[serde(default)]
    end_s: Option<Value>,
    #[serde(default)]
    redo: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

impl<'de> Deserialize<'de> for Ltx25Request {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(
            &normalized,
            &["profile", "attention_backend", "attention_kernel"],
        );
        let _wire: Ltx25WireRequest =
            serde_json::from_value(sanitized.clone()).map_err(serde::de::Error::custom)?;
        Self::from_payload(&sanitized, "generate", &StagedInputs::empty())
            .map_err(serde::de::Error::custom)
    }
}

/// `ModelApp` implementation for `ltx25` (`cr-362`).
pub struct Ltx25App;

const LTX25_GENERATE_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "first_frame",
    "image",
    "init_image",
    "last_frame",
    "end_frame",
    "keyframes",
    "duration_s",
    "duration",
    "num_frames",
    "fps",
    "resolution",
    "aspect_ratio",
    "width",
    "height",
    "seed",
    "audio",
    "audio_input",
    "audio_start_time",
    "audio_max_duration",
    "refine_audio",
    "video_input",
    "reference_video",
    "control_video",
    "video_conditioning",
    "video_conditioning_strength",
    "conditioning_attention_strength",
    "reference_downscale_factor",
    "reference_temporal_scale_factor",
    "stage_2_ic_lora",
    "dfr",
    "spatial_upscalings",
    "pickup",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const LTX25_RETAKE_FIELDS: &[&str] = &[
    "video",
    "start_s",
    "end_s",
    "prompt",
    "instructions",
    "negative_prompt",
    "redo",
    "seed",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const LTX25_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: LTX25_GENERATE_FIELDS,
    },
    EntrypointSchema {
        name: "retake",
        aliases: &[],
        fields: LTX25_RETAKE_FIELDS,
    },
];

impl ModelApp for Ltx25App {
    const FAMILY: &'static str = "ltx25";
    type Request = Ltx25Request;
    type Runner = WarmLtx25Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: LTX25_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1, 2, 4, 7, 8],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        _meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let normalized = if payload.is_null() {
            json!({})
        } else {
            payload.clone()
        };
        let _wire: Ltx25WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid ltx25 request: {e}"))?;
        let req = Ltx25Request::from_payload(&normalized, entrypoint, staged)?;
        Ok((req, Vec::new(), None))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        let ref_count = u32::from(req.first_frame.is_some())
            + u32::from(req.last_frame.is_some())
            + (req.keyframes.len() as u32)
            + u32::from(req.video_input.is_some());
        Some(
            DenoiseGeometry::video(req.width, req.height, req.num_frames)
                .with_reference_tokens(ref_count),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features
    }

    fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let checkpoints = resolve_ltx25_checkpoints_from_binding(bind);
        match resolve_ltx25_required_companions(&checkpoints) {
            Ok(comps) => build_ltx25_warm_key(
                ctx.device,
                ctx.vram_budget_bytes,
                &checkpoints.primary.id().sha256,
                &comps.connectors.0.id().sha256,
                &comps.connectors.1,
                &comps.upsampler.0.id().sha256,
                &comps.upsampler.1,
                &comps.video_vae.0.id().sha256,
                &comps.video_vae.1,
                &comps.audio_vae.0.id().sha256,
                &comps.audio_vae.1,
                &comps.vocoder.0.id().sha256,
                &comps.vocoder.1,
                QuantPolicy::auto(),
            ),
            Err(_) => build_ltx25_warm_key(
                ctx.device,
                ctx.vram_budget_bytes,
                &checkpoints.primary.id().sha256,
                &checkpoints.primary.id().sha256,
                "missing",
                &checkpoints.primary.id().sha256,
                "missing",
                &checkpoints.primary.id().sha256,
                "missing",
                &checkpoints.primary.id().sha256,
                "missing",
                &checkpoints.primary.id().sha256,
                "missing",
                QuantPolicy::auto(),
            ),
        }
    }

    fn load(bind: &AppBinding<'_>, _key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let checkpoints = resolve_ltx25_checkpoints_from_binding(bind);
            // Fail fast on ALL 5 required companions BEFORE allocating 22B DiT GPU VRAM.
            let ResolvedLtx25Companions {
                connectors: (conn_ck, conn_name),
                upsampler: (up_ck, up_name),
                video_vae: (vvae_ck, vvae_name),
                audio_vae: (avae_ck, avae_name),
                vocoder: (voc_ck, voc_name),
            } = resolve_ltx25_required_companions(&checkpoints)?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let quant_policy = QuantPolicy::auto();

            let dit_comp = checkpoints
                .primary
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg =
                Ltx25Config::from_component(dit_comp).map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&checkpoints.primary),
                "transformer",
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let dit_weights = Ltx25Weights::load(&dit_cfg, &dit_loader)?;
            let pipeline = Ltx25Pipeline::new(Arc::clone(&engine), dit_weights, true);

            let conn_cfg = Ltx25ConnectorsConfig::from_component(
                conn_ck
                    .component(&conn_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let conn_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                conn_ck,
                &conn_name,
                quant_policy,
            )?;
            let connectors = Ltx25TextConnectors::load(conn_cfg, &conn_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let up_cfg = Ltx25LatentUpsamplerConfig::from_component(
                up_ck
                    .component(&up_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let up_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                up_ck,
                &up_name,
                QuantPolicy::force_bf16(),
            )?;
            let upsampler = LTX2LatentUpsamplerModel::load(up_cfg, &up_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let vvae_cfg = Ltx25VideoVaeConfig::from_component(
                vvae_ck
                    .component(&vvae_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let vvae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vvae_ck,
                &vvae_name,
                QuantPolicy::force_bf16(),
            )?;
            let video_vae = AutoencoderKLLTX2Video::load(vvae_cfg, &vvae_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let avae_cfg = Ltx25AudioVaeConfig::from_component(
                avae_ck
                    .component(&avae_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let avae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                avae_ck,
                &avae_name,
                QuantPolicy::force_bf16(),
            )?;
            let audio_vae = AutoencoderKLLTX2Audio::load(avae_cfg, &avae_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            let voc_cfg = Ltx25VocoderWithBweConfig::from_component(
                voc_ck
                    .component(&voc_name)
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let voc_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                voc_ck,
                &voc_name,
                QuantPolicy::force_bf16(),
            )?;
            let vocoder = LTX2VocoderWithBWE::load(voc_cfg, &voc_loader)
                .map_err(|e| Error::Config(e.to_string()))?;

            Ok(WarmLtx25Runner {
                connectors,
                pipeline,
                upsampler,
                video_vae,
                audio_vae,
                vocoder,
                active_adapters: Vec::new(),
                active_ic_meta: Ltx25IcLoraMetadata::default(),
                active_non_ic_loras: LoraSet::empty_arc(),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, ctx);
            Err(Error::Unsupported(
                "ltx25 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(feature = "cuda")]
        {
            let bind = ctx.binding();
            let checkpoints = resolve_ltx25_checkpoints_from_binding(bind);
            let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                &bind.primary_checkpoint,
                bind.active_slots().filter(|(k, _)| {
                    !matches!(k.rsplit('.').next().unwrap_or(k), "full" | "model")
                        && !is_ltx25_detailing_slot(k)
                }),
            );
            let requested_adapters = crate::lora_slots::transformer_adapter_keys(&lora_slots);
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let mut combined = LoraSet::empty();
                let mut non_ic = LoraSet::empty();
                let mut ic_meta = Ltx25IcLoraMetadata::default();
                for slot in &lora_slots {
                    let slot_meta = slot
                        .1
                        .component("transformer")
                        .map(read_ic_lora_metadata_from_component)
                        .unwrap_or_default();
                    ic_meta = ic_meta
                        .merge(slot_meta)
                        .map_err(|e| Error::Config(e.to_string()))?;
                    let slot_set = crate::lora_slots::load_transformer_lora_set(
                        "ltx-2.5",
                        std::slice::from_ref(slot),
                    )?;
                    let slot_is_ic = is_ic_lora_adapter(&slot.0, slot_meta);
                    for ad in slot_set.adapters() {
                        combined.push(ad.clone());
                        if !slot_is_ic
                            && !is_ic_lora_adapter(&ad.name, Ltx25IcLoraMetadata::default())
                        {
                            non_ic.push(ad.clone());
                        }
                    }
                }
                runner.pipeline.set_loras(Arc::new(combined));
                runner.active_adapters = requested_adapters;
                runner.active_ic_meta = ic_meta;
                runner.active_non_ic_loras = Arc::new(non_ic);
                tracing::info!(
                    tensorfs_lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "ltx-2.5 hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }

            let (detailing_loras, detailing_ic_meta) = if req.dfr {
                if let Some(ref det_ck) = checkpoints.detailing_lora {
                    let extra = crate::lora_slots::load_transformer_lora_set(
                        "ltx-2.5-dfr",
                        &[(
                            "detailing_lora".to_owned(),
                            Arc::clone(det_ck),
                            DFR_DETAILING_LORA_STRENGTH,
                        )],
                    )?;
                    let meta = det_ck
                        .component("transformer")
                        .map(read_ic_lora_metadata_from_component)
                        .unwrap_or_default();
                    (Some(compose_lora_sets(runner.pipeline.loras(), &extra)), meta)
                } else {
                    tracing::warn!(
                        width = req.width,
                        height = req.height,
                        spatial_upscalings = req.spatial_upscalings,
                        "LTX-2.5 DFR requested without a detailing IC-LoRA bound; refusing silent unadapted run"
                    );
                    return Err(Error::Config(
                        "LTX-2.5 DFR (`dfr: true` / `resolution: \"4k\"`) requires the detailing IC-LoRA \
                         (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`); bind a \
                         `detailing_lora`/`dfr_lora`/`pixel_spatial_upscaler` model slot"
                            .into(),
                    ));
                }
            } else {
                (None, Ltx25IcLoraMetadata::default())
            };

            let policies = ctx.policies().clone();
            let target_devices = ctx.target_devices();
            let effective_devices: Vec<i32> = if target_devices.is_empty() {
                vec![policies.device]
            } else {
                target_devices.to_vec()
            };
            // Resolve `llm_cfg` and allocate `work_dir` BEFORE attaching the multi-rank driver so
            // any early `?` error can never leave a stale driver attached on the warm runner.
            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("ltx25 RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache.map(|cache| {
                cache.register_incoming_engine_scoped(Arc::clone(runner.pipeline.engine()))
            });
            let work_dir = ctx.create_work_dir()?;
            let request_id = ctx.request_id().to_owned();
            let cancel_flag = ctx.cancel_token();

            let _follower_warmup_guard = if effective_devices.len() > 1
                && let Some(ulysses) = ctx.ulysses_runtime()
            {
                tracing::info!(
                    target_devices = ?effective_devices,
                    world_size = effective_devices.len(),
                    "ltx-2.5 attaching multi-GPU Ulysses Sequence Parallelism driver"
                );
                let driver = Arc::new(UlyssesLtx25Driver {
                    target_devices: effective_devices.clone(),
                    ulysses_runtime: Arc::clone(&ulysses),
                    primary_checkpoint: Arc::clone(&checkpoints.primary),
                    vram_budget_bytes: policies.vram_budget_bytes,
                    vram_cap_bytes: policies.vram_cap_bytes,
                    sidecar_path: policies.sidecar_path.clone(),
                    quant_policy: QuantPolicy::auto(),
                });
                // Overlap follower DiT weight warmup with rank-0 text encoding (`cr-396` UL-7).
                // Kept in an RAII `FollowerWarmupGuard` so early errors/cancellations cancel and
                // join every follower warmup task before `on_invoke` exits.
                let warm_driver = Arc::clone(&driver);
                let warm_loras = Arc::clone(runner.pipeline.loras());
                let warm_cancel = Arc::clone(&cancel_flag);
                let warmup_guard =
                    ulysses.kickoff_follower_warmup(&effective_devices, move |dev, warmup_abort| {
                        if warm_cancel.load(Ordering::Acquire)
                            || warmup_abort.load(Ordering::Acquire)
                        {
                            return;
                        }
                        if let Ok((f_cache, f_key, pipeline)) =
                            warm_driver.acquire_follower_pipeline(dev, &warm_loras)
                        {
                            f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                        }
                    });
                runner.pipeline.set_multi_rank_driver(Some(driver));
                Some(warmup_guard)
            } else {
                runner.pipeline.set_multi_rank_driver(None);
                runner.pipeline.set_dist(None);
                None
            };

            let res = execute_ltx25_with_components_extended(
                &request_id,
                &req,
                &mut runner.connectors,
                &mut runner.pipeline,
                &runner.upsampler,
                &runner.video_vae,
                &runner.audio_vae,
                &runner.vocoder,
                runner.active_ic_meta,
                Some(Arc::clone(&runner.active_non_ic_loras)),
                detailing_loras,
                detailing_ic_meta,
                &llm_cfg,
                llm_cache,
                work_dir.path(),
                cancel_flag,
                ctx.writer_mut(),
            );
            runner.pipeline.set_multi_rank_driver(None);
            runner.pipeline.set_dist(None);
            let out = res?;

            if out.cancelled {
                return Ok(AppOutputs::Cancelled {
                    peak_vram_bytes: out.peak_vram_bytes,
                });
            }

            let mut video_fields = BTreeMap::new();
            video_fields.insert("num_frames".into(), json!(out.num_frames));
            video_fields.insert("fps".into(), json!(out.fps));
            video_fields.insert("has_audio".into(), json!(out.has_audio));
            video_fields.insert("audio_sample_rate".into(), json!(out.audio_sample_rate));
            video_fields.insert("seed".into(), json!(out.seed));

            let mut extra_doc_fields = BTreeMap::new();
            extra_doc_fields.insert("width".into(), json!(out.width));
            extra_doc_fields.insert("height".into(), json!(out.height));
            extra_doc_fields.insert("num_frames".into(), json!(out.num_frames));
            extra_doc_fields.insert("fps".into(), json!(out.fps));
            extra_doc_fields.insert("has_audio".into(), json!(out.has_audio));
            extra_doc_fields.insert("seed".into(), json!(out.seed));
            extra_doc_fields.insert("prompt".into(), json!(out.effective_prompt));

            Ok(AppOutputs::Video {
                bytes: out.mp4_bytes,
                media_type: "video/mp4",
                width: out.width,
                height: out.height,
                model_override: None,
                video_fields,
                sidecars: Vec::new(),
                extra_doc_fields,
                peak_vram_bytes: out.peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "ltx25 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ltx25_request_validation_and_cozy_llama_gemma_conditioning() {
        let req = Ltx25Request::from_payload(
            &json!({
                "prompt": "ocean waves crashing under moonlight",
                "aspect_ratio": "16:9",
                "resolution": "720p",
                "duration": 5.0,
                "seed": 77
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(req.width % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!(req.height % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!((req.num_frames - 1) % 8, 0);
        assert_eq!(req.seed, 77);
        assert!(req.decode_audio);

        // Unaligned positive dimensions snap to `LTX25_TWO_STAGE_SPATIAL_ALIGN` with a warning (`cr-366`),
        // while non-positive dimensions are still rejected loudly.
        let snapped = Ltx25Request::from_payload(
            &json!({"width": 100, "height": 100}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(snapped.width % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!(snapped.height % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert!(
            !snapped.warnings.is_empty(),
            "snapping unaligned explicit dimensions must emit a warning"
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"width": 0, "height": 100}),
                "generate",
                &StagedInputs::empty()
            )
            .is_err()
        );

        // LTX-2.5 is CFG-free distilled: non-empty `negative_prompt` must fail loudly instead of
        // silently being ignored, while empty/null `negative_prompt` is accepted cleanly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": "blurry, watermark"}),
                "generate",
                &StagedInputs::empty()
            )
            .is_err()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": ""}),
                "generate",
                &StagedInputs::empty()
            )
            .is_ok()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": null}),
                "generate",
                &StagedInputs::empty()
            )
            .is_ok()
        );

        // Refuses silent fallback when no endpoint / precomputed file is configured.
        assert!(
            prepare_ltx25_conditioning_cached(
                "missing gemma",
                48,
                196,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn ltx25_short_20_token_gemma_left_pads_to_1024_and_passes_connectors() {
        use ltx_2_5::Ltx25ConnectorsConfig;
        use strassen::engine::Engine;
        use strassen::{QuantLane, SmArch};
        use strassen::scheduler::f32_to_bf16_bits;
        use strassen::weights::WeightLoader;

        // Tiny-width connectors with the EXACT canonical 128 learnable registers (matching Pass 4).
        let mut cfg = Ltx25ConnectorsConfig::ltx25();
        cfg.caption_channels = 4;
        cfg.text_proj_in_factor = 2; // text_encoder_dim = 8
        cfg.video_hidden_dim = 8;
        cfg.video_connector_num_attention_heads = 2;
        cfg.video_connector_attention_head_dim = 4;
        cfg.video_connector_num_layers = 1;
        cfg.video_connector_num_learnable_registers = Some(128);
        cfg.audio_hidden_dim = 8;
        cfg.audio_connector_num_attention_heads = 2;
        cfg.audio_connector_attention_head_dim = 4;
        cfg.audio_connector_num_layers = 1;
        cfg.audio_connector_num_learnable_registers = Some(128);
        cfg.mlp_ratio = 2;
        cfg.validate().unwrap();

        let text_dim = cfg.text_encoder_dim();
        let raw_seq = 20usize; // Exact seq_len that failed in Pass 4!
        let mut raw_bf16 = Vec::with_capacity(raw_seq * text_dim * 2);
        for t in 0..raw_seq {
            for d in 0..text_dim {
                let v = ((t + 1) as f32) * 0.05 + (d as f32) * 0.01;
                raw_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let hs = ExtractedHiddenStates {
            hidden_states_bf16: raw_bf16.clone(),
            seq_len: raw_seq,
            hidden_dim: text_dim,
            token_tags: vec![1; raw_seq],
            attention_mask: Some(vec![1; raw_seq]),
            image_pad_mask: None,
            captured_layers: vec!["gemma_interleaved".into()],
        };

        // 1. Canonical 128-register config resolves target_seq_len = 1024 (Diffusers parity).
        let target_len = resolve_ltx25_padded_seq_len(
            hs.seq_len,
            cfg.video_connector_num_learnable_registers,
            cfg.audio_connector_num_learnable_registers,
            LTX25_GEMMA_MAX_TOKENS,
        );
        assert_eq!(target_len, 1024);

        let (padded_bf16, padded_mask, padded_len) =
            left_pad_ltx25_hidden_states(&hs, target_len).unwrap();
        assert_eq!(padded_len, 1024);
        assert_eq!(padded_mask.len(), 1024);
        let pad_len = 1024 - raw_seq;
        assert!(padded_mask[..pad_len].iter().all(|&m| !m));
        assert!(padded_mask[pad_len..].iter().all(|&m| m));
        assert!(padded_bf16[..pad_len * text_dim * 2].iter().all(|&b| b == 0));
        assert_eq!(&padded_bf16[pad_len * text_dim * 2..], raw_bf16.as_slice());

        // 2. Truncation when seq_len > 1024 preserves leading 1024 tokens.
        let long_hs = ExtractedHiddenStates {
            hidden_states_bf16: vec![1u8; 1100 * text_dim * 2],
            seq_len: 1100,
            hidden_dim: text_dim,
            token_tags: vec![1; 1100],
            attention_mask: Some(vec![1; 1100]),
            image_pad_mask: None,
            captured_layers: vec!["gemma_interleaved".into()],
        };
        let (trunc_bf16, trunc_mask, trunc_len) =
            left_pad_ltx25_hidden_states(&long_hs, 1024).unwrap();
        assert_eq!(trunc_len, 1024);
        assert_eq!(trunc_mask.len(), 1024);
        assert_eq!(trunc_bf16.len(), 1024 * text_dim * 2);

        // 3. Forward through BOTH video_connector and audio_connector succeeds without error!
        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let mut connectors = Ltx25TextConnectors::load(cfg, &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
        let text_tensor = ctx
            .from_host_bf16(&padded_bf16, [1, padded_len, text_dim])
            .unwrap();
        let out = connectors
            .forward(&mut ctx, &text_tensor, &padded_mask)
            .expect("20-token Gemma output left-padded to 1024 must pass Ltx25TextConnectors");
        assert_eq!(out.video_embeds.shape(), &[1, 1024, 8]);
        assert_eq!(out.audio_embeds.shape(), &[1, 1024, 8]);
        assert_eq!(out.attention_mask.len(), 1024);
        assert!(out.attention_mask.iter().all(|&m| m));
        let v_vals = ctx.to_host_f32(&out.video_embeds).unwrap();
        let a_vals = ctx.to_host_f32(&out.audio_embeds).unwrap();
        assert!(v_vals.iter().all(|v| v.is_finite()));
        assert!(a_vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ltx25_extended_request_parsing_4k_dfr_a2vid_keyframes_ic_lora_and_wav_decode() {
        let mut staged = StagedInputs::empty();
        staged.insert("last_frame", PathBuf::from("/staged/end.png"));
        staged.insert("keyframes.0.image", PathBuf::from("/staged/mid.png"));
        staged.insert("audio_input", PathBuf::from("/staged/song.wav"));
        staged.insert("video_input", PathBuf::from("/staged/guide.mp4"));

        // 1. 4K UHD automatically enables DFR + spatial_upscalings=2 + 128px alignment.
        let req_4k = Ltx25Request::from_payload(
            &json!({
                "prompt": "cinematic coastal cliff at golden hour",
                "resolution": "4k",
                "last_frame": "last_frame",
                "keyframes": [
                    {"image": "keyframes.0.image", "frame_idx": 60, "strength": 0.85}
                ],
                "audio_input": "audio_input",
                "audio_start_time": 1.5,
                "audio_max_duration": 8.0,
                "video_input": "video_input",
                "video_conditioning_strength": 0.9,
                "conditioning_attention_strength": 0.75,
                "reference_downscale_factor": 2,
                "reference_temporal_scale_factor": 2,
                "stage_2_ic_lora": true,
                // Legacy raw-path fields are ignored (LoRAs come from bound model slots only).
                "loras": [{"path": "/etc/passwd", "strength": 0.7}],
                "detailing_lora": "/etc/passwd",
                "audio_path": "/etc/passwd",
                "video_path": "/etc/passwd",
                "hidden_states_path": "/etc/passwd"
            }),
            "generate",
            &staged,
        )
        .unwrap();
        assert_eq!(req_4k.width, 3840);
        assert_eq!(req_4k.height, 2176);
        assert!(req_4k.dfr);
        assert_eq!(req_4k.spatial_upscalings, 2);
        assert!(req_4k.last_frame.is_some());
        assert_eq!(req_4k.keyframes.len(), 1);
        assert_eq!(req_4k.keyframes[0].frame_idx, 60);
        assert!((req_4k.keyframes[0].strength - 0.85).abs() < 1e-6);
        assert_eq!(
            req_4k.audio_input.as_ref().unwrap().staged_path().unwrap(),
            Path::new("/staged/song.wav")
        );
        assert!((req_4k.audio_start_time - 1.5).abs() < 1e-9);
        assert_eq!(req_4k.audio_max_duration, Some(8.0));
        assert!(!req_4k.refine_audio); // A2Vid defaults refine_audio to false.
        assert!(!req_4k.explicit_frame_count);
        assert_eq!(
            req_4k.video_input.as_ref().unwrap().staged_path().unwrap(),
            Path::new("/staged/guide.mp4")
        );
        assert!((req_4k.video_conditioning_strength - 0.9).abs() < 1e-6);
        assert!((req_4k.conditioning_attention_strength - 0.75).abs() < 1e-6);
        assert_eq!(req_4k.reference_downscale_factor, Some(2));
        assert_eq!(req_4k.reference_temporal_scale_factor, Some(2));
        assert!(req_4k.stage_2_ic_lora);

        // Raw filesystem paths in `audio_input`, `video_input`, or `last_frame` fail with
        // `input_not_staged` during `resolve_inputs` (never opened!).
        let mut raw_audio = Ltx25Request::from_payload(
            &json!({"prompt": "test", "audio_input": "/etc/passwd"}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        let err = raw_audio.resolve_inputs(&StagedInputs::empty()).unwrap_err();
        assert_eq!(err.code(), executor_api::INPUT_NOT_STAGED_CODE);

        let mut raw_video = Ltx25Request::from_payload(
            &json!({"prompt": "test", "video_input": "/etc/passwd"}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        let err = raw_video.resolve_inputs(&StagedInputs::empty()).unwrap_err();
        assert_eq!(err.code(), executor_api::INPUT_NOT_STAGED_CODE);

        // Legacy `audio_path` / `video_path` are no longer accepted.
        let ignored_legacy = Ltx25Request::from_payload(
            &json!({"prompt": "test", "audio_path": "/etc/passwd", "video_path": "/etc/passwd"}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert!(ignored_legacy.audio_input.is_none());
        assert!(ignored_legacy.video_input.is_none());

        // 2. 4K with dfr=false is refused loudly; non-128px width/height snaps to 128px grid with a warning (`cr-366`).
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "test", "resolution": "4k", "dfr": false}),
                "generate",
                &StagedInputs::empty(),
            )
            .is_err()
        );
        let snapped_4k = Ltx25Request::from_payload(
            &json!({"prompt": "test", "resolution": "4k", "width": 1984, "height": 1088}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(snapped_4k.width % 128, 0);
        assert_eq!(snapped_4k.height % 128, 0);
        assert!(!snapped_4k.warnings.is_empty());

        // 3. Pure-Rust WAV decoding with start_time + max_duration slicing.
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("tone.wav");
        let sr = 16_000u32;
        let total_samples = 16_000usize; // 1.0s
        let data_bytes = (total_samples * 2 * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..total_samples {
            let l = ((i % 100) as i16) * 100;
            let r = -l;
            wav.extend_from_slice(&l.to_le_bytes());
            wav.extend_from_slice(&r.to_le_bytes());
        }
        fs::write(&wav_path, &wav).unwrap();
        let (planar, ch, decoded_sr) =
            decode_ltx25_audio_input(&wav_path, 0.25, Some(0.5)).unwrap();
        assert_eq!(ch, 2);
        assert_eq!(decoded_sr, 16_000);
        assert_eq!(planar.len(), 2 * 8_000);

        // 4. IC-LoRA metadata merge preserves non-default scale factors and rejects conflicts.
        let merged = Ltx25IcLoraMetadata {
            reference_downscale_factor: 1,
            reference_temporal_scale_factor: 2,
        }
        .merge(Ltx25IcLoraMetadata {
            reference_downscale_factor: 2,
            reference_temporal_scale_factor: 1,
        })
        .unwrap();
        assert_eq!(merged.reference_downscale_factor, 2);
        assert_eq!(merged.reference_temporal_scale_factor, 2);
        assert!(
            Ltx25IcLoraMetadata {
                reference_downscale_factor: 2,
                reference_temporal_scale_factor: 1,
            }
            .merge(Ltx25IcLoraMetadata {
                reference_downscale_factor: 4,
                reference_temporal_scale_factor: 1,
            })
            .is_err()
        );
        assert!(is_ic_lora_adapter(
            "depth-ic-lora.safetensors",
            Ltx25IcLoraMetadata::default()
        ));
        assert!(!is_ic_lora_adapter(
            "cinematic_style.safetensors",
            Ltx25IcLoraMetadata::default()
        ));
    }

    #[test]
    fn cr357_ltx25_portrait_first_frame_resolves_portrait_9_16_canvas_without_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let portrait_png = dir.path().join("portrait_1080x1920.png");
        let rgb = vec![120u8; 1080 * 1920 * 3];
        let png_bytes = strassen_media::image::encode_png_rgb(&rgb, 1080, 1920).unwrap();
        fs::write(&portrait_png, png_bytes).unwrap();

        let mut inputs = StagedInputs::empty();
        inputs.insert("first_frame", portrait_png);

        let req = Ltx25Request::from_payload(
            &json!({
                "prompt": "a portrait fashion shot",
                "first_frame": "first_frame"
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(
            req.height > req.width,
            "1080x1920 first_frame with no aspect_ratio must resolve to portrait canvas, got {}x{}",
            req.width,
            req.height
        );
        // Default LTX-2.5 resolution matches interface `1080p` (1920x1088 landscape -> 1088x1920 portrait, cl-1384).
        assert_eq!(req.resolution, Ltx25Resolution::P1080);
        assert_eq!((req.width, req.height), (1088, 1920));

        // Explicit 720p resolution tier with portrait first_frame -> 704x1280.
        let req_720 = Ltx25Request::from_payload(
            &json!({
                "prompt": "a portrait fashion shot",
                "resolution": "720p",
                "first_frame": "first_frame"
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!(req_720.resolution, Ltx25Resolution::P720);
        assert_eq!((req_720.width, req_720.height), (704, 1280));

        // Explicit 1080p resolution tier with portrait first_frame -> 1088x1920.
        let req_1080 = Ltx25Request::from_payload(
            &json!({
                "prompt": "a portrait fashion shot",
                "resolution": "1080p",
                "first_frame": "first_frame"
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!((req_1080.width, req_1080.height), (1088, 1920));

        // Also test late `resolve_inputs` staging (first_frame path arrives at Invoke time).
        let mut deferred = Ltx25Request::from_payload(
            &json!({
                "prompt": "a portrait fashion shot",
                "first_frame": "first_frame"
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(deferred.resolution, Ltx25Resolution::P1080);
        assert_eq!((deferred.width, deferred.height), (1920, 1088));
        deferred.resolve_inputs(&inputs).unwrap();
        assert_eq!((deferred.width, deferred.height), (1088, 1920));
    }

    #[test]
    fn ltx25_retake_pickup_canonical_audio_and_attention_pins() {
        let tmp = tempfile::tempdir().unwrap();
        let take_mp4 = tmp.path().join("take.mp4");
        fs::write(&take_mp4, b"dummy").unwrap();
        let mut staged = StagedInputs::empty();
        staged.insert("video", take_mp4.clone());
        staged.insert("pickup.take.file", take_mp4.clone());

        // 1. `retake` entrypoint parses staged video, [start_s, end_s], and `redo` mode.
        let retake_req = Ltx25Request::from_payload(
            &json!({
                "video": "video",
                "start_s": 1.0,
                "end_s": 2.5,
                "prompt": "thunderclap in the rain",
                "redo": "sound",
                "seed": 99
            }),
            "retake",
            &staged,
        )
        .unwrap();
        let ret = retake_req.retake.as_ref().expect("retake parsed");
        assert_eq!(ret.start_s, 1.0);
        assert_eq!(ret.end_s, 2.5);
        assert_eq!(ret.redo, Ltx25RedoMode::Sound);
        assert_eq!(ret.video.staged_path().unwrap(), take_mp4.as_path());
        assert_eq!(retake_req.summary_features().get("mode"), Some(&json!("retake")));

        // Retake fails loudly on missing video, inverted bounds, or bad redo.
        assert!(Ltx25Request::from_payload(&json!({"start_s": 1.0, "end_s": 2.0}), "retake", &staged).is_err());
        assert!(Ltx25Request::from_payload(&json!({"video": "video", "start_s": 3.0, "end_s": 2.0}), "retake", &staged).is_err());
        assert!(Ltx25Request::from_payload(&json!({"video": "video", "start_s": 1.0, "end_s": 2.0, "redo": "captions"}), "retake", &staged).is_err());

        // 2. `generate` with `pickup` parses staged `take` and `out_frame`, refusing raw paths & out_frame=0.
        let pickup_req = Ltx25Request::from_payload(
            &json!({
                "prompt": "camera pushes forward into the forest",
                "pickup": { "take": { "file": "pickup.take.file" }, "out_frame": 120 },
                "audio": false,
                "profile": "fast",
                "attention_backend": "int8-mma"
            }),
            "generate",
            &staged,
        )
        .unwrap();
        let pick = pickup_req.pickup.as_ref().expect("pickup parsed");
        assert_eq!(pick.out_frame, 120);
        assert_eq!(pick.take.staged_path().unwrap(), take_mp4.as_path());
        assert!(!pickup_req.decode_audio, "canonical `audio: false` must disable audio");
        assert_eq!(pickup_req.profile, InferenceProfile::Fast);
        assert_eq!(
            pickup_req.attention_backend,
            Some(AttentionBackend::Int8Mma)
        );
        let pol = pickup_req.resolve_attention_policy(strassen::SmArch::Sm120).unwrap();
        assert_eq!(pol.backend, AttentionBackend::Int8Mma);
        assert_eq!(pickup_req.summary_features().get("mode"), Some(&json!("pickup")));
        assert_eq!(pickup_req.summary_features().get("audio"), Some(&json!(false)));
        assert_eq!(
            pickup_req.summary_features().get("attention_backend"),
            Some(&json!("int8-mma"))
        );

        // Raw filesystem path inside `pickup.take` must fail closed when staged inputs are active.
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "x", "pickup": {"take": "/etc/passwd", "out_frame": 25}}),
                "generate",
                &staged,
            )
            .is_err()
        );
        // `out_frame = 0` fails loudly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "x", "pickup": {"take": {"file": "pickup.take.file"}, "out_frame": 0}}),
                "generate",
                &staged,
            )
            .is_err()
        );
    }
}
