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

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use executor_api::{Output, RESULT_DOCUMENT, ResultRef};
use ltx_2_5::runner::Ltx25Pipeline;
use ltx_2_5::{
    AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, DFR_DETAILING_LORA_STRENGTH,
    LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS, LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR,
    LTX25_DISTILLED_SIGMAS, LTX25_FPS, LTX25_GEMMA4_ENHANCE_IMAGE_LONG_SIDE,
    LTX25_MAX_DURATION_SECS, LTX25_MIN_DURATION_SECS, LTX25_REFINE_SIGMAS,
    LTX25_TWO_STAGE_SPATIAL_ALIGN, LTX25_VAE_SPATIAL_STRIDE, LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
    LTX2LatentUpsamplerModel, LTX2VocoderWithBWE, Ltx25AudioInput, Ltx25DfrRequest,
    Ltx25ExtendedInputs, Ltx25IcLoraMetadata, Ltx25KeyframePixelInput, Ltx25LatentGrid,
    Ltx25ReferenceVideoInput, Ltx25Resolution, Ltx25TextConnectors, Ltx25TwoStagePlan,
    Ltx25TwoStageRequest, dfr_resolve_canvas, num_frames_from_audio_duration,
    read_ic_lora_metadata_from_safetensors, resolve_canvas_dimensions, run_dfr_av,
    run_two_stage_av_extended, snap_duration_frames, temporal_subsample_video_frames,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraAdapter, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::tensor::Tensor;
use strassen::{Error, Result};
use strassen_media::image::RgbImage;
use strassen_media::mux::{
    Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, try_decode_wav_stereo_f32,
};
use tensorfs::sha256::hex_digest;

use crate::dispatch::ModelFamily;
use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_video_face_identity_post_pass_flat_rgb,
};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRgbImage, SharedLlmClientCache,
    resolve_hidden_states_cached, resolve_ltx25_enhanced_prompt,
};
use crate::media_io::{ImageInputSource, IpcStepCallbacks, resolve_media_input_path};
use crate::minimax_h3_app::resize_rgb8;
use crate::server::{
    send_progress_frame, validate_spool_dir_pub, write_spool_file_checked_pub,
};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};
#[cfg(feature = "cuda")]
use crate::ulysses_runtime::{FollowerDitRunner, UlyssesRuntime};
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

#[cfg(feature = "cuda")]
use ltx_2_5::read_ic_lora_metadata_from_component;
#[cfg(feature = "cuda")]
use ltx_2_5::runner::{
    ConditionedDenoiseOutput, Ltx25MultiRankDriver, Ltx25Weights, MaskedDenoiseOutput,
};
#[cfg(feature = "cuda")]
use ltx_2_5::{
    Ltx25AudioVaeConfig, Ltx25Config, Ltx25ConnectorsConfig, Ltx25Error, Ltx25ExtendedVideoState,
    Ltx25LatentUpsamplerConfig, Ltx25VideoVaeConfig, Ltx25VocoderWithBweConfig, TemporalRegionMask,
};
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::model::RunCallbacks;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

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

/// Optional local `.safetensors` LoRA / IC-LoRA specification passed in the request payload.
#[derive(Debug, Clone)]
pub struct Ltx25LocalLoraSpec {
    pub path: PathBuf,
    pub strength: f32,
}

fn parse_media_path_json(
    val: &Value,
    inputs_map: &BTreeMap<String, PathBuf>,
    field_name: &str,
) -> std::result::Result<PathBuf, String> {
    if let Some(mapped) = inputs_map.get(field_name) {
        return Ok(mapped.clone());
    }
    let raw = match val {
        Value::String(s) => s.trim(),
        Value::Object(map) => ["path", "file", "asset", "asset_ref", "digest", "local"]
            .iter()
            .find_map(|k| map.get(*k).and_then(Value::as_str))
            .map(str::trim)
            .ok_or_else(|| {
                format!("`{field_name}` object must contain a string `path`, `file`, or `asset`")
            })?,
        _ => {
            return Err(format!(
                "`{field_name}` must be a file path, digest string, or asset object"
            ));
        }
    };
    if raw.is_empty() {
        return Err(format!("`{field_name}` must not be empty"));
    }
    Ok(resolve_media_input_path(Path::new(raw), Some(inputs_map), None))
}

fn parse_local_lora_spec(
    val: &Value,
    inputs_map: &BTreeMap<String, PathBuf>,
    field_name: &str,
    default_strength: f32,
) -> std::result::Result<Ltx25LocalLoraSpec, String> {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(format!("`{field_name}` must not be empty"));
            }
            Ok(Ltx25LocalLoraSpec {
                path: resolve_media_input_path(Path::new(trimmed), Some(inputs_map), None),
                strength: default_strength,
            })
        }
        Value::Object(map) => {
            let path = parse_media_path_json(val, inputs_map, field_name)?;
            let strength = match map
                .get("strength")
                .or_else(|| map.get("scale"))
                .or_else(|| map.get("weight"))
                .filter(|v| !v.is_null())
            {
                None => default_strength,
                Some(v) => {
                    let s = v
                        .as_f64()
                        .ok_or_else(|| format!("`{field_name}.strength` must be a finite number"))?
                        as f32;
                    if !s.is_finite() || !(-4.0..=4.0).contains(&s) {
                        return Err(format!(
                            "`{field_name}.strength` ({s}) must be finite and within [-4.0, 4.0]"
                        ));
                    }
                    s
                }
            };
            Ok(Ltx25LocalLoraSpec { path, strength })
        }
        _ => Err(format!(
            "`{field_name}` must be a path string or `{{\"path\": ..., \"strength\": ...}}` object"
        )),
    }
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
    pub stage1_steps: usize,
    pub stage2_steps: usize,
    pub seed: u64,
    pub decode_audio: bool,
    pub first_frame: Option<ImageInputSource>,
    /// Optional final-frame guide (`VideoConditionByKeyframeIndex` at `num_frames - 1`, `strength = 1.0`).
    pub last_frame: Option<ImageInputSource>,
    /// Optional arbitrary keyframe guides `(image, frame_idx, strength, replace_in_place)`.
    pub keyframes: Vec<Ltx25KeyframeSpec>,
    /// Optional source audio file for `A2Vid` (`A2VidPipelineTwoStage`).
    pub audio_input: Option<PathBuf>,
    pub audio_start_time: f64,
    pub audio_max_duration: Option<f64>,
    /// When `false` (default for `A2Vid`), audio stays frozen across Stage 2 and ships the
    /// trimmed source waveform without lossy VAE decode.
    pub refine_audio: bool,
    /// Optional reference / control video file for IC-LoRA (`ICLoraPipeline`).
    pub video_input: Option<PathBuf>,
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
    /// Optional local `.safetensors` LoRAs / IC-LoRAs.
    pub loras: Vec<Ltx25LocalLoraSpec>,
    /// Optional explicit DFR detailing IC-LoRA (default strength `0.5`).
    pub detailing_lora: Option<Ltx25LocalLoraSpec>,
    /// Opt-in Gemma-4 prompt enhancement (`base_encoder.py` + `gemma4_{t2v,i2v}_system_prompt.txt`).
    pub prompt_upsampling: bool,
    /// Optional face reference images (from structured prompt `<name>` mentions or
    /// `references`/`pictures` arrays) used when `face_identity` is enabled.
    pub face_references: Vec<ImageInputSource>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
    pub hidden_states_path: Option<PathBuf>,
    pub aspect_ratio: Option<String>,
}

impl Ltx25Request {
    /// Parse and validate an LTX-2.5 request payload (`prompt`, `aspect_ratio`/`resolution` or
    /// `width`/`height`, `duration`/`num_frames`, `fps`, `seed`, `first_frame`/`image`,
    /// `decode_audio`, `hidden_states_path`).
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("LTX-2.5 request payload must be a JSON object".into()),
        };

        let extracted_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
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
        let mut face_references: Vec<ImageInputSource> = extracted_prompt
            .image_references
            .into_iter()
            .map(|(_, src)| src)
            .collect();
        if face_references.is_empty()
            && let Some(arr_val) = obj
                .get("references")
                .or_else(|| obj.get("pictures"))
                .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                face_references.push(ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("references[{idx}]"),
                )?);
            }
        }
        let face_identity = FaceIdentityMode::parse_field(obj)?;

        let resolution = match obj.get("resolution").and_then(Value::as_str) {
            None | Some("") | Some("720p") | Some("hd") => Ltx25Resolution::P720,
            Some("1080p") | Some("fhd") => Ltx25Resolution::P1080,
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

        let (default_w, default_h) = if let Some(ref ar) = aspect_ratio {
            let (aw, ah) =
                strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| e.to_string())?;
            resolve_canvas_dimensions(resolution, Some((aw, ah)), None)
        } else {
            resolve_canvas_dimensions(resolution, None, None)
        };

        let width = match obj.get("width").filter(|v| !v.is_null()) {
            None => default_w,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`width` must be a positive integer".to_owned())?,
        };
        let height = match obj.get("height").filter(|v| !v.is_null()) {
            None => default_h,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "`height` must be a positive integer".to_owned())?,
        };
        let required_align = if dfr && spatial_upscalings == 2 {
            Ltx25Resolution::P4K.spatial_align()
        } else {
            LTX25_TWO_STAGE_SPATIAL_ALIGN
        };
        if width < required_align || height < required_align || width > 4096 || height > 4096 {
            return Err(format!(
                "LTX-2.5 dimensions ({width}x{height}) must be within {required_align}..=4096"
            ));
        }
        if !width.is_multiple_of(required_align) || !height.is_multiple_of(required_align) {
            return Err(format!(
                "LTX-2.5 dimensions ({width}x{height}) must be multiples of {required_align}"
            ));
        }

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

        let stage1_steps = match obj
            .get("steps")
            .or_else(|| obj.get("num_inference_steps"))
            .filter(|v| !v.is_null())
        {
            None => LTX25_DISTILLED_SIGMAS.len().saturating_sub(1),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| (1..=100).contains(&n))
                .ok_or_else(|| "`steps` must be an integer in 1..=100".to_owned())?,
        };
        let stage2_steps = LTX25_REFINE_SIGMAS.len().saturating_sub(1).max(1);

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let decode_audio = obj
            .get("decode_audio")
            .or_else(|| obj.get("audio"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let first_frame = obj
            .get("first_frame")
            .or_else(|| obj.get("image"))
            .or_else(|| obj.get("init_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "first_frame"))
            .transpose()?;

        let last_frame = obj
            .get("last_frame")
            .or_else(|| obj.get("end_frame"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "last_frame"))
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
                    .or_else(|| kf_obj.get("path"))
                    .ok_or_else(|| format!("`keyframes[{idx}]` is missing required `image`"))?;
                let image =
                    ImageInputSource::from_json(img_val, inputs_map, &format!("keyframes.{idx}.image"))?;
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
            .or_else(|| obj.get("audio_path"))
            .filter(|v| !v.is_null())
            .map(|v| parse_media_path_json(v, inputs_map, "audio_input"))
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
            .or_else(|| obj.get("video_path"))
            .or_else(|| obj.get("reference_video"))
            .or_else(|| obj.get("control_video"))
            .or_else(|| obj.get("video_conditioning"))
            .filter(|v| !v.is_null())
            .map(|v| parse_media_path_json(v, inputs_map, "video_input"))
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

        let mut loras = Vec::new();
        if let Some(loras_val) = obj.get("loras").filter(|v| !v.is_null()) {
            let arr = loras_val
                .as_array()
                .ok_or_else(|| "`loras` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                loras.push(parse_local_lora_spec(
                    item,
                    inputs_map,
                    &format!("loras[{idx}]"),
                    1.0,
                )?);
            }
        }

        let detailing_lora = obj
            .get("detailing_lora")
            .filter(|v| !v.is_null())
            .map(|v| {
                parse_local_lora_spec(
                    v,
                    inputs_map,
                    "detailing_lora",
                    DFR_DETAILING_LORA_STRENGTH,
                )
            })
            .transpose()?;

        let prompt_upsampling = match obj
            .get("prompt_upsampling")
            .or_else(|| obj.get("enhance_prompt"))
            .filter(|v| !v.is_null())
        {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "`prompt_upsampling` must be a boolean".to_owned())?,
        };

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        Ok(Self {
            prompt,
            width,
            height,
            num_frames,
            explicit_frame_count,
            fps,
            stage1_steps,
            stage2_steps,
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
            loras,
            detailing_lora,
            prompt_upsampling,
            face_references,
            face_identity,
            hidden_states_path,
            aspect_ratio,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Some(ref mut src) = self.first_frame {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut src) = self.last_frame {
            src.resolve_inputs(inputs_map);
        }
        for kf in &mut self.keyframes {
            kf.image.resolve_inputs(inputs_map);
        }
        for src in &mut self.face_references {
            src.resolve_inputs(inputs_map);
        }
        if let Some(ref mut path) = self.audio_input {
            if let Some(mapped) = inputs_map.get("audio_input") {
                *path = mapped.clone();
            } else {
                *path = resolve_media_input_path(path, Some(inputs_map), None);
            }
        }
        if let Some(ref mut path) = self.video_input {
            if let Some(mapped) = inputs_map.get("video_input") {
                *path = mapped.clone();
            } else {
                *path = resolve_media_input_path(path, Some(inputs_map), None);
            }
        }
        for lora in &mut self.loras {
            lora.path = resolve_media_input_path(&lora.path, Some(inputs_map), None);
        }
        if let Some(ref mut det) = self.detailing_lora {
            det.path = resolve_media_input_path(&det.path, Some(inputs_map), None);
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("num_frames".into(), Value::from(self.num_frames));
        f.insert("fps".into(), Value::from(self.fps));
        f.insert("stage1_steps".into(), Value::from(self.stage1_steps));
        f.insert("stage2_steps".into(), Value::from(self.stage2_steps));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("i2v".into(), Value::from(self.first_frame.is_some()));
        f.insert("last_frame".into(), Value::from(self.last_frame.is_some()));
        f.insert("keyframe_count".into(), Value::from(self.keyframes.len() as u64));
        f.insert("a2vid".into(), Value::from(self.audio_input.is_some()));
        f.insert("ic_lora_video".into(), Value::from(self.video_input.is_some()));
        f.insert("dfr".into(), Value::from(self.dfr));
        f.insert("spatial_upscalings".into(), Value::from(self.spatial_upscalings));
        f.insert("prompt_upsampling".into(), Value::from(self.prompt_upsampling));
        f.insert("local_lora_count".into(), Value::from(self.loras.len() as u64));
        f.insert("decode_audio".into(), Value::from(self.decode_audio));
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
    pub effective_prompt: Option<String>,
}

/// Companion checkpoint bindings for live CUDA LTX-2.5 execution.
#[cfg(feature = "cuda")]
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

fn resize_aspect_ratio_preserving_rgb8(
    rgb: &[u8],
    w: u32,
    h: u32,
    long_side: u32,
) -> (u32, u32, Vec<u8>) {
    let max_dim = w.max(h).max(1);
    if max_dim <= long_side {
        return (w, h, rgb.to_vec());
    }
    let scale = f64::from(long_side) / f64::from(max_dim);
    let dst_w = ((f64::from(w) * scale).round() as u32).max(1);
    let dst_h = ((f64::from(h) * scale).round() as u32).max(1);
    (dst_w, dst_h, resize_rgb8(rgb, w, h, dst_w, dst_h))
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
        let resized = resize_rgb8(frame_rgb, decoded.width, decoded.height, dst_w, dst_h);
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
fn load_local_lora_file(
    spec: &Ltx25LocalLoraSpec,
    slot_prefix: &str,
) -> Result<(LoraAdapter, WarmAdapterKey, Ltx25IcLoraMetadata)> {
    let bytes = fs::read(&spec.path).map_err(|e| {
        Error::Weights(format!(
            "failed to read LTX-2.5 local LoRA {}: {e}",
            spec.path.display()
        ))
    })?;
    let sha = hex_digest(&bytes);
    let meta = read_ic_lora_metadata_from_safetensors(&bytes);
    let adapter_name = format!("{slot_prefix}:{sha}");
    let adapter = LoraAdapter::from_safetensors_bytes(adapter_name, &bytes, spec.strength)?;
    let key = WarmAdapterKey::new(slot_prefix.to_owned(), sha, "safetensors_lora", spec.strength);
    Ok((adapter, key, meta))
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

/// Execute LTX-2.5 two-stage Audio+Video end-to-end against pre-built Strassen v1 components
/// (works identically on both CPU and CUDA engines!).
#[allow(clippy::too_many_arguments)]
pub fn execute_ltx25_with_components<W: Write + Send>(
    request_id: &str,
    req: &Ltx25Request,
    connectors: &mut Ltx25TextConnectors,
    pipeline: &mut Ltx25Pipeline,
    upsampler: &LTX2LatentUpsamplerModel,
    video_vae: &AutoencoderKLLTX2Video,
    audio_vae: &AutoencoderKLLTX2Audio,
    vocoder: &LTX2VocoderWithBWE,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    execute_ltx25_with_components_extended(
        request_id,
        req,
        connectors,
        pipeline,
        upsampler,
        video_vae,
        audio_vae,
        vocoder,
        Ltx25IcLoraMetadata::default(),
        None,
        None,
        Ltx25IcLoraMetadata::default(),
        face_identity_bindings,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    )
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
pub(crate) fn execute_ltx25_with_components_extended<W: Write + Send>(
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
    face_identity_bindings: &FaceIdentityBindings,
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
            effective_prompt: None,
        });
    }

    // Decode optional A2Vid source audio first so omitting `duration`/`num_frames` derives
    // `num_frames` directly from effective decoded audio length (verbatim `a2vid_two_stage.py`).
    // Always cap decode duration at `LTX25_MAX_DURATION_SECS` so long audio files don't waste
    // STFT/VAE time before truncation.
    let decoded_audio = if let Some(ref audio_path) = req.audio_input {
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

    // Optional Gemma-4 prompt enhancement reusing the loaded Gemma-4 text encoder via `cozy-llama`.
    let decoded_first_frame = if let Some(ref src) = req.first_frame {
        Some(src.decode_rgb()?)
    } else {
        None
    };
    let enhanced_prompt = if req.prompt_upsampling && req.hidden_states_path.is_none() {
        let ref_img = decoded_first_frame.as_ref().map(|(iw, ih, irgb)| {
            let (rw, rh, rrgb) = resize_aspect_ratio_preserving_rgb8(
                irgb,
                *iw,
                *ih,
                LTX25_GEMMA4_ENHANCE_IMAGE_LONG_SIDE,
            );
            LlmRgbImage {
                width: rw,
                height: rh,
                rgb: rrgb,
                id: None,
            }
        });
        let expanded = resolve_ltx25_enhanced_prompt(
            llm_cfg,
            llm_cache,
            &req.prompt,
            ref_img,
            req.seed,
        )?;
        Some(expanded)
    } else {
        None
    };
    let prompt_for_conditioning = enhanced_prompt.as_deref().unwrap_or(&req.prompt);

    let text_encoder_dim = connectors.config.text_encoder_dim();
    let num_gemma_layers = connectors.config.text_proj_in_factor.saturating_sub(1).max(1);
    let text_hs = prepare_ltx25_conditioning_cached(
        prompt_for_conditioning,
        num_gemma_layers,
        text_encoder_dim,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;

    let (s1_w, s1_h, s2_w, s2_h, epi_dims, total_steps, two_stage_plan) = if req.dfr {
        let _ = dfr_resolve_canvas(effective_num_frames)
            .map_err(|e| Error::Config(e.to_string()))?;
        let spatial_div = 1u32 << req.spatial_upscalings;
        let sw1 = req.width / spatial_div;
        let sh1 = req.height / spatial_div;
        let sw2 = req.width / (spatial_div / 2);
        let sh2 = req.height / (spatial_div / 2);
        let epi = (req.spatial_upscalings == 2).then_some((req.width, req.height));
        let steps = (req.stage1_steps
            + req.stage2_steps
            + if req.spatial_upscalings == 2 {
                req.stage2_steps
            } else {
                0
            })
        .max(1) as u64;
        (sw1, sh1, sw2, sh2, epi, steps, None)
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
        (sw1, sh1, req.width, req.height, None, steps, Some(plan))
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

    let (first_low, first_s2, first_epi) = if let Some((iw, ih, ref irgb)) = decoded_first_frame {
        let low_rgb = resize_rgb8(irgb, iw, ih, s1_w, s1_h);
        let s2_rgb = resize_rgb8(irgb, iw, ih, s2_w, s2_h);
        let epi_t = if let Some((ew, eh)) = epi_dims {
            let epi_rgb = resize_rgb8(irgb, iw, ih, ew, eh);
            Some(rgb8_to_5d_tensor(&ctx, &epi_rgb, ew, eh)?)
        } else {
            None
        };
        (
            Some(rgb8_to_5d_tensor(&ctx, &low_rgb, s1_w, s1_h)?),
            Some(rgb8_to_5d_tensor(&ctx, &s2_rgb, s2_w, s2_h)?),
            epi_t,
        )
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
        let s1_rgb = resize_rgb8(&irgb, iw, ih, s1_w, s1_h);
        let s2_rgb = resize_rgb8(&irgb, iw, ih, s2_w, s2_h);
        let epi_t = if let Some((ew, eh)) = epi_dims {
            let epi_rgb = resize_rgb8(&irgb, iw, ih, ew, eh);
            Some(rgb8_to_5d_tensor(&ctx, &epi_rgb, ew, eh)?)
        } else {
            None
        };
        owned_keyframes.push(OwnedKeyframeTensors {
            frame_idx: resolved_idx,
            strength: kf.strength,
            replace_in_place: kf.replace_in_place,
            pixels_stage1: rgb8_to_5d_tensor(&ctx, &s1_rgb, s1_w, s1_h)?,
            pixels_stage2: Some(rgb8_to_5d_tensor(&ctx, &s2_rgb, s2_w, s2_h)?),
            pixels_epilogue: epi_t,
        });
    }
    if let Some(ref last_src) = req.last_frame {
        let (iw, ih, irgb) = last_src.decode_rgb()?;
        let s1_rgb = resize_rgb8(&irgb, iw, ih, s1_w, s1_h);
        let s2_rgb = resize_rgb8(&irgb, iw, ih, s2_w, s2_h);
        let epi_t = if let Some((ew, eh)) = epi_dims {
            let epi_rgb = resize_rgb8(&irgb, iw, ih, ew, eh);
            Some(rgb8_to_5d_tensor(&ctx, &epi_rgb, ew, eh)?)
        } else {
            None
        };
        owned_keyframes.push(OwnedKeyframeTensors {
            frame_idx: (effective_num_frames as i32) - 1,
            strength: 1.0,
            replace_in_place: false,
            pixels_stage1: rgb8_to_5d_tensor(&ctx, &s1_rgb, s1_w, s1_h)?,
            pixels_stage2: Some(rgb8_to_5d_tensor(&ctx, &s2_rgb, s2_w, s2_h)?),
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
    let owned_ref_video = if let Some(ref video_path) = req.video_input {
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
        let mut dfr_req = Ltx25DfrRequest::new(
            effective_num_frames,
            req.width,
            req.height,
            req.fps,
            req.seed,
        );
        dfr_req.spatial_upscalings = req.spatial_upscalings;
        dfr_req.i2v = req.first_frame.is_some();
        dfr_req.decode_audio = req.decode_audio;
        dfr_req.detailing_downscale_factor = detailing_ic_meta.reference_downscale_factor.max(2);
        dfr_req.detailing_loras = detailing_loras;
        dfr_req.quant_policy = QuantPolicy::auto();
        dfr_req.attn_policy = AttentionPolicy::auto();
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
        ts_req.attn_policy = AttentionPolicy::auto();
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
            effective_prompt: enhanced_prompt,
        });
    }
    let ts_out = ts_res.map_err(|err| Error::Config(err.to_string()))?;

    let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
    let mux_t0 = Instant::now();
    let (decoded_frames, decoded_w, decoded_h, mut rgb_all) =
        decoded_video_f32_to_rgb8_frames(&ts_out.decoded_video_f32, ts_out.decoded_video_shape)?;
    if req.face_identity.is_enabled() {
        let mut face_refs = Vec::new();
        if !req.face_references.is_empty() {
            for src in &req.face_references {
                let (rw, rh, rrgb) = src.decode_rgb()?;
                face_refs.push(
                    RgbImage::new(rw as usize, rh as usize, rrgb)
                        .map_err(|e| Error::Media(format!("ltx-2.5 face reference: {e}")))?,
                );
            }
        } else if let Some((rw, rh, ref rrgb)) = decoded_first_frame {
            face_refs.push(
                RgbImage::new(rw as usize, rh as usize, rrgb.clone())
                    .map_err(|e| Error::Media(format!("ltx-2.5 first_frame face ref: {e}")))?,
            );
        }
        rgb_all = apply_video_face_identity_post_pass_flat_rgb(
            req.face_identity,
            rgb_all,
            decoded_frames,
            decoded_w,
            decoded_h,
            &face_refs,
            face_identity_bindings,
            Some(Arc::clone(&engine)),
            "ltx-2.5",
        )?;
    }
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
        effective_prompt: enhanced_prompt,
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
    vram_budget_bytes: u64,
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
        vram_budget_bytes,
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
#[cfg(feature = "cuda")]
pub(crate) struct WarmLtx25Runner {
    connectors: Ltx25TextConnectors,
    pipeline: Ltx25Pipeline,
    upsampler: LTX2LatentUpsamplerModel,
    video_vae: AutoencoderKLLTX2Video,
    audio_vae: AutoencoderKLLTX2Audio,
    vocoder: LTX2VocoderWithBWE,
    active_adapters: Vec<WarmAdapterKey>,
    active_ic_meta: Ltx25IcLoraMetadata,
    active_non_ic_loras: Arc<LoraSet>,
}

#[cfg(feature = "cuda")]
impl WarmLtx25Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.pipeline.deactivate_plan();
        self.pipeline.engine().release_ephemeral_buffers();
        self.pipeline.engine().reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }
}

#[cfg(feature = "cuda")]
fn build_ltx25_follower_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Ltx25,
        device,
        vram_budget_bytes,
        primary_sha256,
        "dit-only",
        quant_policy,
    )
}

#[cfg(feature = "cuda")]
struct FollowerCancelCallbacks {
    cancel: Arc<AtomicBool>,
}

#[cfg(feature = "cuda")]
impl RunCallbacks for FollowerCancelCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

#[cfg(feature = "cuda")]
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
            let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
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
            .run_rank0_and_followers(
                &self.target_devices,
                cancel_flag,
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
                    if res.is_ok() {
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
            .run_rank0_and_followers(
                &self.target_devices,
                cancel_flag,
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
                    if res.is_ok() {
                        f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                    }
                    res.map(|_| ()).map_err(ltx25_err_to_strassen)
                },
            )
            .map_err(Ltx25Error::Dit)
    }
}

/// Live CUDA GPU execution for `ModelFamily::Ltx25`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ltx25_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &Ltx25Request,
    checkpoints: &Ltx25Checkpoints,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    warm_cache: &ConstructionWarmCache,
    target_devices: &[i32],
    ulysses_runtime: Option<Arc<UlyssesRuntime>>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    let device = target_devices.first().copied().unwrap_or(0);
    let find_comp = |opt_ck: Option<&Arc<Checkpoint>>, names: &[&str], label: &str| -> Result<(Arc<Checkpoint>, String)> {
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

    let (conn_ck, conn_name) = find_comp(
        checkpoints.connectors.as_ref(),
        &["connectors", "text_connectors"],
        "connectors",
    )?;
    let (up_ck, up_name) = find_comp(
        checkpoints.latent_upsampler.as_ref(),
        &["latent_upsampler", "upsampler"],
        "latent_upsampler",
    )?;
    let (vvae_ck, vvae_name) = find_comp(
        checkpoints.video_vae.as_ref(),
        &["vae", "video_vae"],
        "video_vae",
    )?;
    let (avae_ck, avae_name) = find_comp(
        checkpoints.audio_vae.as_ref(),
        &["audio_vae"],
        "audio_vae",
    )?;
    let (voc_ck, voc_name) = find_comp(checkpoints.vocoder.as_ref(), &["vocoder"], "vocoder")?;

    // Compute deterministic adapter fingerprint covering both bound TensorFS transformer LoRA
    // slots and any local `.safetensors` LoRAs in the request payload.
    let mut requested_adapters = crate::lora_slots::transformer_adapter_keys(lora_slots);
    let mut local_adapters: Vec<(LoraAdapter, bool)> = Vec::with_capacity(req.loras.len());
    let mut local_ic_meta = Ltx25IcLoraMetadata::default();
    for (idx, spec) in req.loras.iter().enumerate() {
        let (ad, key, meta) = load_local_lora_file(spec, &format!("local_lora_{idx}"))?;
        let is_ic = is_ic_lora_adapter(&spec.path.to_string_lossy(), meta);
        requested_adapters.push(key);
        local_adapters.push((ad, is_ic));
        local_ic_meta = local_ic_meta
            .merge(meta)
            .map_err(|e| Error::Config(e.to_string()))?;
    }

    let load_user_loras = |local_ads: &[(LoraAdapter, bool)],
                           local_meta: Ltx25IcLoraMetadata|
     -> Result<(Arc<LoraSet>, Arc<LoraSet>, Ltx25IcLoraMetadata)> {
        let mut combined = LoraSet::empty();
        let mut non_ic = LoraSet::empty();
        let mut ic_meta = local_meta;
        for slot in lora_slots {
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
                if !slot_is_ic && !is_ic_lora_adapter(&ad.name, Ltx25IcLoraMetadata::default()) {
                    non_ic.push(ad.clone());
                }
            }
        }
        for (ad, is_ic) in local_ads {
            combined.push(ad.clone());
            if !*is_ic {
                non_ic.push(ad.clone());
            }
        }
        Ok((Arc::new(combined), Arc::new(non_ic), ic_meta))
    };

    let quant_policy = QuantPolicy::auto();
    let warm_key = build_ltx25_warm_key(
        device,
        vram_budget_bytes,
        &checkpoints.primary.id().sha256,
        &conn_ck.id().sha256,
        &conn_name,
        &up_ck.id().sha256,
        &up_name,
        &vvae_ck.id().sha256,
        &vvae_name,
        &avae_ck.id().sha256,
        &avae_name,
        &voc_ck.id().sha256,
        &voc_name,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Ltx25(mut runner)) => {
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let (lora_set, non_ic_loras, ic_meta) =
                    load_user_loras(&local_adapters, local_ic_meta)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters.clone();
                runner.active_ic_meta = ic_meta;
                runner.active_non_ic_loras = non_ic_loras;
                tracing::info!(
                    tensorfs_lora_slots = lora_slots.len(),
                    local_loras = local_adapters.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "ltx-2.5 hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }
            *runner
        }
        _ => {
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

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
            let (lora_set, non_ic_loras, ic_meta) =
                load_user_loras(&local_adapters, local_ic_meta)?;
            let pipeline =
                Ltx25Pipeline::new(Arc::clone(&engine), dit_weights, true).with_loras(lora_set);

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
                quant_policy.clone(),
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

            WarmLtx25Runner {
                connectors,
                pipeline,
                upsampler,
                video_vae,
                audio_vae,
                vocoder,
                active_adapters: requested_adapters,
                active_ic_meta: ic_meta,
                active_non_ic_loras: non_ic_loras,
            }
        }
    };

    // Load required DFR detailing IC-LoRA (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`
    // at verbatim strength `0.5`) and compose with active user LoRAs for DFR Stage 2 + Epilogue.
    // Fail loudly rather than silently running IC-LoRA guide conditioning against an unadapted base DiT.
    let (detailing_loras, detailing_ic_meta) = if req.dfr {
        if let Some(ref det_spec) = req.detailing_lora {
            let (ad, _key, meta) = load_local_lora_file(det_spec, "dfr_detailing_lora")?;
            let mut extra = LoraSet::empty();
            extra.push(ad);
            (Some(compose_lora_sets(warm.pipeline.loras(), &extra)), meta)
        } else if let Some(ref det_ck) = checkpoints.detailing_lora {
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
            (Some(compose_lora_sets(warm.pipeline.loras(), &extra)), meta)
        } else {
            tracing::warn!(
                width = req.width,
                height = req.height,
                spatial_upscalings = req.spatial_upscalings,
                "LTX-2.5 DFR requested without a detailing IC-LoRA bound; refusing silent unadapted run"
            );
            warm_cache.insert(warm_key, WarmRunner::Ltx25(Box::new(warm)));
            return Err(Error::Config(
                "LTX-2.5 DFR (`dfr: true` / `resolution: \"4k\"`) requires the detailing IC-LoRA \
                 (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`); bind a \
                 `detailing_lora`/`dfr_lora`/`pixel_spatial_upscaler` slot or pass `detailing_lora`"
                    .into(),
            ));
        }
    } else {
        (None, Ltx25IcLoraMetadata::default())
    };

    // Attach multi-rank Ulysses Sequence Parallelism driver when scheduled across >1 GPU.
    if target_devices.len() > 1
        && let Some(ulysses) = ulysses_runtime
    {
        tracing::info!(
            target_devices = ?target_devices,
            world_size = target_devices.len(),
            "ltx-2.5 attaching multi-GPU Ulysses Sequence Parallelism driver"
        );
        warm.pipeline
            .set_multi_rank_driver(Some(Arc::new(UlyssesLtx25Driver {
                target_devices: target_devices.to_vec(),
                ulysses_runtime: ulysses,
                primary_checkpoint: Arc::clone(&checkpoints.primary),
                vram_budget_bytes,
                vram_cap_bytes,
                sidecar_path: sidecar_path.to_path_buf(),
                quant_policy,
            })));
    } else {
        warm.pipeline.set_multi_rank_driver(None);
        warm.pipeline.set_dist(None);
    }

    // Register the active engine while held out of `warm_cache` so `ensure_vram_for_llm_load` and
    // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard = llm_cache
        .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(warm.pipeline.engine())));

    let res = execute_ltx25_with_components_extended(
        request_id,
        req,
        &mut warm.connectors,
        &mut warm.pipeline,
        &warm.upsampler,
        &warm.video_vae,
        &warm.audio_vae,
        &warm.vocoder,
        warm.active_ic_meta,
        Some(Arc::clone(&warm.active_non_ic_loras)),
        detailing_loras,
        detailing_ic_meta,
        face_identity_bindings,
        llm_cfg,
        llm_cache,
        work_dir,
        cancel_flag,
        writer,
    );
    warm.pipeline.set_multi_rank_driver(None);
    warm.pipeline.set_dist(None);
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Ltx25(Box::new(warm)));
    }
    res
}

/// Explicit opt-in CPU smoke/contract execution for `ServerConfig.cpu_smoke_mode` (never used in
/// production GPU mode).
pub fn run_ltx25_synthetic_pipeline<W: Write + Send>(
    request_id: &str,
    req: &Ltx25Request,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    work_dir: &Path,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<Ltx25Output> {
    // Exercise the real `cozy-llama` conditioning path (respecting `allow_synthetic_fallback`
    // only when explicitly opted in for CPU smoke).
    let _hs = prepare_ltx25_conditioning_cached(
        &req.prompt,
        LTX25_GEMMA_NUM_LAYERS,
        LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR * ltx_2_5::LTX25_CONNECTORS_CAPTION_CHANNELS,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;

    let total_steps = (req.stage1_steps + req.stage2_steps).max(1) as u64;
    for s in 1..=total_steps {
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
                effective_prompt: None,
            });
        }
        send_progress_frame(writer, request_id, "denoising", s, total_steps, 0.2, s)?;
    }

    let smoke_w = req.width.clamp(64, 128) & !1;
    let smoke_h = req.height.clamp(64, 128) & !1;
    let smoke_frames = req.num_frames.clamp(2, 9);
    let mut rgb_all = vec![0u8; (smoke_frames as usize) * (smoke_w as usize) * (smoke_h as usize) * 3];
    for f in 0..(smoke_frames as usize) {
        let base = f * (smoke_w as usize) * (smoke_h as usize) * 3;
        let v = ((req.seed as usize + f * 23) % 256) as u8;
        for px in rgb_all[base..base + (smoke_w as usize) * (smoke_h as usize) * 3]
            .as_chunks_mut::<3>()
            .0
        {
            px[0] = v;
            px[1] = v.wrapping_add(64);
            px[2] = v.wrapping_add(128);
        }
    }
    let samples = ((f64::from(smoke_frames) / req.fps.max(1.0)) * f64::from(LTX25_VOCODER_OUTPUT_SAMPLE_RATE))
        .round()
        .max(1024.0) as usize;
    let stereo = vec![0.0f32; 2 * samples];
    let audio = req
        .decode_audio
        .then_some((stereo.as_slice(), [1, 2, samples], LTX25_VOCODER_OUTPUT_SAMPLE_RATE));

    let mp4_bytes = mux_ltx25_mp4(
        work_dir,
        smoke_w,
        smoke_h,
        req.fps.round() as u32,
        smoke_frames,
        &rgb_all,
        audio,
    )?;
    send_progress_frame(
        writer,
        request_id,
        "muxing",
        1,
        1,
        1.0,
        total_steps + 1,
    )?;

    Ok(Ltx25Output {
        mp4_bytes,
        width: smoke_w,
        height: smoke_h,
        num_frames: smoke_frames,
        fps: req.fps,
        has_audio: req.decode_audio,
        audio_sample_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
        seed: req.seed,
        cancelled: false,
        peak_vram_bytes: 0,
        effective_prompt: None,
    })
}

/// Write LTX-2.5 MP4 artifact into `<spool>/video-0` and canonical `result.canonical`,
/// returning `(ResultRef, Vec<Output>)` matching Engine's wire contract.
pub fn write_ltx25_spool_outputs(
    invoke: &executor_api::Invoke,
    variant_name: &str,
    out: &Ltx25Output,
) -> io::Result<(ResultRef, Vec<Output>)> {
    validate_spool_dir_pub(&invoke.spool)?;
    let size_bytes = out.mp4_bytes.len() as u64;
    if invoke.max_output_bytes > 0 && size_bytes > invoke.max_output_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "LTX-2.5 MP4 bytes ({size_bytes}) exceed max_output_bytes ({})",
                invoke.max_output_bytes
            ),
        ));
    }

    let asset_ref = format!("attempt:{}/video/0", invoke.request_id);
    let spool_file = invoke.spool.join("video-0");
    write_spool_file_checked_pub(&spool_file, &out.mp4_bytes)?;

    let mp4_digest = format!("sha256:{}", hex_digest(&out.mp4_bytes));
    let outputs = vec![Output {
        output_id: "video".into(),
        asset_ref: asset_ref.clone(),
        kind: "video".into(),
        media_type: "video/mp4".into(),
        size_bytes: Some(size_bytes),
    }];

    let mut doc = json!({
        "video": {
            "asset_ref": asset_ref,
            "kind": "video",
            "media_type": "video/mp4",
            "width": out.width,
            "height": out.height,
            "num_frames": out.num_frames,
            "fps": out.fps,
            "has_audio": out.has_audio,
            "audio_sample_rate": out.audio_sample_rate,
            "digest": mp4_digest,
            "length": size_bytes,
            "seed": out.seed,
        },
        "model": variant_name,
        "width": out.width,
        "height": out.height,
        "num_frames": out.num_frames,
        "fps": out.fps,
        "has_audio": out.has_audio,
        "seed": out.seed,
    });
    if let Some(ref prompt) = out.effective_prompt
        && let Some(obj) = doc.as_object_mut()
    {
        obj.insert("prompt".into(), json!(prompt));
    }
    let doc_bytes = serde_json::to_vec(&doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_spool_file_checked_pub(&invoke.spool.join(RESULT_DOCUMENT), &doc_bytes)?;

    let result_ref = ResultRef {
        digest: format!("sha256:{}", hex_digest(&doc_bytes)),
        length: doc_bytes.len() as u64,
    };
    Ok((result_ref, outputs))
}

#[cfg(test)]
mod tests {
    use platform::ipc::LocalListener;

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
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req.width % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!(req.height % LTX25_TWO_STAGE_SPATIAL_ALIGN, 0);
        assert_eq!((req.num_frames - 1) % 8, 0);
        assert_eq!(req.seed, 77);
        assert!(req.decode_audio);

        // Reject misaligned dimensions loudly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"width": 100, "height": 100}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // LTX-2.5 is CFG-free distilled: non-empty `negative_prompt` must fail loudly instead of
        // silently being ignored, while empty/null `negative_prompt` is accepted cleanly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": "blurry, watermark"}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": ""}),
                "generate",
                &BTreeMap::new()
            )
            .is_ok()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "ocean waves", "negative_prompt": null}),
                "generate",
                &BTreeMap::new()
            )
            .is_ok()
        );

        // Universal `face_identity` and `face_references` parse cleanly and reject invalid modes.
        let face_req = Ltx25Request::from_payload(
            &json!({
                "prompt": "close-up portrait",
                "face_identity": "lock",
                "references": ["/tmp/alice.png"]
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(face_req.face_identity, FaceIdentityMode::Lock);
        assert_eq!(face_req.face_references.len(), 1);
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "portrait", "face_identity": "unknown"}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // Live cozy-llama Gemma conditioning round-trip.
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("ltx25-gemma.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            196,
            6,
            vec![1; 6],
            vec![],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let hs = prepare_ltx25_conditioning_cached(
            "ocean waves",
            48,
            196,
            &llm_cfg,
            None,
            None,
        )
        .unwrap();
        srv.join().unwrap();
        assert_eq!(hs.seq_len, 6);
        assert_eq!(hs.hidden_dim, 196);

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
        let mut inputs_map = BTreeMap::new();
        inputs_map.insert("audio_input".to_owned(), PathBuf::from("/staged/song.wav"));
        inputs_map.insert("video_input".to_owned(), PathBuf::from("/staged/guide.mp4"));

        // 1. 4K UHD automatically enables DFR + spatial_upscalings=2 + 128px alignment.
        let req_4k = Ltx25Request::from_payload(
            &json!({
                "prompt": "cinematic coastal cliff at golden hour",
                "resolution": "4k",
                "last_frame": "/tmp/end.png",
                "keyframes": [
                    {"image": "/tmp/mid.png", "frame_idx": 60, "strength": 0.85}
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
                "prompt_upsampling": true,
                "loras": [
                    {"path": "/tmp/style.safetensors", "strength": 0.7}
                ],
                "detailing_lora": "/tmp/detailer.safetensors"
            }),
            "generate",
            &inputs_map,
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
        assert_eq!(req_4k.audio_input.as_deref(), Some(Path::new("/staged/song.wav")));
        assert!((req_4k.audio_start_time - 1.5).abs() < 1e-9);
        assert_eq!(req_4k.audio_max_duration, Some(8.0));
        assert!(!req_4k.refine_audio); // A2Vid defaults refine_audio to false.
        assert!(!req_4k.explicit_frame_count);
        assert_eq!(req_4k.video_input.as_deref(), Some(Path::new("/staged/guide.mp4")));
        assert!((req_4k.video_conditioning_strength - 0.9).abs() < 1e-6);
        assert!((req_4k.conditioning_attention_strength - 0.75).abs() < 1e-6);
        assert_eq!(req_4k.reference_downscale_factor, Some(2));
        assert_eq!(req_4k.reference_temporal_scale_factor, Some(2));
        assert!(req_4k.stage_2_ic_lora);
        assert!(req_4k.prompt_upsampling);
        assert_eq!(req_4k.loras.len(), 1);
        assert!((req_4k.loras[0].strength - 0.7).abs() < 1e-6);
        let det = req_4k.detailing_lora.as_ref().unwrap();
        assert!((det.strength - DFR_DETAILING_LORA_STRENGTH).abs() < 1e-6);

        // 2. 4K with dfr=false or non-128px width is refused loudly.
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "test", "resolution": "4k", "dfr": false}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            Ltx25Request::from_payload(
                &json!({"prompt": "test", "resolution": "4k", "width": 1984, "height": 1088}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );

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
}
