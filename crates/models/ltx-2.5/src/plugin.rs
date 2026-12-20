//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **LTX-2.5**
//! (`_/ltx-2.5`, `cr-408` Wave 3B).
//!
//! Single-source-of-truth schemas flattened directly from
//! [`cozy_model_catalog::models::ltx_2_5`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unused_variables)]`, and `#![deny(clippy::rest_pat_in_fully_bound_structs)]`:
//! - Two-stage T2AV / I2AV / FLF2AV / multi-keyframe / A2Vid / IC-LoRA (`run_two_stage_av_extended`)
//! - 1080p 2-stage and 4K UHD 3-stage DFR with spatially-tiled epilogue & detailing IC-LoRA (`run_dfr_av`)
//! - `retake` (shot-cut detection, `plan_retake`, `run_canvas_av`, `FrameEditCompositor`,
//!   `splice_audio_waveform`, sound-only `-c:v copy` mux) and `pickup` (`plan_pickup`, carry trim)
//! - Multi-GPU Ulysses Sequence Parallelism via [`Ltx25MultiRankHandle`] (zero `cozy-runtime` dep)
//! - [`StepYieldGate`] preemption on every denoise step, [`TapRecorder`] parity taps,
//!   Stage-1 [`DryRunTape`] + [`DynamicBound`] memory planning, and structural [`GraphKey`].

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cozy_model_catalog::models::ltx_2_5::{
    GenerateInput, GenerateInputFields, RetakeInput, RetakeInputFields, SPEC as LTX_2_5_SPEC,
};
use cozy_plugin_spec::{MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::{Engine, ProcessGroup};
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen::model::RunCallbacks;
use strassen::plan::{DryRunTape, DynamicBound, TapeOp};
use strassen::tensor::{DType, Tensor};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::{DenoiseGeometry, StepYieldGate};
use strassen_media::mux::{
    Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, try_decode_wav_stereo_f32,
};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, LoadedAdapterSlot, ModelError, ModelPlugin,
    ModelSession, PrepareMeta, PreparedInvocation, QUANT_POLICY_RESOURCE_KEY, Result, RunCtx,
    RunProgressSink, TextEncodeRequest, UlyssesDriver, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::audio_vae::{AutoencoderKLLTX2Audio, LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR};
#[cfg(feature = "cuda")]
use crate::audio_vae::Ltx25AudioVaeConfig;
use crate::canvas::{
    LTX25_MAX_DURATION_SECS, LTX25_MIN_DURATION_SECS, LTX25_TWO_STAGE_SPATIAL_ALIGN,
    Ltx25AudioInput, Ltx25CanvasScheduler, Ltx25DfrRequest, Ltx25ExtendedInputs,
    Ltx25KeyframePixelInput, Ltx25ReferenceVideoInput, Ltx25Resolution, Ltx25TwoStagePlan,
    Ltx25TwoStageRequest, TemporalRegionMask, resolve_canvas_dimensions, run_canvas_av,
    run_dfr_av, run_two_stage_av_extended, snap_duration_frames,
};
use crate::conditioning::{
    DFR_DETAILING_LORA_STRENGTH, Ltx25ExtendedVideoState, Ltx25IcLoraMetadata, dfr_resolve_canvas,
    num_frames_from_audio_duration, read_ic_lora_metadata_from_component,
    temporal_subsample_video_frames,
};
use crate::connectors::{
    LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS, LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR,
    Ltx25TextConnectors,
};
#[cfg(feature = "cuda")]
use crate::connectors::Ltx25ConnectorsConfig;
use crate::edits::{
    AudioSpliceSide, FrameEditCompositor, LTX25_AUDIO_CROSSFADE_SECS, LTX25_SHOT_CUT_SNAP_RADIUS,
    detect_shot_changes, nearest_shot_cut, plan_pickup, plan_retake, probe_mp4,
    splice_audio_waveform,
};
use crate::mel::{Ltx25MelConfig, waveform_to_log_mel_tensor};
use crate::runner::{
    ConditionedDenoiseOutput, Ltx25MultiRankDriver, Ltx25Pipeline, MaskedDenoiseOutput,
};
#[cfg(feature = "cuda")]
use crate::runner::Ltx25Weights;
use crate::upsampler::LTX2LatentUpsamplerModel;
#[cfg(feature = "cuda")]
use crate::upsampler::Ltx25LatentUpsamplerConfig;
use crate::video_vae::AutoencoderKLLTX2Video;
#[cfg(feature = "cuda")]
use crate::video_vae::Ltx25VideoVaeConfig;
use crate::vocoder::{LTX25_VOCODER_OUTPUT_SAMPLE_RATE, LTX2VocoderWithBWE};
#[cfg(feature = "cuda")]
use crate::vocoder::Ltx25VocoderWithBweConfig;
#[cfg(feature = "cuda")]
use crate::Ltx25Config;
use crate::{LTX25_FPS, LTX25_VAE_SPATIAL_STRIDE, Ltx25Error, Ltx25LatentGrid};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Default Gemma transformer layer count (`48` transformer layers + embedding = `49` stacked layers).
pub const LTX25_GEMMA_NUM_LAYERS: usize = LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR - 1;
/// Default maximum Gemma prompt token length for LTX-2.5.
pub const LTX25_GEMMA_MAX_TOKENS: usize = 1024;
/// Default H.264 CRF applied to LTX-2.5 conditioning stills (`first_frame`, `last_frame`, `keyframes`).
const LTX25_IMAGE_CONDITIONING_CRF: u8 = 18;

/// Resource key under [`WeightSlots`] carrying an optional multi-GPU Ulysses Sequence Parallelism
/// driver (`Arc<dyn Ltx25MultiRankDriver>`).
pub const LTX25_MULTI_RANK_RESOURCE_KEY: &str = "ltx_2_5.multi_rank_driver";
/// Resource key under [`WeightSlots`] carrying merged IC-LoRA metadata from bound user LoRA slots.
pub const LTX25_IC_LORA_META_RESOURCE_KEY: &str = "ltx_2_5.ic_lora_meta";
/// Resource key under [`WeightSlots`] carrying the subset of bound user LoRAs that are NOT IC-LoRAs
/// (used in Stage 2 when `stage_2_ic_lora == false`).
pub const LTX25_NON_IC_LORAS_RESOURCE_KEY: &str = "ltx_2_5.non_ic_loras";
/// Resource key under [`WeightSlots`] carrying the pre-loaded DFR detailing IC-LoRA [`LoraSet`].
pub const LTX25_DETAILING_LORA_SET_RESOURCE_KEY: &str = "ltx_2_5.detailing_lora_set";
/// Resource key under [`WeightSlots`] carrying [`Ltx25IcLoraMetadata`] for the DFR detailing IC-LoRA.
pub const LTX25_DETAILING_IC_META_RESOURCE_KEY: &str = "ltx_2_5.detailing_ic_meta";

/// Type-erased [`WeightSlots`] wrapper around an [`Ltx25MultiRankDriver`].
pub struct Ltx25MultiRankHandle {
    pub driver: Arc<dyn Ltx25MultiRankDriver>,
    pub world_size: usize,
}

/// Returns `true` when `slot` names the dedicated LTX-2.5 DFR detailing IC-LoRA slot.
pub fn is_ltx25_detailing_slot(slot: &str) -> bool {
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

/// Returns `true` when an adapter label or metadata identifies an LTX-2.5 IC-LoRA.
pub fn is_ic_lora_adapter(label: &str, meta: Ltx25IcLoraMetadata) -> bool {
    if meta.reference_downscale_factor > 1 || meta.reference_temporal_scale_factor > 1 {
        return true;
    }
    let lower = label.to_ascii_lowercase();
    lower.contains("ic-lora") || lower.contains("ic_lora") || lower.contains("iclora")
}

/// Concatenate two [`LoraSet`]s into a combined runtime adapter set.
pub fn compose_lora_sets(base: &LoraSet, extra: &LoraSet) -> Arc<LoraSet> {
    if extra.is_empty() {
        return Arc::new(base.clone());
    }
    let mut combined = base.clone();
    for ad in extra.adapters() {
        combined.push(ad.clone());
    }
    Arc::new(combined)
}

/// Build the canonical `TextEncodeRequest` for LTX-2.5's 49-layer Gemma prompt encoder
/// (`all_layers_count = num_transformer_layers`, `packing = "gemma_interleaved"`,
/// `add_special_tokens = true`, `parse_special = true`, `max_tokens = 1024`).
pub fn ltx25_text_encode_request(
    prompt: &str,
    num_transformer_layers: usize,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(prompt, LTX25_GEMMA_MAX_TOKENS)
        .with_all_layers_count(num_transformer_layers)
        .with_packing("gemma_interleaved")
        .with_chat_template_tokens(true, true);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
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
/// `LTX2Pipeline._get_gemma_prompt_embeds` (`padding="max_length", max_sequence_length=1024`).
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
    clamped
        .div_ceil(reg_align)
        .saturating_mul(reg_align)
        .min(aligned_max)
}

/// Left-pad (or truncate) Gemma extracted BF16 hidden states and attention mask to `target_seq_len`,
/// matching Diffusers `tokenizer.padding_side = "left"`.
pub fn left_pad_ltx25_hidden_states(
    hidden_states_bf16: &[u8],
    seq_len: usize,
    hidden_dim: usize,
    attention_mask: Option<&[u8]>,
    target_seq_len: usize,
) -> Result<(Vec<u8>, Vec<bool>, usize)> {
    if seq_len == 0 || hidden_dim == 0 || target_seq_len == 0 {
        return Err(ModelError::InvalidInput(format!(
            "invalid LTX-2.5 Gemma hidden-state padding dims: seq_len={seq_len}, hidden_dim={hidden_dim}, target_seq_len={target_seq_len}"
        )));
    }
    let row_bytes = hidden_dim
        .checked_mul(2)
        .ok_or_else(|| ModelError::InvalidInput("LTX-2.5 hidden_dim BF16 width overflow".into()))?;
    let expected_bytes = seq_len
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::InvalidInput("LTX-2.5 hidden_states byte len overflow".into()))?;
    if hidden_states_bf16.len() != expected_bytes {
        return Err(ModelError::InvalidInput(format!(
            "LTX-2.5 Gemma hidden_states_bf16 byte len ({}) != seq_len ({seq_len}) * hidden_dim ({hidden_dim}) * 2 ({expected_bytes})",
            hidden_states_bf16.len()
        )));
    }
    let raw_mask: Vec<bool> = match attention_mask {
        Some(mask) => {
            if mask.len() != seq_len {
                return Err(ModelError::InvalidInput(format!(
                    "LTX-2.5 Gemma attention_mask length ({}) != seq_len ({seq_len})",
                    mask.len()
                )));
            }
            mask.iter().map(|&b| b != 0).collect()
        }
        None => vec![true; seq_len],
    };

    if seq_len == target_seq_len {
        return Ok((hidden_states_bf16.to_vec(), raw_mask, target_seq_len));
    }
    if seq_len > target_seq_len {
        let keep_bytes = target_seq_len * row_bytes;
        return Ok((
            hidden_states_bf16[..keep_bytes].to_vec(),
            raw_mask[..target_seq_len].to_vec(),
            target_seq_len,
        ));
    }

    let pad_len = target_seq_len - seq_len;
    let total_bytes = target_seq_len.checked_mul(row_bytes).ok_or_else(|| {
        ModelError::InvalidInput("LTX-2.5 padded hidden_states byte length overflow".into())
    })?;
    let pad_bytes = pad_len * row_bytes;
    let mut padded_bf16 = vec![0u8; total_bytes];
    padded_bf16[pad_bytes..].copy_from_slice(hidden_states_bf16);

    let mut padded_mask = Vec::with_capacity(target_seq_len);
    padded_mask.resize(pad_len, false);
    padded_mask.extend_from_slice(&raw_mask);
    Ok((padded_bf16, padded_mask, target_seq_len))
}

/// Which modality or modalities `ltx-2.5/retake` regenerates inside `[start_s, end_s)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ltx25RedoMode {
    Both,
    Sound,
    Video,
}

impl Ltx25RedoMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "both" => Ok(Self::Both),
            "sound" | "audio" => Ok(Self::Sound),
            "video" | "picture" => Ok(Self::Video),
            other => Err(ModelError::InvalidInput(format!(
                "unsupported LTX-2.5 retake `redo` {other:?} (expected `both`, `sound`, or `video`)"
            ))),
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

/// Single-source-of-truth typed wire inputs for `ltx-2.5/generate`, flattening
/// [`cozy_model_catalog::models::ltx_2_5::GenerateInput`] plus runtime canvas/keyframe/A2Vid/IC-LoRA/DFR controls.
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "LTX-2.5 Distilled two-stage audio-video generation, DFR 1080p/4K, A2Vid, IC-LoRA, keyframes, and pickup continuation.",
    retired(
        "steps" => "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`",
        "num_inference_steps" => "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`"
    )
)]
pub struct Ltx25GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub negative_prompt: Option<String>,
    pub keyframes: Option<Vec<Value>>,
    #[cozy(range(9..=481))]
    pub num_frames: Option<i64>,
    #[cozy(gt = 0.0, le = 120.0)]
    pub fps: Option<f64>,
    #[cozy(range(32..=4096))]
    pub width: Option<i64>,
    #[cozy(range(32..=4096))]
    pub height: Option<i64>,
    #[cozy(default = 0.0, ge = 0.0)]
    pub audio_start_time: f64,
    #[cozy(gt = 0.0, le = 20.0)]
    pub audio_max_duration: Option<f64>,
    pub refine_audio: Option<bool>,
    #[cozy(default = 1.0, range(0.0..=1.0))]
    pub video_conditioning_strength: f64,
    #[cozy(default = 1.0, range(0.0..=1.0))]
    pub conditioning_attention_strength: f64,
    #[cozy(range(1..=8))]
    pub reference_downscale_factor: Option<i64>,
    #[cozy(range(1..=8))]
    pub reference_temporal_scale_factor: Option<i64>,
    #[cozy(default = false)]
    pub stage_2_ic_lora: bool,
    #[cozy(choices(1, 2))]
    pub spatial_upscalings: Option<i64>,
}

/// Single-source-of-truth typed wire inputs for `ltx-2.5/retake`, flattening
/// [`cozy_model_catalog::models::ltx_2_5::RetakeInput`].
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "retake",
    summary = "Regenerate a temporal span of a take with surrounding frames and audio held as context.",
    retired(
        "steps" => "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`",
        "num_inference_steps" => "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`"
    )
)]
pub struct Ltx25RetakeInputs {
    #[cozy(flatten)]
    pub catalog: RetakeInput,
    pub negative_prompt: Option<String>,
}

#[derive(Debug, Clone)]
struct Ltx25KeyframeSpec {
    image: StagedMedia,
    frame_idx: i32,
    strength: f32,
    replace_in_place: bool,
}

#[derive(Debug, Clone)]
struct Ltx25RetakeSpec {
    video: StagedMedia,
    start_s: f64,
    end_s: f64,
    redo: Ltx25RedoMode,
}

#[derive(Debug, Clone)]
struct Ltx25PickupSpec {
    take: StagedMedia,
    out_frame: u32,
}

#[derive(Debug, Clone)]
struct NormalizedLtx25Request {
    prompt: String,
    width: u32,
    height: u32,
    num_frames: u32,
    explicit_frame_count: bool,
    fps: f64,
    seed: u64,
    decode_audio: bool,
    first_frame: Option<StagedMedia>,
    last_frame: Option<StagedMedia>,
    keyframes: Vec<Ltx25KeyframeSpec>,
    audio_input: Option<StagedMedia>,
    audio_start_time: f64,
    audio_max_duration: Option<f64>,
    refine_audio: bool,
    video_input: Option<StagedMedia>,
    video_conditioning_strength: f32,
    conditioning_attention_strength: f32,
    reference_downscale_factor: Option<u32>,
    reference_temporal_scale_factor: Option<u32>,
    stage_2_ic_lora: bool,
    dfr: bool,
    spatial_upscalings: u32,
    aspect_ratio: Option<String>,
    resolution: Ltx25Resolution,
    explicit_dimensions: bool,
    retake: Option<Ltx25RetakeSpec>,
    pickup: Option<Ltx25PickupSpec>,
    adjustments: Vec<Value>,
}

fn normalize_prompt_field(
    obj: &mut serde_json::Map<String, Value>,
    field: &str,
) -> Result<()> {
    let Some(val) = obj.get(field).cloned() else {
        return Ok(());
    };
    match val {
        Value::Null => {
            obj.insert(field.to_owned(), Value::String(String::new()));
            Ok(())
        }
        Value::String(_) => Ok(()),
        Value::Object(ref map) => {
            let text = match map.get("text") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(_) => {
                    return Err(ModelError::InvalidInput(format!(
                        "`{field}.text` must be a string"
                    )));
                }
            };
            obj.insert(field.to_owned(), Value::String(text));
            Ok(())
        }
        other => Err(ModelError::InvalidInput(format!(
            "`{field}` must be a string or structured prompt object, got {other}"
        ))),
    }
}

fn normalize_wire_payload(mut payload: Value) -> Result<(Value, bool, bool)> {
    if payload.is_null() {
        payload = json!({});
    }
    let Some(obj) = payload.as_object_mut() else {
        return Err(ModelError::InvalidInput(
            "LTX-2.5 request payload must be a JSON object".into(),
        ));
    };
    normalize_prompt_field(obj, "prompt")?;
    normalize_prompt_field(obj, "instructions")?;
    normalize_prompt_field(obj, "negative_prompt")?;

    let explicit_dfr_present = obj.get("dfr").is_some_and(|v| !v.is_null());
    let explicit_duration_present = obj.get("duration_s").is_some_and(|v| !v.is_null())
        || obj.get("duration").is_some_and(|v| !v.is_null());

    // Normalize legacy resolution aliases before strict choice check.
    if let Some(res_val) = obj.get("resolution").and_then(Value::as_str) {
        let canonical = match res_val {
            "" | "fhd" | "1080p" => Some("1080p"),
            "hd" | "720p" => Some("720p"),
            "4k" | "4K" | "uhd" | "UHD" => Some("4k"),
            _ => None,
        };
        if let Some(c) = canonical {
            obj.insert("resolution".to_owned(), Value::String(c.to_owned()));
        }
    }

    // Normalize legacy redo aliases before strict choice check.
    if let Some(redo_val) = obj.get("redo").and_then(Value::as_str) {
        let canonical = match redo_val.trim().to_ascii_lowercase().as_str() {
            "" | "both" => Some("both"),
            "sound" | "audio" => Some("sound"),
            "video" | "picture" => Some("video"),
            _ => None,
        };
        if let Some(c) = canonical {
            obj.insert("redo".to_owned(), Value::String(c.to_owned()));
        }
    }

    // Normalize empty string aspect_ratio to null.
    if obj
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().is_empty())
    {
        obj.insert("aspect_ratio".to_owned(), Value::Null);
    }

    Ok((payload, explicit_dfr_present, explicit_duration_present))
}

fn reject_non_empty_negative_prompt(neg: Option<String>) -> Result<()> {
    if let Some(ref s) = neg
        && !s.trim().is_empty()
    {
        return Err(ModelError::InvalidInput(
            "LTX-2.5 is a CFG-free distilled model and does not support `negative_prompt`".into(),
        ));
    }
    Ok(())
}

fn parse_keyframes_value(raw: Option<Vec<Value>>) -> Result<Vec<Ltx25KeyframeSpec>> {
    let Some(arr) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.into_iter().enumerate() {
        let mut kf_obj = match item {
            Value::Object(m) => m,
            _ => {
                return Err(ModelError::InvalidInput(format!(
                    "`keyframes[{idx}]` must be a JSON object"
                )));
            }
        };
        let img_val = kf_obj
            .remove("image")
            .or_else(|| kf_obj.remove("frame"))
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("`keyframes[{idx}]` is missing required `image`"))
            })?;
        let image = StagedMedia::from_wire_value(&format!("keyframes.{idx}.image"), img_val)?;
        let frame_idx = kf_obj
            .remove("frame_idx")
            .or_else(|| kf_obj.remove("frame_index"))
            .or_else(|| kf_obj.remove("index"))
            .and_then(|v| v.as_i64())
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "`keyframes[{idx}].frame_idx` must be an integer frame index"
                ))
            })?;
        let strength = match kf_obj.remove("strength").filter(|v| !v.is_null()) {
            None => 1.0_f32,
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "`keyframes[{idx}].strength` must be a number in [0, 1]"
                    ))
                })? as f32;
                if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                    return Err(ModelError::InvalidInput(format!(
                        "`keyframes[{idx}].strength` ({s}) must be finite in [0.0, 1.0]"
                    )));
                }
                s
            }
        };
        let replace_in_place = kf_obj
            .remove("replace_in_place")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        out.push(Ltx25KeyframeSpec {
            image,
            frame_idx,
            strength,
            replace_in_place,
        });
    }
    Ok(out)
}

fn parse_pickup_value(raw: Option<Value>) -> Result<Option<Ltx25PickupSpec>> {
    let Some(val) = raw.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let mut pobj = match val {
        Value::Object(m) => m,
        _ => {
            return Err(ModelError::InvalidInput(
                "LTX-2.5 `pickup` must be an object `{ take, out_frame }`".into(),
            ));
        }
    };
    let take_val = pobj
        .remove("take")
        .filter(|v| !v.is_null())
        .ok_or_else(|| ModelError::InvalidInput("LTX-2.5 `pickup.take` is required".into()))?;
    let take = StagedMedia::from_wire_value("pickup.take", take_val)?;
    let out_frame = pobj
        .remove("out_frame")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n >= 1)
        .ok_or_else(|| {
            ModelError::InvalidInput(
                "LTX-2.5 `pickup.out_frame` must be an integer >= 1 (at least one carried take frame)"
                    .into(),
            )
        })?;
    Ok(Some(Ltx25PickupSpec { take, out_frame }))
}

fn consume_generate_inputs(
    inputs: Ltx25GenerateInputs,
    explicit_dfr_present: bool,
    explicit_duration_present: bool,
) -> Result<NormalizedLtx25Request> {
    let Ltx25GenerateInputsFields {
        catalog,
        negative_prompt,
        keyframes,
        num_frames,
        fps,
        width,
        height,
        audio_start_time,
        audio_max_duration,
        refine_audio,
        video_conditioning_strength,
        conditioning_attention_strength,
        reference_downscale_factor,
        reference_temporal_scale_factor,
        stage_2_ic_lora,
        spatial_upscalings,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        first_frame,
        last_frame,
        duration_s,
        resolution,
        aspect_ratio,
        seed,
        audio,
        audio_input,
        video_input,
        dfr,
        pickup,
    } = catalog.into_fields();

    reject_non_empty_negative_prompt(negative_prompt)?;

    let parsed_resolution = match resolution.as_str() {
        "720p" => Ltx25Resolution::P720,
        "1080p" => Ltx25Resolution::P1080,
        "4k" => Ltx25Resolution::P4K,
        other => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported LTX-2.5 `resolution` {other:?} (expected `720p`, `1080p`, or `4k`)"
            )));
        }
    };
    let spatial_upscalings = match spatial_upscalings {
        Some(n) => n as u32,
        None if parsed_resolution == Ltx25Resolution::P4K => 2,
        None => 1,
    };
    let effective_dfr = if explicit_dfr_present {
        if !dfr && spatial_upscalings == 2 {
            return Err(ModelError::InvalidInput(
                "LTX-2.5 4K (`spatial_upscalings=2`) requires `dfr: true`".into(),
            ));
        }
        dfr
    } else {
        dfr || spatial_upscalings == 2 || parsed_resolution == Ltx25Resolution::P4K
    };

    let pickup = parse_pickup_value(pickup)?;
    if pickup.is_some() && last_frame.is_some() {
        return Err(ModelError::InvalidInput(
            "LTX-2.5 `pickup` continuation does not support `last_frame` conditioning; \
             remove `last_frame` or run standard `generate` without `pickup`"
                .into(),
        ));
    }
    let keyframes = parse_keyframes_value(keyframes)?;

    let (aspect_pair, aspect_str) = match aspect_ratio {
        Some(ar) => (
            Some((ar.width_part(), ar.height_part())),
            Some(format!("{}:{}", ar.width_part(), ar.height_part())),
        ),
        None => (None, None),
    };
    let (default_w, default_h) = resolve_canvas_dimensions(parsed_resolution, aspect_pair, None);
    let explicit_dimensions = width.is_some() || height.is_some() || aspect_pair.is_some();
    let required_align = if effective_dfr && spatial_upscalings == 2 {
        Ltx25Resolution::P4K.spatial_align()
    } else {
        LTX25_TWO_STAGE_SPATIAL_ALIGN
    };
    let mut adjustments = Vec::new();
    let (resolved_w, resolved_h) = if width.is_some() || height.is_some() {
        let rule = strassen_media::fit::SizeRule::new(required_align, required_align, 4096);
        let (w, h, warn) = rule.snap_explicit_size(
            width.map_or(u64::from(default_w), |v| v as u64),
            height.map_or(u64::from(default_h), |v| v as u64),
        );
        if let Some(msg) = warn {
            tracing::warn!(model = "ltx-2.5", "{msg}");
            adjustments.push(json!({ "kind": "clamped", "field": "dimensions", "message": msg }));
        }
        (w, h)
    } else {
        (default_w, default_h)
    };

    let fps = fps.unwrap_or(LTX25_FPS);
    let (resolved_frames, explicit_frame_count) = if let Some(nf) = num_frames {
        (Ltx25LatentGrid::snap_frames_up(nf as u32), true)
    } else {
        if !duration_s.is_finite()
            || duration_s < LTX25_MIN_DURATION_SECS
            || duration_s > LTX25_MAX_DURATION_SECS
        {
            return Err(ModelError::InvalidInput(format!(
                "LTX-2.5 `duration` ({duration_s}s) must be within {LTX25_MIN_DURATION_SECS}..={LTX25_MAX_DURATION_SECS}s"
            )));
        }
        (
            snap_duration_frames(duration_s, fps),
            explicit_duration_present,
        )
    };

    let refine_audio = refine_audio.unwrap_or(audio_input.is_none());

    Ok(NormalizedLtx25Request {
        prompt,
        width: resolved_w,
        height: resolved_h,
        num_frames: resolved_frames,
        explicit_frame_count,
        fps,
        seed: seed.unwrap_or(42),
        decode_audio: audio,
        first_frame,
        last_frame,
        keyframes,
        audio_input,
        audio_start_time,
        audio_max_duration,
        refine_audio,
        video_input,
        video_conditioning_strength: video_conditioning_strength as f32,
        conditioning_attention_strength: conditioning_attention_strength as f32,
        reference_downscale_factor: reference_downscale_factor.map(|v| v as u32),
        reference_temporal_scale_factor: reference_temporal_scale_factor.map(|v| v as u32),
        stage_2_ic_lora,
        dfr: effective_dfr,
        spatial_upscalings,
        aspect_ratio: aspect_str,
        resolution: parsed_resolution,
        explicit_dimensions,
        retake: None,
        pickup,
        adjustments,
    })
}

fn consume_retake_inputs(inputs: Ltx25RetakeInputs) -> Result<NormalizedLtx25Request> {
    let Ltx25RetakeInputsFields {
        catalog,
        negative_prompt,
    } = inputs.into_fields();
    let RetakeInputFields {
        video,
        start_s,
        end_s,
        prompt,
        redo,
        seed,
    } = catalog.into_fields();

    reject_non_empty_negative_prompt(negative_prompt)?;
    if !start_s.is_finite() || !end_s.is_finite() || start_s < 0.0 || end_s <= start_s {
        return Err(ModelError::InvalidInput(format!(
            "LTX-2.5 `retake` range [{start_s}, {end_s}] must be finite with 0 <= start_s < end_s"
        )));
    }
    let redo_mode = Ltx25RedoMode::parse(&redo)?;
    let (default_w, default_h) = resolve_canvas_dimensions(Ltx25Resolution::P1080, None, None);

    Ok(NormalizedLtx25Request {
        prompt,
        width: default_w,
        height: default_h,
        num_frames: snap_duration_frames(5.0, LTX25_FPS),
        explicit_frame_count: false,
        fps: LTX25_FPS,
        seed: seed.unwrap_or(42),
        decode_audio: true,
        first_frame: None,
        last_frame: None,
        keyframes: Vec::new(),
        audio_input: None,
        audio_start_time: 0.0,
        audio_max_duration: None,
        refine_audio: true,
        video_input: None,
        video_conditioning_strength: 1.0,
        conditioning_attention_strength: 1.0,
        reference_downscale_factor: None,
        reference_temporal_scale_factor: None,
        stage_2_ic_lora: false,
        dfr: false,
        spatial_upscalings: 1,
        aspect_ratio: None,
        resolution: Ltx25Resolution::P1080,
        explicit_dimensions: false,
        retake: Some(Ltx25RetakeSpec {
            video,
            start_s,
            end_s,
            redo: redo_mode,
        }),
        pickup: None,
        adjustments: Vec::new(),
    })
}

fn build_prepared_invocation(
    entrypoint: &str,
    req: NormalizedLtx25Request,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::new();
    let mode = if req.retake.is_some() {
        "retake"
    } else if req.pickup.is_some() {
        "pickup"
    } else {
        "generate"
    };
    features.insert("mode".into(), Value::from(mode));
    features.insert("width".into(), Value::from(req.width));
    features.insert("height".into(), Value::from(req.height));
    features.insert("num_frames".into(), Value::from(req.num_frames));
    features.insert("fps".into(), Value::from(req.fps));
    features.insert("seed".into(), Value::from(req.seed));
    features.insert("i2v".into(), Value::from(req.first_frame.is_some()));
    features.insert("last_frame".into(), Value::from(req.last_frame.is_some()));
    features.insert(
        "keyframe_count".into(),
        Value::from(req.keyframes.len() as u64),
    );
    features.insert("a2vid".into(), Value::from(req.audio_input.is_some()));
    features.insert("ic_lora_video".into(), Value::from(req.video_input.is_some()));
    features.insert("dfr".into(), Value::from(req.dfr));
    features.insert(
        "spatial_upscalings".into(),
        Value::from(req.spatial_upscalings),
    );
    features.insert("audio".into(), Value::from(req.decode_audio));
    if let Some(ref ret) = req.retake {
        features.insert("retake_start_s".into(), Value::from(ret.start_s));
        features.insert("retake_end_s".into(), Value::from(ret.end_s));
        features.insert("retake_redo".into(), Value::from(ret.redo.as_str()));
    }
    if let Some(ref pick) = req.pickup {
        features.insert("pickup_out_frame".into(), Value::from(pick.out_frame));
    }
    if let Some(ref ar) = req.aspect_ratio {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref res_mode) = meta.residency_mode {
        features.insert("residency_mode".into(), res_mode.clone());
    }

    let ref_count = u32::from(req.first_frame.is_some())
        + u32::from(req.last_frame.is_some())
        + (req.keyframes.len() as u32)
        + u32::from(req.video_input.is_some());
    let geometry = Some(
        DenoiseGeometry::video(req.width, req.height, req.num_frames)
            .with_reference_tokens(ref_count),
    );
    let text_pre_encode = Some(ltx25_text_encode_request(
        &req.prompt,
        LTX25_GEMMA_NUM_LAYERS,
        None,
    ));
    let adjustments = req.adjustments.clone();

    PreparedInvocation {
        entrypoint: entrypoint.to_owned(),
        request: Box::new(req),
        features,
        geometry,
        adjustments,
        text_pre_encode,
        turbo: false,
        variant_override: None,
        lora_activations: BTreeMap::new(),
        session_key_tags: BTreeMap::new(),
    }
}

/// Build a Stage-1 [`DryRunTape`] (`cr-415`) capturing LTX-2.5's exact two-stage (Stage 1 ->
/// Latent 2× Upsampler -> Stage 2) + optional 4K DFR spatial epilogue + 3D Video VAE tiled decode
/// + Audio VAE / BigVGAN BWE 48 kHz vocoder dynamic geometry with zero hand-rolled VRAM formulas.
#[allow(clippy::too_many_arguments)]
pub fn build_ltx25_dry_run_tape(
    width: u32,
    height: u32,
    num_frames: u32,
    fps: f64,
    decode_audio: bool,
    dfr: bool,
    spatial_upscalings: u32,
    world_size: usize,
    dtype: DType,
) -> Result<DryRunTape> {
    let ranks = world_size.max(1);
    let elem_bytes = dtype.byte_size() as u64;
    let spatial_div = if dfr { 1u32 << spatial_upscalings } else { 2 };
    let s1_w = (width / spatial_div).max(LTX25_VAE_SPATIAL_STRIDE);
    let s1_h = (height / spatial_div).max(LTX25_VAE_SPATIAL_STRIDE);
    let s2_w = if dfr && spatial_upscalings == 2 {
        (width / 2).max(LTX25_VAE_SPATIAL_STRIDE)
    } else {
        width
    };
    let s2_h = if dfr && spatial_upscalings == 2 {
        (height / 2).max(LTX25_VAE_SPATIAL_STRIDE)
    } else {
        height
    };

    let s1_grid = Ltx25LatentGrid::from_pixels(num_frames, s1_h, s1_w, fps)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let s2_grid = Ltx25LatentGrid::from_pixels(num_frames, s2_h, s2_w, fps)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    let a_tokens = if decode_audio {
        s1_grid.audio_tokens()
    } else {
        0
    };
    let s1_v_shape = vec![
        1,
        128,
        s1_grid.latent_frames,
        s1_grid.latent_height,
        s1_grid.latent_width,
    ];
    let s2_v_shape = vec![
        1,
        128,
        s2_grid.latent_frames,
        s2_grid.latent_height,
        s2_grid.latent_width,
    ];
    let a_shape = vec![1, 8, a_tokens.max(1), 16];

    let mut tape = DryRunTape::new("ltx25_two_stage_av");

    // Op 0: Gemma-4 49-layer text connectors projection -> video/audio text streams.
    let op_conn = tape.record_op(TapeOp::new(
        "text_connectors_project",
        vec![vec![1, LTX25_GEMMA_MAX_TOKENS, 3840 * 49]],
        vec![
            vec![1, LTX25_GEMMA_MAX_TOKENS, 4096],
            vec![1, LTX25_GEMMA_MAX_TOKENS, 2048],
        ],
        dtype,
    ));

    // Op 1: Stage 1 dual-stream AV DiT denoising step.
    let op_s1 = tape.record_op(
        TapeOp::new(
            "stage1_dit_av_step",
            vec![s1_v_shape.clone(), a_shape.clone()],
            vec![s1_v_shape.clone(), a_shape.clone()],
            dtype,
        )
        .with_vendor_plan(format!(
            "sdpa_ltx_s1_v{}_a{}_r{}",
            s1_grid.video_tokens(),
            a_tokens,
            ranks
        )),
    );

    // Op 2: 2x Spatial Latent Upsampler (Stage 1 -> Stage 2 dynamic geometry transition).
    let s2_token_bytes = (s2_grid.video_tokens() as u64)
        .saturating_mul(4096)
        .saturating_mul(elem_bytes);
    let op_up = tape.record_op(
        TapeOp::new(
            "latent_upsampler_2x",
            vec![s1_v_shape],
            vec![s2_v_shape.clone()],
            dtype,
        )
        .with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: if dfr {
                format!("dfr_stage2_upscale_x{spatial_upscalings}")
            } else {
                "two_stage_2x_refine".to_owned()
            },
            transition_step: 1,
            worst_case_batch: 1,
            extra_bytes: s2_token_bytes,
        })
        .with_release_after(op_s1 + 2),
    );

    // Op 3: Stage 2 high-res refine DiT (+ optional 4K DFR spatially-tiled epilogue bound).
    let mut s2_op = TapeOp::new(
        "stage2_dit_av_refine",
        vec![s2_v_shape.clone(), a_shape.clone()],
        vec![s2_v_shape.clone(), a_shape.clone()],
        dtype,
    )
    .with_vendor_plan(format!(
        "sdpa_ltx_s2_v{}_a{}_r{}",
        s2_grid.video_tokens(),
        a_tokens,
        ranks
    ))
    .with_release_after(op_up + 2);
    if dfr && spatial_upscalings == 2 {
        let ep_grid = Ltx25LatentGrid::from_pixels(num_frames, height, width, fps)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let ep_tile_bytes = ((ep_grid.video_tokens() / 4).max(1) as u64)
            .saturating_mul(4096)
            .saturating_mul(elem_bytes);
        s2_op = s2_op.with_dynamic_bound(DynamicBound::TilePlanBound {
            max_tiles: 4,
            tile_activation_bytes: ep_tile_bytes,
            spatial_overlap_bytes: ep_tile_bytes / 4,
        });
    }
    let op_s2 = tape.record_op(s2_op);

    // Op 4: 3D Video VAE tiled spatial/temporal decode.
    let vae_tile_bytes =
        ((s2_grid.latent_frames.min(4) * s2_grid.latent_height * s2_grid.latent_width * 128) as u64)
            .saturating_mul(elem_bytes);
    let op_vvae = tape.record_op(
        TapeOp::new(
            "ltx2_3d_video_vae_decode",
            vec![s2_v_shape],
            vec![vec![1, 3, num_frames as usize, height as usize, width as usize]],
            dtype,
        )
        .with_dynamic_bound(DynamicBound::TilePlanBound {
            max_tiles: s2_grid.latent_frames.div_ceil(4).max(1),
            tile_activation_bytes: vae_tile_bytes,
            spatial_overlap_bytes: vae_tile_bytes / 4,
        })
        .with_release_after(op_s2 + 1),
    );

    // Op 5: Audio VAE + BigVGAN BWE 48 kHz vocoder decode.
    if decode_audio {
        let out_samples =
            ((f64::from(num_frames) / fps.max(1.0)) * f64::from(LTX25_VOCODER_OUTPUT_SAMPLE_RATE))
                .round() as usize;
        tape.record_op(
            TapeOp::new(
                "audio_vae_bigvgan_bwe_48k",
                vec![a_shape],
                vec![vec![1, 2, out_samples.max(1)]],
                DType::F32,
            )
            .with_release_after(op_vvae + 1),
        );
    }

    let lat_bytes = ((s2_grid.video_tokens() * 128 + a_tokens * 128) as u64) * 4;
    tape.record_transfer("gemma_text_h2d", 64 * 1024 * 1024, op_conn, op_s1);
    tape.set_persistent_bytes(lat_bytes);
    if ranks > 1 {
        let per_rank = ((s2_grid.video_tokens() / ranks.max(1)) as u64)
            .saturating_mul(4096)
            .saturating_mul(elem_bytes);
        tape.set_collective_bytes_per_rank(vec![per_rank; ranks]);
    }
    Ok(tape)
}

/// Build a structural [`GraphKey`] (`cr-416`) that automatically invalidates across stage
/// (`"stage1"` / `"stage2"` / `"dfr_epilogue"` / `"canvas"`), resolution, frame count, audio
/// toggle, keyframe / reference-video conditioning tokens, LoRA epoch, world ranks, and dtype.
#[allow(clippy::too_many_arguments)]
pub fn build_ltx25_graph_key(
    model_instance_id: u64,
    block_idx: usize,
    phase: u16,
    stage: &str,
    width: u32,
    height: u32,
    num_frames: u32,
    decode_audio: bool,
    keyframe_count: usize,
    has_ref_video: bool,
    lora_epoch: u64,
    ordered_ranks: &[u32],
    dtype: DType,
) -> Result<GraphKey> {
    let grid = Ltx25LatentGrid::from_pixels(num_frames, height, width, LTX25_FPS)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let a_tokens = if decode_audio { grid.audio_tokens() } else { 0 };
    let regime = ExecutionRegime::new(format!(
        "ltx25:{stage}:audio={decode_audio}:kf={keyframe_count}:refv={has_ref_video}"
    ))
    .with_segments(vec![
        RefSegmentMeta {
            role_tag: 0x5649_4430, // "VID0"
            token_len: grid.video_tokens(),
            start_offset: 0,
        },
        RefSegmentMeta {
            role_tag: 0x4155_4430, // "AUD0"
            token_len: a_tokens,
            start_offset: keyframe_count,
        },
    ]);
    let vid_sig = TensorSig::from_contiguous(&[1, grid.video_tokens().max(1), 128], dtype, 0)?;
    Ok(GraphKey::builder(block_idx, phase)
        .model_instance_id(model_instance_id)
        .regime(&regime)
        .lora_epoch(lora_epoch)
        .comm(0, ordered_ranks.to_vec())
        .io_sigs(vec![vid_sig])
        .captured_scalars_f32(&[
            width as f32,
            height as f32,
            num_frames as f32,
            if decode_audio { 1.0 } else { 0.0 },
            keyframe_count as f32,
            if has_ref_video { 1.0 } else { 0.0 },
        ])
        .build())
}

fn ffmpeg_safe_file_arg(path: &Path) -> String {
    let s = path.to_string_lossy();
    if s.starts_with('-') {
        format!("file:{s}")
    } else {
        s.into_owned()
    }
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
        return Err(ModelError::InvalidInput(format!(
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
    let t = if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, num_frames, h, w])?
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, num_frames, h, w])?
    };
    Ok(t)
}

fn prepare_conditioning_still_tensor(
    ctx: &StepCtx,
    irgb: &[u8],
    iw: u32,
    ih: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Tensor> {
    let covered = strassen_media::fit::cover(irgb, iw, ih, dst_w, dst_h).map_err(ModelError::Media)?;
    let crf_rgb = strassen_media::apply_image_conditioning_crf_rgb8(
        &covered,
        dst_w,
        dst_h,
        LTX25_IMAGE_CONDITIONING_CRF,
    )
    .map_err(ModelError::Media)?;
    rgb8_frames_to_5d_tensor(ctx, &crf_rgb, 1, dst_w, dst_h)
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
pub fn decode_ltx25_audio_input(
    path: &Path,
    start_secs: f64,
    max_duration_secs: Option<f64>,
) -> Result<(Vec<f32>, usize, u32)> {
    let raw_bytes = fs::read(path).map_err(|e| {
        ModelError::InvalidInput(format!(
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
            return Err(ModelError::InvalidInput(format!(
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
    let file_arg = ffmpeg_safe_file_arg(path);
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
        ModelError::Execution(format!(
            "failed to invoke ffmpeg for LTX-2.5 audio_input {}: {e}",
            path.display()
        ))
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(ModelError::Execution(format!(
            "ffmpeg audio decode failed for {} ({}): {}",
            path.display(),
            out.status,
            stderr.trim()
        )));
    }
    let raw = out.stdout;
    let sample_count = raw.len() / 8;
    if sample_count == 0 {
        return Err(ModelError::InvalidInput(format!(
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
    let decoded =
        Mp4Reader::read_video_frames_rgb8(path, 0, Some(target_frames as usize)).map_err(|e| {
            ModelError::Execution(format!(
                "failed to decode LTX-2.5 video_input {}: {e}",
                path.display()
            ))
        })?;
    if decoded.frame_count == 0 {
        return Err(ModelError::InvalidInput(format!(
            "LTX-2.5 video_input {} contained 0 frames",
            path.display()
        )));
    }
    let indices = temporal_subsample_video_frames(decoded.frame_count, temporal_scale_factor);
    let src_frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
    let mut resized_all =
        Vec::with_capacity(indices.len() * (dst_w as usize) * (dst_h as usize) * 3);
    for idx in &indices {
        let start = idx * src_frame_bytes;
        let frame_rgb = &decoded.data[start..start + src_frame_bytes];
        let resized =
            strassen_media::fit::cover(frame_rgb, decoded.width, decoded.height, dst_w, dst_h)
                .map_err(ModelError::Media)?;
        resized_all.extend_from_slice(&resized);
    }
    rgb8_frames_to_5d_tensor(ctx, &resized_all, indices.len(), dst_w, dst_h)
}

fn decoded_video_f32_to_rgb8_frames(
    decoded: &[f32],
    shape: [usize; 5],
) -> Result<(u32, u32, u32, Vec<u8>)> {
    let [b, c, f, h, w] = shape;
    if b != 1 || c != 3 || f == 0 || h == 0 || w == 0 {
        return Err(ModelError::Execution(format!(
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
                        return Err(ModelError::Execution(format!(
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

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Resolve an exact rational frame rate `(fps_num, fps_den, exact_fps)` for LTX-2.5 MP4 muxing
/// and output metadata so fractional frame rates (e.g. NTSC `23.976` -> `24000/1001`,
/// `29.97` -> `30000/1001`, or arbitrary decimals like `24.5` -> `49/2`) are never rounded to
/// integer during muxing while reporting a mismatched fractional rate in metadata.
fn resolve_ltx25_mux_fps(fps: f64, probe_rational: Option<(u32, u32)>) -> (u32, u32, f64) {
    if let Some((num, den)) = probe_rational
        && num > 0
        && den > 0
    {
        let g = gcd_u32(num, den);
        let (n, d) = (num / g, den / g);
        return (n, d, f64::from(n) / f64::from(d));
    }
    if !fps.is_finite() || fps <= 0.0 {
        return (24, 1, 24.0);
    }
    let rounded = fps.round();
    if (fps - rounded).abs() < 1e-6 {
        let n = (rounded.max(1.0)) as u32;
        return (n, 1, f64::from(n));
    }
    const NTSC_BASES: [u32; 5] = [24, 30, 48, 60, 120];
    for base in NTSC_BASES {
        let num = base * 1000;
        let den = 1001u32;
        let rate = f64::from(num) / f64::from(den);
        if (fps - rate).abs() < 1e-3 {
            return (num, den, rate);
        }
    }
    let den = 1000u32;
    let num = (fps * f64::from(den)).round().max(1.0) as u32;
    let g = gcd_u32(num, den);
    let (n, d) = (num / g, den / g);
    (n, d, f64::from(n) / f64::from(d))
}

fn build_ltx25_mp4_config(
    mp4_path: &Path,
    width: u32,
    height: u32,
    fps_rational: (u32, u32),
    audio_sample_rate: Option<u32>,
) -> Mp4StreamWriterConfig {
    let (fps_num, fps_den) = fps_rational;
    let mut cfg = Mp4StreamWriterConfig::new(mp4_path, width, height).with_preset("ultrafast");
    cfg = if fps_den <= 1 {
        cfg.with_fps(fps_num.max(1))
    } else {
        cfg.with_fps_rational(fps_num.max(1), fps_den)
    };
    cfg.audio = audio_sample_rate.map(|sr| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    cfg
}

fn mux_ltx25_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    fps_rational: (u32, u32),
    num_frames: u32,
    rgb_all: &[u8],
    audio_waveform: Option<(&[f32], [usize; 3], u32)>,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("ltx25_out.mp4");
    let cfg = build_ltx25_mp4_config(
        &mp4_path,
        width,
        height,
        fps_rational,
        audio_waveform.map(|(_, _shape, sr)| sr),
    );
    let mut writer = Mp4StreamWriter::start(cfg)
        .map_err(|e| ModelError::Execution(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_all, num_frames as usize)
        .map_err(|e| ModelError::Execution(format!("MP4 mux video push: {e}")))?;
    if let Some((wav, shape, _sr)) = audio_waveform {
        let channels = shape[1];
        let samples = shape[2];
        if channels == 2 && wav.len() >= 2 * samples {
            let (left, right) = wav[..2 * samples].split_at(samples);
            writer
                .push_audio_stereo_f32(left, right)
                .map_err(|e| ModelError::Execution(format!("MP4 mux audio push: {e}")))?;
        } else if channels == 1 && wav.len() >= samples {
            let mono = &wav[..samples];
            writer
                .push_audio_stereo_f32(mono, mono)
                .map_err(|e| ModelError::Execution(format!("MP4 mux mono audio push: {e}")))?;
        }
    }
    let _summary = writer
        .finish()
        .map_err(|e| ModelError::Execution(format!("MP4 mux finish: {e}")))?;
    fs::read(&mp4_path).map_err(|e| ModelError::Execution(format!("read muxed MP4: {e}")))
}

fn mux_ltx25_sound_retake_mp4(
    work_dir: &Path,
    source_video: &Path,
    audio_stereo: Option<(&[f32], &[f32], u32)>,
) -> Result<Vec<u8>> {
    let Some((left, right, sample_rate)) = audio_stereo else {
        return fs::read(source_video)
            .map_err(|e| ModelError::Execution(format!("read source video: {e}")));
    };
    fs::create_dir_all(work_dir)
        .map_err(|e| ModelError::Execution(format!("create work_dir: {e}")))?;
    let n = left.len().min(right.len());
    let tmp_audio = work_dir.join("ltx25_sound_retake.f32le");
    let mut raw_pcm = Vec::with_capacity(n * 8);
    for i in 0..n {
        let l = if left[i].is_finite() { left[i] } else { 0.0 };
        let r = if right[i].is_finite() { right[i] } else { 0.0 };
        raw_pcm.extend_from_slice(&l.to_le_bytes());
        raw_pcm.extend_from_slice(&r.to_le_bytes());
    }
    fs::write(&tmp_audio, &raw_pcm)
        .map_err(|e| ModelError::Execution(format!("write temp audio: {e}")))?;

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
        ModelError::Execution(format!(
            "failed to invoke ffmpeg for LTX-2.5 sound-only retake stream-copy mux: {e}"
        ))
    })?;
    if !out.status.success() {
        let _ = fs::remove_file(&out_mp4);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(ModelError::Execution(format!(
            "ffmpeg sound-only retake stream-copy mux failed ({}): {}",
            out.status,
            stderr.trim()
        )));
    }
    fs::read(&out_mp4).map_err(|e| ModelError::Execution(format!("read sound retake MP4: {e}")))
}

fn align_ltx25_canvas_side(side: u32) -> u32 {
    ((side / LTX25_VAE_SPATIAL_STRIDE) * LTX25_VAE_SPATIAL_STRIDE).max(LTX25_VAE_SPATIAL_STRIDE)
}

fn encode_canvas_video_latents(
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
    let out = ctx.scope(|s| {
        let pixels = rgb8_frames_to_5d_tensor(s, frames_rgb, num_frames, width, height)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let lat = video_vae
            .encode_unnormalized(s, &pixels, None)
            .map_err(|e| strassen::Error::Config(format!("LTX-2.5 video VAE encode failed: {e}")))?;
        s.to_host_f32(&lat)
    })?;
    Ok(out)
}

fn encode_canvas_audio_latents(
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
        .map_err(|e| strassen::Error::Config(format!("LTX-2.5 audio mel spectrogram failed: {e}")))?;
        let post = audio_vae
            .encode(s, &mel_t)
            .map_err(|e| strassen::Error::Config(format!("LTX-2.5 audio VAE encode failed: {e}")))?;
        let t_lat = post.mode().dim(2)?;
        Ok((t_lat, s.to_host_f32(post.mode())?))
    })?;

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

fn decode_canvas_audio_stereo(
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
            .map_err(|e| strassen::Error::Config(format!("LTX-2.5 audio VAE decode failed: {e}")))?;
        let wav_t = vocoder
            .forward(s, &mel_t)
            .map_err(|e| strassen::Error::Config(format!("LTX-2.5 vocoder failed: {e}")))?;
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
    let start_idx =
        ((start_s.max(0.0) * f64::from(sample_rate)).round() as usize).min(total_samples);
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

fn map_ltx_err(err: Ltx25Error) -> ModelError {
    match err {
        Ltx25Error::Dit(strassen::Error::Cancelled) => ModelError::Cancelled,
        Ltx25Error::Dit(e) => ModelError::Strassen(e),
        Ltx25Error::Config(m) => ModelError::InvalidInput(m),
        other => ModelError::Execution(other.to_string()),
    }
}

fn staged_path<'a>(media: &'a StagedMedia, field: &str) -> Result<&'a Path> {
    media
        .resolved()
        .and_then(|r| r.path.as_deref())
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "LTX-2.5 staged media field `{field}` was not resolved"
            ))
        })
}

fn resolve_work_dir(ctx: &RunCtx<'_>) -> Result<(PathBuf, Option<PathBuf>)> {
    if let Some(dir) = ctx.work_dir() {
        return Ok((dir.to_path_buf(), None));
    }
    let dir = std::env::temp_dir().join(format!(
        "cozy-ltx25-plugin-{}-{}",
        std::process::id(),
        NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir)
        .map_err(|e| ModelError::Execution(format!("create temp work_dir: {e}")))?;
    Ok((dir.clone(), Some(dir)))
}

struct TempDirCleanup(Option<PathBuf>);
impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            let _ = fs::remove_dir_all(p);
        }
    }
}

/// Live [`RunCallbacks`] adapter bridging LTX-2.5's 4 denoise loops directly into
/// [`RunProgressSink`], cooperative cancellation, and Tier-2 [`StepYieldGate`] preemption.
struct RunCtxCallbacks<'a> {
    sink: &'a mut dyn RunProgressSink,
    step_offset: usize,
    total_steps: usize,
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl RunCallbacks for RunCtxCallbacks<'_> {
    fn on_progress(&mut self, step: usize, total_steps: usize, sigma: f64) {
        let done = self.step_offset + step.max(1);
        let total = self.total_steps.max(total_steps).max(done);
        self.sink.on_progress(done, total, Some(sigma));
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }
}

struct OwnedKeyframeTensors {
    frame_idx: i32,
    strength: f32,
    replace_in_place: bool,
    pixels_stage1: Tensor,
    pixels_stage2: Option<Tensor>,
    pixels_epilogue: Option<Tensor>,
}

#[cfg(feature = "cuda")]
fn find_required_companion(
    primary: &Arc<Checkpoint>,
    weights: &WeightSlots,
    slot_keys: &[&str],
    comp_names: &[&str],
    label: &str,
) -> Result<(Arc<Checkpoint>, String)> {
    for &sk in slot_keys {
        if let Some(ckpt) = weights.checkpoint(sk) {
            for &name in comp_names {
                if ckpt.header().component(name).is_some() {
                    return Ok((Arc::clone(ckpt), name.to_owned()));
                }
            }
        }
    }
    for &name in comp_names {
        if primary.header().component(name).is_some() {
            return Ok((Arc::clone(primary), name.to_owned()));
        }
    }
    Err(ModelError::Weights(format!(
        "LTX-2.5 is missing required `{label}` component ({comp_names:?}) in Load.models"
    )))
}

#[cfg(feature = "cuda")]
fn load_ltx25_dit_pipeline(
    engine: Arc<Engine>,
    weights: &WeightSlots,
    use_graphs: bool,
) -> Result<Ltx25Pipeline> {
    let primary = weights
        .checkpoint("transformer")
        .map(Arc::clone)
        .ok_or_else(|| {
            ModelError::Weights(
                "LTX-2.5 requires primary `transformer` checkpoint slot".into(),
            )
        })?;
    let quant_policy = weights
        .resource::<QuantPolicy>(QUANT_POLICY_RESOURCE_KEY)
        .map(|p| (*p).clone())
        .unwrap_or_else(QuantPolicy::auto);
    let dit_comp = primary
        .component("transformer")
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let dit_cfg =
        Ltx25Config::from_component(dit_comp).map_err(|e| ModelError::Weights(e.to_string()))?;
    let dit_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        primary,
        "transformer",
        quant_policy,
    )?
    .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
    let dit_weights = Ltx25Weights::load(&dit_cfg, &dit_loader)?;
    Ok(Ltx25Pipeline::new(engine, dit_weights, use_graphs))
}

fn build_ltx25_follower_weights(
    primary: Arc<Checkpoint>,
    quant_policy: QuantPolicy,
) -> WeightSlots {
    let mut weights = WeightSlots::new();
    weights.insert_checkpoint("transformer", primary, Some("transformer".to_owned()));
    weights.insert_resource(QUANT_POLICY_RESOURCE_KEY, Arc::new(quant_policy));
    weights
}

/// DiT-only follower [`ModelSession`] cached on GPUs `1..P-1` during multi-GPU Ulysses Sequence
/// Parallelism (shares [`load_ltx25_dit_pipeline`] with Rank 0 while omitting connectors,
/// upsampler, Video VAE, Audio VAE, and BigVGAN vocoder).
///
/// Field drop order invariant: `pipeline` drops BEFORE `engine`.
struct Ltx25FollowerSession {
    pipeline: Ltx25Pipeline,
    engine: Arc<Engine>,
}

impl Ltx25FollowerSession {
    fn load(engine: Arc<Engine>, weights: &WeightSlots) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let pipeline = load_ltx25_dit_pipeline(Arc::clone(&engine), weights, false)?;
            Ok(Self { pipeline, engine })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "LTX-2.5 follower loading requires a CUDA build (`ltx-2-5/cuda`)".into(),
            ))
        }
    }
}

impl ModelSession for Ltx25FollowerSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, set: Arc<LoraSet>) -> Result<()> {
        self.pipeline.set_loras(set);
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.pipeline.release_streamed_residency();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct FollowerCancelCallbacks {
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl RunCallbacks for FollowerCancelCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }
}

fn model_err_to_ltx(err: ModelError) -> Ltx25Error {
    match err {
        ModelError::Cancelled => Ltx25Error::Dit(strassen::Error::Cancelled),
        ModelError::Strassen(e) => Ltx25Error::Dit(e),
        ModelError::InvalidInput(m) => Ltx25Error::Config(m),
        other => Ltx25Error::Dit(strassen::Error::Kernel(other.to_string())),
    }
}

/// Multi-rank Ulysses Sequence Parallelism driver for [`Ltx25Pipeline`] built purely on
/// [`strassen_model::UlyssesDriver`] + [`Ltx25Plugin::load_follower_session`].
struct UlyssesLtx25Driver {
    driver: Arc<dyn UlyssesDriver>,
    primary_checkpoint: Arc<Checkpoint>,
    quant_policy: QuantPolicy,
}

impl UlyssesLtx25Driver {
    fn run_multi_rank<T, F0, FF>(
        &self,
        rank0: &mut Ltx25Pipeline,
        cb: &mut dyn RunCallbacks,
        rank0_step: F0,
        follower_step: FF,
    ) -> crate::Result<T>
    where
        F0: FnOnce(&mut Ltx25Pipeline, &mut dyn RunCallbacks) -> crate::Result<T>,
        FF: Fn(&mut Ltx25Pipeline, &mut dyn RunCallbacks) -> crate::Result<()>
            + Send
            + Sync
            + 'static,
    {
        let cancel_flag = cb.cancel_token();
        let yield_gate_f = cb.yield_gate();
        let active_loras = Arc::clone(rank0.loras());
        let driver_f = Arc::clone(&self.driver);
        let primary_f = Arc::clone(&self.primary_checkpoint);
        let f_key_tag = self.primary_checkpoint.id().sha256.clone();
        let driver_qp = self.quant_policy.clone();
        let cancel_for_f = Arc::clone(&cancel_flag);
        let yg_for_f = yield_gate_f.clone();
        let follower_step = Arc::new(follower_step);

        let mut rank0_step_slot = Some(rank0_step);
        let mut rank0_out: Option<T> = None;
        let mut rank0_fn = |_dev0: i32, pg0: Arc<ProcessGroup>| -> Result<()> {
            let step_fn = rank0_step_slot.take().ok_or_else(|| {
                ModelError::Execution("LTX-2.5 rank0 closure invoked more than once".into())
            })?;
            rank0.engine().make_current()?;
            rank0.set_dist(Some(pg0));
            let res = step_fn(rank0, &mut *cb);
            rank0.set_dist(None);
            rank0_out = Some(res.map_err(map_ltx_err)?);
            Ok(())
        };

        let follower_fn = Arc::new(
            move |_rank: usize, f_dev: i32, f_pg: Arc<ProcessGroup>| -> Result<()> {
                let mut build = |f_eng: Arc<Engine>| -> Result<Box<dyn ModelSession>> {
                    let fw = build_ltx25_follower_weights(Arc::clone(&primary_f), driver_qp.clone());
                    Ltx25Plugin::new().load_follower_session(f_eng, &fw)
                };
                let step_ref = Arc::clone(&follower_step);
                let mut run_on_sess = |sess: &mut dyn ModelSession| -> Result<()> {
                    let f_sess = sess
                        .as_any_mut()
                        .downcast_mut::<Ltx25FollowerSession>()
                        .ok_or_else(|| {
                            ModelError::Execution(
                                "expected Ltx25FollowerSession on follower rank".into(),
                            )
                        })?;
                    f_sess.pipeline.set_loras(Arc::clone(&active_loras));
                    f_sess.pipeline.engine().make_current()?;
                    f_sess.pipeline.set_dist(Some(Arc::clone(&f_pg)));
                    let mut f_cb = FollowerCancelCallbacks {
                        cancel: Arc::clone(&cancel_for_f),
                        yield_gate: yg_for_f.clone(),
                    };
                    let res = step_ref(&mut f_sess.pipeline, &mut f_cb);
                    f_sess.pipeline.set_dist(None);
                    f_sess.pipeline.deactivate_plan();
                    f_sess.pipeline.engine().release_ephemeral_buffers();
                    res.map_err(map_ltx_err)
                };
                driver_f.with_follower_session(f_dev, &f_key_tag, &mut build, &mut run_on_sess)
            },
        );

        self.driver
            .run_gang(cancel_flag, yield_gate_f, &mut rank0_fn, follower_fn)
            .map_err(model_err_to_ltx)?;
        rank0_out.ok_or_else(|| {
            Ltx25Error::Dit(strassen::Error::Kernel(
                "LTX-2.5 multi-rank gang completed without rank-0 output".into(),
            ))
        })
    }
}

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
    ) -> crate::Result<MaskedDenoiseOutput> {
        let (mask_f, clean_v_f, clean_a_f, init_v_f, init_a_f, text_v_f, text_a_f, sigmas_f) = (
            mask.clone(),
            clean_video_f32.to_vec(),
            clean_audio_f32.to_vec(),
            initial_video_f32.to_vec(),
            initial_audio_f32.to_vec(),
            text_video_f32.to_vec(),
            text_audio_f32.to_vec(),
            sigmas.to_vec(),
        );
        let (call_qp, call_ap) = (quant_policy.clone(), attn_policy.clone());
        self.run_multi_rank(
            rank0,
            cb,
            |r0, r0_cb| {
                r0.denoise_masked_rank(
                    mask, clean_video_f32, clean_audio_f32, initial_video_f32, initial_audio_f32,
                    text_video_f32, text_audio_f32, text_tokens, sigmas, eta, seed, step_offset,
                    quant_policy, attn_policy, r0_cb,
                )
            },
            move |pipe, f_cb| {
                pipe.denoise_masked_rank(
                    &mask_f, &clean_v_f, &clean_a_f, &init_v_f, &init_a_f,
                    &text_v_f, &text_a_f, text_tokens, &sigmas_f, eta, seed, step_offset,
                    call_qp.clone(), call_ap.clone(), f_cb,
                )
                .map(|_| ())
            },
        )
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
    ) -> crate::Result<ConditionedDenoiseOutput> {
        let (video_state_f, audio_mask_f, clean_a_f, init_a_f, text_v_f, text_a_f, sigmas_f) = (
            video_state.clone(),
            audio_token_mask.to_vec(),
            clean_audio_f32.to_vec(),
            initial_audio_f32.to_vec(),
            text_video_f32.to_vec(),
            text_audio_f32.to_vec(),
            sigmas.to_vec(),
        );
        let (call_qp, call_ap) = (quant_policy.clone(), attn_policy.clone());
        self.run_multi_rank(
            rank0,
            cb,
            |r0, r0_cb| {
                r0.denoise_conditioned_rank(
                    video_state, audio_token_mask, clean_audio_f32, initial_audio_f32,
                    text_video_f32, text_audio_f32, text_tokens, sigmas, eta, seed, step_offset,
                    ancestral_seed_offset, quant_policy, attn_policy, r0_cb,
                )
            },
            move |pipe, f_cb| {
                pipe.denoise_conditioned_rank(
                    &video_state_f, &audio_mask_f, &clean_a_f, &init_a_f,
                    &text_v_f, &text_a_f, text_tokens, &sigmas_f, eta, seed, step_offset,
                    ancestral_seed_offset, call_qp.clone(), call_ap.clone(), f_cb,
                )
                .map(|_| ())
            },
        )
    }
}

/// Warm resident LTX-2.5 [`ModelSession`] holding the 22B DiT pipeline plus all 5 companion
/// sub-models (text connectors, 2× latent upsampler, 3D Video VAE, Audio VAE, BigVGAN BWE vocoder).
///
/// Field drop order invariant: all model components drop BEFORE `engine` so device allocations
/// are freed while the CUDA context is still live.
pub struct Ltx25Session {
    instance_id: u64,
    lora_epoch: u64,
    ic_lora_meta: Ltx25IcLoraMetadata,
    non_ic_loras: Arc<LoraSet>,
    connectors: Ltx25TextConnectors,
    pipeline: Ltx25Pipeline,
    upsampler: LTX2LatentUpsamplerModel,
    video_vae: AutoencoderKLLTX2Video,
    audio_vae: AutoencoderKLLTX2Audio,
    vocoder: LTX2VocoderWithBWE,
    // Declared LAST so `Engine` outlives all model weights on Drop.
    engine: Arc<Engine>,
}

impl Ltx25Session {
    /// Load a complete resident [`Ltx25Session`] from `engine` and `weights`.
    ///
    /// Fails fast on any missing companion BEFORE allocating 22B DiT GPU VRAM.
    pub fn load(engine: Arc<Engine>, weights: &WeightSlots) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let primary = weights
                .checkpoint("transformer")
                .map(Arc::clone)
                .ok_or_else(|| {
                    ModelError::Weights(
                        "LTX-2.5 requires primary `transformer` checkpoint slot".into(),
                    )
                })?;

            // Fail fast on ALL 5 required companions BEFORE allocating 22B DiT GPU VRAM.
            let (conn_ck, conn_name) = find_required_companion(
                &primary,
                weights,
                &["connectors", "text_connectors"],
                &["connectors", "text_connectors"],
                "connectors",
            )?;
            let (up_ck, up_name) = find_required_companion(
                &primary,
                weights,
                &["latent_upsampler", "upsampler"],
                &["latent_upsampler", "upsampler"],
                "latent_upsampler",
            )?;
            let (vvae_ck, vvae_name) = find_required_companion(
                &primary,
                weights,
                &["vae", "video_vae"],
                &["vae", "video_vae"],
                "video_vae",
            )?;
            let (avae_ck, avae_name) = find_required_companion(
                &primary,
                weights,
                &["audio_vae"],
                &["audio_vae"],
                "audio_vae",
            )?;
            let (voc_ck, voc_name) = find_required_companion(
                &primary,
                weights,
                &["vocoder"],
                &["vocoder"],
                "vocoder",
            )?;

            let quant_policy = weights
                .resource::<QuantPolicy>(QUANT_POLICY_RESOURCE_KEY)
                .map(|p| (*p).clone())
                .unwrap_or_else(QuantPolicy::auto);

            let pipeline = load_ltx25_dit_pipeline(Arc::clone(&engine), weights, true)?;

            let conn_cfg = Ltx25ConnectorsConfig::from_component(
                conn_ck
                    .component(&conn_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .map_err(map_ltx_err)?;
            let conn_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                conn_ck,
                &conn_name,
                quant_policy,
            )?;
            let connectors =
                Ltx25TextConnectors::load(conn_cfg, &conn_loader).map_err(map_ltx_err)?;

            let up_cfg = Ltx25LatentUpsamplerConfig::from_component(
                up_ck
                    .component(&up_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .map_err(map_ltx_err)?;
            let up_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                up_ck,
                &up_name,
                QuantPolicy::force_bf16(),
            )?;
            let upsampler =
                LTX2LatentUpsamplerModel::load(up_cfg, &up_loader).map_err(map_ltx_err)?;

            let vvae_cfg = Ltx25VideoVaeConfig::from_component(
                vvae_ck
                    .component(&vvae_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .map_err(map_ltx_err)?;
            let vvae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vvae_ck,
                &vvae_name,
                QuantPolicy::force_bf16(),
            )?;
            let video_vae =
                AutoencoderKLLTX2Video::load(vvae_cfg, &vvae_loader).map_err(map_ltx_err)?;

            let avae_cfg = Ltx25AudioVaeConfig::from_component(
                avae_ck
                    .component(&avae_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .map_err(map_ltx_err)?;
            let avae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                avae_ck,
                &avae_name,
                QuantPolicy::force_bf16(),
            )?;
            let audio_vae =
                AutoencoderKLLTX2Audio::load(avae_cfg, &avae_loader).map_err(map_ltx_err)?;

            let voc_cfg = Ltx25VocoderWithBweConfig::from_component(
                voc_ck
                    .component(&voc_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .map_err(map_ltx_err)?;
            let voc_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                voc_ck,
                &voc_name,
                QuantPolicy::force_bf16(),
            )?;
            let vocoder = LTX2VocoderWithBWE::load(voc_cfg, &voc_loader).map_err(map_ltx_err)?;

            Ok(Self {
                instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
                lora_epoch: 0,
                ic_lora_meta: Ltx25IcLoraMetadata::default(),
                non_ic_loras: LoraSet::empty_arc(),
                connectors,
                pipeline,
                upsampler,
                video_vae,
                audio_vae,
                vocoder,
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "LTX-2.5 checkpoint loading requires a CUDA build (`ltx-2-5/cuda`)".into(),
            ))
        }
    }
}

impl ModelSession for Ltx25Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, set: Arc<LoraSet>) -> Result<()> {
        self.pipeline.set_loras(set);
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        Ok(())
    }

    fn wants_per_slot_adapters(&self) -> bool {
        true
    }

    fn set_adapter_slots(&mut self, slots: &[LoadedAdapterSlot]) -> Result<Arc<LoraSet>> {
        let mut combined = LoraSet::empty();
        let mut non_ic = LoraSet::empty();
        let mut ic_meta = Ltx25IcLoraMetadata::default();
        for slot in slots {
            let slot_meta = slot
                .checkpoint
                .component("transformer")
                .map(read_ic_lora_metadata_from_component)
                .unwrap_or_default();
            ic_meta = ic_meta
                .merge(slot_meta)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let slot_is_ic = is_ic_lora_adapter(&slot.slot_name, slot_meta);
            for ad in slot.loras.adapters() {
                combined.push(ad.clone());
                if !slot_is_ic
                    && !is_ic_lora_adapter(&ad.name, Ltx25IcLoraMetadata::default())
                {
                    non_ic.push(ad.clone());
                }
            }
        }
        let combined = Arc::new(combined);
        self.ic_lora_meta = ic_meta;
        self.non_ic_loras = Arc::new(non_ic);
        self.set_loras(Arc::clone(&combined))?;
        Ok(combined)
    }

    fn release_scratch(&mut self) {
        self.pipeline.deactivate_plan();
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **LTX-2.5** (`_/ltx-2.5`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Ltx25Plugin;

impl Ltx25Plugin {
    pub const fn new() -> Self {
        Self
    }

    fn resolve_attention_policy(ctx: &RunCtx<'_>, engine: &Engine) -> Result<AttentionPolicy> {
        let mut policy = AttentionPolicy::from_table(
            ModelWorkload::ImageDit,
            ctx.profile(),
            engine.arch(),
        );
        if let Some(backend) = ctx.attention_backend() {
            policy = policy.with_validated_backend(backend, engine.arch())?;
        }
        Ok(policy)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_video_output(
        &self,
        ctx: &mut RunCtx<'_>,
        mp4_bytes: Vec<u8>,
        width: u32,
        height: u32,
        num_frames: u32,
        fps: f64,
        has_audio: bool,
        audio_sample_rate: u32,
        seed: u64,
        prompt: String,
        peak_vram_bytes: u64,
    ) -> Result<ModelOutput> {
        let artifact = ctx.emit_video(
            mp4_bytes,
            "video/mp4",
            width,
            height,
            fps,
            num_frames,
            has_audio,
            Some(seed),
            Some(prompt.clone()),
        )?;

        let meta = ctx.run_meta_mut();
        meta.prompt = prompt.clone();
        meta.width = width;
        meta.height = height;
        meta.seed = seed;
        meta.audio_sample_rate = audio_sample_rate;
        meta.peak_vram_bytes = peak_vram_bytes;

        meta.video_fields.insert("num_frames".into(), json!(num_frames));
        meta.video_fields.insert("fps".into(), json!(fps));
        meta.video_fields.insert("has_audio".into(), json!(has_audio));
        meta.video_fields
            .insert("audio_sample_rate".into(), json!(audio_sample_rate));
        meta.video_fields.insert("seed".into(), json!(seed));

        meta.extra_doc_fields.insert("width".into(), json!(width));
        meta.extra_doc_fields.insert("height".into(), json!(height));
        meta.extra_doc_fields
            .insert("num_frames".into(), json!(num_frames));
        meta.extra_doc_fields.insert("fps".into(), json!(fps));
        meta.extra_doc_fields
            .insert("has_audio".into(), json!(has_audio));
        meta.extra_doc_fields.insert("seed".into(), json!(seed));
        meta.extra_doc_fields.insert("prompt".into(), json!(prompt));

        Ok(ModelOutput::Video(artifact))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_retake(
        &self,
        ctx: &mut RunCtx<'_>,
        req: &NormalizedLtx25Request,
        retake: &Ltx25RetakeSpec,
        text_tensor: &Tensor,
        text_mask: &[bool],
        attn_policy: AttentionPolicy,
        work_dir: &Path,
        multi_rank_driver: Option<&Arc<dyn Ltx25MultiRankDriver>>,
    ) -> Result<ModelOutput> {
        let video_path = staged_path(&retake.video, "video")?;
        let probe = probe_mp4(video_path).map_err(|e| {
            ModelError::Execution(format!("failed to probe LTX-2.5 retake video: {e}"))
        })?;
        let probe_rational =
            (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
        let (fps_num, fps_den, fps) = resolve_ltx25_mux_fps(req.fps, probe_rational);
        let decoded = Mp4Reader::read_video_frames_rgb8(video_path, 0, None).map_err(|e| {
            ModelError::Execution(format!(
                "failed to decode LTX-2.5 retake video {}: {e}",
                video_path.display()
            ))
        })?;
        if decoded.frame_count < 9 {
            return Err(ModelError::InvalidInput(format!(
                "LTX-2.5 retake requires a take with at least 9 frames (got {})",
                decoded.frame_count
            )));
        }
        let canvas_w = align_ltx25_canvas_side(decoded.width);
        let canvas_h = align_ltx25_canvas_side(decoded.height);
        let src_frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
        let dst_frame_bytes = (canvas_w as usize) * (canvas_h as usize) * 3;
        let total_frames = decoded.frame_count;

        let aligned_frames: Vec<Vec<u8>> = (0..total_frames)
            .map(|i| {
                let src = &decoded.data[i * src_frame_bytes..(i + 1) * src_frame_bytes];
                if decoded.width == canvas_w && decoded.height == canvas_h {
                    Ok(src.to_vec())
                } else {
                    strassen_media::fit::cover(src, decoded.width, decoded.height, canvas_w, canvas_h)
                        .map_err(ModelError::Media)
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let start_frame =
            ((retake.start_s * fps).round() as usize).min(total_frames.saturating_sub(1));
        let end_frame = ((retake.end_s * fps).round() as usize).min(total_frames);
        if end_frame <= start_frame {
            return Err(ModelError::InvalidInput(format!(
                "LTX-2.5 retake range [{:.3}s, {:.3}s] resolves to empty frame span [{start_frame}, {end_frame}) on a {total_frames}-frame take at {fps:.2} fps",
                retake.start_s, retake.end_s
            )));
        }

        let frame_refs: Vec<&[u8]> = aligned_frames.iter().map(Vec::as_slice).collect();
        let shot_cuts = detect_shot_changes(&frame_refs, canvas_w, canvas_h).map_err(|e| {
            ModelError::Execution(format!("LTX-2.5 retake shot-change detection failed: {e}"))
        })?;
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
            .map_err(|e| ModelError::InvalidInput(format!("LTX-2.5 retake planning failed: {e}")))?;

        let src_audio = decode_ltx25_audio_input(video_path, 0.0, None).ok();
        let (engine, out_sr) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Ltx25Session>())
                .ok_or_else(|| ModelError::Execution("expected Ltx25Session on RunCtx".into()))?;
            (
                Arc::clone(&sess.engine),
                sess.vocoder.config().output_sampling_rate,
            )
        };
        let total_audio_samples =
            ((total_frames as f64 / fps) * f64::from(out_sr)).round() as usize;
        let mut spliced_audio: Option<[Vec<f32>; 2]> = match (&src_audio, retake.redo) {
            (Some((planar, ch, sr)), _) if *sr == out_sr => {
                let src_n = planar.len() / (*ch).max(1);
                let n = src_n.max(total_audio_samples);
                let mut l = vec![0.0_f32; n];
                let mut r = vec![0.0_f32; n];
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

        let mut compositor = FrameEditCompositor::new();
        let steps_per_piece = Ltx25CanvasScheduler::distilled_canvas(req.seed).total_steps();
        let total_steps = pieces.len().saturating_mul(steps_per_piece).max(1);
        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let mut peak_vram_bytes = 0u64;

        ctx.set_stage("denoising");

        for (piece_idx, piece) in pieces.iter().enumerate() {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let mut piece_rgb = Vec::with_capacity(piece.frames * dst_frame_bytes);
            for offset in 0..piece.frames {
                let idx = (piece.first + offset).min(total_frames - 1);
                piece_rgb.extend_from_slice(&aligned_frames[idx]);
            }
            let grid = Ltx25LatentGrid::from_pixels(piece.frames as u32, canvas_h, canvas_w, fps)
                .map_err(|e| ModelError::InvalidInput(format!("LTX-2.5 retake grid invalid: {e}")))?;

            let (canvas_out, dec_video_opt, dec_audio_opt) = {
                let (sess_opt, sink, _taps) = ctx.split_session_sink_and_taps_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<Ltx25Session>())
                    .ok_or_else(|| {
                        ModelError::Execution("expected Ltx25Session on RunCtx".into())
                    })?;

                let clean_v_5d = encode_canvas_video_latents(
                    &engine,
                    &sess.video_vae,
                    &piece_rgb,
                    piece.frames,
                    canvas_w,
                    canvas_h,
                )?;
                let clean_a_4d = if let Some((ref planar, ch, sr)) = src_audio {
                    let win_start_s = piece.first as f64 / fps;
                    let win_dur_s = piece.frames as f64 / fps;
                    let slice = slice_planar_audio_window(planar, ch, sr, win_start_s, win_dur_s);
                    Some(encode_canvas_audio_latents(
                        &engine,
                        &sess.audio_vae,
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
                let mask =
                    TemporalRegionMask::retake(sess.pipeline.config(), grid, video_span, audio_span);
                let sched =
                    Ltx25CanvasScheduler::distilled_canvas(req.seed.wrapping_add(piece_idx as u64));

                sess.pipeline
                    .set_multi_rank_driver(multi_rank_driver.cloned());
                let mut cbs = RunCtxCallbacks {
                    sink,
                    step_offset: piece_idx * steps_per_piece,
                    total_steps,
                    cancel: Arc::clone(&cancel_flag),
                    yield_gate: yield_gate.clone(),
                };
                let canvas_res = run_canvas_av(
                    &mut sess.connectors,
                    &mut sess.pipeline,
                    &sess.video_vae,
                    &sess.audio_vae,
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
                sess.pipeline.set_multi_rank_driver(None);
                sess.pipeline.set_dist(None);
                let canvas_out = canvas_res.map_err(map_ltx_err)?;
                if let Some((used, _)) = engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }

                let dec_video_opt = if retake.redo != Ltx25RedoMode::Sound {
                    sink.on_stage("decoding");
                    let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                    let v_shape = [
                        1,
                        sess.pipeline.config().in_channels as usize,
                        grid.latent_frames,
                        grid.latent_height,
                        grid.latent_width,
                    ];
                    let (dec_shape, dec_f32) = sess
                        .video_vae
                        .decode_denormalized_host_f32_adaptive(
                            &dec_ctx,
                            &canvas_out.video_latents_5d,
                            v_shape,
                            DType::Bf16,
                            None,
                        )
                        .map_err(|e| {
                            ModelError::Execution(format!("LTX-2.5 retake video decode failed: {e}"))
                        })?;
                    Some(decoded_video_f32_to_rgb8_frames(&dec_f32, dec_shape)?)
                } else {
                    None
                };

                let dec_audio_opt = if retake.redo != Ltx25RedoMode::Video && spliced_audio.is_some()
                {
                    Some(decode_canvas_audio_stereo(
                        &engine,
                        &sess.audio_vae,
                        &sess.vocoder,
                        &canvas_out.audio_latents_4d,
                        grid.audio_tokens(),
                    )?)
                } else {
                    None
                };

                (canvas_out, dec_video_opt, dec_audio_opt)
            };
            let _ = canvas_out;

            if let Some((dec_frames, dec_w, dec_h, dec_rgb)) = dec_video_opt {
                let made_fb = (dec_w as usize) * (dec_h as usize) * 3;
                let made_slices: Vec<&[u8]> = (0..dec_frames as usize)
                    .map(|i| &dec_rgb[i * made_fb..(i + 1) * made_fb])
                    .collect();
                compositor.put(piece, &made_slices).map_err(|e| {
                    ModelError::Execution(format!("LTX-2.5 retake frame composite failed: {e}"))
                })?;
            }

            if let (Some(ref mut stereo_out), Some(([made_l, made_r], made_sr))) =
                (spliced_audio.as_mut(), dec_audio_opt)
            {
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
                    .map_err(|e| {
                        ModelError::Execution(format!("LTX-2.5 retake audio splice failed: {e}"))
                    })?;
                }
            }
        }

        ctx.set_stage("muxing");
        let (mp4_bytes, out_w, out_h, has_audio) = if retake.redo == Ltx25RedoMode::Sound {
            let audio_ref = spliced_audio
                .as_ref()
                .map(|[l, r]| (l.as_slice(), r.as_slice(), out_sr));
            let bytes = mux_ltx25_sound_retake_mp4(work_dir, video_path, audio_ref)?;
            (bytes, decoded.width, decoded.height, audio_ref.is_some())
        } else {
            let mut final_rgb = Vec::with_capacity(total_frames * dst_frame_bytes);
            for (idx, own) in aligned_frames.iter().enumerate() {
                let blended = compositor.at(idx, own).map_err(|e| {
                    ModelError::Execution(format!("LTX-2.5 retake frame blend failed: {e}"))
                })?;
                final_rgb.extend_from_slice(&blended);
            }
            let planar_audio_buf: Option<(Vec<f32>, [usize; 3], u32)> =
                spliced_audio.map(|[l, r]| {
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
                (fps_num, fps_den),
                total_frames as u32,
                &final_rgb,
                audio_tuple,
            )?;
            (bytes, canvas_w, canvas_h, has_audio)
        };
        ctx.progress(1, 1);

        self.finalize_video_output(
            ctx,
            mp4_bytes,
            out_w,
            out_h,
            total_frames as u32,
            fps,
            has_audio,
            out_sr,
            req.seed,
            req.prompt.clone(),
            peak_vram_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_pickup(
        &self,
        ctx: &mut RunCtx<'_>,
        req: &NormalizedLtx25Request,
        pickup: &Ltx25PickupSpec,
        new_frames: u32,
        text_tensor: &Tensor,
        text_mask: &[bool],
        attn_policy: AttentionPolicy,
        work_dir: &Path,
        multi_rank_driver: Option<&Arc<dyn Ltx25MultiRankDriver>>,
    ) -> Result<ModelOutput> {
        if req.last_frame.is_some() {
            return Err(ModelError::InvalidInput(
                "LTX-2.5 `pickup` continuation does not support `last_frame` conditioning".into(),
            ));
        }
        let take_path = staged_path(&pickup.take, "pickup.take")?;
        let probe = probe_mp4(take_path).map_err(|e| {
            ModelError::Execution(format!("failed to probe LTX-2.5 pickup take: {e}"))
        })?;
        let probe_rational =
            (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
        let (fps_num, fps_den, fps) = resolve_ltx25_mux_fps(req.fps, probe_rational);
        let decoded =
            Mp4Reader::read_video_frames_rgb8(take_path, 0, Some(pickup.out_frame as usize))
                .map_err(|e| {
                    ModelError::Execution(format!(
                        "failed to decode LTX-2.5 pickup take {}: {e}",
                        take_path.display()
                    ))
                })?;
        let done = (pickup.out_frame as usize).min(decoded.frame_count);
        if done == 0 {
            return Err(ModelError::InvalidInput(
                "LTX-2.5 pickup take decoded 0 frames before `out_frame`".into(),
            ));
        }
        let piece = plan_pickup(done, new_frames as usize)
            .map_err(|e| ModelError::InvalidInput(format!("LTX-2.5 pickup planning failed: {e}")))?;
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
                    strassen_media::fit::cover(
                        src,
                        decoded.width,
                        decoded.height,
                        canvas_w,
                        canvas_h,
                    )
                    .map_err(ModelError::Media)?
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
            .map_err(|e| ModelError::InvalidInput(format!("LTX-2.5 pickup grid invalid: {e}")))?;
        let src_audio = decode_ltx25_audio_input(take_path, 0.0, Some(done as f64 / fps)).ok();
        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();

        ctx.set_stage("denoising");
        let (dec_frames, dec_w, dec_h, dec_rgb, dec_audio_opt, out_sr, peak_vram_bytes) = {
            let (sess_opt, sink, _taps) = ctx.split_session_sink_and_taps_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Ltx25Session>())
                .ok_or_else(|| ModelError::Execution("expected Ltx25Session on RunCtx".into()))?;
            let engine = Arc::clone(&sess.engine);
            let out_sr = sess.vocoder.config().output_sampling_rate;

            let clean_v_5d = encode_canvas_video_latents(
                &engine,
                &sess.video_vae,
                &piece_rgb,
                piece.frames,
                canvas_w,
                canvas_h,
            )?;
            let clean_a_4d = if let Some((ref planar, ch, sr)) = src_audio {
                let win_start_s = piece.first as f64 / fps;
                let win_dur_s = piece.frames as f64 / fps;
                let slice = slice_planar_audio_window(planar, ch, sr, win_start_s, win_dur_s);
                Some(encode_canvas_audio_latents(
                    &engine,
                    &sess.audio_vae,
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
                sess.pipeline.config(),
                grid,
                Some(span),
                req.decode_audio.then_some(span),
            );
            let sched = Ltx25CanvasScheduler::distilled_canvas(req.seed);
            let total_steps = sched.total_steps().max(1);

            sess.pipeline
                .set_multi_rank_driver(multi_rank_driver.cloned());
            let mut cbs = RunCtxCallbacks {
                sink,
                step_offset: 0,
                total_steps,
                cancel: Arc::clone(&cancel_flag),
                yield_gate: yield_gate.clone(),
            };
            let canvas_res = run_canvas_av(
                &mut sess.connectors,
                &mut sess.pipeline,
                &sess.video_vae,
                &sess.audio_vae,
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
            sess.pipeline.set_multi_rank_driver(None);
            sess.pipeline.set_dist(None);
            let canvas_out = canvas_res.map_err(map_ltx_err)?;
            if cancel_flag.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);

            sink.on_stage("decoding");
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            let v_shape = [
                1,
                sess.pipeline.config().in_channels as usize,
                grid.latent_frames,
                grid.latent_height,
                grid.latent_width,
            ];
            let (dec_shape, dec_f32) = sess
                .video_vae
                .decode_denormalized_host_f32_adaptive(
                    &dec_ctx,
                    &canvas_out.video_latents_5d,
                    v_shape,
                    DType::Bf16,
                    None,
                )
                .map_err(|e| {
                    ModelError::Execution(format!("LTX-2.5 pickup video decode failed: {e}"))
                })?;
            let (dec_frames, dec_w, dec_h, dec_rgb) =
                decoded_video_f32_to_rgb8_frames(&dec_f32, dec_shape)?;

            let dec_audio_opt = if req.decode_audio {
                Some(decode_canvas_audio_stereo(
                    &engine,
                    &sess.audio_vae,
                    &sess.vocoder,
                    &canvas_out.audio_latents_4d,
                    grid.audio_tokens(),
                )?)
            } else {
                None
            };
            (
                dec_frames,
                dec_w,
                dec_h,
                dec_rgb,
                dec_audio_opt,
                out_sr,
                peak_vram_bytes,
            )
        };

        let drop_frames = carry.min((dec_frames as usize).saturating_sub(1));
        let out_frames = (dec_frames as usize) - drop_frames;
        let out_fb = (dec_w as usize) * (dec_h as usize) * 3;
        let cont_rgb = &dec_rgb[drop_frames * out_fb..];

        let planar_audio_buf: Option<(Vec<f32>, [usize; 3], u32)> =
            dec_audio_opt.map(|([made_l, made_r], made_sr)| {
                let skip = ((drop_frames as f64 / fps) * f64::from(made_sr)).round() as usize;
                let len = made_l.len().min(made_r.len());
                let start = skip.min(len);
                let n = len - start;
                let mut flat = Vec::with_capacity(2 * n);
                flat.extend_from_slice(&made_l[start..len]);
                flat.extend_from_slice(&made_r[start..len]);
                (flat, [1, 2, n], made_sr)
            });
        let audio_tuple = planar_audio_buf
            .as_ref()
            .map(|(w, s, sr)| (w.as_slice(), *s, *sr));
        let has_audio = audio_tuple.is_some();

        ctx.set_stage("muxing");
        let mp4_bytes = mux_ltx25_mp4(
            work_dir,
            dec_w,
            dec_h,
            (fps_num, fps_den),
            out_frames as u32,
            cont_rgb,
            audio_tuple,
        )?;
        ctx.progress(1, 1);

        self.finalize_video_output(
            ctx,
            mp4_bytes,
            dec_w,
            dec_h,
            out_frames as u32,
            fps,
            has_audio,
            out_sr,
            req.seed,
            req.prompt.clone(),
            peak_vram_bytes,
        )
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedLtx25Request,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }
        let (work_dir, cleanup) = resolve_work_dir(ctx)?;
        let _cleanup_guard = TempDirCleanup(cleanup);

        // Enforce DFR detailing IC-LoRA upfront before allocating text or video tensors.
        let (detailing_lora_extra, detailing_ic_meta) = if let Some(extra) = ctx
            .weights()
            .resource::<LoraSet>(LTX25_DETAILING_LORA_SET_RESOURCE_KEY)
        {
            let meta = ctx
                .weights()
                .resource::<Ltx25IcLoraMetadata>(LTX25_DETAILING_IC_META_RESOURCE_KEY)
                .map(|m| *m)
                .unwrap_or_default();
            (Some(extra), meta)
        } else if req.dfr {
            let det_ck = ctx
                .weights()
                .resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY)
                .and_then(|slots| {
                    slots
                        .iter()
                        .find(|s| is_ltx25_detailing_slot(&s.slot_name))
                        .map(|s| Arc::clone(&s.checkpoint))
                })
                .or_else(|| {
                    ctx.weights()
                        .checkpoints()
                        .find(|(k, _)| is_ltx25_detailing_slot(k))
                        .map(|(_, ck)| Arc::clone(ck))
                });
            if let Some(det_ck) = det_ck {
                let extra = ctx.load_lora_checkpoint(
                    "ltx-2.5-dfr",
                    "detailing_lora",
                    &det_ck,
                    DFR_DETAILING_LORA_STRENGTH,
                )?;
                let meta = det_ck
                    .component("transformer")
                    .map(read_ic_lora_metadata_from_component)
                    .unwrap_or_default();
                (Some(extra), meta)
            } else {
                (None, Ltx25IcLoraMetadata::default())
            }
        } else {
            (None, Ltx25IcLoraMetadata::default())
        };
        if req.dfr && detailing_lora_extra.is_none() {
            return Err(ModelError::InvalidInput(
                "LTX-2.5 DFR (`dfr: true` / `resolution: \"4k\"`) requires the detailing IC-LoRA \
                 (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`); bind a \
                 `detailing_lora`/`dfr_lora`/`pixel_spatial_upscaler` model slot"
                    .into(),
            ));
        }

        let (
            engine,
            instance_id,
            lora_epoch,
            text_encoder_dim,
            num_gemma_layers,
            video_regs,
            audio_regs,
            active_loras,
            sess_ic_lora_meta,
            sess_non_ic_loras,
        ) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Ltx25Session>())
                .ok_or_else(|| ModelError::Execution("expected Ltx25Session on RunCtx".into()))?;
            (
                Arc::clone(&sess.engine),
                sess.instance_id,
                sess.lora_epoch,
                sess.connectors.config.text_encoder_dim(),
                sess.connectors
                    .config
                    .text_proj_in_factor
                    .saturating_sub(1)
                    .max(1),
                sess.connectors
                    .config
                    .video_connector_num_learnable_registers,
                sess.connectors
                    .config
                    .audio_connector_num_learnable_registers,
                Arc::clone(sess.pipeline.loras()),
                sess.ic_lora_meta,
                Arc::clone(&sess.non_ic_loras),
            )
        };

        let ic_lora_meta = ctx
            .weights()
            .resource::<Ltx25IcLoraMetadata>(LTX25_IC_LORA_META_RESOURCE_KEY)
            .map(|m| *m)
            .unwrap_or(sess_ic_lora_meta);
        let non_ic_loras = ctx
            .weights()
            .resource::<LoraSet>(LTX25_NON_IC_LORAS_RESOURCE_KEY)
            .or(Some(sess_non_ic_loras));

        let (multi_rank_driver, world_size, _follower_warmup_guard): (
            Option<Arc<dyn Ltx25MultiRankDriver>>,
            usize,
            Option<Box<dyn Any + Send>>,
        ) = if let Some(handle) = ctx
            .weights()
            .resource::<Ltx25MultiRankHandle>(LTX25_MULTI_RANK_RESOURCE_KEY)
        {
            (Some(Arc::clone(&handle.driver)), handle.world_size, None)
        } else if let Some(ulysses) = ctx.ulysses_driver().cloned()
            && ulysses.target_devices().len() > 1
            && let Some(primary) = ctx.weights().checkpoint("transformer").map(Arc::clone)
        {
            let ws = ulysses.target_devices().len();
            tracing::info!(
                target_devices = ?ulysses.target_devices(),
                world_size = ws,
                "ltx-2.5 ModelPlugin attaching multi-GPU Ulysses Sequence Parallelism driver"
            );
            let qp = ctx.quant_policy().clone();
            let warm_drv = Arc::clone(&ulysses);
            let warm_primary = Arc::clone(&primary);
            let warm_tag = primary.id().sha256.clone();
            let warm_qp = qp.clone();
            let warm_loras = Arc::clone(&active_loras);
            let warm_cancel = Arc::clone(ctx.cancellation());
            let guard = ulysses.kickoff_follower_warmup(Box::new(move |dev, warmup_abort| {
                if warm_cancel.load(Ordering::Acquire) || warmup_abort.load(Ordering::Acquire) {
                    return;
                }
                let mut build = |f_eng: Arc<Engine>| -> Result<Box<dyn ModelSession>> {
                    let fw =
                        build_ltx25_follower_weights(Arc::clone(&warm_primary), warm_qp.clone());
                    Ltx25Plugin::new().load_follower_session(f_eng, &fw)
                };
                let mut prime_loras = |sess: &mut dyn ModelSession| -> Result<()> {
                    sess.set_loras(Arc::clone(&warm_loras))
                };
                let _ =
                    warm_drv.with_follower_session(dev, &warm_tag, &mut build, &mut prime_loras);
            }));
            let drv: Arc<dyn Ltx25MultiRankDriver> = Arc::new(UlyssesLtx25Driver {
                driver: ulysses,
                primary_checkpoint: primary,
                quant_policy: qp,
            });
            (Some(drv), ws, Some(guard))
        } else {
            (None, 1, None)
        };

        let detailing_loras = if req.dfr {
            detailing_lora_extra
                .as_ref()
                .map(|extra| compose_lora_sets(&active_loras, extra))
        } else {
            None
        };

        // Decode optional A2Vid source audio first so omitting duration derives num_frames from audio.
        let decoded_audio = if let Some(ref audio_ref) = req.audio_input {
            let audio_path = staged_path(audio_ref, "audio_input")?;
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

        let dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let _tape = build_ltx25_dry_run_tape(
            req.width,
            req.height,
            effective_num_frames,
            req.fps,
            req.decode_audio,
            req.dfr,
            req.spatial_upscalings,
            world_size,
            dtype,
        )?;
        let ranks: Vec<u32> = (0..world_size as u32).collect();
        let _graph_key = build_ltx25_graph_key(
            instance_id,
            0,
            0,
            if req.retake.is_some() {
                "retake"
            } else if req.pickup.is_some() {
                "pickup"
            } else if req.dfr {
                "dfr"
            } else {
                "stage1"
            },
            req.width,
            req.height,
            effective_num_frames,
            req.decode_audio,
            req.keyframes.len() + usize::from(req.last_frame.is_some()),
            req.video_input.is_some(),
            lora_epoch,
            &ranks,
            dtype,
        )?;

        ctx.set_stage("encoding");
        let te_req = ltx25_text_encode_request(
            &req.prompt,
            num_gemma_layers,
            Some(text_encoder_dim),
        );
        let text_out = ctx.text_encoder().encode(&te_req)?;
        let seq_len = text_out.shape.first().copied().unwrap_or(text_out.token_count);
        let hidden_dim = text_out.shape.get(1).copied().unwrap_or(text_encoder_dim);
        if hidden_dim != text_encoder_dim {
            return Err(ModelError::InvalidInput(format!(
                "LTX-2.5 Gemma hidden_dim ({hidden_dim}) != expected ({text_encoder_dim})"
            )));
        }
        let raw_bf16 = text_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            let sketch: Vec<f32> = text_out.to_f32_vec().into_iter().take(256).collect();
            ctx.tap_f32("gemma_prompt_embeds", None, vec![1, seq_len, hidden_dim], &sketch);
        }

        let target_seq_len = resolve_ltx25_padded_seq_len(
            seq_len,
            video_regs,
            audio_regs,
            LTX25_GEMMA_MAX_TOKENS,
        );
        let (padded_text_bf16, text_mask, padded_seq_len) = left_pad_ltx25_hidden_states(
            &raw_bf16,
            seq_len,
            hidden_dim,
            text_out.attention_mask.as_deref(),
            target_seq_len,
        )?;
        drop(raw_bf16);
        drop(text_out);

        let input_scratch = padded_text_bf16
            .len()
            .saturating_add(16 * 1024 * 1024)
            .max(64 * 1024 * 1024);
        let step_ctx = StepCtx::with_engine(Arc::clone(&engine), input_scratch)?;
        let text_tensor =
            step_ctx.from_host_bf16(&padded_text_bf16, [1, padded_seq_len, text_encoder_dim])?;
        drop(padded_text_bf16);
        ctx.progress(1, 1);

        let attn_policy = Self::resolve_attention_policy(ctx, &engine)?;

        if let Some(ref retake) = req.retake {
            return self.execute_retake(
                ctx,
                &req,
                retake,
                &text_tensor,
                &text_mask,
                attn_policy,
                &work_dir,
                multi_rank_driver.as_ref(),
            );
        }
        if let Some(ref pickup) = req.pickup {
            return self.execute_pickup(
                ctx,
                &req,
                pickup,
                effective_num_frames,
                &text_tensor,
                &text_mask,
                attn_policy,
                &work_dir,
                multi_rank_driver.as_ref(),
            );
        }

        let (fps_num, fps_den, exact_fps) = resolve_ltx25_mux_fps(req.fps, None);
        let (s1_w, s1_h, s2_w, s2_h, epi_dims, total_steps, two_stage_plan, dfr_plan) = if req.dfr {
            let _ = dfr_resolve_canvas(effective_num_frames).map_err(map_ltx_err)?;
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
                exact_fps,
                req.seed,
            );
            dfr_req.spatial_upscalings = req.spatial_upscalings;
            let steps = dfr_req.total_steps().max(1);
            (sw1, sh1, sw2, sh2, epi, steps, None, Some(dfr_req))
        } else {
            let plan = Ltx25TwoStagePlan::for_canvas_two_stage(
                effective_num_frames,
                req.height,
                req.width,
                exact_fps,
            )
            .map_err(map_ltx_err)?;
            let sw1 = (plan.stage1_grid.latent_width as u32) * LTX25_VAE_SPATIAL_STRIDE;
            let sh1 = (plan.stage1_grid.latent_height as u32) * LTX25_VAE_SPATIAL_STRIDE;
            let steps = plan.total_steps().max(1);
            (sw1, sh1, req.width, req.height, None, steps, Some(plan), None)
        };

        let (first_low, first_s2, first_epi) = if let Some(ref ff) = req.first_frame {
            let ff_path = staged_path(ff, "first_frame")?;
            let (iw, ih, irgb) = strassen_media::image::decode_image_file_rgb(ff_path)
                .map_err(ModelError::Media)?;
            let low_t = prepare_conditioning_still_tensor(&step_ctx, &irgb, iw, ih, s1_w, s1_h)?;
            let s2_t = prepare_conditioning_still_tensor(&step_ctx, &irgb, iw, ih, s2_w, s2_h)?;
            let epi_t = if let Some((ew, eh)) = epi_dims {
                Some(prepare_conditioning_still_tensor(
                    &step_ctx, &irgb, iw, ih, ew, eh,
                )?)
            } else {
                None
            };
            (Some(low_t), Some(s2_t), epi_t)
        } else {
            (None, None, None)
        };

        let mut owned_keyframes: Vec<OwnedKeyframeTensors> =
            Vec::with_capacity(req.keyframes.len() + usize::from(req.last_frame.is_some()));
        for kf in &req.keyframes {
            let resolved_idx = if kf.frame_idx < 0 {
                (effective_num_frames as i32) + kf.frame_idx
            } else {
                kf.frame_idx
            };
            if resolved_idx < 0 || (resolved_idx as u32) >= effective_num_frames {
                return Err(ModelError::InvalidInput(format!(
                    "LTX-2.5 keyframe frame_idx={} resolves to {resolved_idx} outside [0, {effective_num_frames})",
                    kf.frame_idx
                )));
            }
            let kf_path = staged_path(&kf.image, "keyframes.image")?;
            let (iw, ih, irgb) = strassen_media::image::decode_image_file_rgb(kf_path)
                .map_err(ModelError::Media)?;
            let s1_t = prepare_conditioning_still_tensor(&step_ctx, &irgb, iw, ih, s1_w, s1_h)?;
            let s2_t = prepare_conditioning_still_tensor(&step_ctx, &irgb, iw, ih, s2_w, s2_h)?;
            let epi_t = if let Some((ew, eh)) = epi_dims {
                Some(prepare_conditioning_still_tensor(
                    &step_ctx, &irgb, iw, ih, ew, eh,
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
            let lf_path = staged_path(last_src, "last_frame")?;
            let (iw, ih, irgb) = strassen_media::image::decode_image_file_rgb(lf_path)
                .map_err(ModelError::Media)?;
            let s1_t = prepare_conditioning_still_tensor(&step_ctx, &irgb, iw, ih, s1_w, s1_h)?;
            let s2_t = prepare_conditioning_still_tensor(&step_ctx, &irgb, iw, ih, s2_w, s2_h)?;
            let epi_t = if let Some((ew, eh)) = epi_dims {
                Some(prepare_conditioning_still_tensor(
                    &step_ctx, &irgb, iw, ih, ew, eh,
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

        let eff_downscale = req
            .reference_downscale_factor
            .unwrap_or(ic_lora_meta.reference_downscale_factor)
            .max(1);
        let eff_temporal_scale = req
            .reference_temporal_scale_factor
            .unwrap_or(ic_lora_meta.reference_temporal_scale_factor)
            .max(1);
        let align_down_32 = |v: u32| -> u32 {
            ((v / LTX25_VAE_SPATIAL_STRIDE) * LTX25_VAE_SPATIAL_STRIDE)
                .max(LTX25_VAE_SPATIAL_STRIDE)
        };
        let owned_ref_video = if let Some(ref video_ref) = req.video_input {
            let video_path = staged_path(video_ref, "video_input")?;
            let ref_s1_w = align_down_32(s1_w / eff_downscale);
            let ref_s1_h = align_down_32(s1_h / eff_downscale);
            let t1 = decode_reference_video_5d_tensor(
                &step_ctx,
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
                    &step_ctx,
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
        let ic_stage2_loras = if owned_ref_video.is_some()
            && !req.stage_2_ic_lora
            && !active_loras.is_empty()
        {
            Some(match non_ic_loras {
                Some(ref non_ic) if non_ic.len() < active_loras.len() => Arc::clone(non_ic),
                _ => LoraSet::empty_arc(),
            })
        } else {
            None
        };
        let reference_video =
            owned_ref_video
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

        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        ctx.set_stage("denoising");

        let ts_out = {
            let (sess_opt, sink, taps) = ctx.split_session_sink_and_taps_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Ltx25Session>())
                .ok_or_else(|| ModelError::Execution("expected Ltx25Session on RunCtx".into()))?;

            sess.pipeline.set_multi_rank_driver(multi_rank_driver);
            let mut cbs = RunCtxCallbacks {
                sink,
                step_offset: 0,
                total_steps,
                cancel: Arc::clone(&cancel_flag),
                yield_gate,
            };
            let ts_res = if req.dfr {
                let mut dfr_req = dfr_plan.expect("DFR plan initialized");
                dfr_req.i2v = req.first_frame.is_some();
                dfr_req.decode_audio = req.decode_audio;
                dfr_req.detailing_downscale_factor =
                    detailing_ic_meta.reference_downscale_factor.max(2);
                dfr_req.detailing_loras = detailing_loras;
                dfr_req.quant_policy = QuantPolicy::auto();
                dfr_req.attn_policy = attn_policy;
                run_dfr_av(
                    &mut sess.connectors,
                    &mut sess.pipeline,
                    &sess.upsampler,
                    &sess.video_vae,
                    &sess.audio_vae,
                    &sess.vocoder,
                    &text_tensor,
                    &text_mask,
                    &ext_inputs,
                    &dfr_req,
                    &mut cbs,
                )
            } else {
                let plan = two_stage_plan.expect("two-stage plan initialized");
                let mut ts_req = Ltx25TwoStageRequest::new(plan, req.seed);
                ts_req.i2v = req.first_frame.is_some();
                ts_req.decode_audio = req.decode_audio;
                ts_req.quant_policy = QuantPolicy::auto();
                ts_req.attn_policy = attn_policy;
                run_two_stage_av_extended(
                    &mut sess.connectors,
                    &mut sess.pipeline,
                    &sess.upsampler,
                    &sess.video_vae,
                    &sess.audio_vae,
                    &sess.vocoder,
                    &text_tensor,
                    &text_mask,
                    &ext_inputs,
                    &ts_req,
                    &mut cbs,
                )
            };
            sess.pipeline.set_multi_rank_driver(None);
            sess.pipeline.set_dist(None);

            let out = ts_res.map_err(map_ltx_err)?;
            if cancel_flag.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            if taps.is_enabled() {
                let v_sketch: Vec<f32> = out.decoded_video_f32.iter().copied().take(256).collect();
                taps.record_f32(
                    "decoded_video",
                    None,
                    out.decoded_video_shape.to_vec(),
                    &v_sketch,
                );
                if let (Some(wav), Some(a_shape)) =
                    (&out.decoded_audio_waveform_f32, out.decoded_audio_shape)
                {
                    let a_sketch: Vec<f32> = wav.iter().copied().take(256).collect();
                    taps.record_f32("decoded_audio", None, a_shape.to_vec(), &a_sketch);
                }
            }
            out
        };

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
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

        ctx.set_stage("muxing");
        let mp4_bytes = mux_ltx25_mp4(
            &work_dir,
            decoded_w,
            decoded_h,
            (fps_num, fps_den),
            decoded_frames,
            &rgb_all,
            audio_tuple,
        )?;
        ctx.progress(1, 1);

        self.finalize_video_output(
            ctx,
            mp4_bytes,
            decoded_w,
            decoded_h,
            decoded_frames,
            exact_fps,
            has_audio,
            ts_out.audio_output_sample_rate,
            req.seed,
            req.prompt,
            peak_vram_bytes,
        )
    }
}

impl ModelPlugin for Ltx25Plugin {
    type Inputs = Ltx25GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &LTX_2_5_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(Ltx25GenerateInputs::FIELDS),
            "retake" => Some(Ltx25RetakeInputs::FIELDS),
            _ => None,
        }
    }

    fn is_excluded_adapter_slot(&self, slot_name: &str) -> bool {
        is_ltx25_detailing_slot(slot_name)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(Ltx25Session::load(engine, weights)?))
    }

    fn load_follower_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(Ltx25FollowerSession::load(engine, weights)?))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = if entrypoint.is_empty() {
            "generate"
        } else {
            entrypoint
        };
        if ep != "generate" && ep != "retake" {
            return Err(ModelError::InvalidInput(format!(
                "LTX-2.5 plugin does not support entrypoint `{ep}` (expected `generate` or `retake`)"
            )));
        }
        let (normalized, explicit_dfr, explicit_duration) = normalize_wire_payload(payload)?;
        if let Some(obj) = normalized.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep), k)?;
            }
        }
        let req = if ep == "retake" {
            let inputs = Ltx25RetakeInputs::from_wire_value(normalized)?;
            consume_retake_inputs(inputs)?
        } else {
            let inputs = Ltx25GenerateInputs::from_wire_value(normalized)?;
            consume_generate_inputs(inputs, explicit_dfr, explicit_duration)?
        };
        Ok(build_prepared_invocation(ep, req, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedLtx25Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput("LTX-2.5 received mismatched prepared request type".into())
            })?;
        if let Some(ref mut ff) = req.first_frame {
            ff.resolve("first_frame", MediaKind::Image, staged)?;
            if !req.explicit_dimensions
                && let Some(path) = ff.resolved().and_then(|r| r.path.as_deref())
                && let Some(hdr) = strassen_media::image::probe_file(path)
            {
                let (w, h) =
                    resolve_canvas_dimensions(req.resolution, None, Some((hdr.width, hdr.height)));
                req.width = w;
                req.height = h;
            }
        }
        if let Some(ref mut lf) = req.last_frame {
            lf.resolve("last_frame", MediaKind::Image, staged)?;
        }
        for (idx, kf) in req.keyframes.iter_mut().enumerate() {
            kf.image
                .resolve(&format!("keyframes.{idx}.image"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut aud) = req.audio_input {
            aud.resolve("audio_input", MediaKind::Audio, staged)?;
        }
        if let Some(ref mut vid) = req.video_input {
            vid.resolve("video_input", MediaKind::Video, staged)?;
        }
        if let Some(ref mut ret) = req.retake {
            ret.video.resolve("video", MediaKind::Video, staged)?;
        }
        if let Some(ref mut pick) = req.pickup {
            pick.take.resolve("pickup.take", MediaKind::Video, staged)?;
        }

        let ref_count = u32::from(req.first_frame.is_some())
            + u32::from(req.last_frame.is_some())
            + (req.keyframes.len() as u32)
            + u32::from(req.video_input.is_some());
        prepared.geometry = Some(
            DenoiseGeometry::video(req.width, req.height, req.num_frames)
                .with_reference_tokens(ref_count),
        );
        prepared
            .features
            .insert("width".into(), Value::from(req.width));
        prepared
            .features
            .insert("height".into(), Value::from(req.height));
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedLtx25Request>()
            .map_err(|_| {
                ModelError::InvalidInput("LTX-2.5 received mismatched prepared request type".into())
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let req = consume_generate_inputs(inputs, true, true)?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, SchemaError, StagedInputs};
    use serde_json::json;
    use strassen::plan::{
        DevicePrepPlan, DeviceRankCapacity, DynamicBound, MapWorkspaceResolver,
        OfflineUnknownResolver,
    };
    use strassen::StepYieldGate;
    use strassen_model::{ModelPlugin, PrepareMeta, RecordingProgressSink, TapRecorder};

    use super::*;

    #[test]
    fn spec_inputs_parity_retired_fields_and_calcifer_prompt_contract() {
        let plugin = Ltx25Plugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/ltx-2.5");
        assert_eq!(spec.family, "ltx25");
        let meta = PrepareMeta::default();

        // Calcifer structured prompt object works cleanly and sets Gemma pre-encode query.
        let prep = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": {"text": "Ocean waves rolling onto black sand at dawn", "references": []},
                    "duration": 5.0,
                    "resolution": "1080p",
                    "seed": 99,
                }),
                &meta,
            )
            .expect("structured prompt parses");
        assert_eq!(prep.features["mode"], json!("generate"));
        assert_eq!(prep.features["width"], json!(1920));
        assert_eq!(prep.features["height"], json!(1088));
        assert_eq!(prep.features["seed"], json!(99));
        let te = prep.text_pre_encode.as_ref().expect("gemma pre-encode");
        assert_eq!(te.all_layers_count, Some(LTX25_GEMMA_NUM_LAYERS));
        assert_eq!(te.packing.as_deref(), Some("gemma_interleaved"));
        assert_eq!(te.max_tokens, LTX25_GEMMA_MAX_TOKENS);
        assert!(te.add_special_tokens);
        assert!(te.parse_special);

        // Retired `steps` and `num_inference_steps` refused loudly.
        let err = plugin
            .prepare("generate", json!({"prompt": "hi", "steps": 8}), &meta)
            .unwrap_err();
        assert!(matches!(err, ModelError::Schema(SchemaError::RetiredField { .. })));

        // Non-empty negative_prompt refused loudly.
        let err = plugin
            .prepare(
                "generate",
                json!({"prompt": "hi", "negative_prompt": "blurry"}),
                &meta,
            )
            .unwrap_err();
        assert!(err.to_string().contains("negative_prompt"));

        // Non-string/non-object prompt (e.g. 42) refused loudly.
        assert!(plugin.prepare("generate", json!({"prompt": 42}), &meta).is_err());

        // Unknown fields rejected strictly.
        let err = plugin
            .prepare("generate", json!({"prompt": "hi", "unknown_flag": true}), &meta)
            .unwrap_err();
        assert!(matches!(err, ModelError::Schema(SchemaError::UnknownField { .. })));
    }

    #[test]
    fn four_k_dfr_retake_pickup_and_portrait_first_frame_resolution() {
        let plugin = Ltx25Plugin::new();
        let meta = PrepareMeta::default();

        // 4K auto-enables DFR + spatial_upscalings=2.
        let prep_4k = plugin
            .prepare("generate", json!({"prompt": "4k aerial shot", "resolution": "4K"}), &meta)
            .expect("4K prepares");
        assert_eq!(prep_4k.features["dfr"], json!(true));
        assert_eq!(prep_4k.features["spatial_upscalings"], json!(2));

        // Explicit dfr=false with 4K fails loudly.
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"prompt": "bad", "resolution": "4k", "dfr": false}),
                    &meta
                )
                .is_err()
        );

        // Retake entrypoint parses cleanly with Calcifer Media object + redo alias.
        let vid_digest =
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let prep_retake = plugin
            .prepare(
                "retake",
                json!({
                    "video": {"file": vid_digest, "type": "video", "description": "", "latents": null, "own": false},
                    "start_s": 1.0,
                    "end_s": 3.5,
                    "redo": "audio",
                    "prompt": "Thunder rumbles in the distance",
                }),
                &meta,
            )
            .expect("retake parses");
        assert_eq!(prep_retake.features["mode"], json!("retake"));
        assert_eq!(prep_retake.features["retake_redo"], json!("sound"));

        // Pickup + last_frame refused loudly.
        let img_digest =
            "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({
                        "prompt": "continue shot",
                        "pickup": {"take": vid_digest, "out_frame": 40},
                        "last_frame": img_digest,
                    }),
                    &meta
                )
                .is_err()
        );

        // Portrait first_frame late staging updates width/height to portrait canvas.
        let tmp = tempfile::tempdir().unwrap();
        let img_path = tmp.path().join("portrait.png");
        let rgb = vec![64u8; 720 * 1280 * 3];
        let png = strassen_media::image::encode_png_rgb(&rgb, 720, 1280).unwrap();
        fs::write(&img_path, png).unwrap();

        let mut prep_i2v = plugin
            .prepare(
                "generate",
                json!({"prompt": "portrait motion", "first_frame": img_digest, "resolution": "720p"}),
                &meta,
            )
            .unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            img_digest,
            MediaKind::Image,
            img_path,
        ));
        plugin.resolve_staged_prepared(&mut prep_i2v, &staged).unwrap();
        let w = prep_i2v.features["width"].as_u64().unwrap();
        let h = prep_i2v.features["height"].as_u64().unwrap();
        assert!(h > w, "expected portrait canvas for portrait first_frame, got {w}x{h}");
    }

    #[test]
    fn left_padding_and_pure_rust_wav_decode_parity() {
        let padded_len = resolve_ltx25_padded_seq_len(
            17,
            Some(LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS),
            Some(LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS),
            LTX25_GEMMA_MAX_TOKENS,
        );
        assert_eq!(padded_len, 1024);

        let raw = vec![0x3f_u8; 4 * 8 * 2]; // seq=4, hidden_dim=8, BF16
        let (padded, mask, out_len) =
            left_pad_ltx25_hidden_states(&raw, 4, 8, None, 10).unwrap();
        assert_eq!(out_len, 10);
        assert_eq!(padded.len(), 10 * 8 * 2);
        assert_eq!(mask, vec![false, false, false, false, false, false, true, true, true, true]);
        assert!(padded[..6 * 16].iter().all(|&b| b == 0));
        assert!(padded[6 * 16..].iter().all(|&b| b == 0x3f));
    }

    #[test]
    fn dry_run_tape_captures_two_stage_and_4k_dfr_dynamic_bounds() {
        let tape = build_ltx25_dry_run_tape(
            3840,
            2176,
            121,
            24.0,
            true,
            true,
            2,
            2,
            DType::Bf16,
        )
        .expect("4K DFR tape builds");
        assert_eq!(tape.ops.len(), 6);
        assert!(matches!(
            tape.ops[2].dynamic_bound,
            Some(DynamicBound::RegimeTransition { .. })
        ));
        assert!(matches!(
            tape.ops[3].dynamic_bound,
            Some(DynamicBound::TilePlanBound { max_tiles: 4, .. })
        ));
        assert!(matches!(
            tape.ops[4].dynamic_bound,
            Some(DynamicBound::TilePlanBound { .. })
        ));
        assert_eq!(tape.collective_bytes_per_rank.len(), 2);

        let offline = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 2).offline_quote();
        assert!(offline.has_unknowns());

        let mut resolver = MapWorkspaceResolver::new();
        for op in &tape.ops {
            if let Some(ref tag) = op.vendor_plan_tag {
                resolver = resolver.with_plan(tag.clone(), 16 * 1024 * 1024);
            }
        }
        let plan = DevicePrepPlan::prepare(&tape, &resolver, 2);
        let caps = [
            DeviceRankCapacity {
                rank: 0,
                total_bytes: Some(80 * 1024 * 1024 * 1024),
                usable_bytes: Some(70 * 1024 * 1024 * 1024),
            },
            DeviceRankCapacity {
                rank: 1,
                total_bytes: Some(80 * 1024 * 1024 * 1024),
                usable_bytes: Some(70 * 1024 * 1024 * 1024),
            },
        ];
        assert!(plan.check_admission(&caps).is_ok());
    }

    #[test]
    fn graph_key_invalidates_across_stage_resolution_frames_audio_keyframes_and_ranks() {
        let k0 = build_ltx25_graph_key(
            1, 0, 0, "stage1", 960, 544, 121, true, 0, false, 0, &[0], DType::Bf16,
        )
        .unwrap();
        let k_s2 = build_ltx25_graph_key(
            1, 0, 0, "stage2", 1920, 1088, 121, true, 0, false, 0, &[0], DType::Bf16,
        )
        .unwrap();
        let k_frames = build_ltx25_graph_key(
            1, 0, 0, "stage1", 960, 544, 241, true, 0, false, 0, &[0], DType::Bf16,
        )
        .unwrap();
        let k_no_aud = build_ltx25_graph_key(
            1, 0, 0, "stage1", 960, 544, 121, false, 0, false, 0, &[0], DType::Bf16,
        )
        .unwrap();
        let k_kf = build_ltx25_graph_key(
            1, 0, 0, "stage1", 960, 544, 121, true, 2, false, 0, &[0], DType::Bf16,
        )
        .unwrap();
        let k_ranks = build_ltx25_graph_key(
            1, 0, 0, "stage1", 960, 544, 121, true, 0, false, 0, &[0, 1], DType::Bf16,
        )
        .unwrap();

        assert_ne!(k0.fingerprint(), k_s2.fingerprint());
        assert_ne!(k0.fingerprint(), k_frames.fingerprint());
        assert_ne!(k0.fingerprint(), k_no_aud.fingerprint());
        assert_ne!(k0.fingerprint(), k_kf.fingerprint());
        assert_ne!(k0.fingerprint(), k_ranks.fingerprint());
    }

    #[test]
    fn callbacks_forward_yield_gate_progress_and_taps_record_av_stages() {
        let gate = StepYieldGate::new_arc();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut sink = RecordingProgressSink::default();
        {
            let mut cbs = RunCtxCallbacks {
                sink: &mut sink,
                step_offset: 0,
                total_steps: 12,
                cancel: Arc::clone(&cancel),
                yield_gate: Some(Arc::clone(&gate)),
            };
            assert!(cbs.yield_gate().is_some());
            assert!(!cbs.cancel_token().load(Ordering::Acquire));
            cbs.on_progress(1, 12, 0.95);
            cbs.on_progress(2, 12, 0.72);
        }
        assert_eq!(sink.progress_events.len(), 2);
        assert_eq!(sink.progress_events[0], (1, 12, Some(0.95)));

        // Multi-stage (8 + 3 = 11) and 2-piece retake (2 × 11 = 22) progress must stay monotonic.
        let mut two_stage_sink = RecordingProgressSink::default();
        {
            let mut cbs = RunCtxCallbacks { sink: &mut two_stage_sink, step_offset: 0, total_steps: 11, cancel: Arc::clone(&cancel), yield_gate: None };
            for i in 0..8 { crate::runner::report_step_progress(&mut cbs, 0, i, 8, 0.9); }
            for i in 0..3 { crate::runner::report_step_progress(&mut cbs, 8, i, 3, 0.3); }
        }
        assert_eq!(
            two_stage_sink.progress_events.iter().map(|&(d, t, _)| (d, t)).collect::<Vec<_>>(),
            (1..=11).map(|d| (d, 11)).collect::<Vec<_>>()
        );
        let mut retake_sink = RecordingProgressSink::default();
        for piece in 0..2 {
            let mut cbs = RunCtxCallbacks { sink: &mut retake_sink, step_offset: piece * 11, total_steps: 22, cancel: Arc::clone(&cancel), yield_gate: None };
            for i in 0..8 { crate::runner::report_step_progress(&mut cbs, 0, i, 8, 0.5); }
            for i in 0..3 { crate::runner::report_step_progress(&mut cbs, 8, i, 3, 0.25); }
        }
        assert_eq!(
            retake_sink.progress_events.iter().map(|&(d, t, _)| (d, t)).collect::<Vec<_>>(),
            (1..=22).map(|d| (d, 22)).collect::<Vec<_>>()
        );

        let mut taps = TapRecorder::enabled();
        taps.record_f32("gemma_prompt_embeds", None, vec![1, 4, 8], &[0.1_f32; 32]);
        taps.record_f32("decoded_video", None, vec![1, 3, 9, 32, 32], &[0.5_f32; 64]);
        taps.record_f32("decoded_audio", None, vec![1, 2, 48000], &[0.02_f32; 64]);
        let report = taps.to_report("_/ltx-2.5", "bf16", 42);
        assert_eq!(report.taps.len(), 3);
    }

    #[test]
    fn rational_fps_preserved_across_mux_config_and_live_mp4() {
        assert_eq!(resolve_ltx25_mux_fps(24.0, None), (24, 1, 24.0));
        assert_eq!(resolve_ltx25_mux_fps(23.976, None), (24000, 1001, 24000.0 / 1001.0));
        assert_eq!(resolve_ltx25_mux_fps(29.97, None), (30000, 1001, 30000.0 / 1001.0));
        assert_eq!(resolve_ltx25_mux_fps(24.5, None), (49, 2, 24.5));
        assert_eq!(resolve_ltx25_mux_fps(24.0, Some((30000, 1001))), (30000, 1001, 30000.0 / 1001.0));
        assert_eq!(resolve_ltx25_mux_fps(24.0, Some((48, 2))), (24, 1, 24.0));

        let dir = tempfile::tempdir().unwrap();
        assert_eq!(build_ltx25_mp4_config(&dir.path().join("n.mp4"), 32, 32, (24000, 1001), None).fps_rational, Some((24000, 1001)));
        let cfg_int = build_ltx25_mp4_config(&dir.path().join("i.mp4"), 32, 32, (24, 1), None);
        assert_eq!((cfg_int.fps_rational, cfg_int.fps), (None, 24));

        if !strassen_media::mux::ffmpeg_available() || !strassen_media::mux::ffprobe_available() {
            return;
        }
        let rgb = vec![120u8; 8 * 32 * 32 * 3];
        for (req_fps, exp_num, exp_den) in [(23.976, 24000u32, 1001u32), (29.97, 30000, 1001)] {
            let (num, den, exact) = resolve_ltx25_mux_fps(req_fps, None);
            let sub = dir.path().join(format!("mux_{exp_num}_{exp_den}"));
            fs::create_dir_all(&sub).unwrap();
            let mp4 = sub.join("verified.mp4");
            fs::write(&mp4, mux_ltx25_mp4(&sub, 32, 32, (num, den), 8, &rgb, None).unwrap()).unwrap();
            let probed = probe_mp4(&mp4).unwrap();
            assert_eq!((probed.fps_num, probed.fps_den), (exp_num, exp_den));
            assert!((probed.fps() - exact).abs() < 1e-6);
        }
    }
}
