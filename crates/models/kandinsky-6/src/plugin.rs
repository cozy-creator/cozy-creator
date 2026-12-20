//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **Kandinsky 6.0**
//! (`_/kandinsky-6`, `cr-408` Wave 3B).
//!
//! Single-source-of-truth schemas flattened directly from
//! [`cozy_model_catalog::models::kandinsky_6`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unused_variables)]`, and `#![deny(clippy::rest_pat_in_fully_bound_structs)]`:
//! - All 6 TI2VA modes: T2AV, T2V, I2AV, FLF2AV, A2V lip-sync (44.1 kHz WAV), V2A foley (MP4)
//!   across Lite 3B & Pro 29B, PiFlow 10-step distill & Base 50-step CFG (using named [`CfgArgs`]).
//! - VSR 2.0 video super-resolution (2× / 2.25× / 4×) with bounded temporal decode windows,
//!   Hann-blended spatial tiling, [`Kandinsky6SRLatentUpscalerBank`], and original stereo audio
//!   preservation.
//! - Multi-GPU Ulysses Sequence Parallelism via [`Kandinsky6MultiRankDriver`] (zero `cozy-runtime`
//!   dependency), [`StepYieldGate`] preemption on every step, [`TapRecorder`] parity hooks,
//!   Stage-1 [`DryRunTape`] + [`DynamicBound`] memory planning, and structural [`GraphKey`].

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cozy_model_catalog::models::kandinsky_6::{
    GenerateInput, GenerateInputFields, SPEC as KANDINSKY_6_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, ModelWorkload, QuantPolicy,
};
use strassen::ctx::StepCtx;
use strassen::engine::{Engine, ProcessGroup};
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen::plan::{DryRunTape, DynamicBound, TapeOp};
use strassen::tensor::{DType, Tensor};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::{QuantLane, StepYieldGate};
use strassen_media::mux::{Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig};
use strassen_model::{
    CompanionSlotSpec, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    QUANT_POLICY_RESOURCE_KEY, Result, RunCtx, TextEncodeRequest, UlyssesDriver, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::audio::MelConverter44k;
#[cfg(feature = "cuda")]
use crate::audio::{MmaudioBigVganVocoder, MmaudioVae, MmaudioVaeConfig, MmaudioVocoderConfig};
use crate::clip::{ClipTextEncoder, ClipTokenizer};
#[cfg(feature = "cuda")]
use crate::clip::ClipTextConfig;
use crate::config::{
    KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_DEFAULT_FRAMES, KANDINSKY6_DEFAULT_HEIGHT,
    KANDINSKY6_DEFAULT_SHIFT, KANDINSKY6_DEFAULT_WIDTH, KANDINSKY6_FPS,
    KANDINSKY6_QWEN_CROP_START, KANDINSKY6_SPATIAL_STRIDE, KANDINSKY6_TEXT_MAX_LEN,
    audio_latent_frames, snap_video_frames, video_latent_frames,
};
#[cfg(feature = "cuda")]
use crate::config::Kandinsky6Config;
#[cfg(feature = "cuda")]
use crate::dit::Kandinsky6Dit;
use crate::pipeline::{
    Kandinsky6ConditioningMedia, Kandinsky6GenerateParams, Kandinsky6Mode, Kandinsky6Output,
    Kandinsky6Pipeline, Kandinsky6TextConditioning, format_kandinsky6_qwen_prompt,
};
use crate::sr::{
    KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE, KANDINSKY6_SR_DEFAULT_MIN_OVERLAP,
    KANDINSKY6_SR_DEFAULT_SCALE, KANDINSKY6_SR_DEFAULT_STEPS,
    KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT, KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES,
    KANDINSKY6_SR_VAE_SPATIAL_STRIDE, KANDINSKY6_SR_VAE_TEMPORAL_STRIDE, Kandinsky6SRParams,
    Kandinsky6SRPipeline, resolve_sr_output_geometry, select_sr_tile_size,
};
#[cfg(feature = "cuda")]
use crate::sr::{
    Kandinsky6SRConfig, Kandinsky6SRLatentUpscalerBank, Kandinsky6SRLatentUpscalerConfig,
    Kandinsky6SRTransformer3DModel, Kandinsky6SRVAE, Kandinsky6SRVaeConfig,
    looks_like_kandinsky6_sr_component,
};
#[cfg(feature = "cuda")]
use crate::video_vae::{AutoencoderKLHunyuanVideo, HunyuanVideoVaeConfig};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Minimum allowed duration (seconds) for Kandinsky 6.0 generation.
pub const KANDINSKY6_MIN_DURATION_SECS: f64 = 1.0;
/// Maximum allowed duration (seconds) for Kandinsky 6.0 generation.
pub const KANDINSKY6_MAX_DURATION_SECS: f64 = 10.0;
/// Hard cap on raw RGB8 input bytes decoded by Kandinsky 6.0 VSR (`4 GiB`).
const KANDINSKY6_VSR_MAX_DECODE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum input video duration (seconds) accepted by Kandinsky 6.0 VSR.
const KANDINSKY6_VSR_MAX_DURATION_SECS: f64 = 30.0;
/// Maximum input frame count accepted by Kandinsky 6.0 VSR (`30 s` at `24 fps`).
const KANDINSKY6_VSR_MAX_FRAMES: usize = 720;
/// Target peak host FP32 Hann-blend accumulator budget per streamed VSR temporal window (`2 GiB`).
const KANDINSKY6_VSR_TARGET_WINDOW_ACC_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum frames per streamed VSR temporal window (`1 + 16 * 4 = 65` frames).
const KANDINSKY6_VSR_MAX_WINDOW_FRAMES: usize = 65;

/// Resource key under [`WeightSlots`] carrying an optional multi-GPU Ulysses Sequence Parallelism
/// driver attached by the runtime host when `target_devices.len() > 1`.
pub const KANDINSKY6_MULTI_RANK_RESOURCE_KEY: &str = "kandinsky_6.multi_rank_driver";

/// Host-encoded conditioning payload broadcast from Rank 0 to DiT-only follower GPUs during
/// multi-GPU Kandinsky 6.0 Ulysses Sequence Parallelism.
pub struct Kandinsky6FollowerPayload {
    pub qwen_bf16: Arc<Vec<u8>>,
    pub qwen_seq_len: usize,
    pub qwen_hidden_dim: usize,
    pub attention_mask: Arc<Option<Vec<Vec<bool>>>>,
    pub clip_pooled_f32: Arc<Vec<f32>>,
    pub clip_pooled_dim: usize,
    pub neg_qwen_host: Arc<Option<(Vec<u8>, usize, usize)>>,
    pub neg_attention_mask: Arc<Option<Vec<Vec<bool>>>>,
    pub neg_clip_pooled_f32: Option<Arc<Vec<f32>>>,
    pub ref_image_latents: Arc<Option<(Vec<f32>, [usize; 5])>>,
    pub ref_video_latent: Arc<Option<(Vec<f32>, [usize; 5])>>,
    pub ref_audio_latent: Arc<Option<(Vec<f32>, [usize; 3])>>,
    pub active_loras: Arc<LoraSet>,
    pub dit_lane: QuantLane,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

/// Abstract multi-rank Ulysses execution driver for Kandinsky 6.0 (keeps `kandinsky-6` acyclic
/// with zero `cozy-runtime` dependency).
pub trait Kandinsky6MultiRankDriver: Send + Sync {
    /// Total participating GPU ranks (`>= 2`).
    fn world_size(&self) -> usize;

    /// Run Rank 0 + DiT-only follower ranks in lockstep over NCCL Ulysses Sequence Parallelism.
    #[allow(clippy::too_many_arguments)]
    fn run_generate(
        &self,
        pipeline: &mut Kandinsky6Pipeline,
        ctx: StepCtx,
        params: &Kandinsky6GenerateParams,
        text: &Kandinsky6TextConditioning,
        media: &Kandinsky6ConditioningMedia,
        follower: Kandinsky6FollowerPayload,
        yield_gate: Option<Arc<StepYieldGate>>,
        on_step: &mut (dyn FnMut(usize, usize) + Send),
    ) -> strassen::Result<Kandinsky6Output>;
}

/// Type-erased [`WeightSlots`] wrapper around a [`Kandinsky6MultiRankDriver`].
pub struct Kandinsky6MultiRankHandle(pub Arc<dyn Kandinsky6MultiRankDriver>);

/// Resolve Kandinsky 6.0 canvas dimensions from an optional aspect ratio pair or first-frame
/// dimensions (`16`-pixel aligned) via [`strassen_media::fit::video_canvas`].
pub fn resolve_kandinsky6_canvas(
    aspect: Option<(f64, f64)>,
    first_frame: Option<(u32, u32)>,
) -> (u32, u32) {
    let rule = strassen_media::fit::VideoCanvasRule::new(
        strassen_media::fit::SizeRule::new(KANDINSKY6_SPATIAL_STRIDE, 256, 2048),
        KANDINSKY6_DEFAULT_WIDTH,
        KANDINSKY6_DEFAULT_HEIGHT,
    );
    strassen_media::fit::video_canvas(rule, aspect, first_frame)
}

/// Build the canonical `TextEncodeRequest` for Kandinsky 6.0's Qwen2.5-VL-7B `FinalNorm` prompt
/// encoder (`drop_idx = 129`, `max_tokens = 512 + 129`, `add_special_tokens = false`,
/// `parse_special = true`).
pub fn kandinsky6_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = format_kandinsky6_qwen_prompt(prompt);
    let mut req = TextEncodeRequest::new(
        formatted,
        KANDINSKY6_TEXT_MAX_LEN + KANDINSKY6_QWEN_CROP_START,
    )
    .with_chat_template_tokens(false, true)
    .with_drop_idx(KANDINSKY6_QWEN_CROP_START);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Single-source-of-truth typed wire inputs for `kandinsky-6/generate`, flattening
/// [`cozy_model_catalog::models::kandinsky_6::GenerateInput`] plus runtime canvas/VSR controls.
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Kandinsky 6.0 native 44.1 kHz audio and video generation (Lite 3B and Pro 29B, PiFlow 10-step distill and base 50-step)."
)]
pub struct Kandinsky6GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    #[cozy(range(5..=245))]
    pub num_frames: Option<i64>,
    #[cozy(gt = 0.0, le = 120.0)]
    pub fps: Option<f64>,
    #[cozy(range(16..=4096))]
    pub width: Option<i64>,
    #[cozy(range(16..=4096))]
    pub height: Option<i64>,
    #[cozy(default = false)]
    pub upscale: bool,
    #[cozy(alias = "scale")]
    pub resolution_scale: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0)]
    pub lq_noise_scale: Option<f64>,
    #[cozy(ge = 0.0, le = 1.0)]
    pub min_overlap: Option<f64>,
}

/// Single-source-of-truth typed wire inputs for `kandinsky-6/upscale`, flattening
/// [`cozy_model_catalog::models::kandinsky_6::UpscaleInput`].
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "Kandinsky 6.0 VSR 2.0 2-step Full HD video super-resolution (2x / 2.25x / 4x)."
)]
pub struct Kandinsky6UpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    #[cozy(default = 0.2, ge = 0.0, le = 1.0)]
    pub min_overlap: f64,
    #[cozy(gt = 0.0, le = 120.0)]
    pub fps: Option<f64>,
    #[cozy(default = "")]
    pub prompt: String,
}

#[derive(Debug, Clone)]
struct NormalizedKandinsky6Request {
    prompt: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    num_frames: u32,
    fps: f64,
    steps: Option<usize>,
    guidance_scale: Option<f32>,
    seed: u64,
    generate_audio: bool,
    upscale: bool,
    resolution_scale: f64,
    lq_noise_scale: f64,
    min_overlap: f64,
    first_frame: Option<StagedMedia>,
    last_frame: Option<StagedMedia>,
    audio_input: Option<StagedMedia>,
    video_input: Option<StagedMedia>,
    explicit_dimensions: bool,
    adjustments: Vec<Value>,
}

impl NormalizedKandinsky6Request {
    fn inferred_mode(&self) -> Kandinsky6Mode {
        if self.video_input.is_some() {
            Kandinsky6Mode::V2a
        } else if self.audio_input.is_some() {
            Kandinsky6Mode::A2v
        } else if self.first_frame.is_some() && self.last_frame.is_some() {
            Kandinsky6Mode::Flf2av
        } else if self.first_frame.is_some() {
            Kandinsky6Mode::I2av
        } else if self.generate_audio {
            Kandinsky6Mode::T2av
        } else {
            Kandinsky6Mode::T2v
        }
    }

    fn tiling_scale(&self) -> usize {
        if (self.resolution_scale - 4.0).abs() < 1e-6 {
            4
        } else {
            2
        }
    }
}

fn validate_sr_scale(scale: f64) -> Result<f64> {
    if !scale.is_finite()
        || ((scale - 2.0).abs() >= 1e-6
            && (scale - 2.25).abs() >= 1e-6
            && (scale - 4.0).abs() >= 1e-6)
    {
        return Err(ModelError::InvalidInput(format!(
            "Kandinsky 6.0 VSR `resolution_scale` ({scale}) must be 2, 2.25, or 4"
        )));
    }
    Ok(scale)
}

/// Normalize Calcifer structured prompt objects (`{"text": "...", "references": [...]}`) to plain
/// strings before strict `#[derive(ModelInputs)]` parsing, rejecting non-string/non-object types.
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

fn normalize_wire_payload(mut payload: Value) -> Result<Value> {
    if payload.is_null() {
        payload = json!({});
    }
    let Some(obj) = payload.as_object_mut() else {
        return Err(ModelError::InvalidInput(
            "Kandinsky 6.0 request payload must be a JSON object".into(),
        ));
    };
    normalize_prompt_field(obj, "prompt")?;
    normalize_prompt_field(obj, "instructions")?;
    normalize_prompt_field(obj, "negative_prompt")?;
    // Normalize empty string aspect_ratio to null so `Option<AspectRatio>` accepts it cleanly.
    if obj
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().is_empty())
    {
        obj.insert("aspect_ratio".to_owned(), Value::Null);
    }
    Ok(payload)
}

fn consume_generate_inputs(inputs: Kandinsky6GenerateInputs) -> Result<NormalizedKandinsky6Request> {
    let Kandinsky6GenerateInputsFields {
        catalog,
        num_frames,
        fps,
        width,
        height,
        upscale,
        resolution_scale,
        lq_noise_scale,
        min_overlap,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        negative_prompt,
        first_frame,
        last_frame,
        audio_input,
        video_input,
        duration_s,
        aspect_ratio,
        steps,
        guidance_scale,
        seed,
        audio,
    } = catalog.into_fields();

    if last_frame.is_some() && first_frame.is_none() {
        return Err(ModelError::InvalidInput(
            "Kandinsky 6.0 `last_frame` requires `first_frame` (first+last keyframe mode); \
             conditioning on `last_frame` alone is not supported"
                .into(),
        ));
    }
    if upscale && video_input.is_none() {
        return Err(ModelError::InvalidInput(
            "Kandinsky 6.0 VSR `upscale` requires a `video` (or `video_input`) staged input".into(),
        ));
    }

    let resolution_scale = validate_sr_scale(resolution_scale.unwrap_or(KANDINSKY6_SR_DEFAULT_SCALE))?;
    let lq_noise_scale = lq_noise_scale.unwrap_or(KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE);
    let min_overlap = min_overlap.unwrap_or(KANDINSKY6_SR_DEFAULT_MIN_OVERLAP);
    if !min_overlap.is_finite() || !(0.0..1.0).contains(&min_overlap) {
        return Err(ModelError::InvalidInput(format!(
            "`min_overlap` ({min_overlap}) must be in [0, 1)"
        )));
    }
    let fps = fps.unwrap_or(KANDINSKY6_FPS);

    let steps = match steps {
        None => None,
        Some(s) if (1..=200).contains(&s) => Some(s as usize),
        Some(other) => {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 `steps` ({other}) must be in 1..=200"
            )));
        }
    };
    let guidance_scale = match guidance_scale {
        None => None,
        Some(g) if g.is_finite() && (0.0..=30.0).contains(&g) => Some(g as f32),
        Some(other) => {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 `guidance_scale` ({other}) must be in [0.0, 30.0]"
            )));
        }
    };

    let (default_w, default_h) = match aspect_ratio {
        Some(ref ar) => resolve_kandinsky6_canvas(Some((ar.width_part(), ar.height_part())), None),
        None => resolve_kandinsky6_canvas(None, None),
    };
    let explicit_dimensions = width.is_some() || height.is_some() || aspect_ratio.is_some();
    let mut adjustments = Vec::new();
    let (resolved_w, resolved_h) = if width.is_some() || height.is_some() {
        let rule = strassen_media::fit::SizeRule::new(
            KANDINSKY6_SPATIAL_STRIDE,
            KANDINSKY6_SPATIAL_STRIDE,
            4096,
        );
        let (w, h, warn) = rule.snap_explicit_size(
            width.map_or(u64::from(default_w), |v| v as u64),
            height.map_or(u64::from(default_h), |v| v as u64),
        );
        if let Some(msg) = warn {
            tracing::warn!(model = "kandinsky-6", "{msg}");
            adjustments.push(json!({ "kind": "clamped", "field": "dimensions", "message": msg }));
        }
        (w, h)
    } else {
        (default_w, default_h)
    };

    let resolved_frames = if let Some(nf) = num_frames {
        snap_video_frames(nf as u32)
    } else {
        let raw_frames = (duration_s * fps).round().max(5.0) as u32;
        snap_video_frames(raw_frames)
    };

    Ok(NormalizedKandinsky6Request {
        prompt,
        negative_prompt,
        width: resolved_w,
        height: resolved_h,
        num_frames: resolved_frames,
        fps,
        steps,
        guidance_scale,
        seed: seed.unwrap_or(42),
        generate_audio: audio,
        upscale,
        resolution_scale,
        lq_noise_scale,
        min_overlap,
        first_frame,
        last_frame,
        audio_input,
        video_input,
        explicit_dimensions,
        adjustments,
    })
}

fn consume_upscale_inputs(inputs: Kandinsky6UpscaleInputs) -> Result<NormalizedKandinsky6Request> {
    let Kandinsky6UpscaleInputsFields {
        catalog,
        min_overlap,
        fps,
        prompt,
    } = inputs.into_fields();
    let UpscaleInputFields {
        video,
        resolution_scale,
        steps,
        lq_noise_scale,
        seed,
    } = catalog.into_fields();

    let resolution_scale = validate_sr_scale(resolution_scale)?;
    if !min_overlap.is_finite() || !(0.0..1.0).contains(&min_overlap) {
        return Err(ModelError::InvalidInput(format!(
            "`min_overlap` ({min_overlap}) must be in [0, 1)"
        )));
    }
    let steps = steps.map(|s| s as usize);

    Ok(NormalizedKandinsky6Request {
        prompt,
        negative_prompt: String::new(),
        width: KANDINSKY6_DEFAULT_WIDTH,
        height: KANDINSKY6_DEFAULT_HEIGHT,
        num_frames: KANDINSKY6_DEFAULT_FRAMES,
        fps: fps.unwrap_or(KANDINSKY6_FPS),
        steps,
        guidance_scale: None,
        seed: seed.unwrap_or(42),
        generate_audio: true,
        upscale: true,
        resolution_scale,
        lq_noise_scale,
        min_overlap,
        first_frame: None,
        last_frame: None,
        audio_input: None,
        video_input: Some(video),
        explicit_dimensions: false,
        adjustments: Vec::new(),
    })
}

fn build_prepared_invocation(
    entrypoint: &str,
    req: NormalizedKandinsky6Request,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::new();
    features.insert("width".into(), Value::from(req.width));
    features.insert("height".into(), Value::from(req.height));
    features.insert("num_frames".into(), Value::from(req.num_frames));
    features.insert("fps".into(), Value::from(req.fps));
    features.insert("seed".into(), Value::from(req.seed));
    features.insert("audio".into(), Value::from(req.generate_audio));
    features.insert("upscale".into(), Value::from(req.upscale));
    if req.upscale {
        features.insert("resolution_scale".into(), Value::from(req.resolution_scale));
    }
    features.insert(
        "mode".into(),
        if req.upscale {
            Value::String("vsr".into())
        } else {
            serde_json::to_value(req.inferred_mode()).unwrap_or_else(|_| Value::String("t2av".into()))
        },
    );
    if let Some(s) = req.steps {
        features.insert("steps".into(), Value::from(s));
    }
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref res_mode) = meta.residency_mode {
        features.insert("residency_mode".into(), res_mode.clone());
    }

    let geometry = Some(
        DenoiseGeometry::video(req.width, req.height, req.num_frames).with_reference_tokens(
            u32::from(req.first_frame.is_some()) + u32::from(req.last_frame.is_some()),
        ),
    );
    let text_pre_encode = if req.upscale {
        None
    } else {
        Some(kandinsky6_text_encode_request(&req.prompt, None))
    };

    let mut session_key_tags = BTreeMap::new();
    if req.upscale {
        session_key_tags.insert("mode".into(), "sr".into());
        session_key_tags.insert("tiling_scale".into(), req.tiling_scale().to_string());
    } else {
        session_key_tags.insert("mode".into(), "ti2va".into());
    }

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
        session_key_tags,
    }
}

/// Build a Stage-1 [`DryRunTape`] (`cr-415`) capturing Kandinsky 6.0's exact TI2VA (joint
/// audio-video CrossDiT + optional Base 50-step CFG regime + 3D HunyuanVideo VAE + MMAudio
/// BigVGAN vocoder) OR VSR 2.0 (Hann-blended spatial tile plan + temporal windowing) geometry
/// with zero hand-rolled VRAM formulas.
#[allow(clippy::too_many_arguments)]
pub fn build_kandinsky6_dry_run_tape(
    width: u32,
    height: u32,
    num_frames: u32,
    fps: f64,
    mode: Kandinsky6Mode,
    is_vsr: bool,
    resolution_scale: f64,
    use_cfg: bool,
    world_size: usize,
    dtype: DType,
) -> Result<DryRunTape> {
    let ranks = world_size.max(1);
    let elem_bytes = dtype.byte_size() as u64;

    if is_vsr {
        let snap = KANDINSKY6_SR_VAE_SPATIAL_STRIDE as usize;
        let (_tiling_scale, work_h, work_w, out_h, out_w) =
            resolve_sr_output_geometry(width as usize, height as usize, resolution_scale, snap)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let (tile_h, tile_w) = select_sr_tile_size(
            &[(512, 512), (384, 672), (672, 384)],
            work_w as u32,
            work_h as u32,
        );
        let tiles_y = work_h.div_ceil(tile_h.max(1));
        let tiles_x = work_w.div_ceil(tile_w.max(1));
        let max_tiles = tiles_y.saturating_mul(tiles_x).max(1);
        let t_win = (num_frames as usize).min(KANDINSKY6_VSR_MAX_WINDOW_FRAMES);
        let t_lat = (t_win - 1) / (KANDINSKY6_SR_VAE_TEMPORAL_STRIDE as usize) + 1;
        let h_lat = tile_h / snap;
        let w_lat = tile_w / snap;

        let mut tape = DryRunTape::new("kandinsky6_vsr");
        let op_enc = tape.record_op(TapeOp::new(
            "kvae_encode_window",
            vec![vec![1, 3, t_win, work_h, work_w]],
            vec![vec![1, 16, t_lat, work_h / snap, work_w / snap]],
            dtype,
        ));
        let tile_act_bytes = ((t_lat * h_lat * w_lat) as u64)
            .saturating_mul(2048)
            .saturating_mul(elem_bytes);
        let overlap_bytes = ((t_win * out_h * out_w * 3) as u64)
            .saturating_mul(4)
            .min(KANDINSKY6_VSR_TARGET_WINDOW_ACC_BYTES as u64);
        let op_dit = tape.record_op(
            TapeOp::new(
                "vsr_dit_tile_step",
                vec![vec![1, 32, t_lat, h_lat, w_lat]],
                vec![vec![1, 16, t_lat, h_lat, w_lat]],
                dtype,
            )
            .with_dynamic_bound(DynamicBound::TilePlanBound {
                max_tiles,
                tile_activation_bytes: tile_act_bytes,
                spatial_overlap_bytes: overlap_bytes,
            })
            .with_vendor_plan(format!("sdpa_vsr_t{t_lat}_h{h_lat}_w{w_lat}")),
        );
        let op_dec = tape.record_op(
            TapeOp::new(
                "kvae_decode_hann_blend",
                vec![vec![1, 16, t_lat, h_lat, w_lat]],
                vec![vec![1, 3, t_win, out_h, out_w]],
                dtype,
            )
            .with_release_after(op_dit + 1),
        );
        tape.record_transfer("vsr_window_rgb_h2d", (t_win * work_h * work_w * 3) as u64, op_enc, op_dec);
        tape.set_persistent_bytes((t_lat * (work_h / snap) * (work_w / snap) * 16 * 4) as u64);
        return Ok(tape);
    }

    let t_lat = video_latent_frames(num_frames);
    let h_lat = (height as usize) / 8;
    let w_lat = (width as usize) / 8;
    let duration_s = f64::from(num_frames.saturating_sub(1)) / fps.max(1.0);
    let a_lat = if mode == Kandinsky6Mode::T2v {
        0
    } else {
        audio_latent_frames(t_lat, fps)
    };
    let vis_shape = vec![1, t_lat, h_lat, w_lat, 16];
    let aud_shape = vec![1, a_lat.max(1), 20];

    let mut tape = DryRunTape::new("kandinsky6_ti2va");
    let op_proj = tape.record_op(TapeOp::new(
        "text_project",
        vec![vec![1, KANDINSKY6_TEXT_MAX_LEN, 3584], vec![1, 768]],
        vec![vec![1, KANDINSKY6_TEXT_MAX_LEN, 2048]],
        dtype,
    ));

    let mut dit_op = TapeOp::new(
        "cross_dit_av_step",
        vec![vis_shape.clone(), aud_shape.clone()],
        vec![vis_shape.clone(), aud_shape.clone()],
        dtype,
    )
    .with_vendor_plan(format!(
        "sdpa_k6_v{}x{}x{}_a{}_r{}",
        t_lat, h_lat, w_lat, a_lat, ranks
    ));
    if use_cfg {
        let extra = ((t_lat * h_lat * w_lat * 16 + a_lat * 20) as u64).saturating_mul(elem_bytes);
        dit_op = dit_op.with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "base_sft_cfg".to_owned(),
            transition_step: 0,
            worst_case_batch: 2,
            extra_bytes: extra,
        });
    }
    let op_dit = tape.record_op(dit_op);

    // 3D HunyuanVideo VAE spatial/temporal decode + BigVGAN 44.1 kHz vocoder.
    let vae_tile_bytes = ((t_lat.min(8) * h_lat * w_lat * 16) as u64).saturating_mul(elem_bytes);
    let op_vae = tape.record_op(
        TapeOp::new(
            "hunyuan_3d_vae_decode",
            vec![vis_shape],
            vec![vec![1, 3, num_frames as usize, height as usize, width as usize]],
            dtype,
        )
        .with_dynamic_bound(DynamicBound::TilePlanBound {
            max_tiles: (t_lat.div_ceil(4)).max(1),
            tile_activation_bytes: vae_tile_bytes,
            spatial_overlap_bytes: vae_tile_bytes / 4,
        })
        .with_release_after(op_dit + 1),
    );
    if a_lat > 0 {
        tape.record_op(
            TapeOp::new(
                "mmaudio_bigvgan_decode",
                vec![aud_shape],
                vec![vec![1, (duration_s * f64::from(KANDINSKY6_AUDIO_SAMPLE_RATE)).round() as usize]],
                DType::F32,
            )
            .with_release_after(op_vae + 1),
        );
    }

    let lat_bytes = ((t_lat * h_lat * w_lat * 16 + a_lat * 20) as u64) * 4;
    tape.record_transfer("text_cond_h2d", (KANDINSKY6_TEXT_MAX_LEN * 3584 * 2) as u64, op_proj, op_dit);
    tape.set_persistent_bytes(lat_bytes);
    if ranks > 1 {
        let per_rank = ((t_lat * h_lat * w_lat / ranks.max(1)) as u64)
            .saturating_mul(2048)
            .saturating_mul(elem_bytes);
        tape.set_collective_bytes_per_rank(vec![per_rank; ranks]);
    }
    Ok(tape)
}

/// Build a structural [`GraphKey`] (`cr-416`) that invalidates automatically across resolution,
/// frame count, TI2VA/VSR mode, resolution scale, CFG regime, LoRA epoch, attention policy,
/// dtype, and multi-GPU Ulysses rank topology.
#[allow(clippy::too_many_arguments)]
pub fn build_kandinsky6_graph_key(
    model_instance_id: u64,
    block_idx: usize,
    phase: u16,
    width: u32,
    height: u32,
    num_frames: u32,
    mode: Kandinsky6Mode,
    is_vsr: bool,
    resolution_scale_milli: u32,
    use_cfg: bool,
    lora_epoch: u64,
    ordered_ranks: &[u32],
    dtype: DType,
) -> Result<GraphKey> {
    let t_lat = video_latent_frames(num_frames);
    let h_lat = (height as usize) / 8;
    let w_lat = (width as usize) / 8;
    let regime = ExecutionRegime::new(format!(
        "k6:vsr={is_vsr}:mode={mode:?}:scale={resolution_scale_milli}:cfg={use_cfg}"
    ))
    .with_segments(vec![RefSegmentMeta {
        role_tag: u32::from(is_vsr),
        token_len: t_lat * h_lat * w_lat,
        start_offset: num_frames as usize,
    }]);
    let vis_sig = TensorSig::from_contiguous(&[1, t_lat, h_lat.max(1), w_lat.max(1), 16], dtype, 0)?;
    Ok(GraphKey::builder(block_idx, phase)
        .model_instance_id(model_instance_id)
        .regime(&regime)
        .lora_epoch(lora_epoch)
        .comm(0, ordered_ranks.to_vec())
        .io_sigs(vec![vis_sig])
        .captured_scalars_f32(&[
            width as f32,
            height as f32,
            num_frames as f32,
            resolution_scale_milli as f32,
            if use_cfg { 1.0 } else { 0.0 },
        ])
        .build())
}

/// Minimal pure-Rust RIFF/WAVE reader (PCM16 or IEEE float32, mono or stereo) resampled linearly
/// to 44.1 kHz mono F32 in `[-1.0, 1.0]` for A2V lip-sync conditioning.
pub fn load_wav_mono_44k(path: &Path) -> Result<Vec<f32>> {
    let data = fs::read(path).map_err(|e| {
        ModelError::InvalidInput(format!("failed to read audio_input {}: {e}", path.display()))
    })?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(ModelError::InvalidInput(format!(
            "unsupported audio_input {}: expected RIFF/WAVE PCM16 or IEEE float32 WAV",
            path.display()
        )));
    }
    let mut offset = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    while offset + 8 <= data.len() {
        let id = &data[offset..offset + 4];
        let size = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start.saturating_add(size).min(data.len());
        let chunk = &data[payload_start..payload_end];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
        } else if id == b"data" {
            pcm_bytes = Some(chunk);
        }
        offset = payload_start.saturating_add(size + (size & 1));
    }

    let raw = pcm_bytes
        .ok_or_else(|| ModelError::InvalidInput("WAV file missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(ModelError::InvalidInput(
            "WAV file missing valid fmt chunk".into(),
        ));
    }
    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frames = raw.len() / (2 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([raw[i], raw[i + 1]]);
                    acc += f32::from(s) / 32768.0;
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        (3, 32) => {
            let frames = raw.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 4;
                    let s = f32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
                    acc += s;
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        _ => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported WAV format={audio_format} bits={bits_per_sample} (expected PCM16 or float32)"
            )));
        }
    };

    if sample_rate == KANDINSKY6_AUDIO_SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }
    let ratio = f64::from(KANDINSKY6_AUDIO_SAMPLE_RATE) / f64::from(sample_rate);
    let out_len = ((mono.len() as f64) * ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) / ratio;
        let idx = (src.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (src - src.floor()) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(resampled)
}

fn mux_kandinsky6_mp4(
    work_dir: &Path,
    width: u32,
    height: u32,
    fps: u32,
    num_frames: u32,
    rgb_all: &[u8],
    audio_stereo_f32: Option<(&[f32], &[f32], u32)>,
) -> Result<Vec<u8>> {
    let mp4_path = work_dir.join("kandinsky6_out.mp4");
    let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, width, height).with_preset("ultrafast");
    cfg.fps = fps.max(1);
    cfg.audio = audio_stereo_f32.map(|(_, _, sr)| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    let mut writer = Mp4StreamWriter::start(cfg)
        .map_err(|e| ModelError::Execution(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_all, num_frames as usize)
        .map_err(|e| ModelError::Execution(format!("MP4 mux video push: {e}")))?;
    if let Some((left, right, _sr)) = audio_stereo_f32 {
        writer
            .push_audio_stereo_f32(left, right)
            .map_err(|e| ModelError::Execution(format!("MP4 mux audio push: {e}")))?;
    }
    let _summary = writer
        .finish()
        .map_err(|e| ModelError::Execution(format!("MP4 mux finish: {e}")))?;
    fs::read(&mp4_path).map_err(|e| ModelError::Execution(format!("read muxed MP4: {e}")))
}

fn rgb8_frames_to_5d_tensor(
    ctx: &StepCtx,
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
) -> Result<Tensor> {
    let t = frames.len();
    let w = width as usize;
    let h = height as usize;
    let hw = w * h;
    let thw = t * hw;
    let mut ncthw = vec![0.0f32; 3 * thw];
    for (ti, rgb) in frames.iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                let src = (y * w + x) * 3;
                let dst = ti * hw + y * w + x;
                ncthw[dst] = f32::from(rgb[src]) / 127.5 - 1.0;
                ncthw[thw + dst] = f32::from(rgb[src + 1]) / 127.5 - 1.0;
                ncthw[2 * thw + dst] = f32::from(rgb[src + 2]) / 127.5 - 1.0;
            }
        }
    }
    let tensor = if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, t, h, w])?
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, t, h, w])?
    };
    Ok(tensor)
}

fn packed_rgb8_to_5d_tensor(
    ctx: &StepCtx,
    packed_rgb: &[u8],
    frame_count: usize,
    snapped_frames: usize,
    width: u32,
    height: u32,
) -> Result<Tensor> {
    let w = width as usize;
    let h = height as usize;
    let hw = w
        .checked_mul(h)
        .ok_or_else(|| ModelError::InvalidInput("VSR frame spatial size overflow".into()))?;
    let frame_bytes = hw
        .checked_mul(3)
        .ok_or_else(|| ModelError::InvalidInput("VSR RGB8 frame byte size overflow".into()))?;
    let thw = snapped_frames
        .checked_mul(hw)
        .ok_or_else(|| ModelError::InvalidInput("VSR temporal tensor size overflow".into()))?;
    let total_elems = thw
        .checked_mul(3)
        .ok_or_else(|| ModelError::InvalidInput("VSR tensor element count overflow".into()))?;
    let mut ncthw = vec![0.0f32; total_elems];
    for ti in 0..snapped_frames {
        let src_idx = ti.min(frame_count.saturating_sub(1));
        let rgb = &packed_rgb[src_idx * frame_bytes..(src_idx + 1) * frame_bytes];
        for y in 0..h {
            for x in 0..w {
                let src = (y * w + x) * 3;
                let dst = ti * hw + y * w + x;
                ncthw[dst] = f32::from(rgb[src]) / 127.5 - 1.0;
                ncthw[thw + dst] = f32::from(rgb[src + 1]) / 127.5 - 1.0;
                ncthw[2 * thw + dst] = f32::from(rgb[src + 2]) / 127.5 - 1.0;
            }
        }
    }
    let tensor = if ctx.engine().is_cuda() {
        ctx.from_host_f32_as_bf16(&ncthw, [1, 3, snapped_frames, h, w])?
    } else {
        ctx.from_host_f32(&ncthw, [1, 3, snapped_frames, h, w])?
    };
    Ok(tensor)
}

#[cfg(feature = "cuda")]
fn find_opt_comp(
    primary: &Arc<Checkpoint>,
    weights: &WeightSlots,
    slot_keys: &[&str],
    comp_names: &[&str],
) -> Option<(Arc<Checkpoint>, String)> {
    for &sk in slot_keys {
        if let Some(ckpt) = weights.checkpoint(sk) {
            for &name in comp_names {
                if ckpt.header().component(name).is_some() {
                    return Some((Arc::clone(ckpt), name.to_owned()));
                }
            }
        }
    }
    for &name in comp_names {
        if primary.header().component(name).is_some() {
            return Some((Arc::clone(primary), name.to_owned()));
        }
    }
    None
}

#[cfg(feature = "cuda")]
fn load_mel_converter_from_checkpoint(ck: &Checkpoint, comp_name: &str) -> MelConverter44k {
    let parse_f32_le = |raw: &[u8]| -> Option<Vec<f32>> {
        if !raw.len().is_multiple_of(4) {
            return None;
        }
        Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
        )
    };
    if let (Ok(win_raw), Ok(mel_raw)) = (
        ck.read(comp_name, "mel_converter.hann_window"),
        ck.read(comp_name, "mel_converter.mel_basis"),
    ) && let (Some(hann), Some(basis)) = (parse_f32_le(&win_raw), parse_f32_le(&mel_raw))
        && let Ok(conv) = MelConverter44k::from_buffers(hann, basis, 2048, 512, 128)
    {
        return conv;
    }
    MelConverter44k::analytical_44k()
}

#[cfg(feature = "cuda")]
fn load_clip_tokenizer_from_checkpoint(ck: &Checkpoint) -> Option<ClipTokenizer> {
    let comp = ck
        .header()
        .component("tokenizer_2")
        .or_else(|| ck.header().component("text_encoder_2"))?;
    let mut vocab_bytes: Option<Vec<u8>> = None;
    let mut merges_bytes: Option<Vec<u8>> = None;
    let mut tokenizer_json_bytes: Option<Vec<u8>> = None;
    for key in comp.assets.keys() {
        if key.ends_with("tokenizer.json")
            && let Ok(b) = ck.asset(&comp.name, key)
        {
            tokenizer_json_bytes = Some(b);
        } else if key.ends_with("vocab.json")
            && let Ok(b) = ck.asset(&comp.name, key)
        {
            vocab_bytes = Some(b);
        } else if key.ends_with("merges.txt")
            && let Ok(b) = ck.asset(&comp.name, key)
        {
            merges_bytes = Some(b);
        }
    }
    if let Some(raw) = tokenizer_json_bytes
        && let Ok(tok) = ClipTokenizer::from_tokenizer_json(&raw)
    {
        return Some(tok);
    }
    ClipTokenizer::from_vocab_and_merges(&vocab_bytes?, &merges_bytes?).ok()
}

fn map_k6_err(err: crate::Kandinsky6Error) -> ModelError {
    match err {
        crate::Kandinsky6Error::Strassen(strassen::Error::Cancelled) => ModelError::Cancelled,
        crate::Kandinsky6Error::Strassen(e) => ModelError::Strassen(e),
        crate::Kandinsky6Error::Config(m) => ModelError::InvalidInput(m),
        other => ModelError::Execution(other.to_string()),
    }
}

fn staged_path<'a>(media: &'a StagedMedia, field: &str) -> Result<&'a Path> {
    media
        .resolved()
        .and_then(|r| r.path.as_deref())
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "Kandinsky 6.0 staged media field `{field}` was not resolved"
            ))
        })
}

fn resolve_work_dir(ctx: &RunCtx<'_>) -> Result<(PathBuf, Option<PathBuf>)> {
    if let Some(dir) = ctx.work_dir() {
        return Ok((dir.to_path_buf(), None));
    }
    let dir = std::env::temp_dir().join(format!(
        "cozy-kandinsky6-plugin-{}-{}",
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

#[cfg(feature = "cuda")]
fn load_kandinsky6_ti2va_dit(
    engine: &Arc<Engine>,
    weights: &WeightSlots,
) -> Result<(Kandinsky6Dit, QuantLane)> {
    let primary = weights
        .checkpoint("transformer")
        .map(Arc::clone)
        .ok_or_else(|| {
            ModelError::Weights(
                "Kandinsky 6.0 requires primary `transformer` checkpoint slot".into(),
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
        Kandinsky6Config::from_component(dit_comp).map_err(|e| ModelError::Weights(e.to_string()))?;
    let dit_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(engine),
        primary,
        "transformer",
        quant_policy,
    )?
    .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
    let dit = Kandinsky6Dit::load(&dit_cfg, dit_loader.clone()).map_err(map_k6_err)?;
    let dit_lane = dit_loader.dominant_lane();
    Ok((dit, dit_lane))
}

fn build_kandinsky6_follower_weights(
    primary: Arc<Checkpoint>,
    quant_policy: QuantPolicy,
) -> WeightSlots {
    let mut weights = WeightSlots::new();
    weights.insert_checkpoint("transformer", primary, Some("transformer".to_owned()));
    weights.insert_resource(QUANT_POLICY_RESOURCE_KEY, Arc::new(quant_policy));
    weights
}

/// DiT-only follower [`ModelSession`] cached on GPUs `1..P-1` during multi-GPU Ulysses Sequence
/// Parallelism (shares [`load_kandinsky6_ti2va_dit`] with Rank 0 while omitting Video VAE, Audio
/// VAE, Vocoder, and CLIP).
///
/// Field drop order invariant: `pipeline` drops BEFORE `engine`.
struct Kandinsky6FollowerSession {
    pipeline: Box<Kandinsky6Pipeline>,
    engine: Arc<Engine>,
}

impl Kandinsky6FollowerSession {
    fn load(engine: Arc<Engine>, weights: &WeightSlots) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let (dit, _dit_lane) = load_kandinsky6_ti2va_dit(&engine, weights)?;
            let pipeline = Kandinsky6Pipeline::new(dit, None, None, None, None, false);
            Ok(Self {
                pipeline: Box::new(pipeline),
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "Kandinsky 6.0 follower loading requires a CUDA build (`kandinsky-6/cuda`)".into(),
            ))
        }
    }
}

impl ModelSession for Kandinsky6FollowerSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, set: Arc<LoraSet>) -> Result<()> {
        self.pipeline.set_loras(set);
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn model_err_to_strassen(err: ModelError) -> strassen::Error {
    match err {
        ModelError::Cancelled => strassen::Error::Cancelled,
        ModelError::Strassen(e) => e,
        ModelError::Weights(m) => strassen::Error::Weights(m),
        ModelError::TextEncoder(m) => strassen::Error::TextEncoder(m),
        ModelError::Media(e) => strassen::Error::Media(e.to_string()),
        ModelError::Schema(e) => strassen::Error::Config(e.to_string()),
        ModelError::InvalidInput(m) | ModelError::Execution(m) | ModelError::OracleMismatch(m) => {
            strassen::Error::Config(m)
        }
    }
}

/// Multi-rank Ulysses Sequence Parallelism driver for [`Kandinsky6Pipeline`] built purely on
/// [`strassen_model::UlyssesDriver`] + [`Kandinsky6Plugin::load_follower_session`].
struct UlyssesKandinsky6Driver {
    driver: Arc<dyn UlyssesDriver>,
    primary_checkpoint: Arc<Checkpoint>,
    quant_policy: QuantPolicy,
    cancel_flag: Arc<AtomicBool>,
}

impl Kandinsky6MultiRankDriver for UlyssesKandinsky6Driver {
    fn world_size(&self) -> usize {
        self.driver.target_devices().len()
    }

    fn run_generate(
        &self,
        pipeline: &mut Kandinsky6Pipeline,
        ctx: StepCtx,
        params: &Kandinsky6GenerateParams,
        text: &Kandinsky6TextConditioning,
        media: &Kandinsky6ConditioningMedia,
        follower: Kandinsky6FollowerPayload,
        yield_gate: Option<Arc<StepYieldGate>>,
        on_step: &mut (dyn FnMut(usize, usize) + Send),
    ) -> strassen::Result<Kandinsky6Output> {
        let mut params_follower = params.clone();
        params_follower.decode_video = false;
        params_follower.decode_audio = false;

        let driver_f = Arc::clone(&self.driver);
        let primary_f = Arc::clone(&self.primary_checkpoint);
        let f_key_tag = self.primary_checkpoint.id().sha256.clone();
        let qp_for_f = self.quant_policy.clone();
        let cancel_for_f = Arc::clone(&self.cancel_flag);
        let yg_r0 = yield_gate.clone();
        let yg_f = yield_gate.clone();

        tracing::info!(
            target_devices = ?self.driver.target_devices(),
            world_size = self.driver.target_devices().len(),
            "Kandinsky 6.0 launching multi-GPU Ulysses Sequence Parallelism"
        );

        let mut step_ctx_slot = Some(ctx);
        let mut rank0_out: Option<Kandinsky6Output> = None;
        let mut rank0_fn = |_dev0: i32, pg0: Arc<ProcessGroup>| -> Result<()> {
            let step_ctx = step_ctx_slot.take().ok_or_else(|| {
                ModelError::Execution("Kandinsky 6.0 rank0_fn invoked more than once".into())
            })?;
            step_ctx.engine().make_current()?;
            let mut r0_ctx = step_ctx.with_dist(pg0);
            pipeline.set_yield_gate(yg_r0.clone());
            let res = pipeline
                .generate(&mut r0_ctx, params, text, media, |step_idx, total| {
                    on_step(step_idx, total);
                })
                .map_err(map_k6_err);
            pipeline.set_yield_gate(None);
            rank0_out = Some(res?);
            Ok(())
        };

        let follower_fn = Arc::new(
            move |_rank: usize, f_dev: i32, f_pg: Arc<ProcessGroup>| -> Result<()> {
                let mut build = |f_eng: Arc<Engine>| -> Result<Box<dyn ModelSession>> {
                    let fw =
                        build_kandinsky6_follower_weights(Arc::clone(&primary_f), qp_for_f.clone());
                    Kandinsky6Plugin::new().load_follower_session(f_eng, &fw)
                };
                let mut run_on_sess = |sess: &mut dyn ModelSession| -> Result<()> {
                    let f_sess = sess
                        .as_any_mut()
                        .downcast_mut::<Kandinsky6FollowerSession>()
                        .ok_or_else(|| {
                            ModelError::Execution(
                                "expected Kandinsky6FollowerSession on follower rank".into(),
                            )
                        })?;
                    let f_engine = Arc::clone(&f_sess.engine);
                    f_engine.make_current()?;
                    f_sess.pipeline.set_loras(Arc::clone(&follower.active_loras));
                    f_sess.pipeline.set_yield_gate(yg_f.clone());

                    let mut f_attn_policy = AttentionPolicy::from_table_for_lane(
                        ModelWorkload::ImageDit,
                        follower.profile,
                        f_engine.arch(),
                        follower.dit_lane,
                    );
                    if let Some(backend) = follower.attention_backend {
                        f_attn_policy =
                            f_attn_policy.with_validated_backend(backend, f_engine.arch())?;
                    }
                    let mut f_ctx = StepCtx::with_engine(Arc::clone(&f_engine), 256 * 1024 * 1024)?
                        .with_attn_policy(f_attn_policy)
                        .with_cancel(Arc::clone(&cancel_for_f))
                        .with_dist(Arc::clone(&f_pg));
                    let f_qwen_embeds = f_ctx.from_host_bf16(
                        &follower.qwen_bf16,
                        [1, follower.qwen_seq_len, follower.qwen_hidden_dim],
                    )?;
                    let f_clip_pooled = f_ctx.from_host_f32(
                        &follower.clip_pooled_f32,
                        [1, follower.clip_pooled_dim],
                    )?;
                    let f_neg_qwen_embeds = match follower.neg_qwen_host.as_ref() {
                        Some((bytes, sl, hd)) => {
                            Some(f_ctx.from_host_bf16(bytes, [1, *sl, *hd])?)
                        }
                        None => None,
                    };
                    let f_neg_clip_pooled = match follower.neg_clip_pooled_f32.as_ref() {
                        Some(vals) => {
                            Some(f_ctx.from_host_f32(vals, [1, follower.clip_pooled_dim])?)
                        }
                        None => None,
                    };
                    let f_text = Kandinsky6TextConditioning {
                        qwen_embeds: f_qwen_embeds,
                        clip_pooled: f_clip_pooled,
                        attention_mask: (*follower.attention_mask).clone(),
                        neg_qwen_embeds: f_neg_qwen_embeds,
                        neg_clip_pooled: f_neg_clip_pooled,
                        neg_attention_mask: (*follower.neg_attention_mask).clone(),
                    };
                    let f_media = Kandinsky6ConditioningMedia {
                        ref_image_latents: match follower.ref_image_latents.as_ref() {
                            Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                            None => None,
                        },
                        ref_video_latent: match follower.ref_video_latent.as_ref() {
                            Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                            None => None,
                        },
                        ref_audio_latent: match follower.ref_audio_latent.as_ref() {
                            Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                            None => None,
                        },
                        ..Kandinsky6ConditioningMedia::default()
                    };

                    let res = f_sess
                        .pipeline
                        .generate(&mut f_ctx, &params_follower, &f_text, &f_media, |_, _| {})
                        .map(|_| ())
                        .map_err(map_k6_err);
                    f_sess.pipeline.set_yield_gate(None);
                    f_engine.release_ephemeral_buffers();
                    res
                };
                driver_f.with_follower_session(f_dev, &f_key_tag, &mut build, &mut run_on_sess)
            },
        );

        self.driver
            .run_gang(
                Arc::clone(&self.cancel_flag),
                yield_gate,
                &mut rank0_fn,
                follower_fn,
            )
            .map_err(model_err_to_strassen)?;
        rank0_out.ok_or_else(|| {
            strassen::Error::Kernel(
                "Kandinsky 6.0 multi-rank gang completed without rank-0 output".into(),
            )
        })
    }
}

const KANDINSKY6_COMPANION_SLOTS: &[CompanionSlotSpec] = &[CompanionSlotSpec {
    slot_name: "latent_upscaler",
    component_name: KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT,
    fallback_slots: &["latent_upsampler"],
    unbound_leaves: &["latent_upscaler", "latent_upsampler"],
    include_in_warm_key: true,
}];

enum Kandinsky6SessionInner {
    Ti2va {
        pipeline: Box<Kandinsky6Pipeline>,
        dit_lane: QuantLane,
        clip: Option<Box<ClipTextEncoder>>,
        clip_tokenizer: Option<Box<ClipTokenizer>>,
    },
    Sr {
        pipeline: Box<Kandinsky6SRPipeline>,
        dit_lane: QuantLane,
    },
}

/// Warm resident Kandinsky 6.0 [`ModelSession`] supporting both TI2VA generation and VSR 2.0
/// super-resolution.
///
/// Field drop order invariant: `inner` drops BEFORE `engine` so all GPU allocations are released
/// while the CUDA context is still live.
pub struct Kandinsky6Session {
    instance_id: u64,
    lora_epoch: u64,
    inner: Kandinsky6SessionInner,
    // Declared LAST so `Engine` outlives `Kandinsky6Pipeline` / `Kandinsky6SRPipeline` on Drop.
    engine: Arc<Engine>,
}

impl Kandinsky6Session {
    /// Wrap an already-constructed TI2VA [`Kandinsky6Pipeline`] into a [`Kandinsky6Session`].
    pub fn from_ti2va_pipeline(
        engine: Arc<Engine>,
        pipeline: Kandinsky6Pipeline,
        dit_lane: QuantLane,
        clip: Option<ClipTextEncoder>,
        clip_tokenizer: Option<ClipTokenizer>,
    ) -> Self {
        Self {
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            lora_epoch: 0,
            inner: Kandinsky6SessionInner::Ti2va {
                pipeline: Box::new(pipeline),
                dit_lane,
                clip: clip.map(Box::new),
                clip_tokenizer: clip_tokenizer.map(Box::new),
            },
            engine,
        }
    }

    /// Wrap an already-constructed VSR 2.0 [`Kandinsky6SRPipeline`] into a [`Kandinsky6Session`].
    pub fn from_sr_pipeline(
        engine: Arc<Engine>,
        pipeline: Kandinsky6SRPipeline,
        dit_lane: QuantLane,
    ) -> Self {
        Self {
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            lora_epoch: 0,
            inner: Kandinsky6SessionInner::Sr {
                pipeline: Box::new(pipeline),
                dit_lane,
            },
            engine,
        }
    }

    /// Load a resident [`Kandinsky6Session`] from `engine` and `weights`.
    pub fn load(engine: Arc<Engine>, weights: &WeightSlots) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let primary = weights
                .checkpoint("transformer")
                .map(Arc::clone)
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Kandinsky 6.0 requires primary `transformer` checkpoint slot".into(),
                    )
                })?;
            let is_sr_checkpoint = primary
                .component("transformer")
                .ok()
                .is_some_and(looks_like_kandinsky6_sr_component);
            let mode_tag = weights
                .resource::<String>("session_tag:mode")
                .map(|s| s.as_str().to_owned());
            let is_sr_mode = mode_tag.as_deref() == Some("sr") || is_sr_checkpoint;

            if is_sr_mode {
                let quant_policy = weights
                    .resource::<QuantPolicy>(QUANT_POLICY_RESOURCE_KEY)
                    .map(|p| (*p).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                if !is_sr_checkpoint {
                    return Err(ModelError::InvalidInput(
                        "Kandinsky 6.0 `upscale` requires a Kandinsky-6.0-VSR-2.0 checkpoint (`Kandinsky6SRTransformer3DModel`), not a base TI2VA checkpoint"
                            .into(),
                    ));
                }
                let (vae_ck, vae_name) = find_opt_comp(
                    &primary,
                    weights,
                    &["vae", "video_vae"],
                    &["vae", "video_vae"],
                )
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Kandinsky 6.0 VSR 2.0 is missing required `vae` (K-VAE f16t4) component in Load.models"
                            .into(),
                    )
                })?;
                let lu_pair = find_opt_comp(
                    &primary,
                    weights,
                    &["latent_upscaler", "latent_upsampler"],
                    &[KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT],
                );
                let tiling_scale = weights
                    .resource::<String>("session_tag:tiling_scale")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(2);

                let dit_comp = primary
                    .component("transformer")
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let dit_cfg = Kandinsky6SRConfig::from_component(dit_comp)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let dit_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&primary),
                    "transformer",
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                let dit = Kandinsky6SRTransformer3DModel::load(&dit_cfg, dit_loader.clone())
                    .map_err(map_k6_err)?;
                let dit_lane = dit_loader.dominant_lane();

                let vae_comp = vae_ck
                    .component(&vae_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let vae_cfg = Kandinsky6SRVaeConfig::from_component(vae_comp)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let vae_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    vae_ck,
                    &vae_name,
                    QuantPolicy::force_bf16(),
                )?;
                let vae = Kandinsky6SRVAE::load(&vae_cfg, vae_loader).map_err(map_k6_err)?;

                let latent_upscaler = if let Some((ck, name)) = lu_pair {
                    let lu_comp = ck
                        .component(&name)
                        .map_err(|e| ModelError::Weights(e.to_string()))?;
                    let lu_cfg = Kandinsky6SRLatentUpscalerConfig::from_component(lu_comp)
                        .map_err(|e| ModelError::Weights(e.to_string()))?;
                    if lu_cfg.is_empty() {
                        tracing::warn!(
                            component = %name,
                            "Kandinsky 6.0 VSR latent_upscaler has neither x2 nor x4 weights; falling back to bilinear + K-VAE"
                        );
                    }
                    let lu_loader = WeightLoader::from_checkpoint_live(
                        Arc::clone(&engine),
                        ck,
                        &name,
                        QuantPolicy::force_bf16(),
                    )?;
                    let bank = Kandinsky6SRLatentUpscalerBank::load_for_scale(
                        &lu_cfg,
                        &lu_loader,
                        tiling_scale,
                    )
                    .map_err(map_k6_err)?;
                    Some(bank)
                } else {
                    None
                };

                let pipeline = Kandinsky6SRPipeline::new(dit, vae, latent_upscaler);
                return Ok(Self {
                    instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
                    lora_epoch: 0,
                    inner: Kandinsky6SessionInner::Sr {
                        pipeline: Box::new(pipeline),
                        dit_lane,
                    },
                    engine,
                });
            }

            // TI2VA path: fail fast on missing `vae` and CLIP `tokenizer_2` before allocating GPU VRAM.
            let (vvae_ck, vvae_name) = find_opt_comp(
                &primary,
                weights,
                &["vae", "video_vae"],
                &["vae", "video_vae"],
            )
            .ok_or_else(|| {
                ModelError::Weights(
                    "Kandinsky 6.0 is missing required `vae` (HunyuanVideo 3D VAE) component in Load.models"
                        .into(),
                )
            })?;
            let avae_pair = find_opt_comp(&primary, weights, &["audio_vae"], &["audio_vae"]);
            let voc_pair = find_opt_comp(&primary, weights, &["vocoder"], &["vocoder"]);
            let clip_pair = find_opt_comp(
                &primary,
                weights,
                &["text_encoder_2", "clip"],
                &["text_encoder_2", "clip"],
            );
            let tok2_slot = weights.checkpoint("tokenizer_2").map(Arc::clone);

            let clip_tok = if let Some((ref ck, _)) = clip_pair {
                let tok = tok2_slot
                    .as_deref()
                    .and_then(load_clip_tokenizer_from_checkpoint)
                    .or_else(|| load_clip_tokenizer_from_checkpoint(ck))
                    .or_else(|| load_clip_tokenizer_from_checkpoint(&primary));
                if tok.is_none() {
                    return Err(ModelError::Weights(
                        "Kandinsky 6.0 CLIP `text_encoder_2` is loaded but `tokenizer_2` assets (`tokenizer.json` or `vocab.json` + `merges.txt`) are missing; refusing silent dummy token fallback"
                            .into(),
                    ));
                }
                tok
            } else {
                None
            };

            let (dit, dit_lane) = load_kandinsky6_ti2va_dit(&engine, weights)?;
            let audio_vae_scaling_factor = dit.config().audio_vae_scaling_factor;

            let vvae_comp = vvae_ck
                .component(&vvae_name)
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let vvae_cfg = HunyuanVideoVaeConfig::from_component(vvae_comp)
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let vvae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vvae_ck,
                &vvae_name,
                QuantPolicy::force_bf16(),
            )?;
            let video_vae =
                AutoencoderKLHunyuanVideo::load(&vvae_cfg, vvae_loader).map_err(map_k6_err)?;

            let mut mel = MelConverter44k::analytical_44k();
            let audio_vae = if let Some((ck, name)) = avae_pair {
                let avae_comp = ck
                    .component(&name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let avae_cfg =
                    MmaudioVaeConfig::from_component(avae_comp, audio_vae_scaling_factor)
                        .map_err(|e| ModelError::Weights(e.to_string()))?;
                mel = load_mel_converter_from_checkpoint(&ck, &name);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    ck,
                    &name,
                    QuantPolicy::force_bf16(),
                )?;
                Some(MmaudioVae::load(&avae_cfg, loader).map_err(map_k6_err)?)
            } else {
                None
            };

            let vocoder = if let Some((ck, name)) = voc_pair {
                let voc_comp = ck
                    .component(&name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let voc_cfg = MmaudioVocoderConfig::from_component(voc_comp)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    ck,
                    &name,
                    QuantPolicy::force_bf16(),
                )?;
                Some(MmaudioBigVganVocoder::load(&voc_cfg, loader).map_err(map_k6_err)?)
            } else {
                None
            };

            let (clip, clip_tokenizer) = if let Some((ck, name)) = clip_pair {
                let clip_comp = ck
                    .component(&name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let clip_cfg = ClipTextConfig::from_component(clip_comp)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    ck,
                    &name,
                    QuantPolicy::force_bf16(),
                )?;
                let enc = ClipTextEncoder::load(&clip_cfg, loader).map_err(map_k6_err)?;
                (Some(enc), clip_tok)
            } else {
                (None, None)
            };

            let pipeline =
                Kandinsky6Pipeline::new(dit, Some(video_vae), audio_vae, vocoder, Some(mel), true);
            Ok(Self {
                instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
                lora_epoch: 0,
                inner: Kandinsky6SessionInner::Ti2va {
                    pipeline: Box::new(pipeline),
                    dit_lane,
                    clip: clip.map(Box::new),
                    clip_tokenizer: clip_tokenizer.map(Box::new),
                },
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "Kandinsky 6.0 checkpoint loading requires a CUDA build (`kandinsky-6/cuda`)".into(),
            ))
        }
    }
}

impl ModelSession for Kandinsky6Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, set: Arc<LoraSet>) -> Result<()> {
        if let Kandinsky6SessionInner::Ti2va {
            ref mut pipeline, ..
        } = self.inner
        {
            pipeline.set_loras(set);
            self.lora_epoch = self.lora_epoch.wrapping_add(1);
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **Kandinsky 6.0** (`_/kandinsky-6`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Kandinsky6Plugin;

impl Kandinsky6Plugin {
    pub const fn new() -> Self {
        Self
    }

    fn resolve_attention_policy(
        ctx: &RunCtx<'_>,
        engine: &Engine,
        dit_lane: QuantLane,
    ) -> Result<AttentionPolicy> {
        let mut policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            engine.arch(),
            dit_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            policy = policy.with_validated_backend(backend, engine.arch())?;
        }
        Ok(policy)
    }

    fn execute_sr(
        &self,
        ctx: &mut RunCtx<'_>,
        req: &NormalizedKandinsky6Request,
        work_dir: &Path,
    ) -> Result<ModelOutput> {
        let vid_media = req.video_input.as_ref().ok_or_else(|| {
            ModelError::InvalidInput(
                "Kandinsky 6.0 VSR `upscale` requires a `video` (or `video_input`) staged input"
                    .into(),
            )
        })?;
        let vid_path = staged_path(vid_media, "video")?;

        let probe = Mp4Reader::probe(vid_path).map_err(|e| {
            ModelError::Execution(format!(
                "failed to probe Kandinsky 6.0 VSR input video {}: {e}",
                vid_path.display()
            ))
        })?;
        if probe.width == 0 || probe.height == 0 {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 VSR input video {} has invalid dimensions {}x{}",
                vid_path.display(),
                probe.width,
                probe.height
            )));
        }
        if let Some(dur) = probe.duration_secs
            && dur.is_finite()
            && dur > KANDINSKY6_VSR_MAX_DURATION_SECS + 0.5
        {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 VSR input video duration ({dur:.1}s) exceeds maximum supported {KANDINSKY6_VSR_MAX_DURATION_SECS:.0}s"
            )));
        }
        let frame_bytes = u64::from(probe.width)
            .checked_mul(u64::from(probe.height))
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| {
                ModelError::InvalidInput("Kandinsky 6.0 VSR input frame size overflow".into())
            })?;
        let max_frames_by_bytes =
            usize::try_from(KANDINSKY6_VSR_MAX_DECODE_BYTES / frame_bytes).unwrap_or(usize::MAX);
        let max_allowed_frames = KANDINSKY6_VSR_MAX_FRAMES.min(max_frames_by_bytes);
        if max_allowed_frames == 0 {
            return Err(ModelError::InvalidInput(format!(
                "image_too_large: Kandinsky 6.0 VSR input frame ({}x{}) exceeds bounded decode limit of {KANDINSKY6_VSR_MAX_DECODE_BYTES} bytes",
                probe.width, probe.height
            )));
        }
        if let Some(fc) = probe.frame_count {
            let fc_usize = usize::try_from(fc).unwrap_or(usize::MAX);
            if fc_usize > KANDINSKY6_VSR_MAX_FRAMES {
                return Err(ModelError::InvalidInput(format!(
                    "Kandinsky 6.0 VSR input video has {fc} frames, exceeding maximum supported {KANDINSKY6_VSR_MAX_FRAMES} frames ({KANDINSKY6_VSR_MAX_DURATION_SECS:.0}s)"
                )));
            }
            let total_decode_bytes = fc.saturating_mul(frame_bytes);
            if total_decode_bytes > KANDINSKY6_VSR_MAX_DECODE_BYTES {
                return Err(ModelError::InvalidInput(format!(
                    "image_too_large: Kandinsky 6.0 VSR input decode ({total_decode_bytes} bytes) exceeds bounded limit of {KANDINSKY6_VSR_MAX_DECODE_BYTES} bytes"
                )));
            }
        }

        let snap = KANDINSKY6_SR_VAE_SPATIAL_STRIDE as usize;
        let t_stride = KANDINSKY6_SR_VAE_TEMPORAL_STRIDE as usize;
        let (_tiling_scale, _work_h, _work_w, est_out_h, est_out_w) = resolve_sr_output_geometry(
            probe.width as usize,
            probe.height as usize,
            req.resolution_scale,
            snap,
        )
        .map_err(map_k6_err)?;
        let out_frame_acc_bytes = est_out_w
            .checked_mul(est_out_h)
            .and_then(|v| v.checked_mul(3))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "Kandinsky 6.0 VSR output frame accumulator size overflow".into(),
                )
            })?;
        if out_frame_acc_bytes == 0 || out_frame_acc_bytes > KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 VSR output frame ({est_out_w}x{est_out_h}, {out_frame_acc_bytes} B f32) exceeds bounded window limit of {KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES} bytes"
            )));
        }
        let max_frames_for_window =
            (KANDINSKY6_VSR_TARGET_WINDOW_ACC_BYTES / out_frame_acc_bytes).max(1);
        let window_frames = if max_frames_for_window > t_stride {
            (1 + ((max_frames_for_window - 1) / t_stride) * t_stride)
                .min(KANDINSKY6_VSR_MAX_WINDOW_FRAMES)
        } else {
            1
        };

        let fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
            probe.fps()
        } else {
            req.fps
        };
        let audio_sr = probe
            .audio_sample_rate
            .unwrap_or(KANDINSKY6_AUDIO_SAMPLE_RATE);
        let preserved_audio = if probe.has_audio {
            let aud = Mp4Reader::read_audio_stereo_f32(vid_path, audio_sr, None, None).map_err(
                |e| {
                    ModelError::Execution(format!(
                        "failed to extract original audio from {}: {e}",
                        vid_path.display()
                    ))
                },
            )?;
            if aud.left.is_empty() || aud.right.is_empty() {
                None
            } else {
                Some(aud)
            }
        } else {
            None
        };

        let (engine, dit_lane, instance_id, lora_epoch) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Kandinsky6Session>())
                .ok_or_else(|| {
                    ModelError::Execution("expected Kandinsky6Session on RunCtx".into())
                })?;
            let Kandinsky6SessionInner::Sr { dit_lane, .. } = sess.inner else {
                return Err(ModelError::InvalidInput(
                    "expected Kandinsky 6.0 VSR session for `upscale`".into(),
                ));
            };
            (
                Arc::clone(&sess.engine),
                dit_lane,
                sess.instance_id,
                sess.lora_epoch,
            )
        };

        let dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let _tape = build_kandinsky6_dry_run_tape(
            probe.width,
            probe.height,
            probe.frame_count.unwrap_or(window_frames as u64) as u32,
            fps,
            Kandinsky6Mode::T2v,
            true,
            req.resolution_scale,
            false,
            1,
            dtype,
        )?;
        let _graph_key = build_kandinsky6_graph_key(
            instance_id,
            0,
            0,
            probe.width,
            probe.height,
            window_frames as u32,
            Kandinsky6Mode::T2v,
            true,
            (req.resolution_scale * 1000.0).round() as u32,
            false,
            lora_epoch,
            &[0],
            dtype,
        )?;

        let attn_policy = Self::resolve_attention_policy(ctx, &engine, dit_lane)?;
        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let mut step_ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024 * 1024)?
            .with_attn_policy(attn_policy)
            .with_cancel(Arc::clone(&cancel_flag));
        let steps = req.steps.unwrap_or(KANDINSKY6_SR_DEFAULT_STEPS);

        let mp4_path = work_dir.join("kandinsky6_out.mp4");
        let mut mp4_writer: Option<Mp4StreamWriter> = None;
        let mut out_width = est_out_w as u32;
        let mut out_height = est_out_h as u32;
        let mut total_written_frames: u32 = 0;
        let mut total_steps_done: usize = 0;
        let mut start_frame: usize = 0;
        let est_total_windows = probe
            .frame_count
            .and_then(|fc| usize::try_from(fc).ok())
            .filter(|&fc| fc > 0)
            .map(|fc| fc.div_ceil(window_frames))
            .unwrap_or(1);
        let mut window_idx: usize = 0;

        ctx.set_stage("upscaling");

        loop {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let remaining_allowed = max_allowed_frames.saturating_sub(start_frame);
            let fetch_limit = if remaining_allowed == 0 {
                1
            } else {
                window_frames.min(remaining_allowed.saturating_add(1))
            };
            let decoded =
                Mp4Reader::read_video_frames_rgb8(vid_path, start_frame, Some(fetch_limit))
                    .map_err(|e| {
                        ModelError::Execution(format!(
                            "failed to decode Kandinsky 6.0 VSR input video {}: {e}",
                            vid_path.display()
                        ))
                    })?;
            if decoded.frame_count == 0 {
                break;
            }
            if decoded.frame_count > remaining_allowed {
                return Err(ModelError::InvalidInput(format!(
                    "Kandinsky 6.0 VSR input video exceeded bounded limit ({max_allowed_frames} frames / {KANDINSKY6_VSR_MAX_DECODE_BYTES} bytes)"
                )));
            }
            let actual_frames = decoded.frame_count;
            let snapped = snap_video_frames(actual_frames as u32) as usize;
            let video_t = packed_rgb8_to_5d_tensor(
                &step_ctx,
                &decoded.data,
                actual_frames,
                snapped,
                decoded.width,
                decoded.height,
            )?;
            drop(decoded);

            let sr_params = Kandinsky6SRParams {
                resolution_scale: req.resolution_scale,
                num_inference_steps: steps,
                lq_noise_scale: req.lq_noise_scale,
                min_overlap: req.min_overlap,
                seed: req.seed.wrapping_add((window_idx as u64).wrapping_mul(1009)),
            };
            let tot_wins = est_total_windows.max(window_idx + 1);
            let base_steps = total_steps_done;
            let mut last_win_total = 0usize;

            let sr_out = {
                let (sess_opt, sink, taps) = ctx.split_session_sink_and_taps_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<Kandinsky6Session>())
                    .ok_or_else(|| {
                        ModelError::Execution("expected Kandinsky6Session on RunCtx".into())
                    })?;
                let Kandinsky6SessionInner::Sr {
                    ref mut pipeline, ..
                } = sess.inner
                else {
                    return Err(ModelError::InvalidInput(
                        "expected Kandinsky 6.0 VSR session".into(),
                    ));
                };
                pipeline.set_yield_gate(yield_gate.clone());
                let res = pipeline.upscale(&mut step_ctx, &video_t, &sr_params, |done, total| {
                    last_win_total = total;
                    let global_done = base_steps + done.max(1);
                    let global_total = total.saturating_mul(tot_wins).max(global_done);
                    sink.on_progress(global_done, global_total, None);
                });
                pipeline.set_yield_gate(None);
                let out = match res {
                    Ok(o) => o,
                    Err(_) if cancel_flag.load(Ordering::Acquire) => {
                        return Err(ModelError::Cancelled);
                    }
                    Err(e) => return Err(map_k6_err(e)),
                };
                if taps.is_enabled() {
                    let preview_sample: Vec<f32> = out
                        .video_rgb8
                        .iter()
                        .take(256)
                        .map(|&b| f32::from(b) / 255.0)
                        .collect();
                    taps.record_f32(
                        "vsr_window_output",
                        Some(window_idx),
                        vec![out.num_frames as usize, out.height as usize, out.width as usize, 3],
                        &preview_sample,
                    );
                }
                out
            };

            total_steps_done =
                total_steps_done.saturating_add(last_win_total.max(sr_out.tile_count * steps));
            if mp4_writer.is_none() {
                out_width = sr_out.width;
                out_height = sr_out.height;
                let mut cfg = Mp4StreamWriterConfig::new(&mp4_path, out_width, out_height)
                    .with_preset("ultrafast");
                cfg.fps = fps.round().max(1.0) as u32;
                cfg.audio = preserved_audio.as_ref().map(|a| Mp4AudioConfig {
                    sample_rate: a.sample_rate,
                    channels: 2,
                    bitrate_kbps: 192,
                });
                mp4_writer = Some(
                    Mp4StreamWriter::start(cfg)
                        .map_err(|e| ModelError::Execution(format!("MP4 mux start: {e}")))?,
                );
            }

            let keep_frames = (actual_frames as u32).min(sr_out.num_frames) as usize;
            let out_frame_bytes = (sr_out.width as usize) * (sr_out.height as usize) * 3;
            let rgb_trimmed = &sr_out.video_rgb8[..keep_frames * out_frame_bytes];
            mp4_writer
                .as_mut()
                .expect("mp4_writer initialized")
                .push_rgb8_chunk(rgb_trimmed, keep_frames)
                .map_err(|e| ModelError::Execution(format!("MP4 mux video push: {e}")))?;
            total_written_frames = total_written_frames.saturating_add(keep_frames as u32);
            start_frame = start_frame.saturating_add(actual_frames);
            window_idx += 1;

            if actual_frames < window_frames {
                break;
            }
        }

        if total_written_frames == 0 {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 VSR input video {} contained zero decodable frames",
                vid_path.display()
            )));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Err(ModelError::Cancelled);
        }

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        ctx.set_stage("muxing");
        let mut writer_mp4 = mp4_writer.expect("non-zero frames initialized mp4_writer");
        let has_audio = preserved_audio.is_some();
        if let Some(ref aud) = preserved_audio {
            writer_mp4
                .push_audio_stereo_f32(&aud.left, &aud.right)
                .map_err(|e| ModelError::Execution(format!("MP4 mux audio push: {e}")))?;
        }
        let _summary = writer_mp4
            .finish()
            .map_err(|e| ModelError::Execution(format!("MP4 mux finish: {e}")))?;
        let mp4_bytes =
            fs::read(&mp4_path).map_err(|e| ModelError::Execution(format!("read VSR MP4: {e}")))?;
        ctx.progress(1, 1);

        self.finalize_video_output(
            ctx,
            mp4_bytes,
            out_width,
            out_height,
            total_written_frames,
            fps,
            has_audio,
            audio_sr,
            req.seed,
            req.prompt.clone(),
            peak_vram_bytes,
        )
    }

    fn execute_ti2va(
        &self,
        ctx: &mut RunCtx<'_>,
        req: &NormalizedKandinsky6Request,
        work_dir: &Path,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let (engine, cfg, dit_lane, instance_id, lora_epoch) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Kandinsky6Session>())
                .ok_or_else(|| {
                    ModelError::Execution("expected Kandinsky6Session on RunCtx".into())
                })?;
            let Kandinsky6SessionInner::Ti2va {
                ref pipeline,
                dit_lane,
                ..
            } = sess.inner
            else {
                return Err(ModelError::InvalidInput(
                    "expected Kandinsky 6.0 TI2VA session for `generate`".into(),
                ));
            };
            (
                Arc::clone(&sess.engine),
                pipeline.dit.config().clone(),
                dit_lane,
                sess.instance_id,
                sess.lora_epoch,
            )
        };

        let steps = req.steps.unwrap_or_else(|| cfg.variant.default_steps());
        let guidance_scale = req
            .guidance_scale
            .unwrap_or_else(|| cfg.variant.default_guidance());
        let mode = req.inferred_mode();
        let use_cfg = !cfg.is_piflow() && guidance_scale > 1.0;

        let multi_rank_driver: Option<Arc<dyn Kandinsky6MultiRankDriver>> = ctx
            .weights()
            .resource::<Kandinsky6MultiRankHandle>(KANDINSKY6_MULTI_RANK_RESOURCE_KEY)
            .map(|h| Arc::clone(&h.0))
            .or_else(|| {
                let ulysses = ctx.ulysses_driver().cloned()?;
                if ulysses.target_devices().len() <= 1 {
                    return None;
                }
                let primary = ctx.weights().checkpoint("transformer").map(Arc::clone)?;
                Some(Arc::new(UlyssesKandinsky6Driver {
                    driver: ulysses,
                    primary_checkpoint: primary,
                    quant_policy: ctx.quant_policy().clone(),
                    cancel_flag: Arc::clone(ctx.cancellation()),
                }) as Arc<dyn Kandinsky6MultiRankDriver>)
            });
        let world_size = multi_rank_driver.as_ref().map_or(1, |d| d.world_size());
        let dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };

        let _tape = build_kandinsky6_dry_run_tape(
            req.width,
            req.height,
            req.num_frames,
            req.fps,
            mode,
            false,
            1.0,
            use_cfg,
            world_size,
            dtype,
        )?;
        let ranks: Vec<u32> = (0..world_size as u32).collect();
        let _graph_key = build_kandinsky6_graph_key(
            instance_id,
            0,
            0,
            req.width,
            req.height,
            req.num_frames,
            mode,
            false,
            1000,
            use_cfg,
            lora_epoch,
            &ranks,
            dtype,
        )?;

        ctx.set_stage("encoding");
        let pos_req = kandinsky6_text_encode_request(&req.prompt, Some(cfg.in_text_dim));
        let qwen_out = ctx.text_encoder().encode(&pos_req)?;
        let qwen_seq_len = qwen_out.shape.first().copied().unwrap_or(qwen_out.token_count);
        let qwen_hidden_dim = qwen_out.shape.get(1).copied().unwrap_or(cfg.in_text_dim);
        let qwen_bf16 = qwen_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            let f32_vals = qwen_out.to_f32_vec();
            ctx.tap_f32(
                "qwen_prompt_embeds",
                None,
                vec![1, qwen_seq_len, qwen_hidden_dim],
                &f32_vals,
            );
        }

        let neg_qwen_out = if use_cfg {
            let neg_req =
                kandinsky6_text_encode_request(&req.negative_prompt, Some(cfg.in_text_dim));
            Some(ctx.text_encoder().encode(&neg_req)?)
        } else {
            None
        };

        let attn_policy = Self::resolve_attention_policy(ctx, &engine, dit_lane)?;
        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let mut step_ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024 * 1024)?
            .with_attn_policy(attn_policy)
            .with_cancel(Arc::clone(&cancel_flag));

        let qwen_embeds =
            step_ctx.from_host_bf16(&qwen_bf16, [1, qwen_seq_len, qwen_hidden_dim])?;
        let attention_mask = qwen_out
            .attention_mask
            .as_ref()
            .map(|m| vec![m.iter().map(|&v| v != 0).collect::<Vec<bool>>()]);
        let neg_qwen_host = neg_qwen_out.as_ref().map(|nhs| {
            let sl = nhs.shape.first().copied().unwrap_or(nhs.token_count);
            let hd = nhs.shape.get(1).copied().unwrap_or(cfg.in_text_dim);
            (nhs.to_bf16_bytes(), sl, hd)
        });
        let (neg_qwen_embeds, neg_attention_mask) = match neg_qwen_out {
            Some(nhs) => {
                let sl = nhs.shape.first().copied().unwrap_or(nhs.token_count);
                let hd = nhs.shape.get(1).copied().unwrap_or(cfg.in_text_dim);
                let t = step_ctx.from_host_bf16(&nhs.to_bf16_bytes(), [1, sl, hd])?;
                let m = nhs
                    .attention_mask
                    .map(|mask| vec![mask.into_iter().map(|v| v != 0).collect::<Vec<bool>>()]);
                (Some(t), m)
            }
            None => (None, None),
        };

        // Encode CLIP ViT-L/14 pooled vector via the session's resident ClipTextEncoder.
        let (clip_pooled, neg_clip_pooled) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Kandinsky6Session>())
                .ok_or_else(|| {
                    ModelError::Execution("expected Kandinsky6Session on RunCtx".into())
                })?;
            let Kandinsky6SessionInner::Ti2va {
                ref clip,
                ref clip_tokenizer,
                ..
            } = sess.inner
            else {
                return Err(ModelError::InvalidInput(
                    "expected Kandinsky 6.0 TI2VA session".into(),
                ));
            };
            let encode_clip = |text: &str| -> Result<Tensor> {
                if let Some(clip) = clip {
                    let tok = clip_tokenizer.as_ref().ok_or_else(|| {
                        ModelError::Weights(
                            "Kandinsky 6.0 CLIP `text_encoder_2` requires `tokenizer_2` assets; refusing silent dummy token fallback"
                                .into(),
                        )
                    })?;
                    let (ids, eos_idx) = tok.encode(text);
                    let (_last_hidden, pooled) = clip
                        .forward(&step_ctx, &[ids], Some(&[eos_idx]))
                        .map_err(map_k6_err)?;
                    Ok(pooled)
                } else {
                    Ok(step_ctx.from_host_f32(&vec![0.0f32; cfg.in_text_dim2], [1, cfg.in_text_dim2])?)
                }
            };
            let pos_clip = encode_clip(&req.prompt)?;
            let neg_clip = if neg_qwen_embeds.is_some() {
                Some(encode_clip(&req.negative_prompt)?)
            } else {
                None
            };
            (pos_clip, neg_clip)
        };
        if ctx.tap_enabled() {
            let pooled_f32 = step_ctx.to_host_f32(&clip_pooled)?;
            ctx.tap_f32("clip_pooled", None, vec![1, pooled_f32.len()], &pooled_f32);
        }
        ctx.progress(1, 1);

        // Prepare conditioning media (first_frame, last_frame, audio_input, video_input).
        let mut media = Kandinsky6ConditioningMedia::default();
        if let Some(ref ff) = req.first_frame {
            let ff_path = staged_path(ff, "first_frame")?;
            let (iw, ih, irgb) = strassen_media::image::decode_image_file_rgb(ff_path)
                .map_err(ModelError::Media)?;
            let mut frames = vec![
                strassen_media::fit::cover(&irgb, iw, ih, req.width, req.height)
                    .map_err(ModelError::Media)?,
            ];
            if let Some(ref lf) = req.last_frame {
                let lf_path = staged_path(lf, "last_frame")?;
                let (lw, lh, lrgb) = strassen_media::image::decode_image_file_rgb(lf_path)
                    .map_err(ModelError::Media)?;
                frames.push(
                    strassen_media::fit::cover(&lrgb, lw, lh, req.width, req.height)
                        .map_err(ModelError::Media)?,
                );
            }
            media.ref_images_rgb =
                Some(rgb8_frames_to_5d_tensor(&step_ctx, &frames, req.width, req.height)?);
        }
        if let Some(ref audio_ref) = req.audio_input {
            let wav_path = staged_path(audio_ref, "audio_input")?;
            media.ref_audio_waveform = Some(load_wav_mono_44k(wav_path)?);
        }
        if let Some(ref video_ref) = req.video_input {
            let vid_path = staged_path(video_ref, "video_input")?;
            let decoded =
                Mp4Reader::read_video_frames_rgb8(vid_path, 0, Some(req.num_frames as usize))
                    .map_err(|e| {
                        ModelError::Execution(format!(
                            "failed to decode Kandinsky 6.0 V2A `video_input` {}: {e}",
                            vid_path.display()
                        ))
                    })?;
            if decoded.frame_count == 0 {
                return Err(ModelError::InvalidInput(format!(
                    "Kandinsky 6.0 V2A `video_input` {} contained zero decodable frames",
                    vid_path.display()
                )));
            }
            let snapped = snap_video_frames(decoded.frame_count as u32) as usize;
            let frame_bytes = (decoded.width as usize) * (decoded.height as usize) * 3;
            let mut frames = Vec::with_capacity(snapped);
            for i in 0..snapped {
                let src_idx = i.min(decoded.frame_count - 1);
                let src = &decoded.data[src_idx * frame_bytes..(src_idx + 1) * frame_bytes];
                frames.push(
                    strassen_media::fit::cover(
                        src,
                        decoded.width,
                        decoded.height,
                        req.width,
                        req.height,
                    )
                    .map_err(ModelError::Media)?,
                );
            }
            media.ref_video_rgb =
                Some(rgb8_frames_to_5d_tensor(&step_ctx, &frames, req.width, req.height)?);
        }

        let text = Kandinsky6TextConditioning {
            qwen_embeds,
            clip_pooled,
            attention_mask,
            neg_qwen_embeds,
            neg_clip_pooled,
            neg_attention_mask,
        };
        let params = Kandinsky6GenerateParams {
            mode,
            width: req.width,
            height: req.height,
            num_frames: req.num_frames,
            fps: req.fps,
            steps,
            guidance_scale,
            shift: KANDINSKY6_DEFAULT_SHIFT,
            seed: req.seed,
            decode_video: true,
            decode_audio: req.generate_audio && mode != Kandinsky6Mode::T2v,
        };

        let req_profile = ctx.profile();
        let req_attn_backend = ctx.attention_backend();
        ctx.set_stage("denoising");

        let gen_out = {
            let (sess_opt, sink, taps) = ctx.split_session_sink_and_taps_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Kandinsky6Session>())
                .ok_or_else(|| {
                    ModelError::Execution("expected Kandinsky6Session on RunCtx".into())
                })?;
            let Kandinsky6SessionInner::Ti2va {
                ref mut pipeline, ..
            } = sess.inner
            else {
                return Err(ModelError::InvalidInput(
                    "expected Kandinsky 6.0 TI2VA session".into(),
                ));
            };

            let out = if let Some(ref driver) = multi_rank_driver {
                // Pre-encode conditioning media ONCE on rank 0 so follower GPUs stay DiT-only.
                let mut ref_img_lat_host: Option<(Vec<f32>, [usize; 5])> = None;
                if matches!(mode, Kandinsky6Mode::I2av | Kandinsky6Mode::Flf2av)
                    && media.ref_image_latents.is_none()
                    && let Some(ref rgb) = media.ref_images_rgb
                {
                    let vae = pipeline.video_vae.as_ref().ok_or_else(|| {
                        ModelError::InvalidInput(
                            "I2AV/FLF2AV requires video_vae to encode ref_images_rgb on rank 0"
                                .into(),
                        )
                    })?;
                    let r = rgb.dim(2)?;
                    let mut stacked = Vec::new();
                    let mut lat_shape = [1usize, r, 0, 0, 0];
                    for idx in 0..r {
                        let single = rgb.narrow(2, idx, 1)?.contiguous(&step_ctx)?;
                        let enc = vae.encode(&step_ctx, &single).map_err(map_k6_err)?;
                        let thwc = enc.permute(&[0, 2, 3, 4, 1])?.contiguous(&step_ctx)?;
                        lat_shape = [1, r, thwc.dim(2)?, thwc.dim(3)?, thwc.dim(4)?];
                        stacked.extend_from_slice(&step_ctx.to_host_f32(&thwc)?);
                    }
                    media.ref_image_latents = Some(step_ctx.from_host_f32(&stacked, lat_shape)?);
                    media.ref_images_rgb = None;
                    ref_img_lat_host = Some((stacked, lat_shape));
                }

                let mut ref_vid_lat_host: Option<(Vec<f32>, [usize; 5])> = None;
                if mode == Kandinsky6Mode::V2a
                    && media.ref_video_latent.is_none()
                    && let Some(ref rgb) = media.ref_video_rgb
                {
                    let vae = pipeline.video_vae.as_ref().ok_or_else(|| {
                        ModelError::InvalidInput(
                            "V2A requires video_vae to encode ref_video_rgb on rank 0".into(),
                        )
                    })?;
                    let enc = vae.encode(&step_ctx, rgb).map_err(map_k6_err)?;
                    let thwc = enc.permute(&[0, 2, 3, 4, 1])?.contiguous(&step_ctx)?;
                    let lat_shape = [1, thwc.dim(1)?, thwc.dim(2)?, thwc.dim(3)?, thwc.dim(4)?];
                    let host = step_ctx.to_host_f32(&thwc)?;
                    media.ref_video_latent = Some(thwc);
                    media.ref_video_rgb = None;
                    ref_vid_lat_host = Some((host, lat_shape));
                }

                let mut ref_aud_lat_host: Option<(Vec<f32>, [usize; 3])> = None;
                if mode == Kandinsky6Mode::A2v
                    && media.ref_audio_latent.is_none()
                    && let Some(ref wav) = media.ref_audio_waveform
                {
                    let avae = pipeline.audio_vae.as_ref().ok_or_else(|| {
                        ModelError::InvalidInput(
                            "A2V requires audio_vae to encode ref_audio_waveform on rank 0".into(),
                        )
                    })?;
                    let mel_conv = pipeline
                        .mel_converter
                        .as_ref()
                        .cloned()
                        .unwrap_or_else(MelConverter44k::analytical_44k);
                    let (mel_vals, t_mel) =
                        mel_conv.waveform_to_log_mel(wav).map_err(map_k6_err)?;
                    let mel_t =
                        step_ctx.from_host_f32(&mel_vals, [1, mel_conv.num_mels, t_mel])?;
                    let lat = avae.encode_mel(&step_ctx, &mel_t).map_err(map_k6_err)?;
                    let lat_shape = [1, lat.dim(1)?, lat.dim(2)?];
                    let host = step_ctx.to_host_f32(&lat)?;
                    media.ref_audio_latent = Some(lat);
                    media.ref_audio_waveform = None;
                    ref_aud_lat_host = Some((host, lat_shape));
                }

                let clip_pooled_f32 = Arc::new(step_ctx.to_host_f32(&text.clip_pooled)?);
                let clip_pooled_dim = text.clip_pooled.dim(1)?;
                let neg_clip_pooled_f32 = match text.neg_clip_pooled {
                    Some(ref t) => Some(Arc::new(step_ctx.to_host_f32(t)?)),
                    None => None,
                };
                let follower = Kandinsky6FollowerPayload {
                    qwen_bf16: Arc::new(qwen_bf16),
                    qwen_seq_len,
                    qwen_hidden_dim,
                    attention_mask: Arc::new(text.attention_mask.clone()),
                    clip_pooled_f32,
                    clip_pooled_dim,
                    neg_qwen_host: Arc::new(neg_qwen_host),
                    neg_attention_mask: Arc::new(text.neg_attention_mask.clone()),
                    neg_clip_pooled_f32,
                    ref_image_latents: Arc::new(ref_img_lat_host),
                    ref_video_latent: Arc::new(ref_vid_lat_host),
                    ref_audio_latent: Arc::new(ref_aud_lat_host),
                    active_loras: Arc::clone(pipeline.loras()),
                    dit_lane,
                    profile: req_profile,
                    attention_backend: req_attn_backend,
                };

                let mut on_step = |step_idx: usize, total: usize| {
                    sink.on_progress(step_idx, total, None);
                };
                driver.run_generate(
                    pipeline,
                    step_ctx,
                    &params,
                    &text,
                    &media,
                    follower,
                    yield_gate.clone(),
                    &mut on_step,
                )?
            } else {
                pipeline.set_yield_gate(yield_gate.clone());
                let res = pipeline.generate(&mut step_ctx, &params, &text, &media, |step_idx, total| {
                    sink.on_progress(step_idx, total, None);
                });
                pipeline.set_yield_gate(None);
                match res {
                    Ok(o) => o,
                    Err(_) if cancel_flag.load(Ordering::Acquire) => {
                        return Err(ModelError::Cancelled);
                    }
                    Err(e) => return Err(map_k6_err(e)),
                }
            };

            if taps.is_enabled() {
                if let Some(ref vid) = out.video_rgb8 {
                    let sample: Vec<f32> =
                        vid.iter().take(256).map(|&b| f32::from(b) / 255.0).collect();
                    taps.record_f32(
                        "decoded_video",
                        None,
                        vec![
                            out.video_frames as usize,
                            out.video_height as usize,
                            out.video_width as usize,
                            3,
                        ],
                        &sample,
                    );
                }
                if let Some(ref aud) = out.audio_pcm_f32 {
                    taps.record_f32("decoded_audio", None, vec![aud.len()], aud);
                }
            }
            out
        };

        if cancel_flag.load(Ordering::Acquire) {
            return Err(ModelError::Cancelled);
        }

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        let rgb_all = gen_out.video_rgb8.ok_or_else(|| {
            ModelError::Execution(
                "Kandinsky 6.0 pipeline finished without decoded video frames".into(),
            )
        })?;
        let audio_mono = gen_out.audio_pcm_f32;
        let has_audio = audio_mono.as_ref().is_some_and(|w| !w.is_empty());

        ctx.set_stage("muxing");
        let mp4_bytes = mux_kandinsky6_mp4(
            work_dir,
            gen_out.video_width,
            gen_out.video_height,
            gen_out.fps.round().max(1.0) as u32,
            gen_out.video_frames,
            &rgb_all,
            audio_mono
                .as_deref()
                .filter(|w| !w.is_empty())
                .map(|w| (w, w, gen_out.audio_sample_rate)),
        )?;
        ctx.progress(1, 1);

        self.finalize_video_output(
            ctx,
            mp4_bytes,
            gen_out.video_width,
            gen_out.video_height,
            gen_out.video_frames,
            gen_out.fps,
            has_audio,
            gen_out.audio_sample_rate,
            req.seed,
            req.prompt.clone(),
            peak_vram_bytes,
        )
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
        meta.extra_doc_fields.insert("fps".into(), json!(fps));
        meta.extra_doc_fields
            .insert("frame_count".into(), json!(num_frames));
        meta.extra_doc_fields.insert("seed".into(), json!(seed));
        meta.extra_doc_fields.insert("prompt".into(), json!(prompt));
        meta.extra_doc_fields
            .insert("has_audio".into(), json!(has_audio));
        meta.extra_doc_fields
            .insert("audio_sample_rate".into(), json!(audio_sample_rate));

        Ok(ModelOutput::Video(artifact))
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedKandinsky6Request,
    ) -> Result<ModelOutput> {
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }
        let (work_dir, cleanup) = resolve_work_dir(ctx)?;
        let _cleanup_guard = TempDirCleanup(cleanup);

        let is_sr_session = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Kandinsky6Session>())
                .ok_or_else(|| {
                    ModelError::Execution("expected Kandinsky6Session on RunCtx".into())
                })?;
            matches!(sess.inner, Kandinsky6SessionInner::Sr { .. })
        };

        if req.upscale || is_sr_session {
            self.execute_sr(ctx, &req, &work_dir)
        } else {
            self.execute_ti2va(ctx, &req, &work_dir)
        }
    }
}

impl ModelPlugin for Kandinsky6Plugin {
    type Inputs = Kandinsky6GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &KANDINSKY_6_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(Kandinsky6GenerateInputs::FIELDS),
            "upscale" => Some(Kandinsky6UpscaleInputs::FIELDS),
            _ => None,
        }
    }

    fn companion_slots(&self) -> &'static [CompanionSlotSpec] {
        KANDINSKY6_COMPANION_SLOTS
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(Kandinsky6Session::load(engine, weights)?))
    }

    fn load_follower_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(Kandinsky6FollowerSession::load(engine, weights)?))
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
        if ep != "generate" && ep != "upscale" {
            return Err(ModelError::InvalidInput(format!(
                "Kandinsky 6.0 plugin does not support entrypoint `{ep}` (expected `generate` or `upscale`)"
            )));
        }
        let normalized = normalize_wire_payload(payload)?;
        if let Some(obj) = normalized.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep), k)?;
            }
        }
        let req = if ep == "upscale" {
            let inputs = Kandinsky6UpscaleInputs::from_wire_value(normalized)?;
            consume_upscale_inputs(inputs)?
        } else {
            let inputs = Kandinsky6GenerateInputs::from_wire_value(normalized)?;
            consume_generate_inputs(inputs)?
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
            .downcast_mut::<NormalizedKandinsky6Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "Kandinsky 6.0 received mismatched prepared request type".into(),
                )
            })?;
        if let Some(ref mut ff) = req.first_frame {
            ff.resolve("first_frame", MediaKind::Image, staged)?;
            if !req.explicit_dimensions
                && let Some(path) = ff.resolved().and_then(|r| r.path.as_deref())
                && let Some(hdr) = strassen_media::image::probe_file(path)
            {
                let (w, h) = resolve_kandinsky6_canvas(None, Some((hdr.width, hdr.height)));
                req.width = w;
                req.height = h;
            }
        }
        if let Some(ref mut lf) = req.last_frame {
            lf.resolve("last_frame", MediaKind::Image, staged)?;
        }
        if let Some(ref mut aud) = req.audio_input {
            aud.resolve("audio_input", MediaKind::Audio, staged)?;
        }
        if let Some(ref mut vid) = req.video_input {
            vid.resolve("video_input", MediaKind::Video, staged)?;
        }
        prepared.geometry = Some(
            DenoiseGeometry::video(req.width, req.height, req.num_frames).with_reference_tokens(
                u32::from(req.first_frame.is_some()) + u32::from(req.last_frame.is_some()),
            ),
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
            .downcast::<NormalizedKandinsky6Request>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "Kandinsky 6.0 received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let req = consume_generate_inputs(inputs)?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, SchemaError, StagedInputs};
    use serde_json::json;
    use strassen::diffusion::CfgArgs;
    use strassen::plan::{
        DevicePrepPlan, DeviceRankCapacity, DynamicBound, MapWorkspaceResolver,
        OfflineUnknownResolver,
    };
    use strassen_model::{ModelPlugin, PrepareMeta, TapRecorder};

    use crate::scheduler::FlowMatchEulerScheduler;

    use super::*;

    #[test]
    fn spec_inputs_parity_and_unknown_field_rejection() {
        let plugin = Kandinsky6Plugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/kandinsky-6");
        assert_eq!(spec.family, "kandinsky-6");

        let meta = PrepareMeta::default();
        let prep = plugin
            .prepare(
                "generate",
                json!({
                    "instructions": {"text": "A cello playing in a sunlit hall", "references": []},
                    "duration": 5.0,
                    "num_inference_steps": 10,
                    "decode_audio": true,
                    "seed": 77,
                }),
                &meta,
            )
            .expect("generate aliases + structured prompt parse cleanly");
        assert_eq!(prep.entrypoint, "generate");
        assert_eq!(prep.features["mode"], json!("t2av"));
        assert_eq!(prep.features["steps"], json!(10));
        assert_eq!(prep.session_key_tags.get("mode").map(String::as_str), Some("ti2va"));
        assert!(prep.text_pre_encode.is_some());
        let te = prep.text_pre_encode.as_ref().unwrap();
        assert_eq!(te.drop_idx, KANDINSKY6_QWEN_CROP_START);
        assert!(!te.add_special_tokens);
        assert!(te.parse_special);

        let err = plugin
            .prepare("generate", json!({"prompt": "hi", "bogus_field": 1}), &meta)
            .unwrap_err();
        assert!(matches!(err, ModelError::Schema(SchemaError::UnknownField { .. })));

        // last_frame without first_frame refused loudly.
        let err = plugin
            .prepare(
                "generate",
                json!({"prompt": "hi", "last_frame": "sha256:0000000000000000000000000000000000000000000000000000000000000001"}),
                &meta,
            )
            .unwrap_err();
        assert!(err.to_string().contains("last_frame"));
    }

    #[test]
    fn upscale_prepare_and_portrait_first_frame_canvas_resolution() {
        let plugin = Kandinsky6Plugin::new();
        let meta = PrepareMeta::default();

        // Upscale entrypoint accepts Calcifer Media object with extra metadata keys.
        let vid_digest =
            "sha256:1111111111111111111111111111111111111111111111111111111111111111";
        let prep_sr = plugin
            .prepare(
                "upscale",
                json!({
                    "video": {"file": vid_digest, "type": "video", "description": "", "latents": null, "own": false},
                    "scale": 4,
                    "steps": 2,
                }),
                &meta,
            )
            .expect("upscale parses");
        assert_eq!(prep_sr.features["mode"], json!("vsr"));
        assert_eq!(prep_sr.session_key_tags.get("mode").map(String::as_str), Some("sr"));
        assert_eq!(
            prep_sr.session_key_tags.get("tiling_scale").map(String::as_str),
            Some("4")
        );
        assert!(prep_sr.text_pre_encode.is_none());

        // Portrait first_frame late staging resolves portrait dimensions on resolve_staged_prepared.
        let tmp = tempfile::tempdir().unwrap();
        let img_path = tmp.path().join("portrait.png");
        let rgb = vec![128u8; 480 * 848 * 3];
        let png = strassen_media::image::encode_png_rgb(&rgb, 480, 848).unwrap();
        fs::write(&img_path, png).unwrap();

        let img_digest =
            "sha256:2222222222222222222222222222222222222222222222222222222222222222";
        let mut prep_i2v = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": "portrait camera push",
                    "first_frame": img_digest,
                }),
                &meta,
            )
            .unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            img_digest,
            MediaKind::Image,
            img_path,
        ));
        plugin
            .resolve_staged_prepared(&mut prep_i2v, &staged)
            .expect("staged portrait image resolves");
        let w = prep_i2v.features["width"].as_u64().unwrap();
        let h = prep_i2v.features["height"].as_u64().unwrap();
        assert!(h > w, "expected portrait canvas from portrait first_frame, got {w}x{h}");
    }

    #[test]
    fn named_cfg_args_never_reverses_cond_and_uncond() {
        let cond = [4.0_f32, 0.0, -2.0];
        let uncond = [1.0_f32, 2.0, 0.0];
        let blended = FlowMatchEulerScheduler::cfg_blend_named(CfgArgs {
            cond: &cond,
            uncond: &uncond,
            scale: 5.0,
        })
        .unwrap();
        // uncond + 5 * (cond - uncond) = [1 + 15, 2 - 10, 0 - 10] = [16, -8, -10]
        assert!((blended[0] - 16.0).abs() < 1e-6);
        assert!((blended[1] - (-8.0)).abs() < 1e-6);
        assert!((blended[2] - (-10.0)).abs() < 1e-6);
        // Verify swapped cond/uncond would produce opposite sign direction!
        let swapped = FlowMatchEulerScheduler::cfg_blend_named(CfgArgs {
            cond: &uncond,
            uncond: &cond,
            scale: 5.0,
        })
        .unwrap();
        assert_ne!(blended[0], swapped[0]);
    }

    #[test]
    fn dry_run_tape_captures_cfg_and_vsr_tile_bounds() {
        let tape_cfg = build_kandinsky6_dry_run_tape(
            848,
            480,
            121,
            24.0,
            Kandinsky6Mode::T2av,
            false,
            1.0,
            true,
            2,
            DType::Bf16,
        )
        .unwrap();
        assert!(matches!(
            tape_cfg.ops[1].dynamic_bound,
            Some(DynamicBound::RegimeTransition {
                worst_case_batch: 2,
                ..
            })
        ));
        assert_eq!(tape_cfg.collective_bytes_per_rank.len(), 2);

        let tape_vsr = build_kandinsky6_dry_run_tape(
            848,
            480,
            65,
            24.0,
            Kandinsky6Mode::T2v,
            true,
            2.25,
            false,
            1,
            DType::Bf16,
        )
        .unwrap();
        assert!(matches!(
            tape_vsr.ops[1].dynamic_bound,
            Some(DynamicBound::TilePlanBound { .. })
        ));

        let offline = DevicePrepPlan::prepare(&tape_vsr, &OfflineUnknownResolver, 1).offline_quote();
        assert!(offline.has_unknowns());
        let tag = tape_vsr.ops[1].vendor_plan_tag.clone().unwrap();
        let resolver = MapWorkspaceResolver::new().with_plan(tag, 8 * 1024 * 1024);
        let plan = DevicePrepPlan::prepare(&tape_vsr, &resolver, 1);
        let cap = DeviceRankCapacity {
            rank: 0,
            total_bytes: Some(24 * 1024 * 1024 * 1024),
            usable_bytes: Some(20 * 1024 * 1024 * 1024),
        };
        assert!(plan.check_admission(&[cap]).is_ok());
    }

    #[test]
    fn graph_key_invalidates_across_resolution_frames_mode_scale_and_ranks() {
        let k0 = build_kandinsky6_graph_key(
            1,
            0,
            0,
            848,
            480,
            121,
            Kandinsky6Mode::T2av,
            false,
            1000,
            false,
            0,
            &[0],
            DType::Bf16,
        )
        .unwrap();
        let k_res = build_kandinsky6_graph_key(
            1,
            0,
            0,
            480,
            848,
            121,
            Kandinsky6Mode::T2av,
            false,
            1000,
            false,
            0,
            &[0],
            DType::Bf16,
        )
        .unwrap();
        let k_frames = build_kandinsky6_graph_key(
            1,
            0,
            0,
            848,
            480,
            241,
            Kandinsky6Mode::T2av,
            false,
            1000,
            false,
            0,
            &[0],
            DType::Bf16,
        )
        .unwrap();
        let k_vsr = build_kandinsky6_graph_key(
            1,
            0,
            0,
            848,
            480,
            121,
            Kandinsky6Mode::T2v,
            true,
            2250,
            false,
            0,
            &[0],
            DType::Bf16,
        )
        .unwrap();
        let k_ranks = build_kandinsky6_graph_key(
            1,
            0,
            0,
            848,
            480,
            121,
            Kandinsky6Mode::T2av,
            false,
            1000,
            false,
            0,
            &[0, 1],
            DType::Bf16,
        )
        .unwrap();
        let k_lora = build_kandinsky6_graph_key(
            1,
            0,
            0,
            848,
            480,
            121,
            Kandinsky6Mode::T2av,
            false,
            1000,
            false,
            1,
            &[0],
            DType::Bf16,
        )
        .unwrap();

        assert_ne!(k0.fingerprint(), k_res.fingerprint());
        assert_ne!(k0.fingerprint(), k_frames.fingerprint());
        assert_ne!(k0.fingerprint(), k_vsr.fingerprint());
        assert_ne!(k0.fingerprint(), k_ranks.fingerprint());
        assert_ne!(k0.fingerprint(), k_lora.fingerprint());
    }

    #[test]
    fn tap_recorder_captures_kandinsky6_stages() {
        let mut taps = TapRecorder::enabled();
        taps.record_f32("qwen_prompt_embeds", None, vec![1, 4, 8], &[0.1_f32; 32]);
        taps.record_f32("clip_pooled", None, vec![1, 8], &[0.2_f32; 8]);
        taps.record_f32("decoded_audio", None, vec![16], &[0.05_f32; 16]);
        let report = taps.to_report("_/kandinsky-6", "bf16", 42);
        assert_eq!(report.taps.len(), 3);
        assert_eq!(report.taps[0].name, "qwen_prompt_embeds");
        assert_eq!(report.taps[1].name, "clip_pooled");
        assert_eq!(report.taps[2].name, "decoded_audio");
    }

    #[test]
    fn defaults_min_overlap_and_fps_derived_frame_count() {
        let plugin = Kandinsky6Plugin::new();
        let meta = PrepareMeta::default();

        let prep_sr = plugin.prepare("upscale", json!({ "video": "vid0" }), &meta).unwrap();
        let sr_req = prep_sr.request.downcast_ref::<NormalizedKandinsky6Request>().unwrap();
        assert!((sr_req.min_overlap - KANDINSKY6_SR_DEFAULT_MIN_OVERLAP).abs() < 1e-9);

        assert_eq!(plugin.prepare("generate", json!({ "prompt": "clouds" }), &meta).unwrap().features["num_frames"], json!(121));
        assert_eq!(plugin.prepare("generate", json!({ "prompt": "clouds", "fps": 30.0 }), &meta).unwrap().features["num_frames"], json!(153));
        assert_eq!(plugin.prepare("generate", json!({ "prompt": "clouds", "fps": 12.0 }), &meta).unwrap().features["num_frames"], json!(61));
        assert_eq!(plugin.prepare("generate", json!({ "prompt": "clouds", "duration": 2.0, "fps": 30.0 }), &meta).unwrap().features["num_frames"], json!(61));
    }
}
