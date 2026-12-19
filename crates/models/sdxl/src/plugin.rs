//! Complete Strassen v1 [`ModelPlugin`] implementation for **SDXL** (`_/sdxl`, `cr-409` Wave 4).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`, and
//!   `#![deny(clippy::rest_pat_in_fully_bound_structs)]`; ZERO `cozy-runtime` dependency.
//! - Every declared entrypoint (`generate`, `image`, `upscale`) parses a typed
//!   `#[derive(ModelInputs)]` contract flattening `cozy_model_catalog::models::sdxl::*` and
//!   refuses retired FaceID / FaceLoRA options loudly before strict deserialization (Rule #2).
//! - Preserves 100% of production SDXL capabilities: Dual-CLIP ViT-L + OpenCLIP ViT-bigG with
//!   exact zero-uncond CFG and per-tower LoRA scoping, DPM++ 2M Karras / DDIM (GPU-resident FP32
//!   fast path + HiDiffusion `eta = 1.0`) / Euler / Euler Karras, `epsilon` + `v_prediction`
//!   auto-detection, ControlNet Union (all modes + feathered inpaint latent/pixel blending),
//!   IP-Adapter Plus ViT-H, `EditFrame` crop/outpaint, tiled VAE decode, `StepGraph` keyed by
//!   [`GraphKey`], Stage-1 [`DryRunTape`] memory planning (zero hand-rolled VRAM formulas),
//!   [`StepYieldGate`] preemption, and `cr-420` [`TapRecorder`] parity taps.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::sdxl::{
    GenerateInput, GenerateInputFields, ImageInput, ImageInputFields, SPEC as SDXL_SPEC,
    UpscaleInput, UpscaleInputFields,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec,
    OutputArtifact, PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphKey};
use strassen::internal::tokenizer::Tokenizer;
use strassen::nn;
use strassen::plan::{
    DevicePrepPlan, DryRunTape, DynamicBound, OfflineUnknownResolver, TapeOp,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::media::encode_image_rgba;
use strassen_media::aspect::{DEFAULT_IMAGE_MEGAPIXELS, parse_aspect_pair};
use strassen_media::edit_frame::{EditFrame, PreparedEditFrame, prepare_edit_frame};
use strassen_media::fit::SizeRule;
use strassen_media::image::{
    ImageOutputFormat, decode_image_file_rgb, decode_image_file_rgba, f32_chw_to_rgba_u8,
    rgb8_to_rgba8, rgba8_to_nchw_neg1_1,
};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result, RunCtx, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::clip::{
    CLIP_1_PAD_TOKEN_ID, CLIP_2_PAD_TOKEN_ID, ClipTextConfig, ClipTextEncoder,
    SdxlClipTokenizerPair, SdxlPromptEncoder, load_clip_bpe_tokenizer,
};
use crate::controlnet::{
    ControlNetCondition, ControlNetResiduals, ControlNetUnionConfig, ControlNetUnionMode,
    ControlNetUnionModel, looks_like_sdxl_controlnet_union, preprocess_control_inpaint_rgba_u8,
    preprocess_control_rgb_u8,
};
use crate::hidiffusion::{
    HiDiffusionConfig, HiDiffusionStep, SDXL_HIDIFFUSION_DEFAULT_GUIDANCE,
    SDXL_HIDIFFUSION_DEFAULT_STEPS, SDXL_HIDIFFUSION_NATIVE_PIXELS, SDXL_HIDIFFUSION_NEGATIVE,
};
use crate::inpaint::{
    PreparedInpaintMasks, SdxlInpaintConfig, blend_inpaint_latents_f32, composite_inpaint_rgb_u8,
    inpaint_blend_dpmpp_step_f32, inpaint_blend_euler_step_f32, prepare_inpaint_masks,
};
use crate::ip_adapter::{
    ClipVisionConfig, ClipVisionEncoder, IpAdapterAttnWeights, IpAdapterPlusEncoder,
    IpAdapterScale, IpAdapterSteering, PerceiverResampler, PerceiverResamplerConfig,
    looks_like_clip_vision_vit_h, preprocess_clip_images_rgb_u8,
    reject_unsupported_ip_adapter_component,
};
use crate::options::{sdxl_unet_default_quant_policy, validate_sdxl_request_options};
use crate::scheduler::{
    DdimScheduler, DdimSchedulerConfig, DpmSolverMultistepConfig, DpmSolverMultistepScheduler,
    PredictionType, SDXL_DEFAULT_GUIDANCE, SDXL_DEFAULT_STEPS, SDXL_DPMPP_DEFAULT_STEPS,
    SdxlSchedulerConfig, build_sdxl_schedule, euler_discrete_step_f32, scale_model_input_factor,
    sdxl_pack_add_embedding_input_bf16, sdxl_time_ids,
};
use crate::vae::{VaeConfig, VaeDecoder, VaeEncoder, VaeTileConfig};
use crate::{SDXL_DEFAULT_TEXT_TOKENS, SDXL_LATENT_SCALE, SdxlConfig, SdxlStepState, SdxlUnet};

pub use strassen_components::fixture::deterministic_gaussian_f32;

/// Default positive prompt for `sdxl/upscale` when caller omits `prompt`.
pub const SDXL_UPSCALE_PROMPT: &str = "a high quality, highly detailed, sharp picture";
/// Default negative prompt for `sdxl/upscale` when caller omits `negative_prompt`.
pub const SDXL_UPSCALE_NEGATIVE: &str = "blurry, lowres, jpeg artifacts, noise, out of focus";
/// Default img2img strength matching `_/sdxl` spec (`0.9`).
pub const SDXL_DEFAULT_STRENGTH: f64 = 0.9;
/// Default `upscale` entrypoint denoise strength matching `_/sdxl` spec (`0.2`).
pub const SDXL_DEFAULT_UPSCALE_DENOISE: f64 = 0.2;
/// Default IP-Adapter Plus reference strength matching `_/sdxl` spec (`0.4`).
pub const SDXL_DEFAULT_REFERENCE_STRENGTH: f32 = 0.4;
/// Maximum number of IP-Adapter reference images accepted by SDXL.
pub const SDXL_MAX_REFERENCES: usize = 8;

/// Dual CLIP + SDXL UNet + VAE fit comfortably co-resident in `>= 10 GiB` VRAM.
const SDXL_CORESIDENT_MIN_VRAM: u64 = 10 * 1024 * 1024 * 1024;
/// Maximum allowed inference steps for SDXL.
const SDXL_MAX_STEPS: i64 = 200;

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Typed Wire Input Contracts (flattening cozy-model-catalog::models::sdxl)
// ============================================================================

/// Wire input contract for `sdxl/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "SDXL 1.0 image, as a WebP: from words, steered by the pictures they mention and by control maps, or from a start picture."
)]
pub struct SdxlGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    pub turbo: Option<bool>,
    pub scheduler: Option<String>,
    #[cozy(default = false)]
    pub upscale: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub output_format: Option<String>,
}

/// Wire input contract for `sdxl/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "SDXL on a canvas: `generate` from the box. Mentioned pictures steer it, a start picture makes it an edit."
)]
pub struct SdxlImageInputs {
    #[cozy(flatten)]
    pub catalog: ImageInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub turbo: Option<bool>,
    pub scheduler: Option<String>,
    pub hidiffusion: Option<bool>,
    #[cozy(default = false)]
    pub upscale: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub output_format: Option<String>,
}

/// Wire input contract for `sdxl/upscale` (flattens catalog [`UpscaleInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "The picture larger: Lanczos to the size asked, then SDXL img2img over the whole canvas (DPM++ 2M Karras)."
)]
pub struct SdxlUpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    #[cozy(staged_media(image), alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub negative_prompt: Option<String>,
    pub aspect_ratio: Option<AspectRatio>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub turbo: Option<bool>,
    pub scheduler: Option<String>,
    pub hidiffusion: Option<bool>,
    #[cozy(default = true)]
    pub upscale: bool,
    pub reference_strength: Option<f64>,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub control: Option<Vec<Value>>,
    pub edit_frame: Option<CatalogEditFrame>,
    pub output_format: Option<String>,
}

// ============================================================================
// Scheduler, Resolution, Prediction-Type & HiDiffusion Helpers
// ============================================================================

/// SDXL sampling scheduler choice parsed from the request payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdxlSchedulerKind {
    /// Diffusers `DPMSolverMultistepScheduler` (2nd-order DPM++ 2M Karras, 30 steps default).
    #[default]
    Dpmpp2mKarras,
    /// Diffusers `DDIMScheduler` (30 steps default; used with `eta = 1.0` when HiDiffusion is active).
    Ddim,
    /// `EulerDiscreteScheduler` (linear sigma schedule, 20 steps default).
    Euler,
    /// `EulerDiscreteScheduler` with Karras sigmas.
    EulerKarras,
}

impl SdxlSchedulerKind {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "dpmpp_2m_karras" | "dpm++" | "dpmpp" | "dpm_solver_multistep" => {
                Ok(Self::Dpmpp2mKarras)
            }
            "ddim" | "ddim_scheduler" => Ok(Self::Ddim),
            "euler" | "euler_discrete" => Ok(Self::Euler),
            "euler_karras" => Ok(Self::EulerKarras),
            other => Err(format!(
                "unsupported SDXL scheduler {other:?} (expected `dpmpp_2m_karras`, `ddim`, `euler`, or `euler_karras`)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dpmpp2mKarras => "dpmpp_2m_karras",
            Self::Ddim => "ddim",
            Self::Euler => "euler",
            Self::EulerKarras => "euler_karras",
        }
    }

    pub const fn default_steps(self) -> usize {
        match self {
            Self::Dpmpp2mKarras => SDXL_DPMPP_DEFAULT_STEPS,
            Self::Ddim => SDXL_HIDIFFUSION_DEFAULT_STEPS,
            Self::Euler | Self::EulerKarras => SDXL_DEFAULT_STEPS,
        }
    }
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on SDXL's 64-pixel grid (`64..=4096` px sides; up to `16 MiP` for `1:1` and `8 MiP` otherwise).
pub fn resolve_sdxl_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = 64;
    const MAX_SIDE: u32 = 4096;
    const GRID: u32 = 64;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "SDXL aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "SDXL `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let min_pixels: u64 = 1024 * 1024;
    let max_pixels: u64 = if aspect_w == aspect_h {
        16 * 1024 * 1024
    } else {
        8 * 1024 * 1024
    };
    let area = (target_megapixels * (1u64 << 20) as f64).clamp(min_pixels as f64, max_pixels as f64);
    let ratio = (f64::from(aspect_w) / f64::from(aspect_h)).clamp(0.25, 4.0);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    while u64::from(w) * u64::from(h) > max_pixels {
        if w >= h && w > MIN_SIDE {
            w -= GRID;
        } else if h > MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    Ok((w, h))
}

/// Effective HiDiffusion runtime settings resolved for a single SDXL request.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedSdxlHiDiffusion {
    pub applied: bool,
    pub scheduler: SdxlSchedulerKind,
    pub steps: usize,
    pub guidance_scale: f32,
    pub negative_prompt: String,
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_sdxl_hidiffusion(
    width: u32,
    height: u32,
    base_steps: usize,
    base_guidance: f32,
    base_negative_prompt: &str,
    upscale: bool,
    has_active_controls: bool,
    hidiffusion: Option<bool>,
    base_scheduler: SdxlSchedulerKind,
    explicit_scheduler: bool,
    explicit_steps: bool,
    explicit_guidance: bool,
) -> ResolvedSdxlHiDiffusion {
    let pixels = u64::from(width) * u64::from(height);
    let applied = !upscale
        && !has_active_controls
        && hidiffusion.unwrap_or(pixels > SDXL_HIDIFFUSION_NATIVE_PIXELS);
    if !applied {
        return ResolvedSdxlHiDiffusion {
            applied: false,
            scheduler: base_scheduler,
            steps: base_steps,
            guidance_scale: base_guidance,
            negative_prompt: base_negative_prompt.to_owned(),
        };
    }
    let scheduler = if explicit_scheduler {
        base_scheduler
    } else {
        SdxlSchedulerKind::Ddim
    };
    let steps = if explicit_steps {
        base_steps
    } else {
        SDXL_HIDIFFUSION_DEFAULT_STEPS
    };
    let guidance_scale = if explicit_guidance {
        base_guidance
    } else {
        SDXL_HIDIFFUSION_DEFAULT_GUIDANCE
    };
    let negative_prompt = if base_negative_prompt.trim().is_empty() {
        SDXL_HIDIFFUSION_NEGATIVE.to_owned()
    } else {
        format!(
            "{}, {}",
            base_negative_prompt.trim(),
            SDXL_HIDIFFUSION_NEGATIVE
        )
    };
    ResolvedSdxlHiDiffusion {
        applied: true,
        scheduler,
        steps,
        guidance_scale,
        negative_prompt,
    }
}

fn parse_prediction_type_str(raw: &str) -> Option<PredictionType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "v_prediction" | "v-prediction" | "v" => Some(PredictionType::VPrediction),
        "epsilon" | "eps" => Some(PredictionType::Epsilon),
        _ => None,
    }
}

fn prediction_type_from_json_bytes(bytes: &[u8]) -> Option<PredictionType> {
    let val: Value = serde_json::from_slice(bytes).ok()?;
    val.get("prediction_type")
        .or_else(|| val.get("modelspec.prediction_type"))
        .and_then(Value::as_str)
        .and_then(parse_prediction_type_str)
}

/// Detect [`PredictionType`] (`"v_prediction"` vs `"epsilon"`) from the checkpoint's
/// `scheduler` component (`scheduler_config.json`) or fallback metadata.
pub fn detect_sdxl_prediction_type(
    primary_checkpoint: &Checkpoint,
    all_checkpoints: &[Arc<Checkpoint>],
) -> PredictionType {
    let inspect_checkpoint = |ck: &Checkpoint| -> Option<PredictionType> {
        let hdr = ck.header();
        for comp in hdr.components() {
            let is_sched = comp.name == "scheduler"
                || comp.config_file.as_deref() == Some("scheduler_config.json");
            if !is_sched {
                continue;
            }
            if let Some(pt) =
                prediction_type_from_json_bytes(&tensorfs::format::config_json(&comp.config))
            {
                return Some(pt);
            }
            for asset_name in comp.assets.keys() {
                if (asset_name == "scheduler_config.json"
                    || asset_name.ends_with("/scheduler_config.json"))
                    && let Ok(bytes) = ck.asset(&comp.name, asset_name)
                    && let Some(pt) = prediction_type_from_json_bytes(&bytes)
                {
                    return Some(pt);
                }
            }
        }
        for comp in hdr.components() {
            for asset_name in comp.assets.keys() {
                if (asset_name == "scheduler_config.json"
                    || asset_name.ends_with("/scheduler_config.json"))
                    && let Ok(bytes) = ck.asset(&comp.name, asset_name)
                    && let Some(pt) = prediction_type_from_json_bytes(&bytes)
                {
                    return Some(pt);
                }
            }
        }
        if let Some(unet) = hdr.component("unet")
            && let Some(pt) =
                prediction_type_from_json_bytes(&tensorfs::format::config_json(&unet.config))
        {
            return Some(pt);
        }
        None
    };

    if let Some(pt) = inspect_checkpoint(primary_checkpoint) {
        return pt;
    }
    for ck in all_checkpoints {
        if let Some(pt) = inspect_checkpoint(ck) {
            return pt;
        }
    }
    PredictionType::Epsilon
}

// ============================================================================
// Tokenizer, Dual-CLIP Conditioning & Image Preprocessing Helpers
// ============================================================================

/// Host-ready dual-CLIP conditioning buffers produced by [`encode_sdxl_conditioning`].
#[derive(Debug, Clone)]
pub struct SdxlHostConditioning {
    pub batch: usize,
    pub seq_len: usize,
    pub prompt_embeds_f32: Vec<f32>,
    pub pooled_embeds_f32: Vec<f32>,
    pub add_emb_in_bf16: Vec<u8>,
    pub used_zero_uncond: bool,
    pub clip_passes_executed: usize,
}

/// Encode `prompt` + optional `negative_prompt` through a real [`SdxlPromptEncoder`] (Dual CLIP
/// ViT-L + OpenCLIP ViT-bigG + exact zero-uncond CFG rule) and pack `add_emb_in` with SDXL
/// `time_ids(height, width)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_sdxl_conditioning(
    encoder: &SdxlPromptEncoder,
    ctx: &StepCtx,
    prompt: &str,
    negative_prompt: &str,
    guidance: f32,
    width: u32,
    height: u32,
    addition_time_embed_dim: usize,
) -> strassen::Result<SdxlHostConditioning> {
    let neg_opt = (!negative_prompt.trim().is_empty()).then_some(negative_prompt);
    let cond = encoder.encode_for_cfg(ctx, prompt, neg_opt, guidance)?;
    let seq_len = cond.prompt_embeds.dim(1)?;
    let prompt_embeds_f32 = ctx.to_host_f32(&cond.prompt_embeds)?;
    let pooled_embeds_f32 = ctx.to_host_f32(&cond.pooled_embeds)?;
    let pooled_dim = encoder.pooled_embed_dim();
    let time_ids = sdxl_time_ids(height, width);
    let mut add_emb_in_bf16 =
        Vec::with_capacity(cond.batch * (pooled_dim + 6 * addition_time_embed_dim) * 2);
    for b in 0..cond.batch {
        let slice = &pooled_embeds_f32[b * pooled_dim..(b + 1) * pooled_dim];
        add_emb_in_bf16.extend_from_slice(&sdxl_pack_add_embedding_input_bf16(
            slice,
            time_ids,
            addition_time_embed_dim,
        ));
    }
    Ok(SdxlHostConditioning {
        batch: cond.batch,
        seq_len,
        prompt_embeds_f32,
        pooled_embeds_f32,
        add_emb_in_bf16,
        used_zero_uncond: cond.used_zero_uncond,
        clip_passes_executed: cond.clip_passes_executed,
    })
}

fn parse_pad_token_from_json(bytes: &[u8]) -> Option<String> {
    let val: Value = serde_json::from_slice(bytes).ok()?;
    let pad = val.get("pad_token")?;
    if let Some(s) = pad.as_str() {
        return Some(s.to_owned());
    }
    pad.get("content")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Load a CLIP [`Tokenizer`] from a checkpoint component's assets (`tokenizer.json` or HF CLIP
/// BPE `vocab.json` + `merges.txt`).
pub fn load_clip_tokenizer_from_assets<F>(
    asset_names: &[&str],
    comp_name: &str,
    mut read_asset: F,
) -> Option<Tokenizer>
where
    F: FnMut(&str) -> Option<Vec<u8>>,
{
    let find_suffix = |suffix: &str| -> Option<&str> {
        let slashed = format!("/{suffix}");
        asset_names
            .iter()
            .copied()
            .find(|&name| name == suffix || name.ends_with(&slashed))
    };

    if let Some(tok_json_name) = find_suffix("tokenizer.json")
        && let Some(bytes) = read_asset(tok_json_name)
        && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
    {
        return Some(tok);
    }

    let vocab_name = find_suffix("vocab.json")?;
    let merges_name = find_suffix("merges.txt")?;
    let vocab_bytes = read_asset(vocab_name)?;
    let merges_bytes = read_asset(merges_name)?;

    let is_tok2 = comp_name.ends_with("_2");
    let default_pad_id = if is_tok2 {
        CLIP_2_PAD_TOKEN_ID
    } else {
        CLIP_1_PAD_TOKEN_ID
    };
    let default_pad_token = if is_tok2 { "!" } else { "<|endoftext|>" };

    let pad_token = find_suffix("special_tokens_map.json")
        .and_then(&mut read_asset)
        .and_then(|b| parse_pad_token_from_json(&b))
        .or_else(|| {
            find_suffix("tokenizer_config.json")
                .and_then(&mut read_asset)
                .and_then(|b| parse_pad_token_from_json(&b))
        })
        .unwrap_or_else(|| default_pad_token.to_owned());

    load_clip_bpe_tokenizer(&vocab_bytes, &merges_bytes, &pad_token, default_pad_id).ok()
}

fn load_component_tokenizer(ck: &Checkpoint, comp_name: &str) -> Option<Tokenizer> {
    let comp = ck.header().component(comp_name)?;
    let names: Vec<&str> = comp.assets.keys().map(String::as_str).collect();
    load_clip_tokenizer_from_assets(&names, comp_name, |asset_name| {
        ck.asset(&comp.name, asset_name).ok()
    })
}

fn try_load_sdxl_prompt_encoder(
    engine: Arc<Engine>,
    checkpoints: &[Arc<Checkpoint>],
    fallback_tokenizer_1: Option<Arc<Tokenizer>>,
    fallback_tokenizer_2: Option<Arc<Tokenizer>>,
) -> Result<Option<SdxlPromptEncoder>> {
    let mut te1_ck: Option<Arc<Checkpoint>> = None;
    let mut te2_ck: Option<Arc<Checkpoint>> = None;
    let mut tok1: Option<Tokenizer> = None;
    let mut tok2: Option<Tokenizer> = None;

    for ck in checkpoints {
        if te1_ck.is_none() && ck.header().component("text_encoder").is_some() {
            te1_ck = Some(Arc::clone(ck));
        }
        if te2_ck.is_none() && ck.header().component("text_encoder_2").is_some() {
            te2_ck = Some(Arc::clone(ck));
        }
        if tok1.is_none() {
            tok1 = load_component_tokenizer(ck, "tokenizer");
        }
        if tok2.is_none() {
            tok2 = load_component_tokenizer(ck, "tokenizer_2");
        }
    }

    let (Some(ck1), Some(ck2)) = (te1_ck, te2_ck) else {
        return Ok(None);
    };

    let t1 = tok1
        .or_else(|| fallback_tokenizer_1.as_deref().cloned())
        .ok_or_else(|| {
            ModelError::InvalidInput(
                "SDXL checkpoint contains `text_encoder` + `text_encoder_2` but is missing `tokenizer`"
                    .into(),
            )
        })?;
    let t2 = tok2
        .or_else(|| fallback_tokenizer_2.as_deref().cloned())
        .unwrap_or_else(|| t1.clone());

    let pair = SdxlClipTokenizerPair::from_tokenizers(t1, t2);
    let cfg1 = ClipTextConfig::from_component(
        ck1.component("text_encoder")
            .map_err(|e| ModelError::Weights(e.to_string()))?,
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let cfg2 = ClipTextConfig::from_component(
        ck2.component("text_encoder_2")
            .map_err(|e| ModelError::Weights(e.to_string()))?,
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    let w1 = make_live_weight_loader(
        Arc::clone(&engine),
        ck1,
        "text_encoder",
        QuantPolicy::force_bf16(),
    )?;
    let w2 = make_live_weight_loader(
        Arc::clone(&engine),
        ck2,
        "text_encoder_2",
        QuantPolicy::force_bf16(),
    )?;
    let enc1 = ClipTextEncoder::load(cfg1, &w1)?;
    let enc2 = ClipTextEncoder::load(cfg2, &w2)?;

    SdxlPromptEncoder::new(pair, enc1, enc2)
        .map(Some)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

/// Aspect-ratio-preserving center-crop + Lanczos-3 resize (`RoundingMode::HalfAwayFromZero`) for
/// SDXL `img2img` and `upscale` inputs so non-square images are never stretched or blurred.
pub fn center_crop_and_resize_rgb8(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> strassen::Result<Vec<u8>> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| strassen::Error::Config("SDXL init_image dimensions overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb.len() != expected {
        return Err(strassen::Error::Config(format!(
            "SDXL init_image invalid buffer: len={} for {src_w}x{src_h}x3 -> {dst_w}x{dst_h}",
            rgb.len()
        )));
    }

    let lhs = u64::from(src_w) * u64::from(dst_h);
    let rhs = u64::from(dst_w) * u64::from(src_h);
    let (crop_w, crop_h) = if lhs > rhs {
        let cw = ((u64::from(src_h) * u64::from(dst_w) + u64::from(dst_h) / 2) / u64::from(dst_h))
            .clamp(1, u64::from(src_w)) as u32;
        (cw, src_h)
    } else if lhs < rhs {
        let ch = ((u64::from(src_w) * u64::from(dst_h) + u64::from(dst_w) / 2) / u64::from(dst_w))
            .clamp(1, u64::from(src_h)) as u32;
        (src_w, ch)
    } else {
        (src_w, src_h)
    };

    let cropped = if crop_w != src_w || crop_h != src_h {
        strassen_media::resize::center_crop_rgb_u8(rgb, src_w, src_h, crop_w, crop_h)
            .map_err(|e| strassen::Error::Config(format!("SDXL init_image center-crop failed: {e}")))?
    } else {
        rgb.to_vec()
    };

    strassen_media::resize::resize_lanczos3_rgb8(
        &cropped,
        crop_w as usize,
        crop_h as usize,
        dst_w as usize,
        dst_h as usize,
        strassen_media::resize::RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| strassen::Error::Config(format!("SDXL init_image resize failed: {e}")))
}

fn upload_nchw_for_vae(ctx: &StepCtx, data: &[f32], shape: [usize; 4]) -> Result<Tensor> {
    let t = if ctx.engine().is_cuda() || ctx.engine().is_metal() {
        ctx.from_host_f32_as_bf16(data, shape)?
    } else {
        ctx.from_host_f32(data, shape)?
    };
    Ok(t.with_layout(Layout::Nchw))
}

fn validate_and_log_encoded_latent(clean_f32: &[f32], width: u32, height: u32) -> Result<()> {
    strassen_media::image::check_finite_rgb(clean_f32)
        .map_err(|e| ModelError::Execution(format!("SDXL img2img encoded latent: {e}")))?;
    let n = clean_f32.len().max(1) as f64;
    let mean = clean_f32.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = (clean_f32
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n)
        .max(0.0);
    let std = var.sqrt();
    tracing::info!(
        width,
        height,
        elems = clean_f32.len(),
        mean,
        std,
        "SDXL img2img VAE encoded latent stats"
    );
    Ok(())
}

fn build_sdxl_outpaint_inpaint_masks(
    mask_gray: &[u8],
    width: u32,
    height: u32,
) -> Result<PreparedInpaintMasks> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ModelError::InvalidInput("SDXL outpaint mask dimensions overflow".into()))?;
    if mask_gray.len() != expected {
        return Err(ModelError::InvalidInput(format!(
            "SDXL outpaint mask length {} != {width}x{height} ({expected})",
            mask_gray.len()
        )));
    }
    let raw_redraw: Vec<f32> = mask_gray.iter().map(|&v| f32::from(v) / 255.0).collect();
    prepare_inpaint_masks(
        &raw_redraw,
        width as usize,
        height as usize,
        &SdxlInpaintConfig {
            grow_px: 0,
            mask_blur: 0.0,
            ..SdxlInpaintConfig::default()
        },
    )
    .map_err(|e| ModelError::InvalidInput(format!("SDXL outpaint mask prep failed: {e}")))
}

fn apply_rgb_postprocess_to_rgba8<F>(rgba: Vec<u8>, f: F) -> Result<Vec<u8>>
where
    F: FnOnce(Vec<u8>) -> Result<Vec<u8>>,
{
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    let processed_rgb = f(rgb)?;
    let mut out = Vec::with_capacity(rgba.len());
    for (src_px, dst_px) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(processed_rgb.as_chunks::<3>().0)
    {
        out.extend_from_slice(dst_px);
        out.push(src_px[3]);
    }
    Ok(out)
}

const SDXL_VAE_TILED_VRAM_THRESHOLD_BYTES: u64 = 20 * 1024 * 1024 * 1024;
const SDXL_VAE_LOW_VRAM_THRESHOLD_BYTES: u64 = 10 * 1024 * 1024 * 1024;
const SDXL_VAE_TILED_PIXEL_THRESHOLD: u64 = 1024 * 1024;

/// Choose VAE decode spatial tiling for `(eff_w, eff_h)` under `vram_budget_bytes`.
///
/// - On `<= 20 GiB` GPUs (e.g., 16 GiB RTX 4060 Ti, 12 GiB RTX 4070, 6–8 GiB laptops) when
///   decoding images larger than `1024×1024` (such as `2048×2048`), avoid untiled full-frame
///   decode (~5–6 GiB peak VAE scratch) by selecting tiled decode upfront:
///   - `10..=20 GiB`: `128`-latent (`1024 px`) tiles with `16`-latent (`128 px`) overlap.
///   - `< 10 GiB`: `64`-latent (`512 px`) tiles with `16`-latent (`128 px`) overlap.
/// - On `> 20 GiB` GPUs (24–80+ GiB), `<= 1024×1024` images, or CPU (`vram_budget_bytes == 0`),
///   keep `VaeTileConfig::full()` (which still falls back reactively via `run_adaptive` on OOM).
fn select_sdxl_vae_tile_config(
    eff_w: u32,
    eff_h: u32,
    vram_budget_bytes: u64,
) -> VaeTileConfig {
    let pixels = u64::from(eff_w).saturating_mul(u64::from(eff_h));
    if vram_budget_bytes > 0
        && vram_budget_bytes <= SDXL_VAE_TILED_VRAM_THRESHOLD_BYTES
        && pixels > SDXL_VAE_TILED_PIXEL_THRESHOLD
    {
        let tile_latent_size = if vram_budget_bytes < SDXL_VAE_LOW_VRAM_THRESHOLD_BYTES {
            64
        } else {
            128
        };
        VaeTileConfig {
            tile_latent_size,
            overlap_latents: 16,
        }
    } else {
        VaeTileConfig::full()
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_sdxl_latent_tiled_to_bytes_with_inpaint(
    vae_decoder: &VaeDecoder,
    ctx: &StepCtx,
    latent_f32: &[f32],
    width: u32,
    height: u32,
    tile: VaeTileConfig,
    inpaint_composite: Option<(&[u8], &[f32])>,
    output_format: ImageFormat,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let h_lat = (height / SDXL_LATENT_SCALE) as usize;
    let w_lat = (width / SDXL_LATENT_SCALE) as usize;
    let vae_dtype = if ctx.engine().is_cuda() || ctx.engine().is_metal() {
        DType::Bf16
    } else {
        DType::F32
    };
    let decoded_chw_f32 = vae_decoder.decode_host_f32_adaptive(
        ctx,
        latent_f32,
        [1, 4, h_lat, w_lat],
        vae_dtype,
        true,
        Some(tile),
    )?;
    let out_c = vae_decoder.config.out_channels as usize;
    let (mut rgba_u8, _stats) = f32_chw_to_rgba_u8(&decoded_chw_f32, out_c, width, height)
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    if let Some((orig_rgb, pixel_mask)) = inpaint_composite {
        rgba_u8 = apply_rgb_postprocess_to_rgba8(rgba_u8, |rgb| {
            composite_inpaint_rgb_u8(
                &rgb,
                orig_rgb,
                pixel_mask,
                width as usize,
                height as usize,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))
        })?;
    }
    let media_fmt = match output_format {
        ImageFormat::Png => ImageOutputFormat::Png,
        ImageFormat::Webp => ImageOutputFormat::Webp,
        ImageFormat::Jpeg => {
            return Err(ModelError::InvalidInput(
                "SDXL supports lossless `webp` or `png` output_format".into(),
            ));
        }
    };
    let encoded = encode_image_rgba(&rgba_u8, width, height, media_fmt)
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    Ok((encoded, rgba_u8))
}

// ============================================================================
// IP-Adapter Plus & ControlNet Union Checkpoint Discovery
// ============================================================================

#[derive(Debug, Clone)]
struct SdxlIpAdapterCheckpoints {
    vision_ck: Arc<Checkpoint>,
    vision_comp: String,
    resampler_ck: Arc<Checkpoint>,
    resampler_comp: String,
    resampler_prefix: Option<String>,
    attn_ck: Arc<Checkpoint>,
    attn_comp: String,
    attn_prefix: Option<String>,
}

fn component_looks_like_ip_adapter_plus_resampler(comp: &tensorfs::format::Component) -> bool {
    comp.tensors
        .iter()
        .any(|t| t.key == "latents" || t.key == "image_proj.latents")
}

fn component_looks_like_ip_adapter_attn(comp: &tensorfs::format::Component) -> bool {
    comp.tensors.iter().any(|t| {
        t.key.ends_with(".to_k_ip.weight") || t.key.ends_with(".to_v_ip.weight")
    })
}

fn component_mentions_unsupported_face_adapter(comp: &tensorfs::format::Component) -> bool {
    let comp_name = comp.name.to_ascii_lowercase();
    let cls = comp.class.name.to_ascii_lowercase();
    if comp_name == "image_proj"
        || comp_name == "ip_adapter"
        || cls.contains("faceid")
        || cls.contains("arcface")
        || cls.contains("scrfd")
    {
        return true;
    }
    comp.tensors.iter().any(|t| {
        let lower = t.key.to_ascii_lowercase();
        lower.contains("faceid")
            || lower.contains("id_embeds")
            || lower.contains("to_k_lora")
            || lower.starts_with("lora_weights.")
            || lower.starts_with("proj.0.")
            || lower.starts_with("image_proj.proj.0.")
    })
}

/// Discover bound SDXL IP-Adapter Plus (`h94/ip-adapter-plus-sdxl-vit-h`) + LAION OpenCLIP
/// ViT-H/14 checkpoints while honoring Owner decision (2026-12-07) FaceID refusal.
fn discover_sdxl_ip_adapter_checkpoints(
    all_checkpoints: &[Arc<Checkpoint>],
) -> Result<Option<SdxlIpAdapterCheckpoints>> {
    let mut vision: Option<(Arc<Checkpoint>, String)> = None;
    let mut resampler: Option<(Arc<Checkpoint>, String, Option<String>)> = None;
    let mut attn: Option<(Arc<Checkpoint>, String, Option<String>)> = None;
    let mut unsupported_err: Option<String> = None;

    for ck in all_checkpoints {
        for comp in ck.components() {
            if vision.is_none() && looks_like_clip_vision_vit_h(comp) {
                vision = Some((Arc::clone(ck), comp.name.clone()));
            }

            let is_resampler = component_looks_like_ip_adapter_plus_resampler(comp);
            let is_attn = component_looks_like_ip_adapter_attn(comp);

            if (is_resampler || is_attn || component_mentions_unsupported_face_adapter(comp))
                && let Err(err) = reject_unsupported_ip_adapter_component(comp)
            {
                if unsupported_err.is_none() {
                    unsupported_err = Some(err.to_string());
                }
                continue;
            }

            if resampler.is_none() && is_resampler {
                let prefix = comp
                    .tensors
                    .iter()
                    .any(|t| t.key == "image_proj.latents")
                    .then(|| "image_proj".to_owned());
                resampler = Some((Arc::clone(ck), comp.name.clone(), prefix));
            }
            if attn.is_none() && is_attn {
                let prefix = comp
                    .tensors
                    .iter()
                    .any(|t| t.key.starts_with("ip_adapter."))
                    .then(|| "ip_adapter".to_owned());
                attn = Some((Arc::clone(ck), comp.name.clone(), prefix));
            }
        }
    }

    if let (
        Some((vision_ck, vision_comp)),
        Some((resampler_ck, resampler_comp, resampler_prefix)),
        Some((attn_ck, attn_comp, attn_prefix)),
    ) = (vision, resampler, attn)
    {
        return Ok(Some(SdxlIpAdapterCheckpoints {
            vision_ck,
            vision_comp,
            resampler_ck,
            resampler_comp,
            resampler_prefix,
            attn_ck,
            attn_comp,
            attn_prefix,
        }));
    }

    if let Some(msg) = unsupported_err {
        return Err(ModelError::InvalidInput(msg));
    }

    Ok(None)
}

fn discover_sdxl_controlnet_checkpoint(
    all_checkpoints: &[Arc<Checkpoint>],
) -> Option<(Arc<Checkpoint>, String)> {
    for ck in all_checkpoints {
        for comp in ck.components() {
            if looks_like_sdxl_controlnet_union(comp) {
                return Some((Arc::clone(ck), comp.name.clone()));
            }
        }
    }
    None
}

// ============================================================================
// Stage-1 DryRunTape & Deterministic GraphKey (cr-415 / cr-416)
// ============================================================================

/// Build a Stage-1 [`DryRunTape`] describing SDXL's Dual-CLIP + UNet + VAE (+ optional
/// ControlNet / IP-Adapter / HiDiffusion) memory envelope (`cr-415`, zero hand-rolled formulas).
#[allow(clippy::too_many_arguments)]
pub fn build_sdxl_dry_run_tape(
    cfg: &SdxlConfig,
    width: u32,
    height: u32,
    batch: usize,
    hidiffusion: bool,
    has_controlnet: bool,
    has_ip_adapter: bool,
) -> DryRunTape {
    let b = batch.max(1);
    let h0 = (height.max(64) / SDXL_LATENT_SCALE) as usize;
    let w0 = (width.max(64) / SDXL_LATENT_SCALE) as usize;
    let seq_len = SDXL_DEFAULT_TEXT_TOKENS as usize;
    let cross_dim = cfg.cross_attention_dim as usize;
    let c0 = cfg.block_out_channels[0] as usize;
    let c1 = cfg.block_out_channels[1] as usize;
    let c2 = cfg.block_out_channels[2] as usize;

    let mut tape = DryRunTape::new("sdxl");
    tape.record_op(TapeOp::new(
        "dual_clip.encode",
        vec![vec![b, seq_len]],
        vec![vec![b, seq_len, cross_dim]],
        DType::Bf16,
    ));
    if has_ip_adapter {
        tape.record_op(TapeOp::new(
            "ip_adapter_plus.encode",
            vec![vec![b, 3, 224, 224]],
            vec![vec![b, 16, cross_dim]],
            DType::Bf16,
        ));
    }
    if has_controlnet {
        tape.record_op(TapeOp::new(
            "controlnet_union.forward",
            vec![
                vec![b, cfg.in_channels as usize, h0, w0],
                vec![1, 3, height as usize, width as usize],
            ],
            vec![vec![b, c0, h0, w0], vec![b, c1, h0 / 2, w0 / 2]],
            DType::Bf16,
        ));
    }
    let mut unet_op = TapeOp::new(
        "unet.stage_down0",
        vec![vec![b, cfg.in_channels as usize, h0, w0]],
        vec![vec![b, c0, h0, w0]],
        DType::Bf16,
    );
    if hidiffusion {
        let extra = (b as u64)
            .saturating_mul(c1 as u64)
            .saturating_mul((h0 / 2).max(1) as u64)
            .saturating_mul((w0 / 2).max(1) as u64)
            .saturating_mul(2);
        unet_op = unet_op.with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "hidiffusion_raunet".into(),
            transition_step: 0,
            worst_case_batch: b,
            extra_bytes: extra,
        });
    }
    tape.record_op(unet_op);
    tape.record_op(TapeOp::new(
        "unet.stage_down1",
        vec![vec![b, c0, h0, w0]],
        vec![vec![b, c1, (h0 / 2).max(1), (w0 / 2).max(1)]],
        DType::Bf16,
    ));
    tape.record_op(TapeOp::new(
        "unet.stage_mid",
        vec![vec![b, c1, (h0 / 2).max(1), (w0 / 2).max(1)]],
        vec![vec![b, c2, (h0 / 4).max(1), (w0 / 4).max(1)]],
        DType::Bf16,
    ));
    tape.record_op(TapeOp::new(
        "unet.stage_up2",
        vec![vec![b, c1, (h0 / 2).max(1), (w0 / 2).max(1)]],
        vec![vec![b, c0, h0, w0]],
        DType::Bf16,
    ));
    tape.record_op(TapeOp::new(
        "unet.conv_out",
        vec![vec![b, c0, h0, w0]],
        vec![vec![b, cfg.out_channels as usize, h0, w0]],
        DType::Bf16,
    ));

    let tile_px = 512usize.min(width.max(height) as usize);
    let tile_act = (tile_px as u64)
        .saturating_mul(tile_px as u64)
        .saturating_mul(128)
        .saturating_mul(2);
    let overlap_bytes = (tile_px as u64).saturating_mul(64).saturating_mul(16);
    tape.record_op(
        TapeOp::new(
            "vae.decode_tiled",
            vec![vec![1, 4, h0, w0]],
            vec![vec![1, 3, height as usize, width as usize]],
            DType::Bf16,
        )
        .with_dynamic_bound(DynamicBound::TilePlanBound {
            max_tiles: ((width as usize).div_ceil(tile_px.max(1)))
                * ((height as usize).div_ceil(tile_px.max(1))),
            tile_activation_bytes: tile_act,
            spatial_overlap_bytes: overlap_bytes,
        }),
    );

    let persistent_latents = (b as u64)
        .saturating_mul((c0 as u64) * 3)
        .saturating_mul(h0 as u64)
        .saturating_mul(w0 as u64)
        .saturating_mul(2);
    tape.set_persistent_bytes(persistent_latents);
    tape
}

fn make_live_weight_loader(
    engine: Arc<Engine>,
    checkpoint: Arc<Checkpoint>,
    component: &str,
    policy: QuantPolicy,
) -> Result<WeightLoader> {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        Ok(WeightLoader::from_checkpoint_live(
            engine, checkpoint, component, policy,
        )?)
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        let _ = (engine, checkpoint, component, policy);
        Err(ModelError::Execution(
            "SDXL live GPU checkpoint loading requires `cuda` or `metal` feature".into(),
        ))
    }
}

fn hash_attention_policy(policy: &AttentionPolicy) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let repr = format!("{policy:?}");
    let mut h = FNV_OFFSET;
    for &b in repr.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Build a deterministic [`GraphKey`] for SDXL's UNet CUDA Graph cache.
#[allow(clippy::too_many_arguments)]
pub fn build_sdxl_graph_key(
    device: i32,
    instance_id: u64,
    batch: usize,
    h0: usize,
    w0: usize,
    seq_len: usize,
    lora_epoch: u64,
    attn_policy_hash: u64,
) -> GraphKey {
    let regime = ExecutionRegime::new(format!("sdxl:dev{device}:b{batch}:{h0}x{w0}:t{seq_len}"));
    GraphKey::builder(0, 0)
        .model_instance_id(instance_id)
        .regime(&regime)
        .lora_epoch(lora_epoch)
        .attention_policy_hash(attn_policy_hash)
        .build()
}

// ============================================================================
// Normalized Request & Input Parsing
// ============================================================================

#[derive(Debug, Clone)]
struct PreparedSdxlControl {
    image: StagedMedia,
    mode: ControlNetUnionMode,
    strength: f32,
}

#[derive(Debug, Clone)]
struct NormalizedSdxlRequest {
    entrypoint: String,
    prompt: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    explicit_steps: bool,
    guidance_scale: f32,
    explicit_guidance: bool,
    seed: u64,
    num_images: u32,
    turbo: bool,
    scheduler: SdxlSchedulerKind,
    explicit_scheduler: bool,
    hidiffusion: Option<bool>,
    init_image: Option<StagedMedia>,
    has_edit_target: bool,
    edit_frame: Option<EditFrame>,
    strength: f64,
    reference_images: Vec<StagedMedia>,
    reference_strength: f32,
    controls: Vec<PreparedSdxlControl>,
    upscale: bool,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

fn parse_aspect_pair_u32(aspect_ratio: Option<&AspectRatio>) -> (u32, u32) {
    let Some(ar) = aspect_ratio else {
        return (1, 1);
    };
    let Ok((aw, ah)) = parse_aspect_pair(ar.as_str()) else {
        return (1, 1);
    };
    let scale = 1000.0;
    let w = (aw * scale).round().max(1.0) as u32;
    let h = (ah * scale).round().max(1.0) as u32;
    (w, h)
}

fn convert_and_validate_edit_frame(raw: Option<CatalogEditFrame>) -> Result<Option<EditFrame>> {
    let Some(f) = raw else {
        return Ok(None);
    };
    let frame = EditFrame {
        x: f.x,
        y: f.y,
        w: f.w,
        h: f.h,
    };
    frame.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(frame))
}

fn parse_reference_role_is_edit(item: &Value) -> Result<bool> {
    let Some(role_val) = item.as_object().and_then(|m| m.get("role")) else {
        return Ok(false);
    };
    if role_val.is_null() {
        return Ok(false);
    }
    let raw = role_val
        .as_str()
        .ok_or_else(|| ModelError::InvalidInput("reference `role` must be a string".into()))?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "reference" | "ref" => Ok(false),
        "edit" => Ok(true),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported reference `role` {other:?} (expected `reference` or `edit`)"
        ))),
    }
}

fn parse_direct_reference_item(idx: usize, item: Value) -> Result<(StagedMedia, bool)> {
    let is_edit = parse_reference_role_is_edit(&item)?;
    let field = format!("references[{idx}]");
    let media = match item {
        Value::Object(mut obj) => {
            if let Some(file_val) = obj
                .remove("file")
                .or_else(|| obj.remove("id"))
                .or_else(|| obj.remove("asset"))
            {
                StagedMedia::from_wire_value(&field, file_val)?
            } else {
                return Err(ModelError::InvalidInput(format!(
                    "`{field}` object is missing `file`, `id`, or `asset`"
                )));
            }
        }
        other => StagedMedia::from_wire_value(&field, other)?,
    };
    Ok((media, is_edit))
}

fn parse_control_entries(raw_controls: Vec<Value>) -> Result<Vec<PreparedSdxlControl>> {
    let mut out = Vec::with_capacity(raw_controls.len());
    for (idx, item) in raw_controls.into_iter().enumerate() {
        let mut obj = match item {
            Value::Object(m) => m,
            _ => {
                return Err(ModelError::InvalidInput(format!(
                    "SDXL `control[{idx}]` must be a JSON object"
                )));
            }
        };
        let kind_str = obj
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("SDXL `control[{idx}]` is missing `kind`"))
            })?
            .to_owned();
        let mode =
            ControlNetUnionMode::parse(&kind_str).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let strength = match obj.get("strength").filter(|v| !v.is_null()) {
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "SDXL `control[{idx}].strength` must be a number"
                    ))
                })? as f32;
                if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                    return Err(ModelError::InvalidInput(format!(
                        "SDXL `control[{idx}].strength` ({s}) must be in [0.0, 2.0]"
                    )));
                }
                s
            }
            None => 1.0,
        };
        let img_val = obj
            .remove("image")
            .filter(|v| !v.is_null())
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("SDXL `control[{idx}]` is missing `image`"))
            })?;
        let image = StagedMedia::from_wire_value(&format!("control[{idx}].image"), img_val)?;
        out.push(PreparedSdxlControl {
            image,
            mode,
            strength,
        });
    }
    Ok(out)
}

fn preprocess_sdxl_payload(entrypoint: &str, payload: &Value) -> Value {
    let mut normalized = if payload.is_null() {
        json!({})
    } else {
        payload.clone()
    };
    if let Some(obj) = normalized.as_object_mut() {
        // Normalize float-encoded integer megapixels on `image`/`upscale` (where catalog field is `i64`).
        if (entrypoint == "image" || entrypoint == "upscale")
            && let Some(mp_val) = obj.get("megapixels")
            && let Some(f) = mp_val.as_f64()
            && f.is_finite()
            && (f.fract().abs() < 1e-9)
        {
            obj.insert("megapixels".into(), Value::from(f.round() as i64));
        }
        // Strip empty-string aspect_ratio to None cleanly.
        if obj
            .get("aspect_ratio")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().is_empty())
        {
            obj.remove("aspect_ratio");
        }
        // Strip runtime host policy fields accepted at transport layer if present.
        for key in ["profile", "attention_backend", "attention_kernel", "lora_mode", "face_identity"] {
            obj.remove(key);
        }
    }
    normalized
}

#[allow(clippy::too_many_arguments)]
fn normalize_sdxl_request(
    entrypoint: &str,
    raw_obj: Option<&serde_json::Map<String, Value>>,
    prompt_input: PromptInput,
    negative_prompt_opt: Option<String>,
    aspect_ratio: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    seed_opt: Option<u64>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    turbo_opt: Option<bool>,
    num_images: u32,
    scheduler_opt: Option<String>,
    hidiffusion_opt: Option<bool>,
    init_image_opt: Option<StagedMedia>,
    strength_val: f64,
    reference_strength_val: f64,
    direct_references: Option<Vec<Value>>,
    control_raw: Vec<Value>,
    upscale_flag: bool,
    edit_frame_raw: Option<CatalogEditFrame>,
    output_format_opt: Option<String>,
    meta: &PrepareMeta,
) -> Result<NormalizedSdxlRequest> {
    let ep_upscale = entrypoint.to_ascii_lowercase().contains("upscale");
    let upscale = ep_upscale || upscale_flag;

    let explicit_scheduler = raw_obj
        .and_then(|o| o.get("scheduler"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let scheduler = match scheduler_opt.as_deref() {
        Some(s) => SdxlSchedulerKind::parse(s).map_err(ModelError::InvalidInput)?,
        None => SdxlSchedulerKind::Dpmpp2mKarras,
    };

    let explicit_guidance = raw_obj.is_some_and(|o| {
        o.get("guidance")
            .or_else(|| o.get("guidance_scale"))
            .is_some_and(|v| !v.is_null())
    });
    let explicit_steps = raw_obj.is_some_and(|o| {
        o.get("num_inference_steps")
            .or_else(|| o.get("steps"))
            .is_some_and(|v| !v.is_null())
    });
    let explicit_dimensions = width_opt.is_some()
        || height_opt.is_some()
        || aspect_ratio.is_some();

    if !strength_val.is_finite() || strength_val <= 0.0 || strength_val > 1.0 {
        return Err(ModelError::InvalidInput(format!(
            "`strength`/`denoise` ({strength_val}) must be finite and in (0.0, 1.0]"
        )));
    }
    let reference_strength = reference_strength_val as f32;
    if !reference_strength.is_finite() || !(0.0..=2.0).contains(&reference_strength) {
        return Err(ModelError::InvalidInput(format!(
            "`reference_strength` ({reference_strength}) must be finite and in [0.0, 2.0]"
        )));
    }

    let output_format = match output_format_opt.as_deref() {
        Some(s) => ImageFormat::parse(s)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "SDXL supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let edit_frame = convert_and_validate_edit_frame(edit_frame_raw)?;

    // Extract prompt text + `<edit:name>` / reference routing.
    let mut prompt_text = prompt_input.text;
    let mut init_image = init_image_opt;
    let mut reference_images: Vec<StagedMedia> = Vec::new();
    let mut found_edit_target = false;
    let mut edit_count = 0usize;

    for r in prompt_input.references {
        if r.media.kind() == Some(MediaKind::Video) || r.media.kind() == Some(MediaKind::Audio) {
            continue;
        }
        let is_edit = r
            .role
            .as_deref()
            .is_some_and(|role| role.eq_ignore_ascii_case("edit"));
        if is_edit {
            edit_count += 1;
            if edit_count > 1 {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references"
                        .into(),
                ));
            }
            found_edit_target = true;
            // Route `<edit:name>` directly into `init_image` when none was supplied, and
            // unconditionally keep it out of IP-Adapter `reference_images`.
            if init_image.is_none() {
                init_image = Some(r.media);
            }
            continue;
        }
        reference_images.push(r.media);
    }

    if reference_images.is_empty()
        && !found_edit_target
        && let Some(raw_refs) = direct_references
    {
        for (idx, item) in raw_refs.into_iter().enumerate() {
            let (media, is_edit) = parse_direct_reference_item(idx, item)?;
            if is_edit {
                edit_count += 1;
                if edit_count > 1 {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references"
                            .into(),
                    ));
                }
                found_edit_target = true;
                if init_image.is_none() {
                    init_image = Some(media);
                }
                continue;
            }
            reference_images.push(media);
        }
    }

    let has_edit_target = !upscale && found_edit_target;
    if reference_images.len() > SDXL_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "SDXL supports at most {SDXL_MAX_REFERENCES} reference images (got {})",
            reference_images.len()
        )));
    }

    let controls = parse_control_entries(control_raw)?;

    let mut negative_prompt = negative_prompt_opt.unwrap_or_default();
    if upscale {
        if prompt_text.trim().is_empty() {
            prompt_text = SDXL_UPSCALE_PROMPT.to_owned();
        }
        if negative_prompt.trim().is_empty() {
            negative_prompt = SDXL_UPSCALE_NEGATIVE.to_owned();
        }
    }

    let turbo = entrypoint.to_ascii_lowercase().contains("turbo") || turbo_opt.unwrap_or(false);
    let steps = match steps_opt {
        Some(s) => {
            if !(1..=SDXL_MAX_STEPS).contains(&s) {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..={SDXL_MAX_STEPS}"
                )));
            }
            s as usize
        }
        None if turbo => 8,
        None => scheduler.default_steps(),
    };

    let guidance_scale = match guidance_opt {
        Some(g) => {
            let gf = g as f32;
            if !gf.is_finite() || !(0.0..=50.0).contains(&gf) {
                return Err(ModelError::InvalidInput(format!(
                    "`guidance` ({gf}) must be finite and in 0.0..=50.0"
                )));
            }
            gf
        }
        None => SDXL_DEFAULT_GUIDANCE,
    };

    if let Some(mp) = megapixels_opt
        && (!mp.is_finite() || mp <= 0.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({mp}) must be finite and positive"
        )));
    }
    let default_mp = if upscale {
        8.0
    } else {
        DEFAULT_IMAGE_MEGAPIXELS
    };
    let target_mp = megapixels_opt.unwrap_or(default_mp);
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let (ar_w, ar_h) = resolve_sdxl_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let size_rule = SizeRule::new(SDXL_LATENT_SCALE * 4, 64, 4096);
    let (width, height) = if width_opt.is_some() || height_opt.is_some() {
        let req_w = u64::from(width_opt.unwrap_or(ar_w));
        let req_h = u64::from(height_opt.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let (snapped_w, snapped_h, warning) = size_rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{snapped_w}x{snapped_h}"),
                "reason": msg,
                "source": "handler",
            }));
        }
        (snapped_w, snapped_h)
    } else {
        (ar_w, ar_h)
    };

    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
            entrypoint, num_images
        )));
    }

    let seed = seed_opt.unwrap_or(42);
    let aspect_ratio_str = aspect_ratio.map(|a| a.as_str().to_owned());

    Ok(NormalizedSdxlRequest {
        entrypoint: entrypoint.to_owned(),
        prompt: prompt_text,
        negative_prompt,
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels: megapixels_opt.or_else(|| upscale.then_some(8.0)),
        explicit_dimensions,
        steps,
        explicit_steps,
        guidance_scale,
        explicit_guidance,
        seed,
        num_images: num_images.max(1),
        turbo,
        scheduler,
        explicit_scheduler,
        hidiffusion: hidiffusion_opt,
        init_image,
        has_edit_target,
        edit_frame,
        strength: strength_val,
        reference_images,
        reference_strength,
        controls,
        upscale,
        output_format,
        adjustments,
    })
}

fn resolve_sdxl_input_dimensions(
    req: &NormalizedSdxlRequest,
    src_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if !req.explicit_dimensions
        && let Some((sw, sh)) = src_dims
    {
        let (fw, fh) = if req.upscale {
            (sw, sh)
        } else {
            req.edit_frame
                .map_or((sw, sh), |f| f.framed_dimensions(sw, sh))
        };
        let default_mp = if req.upscale {
            8.0
        } else {
            DEFAULT_IMAGE_MEGAPIXELS
        };
        return resolve_sdxl_size(fw, fh, req.megapixels.unwrap_or(default_mp));
    }
    Ok((req.width, req.height))
}

// ============================================================================
// Resident Warm Session (`SdxlSession`)
// ============================================================================

struct SdxlStepCache {
    graph_key: GraphKey,
    ctx: StepCtx,
    state: SdxlStepState,
    graph: StepGraph,
}

struct SdxlCoresident {
    engine: Arc<Engine>,
    model_cfg: SdxlConfig,
    vae_cfg: VaeConfig,
    prediction_type: PredictionType,
    prompt_encoder: SdxlPromptEncoder,
    unet: SdxlUnet,
    vae_decoder: VaeDecoder,
    vae_encoder: Option<VaeEncoder>,
    ip_encoder: Option<(String, String, IpAdapterPlusEncoder)>,
    ip_attn: Option<(String, IpAdapterAttnWeights)>,
    controlnet: Option<(String, ControlNetUnionModel)>,
    vae_decoder_primed: bool,
    vae_encoder_primed_hw: Option<(u32, u32)>,
    step_cache: Option<SdxlStepCache>,
}

impl SdxlCoresident {
    fn release_scratch_only(&mut self) {
        self.step_cache = None;
        self.engine.release_ephemeral_buffers();
    }
}

/// Cached resident SDXL GPU/CPU session held by the host across warm invokes.
///
/// - `coresident = Some(...)` when usable VRAM `>= 10 GiB` (Dual-CLIP + UNet + VAE resident).
/// - `coresident = None` when usable VRAM `< 10 GiB` (phased single-stage execution so two heavy
///   stages are never co-resident).
pub struct SdxlSession {
    instance_id: u64,
    engine: Arc<Engine>,
    coresident: Option<Box<SdxlCoresident>>,
    loras: Arc<LoraSet>,
    lora_epoch: u64,
}

impl ModelSession for SdxlSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        if let Some(ref c) = self.coresident {
            vec![Arc::clone(&c.engine)]
        } else {
            vec![Arc::clone(&self.engine)]
        }
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engines().iter().any(|e| e.use_vmm_streaming())
    }

    fn release_scratch(&mut self) {
        if let Some(c) = self.coresident.as_mut() {
            c.release_scratch_only();
        } else {
            self.engine.release_ephemeral_buffers();
        }
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let changed = !Arc::ptr_eq(&self.loras, &loras)
            && !(self.loras.is_empty() && loras.is_empty());
        self.loras = loras;
        if changed {
            self.lora_epoch = self.lora_epoch.wrapping_add(1);
            if let Some(c) = self.coresident.as_mut()
                && let Some(sc) = c.step_cache.as_mut()
            {
                sc.graph.invalidate_all();
                sc.ctx.set_loras(Arc::clone(&self.loras));
            }
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// IP-Adapter / ControlNet / Denoise Loop Execution
// ============================================================================

struct SdxlDenoiseBatch {
    latents: Vec<(u64, Vec<f32>)>,
}

struct PreparedSdxlIpTokens {
    tokens_f32: Vec<f32>,
    batch: usize,
    tokens_per_batch: usize,
    cross_dim: usize,
}

struct PreparedSdxlInpaint {
    orig_rgb_u8: Vec<u8>,
    masks: PreparedInpaintMasks,
    clean_latent_f32: Vec<f32>,
}

struct PreparedSdxlControlInputs {
    entries: Vec<(ControlNetUnionMode, Vec<f32>, f32)>,
    inpaint_orig_rgb_and_masks: Option<(Vec<u8>, PreparedInpaintMasks)>,
}

fn load_sdxl_ip_adapter_encoder(
    engine: &Arc<Engine>,
    ip_cks: &SdxlIpAdapterCheckpoints,
) -> Result<IpAdapterPlusEncoder> {
    let vision_comp = ip_cks
        .vision_ck
        .component(&ip_cks.vision_comp)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let vision_cfg = ClipVisionConfig::from_component(vision_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let vision_loader = make_live_weight_loader(
        Arc::clone(engine),
        Arc::clone(&ip_cks.vision_ck),
        &ip_cks.vision_comp,
        QuantPolicy::force_bf16(),
    )?;
    let vision = ClipVisionEncoder::load(vision_cfg, &vision_loader)?;

    let res_comp = ip_cks
        .resampler_ck
        .component(&ip_cks.resampler_comp)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let res_cfg = PerceiverResamplerConfig::from_component(res_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let base_res_loader = make_live_weight_loader(
        Arc::clone(engine),
        Arc::clone(&ip_cks.resampler_ck),
        &ip_cks.resampler_comp,
        QuantPolicy::force_bf16(),
    )?;
    let res_loader = match ip_cks.resampler_prefix.as_deref() {
        Some(prefix) => base_res_loader.pp(prefix),
        None => base_res_loader,
    };
    let resampler = PerceiverResampler::load(res_cfg, &res_loader)?;
    IpAdapterPlusEncoder::new(vision, resampler)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

fn load_sdxl_ip_adapter_attn(
    engine: &Arc<Engine>,
    model_cfg: &SdxlConfig,
    ip_cks: &SdxlIpAdapterCheckpoints,
) -> Result<IpAdapterAttnWeights> {
    let attn_comp = ip_cks
        .attn_ck
        .component(&ip_cks.attn_comp)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    reject_unsupported_ip_adapter_component(attn_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let base_attn_loader = make_live_weight_loader(
        Arc::clone(engine),
        Arc::clone(&ip_cks.attn_ck),
        &ip_cks.attn_comp,
        QuantPolicy::force_bf16(),
    )?;
    let attn_loader = match ip_cks.attn_prefix.as_deref() {
        Some(prefix) => base_attn_loader.pp(prefix),
        None => base_attn_loader,
    };
    Ok(IpAdapterAttnWeights::load(model_cfg.clone(), &attn_loader)?)
}

fn decode_staged_media_rgb(media: &StagedMedia, field: &str) -> Result<(u32, u32, Vec<u8>)> {
    let path = media
        .resolved()
        .and_then(|r| r.path())
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "SDXL staged media `{field}` (`{}`) is not resolved to a local file",
                media.id()
            ))
        })?;
    decode_image_file_rgb(path)
        .map_err(|e| ModelError::InvalidInput(format!("SDXL `{field}` decode failed: {e}")))
}

fn decode_staged_media_rgba(media: &StagedMedia, field: &str) -> Result<(u32, u32, Vec<u8>)> {
    let path = media
        .resolved()
        .and_then(|r| r.path())
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "SDXL staged media `{field}` (`{}`) is not resolved to a local file",
                media.id()
            ))
        })?;
    decode_image_file_rgba(path)
        .map_err(|e| ModelError::InvalidInput(format!("SDXL `{field}` decode failed: {e}")))
}

fn encode_sdxl_ip_adapter_tokens(
    engine: &Arc<Engine>,
    ip_encoder: &mut IpAdapterPlusEncoder,
    reference_images: &[StagedMedia],
    classifier_free: bool,
) -> Result<PreparedSdxlIpTokens> {
    let mut decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(reference_images.len());
    for (idx, media) in reference_images.iter().enumerate() {
        decoded.push(decode_staged_media_rgb(media, &format!("references[{idx}]"))?);
    }
    let refs: Vec<(&[u8], usize, usize)> = decoded
        .iter()
        .map(|(w, h, rgb)| (rgb.as_slice(), *w as usize, *h as usize))
        .collect();
    let img_size = ip_encoder.vision.config.image_size;
    let batch_chw = preprocess_clip_images_rgb_u8(&refs, img_size)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let mut ip_ctx = StepCtx::with_engine(Arc::clone(engine), 64 * 1024 * 1024)?;
    let px = ip_ctx
        .from_host_f32_as_bf16(&batch_chw, [decoded.len(), 3, img_size, img_size])?
        .with_layout(Layout::Nchw);
    let cond = ip_encoder.encode_pixels(&mut ip_ctx, &px, classifier_free, false)?;
    let batch = cond.image_tokens.dim(0)?;
    let tokens_per_batch = cond.tokens_per_batch;
    let cross_dim = cond.image_tokens.dim(2)?;
    let tokens_f32 = ip_ctx.to_host_f32(&cond.image_tokens)?;
    Ok(PreparedSdxlIpTokens {
        tokens_f32,
        batch,
        tokens_per_batch,
        cross_dim,
    })
}

fn prepare_sdxl_control_inputs(
    controls: &[PreparedSdxlControl],
    width: u32,
    height: u32,
) -> Result<PreparedSdxlControlInputs> {
    let mut entries = Vec::new();
    let mut inpaint_orig_rgb_and_masks = None;
    for (idx, ctrl) in controls.iter().enumerate() {
        if ctrl.strength <= 0.0 {
            continue;
        }
        let field = format!("control[{idx}].image");
        if ctrl.mode == ControlNetUnionMode::Inpaint {
            let (cw, ch, rgba) = decode_staged_media_rgba(&ctrl.image, &field)?;
            let (chw, raw_redraw_mask) = preprocess_control_inpaint_rgba_u8(
                &rgba,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let masks = prepare_inpaint_masks(
                &raw_redraw_mask,
                width as usize,
                height as usize,
                &SdxlInpaintConfig::sdxl_default(),
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let mut orig_rgb_src = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
            for px in rgba.as_chunks::<4>().0 {
                orig_rgb_src.extend_from_slice(&px[..3]);
            }
            let orig_rgb_u8 = strassen_media::resize::resize_cover_crop_rgb8(
                &orig_rgb_src,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
                strassen_media::resize::RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| ModelError::InvalidInput(format!("SDXL inpaint orig RGB resize failed: {e}")))?;
            if inpaint_orig_rgb_and_masks.is_none() {
                inpaint_orig_rgb_and_masks = Some((orig_rgb_u8, masks));
            }
            entries.push((ctrl.mode, chw, ctrl.strength));
        } else {
            let (cw, ch, rgb) = decode_staged_media_rgb(&ctrl.image, &field)?;
            let chw = preprocess_control_rgb_u8(
                &rgb,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            entries.push((ctrl.mode, chw, ctrl.strength));
        }
    }
    Ok(PreparedSdxlControlInputs {
        entries,
        inpaint_orig_rgb_and_masks,
    })
}

fn build_persistent_controlnet_conditions(
    ctx: &StepCtx,
    entries: &[(ControlNetUnionMode, Vec<f32>, f32)],
    width: u32,
    height: u32,
) -> Result<Vec<ControlNetCondition>> {
    let mut out = Vec::with_capacity(entries.len());
    for (mode, chw, strength) in entries {
        let mut t = ctx.alloc_persistent([1, 3, height as usize, width as usize], DType::Bf16)?;
        ctx.upload_f32_as_bf16_into(&mut t, chw)?;
        out.push(ControlNetCondition::new(
            *mode,
            t.with_layout(Layout::Nchw),
            *strength,
        ));
    }
    Ok(out)
}

fn build_controlnet_sample(
    ctx: &StepCtx,
    latent_x: &Tensor,
    batch: usize,
    sigma: f64,
) -> Result<Tensor> {
    let scale = scale_model_input_factor(sigma);
    let mut scaled = ctx.alloc_like(latent_x)?;
    nn::copy_into(ctx, latent_x, &mut scaled)?;
    if (scale - 1.0).abs() > 1e-7 {
        nn::scale_in_place(ctx, &mut scaled, scale)?;
    }
    let out = if batch == 2 {
        Tensor::cat(ctx, &[&scaled, &scaled], 0)?
    } else {
        scaled
    };
    Ok(out.with_layout(Layout::Nchw))
}

fn maybe_yield_sdxl_step(
    run_ctx: &RunCtx<'_>,
    engine: &Engine,
    unet: &mut SdxlUnet,
    loras: &LoraSet,
    step_idx: usize,
    allow_plan_activate: bool,
) -> Result<()> {
    let Some(gate) = run_ctx.yield_gate() else {
        return Ok(());
    };
    let mut state = (engine, unet);
    let cancel = run_ctx.cancellation();
    gate.maybe_yield_at_step_boundary_with(
        step_idx,
        Some(cancel.as_ref()),
        &mut state,
        |(eng, u)| {
            eng.sync_compute()?;
            u.stages.deactivate_plan();
            Ok(eng.reclaim_own_vmm_weights() as u64)
        },
        |(_eng, u)| u.stages.resume_plan(loras, allow_plan_activate),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_sdxl_denoise_loop(
    run_ctx: &mut RunCtx<'_>,
    engine: &Engine,
    unet: &mut SdxlUnet,
    step_ctx: &mut StepCtx,
    state: &mut SdxlStepState,
    graph: &mut StepGraph,
    active_loras: &LoraSet,
    num_images: u32,
    seed: u64,
    steps: usize,
    guidance_scale: f32,
    strength: f64,
    effective_scheduler: SdxlSchedulerKind,
    hidiffusion_applied: bool,
    prediction_type: PredictionType,
    img2img_clean_latent: Option<&[f32]>,
    ip_steering: Option<&IpAdapterSteering<'_>>,
    mut controlnet: Option<(&mut ControlNetUnionModel, &[ControlNetCondition])>,
    inpaint: Option<&PreparedSdxlInpaint>,
    h0: usize,
    w0: usize,
    peak_vram_bytes: &mut u64,
) -> Result<SdxlDenoiseBatch> {
    let _plan_guard = step_ctx.engine().denoise_plan_guard();
    let _yield_guard = run_ctx.yield_gate().map(|g| g.enter_loop());
    engine.set_planned_denoise_steps(Some(steps.max(1)));
    let num_images = num_images.max(1);
    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
    let mut global_step = 0usize;
    let has_conditioning = ip_steering.is_some() || controlnet.is_some();
    let use_graphs = engine.is_cuda() && !has_conditioning && !hidiffusion_applied;
    run_ctx.set_stage("denoising");

    for img_idx in 0..num_images {
        if run_ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let img_seed = seed.wrapping_add(u64::from(img_idx));
        let noise_f32 = deterministic_gaussian_f32(img_seed, 4 * h0 * w0);

        match effective_scheduler {
            SdxlSchedulerKind::Ddim => {
                let mut sched = DdimScheduler::new(DdimSchedulerConfig {
                    prediction_type,
                    ..DdimSchedulerConfig::sdxl_ddim()
                });
                sched.set_timesteps(steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sched.img2img_start_step(strength);
                    (sched.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32.clone(), 0usize)
                };
                let n_steps = sched.timesteps().len();
                let eta = if hidiffusion_applied { 1.0 } else { 0.0 };
                let total_steps =
                    n_steps.saturating_sub(start_step) * (num_images as usize);

                if !sched.config().clip_sample && inpaint.is_none() {
                    let mut latent_gpu_f32 = step_ctx
                        .from_host_f32(&latent_f32, [1, 4, h0, w0])?
                        .with_layout(Layout::Nchw);

                    for step_idx in start_step..n_steps {
                        if run_ctx.is_cancelled() {
                            return Err(ModelError::Cancelled);
                        }
                        maybe_yield_sdxl_step(
                            run_ctx,
                            engine,
                            unet,
                            active_loras,
                            step_idx,
                            !use_graphs || step_idx > start_step,
                        )?;
                        step_ctx.begin_step();
                        step_ctx.scope(|s| {
                            let x_bf16 = nn::to_dtype(s, &latent_gpu_f32, DType::Bf16)?;
                            nn::copy_into(s, &x_bf16, &mut state.latent_x)
                        })?;
                        let t_val = sched.timesteps()[step_idx] as f64;
                        let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                            config: HiDiffusionConfig::default(),
                            step_idx,
                            total_steps: n_steps,
                            seed: img_seed,
                        });
                        if has_conditioning || hd_step.is_some() {
                            let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                                Some((cn, conds)) if !conds.is_empty() => {
                                    let sample = build_controlnet_sample(
                                        step_ctx,
                                        &state.latent_x,
                                        state.batch,
                                        0.0,
                                    )?;
                                    Some(cn.forward(
                                        step_ctx,
                                        &sample,
                                        t_val,
                                        &state.prompt_embeds,
                                        &state.add_emb_in,
                                        conds,
                                    )?)
                                }
                                _ => None,
                            };
                            unet.predict_cfg_noise_with_hidiffusion(
                                step_ctx,
                                state,
                                None,
                                t_val,
                                0.0,
                                guidance_scale,
                                residuals.as_ref(),
                                ip_steering,
                                hd_step,
                            )?;
                        } else {
                            unet.predict_cfg_noise(
                                step_ctx,
                                state,
                                Some(graph),
                                t_val,
                                0.0,
                                guidance_scale,
                            )?;
                        }

                        if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                            engine.sync_compute()?;
                            let pred_tap = step_ctx.to_host_f32(&state.latent_x)?;
                            run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_tap);
                        }

                        let coeffs = sched.step_coeffs(step_idx, eta);
                        step_ctx.scope(|s| {
                            let pred_f32 = nn::to_dtype(s, &state.latent_x, DType::F32)?;
                            nn::scale_in_place(s, &mut latent_gpu_f32, coeffs.sample_coeff as f32)?;
                            nn::euler_step_in_place(
                                s,
                                &mut latent_gpu_f32,
                                &pred_f32,
                                coeffs.model_coeff as f32,
                            )
                        })?;
                        if coeffs.noise_coeff > 0.0 {
                            let step_seed = img_seed
                                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                .wrapping_add(
                                    (step_idx as u64)
                                        .wrapping_add(1)
                                        .wrapping_mul(0xbf58_476d_1ce4_e5b9),
                                );
                            let vn_f32 = deterministic_gaussian_f32(step_seed, 4 * h0 * w0);
                            let vn_gpu = step_ctx
                                .from_host_f32(&vn_f32, [1, 4, h0, w0])?
                                .with_layout(Layout::Nchw);
                            nn::euler_step_in_place(
                                step_ctx,
                                &mut latent_gpu_f32,
                                &vn_gpu,
                                coeffs.noise_coeff as f32,
                            )?;
                        }

                        if let Some((used, _)) = engine.mem_info() {
                            *peak_vram_bytes = (*peak_vram_bytes).max(used);
                        }
                        global_step += 1;
                        run_ctx.progress_with_sigma(global_step, total_steps.max(1), t_val);
                    }
                    engine.sync_compute()?;
                    let final_latent_f32 = step_ctx.to_host_f32(&latent_gpu_f32)?;
                    if run_ctx.tap_enabled() && img_idx == 0 {
                        run_ctx.tap_f32(
                            "latent.final",
                            None,
                            vec![1, 4, h0, w0],
                            &final_latent_f32,
                        );
                    }
                    denoised_latents.push((img_seed, final_latent_f32));
                } else {
                    for step_idx in start_step..n_steps {
                        if run_ctx.is_cancelled() {
                            return Err(ModelError::Cancelled);
                        }
                        maybe_yield_sdxl_step(
                            run_ctx,
                            engine,
                            unet,
                            active_loras,
                            step_idx,
                            !use_graphs || step_idx > start_step,
                        )?;
                        step_ctx.upload_f32_as_bf16_into(&mut state.latent_x, &latent_f32)?;
                        let t_val = sched.timesteps()[step_idx] as f64;
                        let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                            config: HiDiffusionConfig::default(),
                            step_idx,
                            total_steps: n_steps,
                            seed: img_seed,
                        });
                        if has_conditioning || hd_step.is_some() {
                            step_ctx.begin_step();
                            let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                                Some((cn, conds)) if !conds.is_empty() => {
                                    let sample = build_controlnet_sample(
                                        step_ctx,
                                        &state.latent_x,
                                        state.batch,
                                        0.0,
                                    )?;
                                    Some(cn.forward(
                                        step_ctx,
                                        &sample,
                                        t_val,
                                        &state.prompt_embeds,
                                        &state.add_emb_in,
                                        conds,
                                    )?)
                                }
                                _ => None,
                            };
                            unet.predict_cfg_noise_with_hidiffusion(
                                step_ctx,
                                state,
                                None,
                                t_val,
                                0.0,
                                guidance_scale,
                                residuals.as_ref(),
                                ip_steering,
                                hd_step,
                            )?;
                        } else {
                            unet.predict_cfg_noise(
                                step_ctx,
                                state,
                                Some(graph),
                                t_val,
                                0.0,
                                guidance_scale,
                            )?;
                        }
                        engine.sync_compute()?;
                        let pred_f32 = step_ctx.to_host_f32(&state.latent_x)?;
                        if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                            run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_f32);
                        }
                        let var_noise = if eta > 0.0 {
                            let step_seed = img_seed
                                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                .wrapping_add(
                                    (step_idx as u64)
                                        .wrapping_add(1)
                                        .wrapping_mul(0xbf58_476d_1ce4_e5b9),
                                );
                            Some(deterministic_gaussian_f32(step_seed, 4 * h0 * w0))
                        } else {
                            None
                        };
                        sched.step_in_place(
                            &mut latent_f32,
                            &pred_f32,
                            step_idx,
                            eta,
                            var_noise.as_deref(),
                        );

                        if let Some(inp) = inpaint {
                            if step_idx + 1 < n_steps {
                                let noised = sched.add_noise(
                                    &inp.clean_latent_f32,
                                    &noise_f32,
                                    step_idx + 1,
                                );
                                blend_inpaint_latents_f32(
                                    &mut latent_f32,
                                    &noised,
                                    &inp.masks.latent_mask,
                                    4,
                                    h0,
                                    w0,
                                )
                                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                            } else {
                                blend_inpaint_latents_f32(
                                    &mut latent_f32,
                                    &inp.clean_latent_f32,
                                    &inp.masks.latent_mask,
                                    4,
                                    h0,
                                    w0,
                                )
                                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                            }
                        }

                        if let Some((used, _)) = engine.mem_info() {
                            *peak_vram_bytes = (*peak_vram_bytes).max(used);
                        }
                        global_step += 1;
                        run_ctx.progress_with_sigma(global_step, total_steps.max(1), t_val);
                    }
                    if run_ctx.tap_enabled() && img_idx == 0 {
                        run_ctx.tap_f32("latent.final", None, vec![1, 4, h0, w0], &latent_f32);
                    }
                    denoised_latents.push((img_seed, latent_f32));
                }
            }
            SdxlSchedulerKind::Dpmpp2mKarras => {
                let mut sched = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
                    prediction_type,
                    ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
                });
                sched.set_timesteps(steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sched.img2img_start_step(strength);
                    (sched.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32.clone(), 0usize)
                };
                sched.set_begin_index(start_step);
                let n_steps = sched.timesteps().len();
                let total_steps =
                    n_steps.saturating_sub(start_step) * (num_images as usize);

                for step_idx in start_step..n_steps {
                    if run_ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    maybe_yield_sdxl_step(
                        run_ctx,
                        engine,
                        unet,
                        active_loras,
                        step_idx,
                        !use_graphs || step_idx > start_step,
                    )?;
                    step_ctx.upload_f32_as_bf16_into(&mut state.latent_x, &latent_f32)?;
                    let t_val = sched.timesteps()[step_idx];
                    let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                        config: HiDiffusionConfig::default(),
                        step_idx,
                        total_steps: n_steps,
                        seed: img_seed,
                    });
                    if has_conditioning || hd_step.is_some() {
                        step_ctx.begin_step();
                        let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                            Some((cn, conds)) if !conds.is_empty() => {
                                let sample = build_controlnet_sample(
                                    step_ctx,
                                    &state.latent_x,
                                    state.batch,
                                    0.0,
                                )?;
                                Some(cn.forward(
                                    step_ctx,
                                    &sample,
                                    t_val,
                                    &state.prompt_embeds,
                                    &state.add_emb_in,
                                    conds,
                                )?)
                            }
                            _ => None,
                        };
                        unet.predict_cfg_noise_with_hidiffusion(
                            step_ctx,
                            state,
                            None,
                            t_val,
                            0.0,
                            guidance_scale,
                            residuals.as_ref(),
                            ip_steering,
                            hd_step,
                        )?;
                    } else {
                        unet.predict_cfg_noise(
                            step_ctx,
                            state,
                            Some(graph),
                            t_val,
                            0.0,
                            guidance_scale,
                        )?;
                    }
                    engine.sync_compute()?;
                    let pred_f32 = step_ctx.to_host_f32(&state.latent_x)?;
                    if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                        run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_f32);
                    }
                    sched.step_in_place(&mut latent_f32, &pred_f32, step_idx);

                    if let Some(inp) = inpaint {
                        inpaint_blend_dpmpp_step_f32(
                            &sched,
                            &inp.clean_latent_f32,
                            &noise_f32,
                            &inp.masks.latent_mask,
                            step_idx,
                            4,
                            h0,
                            w0,
                            &mut latent_f32,
                        )
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                    }

                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    run_ctx.progress_with_sigma(global_step, total_steps.max(1), t_val);
                }
                if run_ctx.tap_enabled() && img_idx == 0 {
                    run_ctx.tap_f32("latent.final", None, vec![1, 4, h0, w0], &latent_f32);
                }
                denoised_latents.push((img_seed, latent_f32));
            }
            SdxlSchedulerKind::Euler | SdxlSchedulerKind::EulerKarras => {
                let mut scfg = if effective_scheduler == SdxlSchedulerKind::EulerKarras {
                    SdxlSchedulerConfig::sdxl_karras()
                } else {
                    SdxlSchedulerConfig::sdxl_base()
                };
                scfg.prediction_type = prediction_type;
                let sched = build_sdxl_schedule(&scfg, steps);
                let n_steps = sched.timesteps.len();
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let active = ((n_steps as f64) * strength.clamp(0.0, 1.0))
                        .floor()
                        .clamp(1.0, n_steps as f64) as usize;
                    let s_idx = n_steps - active;
                    let sigma_start = sched.sigmas[s_idx] as f32;
                    let noisy: Vec<f32> = clean
                        .iter()
                        .zip(noise_f32.iter())
                        .map(|(&c, &n)| c + n * sigma_start)
                        .collect();
                    (noisy, s_idx)
                } else {
                    let init_sigma = sched.init_noise_sigma as f32;
                    (noise_f32.iter().map(|&x| x * init_sigma).collect(), 0usize)
                };
                let total_steps =
                    n_steps.saturating_sub(start_step) * (num_images as usize);

                for step_idx in start_step..n_steps {
                    let t_val = sched.timesteps[step_idx];
                    if run_ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    maybe_yield_sdxl_step(
                        run_ctx,
                        engine,
                        unet,
                        active_loras,
                        step_idx,
                        !use_graphs || step_idx > start_step,
                    )?;
                    let input_scale = scale_model_input_factor(sched.sigmas[step_idx]);
                    let scaled_f32: Vec<f32> =
                        latent_f32.iter().map(|&v| v * input_scale).collect();
                    step_ctx.upload_f32_as_bf16_into(&mut state.latent_x, &scaled_f32)?;
                    let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                        config: HiDiffusionConfig::default(),
                        step_idx,
                        total_steps: n_steps,
                        seed: img_seed,
                    });
                    if has_conditioning || hd_step.is_some() {
                        step_ctx.begin_step();
                        let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                            Some((cn, conds)) if !conds.is_empty() => {
                                let sample = build_controlnet_sample(
                                    step_ctx,
                                    &state.latent_x,
                                    state.batch,
                                    0.0,
                                )?;
                                Some(cn.forward(
                                    step_ctx,
                                    &sample,
                                    t_val,
                                    &state.prompt_embeds,
                                    &state.add_emb_in,
                                    conds,
                                )?)
                            }
                            _ => None,
                        };
                        unet.predict_cfg_noise_with_hidiffusion(
                            step_ctx,
                            state,
                            None,
                            t_val,
                            0.0,
                            guidance_scale,
                            residuals.as_ref(),
                            ip_steering,
                            hd_step,
                        )?;
                    } else {
                        unet.predict_cfg_noise(
                            step_ctx,
                            state,
                            Some(graph),
                            t_val,
                            0.0,
                            guidance_scale,
                        )?;
                    }
                    engine.sync_compute()?;
                    let pred_f32 = step_ctx.to_host_f32(&state.latent_x)?;
                    if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                        run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_f32);
                    }
                    euler_discrete_step_f32(
                        &mut latent_f32,
                        &pred_f32,
                        sched.sigmas[step_idx],
                        sched.sigmas[step_idx + 1],
                        scfg.prediction_type,
                    );
                    if let Some(inp) = inpaint {
                        inpaint_blend_euler_step_f32(
                            &inp.clean_latent_f32,
                            &noise_f32,
                            sched.sigmas[step_idx + 1],
                            &inp.masks.latent_mask,
                            4,
                            h0,
                            w0,
                            &mut latent_f32,
                        )
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                    }
                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    run_ctx.progress_with_sigma(
                        global_step,
                        total_steps.max(1),
                        sched.sigmas[step_idx],
                    );
                }
                if run_ctx.tap_enabled() && img_idx == 0 {
                    run_ctx.tap_f32("latent.final", None, vec![1, 4, h0, w0], &latent_f32);
                }
                denoised_latents.push((img_seed, latent_f32));
            }
        }
    }

    Ok(SdxlDenoiseBatch {
        latents: denoised_latents,
    })
}

// ============================================================================
// ModelPlugin Implementation (`SdxlPlugin`)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] for **SDXL** (`_/sdxl`).
#[derive(Debug, Default)]
pub struct SdxlPlugin;

impl SdxlPlugin {
    pub fn new() -> Self {
        Self
    }

    #[allow(clippy::type_complexity)]
    fn resolve_primary_and_vae(
        weights: &WeightSlots,
    ) -> Result<(Arc<Checkpoint>, Arc<Checkpoint>, Vec<Arc<Checkpoint>>)> {
        let primary = weights
            .checkpoint("model")
            .or_else(|| weights.checkpoint("transformer"))
            .or_else(|| weights.checkpoint("unet"))
            .cloned()
            .ok_or_else(|| ModelError::Weights("SDXL missing required `model` checkpoint".into()))?;
        let vae_source = weights
            .checkpoint("vae")
            .cloned()
            .or_else(|| {
                primary
                    .header()
                    .component("vae")
                    .is_some()
                    .then(|| Arc::clone(&primary))
            })
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "SDXL checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                        .into(),
                )
            })?;
        let mut all_checkpoints = vec![Arc::clone(&primary)];
        for ck in weights.all_checkpoints() {
            if !all_checkpoints
                .iter()
                .any(|existing| existing.id().sha256 == ck.id().sha256)
            {
                all_checkpoints.push(ck);
            }
        }
        Ok((primary, vae_source, all_checkpoints))
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedSdxlRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let (primary_checkpoint, vae_source, all_checkpoints) =
            Self::resolve_primary_and_vae(ctx.weights())?;
        let fallback_tokenizer_1 = ctx.weights().resource::<Tokenizer>("tokenizer");
        let fallback_tokenizer_2 = ctx.weights().resource::<Tokenizer>("tokenizer_2");
        let active_loras = Arc::clone(ctx.loras());

        // Sync active LoRAs onto the session if attached.
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<SdxlSession>())
        {
            sess.set_loras(Arc::clone(&active_loras))?;
        }

        // Decode `init_image` once upfront so we can preserve aspect ratio when dimensions are omitted.
        let decoded_init_image: Option<(u32, u32, Vec<u8>)> = match req.init_image.as_ref() {
            Some(media) => Some(decode_staged_media_rgb(media, "image")?),
            None => None,
        };
        let (eff_w, eff_h) = if !req.explicit_dimensions {
            let first_dims: Option<(u32, u32)> =
                if let Some((sw, sh, _)) = decoded_init_image.as_ref() {
                    Some((*sw, *sh))
                } else if let Some(ctrl) = req.controls.iter().find(|c| c.strength > 0.0) {
                    let (cw, ch, _) = decode_staged_media_rgb(&ctrl.image, "control[0].image")?;
                    Some((cw, ch))
                } else {
                    None
                };
            resolve_sdxl_input_dimensions(&req, first_dims).map_err(ModelError::InvalidInput)?
        } else {
            (req.width, req.height)
        };

        let prepared_init: Option<PreparedEditFrame> = match decoded_init_image.as_ref() {
            Some((iw, ih, irgb)) => {
                let effective_frame = req.edit_frame.unwrap_or(EditFrame::IDENTITY);
                Some(
                    prepare_edit_frame(irgb, *iw, *ih, &effective_frame, eff_w, eff_h)
                        .map_err(ModelError::InvalidInput)?,
                )
            }
            None => None,
        };

        let has_active_controls = req.controls.iter().any(|c| c.strength > 0.0);
        let resolved_hd = resolve_sdxl_hidiffusion(
            eff_w,
            eff_h,
            req.steps,
            req.guidance_scale,
            &req.negative_prompt,
            req.upscale,
            has_active_controls,
            req.hidiffusion,
            req.scheduler,
            req.explicit_scheduler,
            req.explicit_steps,
            req.explicit_guidance,
        );
        let eff_steps = resolved_hd.steps;
        let eff_guidance = resolved_hd.guidance_scale;
        let eff_negative_prompt = resolved_hd.negative_prompt;
        let eff_scheduler = resolved_hd.scheduler;
        let hidiffusion_applied = resolved_hd.applied;
        if hidiffusion_applied {
            tracing::info!(
                width = eff_w,
                height = eff_h,
                scheduler = eff_scheduler.as_str(),
                steps = eff_steps,
                guidance_scale = eff_guidance,
                "SDXL HiDiffusion enabled (RAU-Net + MSW-MSA)"
            );
        }

        let h0 = (eff_h / SDXL_LATENT_SCALE) as usize;
        let w0 = (eff_w / SDXL_LATENT_SCALE) as usize;
        let num_images = req.num_images.max(1);
        let mut peak_vram_bytes = 0u64;

        let mut attn_policy = AttentionPolicy::from_table(
            ModelWorkload::ImageDit,
            ctx.profile(),
            ctx.engine().arch(),
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, ctx.engine().arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);

        // Check if we have a warm co-resident session attached (`>= 10 GiB` VRAM).
        let (has_coresident, session_instance_id, session_lora_epoch) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<SdxlSession>())
            .map(|s| (s.coresident.is_some(), s.instance_id, s.lora_epoch))
            .unwrap_or((false, 0, 0));

        let mut emitted_artifacts: Vec<OutputArtifact> = Vec::with_capacity(num_images as usize);

        if has_coresident {
            // Take coresident out temporarily so we can pass `&mut RunCtx` into `run_sdxl_denoise_loop`.
            let mut warm = {
                let sess = ctx
                    .session_mut()
                    .and_then(|s| s.as_any_mut().downcast_mut::<SdxlSession>())
                    .ok_or_else(|| ModelError::Execution("SdxlSession missing".into()))?;
                sess.coresident
                    .take()
                    .ok_or_else(|| ModelError::Execution("SdxlSession coresident missing".into()))?
            };

            let run_result: Result<()> = (|| {
                // Phase 1: Dual-CLIP prompt conditioning with active LoRA scoping.
                ctx.set_stage("text_encoding");
                let mut clip_ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                clip_ctx.set_loras(Arc::clone(&active_loras));
                let conditioning = encode_sdxl_conditioning(
                    &warm.prompt_encoder,
                    &clip_ctx,
                    &req.prompt,
                    &eff_negative_prompt,
                    eff_guidance,
                    eff_w,
                    eff_h,
                    warm.model_cfg.addition_time_embed_dim,
                )?;
                if let Some((used, _)) = warm.engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }
                // Release CLIP scratch immediately after Phase 1 so it never co-resides with
                // Phase 4 UNet or Phase 5 VAE decode buffers.
                drop(clip_ctx);
                if ctx.tap_enabled() {
                    let cross_dim = warm.model_cfg.cross_attention_dim as usize;
                    ctx.tap_f32(
                        "text.hidden",
                        None,
                        vec![conditioning.batch, conditioning.seq_len, cross_dim],
                        &conditioning.prompt_embeds_f32,
                    );
                    let pooled_dim = warm.prompt_encoder.pooled_embed_dim();
                    ctx.tap_f32(
                        "text.pooled",
                        None,
                        vec![conditioning.batch, pooled_dim],
                        &conditioning.pooled_embeds_f32,
                    );
                }

                // Phase 1b: Optional IP-Adapter Plus ViT-H.
                let prepared_ip: Option<PreparedSdxlIpTokens> =
                    if !req.reference_images.is_empty() && req.reference_strength > 0.0 {
                        if let Some(ip_cks) = discover_sdxl_ip_adapter_checkpoints(&all_checkpoints)? {
                            let vis_sha = ip_cks.vision_ck.id().sha256.clone();
                            let res_sha = ip_cks.resampler_ck.id().sha256.clone();
                            let attn_sha = ip_cks.attn_ck.id().sha256.clone();
                            if !warm
                                .ip_encoder
                                .as_ref()
                                .is_some_and(|(vs, rs, _)| *vs == vis_sha && *rs == res_sha)
                            {
                                let enc = load_sdxl_ip_adapter_encoder(&warm.engine, &ip_cks)?;
                                warm.ip_encoder = Some((vis_sha, res_sha, enc));
                            }
                            if !warm
                                .ip_attn
                                .as_ref()
                                .is_some_and(|(as_, _)| *as_ == attn_sha)
                            {
                                let attn =
                                    load_sdxl_ip_adapter_attn(&warm.engine, &warm.model_cfg, &ip_cks)?;
                                warm.ip_attn = Some((attn_sha, attn));
                                warm.step_cache = None;
                            }
                            let (_, _, ip_enc) =
                                warm.ip_encoder.as_mut().expect("ip_encoder loaded above");
                            Some(encode_sdxl_ip_adapter_tokens(
                                &warm.engine,
                                ip_enc,
                                &req.reference_images,
                                conditioning.batch == 2,
                            )?)
                        } else {
                            tracing::warn!(
                                num_references = req.reference_images.len(),
                                "SDXL reference images provided without bound `image_encoder` + `ip_adapter` checkpoints"
                            );
                            None
                        }
                    } else {
                        None
                    };

                // Phase 1c: Optional ControlNet Union + Inpaint preprocessing.
                let prepared_controls: Option<PreparedSdxlControlInputs> = if has_active_controls {
                    if let Some((cn_ck, cn_comp)) =
                        discover_sdxl_controlnet_checkpoint(&all_checkpoints)
                    {
                        let cn_sha = cn_ck.id().sha256.clone();
                        if !warm
                            .controlnet
                            .as_ref()
                            .is_some_and(|(s, _)| *s == cn_sha)
                        {
                            let comp = cn_ck
                                .component(&cn_comp)
                                .map_err(|e| ModelError::Weights(e.to_string()))?;
                            let cn_cfg = ControlNetUnionConfig::from_component(comp)
                                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                            let cn_loader = make_live_weight_loader(
                                Arc::clone(&warm.engine),
                                Arc::clone(&cn_ck),
                                &cn_comp,
                                QuantPolicy::force_bf16(),
                            )?;
                            let cn = ControlNetUnionModel::load(cn_cfg, &cn_loader)?;
                            warm.controlnet = Some((cn_sha, cn));
                        }
                        Some(prepare_sdxl_control_inputs(&req.controls, eff_w, eff_h)?)
                    } else {
                        tracing::warn!(
                            "SDXL `control` inputs provided without a bound ControlNet Union checkpoint"
                        );
                        None
                    }
                } else {
                    None
                };

                // Phase 2: Optional img2img / ControlNet Inpaint / Outpaint VAE encode.
                let mut encode_clean_rgb = |rgb: &[u8], w: u32, h: u32| -> Result<Vec<f32>> {
                    if warm.vae_encoder.is_none() {
                        let vae_enc_loader = make_live_weight_loader(
                            Arc::clone(&warm.engine),
                            Arc::clone(&vae_source),
                            "vae",
                            QuantPolicy::force_bf16(),
                        )?;
                        warm.vae_encoder =
                            Some(VaeEncoder::load(warm.vae_cfg.clone(), &vae_enc_loader)?);
                    }
                    let vae_enc = warm
                        .vae_encoder
                        .as_ref()
                        .expect("SDXL VaeEncoder initialized above");
                    let enc_ctx =
                        StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                    let resized = center_crop_and_resize_rgb8(rgb, w, h, eff_w, eff_h)?;
                    let in_c = vae_enc.config.in_channels as usize;
                    let rgba = rgb8_to_rgba8(&resized);
                    let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, eff_w, eff_h)
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                    let img_t = upload_nchw_for_vae(
                        &enc_ctx,
                        &nchw,
                        [1, in_c, eff_h as usize, eff_w as usize],
                    )?;
                    let clean = vae_enc.encode_nchw(&enc_ctx, &img_t, true)?;
                    let enc_hw = (eff_w, eff_h);
                    if warm.vae_encoder_primed_hw != Some(enc_hw) {
                        warm.vae_encoder_primed_hw = Some(enc_hw);
                        if !warm.engine.has_cudnn_scratch_generation()
                            && let Some(ref mut sc) = warm.step_cache
                        {
                            sc.graph.invalidate_all();
                        }
                    }
                    let clean_f32 = enc_ctx.to_host_f32(&clean)?;
                    validate_and_log_encoded_latent(&clean_f32, eff_w, eff_h)?;
                    Ok(clean_f32)
                };

                let img2img_clean_latent: Option<Vec<f32>> =
                    if let Some(pinit) = prepared_init.as_ref() {
                        Some(encode_clean_rgb(&pinit.rgb, pinit.width, pinit.height)?)
                    } else {
                        None
                    };

                let prepared_inpaint: Option<PreparedSdxlInpaint> = if let Some((orig_rgb, masks)) =
                    prepared_controls
                        .as_ref()
                        .and_then(|pc| pc.inpaint_orig_rgb_and_masks.clone())
                {
                    let clean_latent_f32 = match img2img_clean_latent.as_ref() {
                        Some(c) => c.clone(),
                        None => encode_clean_rgb(&orig_rgb, eff_w, eff_h)?,
                    };
                    Some(PreparedSdxlInpaint {
                        orig_rgb_u8: orig_rgb,
                        masks,
                        clean_latent_f32,
                    })
                } else if let Some(pinit) = prepared_init.as_ref()
                    && let Some(mask_gray) = pinit.mask_gray.as_deref()
                    && let Some(clean_latent_f32) = img2img_clean_latent.as_ref()
                {
                    let masks =
                        build_sdxl_outpaint_inpaint_masks(mask_gray, pinit.width, pinit.height)?;
                    Some(PreparedSdxlInpaint {
                        orig_rgb_u8: pinit.rgb.clone(),
                        masks,
                        clean_latent_f32: clean_latent_f32.clone(),
                    })
                } else {
                    None
                };

                // Phase 3: Reuse resident UNet step state + StepGraph keyed by deterministic `GraphKey`.
                let graph_key = build_sdxl_graph_key(
                    0,
                    session_instance_id,
                    conditioning.batch,
                    h0,
                    w0,
                    conditioning.seq_len,
                    session_lora_epoch,
                    attn_policy_hash,
                );
                let reuse_step = warm
                    .step_cache
                    .as_ref()
                    .is_some_and(|sc| sc.graph_key == graph_key);
                if !reuse_step {
                    warm.step_cache = None;
                    let mut step_ctx =
                        StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                    step_ctx.set_loras(Arc::clone(&active_loras));
                    let state = SdxlStepState::allocate(
                        &step_ctx,
                        &warm.model_cfg,
                        conditioning.batch,
                        h0,
                        w0,
                        conditioning.seq_len,
                    )?;
                    warm.step_cache = Some(SdxlStepCache {
                        graph_key,
                        ctx: step_ctx,
                        state,
                        graph: StepGraph::new(warm.engine.is_cuda()),
                    });
                }
                let step_cache = warm
                    .step_cache
                    .as_mut()
                    .expect("SDXL step_cache initialized above");
                step_cache.ctx.replace_quant_policy(ctx.quant_policy().clone());
                step_cache.ctx.replace_attn_policy(attn_policy.clone());
                step_cache.ctx.set_cancel(Arc::clone(ctx.cancellation()));
                step_cache.ctx.set_loras(Arc::clone(&active_loras));
                step_cache.ctx.upload_f32_as_bf16_into(
                    &mut step_cache.state.prompt_embeds,
                    &conditioning.prompt_embeds_f32,
                )?;
                step_cache.ctx.upload_bf16_into(
                    &mut step_cache.state.add_emb_in,
                    &conditioning.add_emb_in_bf16,
                )?;

                let ip_tokens_persistent: Option<Tensor> = match prepared_ip.as_ref() {
                    Some(tok) => {
                        let mut t = step_cache.ctx.alloc_persistent(
                            [tok.batch, tok.tokens_per_batch, tok.cross_dim],
                            DType::Bf16,
                        )?;
                        step_cache
                            .ctx
                            .upload_f32_as_bf16_into(&mut t, &tok.tokens_f32)?;
                        Some(t)
                    }
                    None => None,
                };
                let ip_steering: Option<IpAdapterSteering<'_>> =
                    match (ip_tokens_persistent.as_ref(), warm.ip_attn.as_ref()) {
                        (Some(tokens), Some((_, attn))) => Some(IpAdapterSteering::new(
                            attn,
                            tokens,
                            IpAdapterScale::uniform(req.reference_strength),
                        )),
                        _ => None,
                    };
                let ctrl_conditions: Vec<ControlNetCondition> = match prepared_controls.as_ref() {
                    Some(pc) => build_persistent_controlnet_conditions(
                        &step_cache.ctx,
                        &pc.entries,
                        eff_w,
                        eff_h,
                    )?,
                    None => Vec::new(),
                };
                let cn_arg = match (warm.controlnet.as_mut(), !ctrl_conditions.is_empty()) {
                    (Some((_, cn)), true) => Some((cn, ctrl_conditions.as_slice())),
                    _ => None,
                };

                let SdxlDenoiseBatch {
                    latents: denoised_latents,
                } = run_sdxl_denoise_loop(
                    ctx,
                    &warm.engine,
                    &mut warm.unet,
                    &mut step_cache.ctx,
                    &mut step_cache.state,
                    &mut step_cache.graph,
                    &active_loras,
                    num_images,
                    req.seed,
                    eff_steps,
                    eff_guidance,
                    req.strength,
                    eff_scheduler,
                    hidiffusion_applied,
                    warm.prediction_type,
                    img2img_clean_latent.as_deref(),
                    ip_steering.as_ref(),
                    cn_arg,
                    prepared_inpaint.as_ref(),
                    h0,
                    w0,
                    &mut peak_vram_bytes,
                )?;

                // Phase 5: Tiled VAE decode on resident `VaeDecoder`.
                // Use a local `StepCtx` that drops right after Phase 5 (never cached on
                // `SdxlCoresident`) so 100% of VAE scratch VRAM is released before the next
                // warm invoke's Phase 1 `clip_ctx`.
                ctx.set_stage("decoding");
                let dec_ctx = StepCtx::with_engine(
                    Arc::clone(&warm.engine),
                    64 * 1024 * 1024,
                )?;
                let tile_cfg = select_sdxl_vae_tile_config(
                    eff_w,
                    eff_h,
                    warm.engine.vram_budget_bytes(),
                );
                let inpaint_comp = prepared_inpaint
                    .as_ref()
                    .map(|inp| (inp.orig_rgb_u8.as_slice(), inp.masks.pixel_mask.as_slice()));
                for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
                    if ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    dec_ctx.begin_step();
                    let (bytes, rgba_u8) = decode_sdxl_latent_tiled_to_bytes_with_inpaint(
                        &warm.vae_decoder,
                        &dec_ctx,
                        &latent_f32,
                        eff_w,
                        eff_h,
                        tile_cfg,
                        inpaint_comp,
                        req.output_format,
                    )?;
                    if ctx.tap_enabled() && img_idx == 0 {
                        let rgb_f32: Vec<f32> = rgba_u8
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .flat_map(|p| [p[0], p[1], p[2]])
                            .map(|v| f32::from(v) / 255.0)
                            .collect();
                        ctx.tap_f32(
                            "image",
                            None,
                            vec![eff_h as usize, eff_w as usize, 3],
                            &rgb_f32,
                        );
                    }
                    if !warm.vae_decoder_primed {
                        warm.vae_decoder_primed = true;
                        if !warm.engine.has_cudnn_scratch_generation()
                            && let Some(ref mut sc) = warm.step_cache
                        {
                            sc.graph.invalidate_all();
                        }
                    }
                    if let Some((used, _)) = warm.engine.mem_info() {
                        peak_vram_bytes = peak_vram_bytes.max(used);
                    }
                    ctx.progress(img_idx + 1, num_images as usize);
                    let artifact = ctx.emit_image(
                        bytes,
                        req.output_format,
                        eff_w,
                        eff_h,
                        Some(img_seed),
                        Some(req.prompt.clone()),
                    )?;
                    emitted_artifacts.push(OutputArtifact::Image(artifact));
                }
                drop(dec_ctx);
                Ok(())
            })();

            // Always restore coresident state back to the warm session.
            if let Some(sess) = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<SdxlSession>())
            {
                sess.coresident = Some(warm);
            }
            run_result?;
        } else {
            // Constrained-VRAM phased execution (< 10 GiB): drop each phase + release own buffers
            // before loading the next stage (zero forbidden cross-engine reclaim calls!).
            let engine = Arc::clone(ctx.engine());
            let model_cfg = SdxlConfig::from_component(
                primary_checkpoint
                    .component("unet")
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let prediction_type =
                detect_sdxl_prediction_type(&primary_checkpoint, &all_checkpoints);

            // Phase 1: Dual-CLIP text encoding.
            ctx.set_stage("text_encoding");
            let prompt_encoder = try_load_sdxl_prompt_encoder(
                Arc::clone(&engine),
                &all_checkpoints,
                fallback_tokenizer_1,
                fallback_tokenizer_2,
            )?
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
                )
            })?;
            let mut clip_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            clip_ctx.set_loras(Arc::clone(&active_loras));
            let conditioning = encode_sdxl_conditioning(
                &prompt_encoder,
                &clip_ctx,
                &req.prompt,
                &eff_negative_prompt,
                eff_guidance,
                eff_w,
                eff_h,
                model_cfg.addition_time_embed_dim,
            )?;
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if ctx.tap_enabled() {
                let cross_dim = model_cfg.cross_attention_dim as usize;
                ctx.tap_f32(
                    "text.hidden",
                    None,
                    vec![conditioning.batch, conditioning.seq_len, cross_dim],
                    &conditioning.prompt_embeds_f32,
                );
                let pooled_dim = prompt_encoder.pooled_embed_dim();
                ctx.tap_f32(
                    "text.pooled",
                    None,
                    vec![conditioning.batch, pooled_dim],
                    &conditioning.pooled_embeds_f32,
                );
            }
            drop(clip_ctx);
            drop(prompt_encoder);
            engine.release_ephemeral_buffers();
            let _ = engine.reclaim_own_vmm_weights();

            // Phase 1b: Optional IP-Adapter Plus ViT-H.
            let (prepared_ip, ip_cks_opt) =
                if !req.reference_images.is_empty() && req.reference_strength > 0.0 {
                    if let Some(ip_cks) = discover_sdxl_ip_adapter_checkpoints(&all_checkpoints)? {
                        let mut ip_enc = load_sdxl_ip_adapter_encoder(&engine, &ip_cks)?;
                        let toks = encode_sdxl_ip_adapter_tokens(
                            &engine,
                            &mut ip_enc,
                            &req.reference_images,
                            conditioning.batch == 2,
                        )?;
                        drop(ip_enc);
                        engine.release_ephemeral_buffers();
                        let _ = engine.reclaim_own_vmm_weights();
                        (Some(toks), Some(ip_cks))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };

            // Phase 1c: Optional ControlNet Union + Inpaint preprocessing.
            let cn_ckpt_opt = if has_active_controls {
                discover_sdxl_controlnet_checkpoint(&all_checkpoints)
            } else {
                None
            };
            let prepared_controls = if cn_ckpt_opt.is_some() {
                Some(prepare_sdxl_control_inputs(&req.controls, eff_w, eff_h)?)
            } else {
                None
            };

            // Phase 2: Optional img2img / inpaint VAE encode.
            let need_vae_enc = req.init_image.is_some()
                || prepared_controls
                    .as_ref()
                    .is_some_and(|pc| pc.inpaint_orig_rgb_and_masks.is_some());
            let (img2img_clean_latent, prepared_inpaint) = if need_vae_enc {
                let vae_cfg = VaeConfig::from_component(
                    vae_source
                        .component("vae")
                        .map_err(|e| ModelError::Weights(e.to_string()))?,
                )
                .unwrap_or_else(|_| VaeConfig::sdxl());
                let vae_loader = make_live_weight_loader(
                    Arc::clone(&engine),
                    Arc::clone(&vae_source),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                let vae_enc = VaeEncoder::load(vae_cfg, &vae_loader)?;
                let enc_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                let encode_one = |rgb: &[u8], w: u32, h: u32| -> Result<Vec<f32>> {
                    let resized = center_crop_and_resize_rgb8(rgb, w, h, eff_w, eff_h)?;
                    let in_c = vae_enc.config.in_channels as usize;
                    let rgba = rgb8_to_rgba8(&resized);
                    let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, eff_w, eff_h)
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                    let img_t = upload_nchw_for_vae(
                        &enc_ctx,
                        &nchw,
                        [1, in_c, eff_h as usize, eff_w as usize],
                    )?;
                    let clean = vae_enc.encode_nchw(&enc_ctx, &img_t, true)?;
                    let clean_f32 = enc_ctx.to_host_f32(&clean)?;
                    validate_and_log_encoded_latent(&clean_f32, eff_w, eff_h)?;
                    Ok(clean_f32)
                };
                let img2img_lat = if let Some(pinit) = prepared_init.as_ref() {
                    Some(encode_one(&pinit.rgb, pinit.width, pinit.height)?)
                } else {
                    None
                };
                let inp = if let Some((orig_rgb, masks)) = prepared_controls
                    .as_ref()
                    .and_then(|pc| pc.inpaint_orig_rgb_and_masks.clone())
                {
                    let clean_lat = match img2img_lat.as_ref() {
                        Some(c) => c.clone(),
                        None => encode_one(&orig_rgb, eff_w, eff_h)?,
                    };
                    Some(PreparedSdxlInpaint {
                        orig_rgb_u8: orig_rgb,
                        masks,
                        clean_latent_f32: clean_lat,
                    })
                } else if let Some(pinit) = prepared_init.as_ref()
                    && let Some(mask_gray) = pinit.mask_gray.as_deref()
                    && let Some(clean_lat) = img2img_lat.as_ref()
                {
                    let masks =
                        build_sdxl_outpaint_inpaint_masks(mask_gray, pinit.width, pinit.height)?;
                    Some(PreparedSdxlInpaint {
                        orig_rgb_u8: pinit.rgb.clone(),
                        masks,
                        clean_latent_f32: clean_lat.clone(),
                    })
                } else {
                    None
                };
                drop(enc_ctx);
                drop(vae_enc);
                engine.release_ephemeral_buffers();
                let _ = engine.reclaim_own_vmm_weights();
                (img2img_lat, inp)
            } else {
                (None, None)
            };

            // Phase 3: Load SDXL UNet using DryRunTape-derived activation budget (zero hand-rolled formulas).
            let tape = build_sdxl_dry_run_tape(
                &model_cfg,
                eff_w,
                eff_h,
                conditioning.batch,
                hidiffusion_applied,
                cn_ckpt_opt.is_some(),
                ip_cks_opt.is_some(),
            );
            let act_reserve =
                DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1).max_rank_peak_bytes();
            let unet_loader = make_live_weight_loader(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                "unet",
                sdxl_unet_default_quant_policy(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), act_reserve);
            let mut unet = SdxlUnet::load(model_cfg.clone(), &unet_loader)?;
            let ip_attn_local = match ip_cks_opt.as_ref() {
                Some(ip_cks) => Some(load_sdxl_ip_adapter_attn(&engine, &model_cfg, ip_cks)?),
                None => None,
            };
            let mut cn_local = match cn_ckpt_opt {
                Some((cn_ck, cn_comp)) => {
                    let comp = cn_ck
                        .component(&cn_comp)
                        .map_err(|e| ModelError::Weights(e.to_string()))?;
                    let cn_cfg = ControlNetUnionConfig::from_component(comp)
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                    let cn_loader = make_live_weight_loader(
                        Arc::clone(&engine),
                        cn_ck,
                        &cn_comp,
                        QuantPolicy::force_bf16(),
                    )?;
                    Some(ControlNetUnionModel::load(cn_cfg, &cn_loader)?)
                }
                None => None,
            };
            let mut step_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            step_ctx.set_loras(Arc::clone(&active_loras));
            let mut state = SdxlStepState::allocate(
                &step_ctx,
                &model_cfg,
                conditioning.batch,
                h0,
                w0,
                conditioning.seq_len,
            )?;
            step_ctx.upload_f32_as_bf16_into(
                &mut state.prompt_embeds,
                &conditioning.prompt_embeds_f32,
            )?;
            step_ctx.upload_bf16_into(&mut state.add_emb_in, &conditioning.add_emb_in_bf16)?;
            let ip_tokens_persistent: Option<Tensor> = match prepared_ip.as_ref() {
                Some(tok) => {
                    let mut t = step_ctx.alloc_persistent(
                        [tok.batch, tok.tokens_per_batch, tok.cross_dim],
                        DType::Bf16,
                    )?;
                    step_ctx.upload_f32_as_bf16_into(&mut t, &tok.tokens_f32)?;
                    Some(t)
                }
                None => None,
            };
            let ip_steering: Option<IpAdapterSteering<'_>> =
                match (ip_tokens_persistent.as_ref(), ip_attn_local.as_ref()) {
                    (Some(tokens), Some(attn)) => Some(IpAdapterSteering::new(
                        attn,
                        tokens,
                        IpAdapterScale::uniform(req.reference_strength),
                    )),
                    _ => None,
                };
            let ctrl_conditions: Vec<ControlNetCondition> = match prepared_controls.as_ref() {
                Some(pc) => build_persistent_controlnet_conditions(
                    &step_ctx,
                    &pc.entries,
                    eff_w,
                    eff_h,
                )?,
                None => Vec::new(),
            };
            let cn_arg = match (cn_local.as_mut(), !ctrl_conditions.is_empty()) {
                (Some(cn), true) => Some((cn, ctrl_conditions.as_slice())),
                _ => None,
            };
            let mut graph = StepGraph::new(engine.is_cuda());

            let SdxlDenoiseBatch {
                latents: denoised_latents,
            } = run_sdxl_denoise_loop(
                ctx,
                &engine,
                &mut unet,
                &mut step_ctx,
                &mut state,
                &mut graph,
                &active_loras,
                num_images,
                req.seed,
                eff_steps,
                eff_guidance,
                req.strength,
                eff_scheduler,
                hidiffusion_applied,
                prediction_type,
                img2img_clean_latent.as_deref(),
                ip_steering.as_ref(),
                cn_arg,
                prepared_inpaint.as_ref(),
                h0,
                w0,
                &mut peak_vram_bytes,
            )?;

            // Phase 4: Release UNet/IP-Adapter/ControlNet weights BEFORE tiled VAE decode.
            drop(graph);
            drop(ctrl_conditions);
            drop(ip_tokens_persistent);
            drop(cn_local);
            drop(ip_attn_local);
            drop(state);
            drop(step_ctx);
            drop(unet);
            engine.release_ephemeral_buffers();
            let _ = engine.reclaim_own_vmm_weights();

            // Phase 5: Tiled VAE decode.
            ctx.set_stage("decoding");
            let vae_cfg = VaeConfig::from_component(
                vae_source
                    .component("vae")
                    .map_err(|e| ModelError::Weights(e.to_string()))?,
            )
            .unwrap_or_else(|_| VaeConfig::sdxl());
            let vae_loader = make_live_weight_loader(
                Arc::clone(&engine),
                vae_source,
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae_decoder = VaeDecoder::load(vae_cfg, &vae_loader)?;
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            let tile_cfg = select_sdxl_vae_tile_config(eff_w, eff_h, engine.vram_budget_bytes());
            let inpaint_comp = prepared_inpaint
                .as_ref()
                .map(|inp| (inp.orig_rgb_u8.as_slice(), inp.masks.pixel_mask.as_slice()));

            for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                dec_ctx.begin_step();
                let (bytes, rgba_u8) = decode_sdxl_latent_tiled_to_bytes_with_inpaint(
                    &vae_decoder,
                    &dec_ctx,
                    &latent_f32,
                    eff_w,
                    eff_h,
                    tile_cfg,
                    inpaint_comp,
                    req.output_format,
                )?;
                if ctx.tap_enabled() && img_idx == 0 {
                    let rgb_f32: Vec<f32> = rgba_u8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|p| [p[0], p[1], p[2]])
                        .map(|v| f32::from(v) / 255.0)
                        .collect();
                    ctx.tap_f32(
                        "image",
                        None,
                        vec![eff_h as usize, eff_w as usize, 3],
                        &rgb_f32,
                    );
                }
                if let Some((used, _)) = engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }
                ctx.progress(img_idx + 1, num_images as usize);
                let artifact = ctx.emit_image(
                    bytes,
                    req.output_format,
                    eff_w,
                    eff_h,
                    Some(img_seed),
                    Some(req.prompt.clone()),
                )?;
                emitted_artifacts.push(OutputArtifact::Image(artifact));
            }
        }

        // Collect content-addressed reference provenance records.
        let mut bound_refs = Vec::new();
        for (idx, media) in req.reference_images.iter().enumerate() {
            if let Some(resolved) = media.resolved() {
                let digest = resolved.sha256.clone().unwrap_or_else(|| {
                    resolved
                        .path()
                        .and_then(|p| std::fs::read(p).ok())
                        .map(|b| format!("sha256:{}", tensorfs::sha256::hex_digest(&b)))
                        .unwrap_or_else(|| media.id().to_owned())
                });
                let role = if idx == 0 && req.has_edit_target {
                    "edit"
                } else {
                    "reference"
                };
                bound_refs.push(BoundReferenceRecord {
                    digest,
                    role: role.to_owned(),
                });
            }
        }

        {
            let meta = ctx.run_meta_mut();
            meta.prompt = req.prompt;
            meta.width = eff_w;
            meta.height = eff_h;
            meta.steps = eff_steps;
            meta.guidance_scale = eff_guidance;
            meta.seed = req.seed;
            meta.format = req.output_format;
            meta.references = bound_refs;
            meta.peak_vram_bytes = peak_vram_bytes;
            meta.adjustments = req.adjustments;
        }

        if emitted_artifacts.len() == 1
            && let OutputArtifact::Image(img) = emitted_artifacts.remove(0)
        {
            return Ok(ModelOutput::Image(img));
        }
        Ok(ModelOutput::Multi {
            artifacts: emitted_artifacts,
        })
    }
}

impl ModelPlugin for SdxlPlugin {
    type Inputs = SdxlGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &SDXL_SPEC
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(SdxlGenerateInputs::FIELDS),
            "image" => Some(SdxlImageInputs::FIELDS),
            "upscale" => Some(SdxlUpscaleInputs::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let instance_id = NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let vram_budget = weights
            .resource::<u64>("vram_budget_bytes")
            .map(|b| *b)
            .unwrap_or_else(|| engine.vram_budget_bytes());

        // Constrained VRAM (< 10 GiB on CUDA/Metal): keep coresident = None so stages load one at a time.
        if (engine.is_cuda() || engine.is_metal()) && vram_budget < SDXL_CORESIDENT_MIN_VRAM {
            return Ok(Box::new(SdxlSession {
                instance_id,
                engine,
                coresident: None,
                loras: LoraSet::empty_arc(),
                lora_epoch: 0,
            }));
        }

        let (primary_checkpoint, vae_source, all_checkpoints) =
            Self::resolve_primary_and_vae(weights)?;
        let fallback_tokenizer_1 = weights.resource::<Tokenizer>("tokenizer");
        let fallback_tokenizer_2 = weights.resource::<Tokenizer>("tokenizer_2");

        let model_cfg = SdxlConfig::from_component(
            primary_checkpoint
                .component("unet")
                .map_err(|e| ModelError::Weights(e.to_string()))?,
        )
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let vae_cfg = VaeConfig::from_component(
            vae_source
                .component("vae")
                .map_err(|e| ModelError::Weights(e.to_string()))?,
        )
        .unwrap_or_else(|_| VaeConfig::sdxl());
        let prediction_type = detect_sdxl_prediction_type(&primary_checkpoint, &all_checkpoints);
        if prediction_type == PredictionType::VPrediction {
            tracing::info!(
                ?prediction_type,
                "SDXL checkpoint scheduler_config.json specifies v_prediction"
            );
        }

        let prompt_encoder = try_load_sdxl_prompt_encoder(
            Arc::clone(&engine),
            &all_checkpoints,
            fallback_tokenizer_1,
            fallback_tokenizer_2,
        )?
        .ok_or_else(|| {
            ModelError::InvalidInput(
                "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
            )
        })?;

        // Budget UNet activations for 4 MP (`2048x2048`, CFG batch 2) using Stage-1 DryRunTape
        // (zero hand-rolled VRAM formulas!).
        let tape = build_sdxl_dry_run_tape(&model_cfg, 2048, 2048, 2, false, false, false);
        let act_reserve =
            DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1).max_rank_peak_bytes();
        let quant_policy = weights
            .resource::<QuantPolicy>("quant_policy")
            .map(|p| (*p).clone())
            .unwrap_or_else(sdxl_unet_default_quant_policy);
        let unet_loader = make_live_weight_loader(
            Arc::clone(&engine),
            Arc::clone(&primary_checkpoint),
            "unet",
            quant_policy,
        )?
        .with_vram_budget(engine.vram_budget_bytes(), act_reserve);
        let unet = SdxlUnet::load(model_cfg.clone(), &unet_loader)?;
        let vae_dec_loader = make_live_weight_loader(
            Arc::clone(&engine),
            Arc::clone(&vae_source),
            "vae",
            QuantPolicy::force_bf16(),
        )?;
        let vae_decoder = VaeDecoder::load(vae_cfg.clone(), &vae_dec_loader)?;
        let _ = engine.prepare_cudnn_conv2d(1, 256, 512, 512, 128, 3, 3, 1, 1, 1, 1);

        Ok(Box::new(SdxlSession {
            instance_id,
            engine: Arc::clone(&engine),
            coresident: Some(Box::new(SdxlCoresident {
                engine,
                model_cfg,
                vae_cfg,
                prediction_type,
                prompt_encoder,
                unet,
                vae_decoder,
                vae_encoder: None,
                ip_encoder: None,
                ip_attn: None,
                controlnet: None,
                vae_decoder_primed: false,
                vae_encoder_primed_hw: None,
                step_cache: None,
            })),
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
        }))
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
        // Rule #2: fail loudly on retired FaceID / FaceLoRA keys BEFORE strict deserialization.
        validate_sdxl_request_options(&payload)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        let preprocessed = preprocess_sdxl_payload(ep, &payload);
        let raw_obj_clone = preprocessed.as_object().cloned();
        let raw_obj = raw_obj_clone.as_ref();

        let normalized = match ep {
            "generate" => {
                let parsed = SdxlGenerateInputs::from_wire_value(preprocessed)?;
                let SdxlGenerateInputsFields {
                    catalog,
                    width,
                    height,
                    num_images,
                    turbo,
                    scheduler,
                    upscale,
                    references,
                    output_format,
                } = parsed.into_fields();
                let GenerateInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    image,
                    strength,
                    control,
                    reference_strength,
                    steps,
                    guidance,
                    negative_prompt,
                    hidiffusion,
                    edit_frame,
                } = catalog.into_fields();
                normalize_sdxl_request(
                    ep,
                    raw_obj,
                    prompt,
                    negative_prompt,
                    aspect_ratio,
                    megapixels,
                    width,
                    height,
                    seed,
                    steps,
                    guidance,
                    turbo,
                    num_images,
                    scheduler,
                    hidiffusion,
                    image,
                    strength,
                    reference_strength,
                    references,
                    control,
                    upscale,
                    edit_frame,
                    output_format,
                    meta,
                )?
            }
            "image" => {
                let parsed = SdxlImageInputs::from_wire_value(preprocessed)?;
                let SdxlImageInputsFields {
                    catalog,
                    width,
                    height,
                    num_images,
                    steps,
                    guidance,
                    turbo,
                    scheduler,
                    hidiffusion,
                    upscale,
                    references,
                    output_format,
                } = parsed.into_fields();
                let ImageInputFields {
                    instructions,
                    image,
                    strength,
                    control,
                    reference_strength,
                    aspect_ratio,
                    megapixels,
                    negative_prompt,
                    seed,
                    edit_frame,
                } = catalog.into_fields();
                let explicit_mp = raw_obj
                    .and_then(|o| o.get("megapixels"))
                    .filter(|v| !v.is_null())
                    .map(|_| megapixels as f64);
                normalize_sdxl_request(
                    ep,
                    raw_obj,
                    instructions,
                    negative_prompt,
                    aspect_ratio,
                    explicit_mp,
                    width,
                    height,
                    seed,
                    steps,
                    guidance,
                    turbo,
                    num_images,
                    scheduler,
                    hidiffusion,
                    image,
                    strength,
                    reference_strength,
                    references,
                    control,
                    upscale,
                    edit_frame,
                    output_format,
                    meta,
                )?
            }
            "upscale" => {
                let parsed = SdxlUpscaleInputs::from_wire_value(preprocessed)?;
                let SdxlUpscaleInputsFields {
                    catalog,
                    prompt,
                    negative_prompt,
                    aspect_ratio,
                    width,
                    height,
                    num_images,
                    steps,
                    guidance,
                    turbo,
                    scheduler,
                    hidiffusion,
                    upscale,
                    reference_strength,
                    references,
                    control,
                    edit_frame,
                    output_format,
                } = parsed.into_fields();
                let UpscaleInputFields {
                    image,
                    megapixels,
                    denoise,
                    seed,
                } = catalog.into_fields();
                normalize_sdxl_request(
                    ep,
                    raw_obj,
                    prompt.unwrap_or_default(),
                    negative_prompt,
                    aspect_ratio,
                    Some(megapixels as f64),
                    width,
                    height,
                    seed,
                    steps,
                    guidance,
                    turbo,
                    num_images,
                    scheduler,
                    hidiffusion,
                    Some(image),
                    denoise,
                    reference_strength.unwrap_or(f64::from(SDXL_DEFAULT_REFERENCE_STRENGTH)),
                    references,
                    control.unwrap_or_default(),
                    upscale,
                    edit_frame,
                    output_format,
                    meta,
                )?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "unsupported sdxl entrypoint {other:?}"
                )));
            }
        };

        let has_active_controls = normalized.controls.iter().any(|c| c.strength > 0.0);
        let resolved_hd = resolve_sdxl_hidiffusion(
            normalized.width,
            normalized.height,
            normalized.steps,
            normalized.guidance_scale,
            &normalized.negative_prompt,
            normalized.upscale,
            has_active_controls,
            normalized.hidiffusion,
            normalized.scheduler,
            normalized.explicit_scheduler,
            normalized.explicit_steps,
            normalized.explicit_guidance,
        );

        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(normalized.width));
        features.insert("height".into(), Value::from(normalized.height));
        features.insert("steps".into(), Value::from(resolved_hd.steps));
        features.insert(
            "guidance_scale".into(),
            Value::from(resolved_hd.guidance_scale),
        );
        features.insert("seed".into(), Value::from(normalized.seed));
        features.insert("num_images".into(), Value::from(normalized.num_images));
        features.insert("turbo".into(), Value::from(normalized.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = normalized.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(normalized.output_format.as_str()),
        );
        features.insert("hidiffusion".into(), Value::from(resolved_hd.applied));
        features.insert(
            "scheduler".into(),
            Value::from(resolved_hd.scheduler.as_str()),
        );
        if normalized.init_image.is_some() {
            features.insert("img2img".into(), Value::from(true));
            features.insert("strength".into(), Value::from(normalized.strength));
        }
        if normalized.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }

        let geometry = DenoiseGeometry::image(normalized.width, normalized.height)
            .with_text_tokens(SDXL_DEFAULT_TEXT_TOKENS);
        let adjustments = normalized.adjustments.clone();

        let turbo = normalized.turbo;
        Ok(PreparedInvocation {
            entrypoint: normalized.entrypoint.clone(),
            request: Box::new(normalized),
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode: None,
            turbo,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedSdxlRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput("mismatched prepared inputs type for sdxl".into())
            })?;
        if let Some(ref mut media) = req.init_image {
            media.resolve("image", MediaKind::Image, staged)?;
        }
        for (idx, media) in req.reference_images.iter_mut().enumerate() {
            media.resolve(&format!("references[{idx}]"), MediaKind::Image, staged)?;
        }
        for (idx, ctrl) in req.controls.iter_mut().enumerate() {
            ctrl.image
                .resolve(&format!("control[{idx}].image"), MediaKind::Image, staged)?;
        }
        Ok(())
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let SdxlGenerateInputsFields {
            catalog,
            width,
            height,
            num_images,
            turbo,
            scheduler,
            upscale,
            references,
            output_format,
        } = inputs.into_fields();
        let GenerateInputFields {
            prompt,
            aspect_ratio,
            megapixels,
            seed,
            image,
            strength,
            control,
            reference_strength,
            steps,
            guidance,
            negative_prompt,
            hidiffusion,
            edit_frame,
        } = catalog.into_fields();
        let mut req = normalize_sdxl_request(
            "generate",
            None,
            prompt,
            negative_prompt,
            aspect_ratio,
            megapixels,
            width,
            height,
            seed,
            steps,
            guidance,
            turbo,
            num_images,
            scheduler,
            hidiffusion,
            image,
            strength,
            reference_strength,
            references,
            control,
            upscale,
            edit_frame,
            output_format,
            &meta,
        )?;
        let staged = ctx.staged_inputs().clone();
        if let Some(ref mut media) = req.init_image {
            media.resolve("image", MediaKind::Image, &staged)?;
        }
        for (idx, media) in req.reference_images.iter_mut().enumerate() {
            media.resolve(&format!("references[{idx}]"), MediaKind::Image, &staged)?;
        }
        for (idx, ctrl) in req.controls.iter_mut().enumerate() {
            ctrl.image
                .resolve(&format!("control[{idx}].image"), MediaKind::Image, &staged)?;
        }
        self.execute_normalized(ctx, req)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = prepared
            .request
            .downcast::<NormalizedSdxlRequest>()
            .map_err(|_| {
                ModelError::InvalidInput("mismatched prepared inputs type for sdxl".into())
            })?;
        self.execute_normalized(ctx, *req)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::ResolvedStagedMedia;
    use serde_json::json;
    use strassen::diffusion::{CfgArgs, cfg_blend_f32_or_bf16};

    use super::*;

    fn test_staged(entries: &[(&str, &str)]) -> StagedInputs {
        let mut staged = StagedInputs::new();
        for (id, path) in entries {
            staged.insert(ResolvedStagedMedia::from_path(
                *id,
                MediaKind::Image,
                PathBuf::from(*path),
            ));
        }
        staged
    }

    fn prepare_sdxl(
        ep: &str,
        payload: &Value,
        staged: Option<&StagedInputs>,
    ) -> Result<NormalizedSdxlRequest> {
        let plugin = SdxlPlugin::new();
        let mut prep = plugin.prepare(ep, payload.clone(), &PrepareMeta::default())?;
        if let Some(st) = staged {
            ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, st)?;
        }
        let boxed = prep
            .request
            .downcast::<NormalizedSdxlRequest>()
            .expect("NormalizedSdxlRequest");
        Ok(*boxed)
    }

    #[test]
    fn sdxl_plugin_spec_parity_dry_run_tape_and_graph_key() {
        let plugin = SdxlPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/sdxl");
        assert_eq!(spec.family, "sdxl");
        let ep_names: Vec<&str> = spec.entrypoints.iter().map(|e| e.name).collect();
        assert!(ep_names.contains(&"generate"));
        assert!(ep_names.contains(&"image"));
        assert!(ep_names.contains(&"upscale"));

        // Verify catalog <-> plugin ModelInputs parity on all 3 entrypoints.
        assert_eq!(SdxlGenerateInputs::ENTRYPOINT, "generate");
        assert_eq!(SdxlImageInputs::ENTRYPOINT, "image");
        assert_eq!(SdxlUpscaleInputs::ENTRYPOINT, "upscale");

        // Verify Stage-1 DryRunTape produces non-zero 2 MiB-page-aligned quote without hand-rolled formulas.
        let cfg = SdxlConfig::base_1_0();
        let tape_1mp = build_sdxl_dry_run_tape(&cfg, 1024, 1024, 2, false, false, false);
        let tape_4mp_hd = build_sdxl_dry_run_tape(&cfg, 2048, 2048, 2, true, true, true);
        let plan_1mp = DevicePrepPlan::prepare(&tape_1mp, &OfflineUnknownResolver, 1);
        let plan_4mp_hd = DevicePrepPlan::prepare(&tape_4mp_hd, &OfflineUnknownResolver, 1);
        assert!(plan_1mp.max_rank_peak_bytes() > 0);
        assert!(plan_4mp_hd.max_rank_peak_bytes() > plan_1mp.max_rank_peak_bytes());
        assert!(plan_4mp_hd.dynamic_bound_peak_bytes > 0);

        // Verify GraphKey distinguishes lora_epoch, resolution, and batch cleanly.
        let k0 = build_sdxl_graph_key(0, 1, 2, 128, 128, 77, 0, 123);
        let k1 = build_sdxl_graph_key(0, 1, 2, 128, 128, 77, 1, 123);
        let k2 = build_sdxl_graph_key(0, 1, 2, 256, 256, 77, 0, 123);
        assert_ne!(k0, k1);
        assert_ne!(k0, k2);
        assert_eq!(k0, build_sdxl_graph_key(0, 1, 2, 128, 128, 77, 0, 123));
    }

    #[test]
    fn sdxl_named_cfg_args_matches_exact_cfg_formula() {
        let engine = Engine::cpu(strassen::SmArch::Sm90);
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let cond = ctx.from_host_f32(&[3.0, -1.0, 2.0, 5.0], [1, 4]).unwrap();
        let uncond = ctx.from_host_f32(&[1.0, 1.0, 0.0, 1.0], [1, 4]).unwrap();
        let out = cfg_blend_f32_or_bf16(
            &ctx,
            CfgArgs {
                cond: &cond,
                uncond: &uncond,
                scale: 7.0,
            },
        )
        .unwrap();
        let got = ctx.to_host_f32(&out).unwrap();
        // uncond + 7.0 * (cond - uncond) = [1+14, 1-14, 0+14, 1+28] = [15, -13, 14, 29]
        assert_eq!(got, vec![15.0, -13.0, 14.0, 29.0]);
    }

    #[test]
    fn sdxl_request_validates_scheduler_and_strength() {
        let req = prepare_sdxl(
            "generate",
            &json!({ "scheduler": "dpmpp_2m_karras", "strength": 0.65 }),
            None,
        )
        .unwrap();
        assert_eq!(req.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert!((req.strength - 0.65).abs() < 1e-6);
        assert!(prepare_sdxl("generate", &json!({ "strength": 1.5 }), None).is_err());
    }

    #[test]
    fn sdxl_load_clip_tokenizer_from_vocab_and_merges_and_json_fallback() {
        let vocab = serde_json::to_vec(&json!({
            "!": 0,
            "a</w>": 1,
            "c": 2,
            "a": 3,
            "t</w>": 4,
            "ca": 5,
            "cat</w>": 6,
            "<|startoftext|>": 49406,
            "<|endoftext|>": 49407
        }))
        .unwrap();
        let merges = b"#version: 0.2\nc a\nca t</w>\n".to_vec();
        let special_1 = serde_json::to_vec(&json!({
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>"
        }))
        .unwrap();
        let special_2 = serde_json::to_vec(&json!({
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": { "content": "!" }
        }))
        .unwrap();

        let mut assets_1: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        assets_1.insert("vocab.json", vocab.clone());
        assets_1.insert("merges.txt", merges.clone());
        assets_1.insert("special_tokens_map.json", special_1);

        let names_1: Vec<&str> = assets_1.keys().copied().collect();
        let tok1 = load_clip_tokenizer_from_assets(&names_1, "tokenizer", |k| {
            assets_1.get(k).cloned()
        })
        .expect("CLIP BPE tokenizer_1 must load from vocab.json + merges.txt");

        let mut assets_2: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        assets_2.insert("tokenizer_2/vocab.json", vocab);
        assets_2.insert("tokenizer_2/merges.txt", merges);
        assets_2.insert("tokenizer_2/special_tokens_map.json", special_2);

        let names_2: Vec<&str> = assets_2.keys().copied().collect();
        let tok2 = load_clip_tokenizer_from_assets(&names_2, "tokenizer_2", |k| {
            assets_2.get(k).cloned()
        })
        .expect("CLIP BPE tokenizer_2 must load from nested vocab.json + merges.txt");

        let pair = SdxlClipTokenizerPair::from_tokenizers(tok1, tok2)
            .with_max_len(8)
            .unwrap();
        let enc = pair.encode("a cat");
        assert_eq!(enc.input_ids_1.len(), 8);
        assert_eq!(enc.input_ids_2.len(), 8);
        assert_eq!(enc.input_ids_1[0], 49406);
        assert_eq!(enc.input_ids_1[1], 1);
        assert_eq!(enc.input_ids_1[2], 6);
        assert_eq!(enc.input_ids_1[3], 49407);
        assert_eq!(enc.input_ids_1[4], 49407);
        assert_eq!(enc.input_ids_2[3], 49407);
        assert_eq!(enc.input_ids_2[4], 0);
        assert_eq!(enc.eos_pos_2, 3);
    }

    #[test]
    fn sdxl_center_crop_and_resize_preserves_aspect_and_rejects_bad_length() {
        let mut landscape = vec![0u8; 8 * 4 * 3];
        for y in 0..4 {
            for x in 0..8 {
                let off = (y * 8 + x) * 3;
                if (2..6).contains(&x) {
                    landscape[off..off + 3].copy_from_slice(&[0, 200, 0]);
                } else {
                    landscape[off..off + 3].copy_from_slice(&[250, 0, 0]);
                }
            }
        }
        let sq = center_crop_and_resize_rgb8(&landscape, 8, 4, 4, 4).unwrap();
        assert_eq!(sq.len(), 4 * 4 * 3);
        for px in sq.as_chunks::<3>().0 {
            assert_eq!(px, &[0, 200, 0]);
        }

        let mut portrait = vec![0u8; 4 * 8 * 3];
        for y in 0..8 {
            for x in 0..4 {
                let off = (y * 4 + x) * 3;
                if (2..6).contains(&y) {
                    portrait[off..off + 3].copy_from_slice(&[0, 220, 0]);
                } else {
                    portrait[off..off + 3].copy_from_slice(&[0, 0, 250]);
                }
            }
        }
        let sq_p = center_crop_and_resize_rgb8(&portrait, 4, 8, 6, 6).unwrap();
        assert_eq!(sq_p.len(), 6 * 6 * 3);
        for px in sq_p.as_chunks::<3>().0 {
            assert_eq!(px, &[0, 220, 0]);
        }
        assert!(center_crop_and_resize_rgb8(&[0u8; 10], 4, 4, 4, 4).is_err());
    }

    #[test]
    fn sdxl_parses_references_controls_denoise_upscale_and_default_strength_09() {
        let staged = test_staged(&[
            ("in0", "/tmp/ref.png"),
            ("in1", "/tmp/depth.png"),
            ("in2", "/tmp/init.png"),
        ]);

        let def = prepare_sdxl("generate", &json!({}), Some(&staged)).unwrap();
        assert!((def.strength - 0.9).abs() < 1e-6);
        assert!((def.reference_strength - 0.4).abs() < 1e-6);
        assert!(!def.upscale);
        assert_eq!(def.output_format, ImageFormat::Webp);

        let png_req =
            prepare_sdxl("generate", &json!({ "output_format": "png" }), Some(&staged)).unwrap();
        assert_eq!(png_req.output_format, ImageFormat::Png);

        let up_def =
            prepare_sdxl("upscale", &json!({"image": {"file": "in2"}}), Some(&staged)).unwrap();
        assert!(up_def.upscale);
        assert!((up_def.strength - 0.2).abs() < 1e-6);
        assert!(up_def.init_image.is_some());
        assert_eq!(up_def.prompt, SDXL_UPSCALE_PROMPT);
        assert_eq!(up_def.negative_prompt, SDXL_UPSCALE_NEGATIVE);

        let up_custom = prepare_sdxl(
            "upscale",
            &json!({"image": {"file": "in2"}, "denoise": 0.35, "prompt": "crisp macro photography", "negative_prompt": "watermark"}),
            Some(&staged),
        )
        .unwrap();
        assert!((up_custom.strength - 0.35).abs() < 1e-6);
        assert_eq!(up_custom.prompt, "crisp macro photography");
        assert_eq!(up_custom.negative_prompt, "watermark");

        let rich = prepare_sdxl(
            "image",
            &json!({
                "instructions": {
                    "text": "painting of <hero>",
                    "references": [
                        {"key": "hero", "type": "image", "file": "in0"}
                    ]
                },
                "reference_strength": 0.65,
                "control": [
                    {"image": {"file": "in1"}, "kind": "depth", "strength": 0.8},
                    {"image": {"file": "in2"}, "kind": "inpaint", "strength": 1.0}
                ]
            }),
            Some(&staged),
        )
        .unwrap();
        assert_eq!(rich.reference_images.len(), 1);
        assert!((rich.reference_strength - 0.65).abs() < 1e-6);
        assert_eq!(rich.controls.len(), 2);
        assert_eq!(rich.controls[0].mode, ControlNetUnionMode::Depth);
        assert!((rich.controls[0].strength - 0.8).abs() < 1e-6);
        assert_eq!(rich.controls[1].mode, ControlNetUnionMode::Inpaint);
    }

    #[test]
    fn sdxl_ip_adapter_discovery_honors_owner_decision_faceid_refusal_and_ignores_default_face_slots()
    {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfsDtype, Header, Location,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        type CompSpec<'a> = (&'a str, &'a str, Vec<(&'a str, Vec<u64>)>);
        let make_ck = |comps: Vec<CompSpec<'_>>| -> Arc<Checkpoint> {
            let max_bytes = comps
                .iter()
                .flat_map(|(_, _, keys)| keys.iter())
                .map(|(_, shape)| shape.iter().product::<u64>() as usize * 2)
                .max()
                .unwrap_or(64)
                .max(64);
            let chunk = store.put_bytes(&vec![0u8; max_bytes]).unwrap();
            let components = comps
                .into_iter()
                .map(|(name, class_name, keys)| Component {
                    name: name.into(),
                    class: ClassRef::new("sdxl", "1", class_name),
                    config: Config::new(),
                    tensors: keys
                        .into_iter()
                        .map(|(k, shape)| {
                            let length = shape.iter().product::<u64>() * 2;
                            TfsTensor {
                                key: k.into(),
                                dtype: TfsDtype::BF16,
                                shape,
                                body: Body::Data(Location {
                                    chunk: 0,
                                    offset: 0,
                                    length,
                                }),
                            }
                        })
                        .collect(),
                    assets: BTreeMap::new(),
                    config_file: None,
                })
                .collect();
            let hdr = Header::new(vec![chunk], None, components, BTreeMap::new()).unwrap();
            let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint(&hdr_ref).unwrap())
        };

        let vision_ck = make_ck(vec![(
            "model",
            "CLIPVisionModelWithProjection",
            vec![
                ("vision_model.embeddings.class_embedding", vec![1280]),
                ("vision_model.embeddings.patch_embedding.weight", vec![1280, 3, 14, 14]),
                ("vision_model.pre_layrnorm.weight", vec![1280]),
                ("vision_model.encoder.layers.31.mlp.fc2.weight", vec![1280, 5120]),
            ],
        )]);
        let ip_plus_ck = make_ck(vec![(
            "model",
            "IPAdapter",
            vec![
                ("image_proj.latents", vec![1, 16, 1280]),
                ("image_proj.proj_in.weight", vec![1280, 1280]),
                ("ip_adapter.1.to_k_ip.weight", vec![640, 2048]),
                ("ip_adapter.1.to_v_ip.weight", vec![640, 2048]),
            ],
        )]);
        let faceid_ck = make_ck(vec![
            (
                "image_proj",
                "IPAdapterFaceIDPlusV2",
                vec![
                    ("proj.0.weight", vec![1280, 512]),
                    ("id_embeds.weight", vec![512, 512]),
                ],
            ),
            (
                "ip_adapter",
                "IPAdapterFaceIDPlusV2",
                vec![("1.to_k_lora.down.weight", vec![16, 2048])],
            ),
        ]);

        let found = discover_sdxl_ip_adapter_checkpoints(&[
            Arc::clone(&vision_ck),
            Arc::clone(&ip_plus_ck),
            Arc::clone(&faceid_ck),
        ])
        .unwrap()
        .expect("IP-Adapter Plus must be selected even when default FaceID companion is present");
        assert_eq!(found.resampler_prefix.as_deref(), Some("image_proj"));
        assert_eq!(found.attn_prefix.as_deref(), Some("ip_adapter"));

        let err = discover_sdxl_ip_adapter_checkpoints(&[
            Arc::clone(&vision_ck),
            Arc::clone(&faceid_ck),
        ])
        .unwrap_err();
        assert!(
            err.to_string().contains("FaceID") && err.to_string().contains("IP-Adapter Plus"),
            "expected explicit FaceID refusal pointing to IP-Adapter Plus, got: {err}"
        );
        assert!(
            !err.to_string().contains("Owner decision") && !err.to_string().contains("2026-"),
            "FaceID refusal must not leak internal metadata, got: {err}"
        );
    }

    #[test]
    fn sdxl_default_dpmpp_scheduler_megapixels_aspect_preservation_and_retired_option_refusal() {
        let default_req = prepare_sdxl("generate", &json!({"prompt": "alpine lake"}), None).unwrap();
        assert_eq!(default_req.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert_eq!(default_req.scheduler.default_steps(), 30);

        let euler_req = prepare_sdxl(
            "generate",
            &json!({"prompt": "alpine lake", "scheduler": "euler"}),
            None,
        )
        .unwrap();
        assert_eq!(euler_req.scheduler, SdxlSchedulerKind::Euler);
        assert_eq!(euler_req.steps, 20);
        assert!(euler_req.explicit_scheduler);

        let ddim_req = prepare_sdxl(
            "generate",
            &json!({"prompt": "alpine lake", "scheduler": "ddim"}),
            None,
        )
        .unwrap();
        assert_eq!(ddim_req.scheduler, SdxlSchedulerKind::Ddim);
        assert_eq!(ddim_req.steps, 30);
        assert!(ddim_req.explicit_scheduler);

        let hi_false = prepare_sdxl(
            "generate",
            &json!({"prompt": "alpine lake", "hidiffusion": false}),
            None,
        )
        .unwrap();
        assert_eq!(hi_false.hidiffusion, Some(false));
        let hi_true = prepare_sdxl(
            "generate",
            &json!({"prompt": "alpine lake", "hidiffusion": true}),
            None,
        )
        .unwrap();
        assert_eq!(hi_true.hidiffusion, Some(true));
        let hi_null = prepare_sdxl(
            "generate",
            &json!({"prompt": "alpine lake", "hidiffusion": null}),
            None,
        )
        .unwrap();
        assert_eq!(hi_null.hidiffusion, None);
        assert!(
            prepare_sdxl(
                "generate",
                &json!({"prompt": "alpine lake", "hidiffusion": "yes"}),
                None,
            )
            .is_err()
        );

        let err_face = prepare_sdxl(
            "generate",
            &json!({"prompt": "alpine lake", "face_adapter": true}),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(err_face.contains("face_adapter") && err_face.contains("FaceID"));
        assert!(!err_face.contains("Owner decision") && !err_face.contains("2026-"));

        let hd_4mp = resolve_sdxl_hidiffusion(
            2048,
            2048,
            30,
            7.0,
            "",
            false,
            false,
            default_req.hidiffusion,
            default_req.scheduler,
            default_req.explicit_scheduler,
            default_req.explicit_steps,
            default_req.explicit_guidance,
        );
        assert!(hd_4mp.applied);
        assert_eq!(hd_4mp.scheduler, SdxlSchedulerKind::Ddim);
        assert_eq!(hd_4mp.steps, 30);
        assert!((hd_4mp.guidance_scale - 7.5).abs() < 1e-6);
        assert_eq!(hd_4mp.negative_prompt, SDXL_HIDIFFUSION_NEGATIVE);

        let hd_4mp_neg = resolve_sdxl_hidiffusion(
            2048,
            2048,
            30,
            7.0,
            "watermark",
            false,
            false,
            default_req.hidiffusion,
            default_req.scheduler,
            default_req.explicit_scheduler,
            default_req.explicit_steps,
            default_req.explicit_guidance,
        );
        assert_eq!(
            hd_4mp_neg.negative_prompt,
            format!("watermark, {SDXL_HIDIFFUSION_NEGATIVE}")
        );

        let hd_1mp = resolve_sdxl_hidiffusion(
            1024,
            1024,
            30,
            7.0,
            "",
            false,
            false,
            default_req.hidiffusion,
            default_req.scheduler,
            default_req.explicit_scheduler,
            default_req.explicit_steps,
            default_req.explicit_guidance,
        );
        assert!(!hd_1mp.applied);
        assert_eq!(hd_1mp.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert!((hd_1mp.guidance_scale - 7.0).abs() < 1e-6);

        assert_eq!(resolve_sdxl_size(1, 1, 1.0).unwrap(), (1024, 1024));
        assert_eq!(resolve_sdxl_size(1, 1, 2.0).unwrap(), (1472, 1472));
        assert_eq!(resolve_sdxl_size(1, 1, 4.0).unwrap(), (2048, 2048));
        assert_eq!(resolve_sdxl_size(1, 1, 8.0).unwrap(), (2880, 2880));
        assert_eq!(resolve_sdxl_size(1, 1, 16.0).unwrap(), (4096, 4096));

        for ep in ["generate", "image"] {
            let i2i = prepare_sdxl(
                ep,
                &json!({"prompt": "oil painting", "image": "wide_img"}),
                None,
            )
            .unwrap();
            assert!(!i2i.upscale);
            assert!(!i2i.explicit_dimensions);
            let (w16, h16) = resolve_sdxl_input_dimensions(&i2i, Some((1280, 720))).unwrap();
            assert_eq!((w16, h16), (2752, 1536));
            let (w34, h34) = resolve_sdxl_input_dimensions(&i2i, Some((600, 800))).unwrap();
            assert!(h34 > w34);
            assert_eq!(w34 % 64, 0);
            assert_eq!(h34 % 64, 0);

            let i2i_1mp = prepare_sdxl(
                ep,
                &json!({"prompt": "oil painting", "image": "wide_img", "megapixels": 1}),
                None,
            )
            .unwrap();
            assert_eq!(
                resolve_sdxl_input_dimensions(&i2i_1mp, Some((1280, 720))).unwrap(),
                (1344, 768)
            );
        }

        let up = prepare_sdxl("upscale", &json!({"image": "wide_img"}), None).unwrap();
        assert!(up.upscale);
        assert_eq!(up.megapixels, Some(8.0));
        let (up_w16, up_h16) = resolve_sdxl_input_dimensions(&up, Some((1280, 720))).unwrap();
        assert!(up_w16 > up_h16);
        assert_eq!(up_w16 % 64, 0);
        assert_eq!(up_h16 % 64, 0);
        assert!(u64::from(up_w16) * u64::from(up_h16) >= 7_500_000);

        let up_explicit = prepare_sdxl(
            "upscale",
            &json!({"image": "wide_img", "aspect_ratio": "1:1"}),
            None,
        )
        .unwrap();
        assert_eq!(
            resolve_sdxl_input_dimensions(&up_explicit, Some((1280, 720))).unwrap(),
            (2880, 2880)
        );
    }

    #[test]
    fn sdxl_detect_prediction_type_reads_scheduler_config_and_assets() {
        use tensorfs::format::{ClassRef, Component, Config, Header};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let make_ckpt_with_sched =
            |cfg_pred: Option<&str>, asset_pred: Option<&str>| -> Arc<Checkpoint> {
                let mut sched_cfg = Config::new();
                if let Some(p) = cfg_pred {
                    sched_cfg.insert("prediction_type".into(), json!(p));
                }
                let mut assets = BTreeMap::new();
                if let Some(p) = asset_pred {
                    let raw = serde_json::to_vec(&json!({ "prediction_type": p })).unwrap();
                    let asset_ref = store.put_bytes(&raw).unwrap();
                    assets.insert("scheduler_config.json".into(), asset_ref);
                }
                let sched_comp = Component {
                    name: "scheduler".into(),
                    class: ClassRef::new("diffusers", "0.30.0", "EulerDiscreteScheduler"),
                    config: sched_cfg,
                    tensors: Vec::new(),
                    assets,
                    config_file: if asset_pred.is_some() {
                        None
                    } else {
                        Some("scheduler_config.json".into())
                    },
                };
                let hdr = Header::new(Vec::new(), None, vec![sched_comp], BTreeMap::new()).unwrap();
                let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
                Arc::new(store.checkpoint(&hdr_ref).unwrap())
            };

        assert_eq!(
            detect_sdxl_prediction_type(&make_ckpt_with_sched(Some("v_prediction"), None), &[]),
            PredictionType::VPrediction
        );
        assert_eq!(
            detect_sdxl_prediction_type(&make_ckpt_with_sched(None, Some("v_prediction")), &[]),
            PredictionType::VPrediction
        );
        assert_eq!(
            detect_sdxl_prediction_type(&make_ckpt_with_sched(Some("epsilon"), None), &[]),
            PredictionType::Epsilon
        );
        assert_eq!(
            detect_sdxl_prediction_type(&make_ckpt_with_sched(None, None), &[]),
            PredictionType::Epsilon
        );
    }

    #[test]
    fn sdxl_edit_role_routes_to_init_image_and_excludes_from_ip_adapter_refs() {
        let staged = test_staged(&[
            ("prompt.references.0.file", "/spool/hat.png"),
            ("prompt.references.1.file", "/spool/scene.png"),
        ]);
        let payload = json!({
            "prompt": {
                "text": "add <hat> to <scene>",
                "references": [
                    { "key": "hat", "type": "image", "file": "prompt.references.0.file", "role": "reference", "description": "red hat" },
                    { "key": "scene", "type": "image", "file": "prompt.references.1.file", "role": "edit" }
                ]
            }
        });
        let req = prepare_sdxl("generate", &payload, Some(&staged)).unwrap();
        assert!(req.has_edit_target);
        assert_eq!(
            req.init_image.as_ref().and_then(|m| m.resolved()).and_then(|r| r.path()),
            Some(std::path::Path::new("/spool/scene.png"))
        );
        assert_eq!(req.reference_images.len(), 1);
        assert_eq!(
            req.reference_images[0].resolved().and_then(|r| r.path()),
            Some(std::path::Path::new("/spool/hat.png"))
        );

        // Both top-level `image` and `<edit:ref>` -> `reference_images` stays empty!
        let staged_both = test_staged(&[
            ("image", "/spool/explicit.png"),
            ("prompt.references.0.file", "/spool/explicit.png"),
        ]);
        let payload_both = json!({
            "image": "image",
            "prompt": {
                "text": "add a hat to <ref1>",
                "references": [
                    { "key": "ref1", "type": "image", "file": "prompt.references.0.file", "role": "edit" }
                ]
            }
        });
        let req_both = prepare_sdxl("generate", &payload_both, Some(&staged_both)).unwrap();
        assert!(req_both.has_edit_target);
        assert!(req_both.reference_images.is_empty());
        assert_eq!(
            req_both
                .init_image
                .as_ref()
                .and_then(|m| m.resolved())
                .and_then(|r| r.path()),
            Some(std::path::Path::new("/spool/explicit.png"))
        );
    }

    #[test]
    fn sdxl_edit_frame_parses_drives_dimensions_and_builds_outpaint_masks() {
        let payload = json!({
            "prompt": {
                "text": "extend <scene> into widescreen",
                "references": [
                    { "key": "scene", "type": "image", "file": "scene_ref", "role": "edit" }
                ]
            },
            "edit_frame": { "x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0 }
        });
        let req = prepare_sdxl("generate", &payload, None).unwrap();
        assert_eq!(
            req.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (w, h) = resolve_sdxl_input_dimensions(&req, Some((768, 1024))).unwrap();
        assert!(w > h, "2x horizontal outpaint of 3:4 must stay landscape, got {w}x{h}");
        assert_eq!(w % SDXL_LATENT_SCALE, 0);
        assert_eq!(h % SDXL_LATENT_SCALE, 0);

        let mut mask_gray = vec![255u8; 64 * 32];
        for y in 0..32 {
            for x in 16..48 {
                mask_gray[y * 64 + x] = 0;
            }
        }
        let masks = build_sdxl_outpaint_inpaint_masks(&mask_gray, 64, 32).unwrap();
        assert_eq!(masks.lat_width, 8);
        assert_eq!(masks.lat_height, 4);
        assert_eq!(masks.pixel_mask[16 * 64 + 4], 1.0);
        assert_eq!(masks.pixel_mask[16 * 64 + 32], 0.0);
        assert_eq!(masks.latent_mask[2 * 8], 1.0);
        assert_eq!(masks.latent_mask[2 * 8 + 4], 0.0);

        assert!(
            prepare_sdxl(
                "generate",
                &json!({"edit_frame": {"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn sdxl_coresident_releases_vae_scratch_and_tiles_2048_under_16gib() {
        const GIB: u64 = 1024 * 1024 * 1024;

        // 1. Compile-time structural guard: `SdxlCoresident` must NOT hold a persistent
        // `vae_ctx` field (exhaustive destructure without `..` fails if one is re-added).
        fn _assert_coresident_has_no_persistent_vae_ctx(c: SdxlCoresident) {
            let SdxlCoresident {
                engine: _,
                model_cfg: _,
                vae_cfg: _,
                prediction_type: _,
                prompt_encoder: _,
                unet: _,
                vae_decoder: _,
                vae_encoder: _,
                ip_encoder: _,
                ip_attn: _,
                controlnet: _,
                vae_decoder_primed: _,
                vae_encoder_primed_hw: _,
                step_cache: _,
            } = c;
        }
        let _ = _assert_coresident_has_no_persistent_vae_ctx;

        // 2. Tiled VAE decode activates for > 1024x1024 under <= 20 GiB VRAM (16 GiB RTX 4060 Ti,
        // 12 GiB RTX 4070, 6-8 GiB laptops) while keeping full-frame decode for <= 1024x1024,
        // > 20 GiB GPUs (24-80+ GiB), and CPU (budget == 0).
        let tile_2048_16g = select_sdxl_vae_tile_config(2048, 2048, 16 * GIB);
        assert_eq!(tile_2048_16g.tile_latent_size, 128);
        assert_eq!(tile_2048_16g.overlap_latents, 16);

        let tile_2048_15g = select_sdxl_vae_tile_config(2048, 2048, 15 * GIB);
        assert_eq!(tile_2048_15g.tile_latent_size, 128);
        assert_eq!(tile_2048_15g.overlap_latents, 16);

        let tile_2048_6g = select_sdxl_vae_tile_config(2048, 2048, 6 * GIB);
        assert_eq!(tile_2048_6g.tile_latent_size, 64);
        assert_eq!(tile_2048_6g.overlap_latents, 16);

        assert_eq!(
            select_sdxl_vae_tile_config(1024, 1024, 16 * GIB),
            VaeTileConfig::full()
        );
        assert_eq!(
            select_sdxl_vae_tile_config(2048, 2048, 24 * GIB),
            VaeTileConfig::full()
        );
        assert_eq!(
            select_sdxl_vae_tile_config(2048, 2048, 0),
            VaeTileConfig::full()
        );

        // 3. Local Phase 5 `dec_ctx` and Phase 1 `clip_ctx` release 100% of their scratch slabs
        // immediately on drop while preserving a warm `step_cache` arena across runs.
        let engine = Engine::cpu_with_vram_budget(strassen::SmArch::Sm89, 16 * GIB);
        let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let baseline_ephemeral = engine.ephemeral_vram_bytes();
        assert!(baseline_ephemeral >= 4 * 1024 * 1024);

        {
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
            assert!(
                engine.ephemeral_vram_bytes() >= baseline_ephemeral + 8 * 1024 * 1024,
                "Phase 5 dec_ctx should map its own scratch slab"
            );
            drop(dec_ctx);
        }
        assert_eq!(
            engine.ephemeral_vram_bytes(),
            baseline_ephemeral,
            "dropping Phase 5 dec_ctx must release 100% of VAE scratch before warm run 2"
        );

        {
            let clip_ctx = StepCtx::with_engine(Arc::clone(&engine), 2 * 1024 * 1024).unwrap();
            assert!(engine.ephemeral_vram_bytes() >= baseline_ephemeral + 2 * 1024 * 1024);
            drop(clip_ctx);
        }
        assert_eq!(
            engine.ephemeral_vram_bytes(),
            baseline_ephemeral,
            "dropping Phase 1 clip_ctx must release 100% of CLIP scratch"
        );
        drop(step_ctx);
        assert_eq!(engine.ephemeral_vram_bytes(), 0);
    }
}
