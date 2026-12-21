//! Complete `strassen::author` [`ModelPlugin`] implementation for **SDXL** (`_/sdxl`).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`, and
//!   `#![deny(clippy::rest_pat_in_fully_bound_structs)]`; ZERO `cozy-runtime` dependency.
//! - Zero duplicated platform/runtime plumbing: UNet, Dual-CLIP, ControlNet Union, OpenCLIP ViT-H,
//!   and Perceiver Resampler all run on `strassen::author::Net` + `CudaExecBackend` +
//!   `OomStepDownRunner` with automatic 4-regime residency planning.
//! - Loudly refuses unsupported attention/profile/quant policies (`#5355`) and retired FaceID /
//!   FaceLoRA options before running any stage.
//! - Preserves 100% of production SDXL capabilities: Dual-CLIP ViT-L + OpenCLIP ViT-bigG with
//!   exact zero-uncond CFG and per-tower LoRA/DoRA scoping, DPM++ 2M Karras / DDIM (HiDiffusion
//!   `eta = 1.0`) / Euler / Euler Karras samplers, `epsilon` + `v_prediction` auto-detection,
//!   ControlNet Union (all modes + feathered inpaint latent/pixel blending), IP-Adapter Plus ViT-H,
//!   `EditFrame` crop/outpaint, adaptive tiled VAE decode, [`StepYieldGate`] preemption, and
//!   [`TapRecorder`] parity taps.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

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
use strassen::DenoiseGeometry;
use strassen::QuantLane;
use strassen::adapter::{
    AttentionBackend, AttentionTable, LoraSet, ModelWorkload, QuantPolicy, QuantPreference,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::exec::HardwareBudget;
use strassen::tensor::{DType, Layout, Tensor};
use strassen::tokenizer::Tokenizer;
use strassen_components::media::encode_image_rgba;
use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeDecoder, VaeEncoder, VaeTileConfig};
use strassen_media::aspect::{DEFAULT_IMAGE_MEGAPIXELS, parse_aspect_pair};
use strassen_media::edit_frame::{EditFrame, PreparedEditFrame, prepare_edit_frame};
use strassen_media::fit::SizeRule;
use strassen_media::image::{
    ImageOutputFormat, decode_image_file_rgb, decode_image_file_rgba, f32_chw_to_rgba_u8,
    rgb8_to_rgba8, rgba8_to_nchw_neg1_1,
};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result, RunCtx, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots,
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
use crate::options::validate_sdxl_request_options;
use crate::scheduler::{
    DdimScheduler, DdimSchedulerConfig, DpmSolverMultistepConfig, DpmSolverMultistepScheduler,
    PredictionType, SDXL_DEFAULT_GUIDANCE, SDXL_DEFAULT_STEPS, SDXL_DPMPP_DEFAULT_STEPS,
    SdxlSchedulerConfig, build_sdxl_schedule, euler_discrete_step_f32, scale_model_input_factor,
    sdxl_added_time_embeds_f32, sdxl_time_ids,
};
use crate::{SDXL_DEFAULT_TEXT_TOKENS, SDXL_LATENT_SCALE, SdxlConfig, SdxlUnet};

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

/// Maximum allowed inference steps for SDXL.
const SDXL_MAX_STEPS: i64 = 200;

// ============================================================================
// #5355 Policy Guard: Refuse Unsupported Attention / Profile / Quant Policies Loudly
// ============================================================================

/// Verify that the request's active attention backend, inference profile, and quantization policy
/// can be honored truthfully by the `strassen::author` dense path.
pub(crate) fn require_exact_dense_policies(ctx: &RunCtx<'_>, model: &str) -> Result<()> {
    let refuse = |setting: &str, detail: String| {
        Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
            "{model}: {setting} {detail}; this model runs exact dense 16-bit attention over dense BF16 weights only"
        ))))
    };
    if let Some(backend) = ctx
        .attention_backend()
        .filter(|&b| b != AttentionBackend::Auto)
    {
        return refuse(
            "attention_backend",
            format!("{backend:?} cannot be selected"),
        );
    }
    let (profile, arch) = (ctx.profile(), ctx.engine().arch());
    let attn = AttentionTable::policy_for_lane(
        ModelWorkload::ImageDit,
        profile,
        arch,
        QuantLane::Bf16,
    );
    if attn.backend.is_lossy() || attn.dense_step_backend.is_lossy() {
        return refuse(
            "profile",
            format!("{profile:?} selects {:?} attention on {arch:?}", attn.backend),
        );
    }
    let quant = ctx.quant_policy();
    if !matches!(
        quant.preference,
        QuantPreference::Auto | QuantPreference::ForceBf16
    ) {
        return refuse(
            "quant_policy",
            format!("{:?} is not available", quant.preference),
        );
    }
    if let Some((key, lane)) = quant
        .layer_overrides
        .iter()
        .find(|(_, lane)| **lane != QuantLane::Bf16)
    {
        return refuse(
            "quant_policy",
            format!("override {key:?} -> {lane:?} is not available"),
        );
    }
    Ok(())
}

fn build_hardware_budget_from_slots(
    engine: &Engine,
    weights: &WeightSlots,
    vram_cap_override: Option<u64>,
    steps: usize,
) -> HardwareBudget {
    let vram_cap_bytes = vram_cap_override
        .or_else(|| weights.resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
    let usable_vram_bytes = weights
        .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
        .map(|v| *v)
        .or_else(|| engine.mem_info().map(|(_, total)| total))
        .unwrap_or(16 * 1024 * 1024 * 1024);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: steps.max(1),
        block_compute_ms_hint: 5.0,
    }
}

fn build_hardware_budget(ctx: &RunCtx<'_>, steps: usize) -> HardwareBudget {
    build_hardware_budget_from_slots(
        ctx.engine(),
        ctx.weights(),
        ctx.invoke_meta().vram_cap_bytes,
        steps,
    )
}

// ============================================================================
// Sampler, Resolution, Prediction-Type & HiDiffusion Helpers
// ============================================================================

/// SDXL denoising sampler choice (kept under the existing `SdxlSchedulerKind` name for crate API
/// compatibility; refers to the denoising sampler / sigma schedule).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdxlSchedulerKind {
    /// 2nd-order DPM++ 2M Karras sampler (30 steps default).
    #[default]
    Dpmpp2mKarras,
    /// DDIM sampler (30 steps default; used with `eta = 1.0` when HiDiffusion is active).
    Ddim,
    /// Euler discrete sampler (linear sigma schedule, 20 steps default).
    Euler,
    /// Euler discrete sampler with Karras sigmas.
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
                "unsupported SDXL sampler {other:?} (expected `dpmpp_2m_karras`, `ddim`, `euler`, or `euler_karras`)"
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
    pub add_emb_in_f32: Vec<f32>,
    pub used_zero_uncond: bool,
    pub clip_passes_executed: usize,
}

/// Encode `prompt` + optional `negative_prompt` through [`SdxlPromptEncoder`] and pack
/// `add_emb_in_f32` with SDXL `time_ids(height, width)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_sdxl_conditioning(
    encoder: &mut SdxlPromptEncoder,
    prompt: &str,
    negative_prompt: &str,
    guidance: f32,
    width: u32,
    height: u32,
    addition_time_embed_dim: usize,
) -> crate::Result<SdxlHostConditioning> {
    let neg_opt = (!negative_prompt.trim().is_empty()).then_some(negative_prompt);
    let cond = encoder.encode_for_cfg(prompt, neg_opt, guidance)?;
    let pooled_dim = encoder.pooled_embed_dim();
    let time_ids = sdxl_time_ids(height, width);
    let time_sin = sdxl_added_time_embeds_f32(time_ids, addition_time_embed_dim);
    let mut add_emb_in_f32 =
        Vec::with_capacity(cond.batch * (pooled_dim + time_sin.len()));
    for b in 0..cond.batch {
        let slice = &cond.pooled_embeds[b * pooled_dim..(b + 1) * pooled_dim];
        add_emb_in_f32.extend_from_slice(slice);
        add_emb_in_f32.extend_from_slice(&time_sin);
    }
    Ok(SdxlHostConditioning {
        batch: cond.batch,
        seq_len: cond.seq_len,
        prompt_embeds_f32: cond.prompt_embeds,
        pooled_embeds_f32: cond.pooled_embeds,
        add_emb_in_f32,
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
    hw_budget: &HardwareBudget,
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

    let enc1 = ClipTextEncoder::from_checkpoint(
        cfg1,
        ck1,
        "text_encoder",
        Arc::clone(&engine),
        hw_budget.clone(),
    )
    .map_err(|e| ModelError::Weights(e.to_string()))?;
    let enc2 = ClipTextEncoder::from_checkpoint(
        cfg2,
        ck2,
        "text_encoder_2",
        engine,
        hw_budget.clone(),
    )
    .map_err(|e| ModelError::Weights(e.to_string()))?;

    SdxlPromptEncoder::new(pair, enc1, enc2)
        .map(Some)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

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
    tracing::info!(
        width,
        height,
        elems = clean_f32.len(),
        mean,
        std = var.sqrt(),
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

/// Choose VAE decode spatial tiling for `(eff_w, eff_h)` under `usable_vram_bytes`.
fn select_sdxl_vae_tile_config(
    eff_w: u32,
    eff_h: u32,
    usable_vram_bytes: u64,
) -> VaeTileConfig {
    let pixels = u64::from(eff_w).saturating_mul(u64::from(eff_h));
    if usable_vram_bytes > 0
        && usable_vram_bytes <= SDXL_VAE_TILED_VRAM_THRESHOLD_BYTES
        && pixels > SDXL_VAE_TILED_PIXEL_THRESHOLD
    {
        let tile_latent_size = if usable_vram_bytes < SDXL_VAE_LOW_VRAM_THRESHOLD_BYTES {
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
        let mode = ControlNetUnionMode::parse(&kind_str)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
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
        if (entrypoint == "image" || entrypoint == "upscale")
            && let Some(mp_val) = obj.get("megapixels")
            && let Some(f) = mp_val.as_f64()
            && f.is_finite()
            && (f.fract().abs() < 1e-9)
        {
            obj.insert("megapixels".into(), Value::from(f.round() as i64));
        }
        if obj
            .get("aspect_ratio")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().is_empty())
        {
            obj.remove("aspect_ratio");
        }
        for key in [
            "profile",
            "attention_backend",
            "attention_kernel",
            "lora_mode",
            "face_identity",
        ] {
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
    hidiffusion_opt: Option<bool>,
    init_image_opt: Option<StagedMedia>,
    strength_val: f64,
    reference_strength_val: f64,
    control_raw: Vec<Value>,
    upscale_flag: bool,
    edit_frame_raw: Option<CatalogEditFrame>,
) -> Result<NormalizedSdxlRequest> {
    let ep_upscale = entrypoint.to_ascii_lowercase().contains("upscale");
    let upscale = ep_upscale || upscale_flag;

    let scheduler = SdxlSchedulerKind::Dpmpp2mKarras;
    let explicit_scheduler = false;

    let explicit_guidance =
        raw_obj.is_some_and(|o| o.get("guidance").is_some_and(|v| !v.is_null()));
    let explicit_steps = raw_obj.is_some_and(|o| o.get("steps").is_some_and(|v| !v.is_null()));
    let explicit_dimensions = width_opt.is_some() || height_opt.is_some() || aspect_ratio.is_some();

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

    let edit_frame = convert_and_validate_edit_frame(edit_frame_raw)?;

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
            if init_image.is_none() {
                init_image = Some(r.media);
            }
            continue;
        }
        reference_images.push(r.media);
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

    let turbo = entrypoint.to_ascii_lowercase().contains("turbo");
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
        num_images: 1,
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
        output_format: ImageFormat::Webp,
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
// Unified Warm Session (`SdxlSession` on `strassen::author` + `OomStepDownRunner`)
// ============================================================================

struct SdxlWarmState {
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
}

impl SdxlWarmState {
    fn release_ephemera(&mut self) {
        self.prompt_encoder.release_ephemera();
        self.unet.release_ephemera();
        if let Some((_, _, enc)) = self.ip_encoder.as_mut() {
            enc.release_ephemera();
        }
        if let Some((_, cn)) = self.controlnet.as_mut() {
            cn.release_ephemera();
        }
    }

    fn set_hw_budget(&mut self, hw_budget: &HardwareBudget) {
        self.prompt_encoder.set_hw_budget(hw_budget.clone());
        self.unet.set_hw_budget(hw_budget.clone());
        if let Some((_, _, enc)) = self.ip_encoder.as_mut() {
            enc.set_hw_budget(hw_budget.clone());
        }
        if let Some((_, cn)) = self.controlnet.as_mut() {
            cn.set_hw_budget(hw_budget.clone());
        }
    }
}

/// Cached warm SDXL GPU/CPU session held by the host across warm invokes.
///
/// Residency and OOM step-down (6 GiB .. 80+ GiB) are handled uniformly by `OomStepDownRunner`
/// inside `strassen::author` — zero manual VRAM-threshold branching!
pub struct SdxlSession {
    engine: Arc<Engine>,
    warm: Option<Box<SdxlWarmState>>,
    loras: Arc<LoraSet>,
}

impl ModelSession for SdxlSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engine.use_vmm_streaming()
    }

    fn release_scratch(&mut self) {
        if let Some(w) = self.warm.as_mut() {
            w.release_ephemera();
        }
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        self.loras = Arc::clone(&loras);
        if let Some(w) = self.warm.as_mut() {
            w.unet.set_loras(Arc::clone(&loras));
            w.prompt_encoder
                .set_loras(&loras)
                .map_err(|e| ModelError::Weights(e.to_string()))?;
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

#[allow(clippy::too_many_arguments)]
fn decode_sdxl_batch(
    ctx: &mut RunCtx<'_>,
    engine: &Arc<Engine>,
    decoder: &VaeDecoder,
    latents: Vec<(u64, Vec<f32>)>,
    req: &NormalizedSdxlRequest,
    width: u32,
    height: u32,
    usable_vram_bytes: u64,
    inpaint: Option<&PreparedSdxlInpaint>,
    peak_vram_bytes: &mut u64,
    emitted: &mut Vec<OutputArtifact>,
) -> Result<()> {
    // Local `StepCtx` drops right after Phase 5 so 100% of VAE scratch VRAM is released immediately.
    let dec_ctx = StepCtx::with_engine(Arc::clone(engine), 64 * 1024 * 1024)?;
    let tile_cfg = select_sdxl_vae_tile_config(width, height, usable_vram_bytes);
    let composite =
        inpaint.map(|inp| (inp.orig_rgb_u8.as_slice(), inp.masks.pixel_mask.as_slice()));
    for (index, (seed, latent)) in latents.into_iter().enumerate() {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        dec_ctx.begin_step();
        let (bytes, rgba) = decode_sdxl_latent_tiled_to_bytes_with_inpaint(
            decoder,
            &dec_ctx,
            &latent,
            width,
            height,
            tile_cfg,
            composite,
            req.output_format,
        )?;
        if ctx.tap_enabled() && index == 0 {
            let rgb: Vec<_> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .map(|v| f32::from(v) / 255.0)
                .collect();
            ctx.tap_f32(
                "image",
                None,
                vec![height as usize, width as usize, 3],
                &rgb,
            );
        }
        if let Some((used, _)) = engine.mem_info() {
            *peak_vram_bytes = (*peak_vram_bytes).max(used);
        }
        ctx.progress(index + 1, req.num_images.max(1) as usize);
        let artifact = ctx.emit_image(
            bytes,
            req.output_format,
            width,
            height,
            Some(seed),
            Some(req.prompt.clone()),
        )?;
        emitted.push(OutputArtifact::Image(artifact));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_sdxl_batch_prompt(
    ctx: &mut RunCtx<'_>,
    engine: &Arc<Engine>,
    encoder: &mut SdxlPromptEncoder,
    cfg: &SdxlConfig,
    loras: &Arc<LoraSet>,
    prompt: &str,
    negative: &str,
    guidance: f32,
    width: u32,
    height: u32,
    peak_vram_bytes: &mut u64,
) -> Result<SdxlHostConditioning> {
    encoder
        .set_loras(loras)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let conditioning = encode_sdxl_conditioning(
        encoder,
        prompt,
        negative,
        guidance,
        width,
        height,
        cfg.addition_time_embed_dim,
    )
    .map_err(|e| ModelError::Execution(e.to_string()))?;
    if let Some((used, _)) = engine.mem_info() {
        *peak_vram_bytes = (*peak_vram_bytes).max(used);
    }
    encoder.release_ephemera();
    if ctx.tap_enabled() {
        ctx.tap_f32(
            "text.hidden",
            None,
            vec![
                conditioning.batch,
                conditioning.seq_len,
                cfg.cross_attention_dim as usize,
            ],
            &conditioning.prompt_embeds_f32,
        );
        ctx.tap_f32(
            "text.pooled",
            None,
            vec![conditioning.batch, encoder.pooled_embed_dim()],
            &conditioning.pooled_embeds_f32,
        );
    }
    Ok(conditioning)
}

fn normalize_generate_inputs(
    inputs: GenerateInput,
    raw: Option<&serde_json::Map<String, Value>>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<NormalizedSdxlRequest> {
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
    } = inputs.into_fields();
    normalize_sdxl_request(
        "generate",
        raw,
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        hidiffusion,
        image,
        strength,
        reference_strength,
        control,
        false,
        edit_frame,
    )
}

struct PreparedSdxlIpTokens {
    tokens_f32: Vec<f32>,
    batch: usize,
    tokens_per_batch: usize,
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
    hw_budget: &HardwareBudget,
) -> Result<IpAdapterPlusEncoder> {
    let vision_comp = ip_cks
        .vision_ck
        .component(&ip_cks.vision_comp)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let vision_cfg = ClipVisionConfig::from_component(vision_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let vision = ClipVisionEncoder::from_checkpoint(
        vision_cfg,
        Arc::clone(&ip_cks.vision_ck),
        &ip_cks.vision_comp,
        Arc::clone(engine),
        hw_budget.clone(),
    )
    .map_err(|e| ModelError::Weights(e.to_string()))?;

    let res_comp = ip_cks
        .resampler_ck
        .component(&ip_cks.resampler_comp)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let res_cfg = PerceiverResamplerConfig::from_component(res_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let resampler = PerceiverResampler::from_checkpoint(
        res_cfg,
        Arc::clone(&ip_cks.resampler_ck),
        &ip_cks.resampler_comp,
        ip_cks.resampler_prefix.as_deref(),
        Arc::clone(engine),
        hw_budget.clone(),
    )
    .map_err(|e| ModelError::Weights(e.to_string()))?;
    IpAdapterPlusEncoder::new(vision, resampler)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

fn load_sdxl_ip_adapter_attn(
    model_cfg: &SdxlConfig,
    ip_cks: &SdxlIpAdapterCheckpoints,
) -> Result<IpAdapterAttnWeights> {
    IpAdapterAttnWeights::from_checkpoint(
        model_cfg.clone(),
        Arc::clone(&ip_cks.attn_ck),
        &ip_cks.attn_comp,
        ip_cks.attn_prefix.as_deref(),
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

fn decode_staged_media_rgb(media: &StagedMedia, field: &str) -> Result<(u32, u32, Vec<u8>)> {
    let path = media.resolved().and_then(|r| r.path()).ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "SDXL staged media `{field}` (`{}`) is not resolved to a local file",
            media.id()
        ))
    })?;
    decode_image_file_rgb(path)
        .map_err(|e| ModelError::InvalidInput(format!("SDXL `{field}` decode failed: {e}")))
}

fn decode_staged_media_rgba(media: &StagedMedia, field: &str) -> Result<(u32, u32, Vec<u8>)> {
    let path = media.resolved().and_then(|r| r.path()).ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "SDXL staged media `{field}` (`{}`) is not resolved to a local file",
            media.id()
        ))
    })?;
    decode_image_file_rgba(path)
        .map_err(|e| ModelError::InvalidInput(format!("SDXL `{field}` decode failed: {e}")))
}

fn encode_sdxl_ip_adapter_tokens(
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
    let cond = ip_encoder
        .encode_pixels(&batch_chw, decoded.len(), classifier_free, false)
        .map_err(|e| ModelError::Execution(e.to_string()))?;
    ip_encoder.release_ephemera();
    Ok(PreparedSdxlIpTokens {
        tokens_f32: cond.image_tokens,
        batch: cond.batch,
        tokens_per_batch: cond.tokens_per_batch,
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
            .map_err(|e| {
                ModelError::InvalidInput(format!("SDXL inpaint orig RGB resize failed: {e}"))
            })?;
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

fn maybe_yield_sdxl_step(
    run_ctx: &RunCtx<'_>,
    unet: &mut SdxlUnet,
    step_idx: usize,
) -> Result<()> {
    let Some(gate) = run_ctx.yield_gate() else {
        return Ok(());
    };
    let cancel = run_ctx.cancellation();
    gate.maybe_yield_at_step_boundary_with(
        step_idx,
        Some(cancel.as_ref()),
        unet,
        |u| {
            u.release_ephemera();
            Ok(0)
        },
        |_u| Ok(()),
    )?;
    Ok(())
}

fn ddim_step_seed(seed: u64, step_idx: usize) -> u64 {
    seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(
        (step_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sdxl_denoise_loop(
    run_ctx: &mut RunCtx<'_>,
    engine: &Engine,
    unet: &mut SdxlUnet,
    conditioning: &SdxlHostConditioning,
    num_images: u32,
    seed: u64,
    steps: usize,
    guidance_scale: f32,
    strength: f64,
    effective_sampler: SdxlSchedulerKind,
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
    let _yield_guard = run_ctx.yield_gate().map(|g| g.enter_loop());
    let num_images = num_images.max(1);
    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
    let mut global_step = 0usize;
    run_ctx.set_stage("denoising");

    for img_idx in 0..num_images {
        if run_ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let img_seed = seed.wrapping_add(u64::from(img_idx));
        let noise_f32 = deterministic_gaussian_f32(img_seed, 4 * h0 * w0);

        let mut predict_step = |unet: &mut SdxlUnet,
                                latent_f32: &[f32],
                                step_idx: usize,
                                total_steps: usize,
                                timestep: f64,
                                sigma: f64|
         -> Result<Vec<f32>> {
            let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                config: HiDiffusionConfig::default(),
                step_idx,
                total_steps,
                seed: img_seed,
            });
            let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                Some((cn, conds)) if !conds.is_empty() => {
                    let scale = scale_model_input_factor(sigma);
                    let mut sample_batch = Vec::with_capacity(latent_f32.len() * conditioning.batch);
                    for _ in 0..conditioning.batch {
                        for &v in latent_f32 {
                            sample_batch.push(v * scale);
                        }
                    }
                    let res = cn
                        .forward(
                            &sample_batch,
                            conditioning.batch,
                            h0,
                            w0,
                            timestep,
                            &conditioning.prompt_embeds_f32,
                            conditioning.seq_len,
                            &conditioning.add_emb_in_f32,
                            conds,
                        )
                        .map_err(|e| ModelError::Execution(e.to_string()))?;
                    Some(res)
                }
                _ => None,
            };
            unet.predict_cfg_noise_with_hidiffusion(
                latent_f32,
                conditioning.batch,
                h0,
                w0,
                timestep,
                sigma,
                guidance_scale,
                &conditioning.prompt_embeds_f32,
                conditioning.seq_len,
                &conditioning.add_emb_in_f32,
                residuals.as_ref(),
                ip_steering,
                hd_step,
            )
            .map_err(|e| ModelError::Execution(e.to_string()))
        };

        match effective_sampler {
            SdxlSchedulerKind::Ddim => {
                let mut sampler = DdimScheduler::new(DdimSchedulerConfig {
                    prediction_type,
                    ..DdimSchedulerConfig::sdxl_ddim()
                });
                sampler.set_timesteps(steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sampler.img2img_start_step(strength);
                    (sampler.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32.clone(), 0usize)
                };
                let n_steps = sampler.timesteps().len();
                let eta = if hidiffusion_applied { 1.0 } else { 0.0 };
                let total_steps = n_steps.saturating_sub(start_step) * (num_images as usize);

                for step_idx in start_step..n_steps {
                    if run_ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    maybe_yield_sdxl_step(run_ctx, unet, step_idx)?;
                    let t_val = sampler.timesteps()[step_idx] as f64;
                    let pred_f32 =
                        predict_step(unet, &latent_f32, step_idx, n_steps, t_val, 0.0)?;
                    if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                        run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_f32);
                    }
                    let var_noise = if eta > 0.0 {
                        let step_seed = ddim_step_seed(img_seed, step_idx);
                        Some(deterministic_gaussian_f32(step_seed, 4 * h0 * w0))
                    } else {
                        None
                    };
                    sampler.step_in_place(
                        &mut latent_f32,
                        &pred_f32,
                        step_idx,
                        eta,
                        var_noise.as_deref(),
                    );
                    if let Some(inp) = inpaint {
                        if step_idx + 1 < n_steps {
                            let noised =
                                sampler.add_noise(&inp.clean_latent_f32, &noise_f32, step_idx + 1);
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
            SdxlSchedulerKind::Dpmpp2mKarras => {
                let mut sampler = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
                    prediction_type,
                    ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
                });
                sampler.set_timesteps(steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sampler.img2img_start_step(strength);
                    (sampler.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32.clone(), 0usize)
                };
                sampler.set_begin_index(start_step);
                let n_steps = sampler.timesteps().len();
                let total_steps = n_steps.saturating_sub(start_step) * (num_images as usize);

                for step_idx in start_step..n_steps {
                    if run_ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    maybe_yield_sdxl_step(run_ctx, unet, step_idx)?;
                    let t_val = sampler.timesteps()[step_idx];
                    let pred_f32 =
                        predict_step(unet, &latent_f32, step_idx, n_steps, t_val, 0.0)?;
                    if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                        run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_f32);
                    }
                    sampler.step_in_place(&mut latent_f32, &pred_f32, step_idx);
                    if let Some(inp) = inpaint {
                        inpaint_blend_dpmpp_step_f32(
                            &sampler,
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
                let mut scfg = if effective_sampler == SdxlSchedulerKind::EulerKarras {
                    SdxlSchedulerConfig::sdxl_karras()
                } else {
                    SdxlSchedulerConfig::sdxl_base()
                };
                scfg.prediction_type = prediction_type;
                let schedule = build_sdxl_schedule(&scfg, steps);
                let n_steps = schedule.timesteps.len();
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let active = ((n_steps as f64) * strength.clamp(0.0, 1.0))
                        .floor()
                        .clamp(1.0, n_steps as f64) as usize;
                    let s_idx = n_steps - active;
                    let sigma_start = schedule.sigmas[s_idx] as f32;
                    let noisy: Vec<f32> = clean
                        .iter()
                        .zip(noise_f32.iter())
                        .map(|(&c, &n)| c + n * sigma_start)
                        .collect();
                    (noisy, s_idx)
                } else {
                    let init_sigma = schedule.init_noise_sigma as f32;
                    (noise_f32.iter().map(|&x| x * init_sigma).collect(), 0usize)
                };
                let total_steps = n_steps.saturating_sub(start_step) * (num_images as usize);

                for step_idx in start_step..n_steps {
                    if run_ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    maybe_yield_sdxl_step(run_ctx, unet, step_idx)?;
                    let t_val = schedule.timesteps[step_idx];
                    let sigma = schedule.sigmas[step_idx];
                    let pred_f32 =
                        predict_step(unet, &latent_f32, step_idx, n_steps, t_val, sigma)?;
                    if run_ctx.tap_enabled() && img_idx == 0 && step_idx == start_step {
                        run_ctx.tap_f32("noise.step0", Some(0), vec![1, 4, h0, w0], &pred_f32);
                    }
                    euler_discrete_step_f32(
                        &mut latent_f32,
                        &pred_f32,
                        sigma,
                        schedule.sigmas[step_idx + 1],
                        scfg.prediction_type,
                    );
                    if let Some(inp) = inpaint {
                        inpaint_blend_euler_step_f32(
                            &inp.clean_latent_f32,
                            &noise_f32,
                            schedule.sigmas[step_idx + 1],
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
                    run_ctx.progress_with_sigma(global_step, total_steps.max(1), sigma);
                }
                if run_ctx.tap_enabled() && img_idx == 0 {
                    run_ctx.tap_f32("latent.final", None, vec![1, 4, h0, w0], &latent_f32);
                }
                denoised_latents.push((img_seed, latent_f32));
            }
        }
    }

    unet.release_ephemera();
    if let Some((cn, _)) = controlnet.as_mut() {
        cn.release_ephemera();
    }

    Ok(SdxlDenoiseBatch {
        latents: denoised_latents,
    })
}

// ============================================================================
// ModelPlugin Implementation (`SdxlPlugin`)
// ============================================================================

/// `strassen::author` [`ModelPlugin`] for **SDXL** (`_/sdxl`).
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

    fn build_warm_state(
        engine: Arc<Engine>,
        weights: &WeightSlots,
        hw_budget: &HardwareBudget,
    ) -> Result<Box<SdxlWarmState>> {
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
            hw_budget,
        )?
        .ok_or_else(|| {
            ModelError::InvalidInput(
                "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
            )
        })?;

        let unet = SdxlUnet::from_checkpoint(
            model_cfg.clone(),
            Arc::clone(&primary_checkpoint),
            "unet",
            Arc::clone(&engine),
            hw_budget.clone(),
        )
        .map_err(|e| ModelError::Weights(e.to_string()))?;

        let vae_dec_loader = strassen_model::open_component_loader(
            &engine,
            &vae_source,
            "vae",
            QuantPolicy::force_bf16(),
        )?;
        let vae_decoder = VaeDecoder::load(vae_cfg.clone(), &vae_dec_loader)?;

        Ok(Box::new(SdxlWarmState {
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
        }))
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedSdxlRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        // #5355: Refuse unsupported attention/profile/quant settings before touching any weights.
        require_exact_dense_policies(ctx, "sdxl")?;

        let (_primary_checkpoint, vae_source, all_checkpoints) =
            Self::resolve_primary_and_vae(ctx.weights())?;
        let active_loras = Arc::clone(ctx.loras());

        // Decode `init_image` once upfront so aspect ratio is preserved when dimensions are omitted.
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
        let eff_sampler = resolved_hd.scheduler;
        let hidiffusion_applied = resolved_hd.applied;
        if hidiffusion_applied {
            tracing::info!(
                width = eff_w,
                height = eff_h,
                sampler = eff_sampler.as_str(),
                steps = eff_steps,
                guidance_scale = eff_guidance,
                "SDXL HiDiffusion enabled (RAU-Net + MSW-MSA)"
            );
        }

        let hw_budget = build_hardware_budget(ctx, eff_steps);
        let h0 = (eff_h / SDXL_LATENT_SCALE) as usize;
        let w0 = (eff_w / SDXL_LATENT_SCALE) as usize;
        let num_images = req.num_images.max(1);
        let mut peak_vram_bytes = 0u64;
        let mut emitted_artifacts: Vec<OutputArtifact> = Vec::with_capacity(num_images as usize);

        // Reuse attached warm session if present, otherwise build a one-shot state via the same path.
        let taken_from_session = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<SdxlSession>())
            .and_then(|s| s.warm.take());
        let had_session = taken_from_session.is_some();
        let mut warm = match taken_from_session {
            Some(w) => w,
            None => Self::build_warm_state(Arc::clone(ctx.engine()), ctx.weights(), &hw_budget)?,
        };
        warm.set_hw_budget(&hw_budget);
        warm.unet.set_loras(Arc::clone(&active_loras));

        let run_result: Result<()> = (|| {
            // Phase 1: Dual-CLIP prompt conditioning with active LoRA scoping.
            ctx.set_stage("text_encoding");
            let conditioning = encode_sdxl_batch_prompt(
                ctx,
                &warm.engine,
                &mut warm.prompt_encoder,
                &warm.model_cfg,
                &active_loras,
                &req.prompt,
                &eff_negative_prompt,
                eff_guidance,
                eff_w,
                eff_h,
                &mut peak_vram_bytes,
            )?;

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
                            let enc = load_sdxl_ip_adapter_encoder(
                                &warm.engine,
                                &ip_cks,
                                &hw_budget,
                            )?;
                            warm.ip_encoder = Some((vis_sha, res_sha, enc));
                        }
                        if !warm
                            .ip_attn
                            .as_ref()
                            .is_some_and(|(as_, _)| *as_ == attn_sha)
                        {
                            let attn = load_sdxl_ip_adapter_attn(&warm.model_cfg, &ip_cks)?;
                            warm.ip_attn = Some((attn_sha, attn));
                        }
                        let (_, _, ip_enc) =
                            warm.ip_encoder.as_mut().expect("ip_encoder loaded above");
                        Some(encode_sdxl_ip_adapter_tokens(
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
                        let cn = ControlNetUnionModel::from_checkpoint(
                            cn_cfg,
                            Arc::clone(&cn_ck),
                            &cn_comp,
                            Arc::clone(&warm.engine),
                            hw_budget.clone(),
                        )
                        .map_err(|e| ModelError::Weights(e.to_string()))?;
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
                    let vae_enc_loader = strassen_model::open_component_loader(
                        &warm.engine,
                        &vae_source,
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

            // Phase 3: Denoising via `SdxlUnet` (`strassen::author` + `OomStepDownRunner`).
            let ip_steering: Option<IpAdapterSteering<'_>> =
                match (prepared_ip.as_ref(), warm.ip_attn.as_ref()) {
                    (Some(tok), Some((_, attn))) => Some(IpAdapterSteering::new(
                        attn,
                        &tok.tokens_f32,
                        tok.batch,
                        tok.tokens_per_batch,
                        IpAdapterScale::uniform(req.reference_strength),
                    )),
                    _ => None,
                };
            let ctrl_conditions: Vec<ControlNetCondition> = match prepared_controls.as_ref() {
                Some(pc) => pc
                    .entries
                    .iter()
                    .map(|(mode, chw, strength)| {
                        ControlNetCondition::from_chw_f32(
                            *mode,
                            chw,
                            eff_h as usize,
                            eff_w as usize,
                            *strength,
                        )
                    })
                    .collect(),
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
                &conditioning,
                num_images,
                req.seed,
                eff_steps,
                eff_guidance,
                req.strength,
                eff_sampler,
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

            // Phase 4: Adaptive tiled VAE decode.
            ctx.set_stage("decoding");
            decode_sdxl_batch(
                ctx,
                &warm.engine,
                &warm.vae_decoder,
                denoised_latents,
                &req,
                eff_w,
                eff_h,
                hw_budget.usable_vram_bytes,
                prepared_inpaint.as_ref(),
                &mut peak_vram_bytes,
                &mut emitted_artifacts,
            )
        })();

        if had_session
            && let Some(sess) = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<SdxlSession>())
        {
            sess.warm = Some(warm);
        }
        run_result?;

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
            meta.echo_input("steps", eff_steps);
            meta.echo_input("guidance", eff_guidance);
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
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &SDXL_SPEC
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(GenerateInput::FIELDS),
            "image" => Some(ImageInput::FIELDS),
            "upscale" => Some(UpscaleInput::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let hw_budget = build_hardware_budget_from_slots(&engine, weights, None, 30);
        let warm = Self::build_warm_state(Arc::clone(&engine), weights, &hw_budget)?;
        Ok(Box::new(SdxlSession {
            engine,
            warm: Some(warm),
            loras: LoraSet::empty_arc(),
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
        validate_sdxl_request_options(&payload)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        let mut preprocessed = preprocess_sdxl_payload(ep, &payload);
        strassen_model::normalize_reference_maps(&mut preprocessed);
        let raw_obj_clone = preprocessed.as_object().cloned();
        let raw_obj = raw_obj_clone.as_ref();

        let normalized = match ep {
            "generate" => {
                let width = strassen_model::prepare::take_wire_field(
                    &mut preprocessed,
                    "generate",
                    "width",
                    &[],
                )?;
                let height = strassen_model::prepare::take_wire_field(
                    &mut preprocessed,
                    "generate",
                    "height",
                    &[],
                )?;
                let parsed = GenerateInput::from_wire_value(preprocessed)?;
                normalize_generate_inputs(parsed, raw_obj, width, height)?
            }
            "image" => {
                let parsed = ImageInput::from_wire_value(preprocessed)?;
                let ImageInputFields {
                    prompt,
                    image,
                    strength,
                    control,
                    reference_strength,
                    aspect_ratio,
                    megapixels,
                    negative_prompt,
                    seed,
                    edit_frame,
                } = parsed.into_fields();
                let explicit_mp = raw_obj
                    .and_then(|o| o.get("megapixels"))
                    .filter(|v| !v.is_null())
                    .map(|_| megapixels as f64);
                normalize_sdxl_request(
                    ep,
                    raw_obj,
                    prompt,
                    negative_prompt,
                    aspect_ratio,
                    explicit_mp,
                    None,
                    None,
                    seed,
                    None,
                    None,
                    None,
                    image,
                    strength,
                    reference_strength,
                    control,
                    false,
                    edit_frame,
                )?
            }
            "upscale" => {
                let parsed = UpscaleInput::from_wire_value(preprocessed)?;
                let UpscaleInputFields {
                    image,
                    megapixels,
                    denoise,
                    seed,
                } = parsed.into_fields();
                normalize_sdxl_request(
                    ep,
                    raw_obj,
                    PromptInput::default(),
                    None,
                    None,
                    Some(megapixels as f64),
                    None,
                    None,
                    seed,
                    None,
                    None,
                    None,
                    Some(image),
                    denoise,
                    f64::from(SDXL_DEFAULT_REFERENCE_STRENGTH),
                    Vec::new(),
                    true,
                    None,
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
            features,
            geometry: Some(geometry),
            adjustments,
            turbo,
            ..PreparedInvocation::new(normalized.entrypoint.clone(), normalized)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedSdxlRequest>()?;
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
        let req = normalize_generate_inputs(inputs, None, None, None)?;
        let mut prepared = PreparedInvocation::new("generate", req);
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedSdxlRequest>()?)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::ResolvedStagedMedia;
    use serde_json::json;
    use strassen::SmArch;
    use strassen::adapter::InferenceProfile;
    use strassen::diffusion::{CfgArgs, cfg_blend_f32_or_bf16};
    use strassen_model::LocalRunHarness;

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
    fn shared_ddim_noise_keeps_wrapping_seed_and_step_index() {
        assert_eq!(ddim_step_seed(42, 0), 0xb4723fdbff1d412b);
        assert_eq!(ddim_step_seed(42, 4), 0xb1d35d9072b0d80f);
        assert_eq!(ddim_step_seed(u64::MAX, 9), 0xdb3b5089a1a67d25);
    }

    #[test]
    fn sdxl_plugin_spec_parity() {
        let plugin = SdxlPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/sdxl");
        assert_eq!(spec.family, "sdxl");
        let ep_names: Vec<&str> = spec.entrypoints.iter().map(|e| e.name).collect();
        assert!(ep_names.contains(&"generate"));
        assert!(ep_names.contains(&"image"));
        assert!(ep_names.contains(&"upscale"));
        assert_eq!(GenerateInput::ENTRYPOINT, "generate");
        assert_eq!(ImageInput::ENTRYPOINT, "image");
        assert_eq!(UpscaleInput::ENTRYPOINT, "upscale");
    }

    #[test]
    fn sdxl_plugin_refuses_unsupported_policies_and_honors_cancellation() {
        let plugin = SdxlPlugin::new();
        let meta = PrepareMeta::default();

        // Fast profile on Sm89 selects Int8Mma -> refused loudly before touching weights.
        let mut h_fast = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        h_fast.profile = InferenceProfile::Fast;
        let prep = plugin
            .prepare("generate", json!({"prompt": "alpine lake"}), &meta)
            .unwrap();
        let mut ctx = h_fast.ctx().unwrap();
        let err = plugin.run_prepared(&mut ctx, prep).unwrap_err();
        assert!(
            matches!(err, ModelError::Strassen(strassen::Error::Unsupported(_))),
            "expected Unsupported for Fast profile on Sm89, got {err:?}"
        );

        // Explicit AttentionBackend::Int8Mma -> refused loudly.
        let mut h_attn = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        h_attn.attention_backend = Some(AttentionBackend::Int8Mma);
        let prep = plugin
            .prepare("generate", json!({"prompt": "alpine lake"}), &meta)
            .unwrap();
        let mut ctx = h_attn.ctx().unwrap();
        assert!(matches!(
            plugin.run_prepared(&mut ctx, prep),
            Err(ModelError::Strassen(strassen::Error::Unsupported(_)))
        ));

        // Forced INT8 quant policy -> refused loudly.
        let mut h_quant = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        let prep = plugin
            .prepare("generate", json!({"prompt": "alpine lake"}), &meta)
            .unwrap();
        let mut ctx = h_quant
            .ctx()
            .unwrap()
            .with_policies(InferenceProfile::Quality, None, QuantPolicy::force_int8());
        assert!(matches!(
            plugin.run_prepared(&mut ctx, prep),
            Err(ModelError::Strassen(strassen::Error::Unsupported(_)))
        ));

        // Quality on Sm89 and Fast on Sm90 pass the policy check!
        let mut h_ok = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        let ctx_ok = h_ok
            .ctx()
            .unwrap()
            .with_policies(InferenceProfile::Quality, None, QuantPolicy::force_bf16());
        assert!(require_exact_dense_policies(&ctx_ok, "sdxl").is_ok());

        let mut h_sm90 = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm90));
        h_sm90.profile = InferenceProfile::Fast;
        assert!(require_exact_dense_policies(&h_sm90.ctx().unwrap(), "sdxl").is_ok());

        // Pre-cancelled token returns ModelError::Cancelled immediately.
        let mut h_cancel = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        h_cancel
            .cancel
            .store(true, std::sync::atomic::Ordering::Release);
        let prep = plugin
            .prepare("generate", json!({"prompt": "alpine lake"}), &meta)
            .unwrap();
        let mut ctx = h_cancel.ctx().unwrap();
        assert!(matches!(
            plugin.run_prepared(&mut ctx, prep),
            Err(ModelError::Cancelled)
        ));
    }

    #[test]
    fn sdxl_named_cfg_args_matches_exact_cfg_formula() {
        let engine = Engine::cpu(SmArch::Sm90);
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
        assert_eq!(ctx.to_host_f32(&out).unwrap(), vec![15.0, -13.0, 14.0, 29.0]);
    }

    #[test]
    fn sdxl_request_validates_scheduler_and_strength() {
        assert_eq!(
            SdxlSchedulerKind::parse("dpmpp_2m_karras").unwrap(),
            SdxlSchedulerKind::Dpmpp2mKarras
        );
        let req = prepare_sdxl("generate", &json!({ "strength": 0.65 }), None).unwrap();
        assert_eq!(req.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert!((req.strength - 0.65).abs() < 1e-6);
        assert!(prepare_sdxl("generate", &json!({ "strength": 1.5 }), None).is_err());
        assert!(
            prepare_sdxl("generate", &json!({ "scheduler": "dpmpp_2m_karras" }), None).is_err()
        );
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
        .expect("CLIP BPE tokenizer_1 must load");

        let mut assets_2: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        assets_2.insert("tokenizer_2/vocab.json", vocab);
        assets_2.insert("tokenizer_2/merges.txt", merges);
        assets_2.insert("tokenizer_2/special_tokens_map.json", special_2);

        let names_2: Vec<&str> = assets_2.keys().copied().collect();
        let tok2 = load_clip_tokenizer_from_assets(&names_2, "tokenizer_2", |k| {
            assets_2.get(k).cloned()
        })
        .expect("CLIP BPE tokenizer_2 must load");

        let pair = SdxlClipTokenizerPair::from_tokenizers(tok1, tok2)
            .with_max_len(8)
            .unwrap();
        let enc = pair.encode("a cat");
        assert_eq!(enc.input_ids_1, vec![49406, 1, 6, 49407, 49407, 49407, 49407, 49407]);
        assert_eq!(enc.input_ids_2, vec![49406, 1, 6, 49407, 0, 0, 0, 0]);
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
        assert!(prepare_sdxl("generate", &json!({ "output_format": "png" }), Some(&staged)).is_err());

        let up_def =
            prepare_sdxl("upscale", &json!({"image": {"file": "in2"}}), Some(&staged)).unwrap();
        assert!(up_def.upscale);
        assert!((up_def.strength - 0.2).abs() < 1e-6);
        assert!(up_def.init_image.is_some());
        assert_eq!(up_def.prompt, SDXL_UPSCALE_PROMPT);
        assert_eq!(up_def.negative_prompt, SDXL_UPSCALE_NEGATIVE);

        let up_custom = prepare_sdxl(
            "upscale",
            &json!({"image": {"file": "in2"}, "denoise": 0.35}),
            Some(&staged),
        )
        .unwrap();
        assert!((up_custom.strength - 0.35).abs() < 1e-6);
        assert!(
            prepare_sdxl(
                "upscale",
                &json!({"image": {"file": "in2"}, "prompt": "crisp macro photography"}),
                Some(&staged),
            )
            .is_err()
        );

        let rich = prepare_sdxl(
            "image",
            &json!({
                "prompt": {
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
        let store = Store::shared(dir.path()).unwrap();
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
        .expect("IP-Adapter Plus must be selected");
        assert_eq!(found.resampler_prefix.as_deref(), Some("image_proj"));
        assert_eq!(found.attn_prefix.as_deref(), Some("ip_adapter"));

        let err = discover_sdxl_ip_adapter_checkpoints(&[
            Arc::clone(&vision_ck),
            Arc::clone(&faceid_ck),
        ])
        .unwrap_err();
        assert!(err.to_string().contains("FaceID") && err.to_string().contains("IP-Adapter Plus"));
        assert!(!err.to_string().contains("Owner decision") && !err.to_string().contains("2026-"));
    }

    #[test]
    fn sdxl_default_dpmpp_scheduler_megapixels_aspect_preservation_and_retired_option_refusal() {
        let default_req = prepare_sdxl("generate", &json!({"prompt": "alpine lake"}), None).unwrap();
        assert_eq!(default_req.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert_eq!(default_req.scheduler.default_steps(), 30);

        assert_eq!(SdxlSchedulerKind::parse("euler").unwrap(), SdxlSchedulerKind::Euler);
        assert_eq!(SdxlSchedulerKind::Euler.default_steps(), 20);
        assert_eq!(SdxlSchedulerKind::parse("ddim").unwrap(), SdxlSchedulerKind::Ddim);
        assert_eq!(SdxlSchedulerKind::Ddim.default_steps(), 30);

        assert_eq!(
            prepare_sdxl("generate", &json!({"prompt": "alpine lake", "hidiffusion": false}), None)
                .unwrap()
                .hidiffusion,
            Some(false)
        );
        assert_eq!(
            prepare_sdxl("generate", &json!({"prompt": "alpine lake", "hidiffusion": true}), None)
                .unwrap()
                .hidiffusion,
            Some(true)
        );
        assert_eq!(
            prepare_sdxl("generate", &json!({"prompt": "alpine lake", "hidiffusion": null}), None)
                .unwrap()
                .hidiffusion,
            None
        );
        assert!(
            prepare_sdxl("generate", &json!({"prompt": "alpine lake", "hidiffusion": "yes"}), None)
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
            let i2i = prepare_sdxl(ep, &json!({"prompt": "oil painting", "image": "wide_img"}), None)
                .unwrap();
            assert!(!i2i.upscale);
            assert!(!i2i.explicit_dimensions);
            let (w16, h16) = resolve_sdxl_input_dimensions(&i2i, Some((1280, 720))).unwrap();
            assert_eq!((w16, h16), (2752, 1536));
            let (w34, h34) = resolve_sdxl_input_dimensions(&i2i, Some((600, 800))).unwrap();
            assert!(h34 > w34 && w34 % 64 == 0 && h34 % 64 == 0);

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
        assert!(up_w16 > up_h16 && up_w16 % 64 == 0 && up_h16 % 64 == 0);
        assert!(u64::from(up_w16) * u64::from(up_h16) >= 7_500_000);

        let gen_explicit = prepare_sdxl(
            "generate",
            &json!({"image": "wide_img", "aspect_ratio": "1:1", "megapixels": 8}),
            None,
        )
        .unwrap();
        assert_eq!(
            resolve_sdxl_input_dimensions(&gen_explicit, Some((1280, 720))).unwrap(),
            (2880, 2880)
        );
        assert!(
            prepare_sdxl("upscale", &json!({"image": "wide_img", "aspect_ratio": "1:1"}), None)
                .is_err()
        );
    }

    #[test]
    fn sdxl_detect_prediction_type_reads_scheduler_config_and_assets() {
        use tensorfs::format::{ClassRef, Component, Config, Header};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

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
        assert!(w > h && w % SDXL_LATENT_SCALE == 0 && h % SDXL_LATENT_SCALE == 0);

        let mut mask_gray = vec![255u8; 64 * 32];
        for y in 0..32 {
            for x in 16..48 {
                mask_gray[y * 64 + x] = 0;
            }
        }
        let masks = build_sdxl_outpaint_inpaint_masks(&mask_gray, 64, 32).unwrap();
        assert_eq!((masks.lat_width, masks.lat_height), (8, 4));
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
    fn sdxl_session_releases_vae_scratch_and_tiles_2048_under_16gib() {
        const GIB: u64 = 1024 * 1024 * 1024;

        // 1. Compile-time structural guard: `SdxlWarmState` must NOT hold a persistent `vae_ctx`.
        fn _assert_warm_state_has_no_persistent_vae_ctx(c: SdxlWarmState) {
            let SdxlWarmState {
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
            } = c;
        }
        let _ = _assert_warm_state_has_no_persistent_vae_ctx;

        // 2. Tiled VAE decode activates for > 1024x1024 under <= 20 GiB VRAM while keeping
        //    full-frame decode for <= 1024x1024, > 20 GiB GPUs, and CPU (usable == 0).
        let tile_2048_16g = select_sdxl_vae_tile_config(2048, 2048, 16 * GIB);
        assert_eq!((tile_2048_16g.tile_latent_size, tile_2048_16g.overlap_latents), (128, 16));
        let tile_2048_15g = select_sdxl_vae_tile_config(2048, 2048, 15 * GIB);
        assert_eq!((tile_2048_15g.tile_latent_size, tile_2048_15g.overlap_latents), (128, 16));
        let tile_2048_6g = select_sdxl_vae_tile_config(2048, 2048, 6 * GIB);
        assert_eq!((tile_2048_6g.tile_latent_size, tile_2048_6g.overlap_latents), (64, 16));
        assert_eq!(select_sdxl_vae_tile_config(1024, 1024, 16 * GIB), VaeTileConfig::full());
        assert_eq!(select_sdxl_vae_tile_config(2048, 2048, 24 * GIB), VaeTileConfig::full());
        assert_eq!(select_sdxl_vae_tile_config(2048, 2048, 0), VaeTileConfig::full());

        // 3. Local Phase 4 `dec_ctx` releases 100% of its scratch slabs immediately on drop.
        let engine = Engine::cpu(SmArch::Sm89);
        assert_eq!(engine.ephemeral_vram_bytes(), 0);
        {
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
            assert!(engine.ephemeral_vram_bytes() >= 8 * 1024 * 1024);
            drop(dec_ctx);
        }
        assert_eq!(engine.ephemeral_vram_bytes(), 0);
    }
}
