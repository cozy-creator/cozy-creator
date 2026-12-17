//! Real prompt-conditioned SDXL handler (`xs-238` Track E).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Sdxl` execution directly to:
//! - [`sdxl::clip::SdxlPromptEncoder`] (Dual CLIP ViT-L + OpenCLIP ViT-bigG + exact zero-uncond CFG)
//! - [`sdxl::scheduler::DpmSolverMultistepScheduler`] (30-step DPM++ 2M Karras + img2img `add_noise`)
//! - [`sdxl::vae::VaeEncoder`] (img2img latent encoding with `scaling_factor = 0.13025`)
//! - [`sdxl::vae::VaeDecoder::decode_tiled`] + [`sdxl::vae::check_finite_rgb`] integrity gate!

use std::collections::BTreeMap;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::io::Write;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::time::Instant;

#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::clip::{ClipTextConfig, ClipTextEncoder, SdxlClipTokenizerPair};
use sdxl::clip::{
    CLIP_1_PAD_TOKEN_ID, CLIP_2_PAD_TOKEN_ID, SdxlPromptEncoder, load_clip_bpe_tokenizer,
};
use sdxl::controlnet::{ControlNetUnionMode, looks_like_sdxl_controlnet_union};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::controlnet::{
    ControlNetCondition, ControlNetResiduals, ControlNetUnionConfig, ControlNetUnionModel,
    preprocess_control_inpaint_rgba_u8, preprocess_control_rgb_u8,
};
use sdxl::hidiffusion::{
    SDXL_HIDIFFUSION_DEFAULT_GUIDANCE, SDXL_HIDIFFUSION_DEFAULT_STEPS,
    SDXL_HIDIFFUSION_NATIVE_PIXELS, SDXL_HIDIFFUSION_NEGATIVE,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::hidiffusion::{HiDiffusionConfig, HiDiffusionStep};
use sdxl::inpaint::composite_inpaint_rgb_u8;
#[cfg(any(feature = "cuda", feature = "metal", test))]
use sdxl::inpaint::{PreparedInpaintMasks, SdxlInpaintConfig, prepare_inpaint_masks};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::inpaint::{
    blend_inpaint_latents_f32, inpaint_blend_dpmpp_step_f32, inpaint_blend_euler_step_f32,
};
use sdxl::ip_adapter::{looks_like_clip_vision_vit_h, reject_unsupported_ip_adapter_component};
#[cfg(any(feature = "cuda", feature = "metal", test))]
use sdxl::ip_adapter::{IpAdapterPlusEncoder, preprocess_clip_images_rgb_u8};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::ip_adapter::{
    ClipVisionConfig, ClipVisionEncoder, IpAdapterAttnWeights, IpAdapterScale, IpAdapterSteering,
    PerceiverResampler, PerceiverResamplerConfig,
};
#[cfg(test)]
use sdxl::png::{encode_png_rgb, f32_chw_to_rgb_u8};
use strassen_media::image::{f32_chw_to_rgba_u8, rgb8_to_rgba8, rgba8_to_nchw_neg1_1};
use sdxl::scheduler::{
    DpmSolverMultistepScheduler, PredictionType, SDXL_DPMPP_DEFAULT_STEPS,
    sdxl_pack_add_embedding_input_bf16, sdxl_time_ids,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::scheduler::{
    DdimScheduler, DdimSchedulerConfig, DpmSolverMultistepConfig, SdxlSchedulerConfig,
    build_sdxl_schedule, euler_discrete_step_f32, scale_model_input_factor,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::vae::VaeConfig;
use sdxl::vae::{VaeDecoder, VaeEncoder, VaeTileConfig};
#[cfg(test)]
use sdxl::vae::check_finite_rgb;
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::SDXL_DEFAULT_TEXT_TOKENS;
use sdxl::SDXL_LATENT_SCALE;
use serde_json::Value;
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
#[cfg(any(feature = "cuda", feature = "metal", test))]
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::internal::tokenizer::Tokenizer;
#[cfg(any(feature = "cuda", feature = "metal"))]
use strassen::nn;
use strassen::tensor::{Layout, Tensor};
#[cfg(any(feature = "cuda", feature = "metal"))]
use strassen::weights::WeightLoader;
use strassen::{Error, Result};
use tensorfs::store::Checkpoint;

use crate::edit_frame::EditFrame;
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::edit_frame::{PreparedEditFrame, prepare_edit_frame, resolve_effective_edit_frame};
use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_image_face_identity_post_pass_rgba8,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, apply_rgb_postprocess_to_rgba8, encode_rgba_with_format,
    maybe_preserve_edit_rgba8, parse_reference_role_field, record_edit_reference_index,
};
use crate::minimax_h3_app::MediaSource;
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{ConstructionWarmCache, WarmRunner};

/// Substitute `<key>` Calcifer mention tags for SDXL reference images before CLIP text encoding:
/// replaces each `<key>` with `reference_descriptions[key].trim()` when non-empty, or `""`
/// otherwise, and collapses whitespace (matching `packages/sdxl/sdxl/__init__.py:630-641`).
pub fn substitute_sdxl_prompt_mentions(
    prompt: &str,
    reference_keys: &[String],
    reference_descriptions: &BTreeMap<String, String>,
) -> String {
    if reference_keys.is_empty() && reference_descriptions.is_empty() {
        return prompt.to_owned();
    }
    if !prompt.contains('<') {
        return prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let mut key_map: BTreeMap<&str, &str> = BTreeMap::new();
    for key in reference_keys {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            let replacement = reference_descriptions
                .get(key)
                .or_else(|| reference_descriptions.get(trimmed))
                .map(|s| s.trim())
                .unwrap_or("");
            key_map.insert(trimmed, replacement);
        }
    }
    for (key, desc) in reference_descriptions {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            key_map.entry(trimmed).or_insert(desc.trim());
        }
    }
    // Single-pass replacement so a description containing `<other>` is never double-substituted.
    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('>') {
            let candidate = &after_open[..close];
            if let Some(&replacement) = key_map.get(candidate) {
                out.push_str(replacement);
                rest = &after_open[close + 1..];
                continue;
            }
        }
        out.push('<');
        rest = after_open;
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strip `<key>` Calcifer mention tags for SDXL reference images before CLIP text encoding
/// (equivalent to [`substitute_sdxl_prompt_mentions`] with empty descriptions).
pub fn strip_sdxl_prompt_mentions(prompt: &str, reference_keys: &[String]) -> String {
    substitute_sdxl_prompt_mentions(prompt, reference_keys, &BTreeMap::new())
}

/// Default positive prompt for `sdxl/upscale` when caller omits `prompt`
/// (matching `packages/origin/rc/0.28.0:sdxl/sdxl/__init__.py:920`).
pub const SDXL_UPSCALE_PROMPT: &str = "a high quality, highly detailed, sharp picture";
/// Default negative prompt for `sdxl/upscale` when caller omits `negative_prompt`
/// (matching `packages/origin/rc/0.28.0:sdxl/sdxl/__init__.py:921`).
pub const SDXL_UPSCALE_NEGATIVE: &str = "blurry, lowres, jpeg artifacts, noise, out of focus";

/// Resolve the final `(prompt, negative_prompt)` strings fed to Dual-CLIP:
/// 1. Substitutes `<key>` reference mentions with `reference.description.trim()` (or `""`).
/// 2. On `sdxl/upscale`, injects production [`SDXL_UPSCALE_PROMPT`] / [`SDXL_UPSCALE_NEGATIVE`]
///    when the caller left them blank (matching `packages/sdxl/sdxl/__init__.py:920-921,947-948`).
pub fn resolve_sdxl_effective_prompts(
    prompt: &str,
    negative_prompt: &str,
    extras: &SdxlRequestExtras,
) -> (String, String) {
    let mut pos = substitute_sdxl_prompt_mentions(
        prompt,
        &extras.reference_keys,
        &extras.reference_descriptions,
    );
    let mut neg = negative_prompt.to_owned();
    if extras.upscale {
        if pos.trim().is_empty() {
            pos = SDXL_UPSCALE_PROMPT.to_owned();
        }
        if neg.trim().is_empty() {
            neg = SDXL_UPSCALE_NEGATIVE.to_owned();
        }
    }
    (pos, neg)
}

/// Default img2img strength matching `crates/api/builtins/sdxl.json` (`0.9`).
pub const SDXL_DEFAULT_STRENGTH: f64 = 0.9;
/// Default `upscale` entrypoint denoise strength matching `sdxl.json` (`0.2`).
pub const SDXL_DEFAULT_UPSCALE_DENOISE: f64 = 0.2;
/// Default IP-Adapter Plus reference strength matching `sdxl.json` (`0.4`).
pub const SDXL_DEFAULT_REFERENCE_STRENGTH: f32 = 0.4;
/// Maximum number of IP-Adapter reference images accepted by SDXL.
pub const SDXL_MAX_REFERENCES: usize = 8;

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
/// `scheduler` component (`scheduler_config.json`) or fallback metadata, so v-prediction
/// community SDXL checkpoints (e.g. NoobAI-XL v-pred) automatically use `VPrediction`.
pub fn detect_sdxl_prediction_type(
    primary_checkpoint: &Checkpoint,
    all_checkpoints: &[Arc<Checkpoint>],
) -> PredictionType {
    let inspect_checkpoint = |ck: &Checkpoint| -> Option<PredictionType> {
        let hdr = ck.header();
        // 1. Prefer dedicated `scheduler` component (or any component backed by `scheduler_config.json`).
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
                if asset_name == "scheduler_config.json"
                    || asset_name.ends_with("/scheduler_config.json")
                {
                    if let Ok(bytes) = ck.asset(&comp.name, asset_name)
                        && let Some(pt) = prediction_type_from_json_bytes(&bytes)
                    {
                        return Some(pt);
                    }
                }
            }
        }
        // 2. Fallback: raw `scheduler_config.json` asset stored under any component.
        for comp in hdr.components() {
            for asset_name in comp.assets.keys() {
                if asset_name == "scheduler_config.json"
                    || asset_name.ends_with("/scheduler_config.json")
                {
                    if let Ok(bytes) = ck.asset(&comp.name, asset_name)
                        && let Some(pt) = prediction_type_from_json_bytes(&bytes)
                    {
                        return Some(pt);
                    }
                }
            }
        }
        // 3. Fallback: `unet` component config (e.g. `modelspec.prediction_type`).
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

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on SDXL's 64-pixel grid (`64..=4096` px sides; up to `16 MiP` for `1:1` and `8 MiP` otherwise,
/// matching `packages/sdxl/sdxl/__init__.py:91-93`).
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

/// SDXL sampling scheduler choice parsed from the request payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdxlSchedulerKind {
    /// Diffusers `DPMSolverMultistepScheduler` (2nd-order DPM++ 2M Karras, 30 steps default;
    /// matches production `packages/origin/rc/0.28.0:sdxl/sdxl/__init__.py:312,612`).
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
            Self::Euler | Self::EulerKarras => sdxl::scheduler::SDXL_DEFAULT_STEPS,
        }
    }
}

/// One parsed SDXL ControlNet Union conditioning entry (`control: [{image, kind, strength}]`).
#[derive(Debug, Clone)]
pub struct SdxlControlInput {
    pub image: ImageInputSource,
    pub mode: ControlNetUnionMode,
    pub strength: f32,
}

/// SDXL-specific request extensions (`scheduler`, `hidiffusion`, img2img `init_image` +
/// `strength`/`denoise`, IP-Adapter Plus `reference_images` + `reference_strength`, and
/// ControlNet Union `controls`).
#[derive(Debug, Clone)]
pub struct SdxlRequestExtras {
    pub scheduler: SdxlSchedulerKind,
    pub init_image: Option<MediaSource>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present on a
    /// non-`upscale` run. Routes into `init_image` when no explicit `init_image` was supplied and
    /// applies shared smart pixel preservation when no explicit inpaint mask was supplied.
    pub has_edit_target: bool,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
    pub strength: f64,
    pub reference_images: Vec<ImageInputSource>,
    pub reference_keys: Vec<String>,
    pub reference_descriptions: BTreeMap<String, String>,
    pub reference_strength: f32,
    pub controls: Vec<SdxlControlInput>,
    pub upscale: bool,
    /// Optional target output area in binary megapixels (`1024²`), defaulting to `4.0` on
    /// `generate`/`image` and `8.0` on `upscale`.
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    pub output_format: ImageFormat,
    /// Explicit HiDiffusion override (`Some(true)` force-enable, `Some(false)` force-disable,
    /// `None` auto-enable when output area exceeds `1.5 MP` on non-upscale, non-ControlNet runs).
    pub hidiffusion: Option<bool>,
    /// Whether the caller explicitly specified `scheduler`.
    pub explicit_scheduler: bool,
    /// Whether the caller explicitly specified `guidance` or `guidance_scale`.
    pub explicit_guidance: bool,
    /// Whether the caller explicitly specified `steps` or `num_inference_steps`.
    pub explicit_steps: bool,
}

impl Default for SdxlRequestExtras {
    fn default() -> Self {
        Self {
            scheduler: SdxlSchedulerKind::Dpmpp2mKarras,
            init_image: None,
            has_edit_target: false,
            edit_frame: None,
            face_identity: FaceIdentityMode::Off,
            strength: SDXL_DEFAULT_STRENGTH,
            reference_images: Vec::new(),
            reference_keys: Vec::new(),
            reference_descriptions: BTreeMap::new(),
            reference_strength: SDXL_DEFAULT_REFERENCE_STRENGTH,
            controls: Vec::new(),
            upscale: false,
            megapixels: None,
            explicit_dimensions: true,
            output_format: ImageFormat::Webp,
            hidiffusion: None,
            explicit_scheduler: false,
            explicit_guidance: false,
            explicit_steps: false,
        }
    }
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

/// Resolve whether HiDiffusion (RAU-Net + MSW-MSA + DDIM `eta = 1.0`) applies to an SDXL request
/// and compute the effective scheduler, step count, guidance scale, and negative prompt.
///
/// Auto-enables when `!extras.upscale && !has_active_controls` and
/// `extras.hidiffusion.unwrap_or(width * height > SDXL_HIDIFFUSION_NATIVE_PIXELS)`.
pub fn resolve_sdxl_hidiffusion(
    width: u32,
    height: u32,
    base_steps: usize,
    base_guidance: f32,
    base_negative_prompt: &str,
    extras: &SdxlRequestExtras,
) -> ResolvedSdxlHiDiffusion {
    let has_active_controls = extras.controls.iter().any(|c| c.strength > 0.0);
    let pixels = u64::from(width) * u64::from(height);
    let applied = !extras.upscale
        && !has_active_controls
        && extras
            .hidiffusion
            .unwrap_or(pixels > SDXL_HIDIFFUSION_NATIVE_PIXELS);
    if !applied {
        return ResolvedSdxlHiDiffusion {
            applied: false,
            scheduler: extras.scheduler,
            steps: base_steps,
            guidance_scale: base_guidance,
            negative_prompt: base_negative_prompt.to_owned(),
        };
    }
    let scheduler = if extras.explicit_scheduler {
        extras.scheduler
    } else {
        SdxlSchedulerKind::Ddim
    };
    let steps = if extras.explicit_steps {
        base_steps
    } else {
        SDXL_HIDIFFUSION_DEFAULT_STEPS
    };
    let guidance_scale = if extras.explicit_guidance {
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

/// Preserve the input image's (or active control map's) aspect ratio on `generate`, `image`, and
/// `upscale` when `width`, `height`, and `aspect_ratio` were omitted
/// (matching `packages/origin/rc/0.28.0:sdxl/sdxl/__init__.py:772-775`, with Owner decision
/// 2026-12-13 defaulting `generate`/`image` to `4.0 MP` and keeping `upscale` at `8.0 MP`).
pub fn resolve_sdxl_input_dimensions(
    params_w: u32,
    params_h: u32,
    extras: &SdxlRequestExtras,
    src_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if !extras.explicit_dimensions
        && let Some((sw, sh)) = src_dims
    {
        let (fw, fh) = if extras.upscale {
            (sw, sh)
        } else {
            extras
                .edit_frame
                .map_or((sw, sh), |f| f.framed_dimensions(sw, sh))
        };
        let default_mp = if extras.upscale { 8.0 } else { 4.0 };
        return resolve_sdxl_size(fw, fh, extras.megapixels.unwrap_or(default_mp));
    }
    Ok((params_w, params_h))
}

/// Backwards-compatible alias for [`resolve_sdxl_input_dimensions`].
pub fn resolve_sdxl_upscale_dimensions(
    params_w: u32,
    params_h: u32,
    extras: &SdxlRequestExtras,
    src_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    resolve_sdxl_input_dimensions(params_w, params_h, extras, src_dims)
}

impl SdxlRequestExtras {
    /// Parse SDXL-specific fields from a request payload (defaulting entrypoint to `generate`).
    pub fn from_payload(
        payload: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        Self::from_payload_with_entrypoint(payload, "", inputs_map)
    }

    /// Parse SDXL-specific fields (`scheduler`, `image`/`init_image`, `strength`/`denoise`,
    /// `prompt.references`/`instructions.references`, `reference_strength`, `control: [{image, kind, strength}]`)
    /// honoring entrypoint defaults (`upscale` defaults `denoise` to `0.2`, `generate`/`image` default `strength` to `0.9`).
    pub fn from_payload_with_entrypoint(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        // Owner decision (2026-12-07 & 2026-12-13) & Rule 2: fail loudly on retired FaceID /
        // FaceLoRA keys while accepting `hidiffusion`.
        sdxl::options::validate_sdxl_request_options(payload).map_err(|e| e.to_string())?;
        let ep_upscale = entrypoint.to_ascii_lowercase().contains("upscale");
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                strength: if ep_upscale {
                    SDXL_DEFAULT_UPSCALE_DENOISE
                } else {
                    SDXL_DEFAULT_STRENGTH
                },
                upscale: ep_upscale,
                megapixels: ep_upscale.then_some(8.0),
                explicit_dimensions: false,
                ..Self::default()
            });
        };
        let upscale = ep_upscale
            || obj
                .get("upscale")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let explicit_scheduler = obj
            .get("scheduler")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let scheduler = match obj.get("scheduler").and_then(Value::as_str) {
            Some(s) => SdxlSchedulerKind::parse(s)?,
            None => SdxlSchedulerKind::Dpmpp2mKarras,
        };
        let hidiffusion = match obj.get("hidiffusion") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_bool()
                    .ok_or_else(|| "SDXL `hidiffusion` must be a boolean or null".to_owned())?,
            ),
        };
        let explicit_guidance = obj
            .get("guidance")
            .or_else(|| obj.get("guidance_scale"))
            .is_some_and(|v| !v.is_null());
        let explicit_steps = obj
            .get("num_inference_steps")
            .or_else(|| obj.get("steps"))
            .is_some_and(|v| !v.is_null());
        let default_strength = if upscale {
            SDXL_DEFAULT_UPSCALE_DENOISE
        } else {
            SDXL_DEFAULT_STRENGTH
        };
        let strength = match obj
            .get("denoise")
            .filter(|v| !v.is_null())
            .or_else(|| obj.get("strength").filter(|v| !v.is_null()))
        {
            None => default_strength,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`strength`/`denoise` must be a number in (0.0, 1.0]".to_owned())?;
                if !s.is_finite() || s <= 0.0 || s > 1.0 {
                    return Err(format!(
                        "`strength`/`denoise` ({s}) must be finite and in (0.0, 1.0]"
                    ));
                }
                s
            }
        };
        let reference_strength = match obj.get("reference_strength").filter(|v| !v.is_null()) {
            None => SDXL_DEFAULT_REFERENCE_STRENGTH,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| "`reference_strength` must be a number in [0.0, 2.0]".to_owned())?
                    as f32;
                if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                    return Err(format!(
                        "`reference_strength` ({s}) must be finite and in [0.0, 2.0]"
                    ));
                }
                s
            }
        };
        let mut init_image = obj
            .get("init_image")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
            .map(|v| parse_sdxl_init_image(v, inputs_map))
            .transpose()?;

        let mut reference_images = Vec::new();
        let mut reference_keys = Vec::new();
        let mut found_edit_target = false;
        let extracted = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        let mut reference_descriptions = extracted.reference_descriptions;
        let edit_idx = extracted.edit_reference_index;
        for (idx, (key, src)) in extracted.image_references.into_iter().enumerate() {
            reference_keys.push(key);
            if edit_idx == Some(idx) {
                found_edit_target = true;
                // Route `<edit:name>` directly into `init_image` when none was supplied, and
                // unconditionally keep it out of IP-Adapter `reference_images` (even when `image`/
                // `init_image` was also provided, e.g. `cozy-eval` Track 3) while keeping its key
                // in `reference_keys` so `<name>` is still stripped before CLIP text encoding.
                if init_image.is_none() {
                    init_image = Some(image_input_source_to_media_source(src));
                }
                continue;
            }
            reference_images.push(src);
        }
        if reference_images.is_empty()
            && !found_edit_target
            && let Some(arr_val) = obj
                .get("reference_images")
                .or_else(|| obj.get("references"))
                .or_else(|| obj.get("pictures"))
                .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "SDXL `reference_images` must be a JSON array".to_owned())?;
            let mut top_edit_idx: Option<usize> = None;
            let mut top_items = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                record_edit_reference_index(&mut top_edit_idx, i, role)?;
                let key = item
                    .as_object()
                    .and_then(|m| {
                        m.get("key")
                            .or_else(|| m.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_owned();
                if let Some(desc) = item
                    .as_object()
                    .and_then(|m| m.get("description").and_then(Value::as_str))
                    && !key.is_empty()
                {
                    reference_descriptions.insert(key.clone(), desc.to_owned());
                }
                let src = ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("reference_images[{i}]"),
                )?;
                top_items.push((key, src));
            }
            for (idx, (key, src)) in top_items.into_iter().enumerate() {
                reference_keys.push(key);
                if top_edit_idx == Some(idx) {
                    found_edit_target = true;
                    if init_image.is_none() {
                        init_image = Some(image_input_source_to_media_source(src));
                    }
                    continue;
                }
                reference_images.push(src);
            }
        }
        let has_edit_target = !upscale && found_edit_target;
        if reference_images.len() > SDXL_MAX_REFERENCES {
            return Err(format!(
                "SDXL supports at most {SDXL_MAX_REFERENCES} reference images (got {})",
                reference_images.len()
            ));
        }

        let mut controls = Vec::new();
        if let Some(ctrl_val) = obj.get("control").filter(|v| !v.is_null()) {
            let arr = ctrl_val
                .as_array()
                .ok_or_else(|| "SDXL `control` must be a JSON array".to_owned())?;
            for (idx, item) in arr.iter().enumerate() {
                let item_obj = item
                    .as_object()
                    .ok_or_else(|| format!("SDXL `control[{idx}]` must be a JSON object"))?;
                let kind_str = item_obj
                    .get("kind")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("SDXL `control[{idx}]` is missing `kind`"))?;
                let mode =
                    ControlNetUnionMode::parse(kind_str).map_err(|e| e.to_string())?;
                let c_strength = match item_obj.get("strength").filter(|v| !v.is_null()) {
                    Some(v) => {
                        let s = v.as_f64().ok_or_else(|| {
                            format!("SDXL `control[{idx}].strength` must be a number")
                        })? as f32;
                        if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                            return Err(format!(
                                "SDXL `control[{idx}].strength` ({s}) must be in [0.0, 2.0]"
                            ));
                        }
                        s
                    }
                    None => 1.0,
                };
                let img_val = item_obj
                    .get("image")
                    .filter(|v| !v.is_null())
                    .ok_or_else(|| format!("SDXL `control[{idx}]` is missing `image`"))?;
                let image = ImageInputSource::from_json(
                    img_val,
                    inputs_map,
                    &format!("control[{idx}].image"),
                )?;
                controls.push(SdxlControlInput {
                    image,
                    mode,
                    strength: c_strength,
                });
            }
        }

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => upscale.then_some(8.0),
            Some(v) => {
                let mp = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
                if !mp.is_finite() || mp <= 0.0 {
                    return Err(format!("`megapixels` ({mp}) must be finite and positive"));
                }
                Some(mp)
            }
        };
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null())
            || obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };
        let edit_frame = EditFrame::parse_field(obj)?;
        let face_identity = FaceIdentityMode::parse_field(obj)?;

        Ok(Self {
            scheduler,
            init_image,
            has_edit_target,
            edit_frame,
            face_identity,
            strength,
            reference_images,
            reference_keys,
            reference_descriptions,
            reference_strength,
            controls,
            upscale,
            megapixels,
            explicit_dimensions,
            output_format,
            hidiffusion,
            explicit_scheduler,
            explicit_guidance,
            explicit_steps,
        })
    }

    /// Resolve `init_image`, `reference_images`, and `controls[].image` asset references against
    /// Engine's `Invoke.inputs` path map.
    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Some(ref mut src) = self.init_image {
            src.resolve_inputs(inputs_map);
        }
        for r in &mut self.reference_images {
            r.resolve_inputs(inputs_map);
        }
        for c in &mut self.controls {
            c.image.resolve_inputs(inputs_map);
        }
    }
}

/// Discovered TensorFS checkpoints for SDXL IP-Adapter Plus (`ClipVisionEncoder` +
/// `PerceiverResampler` + 70-site `IpAdapterAttnWeights`).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct SdxlIpAdapterCheckpoints {
    pub(crate) vision_ck: Arc<Checkpoint>,
    pub(crate) vision_comp: String,
    pub(crate) resampler_ck: Arc<Checkpoint>,
    pub(crate) resampler_comp: String,
    pub(crate) resampler_prefix: Option<String>,
    pub(crate) attn_ck: Arc<Checkpoint>,
    pub(crate) attn_comp: String,
    pub(crate) attn_prefix: Option<String>,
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
/// ViT-H/14 checkpoints from `all_checkpoints`.
///
/// **Owner decision (2026-12-07):**
/// - Supports IP-Adapter Plus ONLY (`PerceiverResampler` + 70-site `to_k_ip`/`to_v_ip`).
/// - Cleanly ignores default `face_adapter`/`face_lora`/`faces`/`face_identity` slots bound by
///   `sdxl.json` alongside IP-Adapter Plus when a valid IP-Adapter Plus checkpoint is present!
/// - Refuses FaceID / FaceID-PlusV2 / FaceLoRA loudly via
///   [`sdxl::ip_adapter::reject_unsupported_ip_adapter_component`] if the user explicitly overrides
///   `ip_adapter` with a FaceID checkpoint (no valid IP-Adapter Plus present).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn discover_sdxl_ip_adapter_checkpoints(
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

            if is_resampler || is_attn || component_mentions_unsupported_face_adapter(comp) {
                if let Err(err) = reject_unsupported_ip_adapter_component(comp) {
                    if unsupported_err.is_none() {
                        unsupported_err = Some(err.to_string());
                    }
                    continue;
                }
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
        return Err(Error::Config(msg));
    }

    Ok(None)
}

/// Discover a bound SDXL ControlNet Union (`xinsir/controlnet-union-sdxl-promax`) checkpoint
/// from `all_checkpoints`.
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn discover_sdxl_controlnet_checkpoint(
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

fn parse_sdxl_init_image(
    val: &Value,
    inputs_map: &BTreeMap<String, PathBuf>,
) -> std::result::Result<MediaSource, String> {
    if let Some(s) = val.as_str() {
        let resolved = crate::media_io::resolve_media_input_path(
            std::path::Path::new(s),
            Some(inputs_map),
            None,
        );
        return Ok(MediaSource::Path(resolved));
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "`init_image`/`image` must be a path string or JSON object".to_owned())?;
    if let Some(b64) = obj.get("rgb_base64").and_then(Value::as_str) {
        let width = obj
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "inline `init_image` requires integer `width`".to_owned())?;
        let height = obj
            .get("height")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "inline `init_image` requires integer `height`".to_owned())?;
        let rgb = crate::llm_client::decode_base64(b64)
            .map_err(|e| format!("invalid `init_image.rgb_base64`: {e}"))?;
        let expected = (width as usize) * (height as usize) * 3;
        if rgb.len() != expected {
            return Err(format!(
                "`init_image` rgb_base64 bytes ({}) != {width}x{height}x3 ({expected})",
                rgb.len()
            ));
        }
        return Ok(MediaSource::InlineRgb { width, height, rgb });
    }
    let path_str = obj
        .get("input")
        .or_else(|| obj.get("path"))
        .or_else(|| obj.get("asset_ref"))
        .or_else(|| obj.get("sha256"))
        .or_else(|| obj.get("digest"))
        .or_else(|| obj.get("file"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            "`init_image` object requires `input`, `path`, `asset_ref`, `sha256`, `digest`, `file`, or `rgb_base64`".to_owned()
        })?;
    let resolved = crate::media_io::resolve_media_input_path(
        std::path::Path::new(path_str),
        Some(inputs_map),
        None,
    );
    Ok(MediaSource::Path(resolved))
}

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
) -> Result<SdxlHostConditioning> {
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

/// Discover dual CLIP towers (`text_encoder` + `text_encoder_2`) and tokenizers from loaded
/// checkpoints and build a live [`SdxlPromptEncoder`].
#[cfg(any(feature = "cuda", feature = "metal"))]
pub fn try_load_sdxl_prompt_encoder(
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
            Error::Config(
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
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    let cfg2 = ClipTextConfig::from_component(
        ck2.component("text_encoder_2")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    let w1 = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        ck1,
        "text_encoder",
        QuantPolicy::force_bf16(),
    )?;
    let w2 = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        ck2,
        "text_encoder_2",
        QuantPolicy::force_bf16(),
    )?;
    let enc1 = ClipTextEncoder::load(cfg1, &w1)?;
    let enc2 = ClipTextEncoder::load(cfg2, &w2)?;

    SdxlPromptEncoder::new(pair, enc1, enc2)
        .map(Some)
        .map_err(|e| Error::Config(e.to_string()))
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

/// Load a CLIP [`Tokenizer`] from a checkpoint component's assets:
/// 1. Prefers `tokenizer.json` (or `*/tokenizer.json`) when present.
/// 2. Falls back to standard HuggingFace CLIP BPE `vocab.json` + `merges.txt` (the layout stored
///    in TensorFS `stabilityai/sdxl` `tokenizer` and `tokenizer_2` components), reading `pad_token`
///    from `special_tokens_map.json` / `tokenizer_config.json` when present.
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

#[cfg(any(feature = "cuda", feature = "metal"))]
fn load_component_tokenizer(ck: &Checkpoint, comp_name: &str) -> Option<Tokenizer> {
    let comp = ck.header().component(comp_name)?;
    let names: Vec<&str> = comp.assets.keys().map(String::as_str).collect();
    load_clip_tokenizer_from_assets(&names, comp_name, |asset_name| {
        ck.asset(&comp.name, asset_name).ok()
    })
}

/// Convert interleaved RGB8 `[H, W, 3]` pixels into `[-1, 1]` NCHW FP32 `[1, 3, H, W]` for
/// [`sdxl::vae::VaeEncoder::encode_nchw`].
pub fn rgb8_to_nchw_neg1_1(rgb: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
    strassen_media::image::rgb8_to_nchw_neg1_1(rgb, width, height)
        .map_err(|e| Error::Config(e.to_string()))
}

/// Upload a 4D NCHW FP32 host tensor to the VAE's device using BF16 on CUDA (matching Strassen
/// CUDA `Conv2d`'s BF16 requirement) and F32 on CPU.
pub(crate) fn upload_nchw_for_vae(
    ctx: &StepCtx,
    data: &[f32],
    shape: [usize; 4],
) -> Result<Tensor> {
    let t = if ctx.engine().is_cuda() || ctx.engine().is_metal() {
        ctx.from_host_f32_as_bf16(data, shape)?
    } else {
        ctx.from_host_f32(data, shape)?
    };
    Ok(t.with_layout(Layout::Nchw))
}

/// Aspect-ratio-preserving center-crop + Lanczos-3 resize (`RoundingMode::HalfAwayFromZero`,
/// matching `PILImage.Resampling.LANCZOS`) for SDXL `img2img` and `upscale` inputs so non-square
/// images are never stretched or blurred.
pub fn center_crop_and_resize_rgb8(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Config("SDXL init_image dimensions overflow".into()))?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb.len() != expected {
        return Err(Error::Config(format!(
            "SDXL init_image invalid buffer: len={} for {src_w}x{src_h}x3 -> {dst_w}x{dst_h}",
            rgb.len()
        )));
    }

    let lhs = u64::from(src_w) * u64::from(dst_h);
    let rhs = u64::from(dst_w) * u64::from(src_h);
    let (crop_w, crop_h) = if lhs > rhs {
        // Source is wider than target aspect ratio -> crop width symmetrically.
        let cw = ((u64::from(src_h) * u64::from(dst_w) + u64::from(dst_h) / 2) / u64::from(dst_h))
            .clamp(1, u64::from(src_w)) as u32;
        (cw, src_h)
    } else if lhs < rhs {
        // Source is taller than target aspect ratio -> crop height symmetrically.
        let ch = ((u64::from(src_w) * u64::from(dst_h) + u64::from(dst_w) / 2) / u64::from(dst_w))
            .clamp(1, u64::from(src_h)) as u32;
        (src_w, ch)
    } else {
        (src_w, src_h)
    };

    let cropped = if crop_w != src_w || crop_h != src_h {
        strassen_media::resize::center_crop_rgb_u8(rgb, src_w, src_h, crop_w, crop_h)
            .map_err(|e| Error::Config(format!("SDXL init_image center-crop failed: {e}")))?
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
    .map_err(|e| Error::Config(format!("SDXL init_image resize failed: {e}")))
}

fn validate_and_log_encoded_latent(clean_f32: &[f32], width: u32, height: u32) -> Result<()> {
    strassen_media::image::check_finite_rgb(clean_f32)
        .map_err(|e| Error::Kernel(format!("SDXL img2img encoded latent: {e}")))?;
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

/// Encode an RGB8 `init_image` through [`VaeEncoder`] (`scaling_factor = 0.13025`) and forward-noise
/// to `start_step = sched.img2img_start_step(strength)` using [`DpmSolverMultistepScheduler::add_noise`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_sdxl_img2img_latent(
    vae_encoder: &VaeEncoder,
    ctx: &StepCtx,
    init_rgb: &[u8],
    init_w: u32,
    init_h: u32,
    target_w: u32,
    target_h: u32,
    noise_f32: &[f32],
    sched: &DpmSolverMultistepScheduler,
    strength: f64,
) -> Result<(Vec<f32>, usize)> {
    let resized = center_crop_and_resize_rgb8(init_rgb, init_w, init_h, target_w, target_h)?;
    let in_c = vae_encoder.config.in_channels as usize;
    let rgba = rgb8_to_rgba8(&resized);
    let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, target_w, target_h)
        .map_err(|e| Error::Config(e.to_string()))?;
    let img_tensor =
        upload_nchw_for_vae(ctx, &nchw, [1, in_c, target_h as usize, target_w as usize])?;
    let clean_t = vae_encoder.encode_nchw(ctx, &img_tensor, true)?;
    let clean_f32 = ctx.to_host_f32(&clean_t)?;
    validate_and_log_encoded_latent(&clean_f32, target_w, target_h)?;
    let start_step = sched.img2img_start_step(strength);
    let noisy = sched.add_noise(&clean_f32, noise_f32, start_step);
    Ok((noisy, start_step))
}

/// Convert an `edit_frame` grayscale outpaint mask (`0` = keep original overlap, `255` = generate
/// outpaint margin, already feathered along internal seams) into SDXL [`PreparedInpaintMasks`].
#[cfg(any(feature = "cuda", feature = "metal", test))]
pub(crate) fn build_sdxl_outpaint_inpaint_masks(
    mask_gray: &[u8],
    width: u32,
    height: u32,
) -> Result<PreparedInpaintMasks> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| Error::Config("SDXL outpaint mask dimensions overflow".into()))?;
    if mask_gray.len() != expected {
        return Err(Error::Config(format!(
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
    .map_err(|e| Error::Config(format!("SDXL outpaint mask prep failed: {e}")))
}

/// Convert a prompt-extracted [`ImageInputSource`] (`<edit:name>`) into SDXL's [`MediaSource`].
fn image_input_source_to_media_source(src: ImageInputSource) -> MediaSource {
    match src {
        ImageInputSource::Path(p) => MediaSource::Path(p),
        ImageInputSource::InlineRgb { width, height, rgb } => {
            MediaSource::InlineRgb { width, height, rgb }
        }
        ImageInputSource::InlineRgba {
            width,
            height,
            rgba,
        } => {
            let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
            for px in rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            MediaSource::InlineRgb { width, height, rgb }
        }
        ImageInputSource::InlineEncoded(bytes) => MediaSource::InlineBytes(bytes),
    }
}

/// Decode `[1, 4, H/8, W/8]` SDXL latents via [`VaeDecoder::decode_tiled`], run [`check_finite_rgb`],
/// optionally apply pixel-space feathered inpaint compositing or shared `<edit:name>` pixel
/// preservation, and encode RGB bytes in `output_format`!
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn decode_sdxl_latent_tiled_to_png_with_inpaint(
    vae_decoder: &VaeDecoder,
    ctx: &StepCtx,
    latent_f32: &[f32],
    width: u32,
    height: u32,
    tile: VaeTileConfig,
    inpaint_composite: Option<(&[u8], &[f32])>,
    edit_source: Option<&qwen_image_2::SourceImage>,
    face_identity: Option<(
        FaceIdentityMode,
        &[(u32, u32, Vec<u8>)],
        &FaceIdentityBindings,
    )>,
    output_format: ImageFormat,
) -> Result<Vec<u8>> {
    let h_lat = (height / SDXL_LATENT_SCALE) as usize;
    let w_lat = (width / SDXL_LATENT_SCALE) as usize;
    let vae_dtype = if ctx.engine().is_cuda() || ctx.engine().is_metal() {
        strassen::tensor::DType::Bf16
    } else {
        strassen::tensor::DType::F32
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
        .map_err(|e| Error::Kernel(e.to_string()))?;
    if let Some((orig_rgb, pixel_mask)) = inpaint_composite {
        rgba_u8 = apply_rgb_postprocess_to_rgba8(rgba_u8, |rgb| {
            composite_inpaint_rgb_u8(
                &rgb,
                orig_rgb,
                pixel_mask,
                width as usize,
                height as usize,
            )
            .map_err(|e| Error::Config(e.to_string()))
        })?;
    } else if edit_source.is_some() {
        rgba_u8 = maybe_preserve_edit_rgba8(edit_source, rgba_u8, width, height, "sdxl")?;
    }
    if let Some((mode, refs, bindings)) = face_identity {
        rgba_u8 = apply_image_face_identity_post_pass_rgba8(
            mode,
            rgba_u8,
            width,
            height,
            refs,
            bindings,
            Some(Arc::clone(ctx.engine())),
            "sdxl",
        )?;
    }
    encode_rgba_with_format(&rgba_u8, width, height, output_format)
}

/// Decode `[1, 4, H/8, W/8]` SDXL latents via [`VaeDecoder::decode_tiled`], run [`check_finite_rgb`],
/// and encode PNG RGB bytes!
pub fn decode_sdxl_latent_tiled_to_png(
    vae_decoder: &VaeDecoder,
    ctx: &StepCtx,
    latent_f32: &[f32],
    width: u32,
    height: u32,
    tile: VaeTileConfig,
) -> Result<Vec<u8>> {
    decode_sdxl_latent_tiled_to_png_with_inpaint(
        vae_decoder,
        ctx,
        latent_f32,
        width,
        height,
        tile,
        None,
        None,
        None,
        ImageFormat::Png,
    )
}

/// Deterministic Box-Muller standard Gaussian `N(0, 1)` F32 noise vector.
pub fn deterministic_gaussian_f32(seed: u64, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    if state == 0 {
        state = 0x517c_c1b7_2722_0a95;
    }
    let mut next_u01 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    while out.len() < count {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < count {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(any(feature = "cuda", feature = "metal"))]
struct WarmSdxlStepCache {
    batch: usize,
    h0: usize,
    w0: usize,
    seq_len: usize,
    ctx: StepCtx,
    state: sdxl::SdxlStepState,
    graph: strassen::graph::StepGraph,
}

/// Build the exact [`WarmRunnerKey`] for SDXL (`SdxlPromptEncoder` + `SdxlUnet` + `VaeDecoder` +
/// lazy `VaeEncoder` + `StepGraph`).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sdxl_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    text_encoder_1_sha256: Option<&str>,
    text_encoder_2_sha256: Option<&str>,
    allow_synthetic_conditioning: bool,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    let mut key = WarmRunnerKey::new(
        ModelFamily::Sdxl,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
    .with_flag(
        "allow_synthetic_conditioning",
        allow_synthetic_conditioning.to_string(),
    );
    if let Some(sha) = text_encoder_1_sha256 {
        key = key.with_companion("text_encoder", sha);
    }
    if let Some(sha) = text_encoder_2_sha256 {
        key = key.with_companion("text_encoder_2", sha);
    }
    key
}

/// Cached resident SDXL GPU runner held on `LoadedConstruction` across warm invokes
/// (`Engine` + `SdxlPromptEncoder` + `SdxlUnet` + `VaeDecoder` + lazy `VaeEncoder` + lazy
/// IP-Adapter Plus & ControlNet Union + step graph).
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) struct WarmSdxlRunner {
    engine: Arc<Engine>,
    model_cfg: sdxl::SdxlConfig,
    vae_cfg: VaeConfig,
    prediction_type: PredictionType,
    prompt_encoder: Option<SdxlPromptEncoder>,
    unet: sdxl::SdxlUnet,
    vae_decoder: VaeDecoder,
    vae_encoder: Option<VaeEncoder>,
    ip_encoder: Option<(String, String, IpAdapterPlusEncoder)>,
    ip_attn: Option<(String, IpAdapterAttnWeights)>,
    controlnet: Option<(String, ControlNetUnionModel)>,
    vae_decoder_primed: bool,
    vae_encoder_primed_hw: Option<(u32, u32)>,
    vae_ctx: Option<StepCtx>,
    step_cache: Option<WarmSdxlStepCache>,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl WarmSdxlRunner {
    /// Drop cached GPU step activation tensors and ephemeral scratch slabs before reclaiming VRAM
    /// on `Map(Level::Ram)`.
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.step_cache = None;
        self.vae_ctx = None;
        self.engine.release_ephemeral_buffers();
        self.engine.reclaim_own_vmm_weights();
    }

    #[cfg_attr(
        not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
struct SdxlDenoiseBatch {
    latents: Vec<(u64, Vec<f32>)>,
    cancelled: bool,
    global_step: u64,
}

#[cfg(any(feature = "cuda", feature = "metal", test))]
struct PreparedSdxlIpTokens {
    tokens_f32: Vec<f32>,
    batch: usize,
    tokens_per_batch: usize,
    cross_dim: usize,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
struct PreparedSdxlInpaint {
    orig_rgb_u8: Vec<u8>,
    masks: PreparedInpaintMasks,
    clean_latent_f32: Vec<f32>,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
struct PreparedSdxlControlInputs {
    /// `(mode, preprocessed_chw_f32 [3*H*W], strength)`
    entries: Vec<(ControlNetUnionMode, Vec<f32>, f32)>,
    inpaint_orig_rgb_and_masks: Option<(Vec<u8>, PreparedInpaintMasks)>,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn load_sdxl_ip_adapter_encoder(
    engine: &Arc<Engine>,
    ip_cks: &SdxlIpAdapterCheckpoints,
) -> Result<IpAdapterPlusEncoder> {
    let vision_comp = ip_cks
        .vision_ck
        .component(&ip_cks.vision_comp)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let vision_cfg =
        ClipVisionConfig::from_component(vision_comp).map_err(|e| Error::Config(e.to_string()))?;
    let vision_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(engine),
        Arc::clone(&ip_cks.vision_ck),
        &ip_cks.vision_comp,
        QuantPolicy::force_bf16(),
    )?;
    let vision = ClipVisionEncoder::load(vision_cfg, &vision_loader)?;

    let res_comp = ip_cks
        .resampler_ck
        .component(&ip_cks.resampler_comp)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let res_cfg = PerceiverResamplerConfig::from_component(res_comp)
        .map_err(|e| Error::Config(e.to_string()))?;
    let base_res_loader = WeightLoader::from_checkpoint_live(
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
    IpAdapterPlusEncoder::new(vision, resampler).map_err(|e| Error::Config(e.to_string()))
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn load_sdxl_ip_adapter_attn(
    engine: &Arc<Engine>,
    model_cfg: &sdxl::SdxlConfig,
    ip_cks: &SdxlIpAdapterCheckpoints,
) -> Result<IpAdapterAttnWeights> {
    let attn_comp = ip_cks
        .attn_ck
        .component(&ip_cks.attn_comp)
        .map_err(|e| Error::Weights(e.to_string()))?;
    reject_unsupported_ip_adapter_component(attn_comp)
        .map_err(|e| Error::Config(e.to_string()))?;
    let base_attn_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(engine),
        Arc::clone(&ip_cks.attn_ck),
        &ip_cks.attn_comp,
        QuantPolicy::force_bf16(),
    )?;
    let attn_loader = match ip_cks.attn_prefix.as_deref() {
        Some(prefix) => base_attn_loader.pp(prefix),
        None => base_attn_loader,
    };
    IpAdapterAttnWeights::load(model_cfg.clone(), &attn_loader)
}

#[cfg(any(feature = "cuda", feature = "metal", test))]
fn encode_sdxl_ip_adapter_tokens(
    engine: &Arc<Engine>,
    ip_encoder: &mut IpAdapterPlusEncoder,
    reference_images: &[ImageInputSource],
    classifier_free: bool,
) -> Result<PreparedSdxlIpTokens> {
    let mut decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(reference_images.len());
    for src in reference_images {
        decoded.push(src.decode_rgb()?);
    }
    let refs: Vec<(&[u8], usize, usize)> = decoded
        .iter()
        .map(|(w, h, rgb)| (rgb.as_slice(), *w as usize, *h as usize))
        .collect();
    let img_size = ip_encoder.vision.config.image_size;
    let batch_chw = preprocess_clip_images_rgb_u8(&refs, img_size)
        .map_err(|e| Error::Config(e.to_string()))?;
    let mut ip_ctx = StepCtx::with_engine(Arc::clone(engine), 64 * 1024 * 1024)?;
    let px = ip_ctx
        .from_host_f32_as_bf16(&batch_chw, [decoded.len(), 3, img_size, img_size])?
        .with_layout(Layout::Nchw);
    // Match Diffusers `StableDiffusionXLPipeline.encode_image` & `packages/sdxl/sdxl/adapters.py:169,282`:
    // encode `zeros_like(pixels)` through CLIP Vision + PerceiverResampler for the CFG unconditional
    // branch (`zero_uncond_embeds = false`) rather than literal all-zero tokens, so CFG cancels
    // PerceiverResampler's black-image baseline instead of amplifying constant bias by `guidance_scale`.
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

#[cfg(any(feature = "cuda", feature = "metal"))]
fn prepare_sdxl_control_inputs(
    controls: &[SdxlControlInput],
    width: u32,
    height: u32,
) -> Result<PreparedSdxlControlInputs> {
    let mut entries = Vec::new();
    let mut inpaint_orig_rgb_and_masks = None;
    for ctrl in controls {
        if ctrl.strength <= 0.0 {
            continue;
        }
        if ctrl.mode == ControlNetUnionMode::Inpaint {
            let (cw, ch, rgba) = ctrl.image.decode_rgba()?;
            let (chw, raw_redraw_mask) = preprocess_control_inpaint_rgba_u8(
                &rgba,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            let masks = prepare_inpaint_masks(
                &raw_redraw_mask,
                width as usize,
                height as usize,
                &SdxlInpaintConfig::sdxl_default(),
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            // Preserve unmasked original RGB pixels resized to target `(width, height)` using the
            // exact same zero-stretch cover-crop geometry as `preprocess_control_inpaint_rgba_u8`
            // so latent blending and final feathered compositing stay pixel-aligned with the mask.
            let mut orig_rgb_src = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
            for px in rgba.chunks_exact(4) {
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
            .map_err(|e| Error::Config(format!("SDXL inpaint orig RGB resize failed: {e}")))?;
            if inpaint_orig_rgb_and_masks.is_none() {
                inpaint_orig_rgb_and_masks = Some((orig_rgb_u8, masks));
            }
            entries.push((ctrl.mode, chw, ctrl.strength));
        } else {
            let (cw, ch, rgb) = ctrl.image.decode_rgb()?;
            let chw = preprocess_control_rgb_u8(
                &rgb,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
            )
            .map_err(|e| Error::Config(e.to_string()))?;
            entries.push((ctrl.mode, chw, ctrl.strength));
        }
    }
    Ok(PreparedSdxlControlInputs {
        entries,
        inpaint_orig_rgb_and_masks,
    })
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn build_persistent_controlnet_conditions(
    ctx: &StepCtx,
    entries: &[(ControlNetUnionMode, Vec<f32>, f32)],
    width: u32,
    height: u32,
) -> Result<Vec<ControlNetCondition>> {
    let mut out = Vec::with_capacity(entries.len());
    for (mode, chw, strength) in entries {
        let mut t = ctx.alloc_persistent(
            [1, 3, height as usize, width as usize],
            strassen::tensor::DType::Bf16,
        )?;
        ctx.upload_f32_as_bf16_into(&mut t, chw)?;
        out.push(ControlNetCondition::new(
            *mode,
            t.with_layout(Layout::Nchw),
            *strength,
        ));
    }
    Ok(out)
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn build_controlnet_sample(
    ctx: &StepCtx,
    latent_x: &Tensor,
    batch: usize,
    sigma: f64,
) -> Result<Tensor> {
    let scale = scale_model_input_factor(sigma) as f32;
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

#[cfg(any(feature = "cuda", feature = "metal"))]
#[allow(clippy::too_many_arguments)]
fn run_sdxl_denoise_loop<W: Write>(
    request_id: &str,
    engine: &Engine,
    unet: &mut sdxl::SdxlUnet,
    ctx: &mut StepCtx,
    state: &mut sdxl::SdxlStepState,
    graph: &mut strassen::graph::StepGraph,
    params: &GenerationParams,
    extras: &SdxlRequestExtras,
    effective_scheduler: SdxlSchedulerKind,
    hidiffusion_applied: bool,
    prediction_type: PredictionType,
    img2img_clean_latent: Option<&[f32]>,
    ip_steering: Option<&IpAdapterSteering<'_>>,
    mut controlnet: Option<(&mut ControlNetUnionModel, &[ControlNetCondition])>,
    inpaint: Option<&PreparedSdxlInpaint>,
    h0: usize,
    w0: usize,
    cancel_flag: &AtomicBool,
    writer: &mut W,
    peak_vram_bytes: &mut u64,
) -> Result<SdxlDenoiseBatch> {
    let num_images = params.num_images.max(1);
    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
    let mut global_step = 0u64;
    let has_conditioning = ip_steering.is_some() || controlnet.is_some();

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(SdxlDenoiseBatch {
                latents: Vec::new(),
                cancelled: true,
                global_step,
            });
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let noise_f32 = deterministic_gaussian_f32(img_seed, 4 * h0 * w0);

        match effective_scheduler {
            SdxlSchedulerKind::Ddim => {
                let mut sched = DdimScheduler::new(DdimSchedulerConfig {
                    prediction_type,
                    ..DdimSchedulerConfig::sdxl_ddim()
                });
                sched.set_timesteps(params.steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sched.img2img_start_step(extras.strength);
                    (sched.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32.clone(), 0usize)
                };
                let n_steps = sched.timesteps().len();
                let eta = if hidiffusion_applied { 1.0 } else { 0.0 };
                let total_steps =
                    n_steps.saturating_sub(start_step) as u64 * u64::from(num_images);

                for step_idx in start_step..n_steps {
                    if cancel_flag.load(Ordering::Acquire) {
                        return Ok(SdxlDenoiseBatch {
                            latents: Vec::new(),
                            cancelled: true,
                            global_step,
                        });
                    }
                    let step_t0 = Instant::now();
                    ctx.upload_f32_as_bf16_into(&mut state.latent_x, &latent_f32)?;
                    let t_val = sched.timesteps()[step_idx] as f64;
                    let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                        config: HiDiffusionConfig::default(),
                        step_idx,
                        total_steps: n_steps,
                        seed: img_seed,
                    });
                    if has_conditioning || hd_step.is_some() {
                        ctx.begin_step();
                        let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                            Some((cn, conds)) if !conds.is_empty() => {
                                let sample =
                                    build_controlnet_sample(ctx, &state.latent_x, state.batch, 0.0)?;
                                Some(cn.forward(
                                    ctx,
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
                            ctx,
                            state,
                            None,
                            t_val,
                            0.0,
                            params.guidance_scale,
                            residuals.as_ref(),
                            ip_steering,
                            hd_step,
                        )?;
                    } else {
                        unet.predict_cfg_noise(
                            ctx,
                            state,
                            Some(graph),
                            t_val,
                            0.0,
                            params.guidance_scale,
                        )?;
                    }
                    engine.sync_compute()?;
                    let pred_f32 = ctx.to_host_f32(&state.latent_x)?;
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
                            let noised =
                                sched.add_noise(&inp.clean_latent_f32, &noise_f32, step_idx + 1);
                            blend_inpaint_latents_f32(
                                &mut latent_f32,
                                &noised,
                                &inp.masks.latent_mask,
                                4,
                                h0,
                                w0,
                            )
                            .map_err(|e| Error::Config(e.to_string()))?;
                        } else {
                            blend_inpaint_latents_f32(
                                &mut latent_f32,
                                &inp.clean_latent_f32,
                                &inp.masks.latent_mask,
                                4,
                                h0,
                                w0,
                            )
                            .map_err(|e| Error::Config(e.to_string()))?;
                        }
                    }

                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        global_step,
                        total_steps.max(1),
                        step_ms,
                        global_step,
                    )?;
                }
                denoised_latents.push((img_seed, latent_f32));
            }
            SdxlSchedulerKind::Dpmpp2mKarras => {
                let mut sched = DpmSolverMultistepScheduler::new(DpmSolverMultistepConfig {
                    prediction_type,
                    ..DpmSolverMultistepConfig::sdxl_dpmpp_2m_karras()
                });
                sched.set_timesteps(params.steps);
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let s = sched.img2img_start_step(extras.strength);
                    (sched.add_noise(clean, &noise_f32, s), s)
                } else {
                    (noise_f32.clone(), 0usize)
                };
                sched.set_begin_index(start_step);
                let n_steps = sched.timesteps().len();
                let total_steps =
                    n_steps.saturating_sub(start_step) as u64 * u64::from(num_images);

                for step_idx in start_step..n_steps {
                    if cancel_flag.load(Ordering::Acquire) {
                        return Ok(SdxlDenoiseBatch {
                            latents: Vec::new(),
                            cancelled: true,
                            global_step,
                        });
                    }
                    let step_t0 = Instant::now();
                    ctx.upload_f32_as_bf16_into(&mut state.latent_x, &latent_f32)?;
                    let t_val = sched.timesteps()[step_idx];
                    let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                        config: HiDiffusionConfig::default(),
                        step_idx,
                        total_steps: n_steps,
                        seed: img_seed,
                    });
                    // `sigma = 0.0` sets `scale_model_input_factor(0.0) == 1.0` (exact DPM++ VP-SDE
                    // identity) and `predict_cfg_noise` writes raw CFG-blended model prediction
                    // directly into `state.latent_x` for lossless FP32 scheduler accumulation.
                    if has_conditioning || hd_step.is_some() {
                        ctx.begin_step();
                        let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                            Some((cn, conds)) if !conds.is_empty() => {
                                let sample =
                                    build_controlnet_sample(ctx, &state.latent_x, state.batch, 0.0)?;
                                Some(cn.forward(
                                    ctx,
                                    &sample,
                                    t_val,
                                    &state.prompt_embeds,
                                    &state.add_emb_in,
                                    conds,
                                )?)
                            }
                            _ => None,
                        };
                        // Never share the cross-request warm `StepGraph` when IP-Adapter Plus,
                        // ControlNet conditioning, or HiDiffusion is active.
                        unet.predict_cfg_noise_with_hidiffusion(
                            ctx,
                            state,
                            None,
                            t_val,
                            0.0,
                            params.guidance_scale,
                            residuals.as_ref(),
                            ip_steering,
                            hd_step,
                        )?;
                    } else {
                        unet.predict_cfg_noise(
                            ctx,
                            state,
                            Some(graph),
                            t_val,
                            0.0,
                            params.guidance_scale,
                        )?;
                    }
                    engine.sync_compute()?;
                    let pred_f32 = ctx.to_host_f32(&state.latent_x)?;
                    sched.step_in_place(&mut latent_f32, &pred_f32, step_idx);

                    // Apply masked latent blend on EVERY step including the final step
                    // (`step_idx + 1 == n_steps` blends directly against `clean_latent_f32`,
                    // matching `packages/origin/rc/0.28.0:sdxl/sdxl/__init__.py:494-499`).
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
                        .map_err(|e| Error::Config(e.to_string()))?;
                    }

                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        global_step,
                        total_steps.max(1),
                        step_ms,
                        global_step,
                    )?;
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
                let sched = build_sdxl_schedule(&scfg, params.steps);
                let n_steps = sched.timesteps.len();
                let (mut latent_f32, start_step) = if let Some(clean) = img2img_clean_latent {
                    let active = ((n_steps as f64) * extras.strength.clamp(0.0, 1.0))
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
                    (n_steps.saturating_sub(start_step) as u64) * u64::from(num_images);

                for step_idx in start_step..n_steps {
                    let t_val = sched.timesteps[step_idx];
                    if cancel_flag.load(Ordering::Acquire) {
                        return Ok(SdxlDenoiseBatch {
                            latents: Vec::new(),
                            cancelled: true,
                            global_step,
                        });
                    }
                    let step_t0 = Instant::now();
                    // Keep Euler latents in FP32 across steps, converting to BF16 only for UNet
                    // input (with FP32 `scale_model_input_factor(sigma)` applied before upload).
                    let input_scale = scale_model_input_factor(sched.sigmas[step_idx]);
                    let scaled_f32: Vec<f32> =
                        latent_f32.iter().map(|&v| v * input_scale).collect();
                    ctx.upload_f32_as_bf16_into(&mut state.latent_x, &scaled_f32)?;
                    let hd_step = hidiffusion_applied.then_some(HiDiffusionStep {
                        config: HiDiffusionConfig::default(),
                        step_idx,
                        total_steps: n_steps,
                        seed: img_seed,
                    });
                    if has_conditioning || hd_step.is_some() {
                        ctx.begin_step();
                        let residuals: Option<ControlNetResiduals> = match controlnet.as_mut() {
                            Some((cn, conds)) if !conds.is_empty() => {
                                // `state.latent_x` already holds the FP32-scaled model input.
                                let sample =
                                    build_controlnet_sample(ctx, &state.latent_x, state.batch, 0.0)?;
                                Some(cn.forward(
                                    ctx,
                                    &sample,
                                    t_val,
                                    &state.prompt_embeds,
                                    &state.add_emb_in,
                                    conds,
                                )?)
                            }
                            _ => None,
                        };
                        // Never share the cross-request warm `StepGraph` when IP-Adapter Plus,
                        // ControlNet conditioning, or HiDiffusion is active.
                        unet.predict_cfg_noise_with_hidiffusion(
                            ctx,
                            state,
                            None,
                            t_val,
                            0.0,
                            params.guidance_scale,
                            residuals.as_ref(),
                            ip_steering,
                            hd_step,
                        )?;
                    } else {
                        unet.predict_cfg_noise(
                            ctx,
                            state,
                            Some(graph),
                            t_val,
                            0.0,
                            params.guidance_scale,
                        )?;
                    }
                    engine.sync_compute()?;
                    let pred_f32 = ctx.to_host_f32(&state.latent_x)?;
                    euler_discrete_step_f32(
                        &mut latent_f32,
                        &pred_f32,
                        sched.sigmas[step_idx],
                        sched.sigmas[step_idx + 1],
                        scfg.prediction_type,
                    );
                    // Apply masked latent blend on EVERY step including the final step
                    // (`sched.sigmas[n_steps] == 0.0` blends directly with `clean_latent_f32`).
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
                        .map_err(|e| Error::Config(e.to_string()))?;
                    }
                    if let Some((used, _)) = engine.mem_info() {
                        *peak_vram_bytes = (*peak_vram_bytes).max(used);
                    }
                    global_step += 1;
                    let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        global_step,
                        total_steps.max(1),
                        step_ms,
                        global_step,
                    )?;
                }
                denoised_latents.push((img_seed, latent_f32));
            }
        }
    }

    Ok(SdxlDenoiseBatch {
        latents: denoised_latents,
        cancelled: false,
        global_step,
    })
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn build_synthetic_sdxl_conditioning(
    model_cfg: &sdxl::SdxlConfig,
    params: &GenerationParams,
) -> SdxlHostConditioning {
    let batch = if params.guidance_scale > 1.0 { 2 } else { 1 };
    let seq_len = SDXL_DEFAULT_TEXT_TOKENS as usize;
    let text_dim = model_cfg.cross_attention_dim as usize;
    let pooled_dim = (model_cfg.add_embed_in_dim as usize)
        .saturating_sub(6 * model_cfg.addition_time_embed_dim);
    let prompt_embeds_f32 =
        deterministic_gaussian_f32(params.seed ^ 0x5344_584c_0001, batch * seq_len * text_dim);
    let pooled_embeds_f32 =
        deterministic_gaussian_f32(params.seed ^ 0x5344_584c_0002, batch * pooled_dim);
    let time_ids = sdxl_time_ids(params.height, params.width);
    let mut add_emb_in_bf16 =
        Vec::with_capacity(batch * (model_cfg.add_embed_in_dim as usize) * 2);
    for b in 0..batch {
        add_emb_in_bf16.extend_from_slice(&sdxl_pack_add_embedding_input_bf16(
            &pooled_embeds_f32[b * pooled_dim..(b + 1) * pooled_dim],
            time_ids,
            model_cfg.addition_time_embed_dim,
        ));
    }
    SdxlHostConditioning {
        batch,
        seq_len,
        prompt_embeds_f32,
        pooled_embeds_f32,
        add_emb_in_bf16,
        used_zero_uncond: false,
        clip_passes_executed: 0,
    }
}

/// Live CUDA GPU execution for SDXL using real [`SdxlPromptEncoder`],
/// [`DpmSolverMultistepScheduler`] (30-step DPM++ 2M Karras), [`VaeEncoder`] (img2img), and
/// [`VaeDecoder::decode_tiled`] + [`check_finite_rgb`], with warm runner residency caching on
/// `LoadedConstruction` when VRAM permits co-residency.
#[cfg(any(feature = "cuda", feature = "metal"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sdxl_real_gpu_pipeline<W: Write>(
    request_id: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    all_checkpoints: &[Arc<Checkpoint>],
    fallback_tokenizer_1: Option<Arc<Tokenizer>>,
    fallback_tokenizer_2: Option<Arc<Tokenizer>>,
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &SdxlRequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    allow_synthetic_conditioning: bool,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    use sdxl::options::sdxl_unet_default_quant_policy;
    use sdxl::{SdxlConfig, SdxlModel, SdxlStepState, SdxlUnet};
    use strassen::graph::StepGraph;

    // Dual CLIP + SDXL UNet + VAE fit comfortably co-resident in >= 10 GiB VRAM.
    const SDXL_CORESIDENT_MIN_VRAM: u64 = 10 * 1024 * 1024 * 1024;

    let vae_source = vae_checkpoint
        .clone()
        .or_else(|| {
            primary_checkpoint
                .header()
                .component("vae")
                .is_some()
                .then(|| Arc::clone(&primary_checkpoint))
        })
        .ok_or_else(|| {
            Error::Config(
                "SDXL checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let mut effective_params = params.clone();
    let face_ref_images: Vec<(u32, u32, Vec<u8>)> =
        if extras.face_identity.is_enabled() && !extras.reference_images.is_empty() {
            let mut decoded = Vec::with_capacity(extras.reference_images.len());
            for src in &extras.reference_images {
                decoded.push(src.decode_rgb()?);
            }
            decoded
        } else {
            Vec::new()
        };
    let sdxl_face_identity = (extras.face_identity.is_enabled() && !face_ref_images.is_empty())
        .then_some((
            extras.face_identity,
            face_ref_images.as_slice(),
            face_identity_bindings,
        ));
    // Decode `init_image` once upfront so we can preserve its aspect ratio when `aspect_ratio` /
    // `width` / `height` are omitted (on `generate`, `image`, AND `upscale`) and reuse the decoded
    // RGB buffer in Phase 2 without reading from disk twice.
    let decoded_init_image: Option<(u32, u32, Vec<u8>)> = match extras.init_image.as_ref() {
        Some(src) => Some(decode_sdxl_media_rgb(src)?),
        None => None,
    };
    if !extras.explicit_dimensions {
        let first_dims: Option<(u32, u32)> = if let Some((sw, sh, _)) = decoded_init_image.as_ref() {
            Some((*sw, *sh))
        } else if let Some(ctrl) = extras.controls.iter().find(|c| c.strength > 0.0) {
            let (cw, ch, _) = ctrl.image.decode_rgb()?;
            Some((cw, ch))
        } else {
            None
        };
        if let Some(dims) = first_dims {
            let (eff_w, eff_h) = resolve_sdxl_input_dimensions(
                params.width,
                params.height,
                extras,
                Some(dims),
            )
            .map_err(Error::Config)?;
            effective_params.width = eff_w;
            effective_params.height = eff_h;
        }
    }
    let prepared_init: Option<PreparedEditFrame> = match decoded_init_image.as_ref() {
        Some((iw, ih, irgb)) => {
            let effective_frame = resolve_effective_edit_frame(
                extras.edit_frame,
                *iw,
                *ih,
                effective_params.width,
                effective_params.height,
            );
            Some(
                prepare_edit_frame(
                    irgb,
                    *iw,
                    *ih,
                    &effective_frame,
                    effective_params.width,
                    effective_params.height,
                )
                .map_err(Error::Config)?,
            )
        }
        None => None,
    };
    let raw_edit_source: Option<qwen_image_2::SourceImage> = if extras.has_edit_target
        && !extras.upscale
    {
        prepared_init
            .as_ref()
            .map(|p| {
                qwen_image_2::SourceImage::from_rgb8(
                    p.width as usize,
                    p.height as usize,
                    p.rgb.clone(),
                )
            })
            .transpose()
            .map_err(|e| Error::Config(e.to_string()))?
    } else {
        None
    };
    let (effective_prompt, base_negative_prompt) = resolve_sdxl_effective_prompts(
        &effective_params.prompt,
        &effective_params.negative_prompt,
        extras,
    );
    let resolved_hd = resolve_sdxl_hidiffusion(
        effective_params.width,
        effective_params.height,
        effective_params.steps,
        effective_params.guidance_scale,
        &base_negative_prompt,
        extras,
    );
    effective_params.steps = resolved_hd.steps;
    effective_params.guidance_scale = resolved_hd.guidance_scale;
    let effective_negative_prompt = resolved_hd.negative_prompt;
    let effective_scheduler = resolved_hd.scheduler;
    let hidiffusion_applied = resolved_hd.applied;
    if hidiffusion_applied {
        tracing::info!(
            width = effective_params.width,
            height = effective_params.height,
            scheduler = effective_scheduler.as_str(),
            steps = effective_params.steps,
            guidance_scale = effective_params.guidance_scale,
            "SDXL HiDiffusion enabled (RAU-Net + MSW-MSA)"
        );
    }
    let params = &effective_params;

    let mut peak_vram_bytes = 0u64;
    let h0 = (params.height / SDXL_LATENT_SCALE) as usize;
    let w0 = (params.width / SDXL_LATENT_SCALE) as usize;
    let num_images = params.num_images.max(1);

    if vram_budget_bytes >= SDXL_CORESIDENT_MIN_VRAM {
        let te1_sha = all_checkpoints
            .iter()
            .find(|ck| ck.header().component("text_encoder").is_some())
            .map(|ck| ck.id().sha256.as_str());
        let te2_sha = all_checkpoints
            .iter()
            .find(|ck| ck.header().component("text_encoder_2").is_some())
            .map(|ck| ck.id().sha256.as_str());
        let quant_policy = sdxl_unet_default_quant_policy();
        let warm_key = build_sdxl_warm_key(
            device,
            vram_budget_bytes,
            &primary_checkpoint.id().sha256,
            &vae_source.id().sha256,
            te1_sha,
            te2_sha,
            allow_synthetic_conditioning,
            quant_policy.clone(),
        );
        let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
        if let Some(ev_dev) = evicted_device {
            crate::server::reclaim_gpu_idle(ev_dev);
        }
        let mut warm = match cached {
            Some(WarmRunner::Sdxl(runner)) => *runner,
            _ => {
                let engine = crate::server::build_gpu_engine(
                    device,
                    sidecar_path,
                    vram_cap_bytes,
                )?;
                let model_cfg = SdxlConfig::from_component(
                    primary_checkpoint
                        .component("unet")
                        .map_err(|e| Error::Weights(e.to_string()))?,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let vae_cfg = VaeConfig::from_component(
                    vae_source
                        .component("vae")
                        .map_err(|e| Error::Weights(e.to_string()))?,
                )
                .unwrap_or_else(|_| VaeConfig::sdxl());
                let prediction_type =
                    detect_sdxl_prediction_type(&primary_checkpoint, all_checkpoints);
                if prediction_type == PredictionType::VPrediction {
                    tracing::info!(
                        ?prediction_type,
                        "SDXL checkpoint scheduler_config.json specifies v_prediction"
                    );
                }
                let prompt_encoder = try_load_sdxl_prompt_encoder(
                    Arc::clone(&engine),
                    all_checkpoints,
                    fallback_tokenizer_1,
                    fallback_tokenizer_2,
                )?;
                if prompt_encoder.is_none() && !allow_synthetic_conditioning {
                    return Err(Error::Config(
                        "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
                    ));
                }
                let act_est = SdxlModel::new(model_cfg.clone()).estimate_activation_bytes_for(
                    params.width.max(1024),
                    params.height.max(1024),
                    2,
                );
                let unet_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&primary_checkpoint),
                    "unet",
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), act_est);
                let unet = SdxlUnet::load(model_cfg.clone(), &unet_loader)?;
                let vae_dec_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&vae_source),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                let vae_decoder = VaeDecoder::load(vae_cfg.clone(), &vae_dec_loader)?;
                // Pre-warm cuDNN 9 NHWC Graph Conv2d scratch for the largest default VAE decoder tile
                // (`1×256×512×512 -> 128, 3×3, pad=1, stride=1`) so first VAE decode never triggers a
                // post-capture cuDNN scratch reallocation underneath resident UNet CUDA graphs.
                let _ = engine.prepare_cudnn_conv2d(1, 256, 512, 512, 128, 3, 3, 1, 1, 1, 1);
                WarmSdxlRunner {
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
                    vae_ctx: None,
                    step_cache: None,
                }
            }
        };

        let run_res = (|| -> Result<(Vec<GeneratedImage>, bool, u64)> {
            // Phase 1: Dual-CLIP prompt conditioning on resident `SdxlPromptEncoder`.
            let conditioning = if let Some(ref prompt_encoder) = warm.prompt_encoder {
                let clip_ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                let cond = encode_sdxl_conditioning(
                    prompt_encoder,
                    &clip_ctx,
                    &effective_prompt,
                    &effective_negative_prompt,
                    params.guidance_scale,
                    params.width,
                    params.height,
                    warm.model_cfg.addition_time_embed_dim,
                )?;
                if let Some((used, _)) = warm.engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }
                cond
            } else {
                build_synthetic_sdxl_conditioning(&warm.model_cfg, params)
            };

            // Phase 1b (optional IP-Adapter Plus): Discover bound CLIP Vision + IP-Adapter Plus
            // checkpoints (preserving Owner decision 2026-12-07 FaceID refusal) and encode refs.
            let prepared_ip: Option<PreparedSdxlIpTokens> =
                if !extras.reference_images.is_empty() && extras.reference_strength > 0.0 {
                    if let Some(ip_cks) = discover_sdxl_ip_adapter_checkpoints(all_checkpoints)? {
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
                            &extras.reference_images,
                            conditioning.batch == 2,
                        )?)
                    } else {
                        tracing::warn!(
                            num_references = extras.reference_images.len(),
                            "SDXL reference images provided without bound `image_encoder` + `ip_adapter` checkpoints"
                        );
                        None
                    }
                } else {
                    None
                };

            // Phase 1c (optional ControlNet Union + Inpaint preprocessing).
            let has_active_controls = extras.controls.iter().any(|c| c.strength > 0.0);
            let prepared_controls: Option<PreparedSdxlControlInputs> = if has_active_controls {
                if let Some((cn_ck, cn_comp)) =
                    discover_sdxl_controlnet_checkpoint(all_checkpoints)
                {
                    let cn_sha = cn_ck.id().sha256.clone();
                    if !warm
                        .controlnet
                        .as_ref()
                        .is_some_and(|(s, _)| *s == cn_sha)
                    {
                        let comp = cn_ck
                            .component(&cn_comp)
                            .map_err(|e| Error::Weights(e.to_string()))?;
                        let cn_cfg = ControlNetUnionConfig::from_component(comp)
                            .map_err(|e| Error::Config(e.to_string()))?;
                        let cn_loader = WeightLoader::from_checkpoint_live(
                            Arc::clone(&warm.engine),
                            Arc::clone(&cn_ck),
                            &cn_comp,
                            QuantPolicy::force_bf16(),
                        )?;
                        let cn = ControlNetUnionModel::load(cn_cfg, &cn_loader)?;
                        warm.controlnet = Some((cn_sha, cn));
                    }
                    Some(prepare_sdxl_control_inputs(
                        &extras.controls,
                        params.width,
                        params.height,
                    )?)
                } else {
                    tracing::warn!(
                        "SDXL `control` inputs provided without a bound ControlNet Union checkpoint"
                    );
                    None
                }
            } else {
                None
            };

            // Phase 2 (optional img2img & ControlNet Inpaint): Lazily load `VaeEncoder` and encode
            // center-cropped `init_image` and/or inpaint original image.
            let mut encode_clean_rgb = |rgb: &[u8], w: u32, h: u32| -> Result<Vec<f32>> {
                if warm.vae_encoder.is_none() {
                    let vae_enc_loader = WeightLoader::from_checkpoint_live(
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
                let enc_ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                let resized =
                    center_crop_and_resize_rgb8(rgb, w, h, params.width, params.height)?;
                let in_c = vae_enc.config.in_channels as usize;
                let rgba = rgb8_to_rgba8(&resized);
                let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, params.width, params.height)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let img_t = upload_nchw_for_vae(
                    &enc_ctx,
                    &nchw,
                    [1, in_c, params.height as usize, params.width as usize],
                )?;
                let clean = vae_enc.encode_nchw(&enc_ctx, &img_t, true)?;
                let enc_hw = (params.width, params.height);
                if warm.vae_encoder_primed_hw != Some(enc_hw) {
                    warm.vae_encoder_primed_hw = Some(enc_hw);
                    if !warm.engine.has_cudnn_scratch_generation()
                        && let Some(ref mut sc) = warm.step_cache
                    {
                        sc.graph.invalidate_all();
                    }
                }
                let clean_f32 = enc_ctx.to_host_f32(&clean)?;
                validate_and_log_encoded_latent(&clean_f32, params.width, params.height)?;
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
                    None => encode_clean_rgb(&orig_rgb, params.width, params.height)?,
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

            // Phase 3: Reuse resident UNet & step state/graph when `(batch, h0, w0, seq_len)` matches.
            let reuse_step = warm.step_cache.as_ref().is_some_and(|sc| {
                sc.batch == conditioning.batch
                    && sc.h0 == h0
                    && sc.w0 == w0
                    && sc.seq_len == conditioning.seq_len
            });
            if !reuse_step {
                warm.step_cache = None;
                let ctx = StepCtx::with_engine(Arc::clone(&warm.engine), 64 * 1024 * 1024)?;
                let state = SdxlStepState::allocate(
                    &ctx,
                    &warm.model_cfg,
                    conditioning.batch,
                    h0,
                    w0,
                    conditioning.seq_len,
                )?;
                warm.step_cache = Some(WarmSdxlStepCache {
                    batch: conditioning.batch,
                    h0,
                    w0,
                    seq_len: conditioning.seq_len,
                    ctx,
                    state,
                    graph: StepGraph::new(warm.engine.is_cuda()),
                });
            }
            let step_cache = warm
                .step_cache
                .as_mut()
                .expect("SDXL step_cache initialized above");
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
                        strassen::tensor::DType::Bf16,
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
                        IpAdapterScale::uniform(extras.reference_strength),
                    )),
                    _ => None,
                };
            let ctrl_conditions: Vec<ControlNetCondition> = match prepared_controls.as_ref() {
                Some(pc) => build_persistent_controlnet_conditions(
                    &step_cache.ctx,
                    &pc.entries,
                    params.width,
                    params.height,
                )?,
                None => Vec::new(),
            };
            let cn_arg = match (warm.controlnet.as_mut(), !ctrl_conditions.is_empty()) {
                (Some((_, cn)), true) => Some((cn, ctrl_conditions.as_slice())),
                _ => None,
            };

            let SdxlDenoiseBatch {
                latents: denoised_latents,
                cancelled,
                global_step,
            } = run_sdxl_denoise_loop(
                request_id,
                &warm.engine,
                &mut warm.unet,
                &mut step_cache.ctx,
                &mut step_cache.state,
                &mut step_cache.graph,
                params,
                extras,
                effective_scheduler,
                hidiffusion_applied,
                warm.prediction_type,
                img2img_clean_latent.as_deref(),
                ip_steering.as_ref(),
                cn_arg,
                prepared_inpaint.as_ref(),
                h0,
                w0,
                cancel_flag,
                writer,
                &mut peak_vram_bytes,
            )?;
            if cancelled {
                return Ok((Vec::new(), true, peak_vram_bytes));
            }

            // Phase 5: Tiled VAE decode on resident `VaeDecoder` + `check_finite_rgb` (reusing persistent `vae_ctx`).
            if warm.vae_ctx.is_none() {
                warm.vae_ctx = Some(StepCtx::with_engine(
                    Arc::clone(&warm.engine),
                    64 * 1024 * 1024,
                )?);
            }
            let dec_ctx = warm.vae_ctx.as_ref().expect("SDXL vae_ctx initialized above");
            let tile_cfg = VaeTileConfig::full();
            let inpaint_comp = prepared_inpaint
                .as_ref()
                .map(|inp| (inp.orig_rgb_u8.as_slice(), inp.masks.pixel_mask.as_slice()));
            let mut images = Vec::with_capacity(denoised_latents.len());
            for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), true, peak_vram_bytes));
                }
                dec_ctx.begin_step();
                let decode_t0 = Instant::now();
                let png_bytes = decode_sdxl_latent_tiled_to_png_with_inpaint(
                    &warm.vae_decoder,
                    dec_ctx,
                    &latent_f32,
                    params.width,
                    params.height,
                    tile_cfg,
                    inpaint_comp,
                    raw_edit_source.as_ref(),
                    sdxl_face_identity,
                    extras.output_format,
                )?;
                if !warm.vae_decoder_primed {
                    warm.vae_decoder_primed = true;
                    // Defense-in-depth for older sidecars without `strassen_cudnn_scratch_generation`:
                    // invalidate resident UNet graphs after the first `VaeDecoder` run.
                    if !warm.engine.has_cudnn_scratch_generation()
                        && let Some(ref mut sc) = warm.step_cache
                    {
                        sc.graph.invalidate_all();
                    }
                }
                if let Some((used, _)) = warm.engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }
                let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
                send_progress_frame(
                    writer,
                    request_id,
                    "decoding",
                    (img_idx as u64) + 1,
                    u64::from(num_images),
                    decode_ms,
                    global_step + (img_idx as u64) + 1,
                )?;
                images.push(GeneratedImage {
                    png_bytes,
                    width: params.width,
                    height: params.height,
                    seed: img_seed,
                });
            }
            Ok((images, false, peak_vram_bytes))
        })();

        if run_res.is_ok() {
            warm_cache.insert(warm_key, WarmRunner::Sdxl(Box::new(warm)));
        }
        return run_res;
    }

    // Constrained-VRAM fallback (< 10 GiB): drop each phase before loading the next.
    if let Some(ev_dev) = warm_cache.clear() {
        crate::server::reclaim_gpu_idle(ev_dev);
    }
    let engine = crate::server::build_gpu_engine(device, sidecar_path, vram_cap_bytes)?;
    let model_cfg = SdxlConfig::from_component(
        primary_checkpoint
            .component("unet")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    let prediction_type = detect_sdxl_prediction_type(&primary_checkpoint, all_checkpoints);
    if prediction_type == PredictionType::VPrediction {
        tracing::info!(
            ?prediction_type,
            "SDXL checkpoint scheduler_config.json specifies v_prediction"
        );
    }

    // Phase 1: Real dual-CLIP prompt conditioning (`SdxlPromptEncoder` + zero-uncond CFG).
    let conditioning = if let Some(prompt_encoder) = try_load_sdxl_prompt_encoder(
        Arc::clone(&engine),
        all_checkpoints,
        fallback_tokenizer_1,
        fallback_tokenizer_2,
    )? {
        let clip_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        let cond = encode_sdxl_conditioning(
            &prompt_encoder,
            &clip_ctx,
            &effective_prompt,
            &effective_negative_prompt,
            params.guidance_scale,
            params.width,
            params.height,
            model_cfg.addition_time_embed_dim,
        )?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }
        // Release dual-CLIP weights before loading UNet so VRAM stays bounded.
        drop(prompt_encoder);
        crate::server::reclaim_gpu_idle(device);
        cond
    } else if allow_synthetic_conditioning {
        build_synthetic_sdxl_conditioning(&model_cfg, params)
    } else {
        return Err(Error::Config(
            "SDXL prompt conditioning requires `text_encoder` + `text_encoder_2` weights and tokenizers; refusing silent fallback to random embeddings".into(),
        ));
    };

    // Phase 1b (optional IP-Adapter Plus, constrained VRAM): Encode references then drop vision encoder.
    let (prepared_ip, ip_cks_opt): (Option<PreparedSdxlIpTokens>, Option<SdxlIpAdapterCheckpoints>) =
        if !extras.reference_images.is_empty() && extras.reference_strength > 0.0 {
            if let Some(ip_cks) = discover_sdxl_ip_adapter_checkpoints(all_checkpoints)? {
                let mut ip_enc = load_sdxl_ip_adapter_encoder(&engine, &ip_cks)?;
                let toks = encode_sdxl_ip_adapter_tokens(
                    &engine,
                    &mut ip_enc,
                    &extras.reference_images,
                    conditioning.batch == 2,
                )?;
                drop(ip_enc);
                crate::server::reclaim_gpu_idle(device);
                (Some(toks), Some(ip_cks))
            } else {
                tracing::warn!(
                    num_references = extras.reference_images.len(),
                    "SDXL reference images provided without bound `image_encoder` + `ip_adapter` checkpoints"
                );
                (None, None)
            }
        } else {
            (None, None)
        };

    // Phase 1c (optional ControlNet Union + Inpaint preprocessing).
    let has_active_controls = extras.controls.iter().any(|c| c.strength > 0.0);
    let cn_ckpt_opt = if has_active_controls {
        discover_sdxl_controlnet_checkpoint(all_checkpoints)
    } else {
        None
    };
    let prepared_controls: Option<PreparedSdxlControlInputs> = if cn_ckpt_opt.is_some() {
        Some(prepare_sdxl_control_inputs(
            &extras.controls,
            params.width,
            params.height,
        )?)
    } else {
        None
    };

    // Phase 2 (optional img2img / inpaint): Encode `init_image` & inpaint source via `VaeEncoder`.
    let need_vae_enc = extras.init_image.is_some()
        || prepared_controls
            .as_ref()
            .is_some_and(|pc| pc.inpaint_orig_rgb_and_masks.is_some());
    let (img2img_clean_latent, prepared_inpaint): (Option<Vec<f32>>, Option<PreparedSdxlInpaint>) =
        if need_vae_enc {
            let vae_cfg = VaeConfig::from_component(
                vae_source
                    .component("vae")
                    .map_err(|e| Error::Weights(e.to_string()))?,
            )
            .unwrap_or_else(|_| VaeConfig::sdxl());
            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&vae_source),
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae_enc = VaeEncoder::load(vae_cfg, &vae_loader)?;
            let enc_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            let encode_one = |rgb: &[u8], w: u32, h: u32| -> Result<Vec<f32>> {
                let resized =
                    center_crop_and_resize_rgb8(rgb, w, h, params.width, params.height)?;
                let in_c = vae_enc.config.in_channels as usize;
                let rgba = rgb8_to_rgba8(&resized);
                let nchw = rgba8_to_nchw_neg1_1(&rgba, in_c, params.width, params.height)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let img_t = upload_nchw_for_vae(
                    &enc_ctx,
                    &nchw,
                    [1, in_c, params.height as usize, params.width as usize],
                )?;
                let clean = vae_enc.encode_nchw(&enc_ctx, &img_t, true)?;
                let clean_f32 = enc_ctx.to_host_f32(&clean)?;
                validate_and_log_encoded_latent(&clean_f32, params.width, params.height)?;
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
                    None => encode_one(&orig_rgb, params.width, params.height)?,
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
            drop(vae_enc);
            crate::server::reclaim_gpu_idle(device);
            (img2img_lat, inp)
        } else {
            (None, None)
        };

    // Phase 3: Load SDXL UNet (+ optional IP-Adapter attn + ControlNet Union) and denoise.
    let act_est = SdxlModel::new(model_cfg.clone()).estimate_activation_bytes_for(
        params.width,
        params.height,
        conditioning.batch as u32,
    );
    let unet_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        Arc::clone(&primary_checkpoint),
        "unet",
        sdxl_unet_default_quant_policy(),
    )?
    .with_vram_budget(engine.vram_budget_bytes(), act_est);
    let mut unet = SdxlUnet::load(model_cfg.clone(), &unet_loader)?;
    let ip_attn_local = match ip_cks_opt.as_ref() {
        Some(ip_cks) => Some(load_sdxl_ip_adapter_attn(&engine, &model_cfg, ip_cks)?),
        None => None,
    };
    let mut cn_local = match cn_ckpt_opt {
        Some((cn_ck, cn_comp)) => {
            let comp = cn_ck
                .component(&cn_comp)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let cn_cfg = ControlNetUnionConfig::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let cn_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                cn_ck,
                &cn_comp,
                QuantPolicy::force_bf16(),
            )?;
            Some(ControlNetUnionModel::load(cn_cfg, &cn_loader)?)
        }
        None => None,
    };
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
    let mut state = SdxlStepState::allocate(
        &ctx,
        &model_cfg,
        conditioning.batch,
        h0,
        w0,
        conditioning.seq_len,
    )?;
    ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &conditioning.prompt_embeds_f32)?;
    ctx.upload_bf16_into(&mut state.add_emb_in, &conditioning.add_emb_in_bf16)?;
    let ip_tokens_persistent: Option<Tensor> = match prepared_ip.as_ref() {
        Some(tok) => {
            let mut t = ctx.alloc_persistent(
                [tok.batch, tok.tokens_per_batch, tok.cross_dim],
                strassen::tensor::DType::Bf16,
            )?;
            ctx.upload_f32_as_bf16_into(&mut t, &tok.tokens_f32)?;
            Some(t)
        }
        None => None,
    };
    let ip_steering: Option<IpAdapterSteering<'_>> =
        match (ip_tokens_persistent.as_ref(), ip_attn_local.as_ref()) {
            (Some(tokens), Some(attn)) => Some(IpAdapterSteering::new(
                attn,
                tokens,
                IpAdapterScale::uniform(extras.reference_strength),
            )),
            _ => None,
        };
    let ctrl_conditions: Vec<ControlNetCondition> = match prepared_controls.as_ref() {
        Some(pc) => {
            build_persistent_controlnet_conditions(&ctx, &pc.entries, params.width, params.height)?
        }
        None => Vec::new(),
    };
    let cn_arg = match (cn_local.as_mut(), !ctrl_conditions.is_empty()) {
        (Some(cn), true) => Some((cn, ctrl_conditions.as_slice())),
        _ => None,
    };
    let mut graph = StepGraph::new(engine.is_cuda());

    let SdxlDenoiseBatch {
        latents: denoised_latents,
        cancelled,
        global_step,
    } = run_sdxl_denoise_loop(
        request_id,
        &engine,
        &mut unet,
        &mut ctx,
        &mut state,
        &mut graph,
        params,
        extras,
        effective_scheduler,
        hidiffusion_applied,
        prediction_type,
        img2img_clean_latent.as_deref(),
        ip_steering.as_ref(),
        cn_arg,
        prepared_inpaint.as_ref(),
        h0,
        w0,
        cancel_flag,
        writer,
        &mut peak_vram_bytes,
    )?;
    if cancelled {
        return Ok((Vec::new(), true, peak_vram_bytes));
    }

    // Phase 4: Release UNet/IP-Adapter/ControlNet weights & reclaim driver pages BEFORE tiled VAE decode.
    drop(graph);
    drop(ctrl_conditions);
    drop(ip_tokens_persistent);
    drop(cn_local);
    drop(ip_attn_local);
    drop(state);
    drop(ctx);
    drop(unet);
    crate::server::reclaim_gpu_idle(device);

    // Phase 5: Tiled VAE decode (`VaeDecoder::decode_tiled`) + `check_finite_rgb` integrity gate.
    let vae_cfg = VaeConfig::from_component(
        vae_source
            .component("vae")
            .map_err(|e| Error::Weights(e.to_string()))?,
    )
    .unwrap_or_else(|_| VaeConfig::sdxl());
    let vae_loader = WeightLoader::from_checkpoint_live(
        Arc::clone(&engine),
        vae_source,
        "vae",
        QuantPolicy::force_bf16(),
    )?;
    let vae_decoder = VaeDecoder::load(vae_cfg, &vae_loader)?;
    let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
    let inpaint_comp = prepared_inpaint
        .as_ref()
        .map(|inp| (inp.orig_rgb_u8.as_slice(), inp.masks.pixel_mask.as_slice()));

    let mut images = Vec::with_capacity(denoised_latents.len());
    for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let decode_t0 = Instant::now();
        let png_bytes = decode_sdxl_latent_tiled_to_png_with_inpaint(
            &vae_decoder,
            &dec_ctx,
            &latent_f32,
            params.width,
            params.height,
            VaeTileConfig::full(),
            inpaint_comp,
            raw_edit_source.as_ref(),
            sdxl_face_identity,
            extras.output_format,
        )?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            (img_idx as u64) + 1,
            u64::from(num_images),
            decode_ms,
            global_step + (img_idx as u64) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes,
            width: params.width,
            height: params.height,
            seed: img_seed,
        });
    }

    Ok((images, false, peak_vram_bytes))
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn decode_sdxl_media_rgb(src: &MediaSource) -> Result<(u32, u32, Vec<u8>)> {
    match src {
        MediaSource::InlineRgb { width, height, rgb } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| Error::Config("SDXL inline init_image dimensions overflow".into()))?;
            if *width == 0 || *height == 0 || rgb.len() != expected {
                return Err(Error::Config(format!(
                    "SDXL inline init_image buffer length {} != {width}x{height}x3 ({expected})",
                    rgb.len()
                )));
            }
            Ok((*width, *height, rgb.clone()))
        }
        MediaSource::Path(path) => strassen_media::image::decode_image_file_rgb(path)
            .map_err(|e| Error::Config(format!("SDXL init_image decode failed: {e}"))),
        MediaSource::InlineBytes(bytes) => ImageInputSource::InlineEncoded(bytes.clone())
            .decode_rgb()
            .map_err(|e| Error::Config(format!("SDXL inline init_image decode failed: {e}"))),
        _ => Err(Error::Config(
            "SDXL `init_image` must be a file path or inline RGB buffer".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use sdxl::clip::{
        CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID, ClipActivation, ClipTextConfig, ClipTextEncoder,
        SdxlClipTokenizerPair,
    };
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::QuantLane;
    use strassen::internal::tokenizer::Tokenizer;
    use strassen::weights::WeightLoader;

    use super::*;

    fn tiny_clip_tokenizer() -> Tokenizer {
        let doc = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 49406, "content": "<|startoftext|>", "special": true },
                { "id": 49407, "content": "<|endoftext|>", "special": true }
            ],
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<pad>": 0,
                    "a": 1, "b": 2, "c": 3, "t": 4, "Ġ": 5,
                    "Ġc": 6, "Ġca": 7, "Ġcat": 8,
                    "<|startoftext|>": CLIP_BOS_TOKEN_ID,
                    "<|endoftext|>": CLIP_EOS_TOKEN_ID
                },
                "merges": ["Ġ c", "Ġc a", "Ġca t"]
            }
        });
        Tokenizer::from_json_bytes(doc.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn sdxl_real_dual_clip_zero_uncond_dpmpp_2m_karras_img2img_and_tiled_vae_decode() {
        let engine = Engine::cpu(strassen::SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

        // 1. Real `SdxlPromptEncoder` (tiny dual CLIP ViT-L + ViT-bigG) with zero-uncond CFG rule!
        let mut cfg1 = ClipTextConfig::sdxl_vit_l();
        cfg1.vocab_size = 49408;
        cfg1.hidden_size = 16;
        cfg1.intermediate_size = 32;
        cfg1.num_hidden_layers = 1;
        cfg1.num_attention_heads = 2;
        cfg1.max_position_embeddings = 8;
        cfg1.projection_dim = 16;
        cfg1.activation = ClipActivation::QuickGelu;
        cfg1.with_projection = false;

        let mut cfg2 = ClipTextConfig::sdxl_vit_bigg();
        cfg2.vocab_size = 49408;
        cfg2.hidden_size = 24;
        cfg2.intermediate_size = 48;
        cfg2.num_hidden_layers = 1;
        cfg2.num_attention_heads = 2;
        cfg2.max_position_embeddings = 8;
        cfg2.projection_dim = 24;
        cfg2.with_projection = true;

        let w1 = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11);
        let w2 = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 22);
        let enc1 = ClipTextEncoder::load(cfg1, &w1).unwrap();
        let enc2 = ClipTextEncoder::load(cfg2, &w2).unwrap();
        let pair = SdxlClipTokenizerPair::from_tokenizers(tiny_clip_tokenizer(), tiny_clip_tokenizer())
            .with_max_len(8)
            .unwrap();
        let prompt_enc = SdxlPromptEncoder::new(pair, enc1, enc2).unwrap();

        // Empty negative prompt + guidance 7.5 => zero-uncond CFG (`used_zero_uncond == true`, 1 pass).
        let cond_zero = encode_sdxl_conditioning(
            &prompt_enc,
            &ctx,
            "a cat",
            "",
            7.5,
            1024,
            1024,
            16,
        )
        .unwrap();
        assert_eq!(cond_zero.batch, 2);
        assert_eq!(cond_zero.seq_len, 8);
        assert!(cond_zero.used_zero_uncond);
        assert_eq!(cond_zero.clip_passes_executed, 1);
        assert_eq!(cond_zero.prompt_embeds_f32.len(), 2 * 8 * (16 + 24));
        // Batch slot 0 (negative) must be all zeros!
        assert!(cond_zero.prompt_embeds_f32[..8 * 40].iter().all(|&v| v == 0.0));
        assert!(cond_zero.pooled_embeds_f32[..24].iter().all(|&v| v == 0.0));

        // Non-empty negative prompt => 2 CLIP passes (`used_zero_uncond == false`).
        let cond_neg = encode_sdxl_conditioning(
            &prompt_enc,
            &ctx,
            "a cat",
            "a b",
            7.5,
            1024,
            1024,
            16,
        )
        .unwrap();
        assert!(!cond_neg.used_zero_uncond);
        assert_eq!(cond_neg.clip_passes_executed, 2);

        // 2. Real 30-step DPM++ 2M Karras scheduler + img2img `VaeEncoder` + tiled `VaeDecoder` + `check_finite_rgb`!
        let mut vae_cfg = sdxl::vae::VaeConfig::sdxl();
        vae_cfg.block_out_channels = vec![8, 8];
        vae_cfg.layers_per_block = 1;
        vae_cfg.norm_num_groups = 4;
        // Scale factor is 2^(len-1) = 2 for 2 blocks -> 16x16 image -> 8x8 latent.
        let vw = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 33);
        let vae_enc = VaeEncoder::load(vae_cfg.clone(), &vw).unwrap();
        let vae_dec = VaeDecoder::load(vae_cfg, &vw).unwrap();

        let sched = DpmSolverMultistepScheduler::sdxl_dpmpp_2m_karras(SDXL_DPMPP_DEFAULT_STEPS);
        assert_eq!(sched.num_inference_steps(), 30);

        let init_rgb = vec![140u8; 16 * 16 * 3];
        let noise = deterministic_gaussian_f32(77, 4 * 8 * 8);
        let (noisy_lat, start_step) = prepare_sdxl_img2img_latent(
            &vae_enc, &ctx, &init_rgb, 16, 16, 16, 16, &noise, &sched, 0.5,
        )
        .unwrap();
        assert_eq!(start_step, 15);
        assert_eq!(noisy_lat.len(), 4 * 8 * 8);

        // Run a real 2nd-order DPM++ 2M step over the img2img latent.
        let mut sched_mut = sched;
        let mut sample = noisy_lat;
        let zero_pred = vec![0.0f32; sample.len()];
        sched_mut.step_in_place(&mut sample, &zero_pred, start_step);
        assert!(sample.iter().all(|v| v.is_finite()));

        // Decode with `VaeDecoder::decode_tiled` (`tile = 6`, `overlap = 2` -> 2x2 tiles over 8x8 latent)
        // and verify `check_finite_rgb` + valid PNG!
        let z = ctx.from_host_f32(&sample, [1, 4, 8, 8]).unwrap();
        let decoded = vae_dec
            .decode_tiled(&ctx, &z, true, VaeTileConfig::new(6, 2).unwrap())
            .unwrap();
        let rgb_chw = ctx.to_host_f32(&decoded).unwrap();
        check_finite_rgb(&rgb_chw).unwrap();
        let (rgb_u8, _) = f32_chw_to_rgb_u8(&rgb_chw, 16, 16).unwrap();
        let png = encode_png_rgb(&rgb_u8, 16, 16).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // 3. Request extras parsing (`dpmpp_2m_karras` default, `strength` validation).
        let extras = SdxlRequestExtras::from_payload(
            &json!({ "scheduler": "dpmpp_2m_karras", "strength": 0.65 }),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(extras.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert!((extras.strength - 0.65).abs() < 1e-6);
        assert!(
            SdxlRequestExtras::from_payload(&json!({ "strength": 1.5 }), &BTreeMap::new()).is_err()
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
        .expect("CLIP BPE tokenizer_1 must load from vocab.json + merges.txt without tokenizer.json");

        let mut assets_2: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
        assets_2.insert("tokenizer_2/vocab.json", vocab);
        assets_2.insert("tokenizer_2/merges.txt", merges);
        assets_2.insert("tokenizer_2/special_tokens_map.json", special_2);

        let names_2: Vec<&str> = assets_2.keys().copied().collect();
        let tok2 = load_clip_tokenizer_from_assets(&names_2, "tokenizer_2", |k| {
            assets_2.get(k).cloned()
        })
        .expect("CLIP BPE tokenizer_2 must load from nested vocab.json + merges.txt");

        let pair = sdxl::clip::SdxlClipTokenizerPair::from_tokenizers(tok1, tok2)
            .with_max_len(8)
            .unwrap();
        let enc = pair.encode("a cat");
        assert_eq!(enc.input_ids_1.len(), 8);
        assert_eq!(enc.input_ids_2.len(), 8);
        assert_eq!(enc.input_ids_1[0], 49406);
        assert_eq!(enc.input_ids_1[1], 1); // "a</w>"
        assert_eq!(enc.input_ids_1[2], 6); // "cat</w>"
        assert_eq!(enc.input_ids_1[3], 49407); // EOS
        assert_eq!(enc.input_ids_1[4], 49407); // CLIP-1 pad = EOS
        assert_eq!(enc.input_ids_2[3], 49407); // EOS
        assert_eq!(enc.input_ids_2[4], 0); // CLIP-2 pad = "!" (0)
        assert_eq!(enc.eos_pos_2, 3);
    }

    #[test]
    fn sdxl_center_crop_and_resize_preserves_aspect_and_rejects_bad_length() {
        // Landscape 8x4 with red left/right margins (x < 2 or x >= 6) and green center 4x4.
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
        // Center-cropping 8x4 to square 4x4 discards the red margins completely!
        let sq = center_crop_and_resize_rgb8(&landscape, 8, 4, 4, 4).unwrap();
        assert_eq!(sq.len(), 4 * 4 * 3);
        for px in sq.as_chunks::<3>().0 {
            assert_eq!(px, &[0, 200, 0]);
        }

        // Portrait 4x8 with blue top/bottom margins and green center 4x4.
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

        // Invalid length fails loudly.
        assert!(center_crop_and_resize_rgb8(&[0u8; 10], 4, 4, 4, 4).is_err());
    }

    #[test]
    fn sdxl_parses_references_controls_denoise_upscale_and_default_strength_09() {
        let mut inputs = BTreeMap::new();
        inputs.insert("in0".into(), PathBuf::from("/tmp/ref.png"));
        inputs.insert("in1".into(), PathBuf::from("/tmp/depth.png"));
        inputs.insert("in2".into(), PathBuf::from("/tmp/init.png"));

        // Default strength matches `sdxl.json` (`0.9`).
        let def = SdxlRequestExtras::from_payload(&json!({}), &inputs).unwrap();
        assert!((def.strength - 0.9).abs() < 1e-6);
        assert!((def.reference_strength - 0.4).abs() < 1e-6);
        assert!(!def.upscale);
        assert_eq!(def.output_format, ImageFormat::Webp);

        let png_req =
            SdxlRequestExtras::from_payload(&json!({ "output_format": "png" }), &inputs).unwrap();
        assert_eq!(png_req.output_format, ImageFormat::Png);

        // `upscale` entrypoint defaults `denoise` to `0.2`, overridden by explicit `denoise`.
        let up_def = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({"image": {"input": "in2"}}),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert!(up_def.upscale);
        assert!((up_def.strength - 0.2).abs() < 1e-6);
        assert!(up_def.init_image.is_some());

        let up_custom = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({"image": {"input": "in2"}, "denoise": 0.35}),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert!((up_custom.strength - 0.35).abs() < 1e-6);

        // `instructions.references` + `reference_strength` + `control: [{image, kind, strength}]`.
        let rich = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({
                "instructions": {
                    "text": "painting of <hero>",
                    "references": [
                        {"key": "hero", "type": "image", "input": "in0"}
                    ]
                },
                "reference_strength": 0.65,
                "control": [
                    {"image": {"file": "in1"}, "kind": "depth", "strength": 0.8},
                    {"image": {"file": "in2"}, "kind": "inpaint", "strength": 1.0}
                ]
            }),
            "image",
            &inputs,
        )
        .unwrap();
        assert_eq!(rich.reference_images.len(), 1);
        assert_eq!(rich.reference_keys, vec!["hero"]);
        assert_eq!(
            strip_sdxl_prompt_mentions("painting of <hero> in armor", &rich.reference_keys),
            "painting of in armor"
        );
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
        let make_ck = |comps: Vec<(&str, &str, Vec<(&str, Vec<u64>)>)>| -> Arc<Checkpoint> {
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
                (
                    "vision_model.embeddings.patch_embedding.weight",
                    vec![1280, 3, 14, 14],
                ),
                ("vision_model.pre_layrnorm.weight", vec![1280]),
                (
                    "vision_model.encoder.layers.31.mlp.fc2.weight",
                    vec![1280, 5120],
                ),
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

        // 1. Valid IP-Adapter Plus alongside default `face_adapter` slot succeeds & picks Plus!
        let found = discover_sdxl_ip_adapter_checkpoints(&[
            Arc::clone(&vision_ck),
            Arc::clone(&ip_plus_ck),
            Arc::clone(&faceid_ck),
        ])
        .unwrap()
        .expect("IP-Adapter Plus must be selected even when default FaceID companion is present");
        assert_eq!(found.resampler_prefix.as_deref(), Some("image_proj"));
        assert_eq!(found.attn_prefix.as_deref(), Some("ip_adapter"));

        // 2. User explicitly binds FaceID WITHOUT IP-Adapter Plus -> Owner decision (2026-12-07) refusal!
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
    fn encode_sdxl_ip_adapter_tokens_uses_zero_pixel_vision_uncond_not_literal_zeros() {
        use sdxl::clip::{CLIP_LAYER_NORM_EPS, ClipActivation};
        use sdxl::ip_adapter::{
            ClipVisionConfig, ClipVisionEncoder, IpAdapterLayout, PerceiverResampler,
            PerceiverResamplerConfig,
        };
        use strassen::{QuantLane, SmArch};
        use strassen::weights::WeightLoader;

        let engine = Engine::cpu(SmArch::Sm120);
        let vis_cfg = ClipVisionConfig {
            image_size: 8,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 6,
        };
        let res_cfg = PerceiverResamplerConfig {
            embed_dims: 8,
            hidden_dims: 8,
            output_dims: 8,
            depth: 1,
            dim_head: 4,
            heads: 2,
            num_queries: 3,
            ffn_ratio: 2,
            layer_norm_eps: 1e-5,
            layout: IpAdapterLayout::H94Raw,
        };

        let vis_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101);
        let res_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 202);
        let vision = ClipVisionEncoder::load(vis_cfg, &vis_loader).unwrap();
        let resampler = PerceiverResampler::load(res_cfg, &res_loader).unwrap();
        let mut ip_encoder = IpAdapterPlusEncoder::new(vision, resampler).unwrap();

        // Build a valid tiny 8x8 PNG reference image on disk.
        let tmp = tempfile::tempdir().unwrap();
        let png_path = tmp.path().join("ref.png");
        let rgb = vec![180u8; 8 * 8 * 3];
        let png = encode_png_rgb(&rgb, 8, 8).unwrap();
        std::fs::write(&png_path, &png).unwrap();
        let src = ImageInputSource::Path(png_path);

        let prepared = encode_sdxl_ip_adapter_tokens(&engine, &mut ip_encoder, &[src], true).unwrap();
        assert_eq!(prepared.batch, 2);
        assert_eq!(prepared.tokens_per_batch, 3);
        assert_eq!(prepared.cross_dim, 8);
        let half = prepared.tokens_per_batch * prepared.cross_dim;
        let uncond = &prepared.tokens_f32[..half];
        let cond = &prepared.tokens_f32[half..];

        // Uncond branch MUST be zero-pixel CLIP-Vision+Perceiver baseline (non-zero!), NOT literal zeros!
        let uncond_max_abs = uncond.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            uncond_max_abs > 1e-3,
            "SDXL CFG IP-Adapter uncond branch must come from zero-pixel CLIP Vision + PerceiverResampler, not all zeros (max_abs={uncond_max_abs})"
        );
        // Cond branch must differ from uncond baseline on a non-black image.
        let diff = uncond
            .iter()
            .zip(cond.iter())
            .map(|(u, c)| (u - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff > 1e-3,
            "SDXL CFG IP-Adapter cond tokens must differ from zero-pixel uncond baseline (diff={diff})"
        );
    }

    #[test]
    fn sdxl_default_dpmpp_scheduler_megapixels_aspect_preservation_and_retired_option_refusal() {
        let empty = BTreeMap::new();

        // 1. Omitted scheduler defaults to production `Dpmpp2mKarras` (30 steps, matching
        //    `packages/origin/rc/0.28.0:sdxl/sdxl/__init__.py:312,612`), while explicit `"euler"`
        //    remains supported at 20 steps.
        let default_ex = SdxlRequestExtras::from_payload(&json!({"prompt": "alpine lake"}), &empty)
            .unwrap();
        assert_eq!(default_ex.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert_eq!(default_ex.scheduler.default_steps(), 30);

        let euler_ex = SdxlRequestExtras::from_payload(
            &json!({"prompt": "alpine lake", "scheduler": "euler"}),
            &empty,
        )
        .unwrap();
        assert_eq!(euler_ex.scheduler, SdxlSchedulerKind::Euler);
        assert_eq!(euler_ex.scheduler.default_steps(), 20);
        assert!(euler_ex.explicit_scheduler);

        let ddim_ex = SdxlRequestExtras::from_payload(
            &json!({"prompt": "alpine lake", "scheduler": "ddim"}),
            &empty,
        )
        .unwrap();
        assert_eq!(ddim_ex.scheduler, SdxlSchedulerKind::Ddim);
        assert_eq!(ddim_ex.scheduler.default_steps(), 30);
        assert!(ddim_ex.explicit_scheduler);

        // 2. Owner decision (2026-12-13): `hidiffusion` is accepted (bool | null) and rejects
        //    non-boolean values; retired FaceID / FaceLoRA keys MUST still fail loudly!
        let hi_false = SdxlRequestExtras::from_payload(
            &json!({"prompt": "alpine lake", "hidiffusion": false}),
            &empty,
        )
        .unwrap();
        assert_eq!(hi_false.hidiffusion, Some(false));
        let hi_true = SdxlRequestExtras::from_payload(
            &json!({"prompt": "alpine lake", "hidiffusion": true}),
            &empty,
        )
        .unwrap();
        assert_eq!(hi_true.hidiffusion, Some(true));
        let hi_null = SdxlRequestExtras::from_payload(
            &json!({"prompt": "alpine lake", "hidiffusion": null}),
            &empty,
        )
        .unwrap();
        assert_eq!(hi_null.hidiffusion, None);
        assert!(
            SdxlRequestExtras::from_payload(
                &json!({"prompt": "alpine lake", "hidiffusion": "yes"}),
                &empty,
            )
            .is_err()
        );

        let err_face = SdxlRequestExtras::from_payload(
            &json!({"prompt": "alpine lake", "face_adapter": true}),
            &empty,
        )
        .unwrap_err();
        assert!(err_face.contains("face_adapter") && err_face.contains("FaceID"));
        assert!(!err_face.contains("Owner decision") && !err_face.contains("2026-"));

        // 2b. HiDiffusion auto-enable & override resolution:
        //     - Auto-enables > 1.5 MP (e.g. 4 MP default 2048×2048): DDIM, 30 steps, CFG 7.5, negative appended.
        //     - Auto-disables <= 1.5 MP (1024×1024), on `upscale`, and when active ControlNet controls exist.
        //     - Explicit `scheduler` / `steps` / `guidance` / `hidiffusion: false` are honored.
        let hd_4mp = resolve_sdxl_hidiffusion(2048, 2048, 30, 7.0, "", &default_ex);
        assert!(hd_4mp.applied);
        assert_eq!(hd_4mp.scheduler, SdxlSchedulerKind::Ddim);
        assert_eq!(hd_4mp.steps, 30);
        assert!((hd_4mp.guidance_scale - 7.5).abs() < 1e-6);
        assert_eq!(hd_4mp.negative_prompt, SDXL_HIDIFFUSION_NEGATIVE);

        let hd_4mp_neg = resolve_sdxl_hidiffusion(2048, 2048, 30, 7.0, "watermark", &default_ex);
        assert_eq!(
            hd_4mp_neg.negative_prompt,
            format!("watermark, {SDXL_HIDIFFUSION_NEGATIVE}")
        );

        let hd_1mp = resolve_sdxl_hidiffusion(1024, 1024, 30, 7.0, "", &default_ex);
        assert!(!hd_1mp.applied);
        assert_eq!(hd_1mp.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);
        assert!((hd_1mp.guidance_scale - 7.0).abs() < 1e-6);
        assert_eq!(hd_1mp.negative_prompt, "");

        let hd_forced_off = resolve_sdxl_hidiffusion(2048, 2048, 30, 7.0, "", &hi_false);
        assert!(!hd_forced_off.applied);
        assert_eq!(hd_forced_off.scheduler, SdxlSchedulerKind::Dpmpp2mKarras);

        let hd_forced_on_1mp = resolve_sdxl_hidiffusion(1024, 1024, 30, 7.0, "", &hi_true);
        assert!(hd_forced_on_1mp.applied);
        assert_eq!(hd_forced_on_1mp.scheduler, SdxlSchedulerKind::Ddim);

        let explicit_overrides = SdxlRequestExtras::from_payload(
            &json!({"prompt": "lake", "scheduler": "euler", "steps": 25, "guidance": 5.5}),
            &empty,
        )
        .unwrap();
        let hd_custom = resolve_sdxl_hidiffusion(2048, 2048, 25, 5.5, "", &explicit_overrides);
        assert!(hd_custom.applied);
        assert_eq!(hd_custom.scheduler, SdxlSchedulerKind::Euler);
        assert_eq!(hd_custom.steps, 25);
        assert!((hd_custom.guidance_scale - 5.5).abs() < 1e-6);

        // 3. Megapixel sizing supports 1, 2, 4, 8, 16 MP on 64 px grid, and `generate`/`image`/`upscale`
        //    all preserve non-square input aspect ratio when `aspect_ratio`/`width`/`height` are omitted.
        assert_eq!(resolve_sdxl_size(1, 1, 1.0).unwrap(), (1024, 1024));
        assert_eq!(resolve_sdxl_size(1, 1, 2.0).unwrap(), (1472, 1472));
        assert_eq!(resolve_sdxl_size(1, 1, 4.0).unwrap(), (2048, 2048));
        assert_eq!(resolve_sdxl_size(1, 1, 8.0).unwrap(), (2880, 2880));
        assert_eq!(resolve_sdxl_size(1, 1, 16.0).unwrap(), (4096, 4096));

        // Img2img on `generate` / `image` without explicit `aspect_ratio` preserves 16:9 & 3:4 at
        // 4 MP default (Owner decision 2026-12-13) and respects explicit `megapixels: 1`!
        for ep in ["generate", "image"] {
            let i2i_ex = SdxlRequestExtras::from_payload_with_entrypoint(
                &json!({"prompt": "oil painting", "image": "/tmp/wide.png"}),
                ep,
                &empty,
            )
            .unwrap();
            assert!(!i2i_ex.upscale);
            assert!(!i2i_ex.explicit_dimensions);
            let (w16, h16) =
                resolve_sdxl_input_dimensions(2048, 2048, &i2i_ex, Some((1280, 720))).unwrap();
            assert_eq!((w16, h16), (2752, 1536), "{ep} 16:9 img2img must preserve landscape at 4 MP");
            let (w34, h34) =
                resolve_sdxl_input_dimensions(2048, 2048, &i2i_ex, Some((600, 800))).unwrap();
            assert!(h34 > w34, "{ep} 3:4 img2img must preserve portrait, got {w34}x{h34}");
            assert_eq!(w34 % 64, 0);
            assert_eq!(h34 % 64, 0);

            let i2i_1mp = SdxlRequestExtras::from_payload_with_entrypoint(
                &json!({"prompt": "oil painting", "image": "/tmp/wide.png", "megapixels": 1}),
                ep,
                &empty,
            )
            .unwrap();
            assert_eq!(
                resolve_sdxl_input_dimensions(1024, 1024, &i2i_1mp, Some((1280, 720))).unwrap(),
                (1344, 768)
            );
        }

        // Active `control[0].image` without explicit `aspect_ratio` preserves aspect ratio at 4 MP
        // AND disables HiDiffusion!
        let ctrl_ex = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({
                "prompt": "cyberpunk street",
                "control": [{"image": "/tmp/depth.png", "kind": "depth", "strength": 0.8}]
            }),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(!ctrl_ex.explicit_dimensions);
        assert_eq!(
            resolve_sdxl_input_dimensions(2048, 2048, &ctrl_ex, Some((1280, 720))).unwrap(),
            (2752, 1536)
        );
        assert!(!resolve_sdxl_hidiffusion(2752, 1536, 30, 7.0, "", &ctrl_ex).applied);

        let up_ex = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({"image": "/tmp/wide.png"}),
            "upscale",
            &empty,
        )
        .unwrap();
        assert!(up_ex.upscale);
        assert_eq!(up_ex.megapixels, Some(8.0));
        assert!(!resolve_sdxl_hidiffusion(2880, 2880, 30, 7.0, "", &up_ex).applied);
        let (up_w16, up_h16) =
            resolve_sdxl_upscale_dimensions(2880, 2880, &up_ex, Some((1280, 720))).unwrap();
        assert!(up_w16 > up_h16, "16:9 sdxl upscale must stay landscape, got {up_w16}x{up_h16}");
        assert_eq!(up_w16 % 64, 0);
        assert_eq!(up_h16 % 64, 0);
        assert!(u64::from(up_w16) * u64::from(up_h16) >= 7_500_000);

        let (up_w34, up_h34) =
            resolve_sdxl_upscale_dimensions(2880, 2880, &up_ex, Some((600, 800))).unwrap();
        assert!(up_h34 > up_w34, "3:4 sdxl upscale must stay portrait, got {up_w34}x{up_h34}");
        assert_eq!(up_w34 % 64, 0);
        assert_eq!(up_h34 % 64, 0);

        let up_explicit = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({"image": "/tmp/wide.png", "aspect_ratio": "1:1"}),
            "upscale",
            &empty,
        )
        .unwrap();
        assert_eq!(
            resolve_sdxl_upscale_dimensions(2880, 2880, &up_explicit, Some((1280, 720))).unwrap(),
            (2880, 2880)
        );
    }

    #[test]
    fn sdxl_reference_description_substitution_and_upscale_default_prompts() {
        let mut inputs = BTreeMap::new();
        inputs.insert("in0".into(), PathBuf::from("/tmp/hero.png"));
        inputs.insert("in1".into(), PathBuf::from("/tmp/castle.png"));

        // Non-empty `description` replaces `<key>`, blank/missing collapses whitespace, unknown `<tag>` stays.
        let rich = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({
                "prompt": {
                    "text": "cinematic portrait of <hero> near <castle> with <unknown>",
                    "references": [
                        {"key": "hero", "type": "image", "input": "in0", "description": "  a silver-haired knight  "},
                        {"key": "castle", "type": "image", "input": "in1", "description": "   "}
                    ]
                }
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        let (pos, neg) = resolve_sdxl_effective_prompts(
            "cinematic portrait of <hero> near <castle> with <unknown>",
            "",
            &rich,
        );
        assert_eq!(
            pos,
            "cinematic portrait of a silver-haired knight near with <unknown>"
        );
        assert_eq!(neg, "");

        // Object-form references also preserve `description`.
        let obj_refs = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({
                "instructions": {
                    "text": "photo of <dog> on grass",
                    "references": {
                        "dog": {"type": "image", "input": "in0", "description": "a golden retriever"}
                    }
                }
            }),
            "image",
            &inputs,
        )
        .unwrap();
        let (obj_pos, _) = resolve_sdxl_effective_prompts("photo of <dog> on grass", "", &obj_refs);
        assert_eq!(obj_pos, "photo of a golden retriever on grass");

        // `sdxl/upscale` injects production prompts when empty, preserves caller overrides when non-empty.
        let up_ex = SdxlRequestExtras::from_payload_with_entrypoint(
            &json!({"image": {"input": "in0"}}),
            "upscale",
            &inputs,
        )
        .unwrap();
        let (up_pos, up_neg) = resolve_sdxl_effective_prompts("", "", &up_ex);
        assert_eq!(up_pos, SDXL_UPSCALE_PROMPT);
        assert_eq!(up_neg, SDXL_UPSCALE_NEGATIVE);

        let (custom_pos, custom_neg) =
            resolve_sdxl_effective_prompts("crisp macro photography", "watermark", &up_ex);
        assert_eq!(custom_pos, "crisp macro photography");
        assert_eq!(custom_neg, "watermark");
    }

    #[test]
    fn sdxl_detect_prediction_type_reads_scheduler_config_and_assets() {
        use tensorfs::format::{ClassRef, Component, Config, Header};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let make_ckpt_with_sched = |cfg_pred: Option<&str>, asset_pred: Option<&str>| -> Arc<Checkpoint> {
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

        let ck_vpred_cfg = make_ckpt_with_sched(Some("v_prediction"), None);
        assert_eq!(
            detect_sdxl_prediction_type(&ck_vpred_cfg, &[]),
            PredictionType::VPrediction
        );

        let ck_vpred_asset = make_ckpt_with_sched(None, Some("v_prediction"));
        assert_eq!(
            detect_sdxl_prediction_type(&ck_vpred_asset, &[]),
            PredictionType::VPrediction
        );

        let ck_eps = make_ckpt_with_sched(Some("epsilon"), None);
        assert_eq!(
            detect_sdxl_prediction_type(&ck_eps, &[]),
            PredictionType::Epsilon
        );

        let ck_empty = make_ckpt_with_sched(None, None);
        assert_eq!(
            detect_sdxl_prediction_type(&ck_empty, &[]),
            PredictionType::Epsilon
        );
    }

    #[test]
    fn sdxl_edit_role_routes_to_init_image_and_excludes_from_ip_adapter_refs() {
        let payload = serde_json::json!({
            "prompt": {
                "text": "add <hat> to <scene>",
                "references": [
                    { "key": "hat", "type": "image", "file": "/tmp/hat.png", "role": "reference", "description": "red hat" },
                    { "key": "scene", "type": "image", "file": "/tmp/scene.png", "role": "edit" }
                ]
            }
        });
        let extras = SdxlRequestExtras::from_payload(&payload, &BTreeMap::new()).unwrap();
        assert!(extras.has_edit_target);
        assert!(
            matches!(extras.init_image, Some(MediaSource::Path(ref p)) if p == std::path::Path::new("/tmp/scene.png")),
            "expected `<edit:scene>` routed into init_image, got {:?}",
            extras.init_image
        );
        assert_eq!(extras.reference_images.len(), 1);
        assert_eq!(
            extras.reference_images[0],
            ImageInputSource::Path(PathBuf::from("/tmp/hat.png"))
        );
        // Mention key `"scene"` stays in `reference_keys` so CLIP prompt still strips `<scene>`!
        let (pos, _) = resolve_sdxl_effective_prompts("add <hat> to <scene>", "", &extras);
        assert_eq!(pos, "add red hat to");

        // When BOTH top-level `image` and an `<edit:ref>` reference are supplied (e.g. `cozy-eval`
        // Track 3 `ImageEdit`), `reference_images` must still stay empty and `has_edit_target == true`!
        let payload_both = serde_json::json!({
            "image": "/tmp/explicit.png",
            "prompt": {
                "text": "add a hat to <ref1>",
                "references": [
                    { "key": "ref1", "type": "image", "file": "/tmp/explicit.png", "role": "edit" }
                ]
            }
        });
        let extras_both = SdxlRequestExtras::from_payload(&payload_both, &BTreeMap::new()).unwrap();
        assert!(extras_both.has_edit_target);
        assert!(
            extras_both.reference_images.is_empty(),
            "edit reference must stay out of IP-Adapter refs even when `image` is also provided: {:?}",
            extras_both.reference_images
        );
        assert!(
            matches!(extras_both.init_image, Some(MediaSource::Path(ref p)) if p == std::path::Path::new("/tmp/explicit.png")),
            "expected explicit `image` preserved in init_image, got {:?}",
            extras_both.init_image
        );
    }

    #[test]
    fn sdxl_edit_frame_parses_drives_dimensions_and_builds_outpaint_masks() {
        let payload = serde_json::json!({
            "prompt": {
                "text": "extend <scene> into widescreen",
                "references": [
                    { "key": "scene", "type": "image", "file": "/tmp/scene.png", "role": "edit" }
                ]
            },
            "edit_frame": { "x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0 }
        });
        let extras = SdxlRequestExtras::from_payload(&payload, &BTreeMap::new()).unwrap();
        assert_eq!(
            extras.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (w, h) = resolve_sdxl_input_dimensions(1024, 1024, &extras, Some((768, 1024))).unwrap();
        assert!(w > h, "2x horizontal outpaint of 3:4 must stay landscape, got {w}x{h}");
        assert_eq!(w % SDXL_LATENT_SCALE, 0);
        assert_eq!(h % SDXL_LATENT_SCALE, 0);

        // Verify outpaint mask conversion preserves 0=keep, 1=outpaint polarity and H/8 x W/8 grid.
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
            SdxlRequestExtras::from_payload(
                &serde_json::json!({"edit_frame": {"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                &BTreeMap::new(),
            )
            .is_err()
        );
    }
}
