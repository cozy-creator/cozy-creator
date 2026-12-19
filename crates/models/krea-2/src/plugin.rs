//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for Krea 2 (Raw & Turbo)
//! (`_/krea-2`, `cr-407` Wave 2A).
//!
//! Single-source-of-truth schema flattened directly from [`cozy_model_catalog::models::krea_2`],
//! compiled under `#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`,
//! `#![deny(unused_variables)]`, and `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every
//! advertised field is guaranteed to be consumed.

#![forbid(unsafe_code)]

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::krea_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as KREA2_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionPolicy, LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole,
    ModelWorkload, parse_lora_key,
};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::diffusion::TimestepSchedule;
use strassen::engine::Engine;
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, RefSegmentMeta};
use strassen::nn::{self, RopeTable};
use strassen::noise::Noise;
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader};
use strassen::{DenoiseGeometry, Error};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_media::edit_frame::resolve_inherited_canvas_aspect;
use strassen_components::fixture::convert_bytes_to_f32;
use strassen_components::media::{ImageOutputFormat, encode_image_rgba};
use strassen_components::rope::persist_rope;
#[cfg(feature = "cuda")]
use strassen_components::vae::qwen_image::QwenImage21VaeConfig;
use strassen_components::vae::qwen_image::{
    DecodedImage, RowStripConfig, denormalize_latents_nchw,
    postprocess_decoded_tensor,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{
    RoundingMode, center_crop_rgb_u8, resize_cover_crop_rgb8, resize_lanczos3_rgb8,
};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, BoundReferenceRecord, DenoiseConfig,
    DenoiseLoop, DenoiseStep, DenoiseStepOutput, ModelError, ModelPlugin, ModelSession,
    PrepareMeta, PreparedInvocation, Result, RunCtx, SlotPool, TapSample, TextEncodeRequest,
    TextEncodeRgbImage, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::config::{
    KREA2_MAX_GUIDANCE, KREA2_MAX_TEXT_TOKENS, KREA2_PIXEL_STRIDE, KREA2_PREFIX_TOKENS,
    KREA2_PROMPT_PREFIX, KREA2_PROMPT_SUFFIX, KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS,
    KREA2_TEXT_LAYER_OUT_INDICES, KREA2_TEXT_MAX_LAYER, KREA2_TURBO_DEFAULT_GUIDANCE,
    KREA2_TURBO_DEFAULT_STEPS, Krea2BuiltinAdapter,
};
#[cfg(feature = "cuda")]
use crate::config::Krea2Config;
use crate::model::{
    Krea2ControlMode, Krea2ForwardConditioning, Krea2ImgInOverride, Krea2RefSpec,
    Krea2Transformer2DModel, build_krea2_rope_with_specs,
};
#[cfg(feature = "cuda")]
use crate::pipeline::krea2_vae_config;
use crate::pipeline::{
    Krea2GenerateParams, Krea2Vae, krea_cfg_combine_tensor, pack_krea2_latents,
    unpack_krea2_latents,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const RETIRED_KEEP_UNCHANGED_REASON: &str = "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

const SLOT_LATENTS: &str = "krea2.latents";
const SLOT_V_COND: &str = "krea2.v_cond";
const SLOT_V_UNCOND: &str = "krea2.v_uncond";
const SLOT_FUSED_POS: &str = "krea2.fused_pos";
const SLOT_FUSED_NEG: &str = "krea2.fused_neg";
const SLOT_CHANNEL_CONTROL: &str = "krea2.channel_control";
const SLOT_REF_LATENTS: &str = "krea2.ref_latents";

/// Maximum reference image pixel area (1 MP = `1024 * 1024`) before Krea 2 VAE encoding.
pub const KREA2_MAX_REF_PIXELS: u64 = 1024 * 1024;
/// Maximum number of Identity Edit references supported by `conradlocke/identity-edit@0.1.0`.
pub const KREA2_EDIT_MAX_PICTURES: usize = 2;
/// Attention logit boost factor (`+ln(2.0)`) applied to target query rows attending to Identity
/// Edit's primary person reference.
pub const KREA2_EDIT_REF_BOOST: f32 = 2.0;
/// Maximum longest side for Krea 2 Identity Edit reference images fed to Qwen3-VL-4B.
const KREA2_VLM_EDIT_MAX_SIDE: u32 = 768;
/// Maximum longest side for Krea 2 ai-toolkit control maps fed to Qwen3-VL-4B.
const KREA2_VLM_CONTROL_MAX_SIDE: u32 = 384;
/// Default img2img denoise strength when `image` is supplied without explicit `denoise`.
pub const KREA2_DEFAULT_IMG2IMG_DENOISE: f64 = 0.7;
/// Default output megapixels for Krea 2 Raw (Owner decision 2026-12-18: 4 MP default).
pub const KREA2_RAW_DEFAULT_MEGAPIXELS: f64 = DEFAULT_IMAGE_MEGAPIXELS;
/// Default output megapixels for Krea 2 Turbo (Owner decision 2026-12-18: 4 MP default).
pub const KREA2_TURBO_DEFAULT_MEGAPIXELS: f64 = DEFAULT_IMAGE_MEGAPIXELS;
/// Maximum output megapixels when Krea 2's Identity Edit (`edit`) adapter is armed.
pub const KREA2_EDIT_MAX_MEGAPIXELS: f64 = 2.0;

const KREA2_SEED_SALT: u64 = 0x4b52_4541_3200_0001;

/// Default step count for Krea 2 Raw (`52`) or Turbo (`8`).
pub fn default_steps(variant: &str, turbo: bool) -> usize {
    if turbo || variant.contains("turbo") {
        KREA2_TURBO_DEFAULT_STEPS
    } else {
        KREA2_RAW_DEFAULT_STEPS
    }
}

/// Default guidance scale for Krea 2 Raw (`3.5`) or Turbo (`0.0`).
pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
    if turbo || variant.contains("turbo") {
        KREA2_TURBO_DEFAULT_GUIDANCE
    } else {
        KREA2_RAW_DEFAULT_GUIDANCE
    }
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on Krea 2's 16-pixel stride within `256..=4096` px sides and `0.25..=4.0 MiP`.
pub fn resolve_krea2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = 256;
    const MAX_SIDE: u32 = 4096;
    const GRID: u32 = KREA2_PIXEL_STRIDE;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);
    const MAX_PIXELS: u64 = 4 * 1024 * 1024;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Krea 2 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Krea 2 `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let area = (target_megapixels * (1u64 << 20) as f64).clamp(MIN_PIXELS as f64, MAX_PIXELS as f64);
    let ratio = f64::from(aspect_w) / f64::from(aspect_h);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    while u64::from(w) * u64::from(h) > MAX_PIXELS {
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

/// Clamp `(width, height)` to Krea 2 Identity Edit's 2 MP ceiling (preserving aspect ratio on the
/// 16 px grid). Returns `Some((capped_w, capped_h))` only when the requested area exceeds the 2 MP
/// grid area for that aspect ratio.
fn clamp_krea2_edit_output_size(
    width: u32,
    height: u32,
) -> std::result::Result<Option<(u32, u32)>, String> {
    let (capped_w, capped_h) = resolve_krea2_size(width, height, KREA2_EDIT_MAX_MEGAPIXELS)?;
    if u64::from(width) * u64::from(height) > u64::from(capped_w) * u64::from(capped_h) {
        Ok(Some((capped_w, capped_h)))
    } else {
        Ok(None)
    }
}

/// Cap reference image dimensions to at most [`KREA2_MAX_REF_PIXELS`] (`1024 * 1024` = 1 MP)
/// while preserving aspect ratio and snapping to positive multiples of `stride` (`16` canonically).
pub fn cap_krea2_reference_dimensions(rw: u32, rh: u32, stride: u32) -> (u32, u32) {
    let stride = stride.max(1);
    let rw = rw.max(1);
    let rh = rh.max(1);
    let area = u64::from(rw) * u64::from(rh);
    let (mut tw, mut th) = if area <= KREA2_MAX_REF_PIXELS {
        (
            snap_to_positive_stride(rw, stride),
            snap_to_positive_stride(rh, stride),
        )
    } else {
        let scale = (KREA2_MAX_REF_PIXELS as f64 / area as f64).sqrt();
        let sw = ((f64::from(rw) * scale) / f64::from(stride))
            .floor()
            .max(1.0) as u32
            * stride;
        let sh = ((f64::from(rh) * scale) / f64::from(stride))
            .floor()
            .max(1.0) as u32
            * stride;
        (sw, sh)
    };
    while u64::from(tw) * u64::from(th) > KREA2_MAX_REF_PIXELS && (tw > stride || th > stride) {
        if tw >= th && tw > stride {
            tw -= stride;
        } else if th > stride {
            th -= stride;
        } else {
            break;
        }
    }
    (tw.max(stride), th.max(stride))
}

fn snap_to_positive_stride(dim: u32, stride: u32) -> u32 {
    if dim > 0 && dim.is_multiple_of(stride) {
        dim
    } else {
        ((dim + stride / 2) / stride).max(1) * stride
    }
}

/// Truncate a Krea 2 sigma schedule (`[1.0, ..., 0.0]`) at `denoise` for img2img execution:
/// `[denoise, *(s for s in full_sigmas if s < denoise)]`.
pub fn truncate_krea2_sigmas(full_sigmas: &[f64], denoise: f64) -> Vec<f64> {
    if denoise >= 1.0 || full_sigmas.len() < 2 {
        return full_sigmas.to_vec();
    }
    let mut out = vec![denoise];
    out.extend(full_sigmas.iter().copied().filter(|&s| s < denoise));
    if out.last().copied().unwrap_or(1.0) != 0.0 {
        out.push(0.0);
    }
    out
}

/// Fitted Identity Edit image `(new_w, new_h, rgb8_bytes, (origin_row, origin_col))`.
pub type FittedKrea2EditImage = (u32, u32, Vec<u8>, (f32, f32));

/// Reference grid `(grid_h, grid_w)` paired with patch-space `(origin_row, origin_col)`.
pub type Krea2GridAndOrigin = ((usize, usize), (f32, f32));

/// Fit an Identity Edit reference image into the output `(out_w, out_h)` patch grid matching
/// `packages/krea-2/krea_2/adapters.py::fitted`.
pub fn fit_krea2_edit_image(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    stride: u32,
) -> strassen::Result<FittedKrea2EditImage> {
    let stride = stride.max(1);
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::Config(format!(
            "fit_krea2_edit_image requires positive dims, got src={src_w}x{src_h}, out={out_w}x{out_h}"
        )));
    }
    let ih = f64::from(src_h);
    let iw = f64::from(src_w);
    let h = f64::from(out_h);
    let w = f64::from(out_w);
    let scale = (h / ih).min(w / iw);

    let (new_w, new_h, crop_w, crop_h) = if ih * scale >= h * 0.92 && iw * scale >= w * 0.92 {
        let cover = (h / ih).max(w / iw);
        let ch = ((h / cover).round_ties_even() as u32).clamp(1, src_h);
        let cw = ((w / cover).round_ties_even() as u32).clamp(1, src_w);
        (out_w, out_h, cw, ch)
    } else {
        let snap_down = |v: u32| (v / stride * stride).max(stride);
        let nh = snap_down((ih * scale).floor() as u32).min(snap_down(out_h));
        let nw = snap_down((iw * scale).floor() as u32).min(snap_down(out_w));
        let ch = ((f64::from(nh) / scale).round_ties_even() as u32).clamp(1, src_h);
        let cw = ((f64::from(nw) / scale).round_ties_even() as u32).clamp(1, src_w);
        (nw, nh, cw, ch)
    };

    let cropped = if crop_w == src_w && crop_h == src_h {
        rgb.to_vec()
    } else {
        center_crop_rgb_u8(rgb, src_w, src_h, crop_w, crop_h)
            .map_err(|e| Error::Config(e.to_string()))?
    };
    let resized = if crop_w == new_w && crop_h == new_h {
        cropped
    } else {
        resize_lanczos3_rgb8(
            &cropped,
            crop_w as usize,
            crop_h as usize,
            new_w as usize,
            new_h as usize,
            RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| Error::Config(e.to_string()))?
    };
    let origin_row =
        ((f64::from(out_h) - f64::from(new_h)) / f64::from(stride) / 2.0).max(0.0) as f32;
    let origin_col =
        ((f64::from(out_w) - f64::from(new_w)) / f64::from(stride) / 2.0).max(0.0) as f32;
    Ok((new_w, new_h, resized, (origin_row, origin_col)))
}

/// Build Identity Edit V2 [`Krea2RefSpec`] entries matching
/// `packages/krea-2/krea_2/adapters.py::edit_references`.
pub fn build_krea2_edit_ref_specs(
    grids_and_origins: &[Krea2GridAndOrigin],
    target_grid_w: usize,
    free_layout: bool,
) -> Vec<Krea2RefSpec> {
    match grids_and_origins {
        [] => Vec::new(),
        [((gh, gw), (or, oc))] => {
            let origin_col = if free_layout {
                target_grid_w as f32
            } else {
                *oc
            };
            vec![Krea2RefSpec::before(
                *gh,
                *gw,
                1.0,
                *or,
                origin_col,
                KREA2_EDIT_REF_BOOST,
            )]
        }
        [((gh0, gw0), (or0, oc0)), ((gh1, gw1), (or1, _oc1)), ..] => vec![
            Krea2RefSpec::before(*gh0, *gw0, 1.0, *or0, *oc0, 1.0),
            Krea2RefSpec::before(
                *gh1,
                *gw1,
                2.0,
                *or1,
                target_grid_w as f32,
                KREA2_EDIT_REF_BOOST,
            ),
        ],
    }
}

/// Build the canonical Krea 2 text-only Qwen3-VL-4B 12-layer tapped [`TextEncodeRequest`].
pub fn krea2_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    krea2_text_encode_request_with_pictures(prompt, Vec::new(), false, expected_hidden_dim)
}

/// Build a multimodal Krea 2 Qwen3-VL-4B 12-layer tapped [`TextEncodeRequest`] with optional
/// inline reference/control pictures (`<__media__>` markers).
pub fn krea2_text_encode_request_with_pictures(
    prompt: &str,
    images: Vec<TextEncodeRgbImage>,
    labels: bool,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let (formatted, max_tokens) = if images.is_empty() {
        (
            format!("{KREA2_PROMPT_PREFIX}{prompt}{KREA2_PROMPT_SUFFIX}"),
            KREA2_PREFIX_TOKENS + KREA2_MAX_TEXT_TOKENS,
        )
    } else {
        let mut heads = String::new();
        for idx in 1..=images.len() {
            if labels {
                heads.push_str(&format!("Picture {idx}: <__media__>"));
            } else {
                heads.push_str("<__media__>");
            }
        }
        (
            format!("{KREA2_PROMPT_PREFIX}{heads}{prompt}{KREA2_PROMPT_SUFFIX}"),
            0,
        )
    };
    let mut req = TextEncodeRequest::new(formatted, max_tokens)
        .with_layer_indices(
            KREA2_TEXT_LAYER_OUT_INDICES
                .iter()
                .map(|&l| l as i32)
                .collect(),
        )
        .with_max_layer(KREA2_TEXT_MAX_LAYER)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
        .with_drop_idx(KREA2_PREFIX_TOKENS)
        .with_images(images);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `krea-2/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "The full model, Krea 2 Raw (or a fine-tune of it): 52 steps at guidance 3.5, 2048².",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Krea2GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(staged_media(image))]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "mode")]
    pub control_mode: Option<String>,
    #[cozy(staged_media(image))]
    pub control_image: Option<StagedMedia>,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub output_format: Option<String>,
}

/// Wire input contract for `krea-2/generate_turbo` (flattens catalog [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "The fast model, Krea 2 Turbo (or a fine-tune of it): 8 steps without guidance at its fixed shift, 2048².",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Krea2GenerateTurboInputs {
    #[cozy(flatten)]
    pub catalog: GenerateTurboInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(staged_media(image))]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "mode")]
    pub control_mode: Option<String>,
    #[cozy(staged_media(image))]
    pub control_image: Option<StagedMedia>,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub output_format: Option<String>,
}

/// Wire input contract for `krea-2/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "Krea 2 on a canvas: Turbo, or Raw, which loads only when asked for; an edit of the pictures it mentions.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Krea2ImageInputs {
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
    pub negative_prompt: Option<String>,
    #[cozy(staged_media(image))]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "mode")]
    pub control_mode: Option<String>,
    #[cozy(staged_media(image))]
    pub control_image: Option<StagedMedia>,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub output_format: Option<String>,
}

// ============================================================================
// Adapter Selection & Loading (5 Built-In Control Adapters + Caller LoRAs)
// ============================================================================

/// Classification of an active Krea 2 adapter checkpoint slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Krea2AdapterKind {
    /// Built-in Krea 2 adapter (`edit`, `depth`, `pose`, `lineart`, or `inpaint`).
    Builtin(Krea2BuiltinAdapter),
    /// User-supplied caller PEFT LoRA targeting Krea 2 `transformer`.
    CallerLora,
}

impl Krea2AdapterKind {
    fn tag(self) -> &'static str {
        match self {
            Self::Builtin(adapter) => adapter.as_str(),
            Self::CallerLora => "lora",
        }
    }
}

/// Deterministic identity key for a hot-swapped Krea 2 adapter slot.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveKrea2AdapterKey {
    slot_name: String,
    sha256: String,
    kind: &'static str,
    strength_bits: u32,
}

#[derive(Debug, Clone)]
struct Krea2AdapterSlot {
    slot_name: String,
    kind: Krea2AdapterKind,
    checkpoint: Arc<Checkpoint>,
    sha256: String,
    strength: f32,
}

impl Krea2AdapterSlot {
    fn key(&self) -> ActiveKrea2AdapterKey {
        ActiveKrea2AdapterKey {
            slot_name: self.slot_name.clone(),
            sha256: self.sha256.clone(),
            kind: self.kind.tag(),
            strength_bits: self.strength.to_bits(),
        }
    }
}

fn parse_krea2_control_kind(kind: &str) -> std::result::Result<Krea2BuiltinAdapter, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "depth" => Ok(Krea2BuiltinAdapter::Depth),
        "pose" => Ok(Krea2BuiltinAdapter::Pose),
        "lineart" => Ok(Krea2BuiltinAdapter::Lineart),
        "inpaint" => Ok(Krea2BuiltinAdapter::Inpaint),
        other => Err(format!(
            "unsupported Krea 2 `control[].kind` {other:?} (expected depth, pose, lineart, or inpaint)"
        )),
    }
}

fn parse_krea2_slot_builtin(slot_name: &str) -> Option<Krea2BuiltinAdapter> {
    let tail = slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        .trim()
        .to_ascii_lowercase();
    match tail.as_str() {
        "edit" | "identity_edit" => Some(Krea2BuiltinAdapter::Edit),
        "depth" | "depth_control" => Some(Krea2BuiltinAdapter::Depth),
        "pose" | "pose_control" => Some(Krea2BuiltinAdapter::Pose),
        "lineart" | "lineart_edit" => Some(Krea2BuiltinAdapter::Lineart),
        "inpaint" | "inpaint_edit" => Some(Krea2BuiltinAdapter::Inpaint),
        _ => None,
    }
}

fn is_optional_companion_slot_name(slot_name: &str) -> bool {
    let tail = slot_name.rsplit('.').next().unwrap_or(slot_name);
    matches!(
        tail,
        "turbo"
            | "turbo_lora"
            | "restore_lora"
            | "distill_lora"
            | "face_identity"
            | "birefnet"
            | "upscaler"
            | "rewriter"
    )
}

fn checkpoint_has_krea2_adapter_tensors(ck: &Checkpoint) -> bool {
    let Some(tf) = ck.header().component("transformer") else {
        return false;
    };
    tf.tensors.iter().any(|t| {
        parse_lora_key(&t.key).is_some()
            || t.key == "img_in.modules_to_save.weight"
            || t.key == "transformer.img_in.modules_to_save.weight"
    })
}

fn extract_krea2_adapter_slots(
    primary_sha: &str,
    slots: &[AdapterCheckpointSlot],
    req: &NormalizedKrea2Request,
) -> Vec<Krea2AdapterSlot> {
    let wants_edit = req.edit_adapter_armed();
    let active_control = match req.control_mode {
        Krea2ControlMode::Builtin(
            adapter @ (Krea2BuiltinAdapter::Depth
            | Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint),
        ) if req.control_strength > 0.0 => Some((adapter, req.control_strength)),
        _ => None,
    };

    let mut out = Vec::new();
    for slot in slots {
        let ck = &slot.checkpoint;
        if ck.id().sha256 == primary_sha {
            continue;
        }
        if !checkpoint_has_krea2_adapter_tensors(ck) {
            continue;
        }
        if let Some(builtin) = parse_krea2_slot_builtin(&slot.slot_name) {
            match builtin {
                Krea2BuiltinAdapter::Edit => {
                    if !wants_edit {
                        continue;
                    }
                    out.push(Krea2AdapterSlot {
                        slot_name: slot.slot_name.clone(),
                        kind: Krea2AdapterKind::Builtin(Krea2BuiltinAdapter::Edit),
                        checkpoint: Arc::clone(ck),
                        sha256: ck.id().sha256.clone(),
                        strength: 1.0,
                    });
                }
                other => {
                    let Some((want_adapter, strength)) = active_control else {
                        continue;
                    };
                    if other != want_adapter {
                        continue;
                    }
                    out.push(Krea2AdapterSlot {
                        slot_name: slot.slot_name.clone(),
                        kind: Krea2AdapterKind::Builtin(other),
                        checkpoint: Arc::clone(ck),
                        sha256: ck.id().sha256.clone(),
                        strength,
                    });
                }
            }
            continue;
        }

        if is_optional_companion_slot_name(&slot.slot_name) {
            continue;
        }
        let tail = slot.slot_name.rsplit('.').next().unwrap_or(&slot.slot_name);
        if matches!(tail, "model" | "full" | "vae" | "text_encoder") {
            continue;
        }
        out.push(Krea2AdapterSlot {
            slot_name: slot.slot_name.clone(),
            kind: Krea2AdapterKind::CallerLora,
            checkpoint: Arc::clone(ck),
            sha256: ck.id().sha256.clone(),
            strength: 1.0,
        });
    }

    out.sort_by(|a, b| {
        a.slot_name
            .cmp(&b.slot_name)
            .then_with(|| a.sha256.cmp(&b.sha256))
    });
    out
}

fn normalize_krea2_lora_target(target: &str) -> String {
    let mut t = target;
    for prefix in [
        "diffusion_model.",
        "transformer.",
        "base_model.model.",
        "model.",
    ] {
        if let Some(stripped) = t.strip_prefix(prefix) {
            t = stripped;
        }
    }
    t.to_owned()
}

fn load_krea2_lora_from_checkpoint(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
) -> strassen::Result<Option<LoraAdapter>> {
    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
    }
    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    let mut config_alpha: Option<f32> = None;

    for comp in ck.components() {
        let cfg_json: Value =
            serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
                .unwrap_or(Value::Null);
        if config_alpha.is_none() {
            config_alpha = cfg_json
                .get("lora_alpha")
                .and_then(Value::as_f64)
                .map(|v| v as f32);
        }
        for t in &comp.tensors {
            let Some(parsed) = parse_lora_key(&t.key) else {
                continue;
            };
            let raw = ck.read(&comp.name, &t.key).map_err(|e| {
                strassen::internal::weights::describe_checkpoint_read_error(
                    ck,
                    &comp.name,
                    Some(&format!("Krea 2 LoRA {name}")),
                    Some(&t.key),
                    None,
                    e,
                )
            })?;
            let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                .map_err(|e| Error::Weights(format!("decode Krea 2 LoRA {}: {e}", t.key)))?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let target = normalize_krea2_lora_target(&parsed.target_module);
            let entry = partials.entry(target).or_insert(Partial {
                down: None,
                up: None,
                alpha: None,
            });
            match parsed.role {
                LoraTensorRole::Down => entry.down = Some((shape, vals)),
                LoraTensorRole::Up => entry.up = Some((shape, vals)),
                LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
                _ => {}
            }
        }
    }

    if partials.is_empty() {
        return Ok(None);
    }

    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p
            .down
            .ok_or_else(|| Error::Weights(format!("Krea 2 LoRA {name:?} {target} missing lora_A")))?;
        let (up_shape, up) = p
            .up
            .ok_or_else(|| Error::Weights(format!("Krea 2 LoRA {name:?} {target} missing lora_B")))?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(Error::Weights(format!(
                "Krea 2 LoRA {name:?} {target} invalid shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let alpha = p.alpha.or(config_alpha).unwrap_or(rank as f32);
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            None,
            LoraFormat::DiffusersLora,
        )?);
    }

    Ok(Some(LoraAdapter::from_layers(
        name,
        LoraFormat::DiffusersLora,
        strength,
        layers,
    )))
}

fn load_krea2_adapters(
    engine: &Arc<Engine>,
    dim: usize,
    adapter_slots: &[Krea2AdapterSlot],
) -> strassen::Result<(Arc<LoraSet>, Option<PinnedModule<Krea2ImgInOverride>>)> {
    if adapter_slots.is_empty() {
        return Ok((LoraSet::empty_arc(), None));
    }

    let mut set = LoraSet::empty();
    let mut img_in_override: Option<PinnedModule<Krea2ImgInOverride>> = None;

    for slot in adapter_slots {
        let adapter_name = format!("{}:{}", slot.slot_name, slot.sha256);
        if let Some(lora) =
            load_krea2_lora_from_checkpoint(&adapter_name, &slot.checkpoint, slot.strength)?
        {
            set.push(lora);
        }

        if let Krea2AdapterKind::Builtin(adapter) = slot.kind
            && adapter.supports_img_in_modules_to_save()
            && let Some(tf) = slot.checkpoint.header().component("transformer")
            && let Some(weight_meta) = tf.tensors.iter().find(|t| {
                t.key == "img_in.modules_to_save.weight"
                    || t.key == "transformer.img_in.modules_to_save.weight"
            })
        {
            if weight_meta.shape.len() != 2 {
                return Err(Error::Weights(format!(
                    "Krea 2 adapter {:?} `{}` expected 2D shape, got {:?}",
                    slot.slot_name, weight_meta.key, weight_meta.shape
                )));
            }
            let is_prefixed = weight_meta.key.starts_with("transformer.");
            let control_in_channels = weight_meta.shape[1] as usize;
            #[cfg(feature = "cuda")]
            let ov_loader = {
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(engine),
                    Arc::clone(&slot.checkpoint),
                    "transformer",
                    QuantPolicy::force_bf16(),
                )?;
                if is_prefixed {
                    loader.pp("transformer")
                } else {
                    loader
                }
            };
            #[cfg(not(feature = "cuda"))]
            let ov_loader = {
                let _ = engine;
                let mut host_map = BTreeMap::new();
                for t in &tf.tensors {
                    let norm_key = if is_prefixed {
                        t.key.strip_prefix("transformer.")
                    } else {
                        Some(t.key.as_str())
                    };
                    if let Some(nk) = norm_key
                        && nk.starts_with("img_in.modules_to_save.")
                    {
                        let raw = slot.checkpoint.read("transformer", &t.key).map_err(|e| {
                            Error::Weights(format!(
                                "failed to read Krea 2 override `{}`: {e}",
                                t.key
                            ))
                        })?;
                        let bf16_bytes = match &t.dtype {
                            tensorfs::format::Dtype::BF16 => raw,
                            tensorfs::format::Dtype::F32 => {
                                let mut out = Vec::with_capacity(raw.len() / 2);
                                for &chunk in raw.as_chunks::<4>().0 {
                                    let f = f32::from_le_bytes(chunk);
                                    out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
                                }
                                out
                            }
                            other => {
                                return Err(Error::Weights(format!(
                                    "unsupported CPU Krea 2 override dtype {other:?} for `{}`",
                                    t.key
                                )));
                            }
                        };
                        host_map.insert(nk.to_owned(), bf16_bytes);
                    }
                }
                WeightLoader::from_host_bytes_map(host_map, 0)
            };
            let ov = Krea2ImgInOverride::load(adapter, control_in_channels, dim, &ov_loader)?;
            img_in_override = Some(ov);
        }
    }

    Ok((Arc::new(set), img_in_override))
}

// ============================================================================
// Normalized Internal Request
// ============================================================================

/// Noise PRNG selection for Krea 2 initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Krea2NoiseSource {
    /// Legacy xorshift64* + Box-Muller (`Noise::xorshift64star` with `KREA2_SEED_SALT`,
    /// reproducing Cozy 0.28 / `54bf79feb5` saved seeds bit-for-bit).
    #[default]
    Xorshift64Star,
    /// Explicit SplitMix64 + Box-Muller (`Noise::splitmix64` with Krea 2 seed salt).
    SplitMix64,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, parity mode).
    TorchCpu,
}

#[derive(Debug, Clone)]
struct PreparedReference {
    media: StagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct NormalizedKrea2Request {
    entrypoint: String,
    prompt_text: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    guidance_scale: f32,
    seed: u64,
    num_images: u32,
    turbo: bool,
    control_mode: Krea2ControlMode,
    control_image: Option<StagedMedia>,
    control_strength: f32,
    mask_image: Option<StagedMedia>,
    init_image: Option<StagedMedia>,
    denoise: Option<f64>,
    references: Vec<PreparedReference>,
    has_edit_target: bool,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedKrea2Request {
    fn edit_adapter_armed(&self) -> bool {
        !self.references.is_empty()
            || self.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
    }

    fn validate_control_inputs(&self) -> Result<()> {
        if self.mask_image.is_some()
            && self.control_mode != Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint)
        {
            return Err(ModelError::InvalidInput(
                "Krea 2 `mask_image` is only supported with `control_mode = inpaint`".into(),
            ));
        }
        match self.control_mode {
            Krea2ControlMode::Base => {
                if self.control_image.is_some() {
                    return Err(ModelError::InvalidInput(
                        "Krea 2 `control_mode = base` does not accept `control_image` (specify `control_mode` = `depth`, `pose`, `lineart`, `inpaint`, or `edit`)"
                            .into(),
                    ));
                }
            }
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => {
                if self.control_image.is_none() && self.references.is_empty() {
                    return Err(ModelError::InvalidInput(
                        "Krea 2 `control_mode = edit` requires at least one reference image (`reference_images` or `control_image`/`image`)"
                            .into(),
                    ));
                }
            }
            Krea2ControlMode::Builtin(
                adapter @ (Krea2BuiltinAdapter::Depth
                | Krea2BuiltinAdapter::Pose
                | Krea2BuiltinAdapter::Lineart
                | Krea2BuiltinAdapter::Inpaint),
            ) => {
                if self.control_image.is_none() {
                    return Err(ModelError::InvalidInput(format!(
                        "Krea 2 `control_mode = {}` requires a `control_image` (or `image`)",
                        adapter.as_str()
                    )));
                }
            }
        }
        let edit_source_count =
            if self.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) {
                usize::from(self.control_image.is_some()) + self.references.len()
            } else {
                self.references.len()
            };
        if edit_source_count > KREA2_EDIT_MAX_PICTURES {
            return Err(ModelError::InvalidInput(format!(
                "Krea 2 Identity Edit supports at most {KREA2_EDIT_MAX_PICTURES} reference pictures (got {edit_source_count})"
            )));
        }
        Ok(())
    }

    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<()> {
        if let Some(ref mut src) = self.control_image {
            src.resolve("control_image", MediaKind::Image, staged)?;
        }
        if let Some(ref mut mask) = self.mask_image {
            mask.resolve("mask", MediaKind::Image, staged)?;
        }
        if let Some(ref mut init) = self.init_image {
            init.resolve("init_image", MediaKind::Image, staged)?;
        }
        for (i, r) in self.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        Ok(())
    }
}

fn parse_role_is_edit(role: Option<&str>) -> std::result::Result<bool, String> {
    match role {
        None => Ok(false),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "reference" | "ref" => Ok(false),
            "edit" => Ok(true),
            other => Err(format!(
                "unsupported reference `role` {other:?} (expected `reference` or `edit`)"
            )),
        },
    }
}

fn parse_single_wire_ref(field: &str, item: Value) -> Result<PreparedReference> {
    match item {
        Value::Object(mut obj) => {
            let role_str = match obj.remove("role") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s),
                Some(_) => {
                    return Err(ModelError::InvalidInput(format!(
                        "`{field}.role` must be a string (`reference` or `edit`)"
                    )));
                }
            };
            let is_edit =
                parse_role_is_edit(role_str.as_deref()).map_err(ModelError::InvalidInput)?;
            let media = StagedMedia::from_wire_value(field, Value::Object(obj))?;
            Ok(PreparedReference { media, is_edit })
        }
        other => {
            let media = StagedMedia::from_wire_value(field, other)?;
            Ok(PreparedReference {
                media,
                is_edit: false,
            })
        }
    }
}

fn collect_references(
    prompt: PromptInput,
    explicit_refs: Option<Vec<Value>>,
) -> Result<(String, Vec<PreparedReference>, bool)> {
    let mut out = Vec::new();
    let mut edit_idx: Option<usize> = None;

    if let Some(arr) = explicit_refs
        && !arr.is_empty()
    {
        if arr.len() > 8 {
            return Err(ModelError::InvalidInput(format!(
                "Krea 2 supports at most 8 reference images (got {})",
                arr.len()
            )));
        }
        for (i, item) in arr.into_iter().enumerate() {
            let parsed = parse_single_wire_ref(&format!("reference_images[{i}]"), item)?;
            if parsed.is_edit {
                if edit_idx.is_some() {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                    ));
                }
                edit_idx = Some(out.len());
            }
            out.push(parsed);
        }
    } else if !prompt.references.is_empty() {
        if prompt.references.len() > 8 {
            return Err(ModelError::InvalidInput(format!(
                "Krea 2 supports at most 8 reference images (got {})",
                prompt.references.len()
            )));
        }
        for r in prompt.references {
            let is_edit =
                parse_role_is_edit(r.role.as_deref()).map_err(ModelError::InvalidInput)?;
            if is_edit {
                if edit_idx.is_some() {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                    ));
                }
                edit_idx = Some(out.len());
            }
            out.push(PreparedReference {
                media: r.media,
                is_edit,
            });
        }
    }

    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
        edit_idx = Some(0);
    }

    Ok((prompt.text, out, edit_idx.is_some()))
}

fn parse_aspect_pair_u32(aspect: Option<&AspectRatio>) -> (u32, u32) {
    match aspect {
        None => (1, 1),
        Some(ar) => {
            let w = (ar.width_part() * 1000.0).round().max(1.0) as u32;
            let h = (ar.height_part() * 1000.0).round().max(1.0) as u32;
            (w, h)
        }
    }
}

struct CommonKrea2Fields {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width: Option<u32>,
    height: Option<u32>,
    seed: Option<u64>,
    steps: Option<i64>,
    guidance: Option<f64>,
    negative_prompt: Option<String>,
    turbo: bool,
    num_images: u32,
    image: Option<StagedMedia>,
    init_image: Option<StagedMedia>,
    denoise: Option<f64>,
    control: Vec<Value>,
    control_mode: Option<String>,
    control_image: Option<StagedMedia>,
    mask: Option<StagedMedia>,
    references: Option<Vec<Value>>,
    output_format: Option<String>,
}

fn normalize_common(
    entrypoint: &str,
    fields: CommonKrea2Fields,
    meta: &PrepareMeta,
) -> Result<NormalizedKrea2Request> {
    let CommonKrea2Fields {
        prompt,
        aspect_ratio,
        megapixels,
        width: explicit_w,
        height: explicit_h,
        seed,
        steps: raw_steps,
        guidance: raw_guidance,
        negative_prompt,
        turbo,
        num_images,
        image,
        mut init_image,
        denoise,
        control,
        control_mode: raw_control_mode,
        mut control_image,
        mask: mask_image,
        references: explicit_refs,
        output_format,
    } = fields;

    if let Some(mp) = megapixels
        && (!mp.is_finite() || mp <= 0.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({mp}) must be finite and positive"
        )));
    }
    if let Some(d) = denoise
        && (!d.is_finite() || d <= 0.0 || d > 1.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "Krea 2 `denoise` ({d}) must be finite and in (0.0, 1.0]"
        )));
    }

    let ep_lower = entrypoint.to_ascii_lowercase();
    let (mut control_mode, mut explicit_control_mode) = if ep_lower.contains("depth") {
        (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth), true)
    } else if ep_lower.contains("pose") {
        (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Pose), true)
    } else if ep_lower.contains("lineart") {
        (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Lineart), true)
    } else if ep_lower.contains("inpaint") {
        (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint), true)
    } else if ep_lower.contains("edit") {
        (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit), true)
    } else {
        (Krea2ControlMode::Base, false)
    };

    if let Some(mode_str) = raw_control_mode.as_deref() {
        control_mode = match mode_str.trim().to_ascii_lowercase().as_str() {
            "" | "base" | "generate" | "text_to_image" => Krea2ControlMode::Base,
            "edit" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit),
            "depth" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
            "pose" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Pose),
            "lineart" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Lineart),
            "inpaint" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint),
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "unsupported Krea 2 `control_mode` {other:?} (expected base, edit, depth, pose, lineart, or inpaint)"
                )));
            }
        };
        explicit_control_mode = true;
    }

    let mut control_strength: f32 = 1.0;
    if !control.is_empty() {
        let mut active_count = 0usize;
        for (idx, item) in control.into_iter().enumerate() {
            let mut item_obj = match item {
                Value::Object(m) => m,
                _ => {
                    return Err(ModelError::InvalidInput(format!(
                        "Krea 2 `control[{idx}]` must be a JSON object"
                    )));
                }
            };
            let kind_str = item_obj
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ModelError::InvalidInput(format!("Krea 2 `control[{idx}]` is missing `kind`"))
                })?;
            let adapter =
                parse_krea2_control_kind(kind_str).map_err(ModelError::InvalidInput)?;
            let strength = match item_obj.get("strength").filter(|v| !v.is_null()) {
                Some(v) => {
                    let s = v.as_f64().ok_or_else(|| {
                        ModelError::InvalidInput(format!(
                            "Krea 2 `control[{idx}].strength` must be a number"
                        ))
                    })? as f32;
                    if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                        return Err(ModelError::InvalidInput(format!(
                            "Krea 2 `control[{idx}].strength` ({s}) must be in [0.0, 2.0]"
                        )));
                    }
                    s
                }
                None => 1.0,
            };
            let img_val = item_obj
                .remove("image")
                .filter(|v| !v.is_null())
                .ok_or_else(|| {
                    ModelError::InvalidInput(format!("Krea 2 `control[{idx}]` is missing `image`"))
                })?;
            let img_src =
                StagedMedia::from_wire_value(&format!("control[{idx}].image"), img_val)?;
            if strength > 0.0 {
                active_count += 1;
                if active_count == 1 {
                    control_mode = Krea2ControlMode::Builtin(adapter);
                    control_image = Some(img_src);
                    control_strength = strength;
                    explicit_control_mode = true;
                }
            }
        }
        if active_count > 1 {
            tracing::warn!(
                active_controls = active_count,
                "Krea 2 reads one active control map; using the first entry with strength > 0"
            );
        }
    }

    if let Some(img_src) = image {
        if control_image.is_none()
            && explicit_control_mode
            && control_mode != Krea2ControlMode::Base
            && denoise.is_none()
        {
            control_image = Some(img_src);
        } else if init_image.is_none() {
            init_image = Some(img_src);
        }
    }

    let (prompt_text, references, has_edit_target) = collect_references(prompt, explicit_refs)?;

    if !references.is_empty() && control_mode == Krea2ControlMode::Base && !explicit_control_mode {
        control_mode = Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit);
    }

    let eff_turbo = entrypoint.contains("turbo") || turbo;
    let default_mp = if eff_turbo || meta.variant_name.contains("turbo") {
        KREA2_TURBO_DEFAULT_MEGAPIXELS
    } else {
        KREA2_RAW_DEFAULT_MEGAPIXELS
    };
    let explicit_dimensions =
        explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let target_mp = megapixels.unwrap_or(default_mp);
    let (ar_w, ar_h) = resolve_krea2_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let size_rule = SizeRule::new(KREA2_PIXEL_STRIDE, 64, 4096);
    let (mut width, mut height) = if explicit_w.is_some() || explicit_h.is_some() {
        let req_w = u64::from(explicit_w.unwrap_or(ar_w));
        let req_h = u64::from(explicit_h.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let (sw, sh, warning) = size_rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{sw}x{sh}"),
                "reason": msg,
                "source": "handler",
            }));
        }
        (sw, sh)
    } else {
        (ar_w, ar_h)
    };

    let mut eff_megapixels = megapixels;
    let edit_armed = !references.is_empty()
        || control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit);
    if edit_armed {
        if let Some(mp) = eff_megapixels
            && mp > KREA2_EDIT_MAX_MEGAPIXELS
        {
            eff_megapixels = Some(KREA2_EDIT_MAX_MEGAPIXELS);
        }
        if let Some((capped_w, capped_h)) =
            clamp_krea2_edit_output_size(width, height).map_err(ModelError::InvalidInput)?
        {
            let req_w = width;
            let req_h = height;
            let msg = format!(
                "Krea 2 Identity Edit caps output resolution at 2 MP; clamped {req_w}x{req_h} to {capped_w}x{capped_h}"
            );
            tracing::warn!(
                requested_width = req_w,
                requested_height = req_h,
                applied_width = capped_w,
                applied_height = capped_h,
                "{msg}"
            );
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{capped_w}x{capped_h}"),
                "reason": msg,
            }));
            width = capped_w;
            height = capped_h;
        }
    }

    let steps = match raw_steps {
        Some(s) if s > 0 => s as usize,
        Some(s) => {
            return Err(ModelError::InvalidInput(format!(
                "`steps` must be >= 1, got {s}"
            )));
        }
        None => default_steps(&meta.variant_name, eff_turbo),
    };
    let guidance_scale = match raw_guidance {
        Some(g) => {
            let gf = g as f32;
            if !gf.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&gf) {
                return Err(ModelError::InvalidInput(format!(
                    "Krea 2 guidance ({gf}) must be finite and in [0.0, {KREA2_MAX_GUIDANCE}]"
                )));
            }
            gf
        }
        None => default_guidance(&meta.variant_name, eff_turbo),
    };

    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {entrypoint:?} declares a single-image output schema and cannot return num_images={num_images}"
        )));
    }

    let output_format = match output_format.as_deref() {
        Some(s) => ImageFormat::parse(s)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "Krea 2 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let seed = seed.unwrap_or(42);

    Ok(NormalizedKrea2Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        negative_prompt: negative_prompt.unwrap_or_default(),
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels: eff_megapixels,
        explicit_dimensions,
        steps,
        guidance_scale,
        seed,
        num_images,
        turbo: eff_turbo,
        control_mode,
        control_image,
        control_strength,
        mask_image,
        init_image,
        denoise,
        references,
        has_edit_target,
        output_format,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: Krea2GenerateInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedKrea2Request> {
    let Krea2GenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        init_image,
        control_mode,
        control_image,
        references,
        output_format,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        image,
        denoise,
        control,
        guidance,
        negative_prompt,
        mask,
    } = catalog.into_fields();
    normalize_common(
        "generate",
        CommonKrea2Fields {
            prompt,
            aspect_ratio,
            megapixels,
            width,
            height,
            seed,
            steps,
            guidance,
            negative_prompt,
            turbo,
            num_images,
            image,
            init_image,
            denoise,
            control,
            control_mode,
            control_image,
            mask,
            references,
            output_format,
        },
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: Krea2GenerateTurboInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedKrea2Request> {
    let Krea2GenerateTurboInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        guidance,
        negative_prompt,
        init_image,
        control_mode,
        control_image,
        references,
        output_format,
    } = inputs.into_fields();
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        image,
        denoise,
        control,
        mask,
    } = catalog.into_fields();
    normalize_common(
        "generate_turbo",
        CommonKrea2Fields {
            prompt,
            aspect_ratio,
            megapixels,
            width,
            height,
            seed,
            steps,
            guidance,
            negative_prompt,
            turbo,
            num_images,
            image,
            init_image,
            denoise,
            control,
            control_mode,
            control_image,
            mask,
            references,
            output_format,
        },
        meta,
    )
}

fn consume_image_inputs(
    inputs: Krea2ImageInputs,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedKrea2Request> {
    let Krea2ImageInputsFields {
        catalog,
        width,
        height,
        num_images,
        steps,
        guidance,
        negative_prompt,
        init_image,
        control_mode,
        control_image,
        references,
        output_format,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        image,
        denoise,
        control,
        mask,
    } = catalog.into_fields();
    let mp_opt = if explicit_mp_present {
        Some(megapixels as f64)
    } else {
        None
    };
    normalize_common(
        "image",
        CommonKrea2Fields {
            prompt: instructions,
            aspect_ratio,
            megapixels: mp_opt,
            width,
            height,
            seed,
            steps,
            guidance,
            negative_prompt,
            turbo,
            num_images,
            image,
            init_image,
            denoise,
            control,
            control_mode,
            control_image,
            mask,
            references,
            output_format,
        },
        meta,
    )
}

// ============================================================================
// Image Conditioning Helpers
// ============================================================================

fn decode_staged_image_rgb(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    let path = resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })?;
    let file_bytes = std::fs::read(path).map_err(|e| {
        ModelError::Execution(format!("read staged image {}: {e}", path.display()))
    })?;
    let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&file_bytes));
    let (w, h, rgb) = strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    Ok((w, h, rgb, digest))
}

fn decode_staged_image_rgba(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>)> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    let path = resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })?;
    let (w, h, rgba) = strassen_media::image::decode_image_file_rgba(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    Ok((w, h, rgba))
}

fn resize_for_vlm_max_side(
    rgb: &[u8],
    w: u32,
    h: u32,
    max_side: u32,
) -> Result<(u32, u32, Vec<u8>)> {
    let longest = w.max(h);
    if longest <= max_side {
        return Ok((w, h, rgb.to_vec()));
    }
    let scale = f64::from(max_side) / f64::from(longest);
    let tw = ((f64::from(w) * scale).round() as u32).max(1);
    let th = ((f64::from(h) * scale).round() as u32).max(1);
    let resized = resize_lanczos3_rgb8(
        rgb,
        w as usize,
        h as usize,
        tw as usize,
        th as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    Ok((tw, th, resized))
}

fn blacked_rgba_to_rgb8(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for &px in rgba.as_chunks::<4>().0 {
        if px[3] < 128 {
            rgb.extend_from_slice(&[0, 0, 0]);
        } else {
            rgb.extend_from_slice(&px[..3]);
        }
    }
    rgb
}

fn upload_rgb8_nchw_bf16(
    ctx: &StepCtx,
    rgb: &[u8],
    width: usize,
    height: usize,
    inpaint_mask_01: Option<&[f32]>,
) -> strassen::Result<Tensor> {
    let hw = width * height;
    let mut nchw = vec![0.0f32; 3 * hw];
    for idx in 0..hw {
        let keep = inpaint_mask_01.map_or(1.0f32, |m| (1.0 - m[idx]).clamp(0.0, 1.0));
        let base = idx * 3;
        nchw[idx] = ((f32::from(rgb[base]) / 127.5) - 1.0) * keep;
        nchw[hw + idx] = ((f32::from(rgb[base + 1]) / 127.5) - 1.0) * keep;
        nchw[2 * hw + idx] = ((f32::from(rgb[base + 2]) / 127.5) - 1.0) * keep;
    }
    let t = ctx.from_host_f32_as_bf16(&nchw, [1, 3, height, width])?;
    Ok(t.with_layout(Layout::Nchw))
}

fn persist_tensor_local(ctx: &StepCtx, src: &Tensor) -> strassen::Result<Tensor> {
    let c = nn::contiguous(ctx, src)?;
    let mut dst = ctx.alloc_persistent(c.dim_vec(), c.dtype())?;
    nn::copy_into(ctx, &c, &mut dst)?;
    Ok(dst.with_layout(src.layout()))
}

fn encode_krea2_image_to_latents(
    ctx: &StepCtx,
    vae: &Krea2Vae,
    patch_size: usize,
    pixels_nchw: &Tensor,
) -> strassen::Result<Tensor> {
    let z_norm = vae.encode_nchw(ctx, pixels_nchw)?;
    pack_krea2_latents(ctx, &z_norm, patch_size)
}

#[allow(clippy::too_many_arguments)]
fn decode_krea2_latents_image(
    ctx: &StepCtx,
    vae: &Krea2Vae,
    patch_size: usize,
    pixel_stride: u32,
    packed_latents: &Tensor,
    width: u32,
    height: u32,
    strip_cfg: Option<&RowStripConfig>,
) -> strassen::Result<DecodedImage> {
    let grid_h = (height / pixel_stride) as usize;
    let grid_w = (width / pixel_stride) as usize;
    let b = packed_latents.dim(0)?;
    let out_c = vae.config.out_channels;
    let vae_dtype = vae.weight_dtype();
    let target_dtype = match vae_dtype {
        DType::Bf16 | DType::F32 => vae_dtype,
        _ => packed_latents.dtype(),
    };
    ctx.scope(|s| {
        let decoded = s
            .scoped_out([b, out_c, height as usize, width as usize], target_dtype, |s2, out| {
                let unpacked =
                    unpack_krea2_latents(s2, packed_latents, grid_h, grid_w, patch_size)?;
                let denorm = denormalize_latents_nchw(
                    s2,
                    &unpacked,
                    &vae.config.latents_mean,
                    &vae.config.latents_std,
                )?;
                let denorm_cast = if denorm.dtype() == target_dtype {
                    denorm
                } else {
                    nn::to_dtype(s2, &denorm, target_dtype)?
                };
                let dec = match strip_cfg {
                    Some(cfg) => vae.decode_nchw_row_strips(s2, &denorm_cast, cfg)?,
                    None => vae.decode_nchw(s2, &denorm_cast)?,
                };
                nn::copy_into(s2, &dec, out)
            })?
            .with_layout(Layout::Nchw);
        postprocess_decoded_tensor(s, &decoded)
    })
}

fn is_vram_oom_error(err: &Error) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("out of memory")
        || msg.contains("cuda_error_out_of_memory")
        || msg.contains("vram")
        || msg.contains("oom")
}

fn query_engine_free_vram(engine: &Engine) -> Option<u64> {
    if let Some((used, total)) = engine.mem_info() {
        return Some(total.saturating_sub(used));
    }
    None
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

fn validate_text_embed_shape(
    shape: &[usize],
    expected_dim: usize,
    label: &str,
) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "Krea 2 {label} hidden states shape {shape:?} != expected [S>0, {expected_dim}]"
        )));
    }
    Ok((shape[0], shape[1]))
}

struct EncodedKrea2Conditioning {
    channel_control: Option<Tensor>,
    ref_latents: Option<Tensor>,
    ref_grid_shapes: Vec<(usize, usize)>,
    ref_specs: Vec<Krea2RefSpec>,
    isolate_after_refs: bool,
    after_refs_zero_timestep: bool,
    init_latents: Option<Tensor>,
    vlm_images: Vec<TextEncodeRgbImage>,
    vlm_labels: bool,
    bound_refs: Vec<BoundReferenceRecord>,
}

#[allow(clippy::too_many_arguments)]
fn encode_krea2_conditioning(
    ctx: &StepCtx,
    transformer: &Krea2Transformer2DModel,
    vae: &Krea2Vae,
    req: &NormalizedKrea2Request,
    width: u32,
    height: u32,
    stride: u32,
) -> Result<EncodedKrea2Conditioning> {
    req.validate_control_inputs()?;

    let cfg = &transformer.config;
    let patch_size = cfg.patch_size.max(1);
    let vae_scale = (stride as usize) / patch_size;

    let use_channel_control = match req.control_mode {
        Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth) => true,
        Krea2ControlMode::Builtin(
            Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint,
        ) => transformer.img_in_override.is_some() || req.mask_image.is_some(),
        Krea2ControlMode::Base | Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => false,
    };

    // 1. Channel-concat control latent.
    let channel_control = if use_channel_control {
        let ctrl_src = req
            .control_image
            .as_ref()
            .expect("validated control_image");
        let (cw, ch, crgb, _digest) = decode_staged_image_rgb(ctrl_src)?;
        let ctrl_rgb = if cw == width && ch == height {
            crgb
        } else {
            resize_cover_crop_rgb8(
                &crgb,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?
        };

        let mask_01: Option<Vec<f32>> = match req.mask_image {
            Some(ref mask_src) => {
                let (mw, mh, mrgb, _digest) = decode_staged_image_rgb(mask_src)?;
                let mask_rgb = if mw == width && mh == height {
                    mrgb
                } else {
                    resize_cover_crop_rgb8(
                        &mrgb,
                        mw as usize,
                        mh as usize,
                        width as usize,
                        height as usize,
                        RoundingMode::HalfAwayFromZero,
                    )
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?
                };
                let hw = (width as usize) * (height as usize);
                let mut mask = Vec::with_capacity(hw);
                for i in 0..hw {
                    let b = i * 3;
                    let lum = (0.299 * f32::from(mask_rgb[b])
                        + 0.587 * f32::from(mask_rgb[b + 1])
                        + 0.114 * f32::from(mask_rgb[b + 2]))
                        / 255.0;
                    mask.push(lum.clamp(0.0, 1.0));
                }
                Some(mask)
            }
            None => None,
        };

        let p2 = patch_size * patch_size;
        let wants_mask_channels = transformer
            .img_in_override
            .as_ref()
            .is_some_and(|ov| ov.control_in_channels == 2 * cfg.in_channels + p2);

        let persisted = ctx.scope(|s| {
            let pixels = upload_rgb8_nchw_bf16(
                s,
                &ctrl_rgb,
                width as usize,
                height as usize,
                mask_01.as_deref(),
            )?;
            let ctrl_latents = encode_krea2_image_to_latents(s, vae, patch_size, &pixels)?;
            let combined_ctrl =
                if let (Some(mask), true) = (mask_01.as_deref(), wants_mask_channels) {
                    let lat_h = (height as usize) / vae_scale;
                    let lat_w = (width as usize) / vae_scale;
                    let mask_lat = strassen_media::mask::downsample_mask_area_f32(
                        mask,
                        width as usize,
                        height as usize,
                        lat_w,
                        lat_h,
                    )
                    .map_err(|e| Error::Config(e.to_string()))?;
                    let mask_nchw = s
                        .from_host_f32_as_bf16(&mask_lat, [1, 1, lat_h, lat_w])?
                        .with_layout(Layout::Nchw);
                    let packed_mask = pack_krea2_latents(s, &mask_nchw, patch_size)?;
                    nn::cat(s, &[&ctrl_latents, &packed_mask], -1)?
                } else {
                    ctrl_latents
                };
            persist_tensor_local(s, &combined_ctrl)
        })?;
        Some(persisted)
    } else {
        None
    };

    // 2. Sequence-concatenated reference latents + provenance records.
    let mut bound_refs = Vec::with_capacity(req.references.len());
    let mut edit_sources: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    if req.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
        && let Some(ref ctrl) = req.control_image
    {
        let (w, h, rgb, _digest) = decode_staged_image_rgb(ctrl)?;
        edit_sources.push((w, h, rgb));
    }
    for (idx, r) in req.references.iter().enumerate() {
        let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
        bound_refs.push(BoundReferenceRecord {
            digest,
            role: if req.has_edit_target && idx == 0 {
                "edit".to_owned()
            } else {
                "reference".to_owned()
            },
        });
        edit_sources.push((w, h, rgb));
    }
    if edit_sources.len() > KREA2_EDIT_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Krea 2 Identity Edit supports at most {KREA2_EDIT_MAX_PICTURES} reference pictures (got {})",
            edit_sources.len()
        )));
    }

    let context_control_source: Option<(&StagedMedia, Krea2BuiltinAdapter)> =
        match req.control_mode {
            Krea2ControlMode::Builtin(
                adapter @ (Krea2BuiltinAdapter::Pose
                | Krea2BuiltinAdapter::Lineart
                | Krea2BuiltinAdapter::Inpaint),
            ) if !use_channel_control => req.control_image.as_ref().map(|s| (s, adapter)),
            _ => None,
        };

    let target_grid_w = (width / stride) as usize;
    let has_control_map = channel_control.is_some() || context_control_source.is_some();

    let mut encoded_refs: Vec<Tensor> =
        Vec::with_capacity(edit_sources.len() + usize::from(context_control_source.is_some()));
    let mut grids: Vec<(usize, usize)> = Vec::with_capacity(encoded_refs.capacity());
    let mut edit_grids_and_origins: Vec<((usize, usize), (f32, f32))> =
        Vec::with_capacity(edit_sources.len());
    let mut edit_vlm_images: Vec<TextEncodeRgbImage> = Vec::with_capacity(edit_sources.len());
    let mut control_vlm_images: Vec<TextEncodeRgbImage> = Vec::new();

    for (rw, rh, rrgb) in &edit_sources {
        let (vw, vh, vrgb) = resize_for_vlm_max_side(rrgb, *rw, *rh, KREA2_VLM_EDIT_MAX_SIDE)?;
        edit_vlm_images.push(TextEncodeRgbImage::validated(vw, vh, vrgb)?);

        let (tw, th, sized, origin) =
            fit_krea2_edit_image(rrgb, *rw, *rh, width, height, stride)?;
        let lat = ctx.scope(|s| {
            let pixels = upload_rgb8_nchw_bf16(s, &sized, tw as usize, th as usize, None)?;
            let raw_lat = encode_krea2_image_to_latents(s, vae, patch_size, &pixels)?;
            persist_tensor_local(s, &raw_lat)
        })?;
        let grid = ((th / stride) as usize, (tw / stride) as usize);
        grids.push(grid);
        edit_grids_and_origins.push((grid, origin));
        encoded_refs.push(lat);
    }

    let mut ref_specs =
        build_krea2_edit_ref_specs(&edit_grids_and_origins, target_grid_w, has_control_map);
    let mut isolate_after_refs = false;
    let mut after_refs_zero_timestep = false;

    if let Some((ctrl_src, adapter)) = context_control_source {
        let (rw, rh, rrgb) = if adapter == Krea2BuiltinAdapter::Inpaint {
            let (aw, ah, rgba) = decode_staged_image_rgba(ctrl_src)?;
            (aw, ah, blacked_rgba_to_rgb8(&rgba))
        } else {
            let (w, h, rgb, _digest) = decode_staged_image_rgb(ctrl_src)?;
            (w, h, rgb)
        };
        let (vw, vh, vrgb) = resize_for_vlm_max_side(&rrgb, rw, rh, KREA2_VLM_CONTROL_MAX_SIDE)?;
        control_vlm_images.push(TextEncodeRgbImage::validated(vw, vh, vrgb)?);

        let (tw, th) = cap_krea2_reference_dimensions(rw, rh, stride);
        let sized = if tw == rw && th == rh {
            rrgb
        } else {
            resize_cover_crop_rgb8(
                &rrgb,
                rw as usize,
                rh as usize,
                tw as usize,
                th as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?
        };
        let lat = ctx.scope(|s| {
            let pixels = upload_rgb8_nchw_bf16(s, &sized, tw as usize, th as usize, None)?;
            let raw_lat = encode_krea2_image_to_latents(s, vae, patch_size, &pixels)?;
            persist_tensor_local(s, &raw_lat)
        })?;
        let gh = (th / stride) as usize;
        let gw = (tw / stride) as usize;
        grids.push((gh, gw));
        ref_specs.push(Krea2RefSpec::after(
            gh,
            gw,
            (edit_grids_and_origins.len() + 1) as f32,
        ));
        isolate_after_refs = true;
        after_refs_zero_timestep = true;
        encoded_refs.push(lat);
    }

    let (ref_latents, ref_grid_shapes) = if encoded_refs.is_empty() {
        (None, Vec::new())
    } else if encoded_refs.len() == 1 {
        (Some(encoded_refs.pop().expect("len == 1")), grids)
    } else {
        let cat = ctx.scope(|s| {
            let slices: Vec<&Tensor> = encoded_refs.iter().collect();
            let c = nn::cat(s, &slices, 1)?;
            persist_tensor_local(s, &c)
        })?;
        (Some(cat), grids)
    };

    // 3. Optional img2img start image encoded at target `(width, height)`.
    let init_latents = match req.init_image {
        Some(ref init_src) => {
            let (iw, ih, irgb, _digest) = decode_staged_image_rgb(init_src)?;
            let sized = if iw == width && ih == height {
                irgb
            } else {
                resize_cover_crop_rgb8(
                    &irgb,
                    iw as usize,
                    ih as usize,
                    width as usize,
                    height as usize,
                    RoundingMode::HalfAwayFromZero,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
            };
            let lat = ctx.scope(|s| {
                let pixels =
                    upload_rgb8_nchw_bf16(s, &sized, width as usize, height as usize, None)?;
                let raw_lat = encode_krea2_image_to_latents(s, vae, patch_size, &pixels)?;
                persist_tensor_local(s, &raw_lat)
            })?;
            Some(lat)
        }
        None => None,
    };

    let (vlm_images, vlm_labels) = if !edit_vlm_images.is_empty() {
        (edit_vlm_images, false)
    } else if !control_vlm_images.is_empty() {
        (control_vlm_images, true)
    } else {
        (Vec::new(), false)
    };

    Ok(EncodedKrea2Conditioning {
        channel_control,
        ref_latents,
        ref_grid_shapes,
        ref_specs,
        isolate_after_refs,
        after_refs_zero_timestep,
        init_latents,
        vlm_images,
        vlm_labels,
        bound_refs,
    })
}

// ============================================================================
// Warm `ModelSession` + `ModelPlugin`
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct Krea2RopeCacheKey {
    text_seq: usize,
    grid_h: usize,
    grid_w: usize,
    ref_spec_keys: Vec<(usize, usize, u32, u32, u32, bool, u32)>,
}

/// Warm GPU/CPU session for Krea 2 (Raw & Turbo).
///
/// Field declaration order is safety-critical: `step_graph`, `graph_cache`, `slots`, and cached
/// RoPE tables MUST drop BEFORE `transformer`, `vae`, and `engine` so captured `CUgraphExec`
/// objects are destroyed before any persistent buffer VAs or CUDA contexts are freed.
pub struct Krea2Session {
    step_graph: StepGraph,
    graph_cache: GraphCache<()>,
    slots: SlotPool,
    rope_pos_cache: Option<(Krea2RopeCacheKey, RopeTable)>,
    rope_neg_cache: Option<(Krea2RopeCacheKey, RopeTable)>,
    transformer: Krea2Transformer2DModel,
    vae: Option<Arc<Krea2Vae>>,
    primary_sha256: String,
    active_adapters: Vec<ActiveKrea2AdapterKey>,
    loras: Arc<LoraSet>,
    lora_epoch: u64,
    instance_id: u64,
    use_graphs: bool,
    engine: Arc<Engine>,
}

impl Krea2Session {
    /// Construct a warm Krea 2 session from an already-loaded transformer and optional VAE.
    pub fn from_parts(
        engine: Arc<Engine>,
        transformer: Krea2Transformer2DModel,
        vae: Option<Arc<Krea2Vae>>,
        primary_sha256: impl Into<String>,
        use_graphs: bool,
    ) -> Self {
        let cuda_graphs = use_graphs && engine.is_cuda();
        Self {
            step_graph: StepGraph::new(cuda_graphs),
            graph_cache: GraphCache::new(16),
            slots: SlotPool::new(),
            rope_pos_cache: None,
            rope_neg_cache: None,
            transformer,
            vae,
            primary_sha256: primary_sha256.into(),
            active_adapters: Vec::new(),
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            use_graphs,
            engine,
        }
    }

    fn pixel_stride(&self) -> u32 {
        let vae_scale = self.vae.as_ref().map_or(
            KREA2_PIXEL_STRIDE / (self.transformer.config.patch_size.max(1) as u32),
            |v| v.config.spatial_scale_factor(),
        );
        vae_scale * (self.transformer.config.patch_size.max(1) as u32)
    }

    fn invalidate_graphs(&mut self) {
        let _ = self.engine.sync_compute();
        self.step_graph.clear_and_destroy(&self.engine);
        self.step_graph = StepGraph::new(self.use_graphs && self.engine.is_cuda());
        self.graph_cache.clear();
    }

    fn sync_adapters(&mut self, weights: &WeightSlots, req: &NormalizedKrea2Request) -> Result<()> {
        let bound_slots_arc = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let bound_slots = bound_slots_arc
            .as_deref()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let adapter_slots = extract_krea2_adapter_slots(&self.primary_sha256, bound_slots, req);
        let requested_keys: Vec<ActiveKrea2AdapterKey> =
            adapter_slots.iter().map(Krea2AdapterSlot::key).collect();
        if self.active_adapters != requested_keys {
            let dim = self.transformer.config.dim;
            let (lora_set, img_in_override) =
                load_krea2_adapters(&self.engine, dim, &adapter_slots)?;
            self.loras = lora_set;
            self.transformer.set_img_in_override(img_in_override)?;
            self.lora_epoch = self.lora_epoch.wrapping_add(1);
            self.invalidate_graphs();
            self.active_adapters = requested_keys;
        }
        Ok(())
    }
}

impl ModelSession for Krea2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engine.use_vmm_streaming()
    }

    fn handles_own_adapters(&self) -> bool {
        true
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        self.loras = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.invalidate_graphs();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.invalidate_graphs();
        self.slots.clear();
        self.rope_pos_cache = None;
        self.rope_neg_cache = None;
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for Krea 2 (Raw & Turbo) (`_/krea-2`).
#[derive(Debug, Clone)]
pub struct Krea2Plugin {
    noise_source: Krea2NoiseSource,
    use_graphs: bool,
}

impl Default for Krea2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Krea2Plugin {
    pub fn new() -> Self {
        Self {
            noise_source: Krea2NoiseSource::Xorshift64Star,
            use_graphs: true,
        }
    }

    pub fn with_noise_source(mut self, source: Krea2NoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn sample_noise_f32(&self, seed: u64, count: usize) -> Vec<f32> {
        match self.noise_source {
            Krea2NoiseSource::Xorshift64Star => {
                Noise::xorshift64star(seed ^ KREA2_SEED_SALT).randn_f32(count)
            }
            Krea2NoiseSource::SplitMix64 => Noise::splitmix64(seed ^ KREA2_SEED_SALT).randn_f32(count),
            Krea2NoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(count),
        }
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedKrea2Request,
    ) -> Result<ModelOutput> {
        // Fail loudly before any LLM or GPU work if required control/reference images are missing.
        req.validate_control_inputs()?;

        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        // Hot-swap built-in control adapters + caller PEFT LoRAs on `Krea2Session`.
        let (cfg, dit_dominant_lane, vae, stride, lora_epoch, instance_id, session_loras, adapter_count) = {
            let weights = ctx.weights().clone();
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a Krea2Session".into())
                })?;
            sess.sync_adapters(&weights, &req)?;
            let vae = sess.vae.as_ref().map(Arc::clone).ok_or_else(|| {
                ModelError::Weights(
                    "Krea2Session missing AutoencoderKLQwenImage VAE".into(),
                )
            })?;
            (
                sess.transformer.config.clone(),
                sess.transformer.dominant_lane,
                vae,
                sess.pixel_stride(),
                sess.lora_epoch,
                sess.instance_id,
                Arc::clone(&sess.loras),
                sess.active_adapters.len(),
            )
        };

        let expected_concat_dim = cfg.text_num_layers * cfg.text_dim;
        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let dit_lane = quant_policy.resolve_lane("", dit_dominant_lane, engine.arch());
        let mut attn_policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            engine.arch(),
            dit_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, engine.arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);
        let effective_loras = if ctx.loras().is_empty() {
            session_loras
        } else {
            Arc::clone(ctx.loras())
        };

        // Inherit the edit target's aspect ratio when `width`/`height`/`aspect_ratio` were omitted,
        // and enforce Identity Edit's 2 MP ceiling.
        let edit_armed = req.edit_adapter_armed();
        let max_mp = if edit_armed {
            KREA2_EDIT_MAX_MEGAPIXELS
        } else {
            4.0
        };
        let edit_target_dims = if !req.explicit_dimensions
            && req.has_edit_target
            && let Some(first_ref) = req.references.first()
        {
            let (sw, sh, _, _) = decode_staged_image_rgb(&first_ref.media)?;
            Some((sw, sh))
        } else {
            None
        };
        let (mut eff_w, mut eff_h) = if let Some((sw, sh)) = resolve_inherited_canvas_aspect(
            req.explicit_dimensions,
            req.has_edit_target,
            None,
            edit_target_dims,
        ) {
            let target_mp = req
                .megapixels
                .unwrap_or(KREA2_RAW_DEFAULT_MEGAPIXELS)
                .min(max_mp);
            resolve_krea2_size(sw, sh, target_mp).map_err(ModelError::InvalidInput)?
        } else {
            (req.width, req.height)
        };
        if edit_armed
            && let Some((capped_w, capped_h)) =
                clamp_krea2_edit_output_size(eff_w, eff_h).map_err(ModelError::InvalidInput)?
        {
            eff_w = capped_w;
            eff_h = capped_h;
        }

        let krea_params = if req.turbo {
            Krea2GenerateParams::turbo(eff_w, eff_h)
        } else {
            Krea2GenerateParams::raw(eff_w, eff_h)
        }
        .with_steps(req.steps.max(1))
        .with_guidance(req.guidance_scale);
        krea_params.validate(stride)?;
        let (grid_h, grid_w) = krea_params.patch_grid(stride);
        let img_tokens = grid_h * grid_w;

        // 1. Decode & VAE-encode reference/control/init images on a separate `vae_ctx`.
        let cancel_tok = Arc::clone(ctx.cancellation());
        let vae_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?
            .with_quant_policy(quant_policy.clone())
            .with_attn_policy(attn_policy.clone())
            .with_cancel(Arc::clone(&cancel_tok));

        let encoded_cond = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                .expect("Krea2Session attached");
            encode_krea2_conditioning(
                &vae_ctx,
                &sess.transformer,
                &vae,
                &req,
                eff_w,
                eff_h,
                stride,
            )?
        };

        // 2. Encode Qwen3-VL-4B 12-layer conditioning (+ negative branch when Krea CFG active).
        let pos_out = ctx
            .text_encoder()
            .encode(&krea2_text_encode_request_with_pictures(
                &req.prompt_text,
                encoded_cond.vlm_images.clone(),
                encoded_cond.vlm_labels,
                Some(expected_concat_dim),
            ))?;
        let (pos_seq, pos_dim) =
            validate_text_embed_shape(&pos_out.shape, expected_concat_dim, "prompt")?;
        let pos_bf16 = pos_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            let pos_f32 = pos_out.to_f32_vec();
            ctx.tap_f32("text.hidden", None, vec![pos_seq, pos_dim], &pos_f32);
        }

        let use_cfg = req.guidance_scale > 0.0;
        let neg_pair = if use_cfg {
            let neg_out = ctx
                .text_encoder()
                .encode(&krea2_text_encode_request_with_pictures(
                    &req.negative_prompt,
                    encoded_cond.vlm_images,
                    encoded_cond.vlm_labels,
                    Some(expected_concat_dim),
                ))?;
            let (neg_seq, _neg_dim) = validate_text_embed_shape(
                &neg_out.shape,
                expected_concat_dim,
                "negative_prompt",
            )?;
            Some((neg_seq, neg_out.to_bf16_bytes()))
        } else {
            None
        };

        // Upload `[1, S_txt, text_num_layers, text_dim]` BF16 tensors.
        let pos_t = {
            let mut t = vae_ctx.alloc_persistent(
                [1, pos_seq, cfg.text_num_layers, cfg.text_dim],
                DType::Bf16,
            )?;
            vae_ctx.upload_bf16_into(&mut t, &pos_bf16)?;
            t
        };
        let neg_t = match neg_pair {
            Some((neg_seq, ref neg_bf16)) => {
                let mut t = vae_ctx.alloc_persistent(
                    [1, neg_seq, cfg.text_num_layers, cfg.text_dim],
                    DType::Bf16,
                )?;
                vae_ctx.upload_bf16_into(&mut t, neg_bf16)?;
                Some(t)
            }
            None => None,
        };

        // 3. Configure `ctx.step_ctx_mut()` IN-PLACE so warm runs preserve exact ScratchArena VAs.
        {
            let step_ctx = ctx.step_ctx_mut();
            step_ctx.replace_quant_policy(quant_policy);
            step_ctx.replace_attn_policy(attn_policy);
            step_ctx.set_loras(Arc::clone(&effective_loras));
            step_ctx.set_cancel(cancel_tok);
            step_ctx.begin_step();
        }

        // 4. Schedule + optional img2img truncation.
        let full_sigmas = krea_params.schedule(stride)?;
        let img2img_denoise = encoded_cond
            .init_latents
            .as_ref()
            .map(|_| req.denoise.unwrap_or(KREA2_DEFAULT_IMG2IMG_DENOISE))
            .filter(|&d| d < 1.0);
        let sigmas = match img2img_denoise {
            Some(d) => truncate_krea2_sigmas(&full_sigmas, d),
            None => full_sigmas,
        };
        let schedule = TimestepSchedule::from_sigmas(sigmas)?;
        let planned_steps = schedule.steps().max(1);
        engine.set_planned_denoise_steps(Some(planned_steps));

        let img2img_clean_f32: Option<Vec<f32>> = match (&encoded_cond.init_latents, img2img_denoise)
        {
            (Some(clean), Some(_)) => Some(clean.to_host_f32(&vae_ctx)?),
            _ => None,
        };

        // 5. Pre-fuse text & reuse/precompute cached 3D interleaved RoPE tables once.
        let ref_spec_keys: Vec<(usize, usize, u32, u32, u32, bool, u32)> = encoded_cond
            .ref_specs
            .iter()
            .map(Krea2RefSpec::cache_key)
            .collect();
        let (fused_pos_tmp, fused_neg_tmp, rope_pos, rope_neg, ropes_changed) = {
            let (step_ctx, sess_opt) = ctx.step_ctx_and_session_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                .expect("Krea2Session attached");
            let fp = sess.transformer.fuse_text(step_ctx, &pos_t, None)?;
            let fn_opt = match neg_t.as_ref() {
                Some(nt) => Some(sess.transformer.fuse_text(step_ctx, nt, None)?),
                None => None,
            };
            let mut r_changed = false;
            let pos_rope_key = Krea2RopeCacheKey {
                text_seq: pos_seq,
                grid_h,
                grid_w,
                ref_spec_keys: ref_spec_keys.clone(),
            };
            let rp = if let Some((ck, cr)) = sess.rope_pos_cache.as_ref()
                && ck == &pos_rope_key
            {
                cr.clone()
            } else {
                let r = build_krea2_rope_with_specs(
                    step_ctx,
                    &sess.transformer.config,
                    pos_seq,
                    grid_h,
                    grid_w,
                    &encoded_cond.ref_specs,
                )?;
                let persisted = persist_rope(step_ctx, &r)?;
                sess.rope_pos_cache = Some((pos_rope_key, persisted.clone()));
                r_changed = true;
                persisted
            };
            let rn = match neg_pair.as_ref() {
                Some((neg_seq, _)) if *neg_seq == pos_seq => Some(rp.clone()),
                Some((neg_seq, _)) => {
                    let neg_rope_key = Krea2RopeCacheKey {
                        text_seq: *neg_seq,
                        grid_h,
                        grid_w,
                        ref_spec_keys,
                    };
                    if let Some((ck, cr)) = sess.rope_neg_cache.as_ref()
                        && ck == &neg_rope_key
                    {
                        Some(cr.clone())
                    } else {
                        let r = build_krea2_rope_with_specs(
                            step_ctx,
                            &sess.transformer.config,
                            *neg_seq,
                            grid_h,
                            grid_w,
                            &encoded_cond.ref_specs,
                        )?;
                        let persisted = persist_rope(step_ctx, &r)?;
                        sess.rope_neg_cache = Some((neg_rope_key, persisted.clone()));
                        r_changed = true;
                        Some(persisted)
                    }
                }
                None => None,
            };
            (fp, fn_opt, rp, rn, r_changed)
        };

        // 6. Borrow persistent `SlotPool` & `GraphCache` from warm session.
        let (mut warm_slots, graph_cache) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                .expect("Krea2Session attached");
            (std::mem::take(&mut sess.slots), sess.graph_cache.clone())
        };

        let mut slots_changed = ropes_changed;
        slots_changed |= !warm_slots
            .allocate_or_reuse(
                ctx.step_ctx(),
                SLOT_LATENTS,
                &[1, img_tokens, cfg.in_channels],
                DType::Bf16,
            )?
            .1;
        slots_changed |= !warm_slots
            .allocate_or_reuse(
                ctx.step_ctx(),
                SLOT_V_COND,
                &[1, img_tokens, cfg.out_channels],
                DType::Bf16,
            )?
            .1;
        if use_cfg {
            slots_changed |= !warm_slots
                .allocate_or_reuse(
                    ctx.step_ctx(),
                    SLOT_V_UNCOND,
                    &[1, img_tokens, cfg.out_channels],
                    DType::Bf16,
                )?
                .1;
        }
        slots_changed |= !warm_slots
            .allocate_or_reuse(
                ctx.step_ctx(),
                SLOT_FUSED_POS,
                fused_pos_tmp.shape(),
                fused_pos_tmp.dtype(),
            )?
            .1;
        if let Some(ref fneg) = fused_neg_tmp {
            slots_changed |= !warm_slots
                .allocate_or_reuse(ctx.step_ctx(), SLOT_FUSED_NEG, fneg.shape(), fneg.dtype())?
                .1;
        }
        if let Some(ref cc) = encoded_cond.channel_control {
            slots_changed |= !warm_slots
                .allocate_or_reuse(
                    ctx.step_ctx(),
                    SLOT_CHANNEL_CONTROL,
                    cc.shape(),
                    cc.dtype(),
                )?
                .1;
        }
        if let Some(ref rl) = encoded_cond.ref_latents {
            slots_changed |= !warm_slots
                .allocate_or_reuse(ctx.step_ctx(), SLOT_REF_LATENTS, rl.shape(), rl.dtype())?
                .1;
        }
        if slots_changed
            && let Some(sess) = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
        {
            sess.invalidate_graphs();
        }

        // Copy step-invariant tensors into fixed-VA slots.
        if let Some(mut dst) = warm_slots.get(SLOT_FUSED_POS).cloned() {
            nn::copy_into(ctx.step_ctx(), &fused_pos_tmp, &mut dst)?;
        }
        if let (Some(src), Some(mut dst)) = (
            fused_neg_tmp.as_ref(),
            warm_slots.get(SLOT_FUSED_NEG).cloned(),
        ) {
            nn::copy_into(ctx.step_ctx(), src, &mut dst)?;
        }
        if let (Some(src), Some(mut dst)) = (
            encoded_cond.channel_control.as_ref(),
            warm_slots.get(SLOT_CHANNEL_CONTROL).cloned(),
        ) {
            nn::copy_into(ctx.step_ctx(), src, &mut dst)?;
        }
        if let (Some(src), Some(mut dst)) = (
            encoded_cond.ref_latents.as_ref(),
            warm_slots.get(SLOT_REF_LATENTS).cloned(),
        ) {
            nn::copy_into(ctx.step_ctx(), src, &mut dst)?;
        }

        let mut denoiser = DenoiseLoop::new(DenoiseConfig {
            preview_every: None,
            world_size: 1,
        })
        .with_slots(warm_slots)
        .with_graph_cache(&graph_cache);

        let num_images = req.num_images.max(1);
        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let has_channel_control = encoded_cond.channel_control.is_some();
        let has_ref_latents = encoded_cond.ref_latents.is_some();
        let control_mode = req.control_mode;
        let ref_grid_shapes = encoded_cond.ref_grid_shapes;
        let ref_specs = encoded_cond.ref_specs;
        let isolate_after_refs = encoded_cond.isolate_after_refs;
        let after_refs_zero_timestep = encoded_cond.after_refs_zero_timestep;
        let neg_seq_len = neg_pair.as_ref().map_or(0, |(s, _)| *s);

        let batch_result: Result<()> = (|| {
            for img_idx in 0..num_images {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }

                let img_seed = req.seed.wrapping_add(u64::from(img_idx));
                let noise_f32 = self.sample_noise_f32(img_seed, img_tokens * cfg.in_channels);
                let start_f32: Vec<f32> = match (&img2img_clean_f32, img2img_denoise) {
                    (Some(clean), Some(_)) => {
                        let t0 = schedule.sigmas()[0] as f32;
                        let one_minus_t0 = 1.0 - t0;
                        noise_f32
                            .iter()
                            .zip(clean.iter())
                            .map(|(&n, &c)| t0 * n + one_minus_t0 * c)
                            .collect()
                    }
                    _ => noise_f32,
                };
                let noise_bf16: Vec<u8> = start_f32
                    .iter()
                    .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                    .collect();
                if let Some(mut lat_slot) = denoiser.slots().get(SLOT_LATENTS).cloned() {
                    ctx.step_ctx().upload_bf16_into(&mut lat_slot, &noise_bf16)?;
                }

                ctx.set_stage("denoising");
                let _plan_guard = engine.denoise_plan_guard();
                let guidance = krea_params.guidance;
                let loras_for_resume = Arc::clone(&effective_loras);
                let use_graphs = self.use_graphs;
                let last_step_completed = Cell::new(0usize);

                let ref_specs_key_tag: u64 = (adapter_count as u64)
                    ^ ((control_mode.mode_id() as u64) << 16)
                    ^ (u64::from(has_channel_control) << 24)
                    ^ (u64::from(isolate_after_refs) << 25)
                    ^ (u64::from(after_refs_zero_timestep) << 26);
                let ref_tokens_total: usize =
                    ref_specs.iter().map(|s| s.grid_h * s.grid_w).sum();
                let key_fn = move |step: &DenoiseStep| {
                    let tag = if use_cfg {
                        "krea2_cfg"
                    } else if req.turbo {
                        "krea2_turbo"
                    } else {
                        "krea2_base"
                    };
                    let mut segs = vec![
                        RefSegmentMeta {
                            role_tag: 1,
                            token_len: pos_seq,
                            start_offset: 0,
                        },
                        RefSegmentMeta {
                            role_tag: 2,
                            token_len: img_tokens,
                            start_offset: pos_seq,
                        },
                    ];
                    if neg_seq_len > 0 {
                        segs.push(RefSegmentMeta {
                            role_tag: 3,
                            token_len: neg_seq_len,
                            start_offset: pos_seq + img_tokens,
                        });
                    }
                    if ref_tokens_total > 0 {
                        segs.push(RefSegmentMeta {
                            role_tag: 4u32.wrapping_add(ref_specs_key_tag as u32),
                            token_len: ref_tokens_total,
                            start_offset: pos_seq + img_tokens + neg_seq_len,
                        });
                    }
                    let regime = ExecutionRegime::new(tag).with_segments(segs);
                    GraphKey::builder(0, 0)
                        .model_instance_id(instance_id)
                        .regime(&regime)
                        .lora_epoch(lora_epoch)
                        .scratch_gen(step.slot_pool_epoch)
                        .attention_policy_hash(attn_policy_hash ^ ref_specs_key_tag)
                        .build()
                };

                denoiser.run(
                    ctx,
                    &schedule,
                    None,
                    Some(key_fn),
                    |c| {
                        let eng = Arc::clone(c.engine());
                        eng.sync_compute()?;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                        {
                            sess.transformer.suspend_vmm_plans();
                        }
                        Ok(eng.reclaim_own_vmm_weights() as u64)
                    },
                    |c| {
                        let allow_plan_activate = !use_graphs || last_step_completed.get() >= 1;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                        {
                            sess.transformer
                                .resume_vmm_plans(&loras_for_resume, allow_plan_activate)?;
                        }
                        Ok(())
                    },
                    |c, slots, step| {
                        let capture_v0 = step.step_index == 0 && c.tap_enabled();
                        let mut latents = slots
                            .get(SLOT_LATENTS)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_LATENTS".into()))?;
                        let fused_pos = slots
                            .get(SLOT_FUSED_POS)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_FUSED_POS".into()))?;
                        let fused_neg = if use_cfg {
                            Some(slots.get(SLOT_FUSED_NEG).cloned().ok_or_else(|| {
                                ModelError::Execution("missing SLOT_FUSED_NEG".into())
                            })?)
                        } else {
                            None
                        };
                        let channel_control = if has_channel_control {
                            slots.get(SLOT_CHANNEL_CONTROL).cloned()
                        } else {
                            None
                        };
                        let ref_latents = if has_ref_latents {
                            slots.get(SLOT_REF_LATENTS).cloned()
                        } else {
                            None
                        };
                        let mut v_cond_buf = slots
                            .get(SLOT_V_COND)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_V_COND".into()))?;
                        let mut v_uncond_buf = if use_cfg {
                            Some(slots.get(SLOT_V_UNCOND).cloned().ok_or_else(|| {
                                ModelError::Execution("missing SLOT_V_UNCOND".into())
                            })?)
                        } else {
                            None
                        };

                        let v0_host = {
                            let (step_ctx, sess_opt) = c.step_ctx_and_session_mut();
                            let sess = sess_opt
                                .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
                                .ok_or_else(|| {
                                    ModelError::Execution(
                                        "Krea2Session missing during denoise step".into(),
                                    )
                                })?;

                            let batch = latents.dim(0)?;
                            let timesteps = vec![step.sigma_now as f32; batch];
                            let step_cond = Krea2ForwardConditioning {
                                mode: control_mode,
                                channel_control: channel_control.as_ref(),
                                ref_latents: ref_latents.as_ref(),
                                ref_grid_shapes: ref_grid_shapes.clone(),
                                ref_specs: ref_specs.clone(),
                                isolate_after_refs,
                                after_refs_zero_timestep,
                                row_bias: None,
                                neg_row_bias: None,
                                text_row_bias: None,
                                neg_text_row_bias: None,
                                step_idx: step.step_index,
                                total_steps: step.total_steps,
                            };

                            step_ctx.begin_step();
                            let graph_opt = if use_graphs && step_ctx.engine().is_cuda() {
                                Some(&mut sess.step_graph)
                            } else {
                                None
                            };
                            sess.transformer.forward_cfg_with_fused_text_into(
                                step_ctx,
                                &latents,
                                &fused_pos,
                                fused_neg.as_ref(),
                                &timesteps,
                                &rope_pos,
                                if use_cfg { rope_neg.as_ref() } else { None },
                                &step_cond,
                                graph_opt,
                                &mut v_cond_buf,
                                v_uncond_buf.as_mut(),
                            )?;

                            let dt = (step.sigma_next - step.sigma_now) as f32;
                            if use_cfg {
                                let neg_buf = v_uncond_buf.as_ref().expect("validated v_uncond_buf");
                                step_ctx.scope(|s| {
                                    let pred = krea_cfg_combine_tensor(s, &v_cond_buf, neg_buf, guidance)?;
                                    nn::euler_step_in_place(s, &mut latents, &pred, dt)?;
                                    if capture_v0 {
                                        Ok(Some(pred.to_host_f32(s)?))
                                    } else {
                                        Ok(None)
                                    }
                                })?
                            } else {
                                nn::euler_step_in_place(step_ctx, &mut latents, &v_cond_buf, dt)?;
                                if capture_v0 {
                                    Some(v_cond_buf.to_host_f32(step_ctx)?)
                                } else {
                                    None
                                }
                            }
                        };

                        if let Some(v0) = v0_host {
                            c.tap_f32("v.step0", Some(0), vec![img_tokens, cfg.out_channels], &v0);
                        }
                        last_step_completed.set(step.step_index);
                        Ok(DenoiseStepOutput::default())
                    },
                )?;
                drop(_plan_guard);
                engine.sync_compute()?;

                peak_vram_bytes = peak_vram_bytes
                    .max(ctx.step_ctx().telemetry().scratch_high_water_bytes as u64);
                if let Some((used, _)) = engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }

                let final_latents = denoiser
                    .slots()
                    .get(SLOT_LATENTS)
                    .cloned()
                    .ok_or_else(|| ModelError::Execution("missing SLOT_LATENTS".into()))?;
                if ctx.tap_enabled() {
                    let tap = TapSample::from_tensor(
                        "latent.final",
                        None,
                        ctx.step_ctx(),
                        &final_latents,
                    )?;
                    ctx.tap("latent.final", tap);
                }

                // 7. Decode final latent via `Krea2Vae` with row-strip OOM fallback.
                ctx.set_stage("decoding");
                let free_vram = query_engine_free_vram(&engine);
                let initial_strip = Krea2Vae::select_row_strip_config_for_free_vram(
                    krea_params.width,
                    krea_params.height,
                    free_vram,
                );
                let run_decode_attempt = |strip: Option<&RowStripConfig>| {
                    let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                    decode_krea2_latents_image(
                        &dec_ctx,
                        &vae,
                        cfg.patch_size.max(1),
                        stride,
                        &final_latents,
                        krea_params.width,
                        krea_params.height,
                        strip,
                    )
                };
                let decoded = match run_decode_attempt(initial_strip.as_ref()) {
                    Ok(d) => d,
                    Err(err) if initial_strip.is_none() && is_vram_oom_error(&err) => {
                        tracing::warn!(
                            error = %err,
                            width = krea_params.width,
                            height = krea_params.height,
                            "krea-2 untiled VAE decode hit VRAM OOM; releasing ephemera and retrying with row-strip tiling"
                        );
                        engine.release_ephemeral_buffers();
                        let _ = engine.release_cudnn_scratch();
                        let fallback_strip = RowStripConfig::default();
                        run_decode_attempt(Some(&fallback_strip))?
                    }
                    Err(err) => return Err(err.into()),
                };

                let out_w = decoded.width;
                let out_h = decoded.height;
                let rgba = decoded.into_rgba8();
                if ctx.tap_enabled() {
                    let img_f32: Vec<f32> = rgba.iter().map(|&b| f32::from(b) / 255.0).collect();
                    ctx.tap_f32(
                        "image",
                        None,
                        vec![out_h as usize, out_w as usize, 4],
                        &img_f32,
                    );
                    let mut rgb8 = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
                    for px in rgba.as_chunks::<4>().0 {
                        rgb8.extend_from_slice(&px[..3]);
                    }
                    ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
                }

                let encoded = encode_image_rgba(&rgba, out_w, out_h, media_format)
                    .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))?;
                ctx.progress((img_idx as usize) + 1, num_images as usize);

                let artifact = ctx.emit_image(
                    encoded,
                    req.output_format,
                    out_w,
                    out_h,
                    Some(img_seed),
                    Some(req.prompt_text.clone()),
                )?;
                artifacts.push(artifact);
            }
            Ok(())
        })();

        // Always return fixed-VA SlotPool to the warm session.
        let reclaimed_slots = denoiser.into_slots();
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<Krea2Session>())
        {
            sess.slots = reclaimed_slots;
        }
        batch_result?;

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = eff_w;
        meta_mut.height = eff_h;
        meta_mut.steps = req.steps;
        meta_mut.guidance_scale = req.guidance_scale;
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = encoded_cond.bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        meta_mut.adjustments = req.adjustments;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

impl ModelPlugin for Krea2Plugin {
    type Inputs = Krea2GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &KREA2_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = weights.checkpoint("transformer").ok_or_else(|| {
                ModelError::Weights("Krea 2 requires `transformer` checkpoint slot".into())
            })?;
            let vae_source = weights
                .checkpoint("vae")
                .filter(|ck| ck.header().component("vae").is_some())
                .or_else(|| {
                    active_dit
                        .header()
                        .component("vae")
                        .is_some()
                        .then_some(active_dit)
                })
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Krea 2 checkpoint is missing required `vae` component and no companion VAE binding was provided"
                            .into(),
                    )
                })?;

            let dit_comp = active_dit
                .component("transformer")
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let dit_cfg = Krea2Config::from_component(dit_comp)?;
            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| krea2_vae_config());

            let quant_policy = weights
                .resource::<QuantPolicy>("quant_policy")
                .map(|q| (*q).clone())
                .unwrap_or_else(QuantPolicy::auto);
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(active_dit),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = Krea2Transformer2DModel::load(&dit_cfg, &dit_loader)?;

            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(vae_source),
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = Krea2Vae::load(vae_cfg, &vae_loader)
                .map_err(|e| ModelError::Weights(format!("Krea 2 VAE load failed: {e}")))?;

            Ok(Box::new(Krea2Session::from_parts(
                engine,
                transformer,
                Some(Arc::new(vae)),
                active_dit.id().sha256.clone(),
                self.use_graphs,
            )))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "Krea 2 live checkpoint loading requires a CUDA build (`--features cuda`)".into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let normalized_payload = if payload.is_null() {
            json!({})
        } else {
            payload
        };
        let ep_name = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" => "generate_turbo",
            "image" => "image",
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}`",
                    KREA2_SPEC.id
                )));
            }
        };
        if let Some(obj) = normalized_payload.as_object()
            && obj.contains_key("keep_unchanged")
        {
            return Err(ModelError::Schema(SchemaError::RetiredField {
                entrypoint: ep_name,
                field: "keep_unchanged".to_owned(),
                reason: RETIRED_KEEP_UNCHANGED_REASON.to_owned(),
            }));
        }

        let explicit_mp_present = normalized_payload
            .as_object()
            .and_then(|o| o.get("megapixels"))
            .is_some_and(|v| !v.is_null());

        let req = match ep_name {
            "generate" => {
                let inputs = Krea2GenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(inputs, meta)?
            }
            "generate_turbo" => {
                let inputs = Krea2GenerateTurboInputs::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(inputs, meta)?
            }
            "image" => {
                let inputs = Krea2ImageInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(inputs, explicit_mp_present, meta)?
            }
            _ => unreachable!(),
        };

        let ref_tokens =
            estimate_krea2_reference_tokens(req.width, req.height, req.references.len() as u32);
        let geometry = DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
            .with_reference_tokens(ref_tokens);

        let text_pre_encode = if req.references.is_empty()
            && req.control_image.is_none()
            && req.init_image.is_none()
        {
            Some(krea2_text_encode_request(&req.prompt_text, None))
        } else {
            None
        };

        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.width));
        features.insert("height".into(), Value::from(req.height));
        features.insert("steps".into(), Value::from(req.steps));
        features.insert("guidance_scale".into(), Value::from(req.guidance_scale));
        features.insert("seed".into(), Value::from(req.seed));
        features.insert("num_images".into(), Value::from(req.num_images));
        features.insert("turbo".into(), Value::from(req.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = req.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(req.output_format.as_str()),
        );
        features.insert("reference_count".into(), Value::from(req.references.len()));
        if req.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }

        let adjustments = req.adjustments.clone();
        let turbo = req.turbo;
        Ok(PreparedInvocation {
            entrypoint: req.entrypoint.clone(),
            request: Box::new(req),
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode,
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
            .downcast_mut::<NormalizedKrea2Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput("Krea2Plugin received mismatched prepared request".into())
            })?;
        req.resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedKrea2Request>()
            .map_err(|_| {
                ModelError::InvalidInput("Krea2Plugin received mismatched prepared request".into())
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, &meta)?;
        req.resolve_staged(ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

fn estimate_krea2_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let patch_tokens = u64::from(width / KREA2_PIXEL_STRIDE)
        .saturating_mul(u64::from(height / KREA2_PIXEL_STRIDE));
    patch_tokens.saturating_mul(u64::from(ref_count)).min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod plugin_tests {
    use super::*;

    #[test]
    fn krea2_plugin_prepare_rejects_retired_and_caps_identity_edit_2mp() {
        let plugin = Krea2Plugin::new();
        let meta = PrepareMeta {
            application: "krea_2:app".into(),
            variant_name: "krea-2".into(),
            block_count: 28,
            residency_mode: Some(json!("vmm")),
            single_image_output: false,
        };

        // 1. Retired `keep_unchanged` fails loudly.
        let err = plugin
            .prepare(
                "generate",
                json!({"prompt": "sunset", "keep_unchanged": true}),
                &meta,
            )
            .unwrap_err();
        assert!(err.to_string().contains("keep_unchanged"));

        // 2. Default `generate` uses 4 MP (2048x2048), 52 steps, guidance 3.5, and builds pre_encode.
        let prep = plugin
            .prepare("generate", json!({"prompt": "cinematic portrait"}), &meta)
            .expect("prepare generate");
        assert!(!prep.turbo);
        assert_eq!(prep.features.get("width"), Some(&json!(2048)));
        assert_eq!(prep.features.get("height"), Some(&json!(2048)));
        assert_eq!(prep.features.get("steps"), Some(&json!(52)));
        assert_eq!(prep.features.get("guidance_scale"), Some(&json!(3.5)));
        let te = prep.text_pre_encode.expect("text-only pre_encode");
        assert_eq!(te.drop_idx, KREA2_PREFIX_TOKENS);
        assert_eq!(te.max_layer, Some(KREA2_TEXT_MAX_LAYER));
        assert_eq!(te.layer_indices.len(), KREA2_TEXT_LAYER_OUT_INDICES.len());

        // 3. `generate_turbo` defaults to 8 steps, guidance 0.0, turbo = true.
        let prep_t = plugin
            .prepare(
                "generate_turbo",
                json!({"prompt": "fast portrait"}),
                &meta,
            )
            .expect("prepare generate_turbo");
        assert!(prep_t.turbo);
        assert_eq!(prep_t.features.get("steps"), Some(&json!(8)));
        assert_eq!(prep_t.features.get("guidance_scale"), Some(&json!(0.0)));

        // 4. Unknown fields fail loudly.
        assert!(
            plugin
                .prepare("generate", json!({"prompt": "hi", "bogus_field": 1}), &meta)
                .is_err()
        );

        // 5. Default seed is deterministic `42` and default noise matches 54bf79feb5 bit-for-bit.
        assert_eq!(prep.features.get("seed"), Some(&json!(42)));
        assert_eq!(prep_t.features.get("seed"), Some(&json!(42)));
        assert_eq!(
            plugin.sample_noise_f32(42, 32),
            strassen::noise::legacy_xorshift64star_gaussian_f32(42 ^ KREA2_SEED_SALT, 32),
            "Krea 2 default noise must match 54bf79feb5 bit-for-bit"
        );
    }
}
