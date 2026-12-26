//! Thin `ModelPlugin` and warm `ModelSession` adapter for Krea 2 (Raw & Turbo, `_/krea-2`),
//! delegating planning, residency, CUDA graph capture, and execution directly to
//! `strassen::author` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use cozy_model_catalog::models::krea_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as KREA2_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{LoraDelta, LoraSet, QuantPolicy, parse_lora_key};
use strassen::author::{
    AuthorError, MemoryWeightResolver, WeightResolver, decode_f32_slice, encode_f32_slice,
};
use strassen::ctx::StepCtx;
use strassen::diffusion::TimestepSchedule;
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OomStepDownRunner, OpGraph, PlanError, PlanLadder, ResidencyMode, StepDownAttempt,
    StepDownOutcome, StepDownReceipt, ValId, WeightByteSource, WeightEncoding, compile_plan_ladder,
};
use strassen::noise::Noise;
use strassen::{DType, DenoiseGeometry, Error, Layout};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::qwen_image::{
    DecodedImage, QwenImage21VaeConfig, RowStripConfig, denormalize_latents_nchw,
    postprocess_decoded_tensor,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::resolve_inherited_canvas_aspect;
use strassen_media::resize::{
    RoundingMode, center_crop_rgb_u8, resize_cover_crop_rgb8, resize_lanczos3_rgb8,
};
use strassen_model::media::decode_staged_image_rgb;
use strassen_model::output::{ImageTaps, emit_rgba8_image_with_taps};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, BoundReferenceRecord, ModelError,
    ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation, Result,
    RunCtx, TextEncodeRequest, TextEncodeRgbImage, VRAM_BUDGET_BYTES_RESOURCE_KEY,
    VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots,
};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::config::{
    KREA2_MAX_GUIDANCE, KREA2_MAX_TEXT_TOKENS, KREA2_PIXEL_STRIDE, KREA2_PREFIX_TOKENS,
    KREA2_PROMPT_PREFIX, KREA2_PROMPT_SUFFIX, KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS,
    KREA2_TEXT_LAYER_OUT_INDICES, KREA2_TEXT_MAX_LAYER, KREA2_TURBO_DEFAULT_GUIDANCE,
    KREA2_TURBO_DEFAULT_STEPS, Krea2BuiltinAdapter, Krea2Config, Krea2GenerateParams, Krea2Vae,
    krea_cfg_combine, krea2_vae_config,
};
use crate::model::{
    Krea2ControlMode, Krea2RefSpec, Krea2StepSpec, derive_manifest_from_author_forward,
    encode_krea2_rope_tables_f32, krea2_position_ids_with_specs, pack_krea2_latents_f32,
    record_krea2_step_graph, record_krea2_text_fusion_graph, sinusoidal_timestep_bytes,
    synthetic_tensor_values, unpack_krea2_latents_f32,
};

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

/// Truncate a Krea 2 sigma schedule (`[1.0, ..., 0.0]`) at `denoise` for img2img execution.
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
    let (ih, iw, h, w) = (f64::from(src_h), f64::from(src_w), f64::from(out_h), f64::from(out_w));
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
    let origin_row = ((f64::from(out_h) - f64::from(new_h)) / f64::from(stride) / 2.0).max(0.0) as f32;
    let origin_col = ((f64::from(out_w) - f64::from(new_w)) / f64::from(stride) / 2.0).max(0.0) as f32;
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
            let origin_col = if free_layout { target_grid_w as f32 } else { *oc };
            vec![Krea2RefSpec::before(*gh, *gw, 1.0, *or, origin_col, KREA2_EDIT_REF_BOOST)]
        }
        [((gh0, gw0), (or0, oc0)), ((gh1, gw1), (or1, _oc1)), ..] => vec![
            Krea2RefSpec::before(*gh0, *gw0, 1.0, *or0, *oc0, 1.0),
            Krea2RefSpec::before(*gh1, *gw1, 2.0, *or1, target_grid_w as f32, KREA2_EDIT_REF_BOOST),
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
        (format!("{KREA2_PROMPT_PREFIX}{heads}{prompt}{KREA2_PROMPT_SUFFIX}"), 0)
    };
    let mut req = TextEncodeRequest::new(formatted, max_tokens)
        .with_layer_indices(KREA2_TEXT_LAYER_OUT_INDICES.iter().map(|&l| l as i32).collect())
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
// Adapter Selection & Backend-Agnostic WeightByteSource (LoRA + img_in Override)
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

#[derive(Debug, Clone)]
struct Krea2ImgInOverrideData {
    control_in_channels: usize,
    weight_bytes: Vec<u8>,
    bias_bytes: Vec<u8>,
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
    let tail = slot_name.rsplit('.').next().unwrap_or(slot_name).trim().to_ascii_lowercase();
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
        "turbo" | "turbo_lora" | "restore_lora" | "distill_lora" | "face_identity" | "birefnet" | "upscaler" | "rewriter"
    )
}

fn checkpoint_has_krea2_adapter_tensors(ck: &Checkpoint) -> bool {
    let Some(tf) = ck.header().component("transformer") else { return false; };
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
        if ck.id().sha256 == primary_sha || !checkpoint_has_krea2_adapter_tensors(ck) {
            continue;
        }
        if let Some(builtin) = parse_krea2_slot_builtin(&slot.slot_name) {
            match builtin {
                Krea2BuiltinAdapter::Edit => {
                    if wants_edit {
                        out.push(Krea2AdapterSlot {
                            slot_name: slot.slot_name.clone(),
                            kind: Krea2AdapterKind::Builtin(Krea2BuiltinAdapter::Edit),
                            checkpoint: Arc::clone(ck),
                            sha256: ck.id().sha256.clone(),
                            strength: 1.0,
                        });
                    }
                }
                other => {
                    if let Some((want_adapter, strength)) = active_control && other == want_adapter {
                        out.push(Krea2AdapterSlot {
                            slot_name: slot.slot_name.clone(),
                            kind: Krea2AdapterKind::Builtin(other),
                            checkpoint: Arc::clone(ck),
                            sha256: ck.id().sha256.clone(),
                            strength,
                        });
                    }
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
    out.sort_by(|a, b| a.slot_name.cmp(&b.slot_name).then_with(|| a.sha256.cmp(&b.sha256)));
    out
}

fn normalize_krea2_lora_target(target: &str) -> String {
    let mut t = target;
    for prefix in ["diffusion_model.", "transformer.", "base_model.model.", "model."] {
        if let Some(stripped) = t.strip_prefix(prefix) {
            t = stripped;
        }
    }
    t.to_owned()
}

fn convert_cozy_bytes(raw: &[u8], src: &CozyDtype, dst: DType, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
    let src_dt = match src {
        CozyDtype::F32 => DType::F32,
        CozyDtype::F16 => DType::Fp16,
        CozyDtype::BF16 => DType::Bf16,
        other => {
            return Err(ExecError::Backend {
                context: key.to_owned(),
                detail: format!("unsupported checkpoint weight dtype {other:?}"),
            });
        }
    };
    if src_dt == dst {
        return Ok(raw.to_vec());
    }
    let vals = decode_f32_slice(raw, src_dt).map_err(|e| ExecError::Backend {
        context: format!("decode {key}"),
        detail: e.to_string(),
    })?;
    encode_f32_slice(&vals, dst).map_err(|e| ExecError::Backend {
        context: format!("encode {key}"),
        detail: e.to_string(),
    })
}

fn load_krea2_adapters(
    dim: usize,
    target_dtype: DType,
    adapter_slots: &[Krea2AdapterSlot],
) -> strassen::Result<(Arc<LoraSet>, Option<Krea2ImgInOverrideData>)> {
    if adapter_slots.is_empty() {
        return Ok((LoraSet::empty_arc(), None));
    }
    let mut set = LoraSet::empty();
    let mut img_in_override = None;

    for slot in adapter_slots {
        let adapter_name = format!("{}:{}", slot.slot_name, slot.sha256);
        if let Some(lora) = strassen_model::adapters::load_peft_overlay(
            &adapter_name,
            &slot.checkpoint,
            slot.strength,
            normalize_krea2_lora_target,
            "Krea 2 LoRA",
        )? {
            set.push(lora);
        }
        if let Krea2AdapterKind::Builtin(adapter) = slot.kind
            && adapter.supports_img_in_modules_to_save()
            && let Some(tf) = slot.checkpoint.header().component("transformer")
            && let Some(w_meta) = tf.tensors.iter().find(|t| {
                t.key == "img_in.modules_to_save.weight"
                    || t.key == "transformer.img_in.modules_to_save.weight"
            })
        {
            if w_meta.shape.len() != 2 || w_meta.shape[0] as usize != dim {
                return Err(Error::Weights(format!(
                    "Krea 2 adapter {:?} `{}` shape {:?} incompatible with dim {dim}",
                    slot.slot_name, w_meta.key, w_meta.shape
                )));
            }
            let b_key = if w_meta.key.starts_with("transformer.") {
                "transformer.img_in.modules_to_save.bias"
            } else {
                "img_in.modules_to_save.bias"
            };
            let b_meta = tf.tensors.iter().find(|t| t.key == b_key).ok_or_else(|| {
                Error::Weights(format!("Krea 2 adapter {:?} missing `{b_key}`", slot.slot_name))
            })?;
            let w_raw = slot.checkpoint.read("transformer", &w_meta.key).map_err(|e| {
                Error::Weights(format!("failed reading `{}`: {e}", w_meta.key))
            })?;
            let b_raw = slot.checkpoint.read("transformer", &b_meta.key).map_err(|e| {
                Error::Weights(format!("failed reading `{}`: {e}", b_meta.key))
            })?;
            let weight_bytes = convert_cozy_bytes(&w_raw, &w_meta.dtype, target_dtype, &w_meta.key)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let bias_bytes = convert_cozy_bytes(&b_raw, &b_meta.dtype, target_dtype, &b_meta.key)
                .map_err(|e| Error::Weights(e.to_string()))?;
            img_in_override = Some(Krea2ImgInOverrideData {
                control_in_channels: w_meta.shape[1] as usize,
                weight_bytes,
                bias_bytes,
            });
        }
    }
    Ok((Arc::new(set), img_in_override))
}

enum BaseWeightStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, (String, CozyDtype)>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

struct Krea2WeightSource {
    base: BaseWeightStore,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    img_in_override: Arc<RwLock<Option<Krea2ImgInOverrideData>>>,
}

impl WeightByteSource for Krea2WeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        if slot == "override" {
            let guard = self.img_in_override.read().unwrap_or_else(|e| e.into_inner());
            let Some(ov) = guard.as_ref() else {
                return Err(ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                });
            };
            return match key {
                "img_in.modules_to_save.weight" => Ok(ov.weight_bytes.clone()),
                "img_in.modules_to_save.bias" => Ok(ov.bias_bytes.clone()),
                _ => Err(ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                }),
            };
        }
        let base_bytes = match &self.base {
            BaseWeightStore::Checkpoint { checkpoint, component, key_map } => {
                let (phys, src_dt) = key_map.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                let raw = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                convert_cozy_bytes(&raw, src_dt, self.target_dtype, phys)?
            }
            BaseWeightStore::Memory(map) => map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })?,
        };
        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(base_bytes);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(base_bytes);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_bytes);
        }
        apply_lora_deltas_bytes(&base_bytes, self.target_dtype, &deltas)
    }
}

fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "lora decode".into(),
        detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 = (0..rank).map(|r| d.up[o * rank + r] * d.down[r * in_f + i]).sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f {
                    w[row + i] += d.strength * (v_row[i] * inv - w[row + i]);
                }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 { continue; }
                    for i in 0..in_f {
                        w[row + i] += u * d.down[r * in_f + i];
                    }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "lora encode".into(),
        detail: e.to_string(),
    })
}

fn build_checkpoint_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    img_in_override: Arc<RwLock<Option<Krea2ImgInOverrideData>>>,
) -> Result<(Krea2Config, MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint.component(component).map_err(|e| ModelError::Weights(e.to_string()))?;
    let cfg = Krea2Config::from_component(comp)?;
    let encoding = dtype_to_encoding(target_dtype)?;
    let (mut resolver, mut key_map) = (MemoryWeightResolver::new(), BTreeMap::new());
    for t in &comp.tensors {
        if !matches!(t.dtype, CozyDtype::F32 | CozyDtype::F16 | CozyDtype::BF16) {
            continue;
        }
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        resolver.insert_shaped("model", &t.key, shape.clone(), encoding).map_err(map_author_err)?;
        key_map.insert(t.key.clone(), (t.key.clone(), t.dtype.clone()));
        if let Some(prefix) = t.key.strip_suffix(".base_layer.weight") {
            let canonical = format!("{prefix}.weight");
            if !resolver.contains("model", &canonical) {
                resolver.insert_shaped("model", &canonical, shape, encoding).map_err(map_author_err)?;
                key_map.insert(canonical, (t.key.clone(), t.dtype.clone()));
            }
        }
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(Krea2WeightSource {
        base: BaseWeightStore::Checkpoint { checkpoint, component: component.to_owned(), key_map },
        target_dtype,
        loras,
        img_in_override,
    });
    Ok((cfg, resolver, src))
}

// ============================================================================
// Normalized Internal Request
// ============================================================================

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
    references: Vec<StagedMedia>,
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
                "Krea 2 `mask` is only supported with `control_mode = inpaint`".into(),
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
            init.resolve("image", MediaKind::Image, staged)?;
        }
        for (i, r) in self.references.iter_mut().enumerate() {
            r.resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        Ok(())
    }
}

struct CommonKrea2Fields {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    seed: Option<u64>,
    steps: Option<i64>,
    guidance: Option<f64>,
    negative_prompt: Option<String>,
    turbo: bool,
    image: Option<StagedMedia>,
    denoise: Option<f64>,
    control: Vec<Value>,
    mask: Option<StagedMedia>,
}

fn normalize_common(
    entrypoint: &str,
    fields: CommonKrea2Fields,
    meta: &PrepareMeta,
) -> Result<NormalizedKrea2Request> {
    let CommonKrea2Fields {
        prompt, aspect_ratio, megapixels, seed, steps: raw_steps, guidance: raw_guidance,
        negative_prompt, turbo, image, denoise, control, mask: mask_image,
    } = fields;

    strassen_model::geometry::validate_megapixels(megapixels)?;
    if let Some(d) = denoise && (!d.is_finite() || d <= 0.0 || d > 1.0) {
        return Err(ModelError::InvalidInput(format!(
            "Krea 2 `denoise` ({d}) must be finite and in (0.0, 1.0]"
        )));
    }

    let mut control_mode = Krea2ControlMode::Base;
    let mut explicit_control_mode = false;
    let mut control_image: Option<StagedMedia> = None;
    let mut init_image: Option<StagedMedia> = None;
    let mut control_strength: f32 = 1.0;

    if !control.is_empty() {
        let mut active_count = 0usize;
        for (idx, item) in control.into_iter().enumerate() {
            let mut item_obj = match item {
                Value::Object(m) => m,
                _ => return Err(ModelError::InvalidInput(format!("Krea 2 `control[{idx}]` must be a JSON object"))),
            };
            let kind_str = item_obj.get("kind").and_then(Value::as_str).ok_or_else(|| {
                ModelError::InvalidInput(format!("Krea 2 `control[{idx}]` is missing `kind`"))
            })?;
            let adapter = parse_krea2_control_kind(kind_str).map_err(ModelError::InvalidInput)?;
            let strength = match item_obj.get("strength").filter(|v| !v.is_null()) {
                Some(v) => {
                    let s = v.as_f64().ok_or_else(|| {
                        ModelError::InvalidInput(format!("Krea 2 `control[{idx}].strength` must be a number"))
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
            let img_val = item_obj.remove("image").filter(|v| !v.is_null()).ok_or_else(|| {
                ModelError::InvalidInput(format!("Krea 2 `control[{idx}]` is missing `image`"))
            })?;
            let img_src = StagedMedia::from_wire_value(&format!("control[{idx}].image"), img_val)?;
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

    let (prompt_text, references, edit) =
        strassen_model::media::take_edit_references(prompt, "Krea 2", 8)?;
    let has_edit_target = edit.is_some();

    if !references.is_empty() && control_mode == Krea2ControlMode::Base && !explicit_control_mode {
        control_mode = Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit);
    }

    let eff_turbo = entrypoint.contains("turbo") || turbo;
    let default_mp = if eff_turbo || meta.variant_name.contains("turbo") {
        KREA2_TURBO_DEFAULT_MEGAPIXELS
    } else {
        KREA2_RAW_DEFAULT_MEGAPIXELS
    };
    let explicit_dimensions = aspect_ratio.is_some();
    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (rw, rh) = strassen_model::geometry::aspect_pair_u32(aspect_ratio.as_ref());
    let target_mp = megapixels.unwrap_or(default_mp);
    let (mut width, mut height) = resolve_krea2_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let mut eff_megapixels = megapixels;
    let edit_armed = !references.is_empty()
        || control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit);
    if edit_armed {
        if let Some(mp) = eff_megapixels && mp > KREA2_EDIT_MAX_MEGAPIXELS {
            eff_megapixels = Some(KREA2_EDIT_MAX_MEGAPIXELS);
        }
        if let Some((capped_w, capped_h)) =
            clamp_krea2_edit_output_size(width, height).map_err(ModelError::InvalidInput)?
        {
            let msg = format!(
                "Krea 2 Identity Edit caps output resolution at 2 MP; clamped {width}x{height} to {capped_w}x{capped_h}"
            );
            adjustments.push(json!({
                "field": "size", "kind": "adjusted",
                "requested": format!("{width}x{height}"),
                "applied": format!("{capped_w}x{capped_h}"),
                "reason": msg,
            }));
            width = capped_w;
            height = capped_h;
        }
    }

    let steps = strassen_model::prepare::positive_steps(
        raw_steps,
        default_steps(&meta.variant_name, eff_turbo),
    )?;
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
        seed: seed.unwrap_or(42),
        num_images: 1,
        turbo: eff_turbo,
        control_mode,
        control_image,
        control_strength,
        mask_image,
        init_image,
        denoise,
        references,
        has_edit_target,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn consume_generate_inputs(inputs: GenerateInput, meta: &PrepareMeta) -> Result<NormalizedKrea2Request> {
    let GenerateInputFields {
        prompt, aspect_ratio, megapixels, seed, steps, image, denoise, control, guidance, negative_prompt, mask,
    } = inputs.into_fields();
    normalize_common("generate", CommonKrea2Fields {
        prompt, aspect_ratio, megapixels, seed, steps, guidance, negative_prompt, turbo: false, image, denoise, control, mask,
    }, meta)
}

fn consume_generate_turbo_inputs(inputs: GenerateTurboInput, meta: &PrepareMeta) -> Result<NormalizedKrea2Request> {
    let GenerateTurboInputFields {
        prompt, aspect_ratio, megapixels, seed, steps, image, denoise, control, mask,
    } = inputs.into_fields();
    normalize_common("generate_turbo", CommonKrea2Fields {
        prompt, aspect_ratio, megapixels, seed, steps, guidance: None, negative_prompt: None, turbo: true, image, denoise, control, mask,
    }, meta)
}

fn consume_image_inputs(
    inputs: ImageInput,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedKrea2Request> {
    let ImageInputFields {
        prompt, turbo, aspect_ratio, megapixels, seed, image, denoise, control, mask,
    } = inputs.into_fields();
    normalize_common("image", CommonKrea2Fields {
        prompt, aspect_ratio, megapixels: explicit_mp_present.then_some(megapixels as f64),
        seed, steps: None, guidance: None, negative_prompt: None, turbo, image, denoise, control, mask,
    }, meta)
}

// ============================================================================
// Image & VAE Conditioning Helpers (Host FP32 Latents)
// ============================================================================

fn decode_staged_image_rgba(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>)> {
    let path = strassen_model::media::staged_image_path(media)?;
    Ok(strassen_media::image::decode_image_file_rgba(path)?)
}

fn resize_for_vlm_max_side(rgb: &[u8], w: u32, h: u32, max_side: u32) -> Result<(u32, u32, Vec<u8>)> {
    let longest = w.max(h);
    if longest <= max_side {
        return Ok((w, h, rgb.to_vec()));
    }
    let scale = f64::from(max_side) / f64::from(longest);
    let tw = ((f64::from(w) * scale).round() as u32).max(1);
    let th = ((f64::from(h) * scale).round() as u32).max(1);
    let resized = resize_lanczos3_rgb8(
        rgb, w as usize, h as usize, tw as usize, th as usize, RoundingMode::HalfAwayFromZero,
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

fn encode_krea2_image_to_latents_f32(
    ctx: &StepCtx,
    vae: &Krea2Vae,
    patch_size: usize,
    rgb: &[u8],
    width: usize,
    height: usize,
    inpaint_mask_01: Option<&[f32]>,
) -> strassen::Result<Vec<f32>> {
    let hw = width * height;
    let mut nchw = vec![0.0f32; 3 * hw];
    for idx in 0..hw {
        let keep = inpaint_mask_01.map_or(1.0f32, |m| (1.0 - m[idx]).clamp(0.0, 1.0));
        let base = idx * 3;
        nchw[idx] = ((f32::from(rgb[base]) / 127.5) - 1.0) * keep;
        nchw[hw + idx] = ((f32::from(rgb[base + 1]) / 127.5) - 1.0) * keep;
        nchw[2 * hw + idx] = ((f32::from(rgb[base + 2]) / 127.5) - 1.0) * keep;
    }
    ctx.begin_step();
    let vae_dtype = vae.weight_dtype();
    let pixels = match vae_dtype {
        DType::F32 => ctx.from_host_f32(&nchw, [1, 3, height, width])?,
        _ => ctx.from_host_f32_as_bf16(&nchw, [1, 3, height, width])?,
    }
    .with_layout(Layout::Nchw);
    let z_norm = vae.encode_nchw(ctx, &pixels)?;
    let (b, c, h_lat, w_lat) = (z_norm.dim(0)?, z_norm.dim(1)?, z_norm.dim(2)?, z_norm.dim(3)?);
    let z_f32 = z_norm.to_host_f32(ctx)?;
    pack_krea2_latents_f32(&z_f32, b, c, h_lat, w_lat, patch_size)
}

#[allow(clippy::too_many_arguments)]
fn decode_krea2_latents_image(
    ctx: &StepCtx,
    vae: &Krea2Vae,
    patch_size: usize,
    pixel_stride: u32,
    packed_f32: &[f32],
    width: u32,
    height: u32,
    strip_cfg: Option<&RowStripConfig>,
) -> strassen::Result<DecodedImage> {
    let grid_h = (height / pixel_stride) as usize;
    let grid_w = (width / pixel_stride) as usize;
    let c = vae.config.z_dim;
    let h_lat = grid_h * patch_size;
    let w_lat = grid_w * patch_size;
    let unpacked_f32 = unpack_krea2_latents_f32(packed_f32, 1, grid_h, grid_w, c, patch_size)?;
    ctx.begin_step();
    let vae_dtype = vae.weight_dtype();
    let target_dtype = match vae_dtype {
        DType::Bf16 | DType::F32 => vae_dtype,
        _ => DType::Bf16,
    };
    ctx.scope(|s| {
        let unpacked_t = match target_dtype {
            DType::Bf16 => s.from_host_f32_as_bf16(&unpacked_f32, [1, c, h_lat, w_lat])?,
            _ => s.from_host_f32(&unpacked_f32, [1, c, h_lat, w_lat])?,
        }
        .with_layout(Layout::Nchw);
        let denorm = denormalize_latents_nchw(
            s,
            &unpacked_t,
            &vae.config.latents_mean,
            &vae.config.latents_std,
        )?;
        let dec = match strip_cfg {
            Some(cfg) => vae.decode_nchw_row_strips(s, &denorm, cfg)?,
            None => vae.decode_nchw(s, &denorm)?,
        }
        .with_layout(Layout::Nchw);
        postprocess_decoded_tensor(s, &dec)
    })
}

struct EncodedKrea2Conditioning {
    channel_control: Option<(Vec<f32>, usize)>,
    ref_latents_f32: Option<Vec<f32>>,
    ref_specs: Vec<Krea2RefSpec>,
    isolate_after_refs: bool,
    after_refs_zero_timestep: bool,
    init_latents_f32: Option<Vec<f32>>,
    vlm_images: Vec<TextEncodeRgbImage>,
    vlm_labels: bool,
    bound_refs: Vec<BoundReferenceRecord>,
}

#[allow(clippy::too_many_arguments)]
fn encode_krea2_conditioning(
    ctx: &StepCtx,
    cfg: &Krea2Config,
    override_in_channels: Option<usize>,
    vae: &Krea2Vae,
    req: &NormalizedKrea2Request,
    width: u32,
    height: u32,
    stride: u32,
) -> Result<EncodedKrea2Conditioning> {
    req.validate_control_inputs()?;
    let patch_size = cfg.patch_size.max(1);
    let vae_scale = (stride as usize) / patch_size;

    let use_channel_control = match req.control_mode {
        Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth) => true,
        Krea2ControlMode::Builtin(
            Krea2BuiltinAdapter::Pose | Krea2BuiltinAdapter::Lineart | Krea2BuiltinAdapter::Inpaint,
        ) => override_in_channels.is_some() || req.mask_image.is_some(),
        Krea2ControlMode::Base | Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => false,
    };

    // 1. Channel-concat control latent.
    let channel_control = if use_channel_control {
        let ctrl_src = req.control_image.as_ref().expect("validated control_image");
        let (cw, ch, crgb, _) = decode_staged_image_rgb(ctrl_src)?;
        let ctrl_rgb = if cw == width && ch == height {
            crgb
        } else {
            resize_cover_crop_rgb8(
                &crgb, cw as usize, ch as usize, width as usize, height as usize, RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?
        };
        let mask_01: Option<Vec<f32>> = match req.mask_image {
            Some(ref mask_src) => {
                let (mw, mh, mrgb, _) = decode_staged_image_rgb(mask_src)?;
                let mask_rgb = if mw == width && mh == height {
                    mrgb
                } else {
                    resize_cover_crop_rgb8(
                        &mrgb, mw as usize, mh as usize, width as usize, height as usize, RoundingMode::HalfAwayFromZero,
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
        let wants_mask_channels = override_in_channels.is_some_and(|c| c == 2 * cfg.in_channels + p2);
        let ctrl_lat = encode_krea2_image_to_latents_f32(
            ctx, vae, patch_size, &ctrl_rgb, width as usize, height as usize, mask_01.as_deref(),
        )?;
        if let (Some(mask), true) = (mask_01.as_deref(), wants_mask_channels) {
            let lat_h = (height as usize) / vae_scale;
            let lat_w = (width as usize) / vae_scale;
            let mask_lat = strassen_media::mask::downsample_mask_area_f32(
                mask, width as usize, height as usize, lat_w, lat_h,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let packed_mask = pack_krea2_latents_f32(&mask_lat, 1, 1, lat_h, lat_w, patch_size)?;
            let tokens = ctrl_lat.len() / cfg.in_channels;
            let total_c = cfg.in_channels + p2;
            let mut combined = Vec::with_capacity(tokens * total_c);
            for t in 0..tokens {
                combined.extend_from_slice(&ctrl_lat[t * cfg.in_channels..(t + 1) * cfg.in_channels]);
                combined.extend_from_slice(&packed_mask[t * p2..(t + 1) * p2]);
            }
            Some((combined, total_c))
        } else {
            Some((ctrl_lat, cfg.in_channels))
        }
    } else {
        None
    };

    // 2. Sequence-concatenated reference latents + provenance records.
    let mut bound_refs = Vec::with_capacity(req.references.len());
    let mut edit_sources: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    if req.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
        && let Some(ref ctrl) = req.control_image
    {
        let (w, h, rgb, _) = decode_staged_image_rgb(ctrl)?;
        edit_sources.push((w, h, rgb));
    }
    for (idx, r) in req.references.iter().enumerate() {
        let (w, h, rgb, digest) = decode_staged_image_rgb(r)?;
        bound_refs.push(BoundReferenceRecord {
            digest,
            role: if req.has_edit_target && idx == 0 { "edit".to_owned() } else { "reference".to_owned() },
        });
        edit_sources.push((w, h, rgb));
    }
    if edit_sources.len() > KREA2_EDIT_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Krea 2 Identity Edit supports at most {KREA2_EDIT_MAX_PICTURES} reference pictures (got {})",
            edit_sources.len()
        )));
    }

    let context_control_source = match req.control_mode {
        Krea2ControlMode::Builtin(
            adapter @ (Krea2BuiltinAdapter::Pose | Krea2BuiltinAdapter::Lineart | Krea2BuiltinAdapter::Inpaint),
        ) if !use_channel_control => req.control_image.as_ref().map(|s| (s, adapter)),
        _ => None,
    };

    let target_grid_w = (width / stride) as usize;
    let has_control_map = channel_control.is_some() || context_control_source.is_some();
    let mut ref_latents_concat = Vec::new();
    let mut edit_grids_and_origins = Vec::with_capacity(edit_sources.len());
    let mut edit_vlm_images = Vec::with_capacity(edit_sources.len());
    let mut control_vlm_images = Vec::new();

    for (rw, rh, rrgb) in &edit_sources {
        let (vw, vh, vrgb) = resize_for_vlm_max_side(rrgb, *rw, *rh, KREA2_VLM_EDIT_MAX_SIDE)?;
        edit_vlm_images.push(TextEncodeRgbImage::validated(vw, vh, vrgb)?);
        let (tw, th, sized, origin) = fit_krea2_edit_image(rrgb, *rw, *rh, width, height, stride)?;
        let lat = encode_krea2_image_to_latents_f32(ctx, vae, patch_size, &sized, tw as usize, th as usize, None)?;
        ref_latents_concat.extend_from_slice(&lat);
        edit_grids_and_origins.push((((th / stride) as usize, (tw / stride) as usize), origin));
    }

    let mut ref_specs = build_krea2_edit_ref_specs(&edit_grids_and_origins, target_grid_w, has_control_map);
    let mut isolate_after_refs = false;
    let mut after_refs_zero_timestep = false;

    if let Some((ctrl_src, adapter)) = context_control_source {
        let (rw, rh, rrgb) = if adapter == Krea2BuiltinAdapter::Inpaint {
            let (aw, ah, rgba) = decode_staged_image_rgba(ctrl_src)?;
            (aw, ah, blacked_rgba_to_rgb8(&rgba))
        } else {
            let (w, h, rgb, _) = decode_staged_image_rgb(ctrl_src)?;
            (w, h, rgb)
        };
        let (vw, vh, vrgb) = resize_for_vlm_max_side(&rrgb, rw, rh, KREA2_VLM_CONTROL_MAX_SIDE)?;
        control_vlm_images.push(TextEncodeRgbImage::validated(vw, vh, vrgb)?);
        let (tw, th) = cap_krea2_reference_dimensions(rw, rh, stride);
        let sized = if tw == rw && th == rh {
            rrgb
        } else {
            resize_cover_crop_rgb8(
                &rrgb, rw as usize, rh as usize, tw as usize, th as usize, RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?
        };
        let lat = encode_krea2_image_to_latents_f32(ctx, vae, patch_size, &sized, tw as usize, th as usize, None)?;
        ref_latents_concat.extend_from_slice(&lat);
        ref_specs.push(Krea2RefSpec::after(
            (th / stride) as usize,
            (tw / stride) as usize,
            (edit_grids_and_origins.len() + 1) as f32,
        ));
        isolate_after_refs = true;
        after_refs_zero_timestep = true;
    }

    // 3. Optional img2img start image encoded at target `(width, height)`.
    let init_latents_f32 = match req.init_image {
        Some(ref init_src) => {
            let (iw, ih, irgb, _) = decode_staged_image_rgb(init_src)?;
            let sized = if iw == width && ih == height {
                irgb
            } else {
                resize_cover_crop_rgb8(
                    &irgb, iw as usize, ih as usize, width as usize, height as usize, RoundingMode::HalfAwayFromZero,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
            };
            Some(encode_krea2_image_to_latents_f32(
                ctx, vae, patch_size, &sized, width as usize, height as usize, None,
            )?)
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
        ref_latents_f32: (!ref_latents_concat.is_empty()).then_some(ref_latents_concat),
        ref_specs,
        isolate_after_refs,
        after_refs_zero_timestep,
        init_latents_f32,
        vlm_images,
        vlm_labels,
        bound_refs,
    })
}

// ============================================================================
// Warm `ModelSession` (`strassen::author` + `CudaExecBackend` + `OomStepDownRunner`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PlanCacheKey {
    TextFusion {
        text_tokens: usize,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    Step {
        spec: Krea2StepSpec,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextFusionCacheKey {
    model_fingerprint: String,
    lora_epoch: u64,
    dtype: DType,
    text_tokens: usize,
    raw_sha256: String,
}

/// Warm GPU/CPU session for Krea 2 (Raw & Turbo) backed by `strassen::author` + `CudaExecBackend`.
/// Field order ensures `backend` and `vae` drop BEFORE `engine`.
pub struct Krea2Session {
    pub config: Krea2Config,
    pub activation_dtype: DType,
    base_resolver: MemoryWeightResolver,
    active_resolver: MemoryWeightResolver,
    pub backend: CudaExecBackend,
    pub vae: Option<Arc<Krea2Vae>>,
    primary_sha256: String,
    active_adapters: Vec<ActiveKrea2AdapterKey>,
    pub loras: Arc<RwLock<Arc<LoraSet>>>,
    img_in_override: Arc<RwLock<Option<Krea2ImgInOverrideData>>>,
    pub lora_epoch: u64,
    plan_cache: HashMap<PlanCacheKey, (OpGraph, PlanLadder)>,
    text_fusion_cache: Option<(TextFusionCacheKey, Vec<u8>)>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    pub engine: Arc<Engine>,
}

impl Krea2Session {
    #[allow(clippy::too_many_arguments)]
    fn from_source(
        engine: Arc<Engine>,
        config: Krea2Config,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        img_in_override: Arc<RwLock<Option<Krea2ImgInOverrideData>>>,
        primary_sha256: impl Into<String>,
        activation_dtype: DType,
        vae: Option<Arc<Krea2Vae>>,
        use_graphs: bool,
    ) -> Self {
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs && engine.is_cuda(),
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(source);
        Self {
            config,
            activation_dtype,
            active_resolver: resolver.clone(),
            base_resolver: resolver,
            backend,
            vae,
            primary_sha256: primary_sha256.into(),
            active_adapters: Vec::new(),
            loras,
            img_in_override,
            lora_epoch: 0,
            plan_cache: HashMap::new(),
            text_fusion_cache: None,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        }
    }

    /// Construct a deterministic synthetic Krea 2 session (for offline & parity tests).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: Krea2Config,
        seed: u64,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        let (tensors, _) = derive_manifest_from_author_forward(&config)?;
        let encoding = dtype_to_encoding(activation_dtype)?;
        let (mut resolver, mut mem) = (MemoryWeightResolver::new(), BTreeMap::new());
        for (idx, exp) in tensors.iter().enumerate() {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let vals = synthetic_tensor_values(&exp.key, idx, shape.iter().product(), seed);
            resolver.insert_shaped("model", &exp.key, shape, encoding).map_err(map_author_err)?;
            mem.insert(exp.key.clone(), encode_f32_slice(&vals, activation_dtype).map_err(map_author_err)?);
        }
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let img_in_override = Arc::new(RwLock::new(None));
        let source: Arc<dyn WeightByteSource> = Arc::new(Krea2WeightSource {
            base: BaseWeightStore::Memory(mem),
            target_dtype: activation_dtype,
            loras: Arc::clone(&loras),
            img_in_override: Arc::clone(&img_in_override),
        });
        Ok(Self::from_source(
            engine, config, resolver, source, loras, img_in_override,
            format!("synthetic:{seed}:{activation_dtype}"), activation_dtype, None, use_graphs,
        ))
    }

    pub fn with_vae(mut self, vae: Arc<Krea2Vae>) -> Self {
        self.vae = Some(vae);
        self
    }

    #[inline] pub fn cached_plan_count(&self) -> usize { self.plan_cache.len() }
    #[inline] pub fn backend(&self) -> &CudaExecBackend { &self.backend }
    #[inline] pub fn backend_mut(&mut self) -> &mut CudaExecBackend { &mut self.backend }
    #[inline] pub fn last_residency_modes(&self) -> &[ResidencyMode] { &self.last_residency_modes }
    #[inline] pub fn last_step_downs(&self) -> usize { self.last_step_downs }

    fn pixel_stride(&self) -> u32 {
        let vae_scale = self.vae.as_ref().map_or(
            KREA2_PIXEL_STRIDE / (self.config.patch_size.max(1) as u32),
            |v| v.config.spatial_scale_factor(),
        );
        vae_scale * (self.config.patch_size.max(1) as u32)
    }

    fn active_override_in_channels(&self) -> Option<usize> {
        self.img_in_override
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|ov| ov.control_in_channels)
    }

    fn rebuild_active_resolver(&mut self) -> Result<()> {
        let mut r = self.base_resolver.clone();
        if let Some(ov) = self.img_in_override.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let enc = dtype_to_encoding(self.activation_dtype)?;
            r.insert_shaped("override", "img_in.modules_to_save.weight", vec![self.config.dim, ov.control_in_channels], enc)
                .map_err(map_author_err)?;
            r.insert_shaped("override", "img_in.modules_to_save.bias", vec![self.config.dim], enc)
                .map_err(map_author_err)?;
        }
        self.active_resolver = r;
        Ok(())
    }

    fn sync_adapters(&mut self, weights: &WeightSlots, req: &NormalizedKrea2Request) -> Result<()> {
        let bound_slots_arc = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let bound_slots = bound_slots_arc.as_deref().map(Vec::as_slice).unwrap_or(&[]);
        let adapter_slots = extract_krea2_adapter_slots(&self.primary_sha256, bound_slots, req);
        let requested_keys: Vec<ActiveKrea2AdapterKey> = adapter_slots.iter().map(Krea2AdapterSlot::key).collect();
        if self.active_adapters != requested_keys {
            let (lora_set, img_in_ov) = load_krea2_adapters(self.config.dim, self.activation_dtype, &adapter_slots)?;
            let _ = self.engine.sync_compute();
            *self.loras.write().unwrap_or_else(|e| e.into_inner()) = lora_set;
            *self.img_in_override.write().unwrap_or_else(|e| e.into_inner()) = img_in_ov;
            self.rebuild_active_resolver()?;
            self.lora_epoch = self.lora_epoch.wrapping_add(1);
            self.text_fusion_cache = None;
            self.backend.drain_and_release_ephemeral();
            self.active_adapters = requested_keys;
        }
        Ok(())
    }

    fn run_plan_inputs(
        &mut self,
        key: PlanCacheKey,
        hw_budget: &HardwareBudget,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        if !self.plan_cache.contains_key(&key) {
            let graph = match &key {
                PlanCacheKey::TextFusion { text_tokens, dtype, .. } => {
                    record_krea2_text_fusion_graph(&self.config, *text_tokens, *dtype, &self.active_resolver)
                }
                PlanCacheKey::Step { spec, dtype, .. } => {
                    record_krea2_step_graph(&self.config, spec, *dtype, &self.active_resolver)
                }
            }
            .map_err(map_author_err)?;
            let ladder = compile_plan_ladder(&graph, self.backend.target(), hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (exec_out, receipt) = execute_plan_with_stepdown(&mut self.backend, graph, ladder, &input_map)
            .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((exec_out, output_ids))
    }

    fn fuse_text_cached(
        &mut self,
        hw_budget: &HardwareBudget,
        text_tokens: usize,
        raw_act_bytes: Vec<u8>,
    ) -> Result<Vec<u8>> {
        let cache_key = TextFusionCacheKey {
            model_fingerprint: self.primary_sha256.clone(),
            lora_epoch: self.lora_epoch,
            dtype: self.activation_dtype,
            text_tokens,
            raw_sha256: hex_digest(&raw_act_bytes),
        };
        if let Some((ref ck, ref cached)) = self.text_fusion_cache && *ck == cache_key {
            return Ok(cached.clone());
        }
        let key = PlanCacheKey::TextFusion {
            text_tokens,
            dtype: self.activation_dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_plan_inputs(key, hw_budget, vec![raw_act_bytes])?;
        let fused = out.outputs[&ids[0]].clone();
        self.text_fusion_cache = Some((cache_key, fused.clone()));
        Ok(fused)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_step_pass(
        &mut self,
        hw_budget: &HardwareBudget,
        spec: &Krea2StepSpec,
        latent_bytes: Vec<u8>,
        fused_text_bytes: Vec<u8>,
        t_sin_bytes: Vec<u8>,
        cos_bytes: Vec<u8>,
        sin_bytes: Vec<u8>,
        t_zero_bytes: Option<Vec<u8>>,
        channel_control_bytes: Option<Vec<u8>>,
        ref_latents_bytes: Option<Vec<u8>>,
        target_row_bias_bytes: Option<Vec<u8>>,
    ) -> Result<Vec<f32>> {
        let dtype = self.activation_dtype;
        let mut ins = vec![latent_bytes, fused_text_bytes, t_sin_bytes, cos_bytes, sin_bytes];
        if let Some(tz) = t_zero_bytes { ins.push(tz); }
        if let Some(cc) = channel_control_bytes { ins.push(cc); }
        if let Some(rl) = ref_latents_bytes { ins.push(rl); }
        if let Some(rb) = target_row_bias_bytes { ins.push(rb); }
        let key = PlanCacheKey::Step {
            spec: spec.clone(),
            dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_plan_inputs(key, hw_budget, ins)?;
        decode_f32_slice(&out.outputs[&ids[0]], dtype).map_err(map_author_err)
    }
}

impl ModelSession for Krea2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn handles_own_adapters(&self) -> bool {
        true
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.text_fusion_cache = None;
        self.backend.drain_and_release_ephemeral();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
        self.text_fusion_cache = None;
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((out, StepDownReceipt {
                    winning_tier_index: 0,
                    winning_mode: primary.residency_mode,
                    step_downs: 0,
                    attempts: vec![StepDownAttempt {
                        tier_index: 0,
                        residency_mode: primary.residency_mode,
                        peak_total_vram_bytes: primary.peak_total_vram_bytes,
                        outcome: StepDownOutcome::Succeeded,
                    }],
                }));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) = OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

// ============================================================================
// Krea2Plugin (`ModelPlugin` Thin Adapter)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] for Krea 2 (Raw & Turbo) (`_/krea-2`).
#[derive(Debug, Clone)]
pub struct Krea2Plugin {
    use_graphs: bool,
}

impl Default for Krea2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Krea2Plugin {
    pub fn new() -> Self {
        Self { use_graphs: true }
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    pub(crate) fn sample_noise_f32(seed: u64, count: usize) -> Vec<f32> {
        Noise::torch_cpu(seed).randn_f32(count)
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedKrea2Request,
    ) -> Result<ModelOutput> {
        req.validate_control_inputs()?;
        let ctx_loras = Arc::clone(ctx.loras());
        let (cfg, act_dtype, vae, stride, override_in_channels) = {
            let weights = ctx.weights().clone();
            let sess = ctx.ensure_session::<Krea2Session>(self)?;
            sess.sync_adapters(&weights, &req)?;
            if !ctx_loras.is_empty()
                && !Arc::ptr_eq(&*sess.loras.read().unwrap_or_else(|e| e.into_inner()), &ctx_loras)
            {
                sess.set_loras(ctx_loras)?;
            }
            sess.last_residency_modes.clear();
            sess.last_step_downs = 0;
            let vae = sess.vae.as_ref().map(Arc::clone).ok_or_else(|| {
                ModelError::Weights("Krea2Session missing AutoencoderKLQwenImage VAE".into())
            })?;
            (
                sess.config.clone(),
                sess.activation_dtype,
                vae,
                sess.pixel_stride(),
                sess.active_override_in_channels(),
            )
        };

        let expected_concat_dim = cfg.text_num_layers * cfg.text_dim;
        let edit_armed = req.edit_adapter_armed();
        let max_mp = if edit_armed { KREA2_EDIT_MAX_MEGAPIXELS } else { 4.0 };
        let edit_target_dims = if !req.explicit_dimensions
            && req.has_edit_target
            && let Some(first_ref) = req.references.first()
        {
            let (sw, sh, _, _) = decode_staged_image_rgb(first_ref)?;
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
            let target_mp = req.megapixels.unwrap_or(KREA2_RAW_DEFAULT_MEGAPIXELS).min(max_mp);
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

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 1. Decode & VAE-encode reference/control/init images.
        let vae_ctx = StepCtx::with_engine(Arc::clone(ctx.engine()), 64 * 1024 * 1024)?;
        let encoded_cond = encode_krea2_conditioning(
            &vae_ctx, &cfg, override_in_channels, &vae, &req, eff_w, eff_h, stride,
        )?;

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 2. Encode Qwen3-VL-4B 12-layer conditioning with explicit cold-boot stage attribution.
        ctx.set_stage("loading text encoder");
        let pos_req = krea2_text_encode_request_with_pictures(
            &req.prompt_text,
            encoded_cond.vlm_images.clone(),
            encoded_cond.vlm_labels,
            Some(expected_concat_dim),
        );
        let mut saw_encoding_stage = false;
        let (pos_out, _) = {
            let (te, sink) = ctx.text_encoder_and_sink_mut();
            te.encode_with_tags_and_stage(&pos_req, &mut |stage| {
                if stage == "encoding prompt" {
                    saw_encoding_stage = true;
                }
                sink.on_stage(stage);
            })?
        };
        if !saw_encoding_stage {
            ctx.set_stage("encoding prompt");
        }
        let (pos_seq, pos_dim) = validate_text_embed_shape(&pos_out.shape, expected_concat_dim, "prompt")?;
        let pos_raw_bytes = convert_bf16_bytes_to_dtype(&pos_out.to_bf16_bytes(), act_dtype)?;
        if ctx.tap_enabled() {
            ctx.tap_f32("text.hidden", None, vec![pos_seq, pos_dim], &pos_out.to_f32_vec());
        }

        let use_cfg = req.guidance_scale > 0.0;
        let neg_pair = if use_cfg {
            let neg_out = ctx.text_encoder().encode(&krea2_text_encode_request_with_pictures(
                &req.negative_prompt,
                encoded_cond.vlm_images,
                encoded_cond.vlm_labels,
                Some(expected_concat_dim),
            ))?;
            let (neg_seq, _) = validate_text_embed_shape(&neg_out.shape, expected_concat_dim, "negative_prompt")?;
            Some((neg_seq, convert_bf16_bytes_to_dtype(&neg_out.to_bf16_bytes(), act_dtype)?))
        } else {
            None
        };

        // 3. Schedule + optional img2img truncation.
        let full_sigmas = krea_params.schedule(stride)?;
        let img2img_denoise = encoded_cond
            .init_latents_f32
            .as_ref()
            .map(|_| req.denoise.unwrap_or(KREA2_DEFAULT_IMG2IMG_DENOISE))
            .filter(|&d| d < 1.0);
        let sigmas = match img2img_denoise {
            Some(d) => truncate_krea2_sigmas(&full_sigmas, d),
            None => full_sigmas,
        };
        let schedule = TimestepSchedule::from_sigmas(sigmas)?;
        let active_steps = schedule.steps();
        let hw_budget = build_hardware_budget(ctx, active_steps);

        // 4. Pre-fuse positive (and optional negative) text states once via cached author plan.
        let (fused_pos_bytes, fused_neg_bytes) = {
            let sess = ctx.session_as_mut::<Krea2Session>()?;
            let fp = sess.fuse_text_cached(&hw_budget, pos_seq, pos_raw_bytes)?;
            let fn_opt = match neg_pair {
                Some((n_seq, n_raw)) => Some((n_seq, sess.fuse_text_cached(&hw_budget, n_seq, n_raw)?)),
                None => None,
            };
            (fp, fn_opt)
        };

        // 5. Build step specs, RoPE tables, and encoded conditioning bytes.
        let mut pos_spec = Krea2StepSpec::from_ref_specs(
            img_tokens,
            pos_seq,
            &encoded_cond.ref_specs,
            encoded_cond.isolate_after_refs,
            encoded_cond.after_refs_zero_timestep,
        )?;
        let channel_control_bytes = match encoded_cond.channel_control {
            Some((ref vals, ctrl_c)) => {
                let total_c = cfg.in_channels + ctrl_c;
                let ov_c = override_in_channels.ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "channel_control ({ctrl_c} ch) requires an attached img_in.modules_to_save override ([{}, {total_c}])",
                        cfg.dim
                    ))
                })?;
                if ov_c != total_c {
                    return Err(ModelError::InvalidInput(format!(
                        "img_in.modules_to_save expects {ov_c} channels, got {total_c}"
                    )));
                }
                pos_spec.control_in_channels = Some(ov_c);
                pos_spec.channel_control_channels = ctrl_c;
                Some(encode_f32_slice(vals, act_dtype).map_err(map_author_err)?)
            }
            None => None,
        };
        let ref_latents_bytes = encoded_cond
            .ref_latents_f32
            .as_ref()
            .map(|vals| encode_f32_slice(vals, act_dtype).map_err(map_author_err))
            .transpose()?;

        let (cos_pos, sin_pos) = encode_krea2_rope_tables_f32(
            &krea2_position_ids_with_specs(pos_seq, grid_h, grid_w, &encoded_cond.ref_specs)?,
            &cfg.axes_dims_rope,
            cfg.rope_theta,
        )?;
        let pos_row_bias = pos_spec
            .needs_target_row_bias_input()
            .then(|| encode_f32_slice(&pos_spec.build_target_row_bias_f32(), DType::F32).map_err(map_author_err))
            .transpose()?;

        let neg_branch = match fused_neg_bytes {
            Some((n_seq, n_fused)) => {
                let mut n_spec = Krea2StepSpec::from_ref_specs(
                    img_tokens,
                    n_seq,
                    &encoded_cond.ref_specs,
                    encoded_cond.isolate_after_refs,
                    encoded_cond.after_refs_zero_timestep,
                )?;
                n_spec.control_in_channels = pos_spec.control_in_channels;
                n_spec.channel_control_channels = pos_spec.channel_control_channels;
                let (cn, sn) = if n_seq == pos_seq {
                    (cos_pos.clone(), sin_pos.clone())
                } else {
                    encode_krea2_rope_tables_f32(
                        &krea2_position_ids_with_specs(n_seq, grid_h, grid_w, &encoded_cond.ref_specs)?,
                        &cfg.axes_dims_rope,
                        cfg.rope_theta,
                    )?
                };
                let n_bias = n_spec
                    .needs_target_row_bias_input()
                    .then(|| encode_f32_slice(&n_spec.build_target_row_bias_f32(), DType::F32).map_err(map_author_err))
                    .transpose()?;
                Some((n_spec, n_fused, cn, sn, n_bias))
            }
            None => None,
        };
        let t_zero_bytes = pos_spec
            .after_refs_zero_timestep
            .then(|| sinusoidal_timestep_bytes(0.0, cfg.timestep_embed_dim, act_dtype))
            .transpose()?;

        // 6. Multi-step Euler denoising loop on `strassen::author` + `OomStepDownRunner`.
        let num_images = req.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let (yield_gate, cancel) = (ctx.yield_gate().cloned(), Arc::clone(ctx.cancellation()));

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let noise_f32 = Self::sample_noise_f32(img_seed, img_tokens * cfg.in_channels);
            let mut latent_f32 = match (&encoded_cond.init_latents_f32, img2img_denoise) {
                (Some(clean), Some(_)) => {
                    let t0 = schedule.sigmas()[0] as f32;
                    let keep = 1.0 - t0;
                    noise_f32.iter().zip(clean.iter()).map(|(&n, &c)| t0 * n + keep * c).collect()
                }
                _ => noise_f32,
            };

            ctx.set_stage("denoising");
            {
                let _loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
                for step_idx in 0..active_steps {
                    if ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    let (sigma_now, sigma_next) = schedule.step_pair(step_idx)
                        .ok_or_else(|| ModelError::Execution(format!("schedule missing step {step_idx}")))?;
                    let lat_bytes = encode_f32_slice(&latent_f32, act_dtype).map_err(map_author_err)?;
                    let t_sin = sinusoidal_timestep_bytes(sigma_now as f32, cfg.timestep_embed_dim, act_dtype)?;

                    let vel_f32 = {
                        let sess = ctx.session_as_mut::<Krea2Session>()?;
                        let v_cond = sess.run_step_pass(
                            &hw_budget,
                            &pos_spec,
                            lat_bytes.clone(),
                            fused_pos_bytes.clone(),
                            t_sin.clone(),
                            cos_pos.clone(),
                            sin_pos.clone(),
                            t_zero_bytes.clone(),
                            channel_control_bytes.clone(),
                            ref_latents_bytes.clone(),
                            pos_row_bias.clone(),
                        )?;
                        if let Some((ref n_spec, ref n_fused, ref cn, ref sn, ref n_bias)) = neg_branch {
                            let v_uncond = sess.run_step_pass(
                                &hw_budget,
                                n_spec,
                                lat_bytes,
                                n_fused.clone(),
                                t_sin,
                                cn.clone(),
                                sn.clone(),
                                t_zero_bytes.clone(),
                                channel_control_bytes.clone(),
                                ref_latents_bytes.clone(),
                                n_bias.clone(),
                            )?;
                            let mut blended = vec![0.0_f32; v_cond.len()];
                            krea_cfg_combine(&v_cond, &v_uncond, krea_params.guidance, &mut blended);
                            blended
                        } else {
                            v_cond
                        }
                    };

                    if step_idx == 0 && ctx.tap_enabled() {
                        ctx.tap_f32("v.step0", Some(0), vec![img_tokens, cfg.out_channels], &vel_f32);
                    }
                    let dt = (sigma_next - sigma_now) as f32;
                    for (x, &v) in latent_f32.iter_mut().zip(vel_f32.iter()) {
                        *x += dt * v;
                    }
                    ctx.progress_with_sigma(step_idx + 1, active_steps, sigma_now);

                    if step_idx + 1 < active_steps && let Some(ref gate) = yield_gate {
                        let sess = ctx.session_as_mut::<Krea2Session>()?;
                        gate.maybe_yield_at_step_boundary_with(
                            step_idx,
                            Some(cancel.as_ref()),
                            sess,
                            |s| {
                                s.backend.drain_and_release_ephemeral();
                                Ok(0)
                            },
                            |_| Ok(()),
                        )?;
                    }
                }
            }

            if let Some((used, _)) = ctx.engine().mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if ctx.tap_enabled() {
                ctx.tap_f32("latent.final", None, vec![img_tokens, cfg.in_channels], &latent_f32);
            }

            // 7. Decode final latent via `Krea2Vae` using row-strip tiling selected from budget.
            ctx.set_stage("decoding");
            let free_vram = ctx
                .engine()
                .mem_info()
                .map(|(used, total)| total.saturating_sub(used).min(hw_budget.effective_cap_bytes()))
                .or(Some(hw_budget.effective_cap_bytes()));
            let strip_cfg = Krea2Vae::select_row_strip_config_for_free_vram(
                krea_params.width,
                krea_params.height,
                free_vram,
            );
            let decoded = decode_krea2_latents_image(
                &vae_ctx,
                &vae,
                cfg.patch_size.max(1),
                stride,
                &latent_f32,
                krea_params.width,
                krea_params.height,
                strip_cfg.as_ref(),
            )?;

            let out_w = decoded.width;
            let out_h = decoded.height;
            let rgba = decoded.into_rgba8();
            let artifact = emit_rgba8_image_with_taps(
                ctx, &rgba, out_w, out_h, req.output_format,
                Some(img_seed), Some(req.prompt_text.clone()), false, ImageTaps::Every,
            )?;
            ctx.progress((img_idx as usize) + 1, num_images as usize);
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = eff_w;
        meta_mut.height = eff_h;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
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
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &KREA2_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        if let Some(active_dit) = weights.checkpoint("transformer") {
            let vae_source = weights
                .checkpoint("vae")
                .filter(|ck| ck.header().component("vae").is_some())
                .or_else(|| active_dit.header().component("vae").is_some().then_some(active_dit))
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Krea 2 checkpoint is missing required `vae` component and no companion VAE binding was provided"
                            .into(),
                    )
                })?;

            let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
            let img_in_override = Arc::new(RwLock::new(None));
            let (dit_cfg, resolver, source) = build_checkpoint_source(
                Arc::clone(active_dit),
                "transformer",
                DType::Bf16,
                Arc::clone(&loras),
                Arc::clone(&img_in_override),
            )?;

            let vae_comp = vae_source.component("vae").map_err(|e| ModelError::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp).unwrap_or_else(|_| krea2_vae_config());
            let vae_loader = strassen_model::open_component_loader(
                &engine,
                vae_source,
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = Krea2Vae::load(vae_cfg, &vae_loader)
                .map_err(|e| ModelError::Weights(format!("Krea 2 VAE load failed: {e}")))?;

            Ok(Box::new(Krea2Session::from_source(
                engine,
                dit_cfg,
                resolver,
                source,
                loras,
                img_in_override,
                active_dit.id().sha256.clone(),
                DType::Bf16,
                Some(Arc::new(vae)),
                self.use_graphs,
            )))
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<Krea2Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Krea2Config::raw);
            let mut session = Krea2Session::synthetic(
                Arc::clone(&engine),
                cfg,
                loader.synthetic_seed().unwrap_or(42),
                DType::Bf16,
                self.use_graphs,
            )?;
            if let Some(vae_loader) = weights.loader("vae") {
                let vae_cfg = weights
                    .resource::<QwenImage21VaeConfig>("vae_config")
                    .map(|c| (*c).clone())
                    .unwrap_or_else(krea2_vae_config);
                let vae = Krea2Vae::load(vae_cfg, vae_loader)
                    .map_err(|e| ModelError::Weights(format!("Krea 2 synthetic VAE load failed: {e}")))?;
                session.vae = Some(Arc::new(vae));
            }
            Ok(Box::new(session))
        } else {
            Err(ModelError::Weights(
                "Krea 2 requires `transformer` checkpoint or WeightLoader slot".into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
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
        let normalized_payload = self.normalize_request(ep_name, payload)?;
        let explicit_mp_present = !normalized_payload["megapixels"].is_null();

        let req = match ep_name {
            "generate" => consume_generate_inputs(GenerateInput::from_wire_value(normalized_payload)?, meta)?,
            "generate_turbo" => consume_generate_turbo_inputs(GenerateTurboInput::from_wire_value(normalized_payload)?, meta)?,
            "image" => consume_image_inputs(ImageInput::from_wire_value(normalized_payload)?, explicit_mp_present, meta)?,
            _ => unreachable!(),
        };

        let ref_tokens = estimate_krea2_reference_tokens(req.width, req.height, req.references.len() as u32);
        let geometry = DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
            .with_reference_tokens(ref_tokens);

        let text_pre_encode = if req.references.is_empty() && req.control_image.is_none() && req.init_image.is_none() {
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
        features.insert("output_format".into(), Value::from(req.output_format.as_str()));
        features.insert("reference_count".into(), Value::from(req.references.len()));
        if req.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }

        let adjustments = req.adjustments.clone();
        let turbo = req.turbo;
        Ok(PreparedInvocation {
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode,
            turbo,
            ..PreparedInvocation::new(req.entrypoint.clone(), req)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        prepared.request_mut::<NormalizedKrea2Request>()?.resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedKrea2Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, &meta)?;
        req.resolve_staged(ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn estimate_krea2_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 { return 0; }
    let patch_tokens = u64::from(width / KREA2_PIXEL_STRIDE)
        .saturating_mul(u64::from(height / KREA2_PIXEL_STRIDE));
    patch_tokens.saturating_mul(u64::from(ref_count)).min(u64::from(u32::MAX)) as u32
}

fn build_hardware_budget(ctx: &RunCtx<'_>, steps: usize) -> HardwareBudget {
    let vram_cap_bytes = ctx.invoke_meta().vram_cap_bytes
        .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
    let usable_vram_bytes = ctx.weights().resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY).map(|v| *v)
        .or_else(|| ctx.engine().mem_info().map(|(_, total)| total))
        .unwrap_or(16 * 1024 * 1024 * 1024);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: steps.max(1),
        block_compute_ms_hint: 5.0,
    }
}

fn validate_text_embed_shape(shape: &[usize], expected_dim: usize, label: &str) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "Krea 2 {label} hidden states shape {shape:?} != expected [S>0, {expected_dim}]"
        )));
    }
    Ok((shape[0], shape[1]))
}

fn dtype_to_encoding(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(ModelError::Weights(format!("unsupported Krea 2 weight dtype {other}"))),
    }
}

fn convert_bf16_bytes_to_dtype(bf16_bytes: &[u8], target: DType) -> Result<Vec<u8>> {
    if target == DType::Bf16 {
        return Ok(bf16_bytes.to_vec());
    }
    let vals = decode_f32_slice(bf16_bytes, DType::Bf16).map_err(map_author_err)?;
    encode_f32_slice(&vals, target).map_err(map_author_err)
}

fn map_author_err(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled => ModelError::Cancelled,
        AuthorError::Strassen(e) => ModelError::from(e),
        AuthorError::MissingWeight { .. }
        | AuthorError::UnknownSlot { .. }
        | AuthorError::WeightShapeMismatch { .. } => ModelError::Weights(err.to_string()),
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_plan_err(err: PlanError) -> ModelError {
    match err {
        PlanError::InfeasibleFloor { .. } => ModelError::Strassen(Error::OutOfMemory(err.to_string())),
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_exec_err(err: ExecError) -> ModelError {
    match err {
        ExecError::OutOfMemory { location, requested_bytes, available_bytes } => {
            ModelError::Strassen(Error::OutOfMemory(format!(
                "{location}: requested {requested_bytes} B > available {available_bytes} B"
            )))
        }
        ExecError::MissingWeight { .. } => ModelError::Weights(err.to_string()),
        other => ModelError::Execution(other.to_string()),
    }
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
            encode_only: false,
            profile: None,
        };

        let err = plugin
            .prepare("generate", json!({"prompt": "sunset", "keep_unchanged": true}), &meta)
            .unwrap_err();
        assert!(err.to_string().contains("keep_unchanged"));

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

        let prep_t = plugin
            .prepare("generate_turbo", json!({"prompt": "fast portrait"}), &meta)
            .expect("prepare generate_turbo");
        assert!(prep_t.turbo);
        assert_eq!(prep_t.features.get("steps"), Some(&json!(8)));
        assert_eq!(prep_t.features.get("guidance_scale"), Some(&json!(0.0)));

        assert!(plugin.prepare("generate", json!({"prompt": "hi", "bogus_field": 1}), &meta).is_err());

        assert_eq!(prep.features.get("seed"), Some(&json!(42)));
        assert_eq!(prep_t.features.get("seed"), Some(&json!(42)));
        assert_eq!(
            Krea2Plugin::sample_noise_f32(42, 32),
            Noise::torch_cpu(42).randn_f32(32),
            "Krea 2 initial noise must be torch_cpu(seed)"
        );
    }
}
