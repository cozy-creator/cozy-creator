//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for Ideogram 4.6 dev
//! (`_/ideogram-4-6`, `cr-407` Wave 2A).
//!
//! Single-source-of-truth schema flattened directly from
//! [`cozy_model_catalog::models::ideogram_4_6`], compiled under `#![deny(unused_variables)]` and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every advertised field is guaranteed to
//! be consumed.

#![forbid(unsafe_code)]

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::ideogram_4_6::{
    GenerateInput, GenerateInputFields, ImageInput, ImageInputFields, SPEC as IDEOGRAM46_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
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
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_inherited_canvas_aspect,
};
use strassen_components::media::{ImageOutputFormat, encode_image_rgba};
use strassen_components::rope::persist_rope;
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeConfig, VaeTileConfig};
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::image::RgbImage;
use strassen_model::{
    BoundReferenceRecord, DenoiseConfig, DenoiseLoop, DenoiseStep, DenoiseStepOutput, ModelError,
    ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx, SlotPool,
    TapSample, TextEncodeRequest, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::config::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_IN_CHANNELS, IDEOGRAM46_MAX_ASPECT_RATIO,
    IDEOGRAM46_MAX_IMAGE_PIXELS, IDEOGRAM46_MAX_IMAGE_SIDE, IDEOGRAM46_MAX_REFERENCE_TOKENS,
    IDEOGRAM46_MAX_TEXT_TOKENS, IDEOGRAM46_MIN_IMAGE_SIDE, IDEOGRAM46_PIXEL_STRIDE,
    IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS, IDEOGRAM46_QWEN3_VL_MAX_LAYER,
    Ideogram46Config, check_image_size, ideogram46_format_prompt, snap_reference_size,
    snapped_reference_tokens, v4_6_turbo_12_timesteps,
};
use crate::dit::{
    Ideogram46PrecomputedCond, Ideogram46Transformer, build_ideogram46_mrope,
    ideogram46_sequence_position_ids,
};
use crate::pipeline::{
    Ideogram46Flux2VaeBnStats, Ideogram46ReferenceLatent, flux2_tokens_to_ideogram46_ref_f32,
    ideogram46_gpu_euler_step_f32, ideogram46_tokens_to_flux2_bf16, resize_rgb8_bicubic,
};
use crate::snapback::{SnapbackParams, diff_snapback};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const RETIRED_KEEP_UNCHANGED_REASON: &str = "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

const SLOT_LATENTS_F32: &str = "ideogram.latents_f32";
const SLOT_V_PRED: &str = "ideogram.v_pred";
const SLOT_ZERO_SHIFT: &str = "ideogram.zero_shift";
const SLOT_IMG_INDICATOR: &str = "ideogram.img_indicator";
const SLOT_STEP_ADALN: &str = "ideogram.step_adaln";
const SLOT_COND_TOKENS: &str = "ideogram.cond_tokens";

/// Default output area in binary megapixels (`1024²`) for Ideogram 4.6
/// (Owner decision 2026-12-18: 4 MP default across all image generation/edit models).
pub const IDEOGRAM46_DEFAULT_MEGAPIXELS: f64 = DEFAULT_IMAGE_MEGAPIXELS;

/// Default step count for Ideogram 4.6 (`12`).
pub const fn default_steps() -> usize {
    IDEOGRAM46_DEFAULT_STEPS
}

/// Default guidance scale for Ideogram 4.6 (CFG-free `1.0`).
pub const fn default_guidance() -> f32 {
    1.0
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on Ideogram 4.6's 16-pixel stride (`IDEOGRAM46_PIXEL_STRIDE`), within `256..=8192` px sides,
/// `<= 16 MiP` (`IDEOGRAM46_MAX_IMAGE_PIXELS`), and `<= 6:1` aspect ratio
/// (`IDEOGRAM46_MAX_ASPECT_RATIO`).
pub fn resolve_ideogram_4_6_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = IDEOGRAM46_MIN_IMAGE_SIDE;
    const MAX_SIDE: u32 = IDEOGRAM46_MAX_IMAGE_SIDE;
    const GRID: u32 = IDEOGRAM46_PIXEL_STRIDE;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);
    const MAX_PIXELS: u64 = IDEOGRAM46_MAX_IMAGE_PIXELS;
    const MAX_RATIO: f64 = IDEOGRAM46_MAX_ASPECT_RATIO;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Ideogram 4.6 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Ideogram 4.6 `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let ratio = (f64::from(aspect_w) / f64::from(aspect_h)).clamp(1.0 / MAX_RATIO, MAX_RATIO);
    let area =
        (target_megapixels * (1u64 << 20) as f64).clamp(MIN_PIXELS as f64, MAX_PIXELS as f64);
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
    while f64::from(w.max(h)) > MAX_RATIO * f64::from(w.min(h)) {
        if w > h && w > MIN_SIDE {
            w -= GRID;
        } else if h > w && h > MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    Ok((w, h))
}

/// Estimate CUDA activation headroom (`StepCtx` + attention/MLP intermediates) from output
/// resolution so `WeightLoader::with_vram_budget` switches to VMM block streaming before a
/// 24 GiB GPU OOMs on `bf16` 4 MP (`2048×2048`, ~2.63 GiB `StepCtx`) generations.
pub fn ideogram46_activation_headroom_bytes(width: u32, height: u32) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels >= 3_500_000 {
        3_072 * MIB
    } else if pixels >= 1_500_000 {
        1_536 * MIB
    } else {
        512 * MIB
    }
}

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `ideogram-4-6/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Ideogram 4.6 dev (9.3B CFG-free 12-step): text-to-image and multi-reference image editing.",
    retired(
        "snapback" => "The `snapback` option is retired on Ideogram 4.6. Use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.",
        "diff_snapback" => "The `diff_snapback` option is retired on Ideogram 4.6. Use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.",
        "keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference."
    )
)]
pub struct Ideogram46GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "images")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub mu: Option<f64>,
    pub std: Option<f64>,
    pub alpha: Option<f64>,
    pub output_format: Option<String>,
}

/// Wire input contract for `ideogram-4-6/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "Ideogram 4.6 dev on a canvas: 12-step CFG-free text-to-image and multi-reference editing.",
    retired(
        "snapback" => "The `snapback` option is retired on Ideogram 4.6. Use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.",
        "diff_snapback" => "The `diff_snapback` option is retired on Ideogram 4.6. Use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.",
        "keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference."
    )
)]
pub struct Ideogram46ImageInputs {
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
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "images")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub mu: Option<f64>,
    pub std: Option<f64>,
    pub alpha: Option<f64>,
    pub output_format: Option<String>,
}

// ============================================================================
// Normalized Internal Request & Qwen3-VL-8B Text Encode Builder
// ============================================================================

/// Noise PRNG selection for Ideogram 4.6 initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ideogram46NoiseSource {
    /// Legacy xorshift64* + Box-Muller (`Noise::xorshift64star`, reproducing Cozy 0.28 /
    /// `54bf79feb5` saved seeds bit-for-bit).
    #[default]
    Xorshift64Star,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, parity mode).
    TorchCpu,
    /// Explicit SplitMix64 + Box-Muller (`Noise::splitmix64`).
    SplitMix64,
}

#[derive(Debug, Clone)]
struct PreparedReference {
    media: StagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct NormalizedIdeogram46Request {
    entrypoint: String,
    prompt_text: String,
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
    has_edit_target: bool,
    references: Vec<PreparedReference>,
    mask: Option<StagedMedia>,
    edit_frame: Option<EditFrame>,
    mu: f64,
    std: f64,
    alpha: f64,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

/// Build the canonical Qwen3-VL-8B 13-layer raw interleaved [`TextEncodeRequest`] for Ideogram 4.6
/// (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `packing = "gemma_interleaved"`,
/// `max_tokens = 2049` to detect `> 2048` loudly, `max_layer = 36`).
pub fn ideogram46_text_encode_request(
    prompt: &str,
    has_references: bool,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = ideogram46_format_prompt(prompt, has_references);
    let mut req = TextEncodeRequest::new(formatted, IDEOGRAM46_MAX_TEXT_TOKENS + 1)
        .with_layer_indices(
            IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS
                .iter()
                .map(|&l| l as i32)
                .collect(),
        )
        .with_packing("gemma_interleaved")
        .with_max_layer(IDEOGRAM46_QWEN3_VL_MAX_LAYER)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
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

fn parse_direct_references(raw: Vec<Value>) -> Result<Vec<PreparedReference>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut edit_idx: Option<usize> = None;
    for (i, item) in raw.into_iter().enumerate() {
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
    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
    }
    Ok(out)
}

fn parse_prompt_references(prompt: PromptInput) -> Result<(String, Vec<PreparedReference>)> {
    let mut out = Vec::with_capacity(prompt.references.len());
    let mut edit_idx: Option<usize> = None;
    for r in prompt.references {
        let is_edit = parse_role_is_edit(r.role.as_deref()).map_err(ModelError::InvalidInput)?;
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
    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
    }
    Ok((prompt.text, out))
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

fn convert_catalog_edit_frame(
    frame: Option<cozy_model_catalog::shared::EditFrame>,
) -> Result<Option<EditFrame>> {
    let Some(f) = frame else {
        return Ok(None);
    };
    let ef = EditFrame {
        x: f.x,
        y: f.y,
        w: f.w,
        h: f.h,
    };
    ef.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(ef))
}

fn probe_staged_image_dims(media: &StagedMedia) -> Option<(u32, u32)> {
    let res = media.resolved()?;
    res.width
        .zip(res.height)
        .filter(|&(w, h)| w > 0 && h > 0)
        .or_else(|| {
            res.path()
                .and_then(strassen_media::image::probe_file)
                .filter(|h| h.width > 0 && h.height > 0)
                .map(|h| (h.width, h.height))
        })
}

fn estimate_ideogram46_reference_tokens(
    output_width: u32,
    output_height: u32,
    references: &[PreparedReference],
) -> u32 {
    if references.is_empty() {
        return 0;
    }
    let fallback = (output_width.max(1), output_height.max(1));
    let mut total = 0u32;
    for r in references {
        let (rw, rh) = probe_staged_image_dims(&r.media).unwrap_or(fallback);
        total = total.saturating_add(snapped_reference_tokens(rw, rh));
    }
    total.min(IDEOGRAM46_MAX_REFERENCE_TOKENS as u32)
}

#[allow(clippy::too_many_arguments)]
fn finalize_normalized_request(
    entrypoint: &str,
    prompt_input: PromptInput,
    direct_references: Option<Vec<Value>>,
    single_image: Option<Value>,
    mask: Option<StagedMedia>,
    edit_frame_raw: Option<cozy_model_catalog::shared::EditFrame>,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    negative_prompt: Option<String>,
    seed_opt: Option<u64>,
    num_images: u32,
    turbo: bool,
    mu_opt: Option<f64>,
    std_opt: Option<f64>,
    alpha_opt: Option<f64>,
    output_format_opt: Option<String>,
    meta: &PrepareMeta,
) -> Result<NormalizedIdeogram46Request> {
    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {:?} declares a single-image output schema and cannot return num_images={num_images}",
            entrypoint
        )));
    }
    // Ideogram 4.6 is CFG-free (`negative_prompt` is accepted for envelope compatibility).
    let _ = negative_prompt;

    let (prompt_text, prompt_refs) = parse_prompt_references(prompt_input)?;
    let references = if !prompt_refs.is_empty() {
        prompt_refs
    } else if let Some(raw) = direct_references
        && !raw.is_empty()
    {
        parse_direct_references(raw)?
    } else if let Some(single) = single_image
        && !single.is_null()
    {
        vec![parse_single_wire_ref("image", single)?]
    } else {
        Vec::new()
    };
    let has_edit_target = references.first().is_some_and(|r| r.is_edit);
    let edit_frame = convert_catalog_edit_frame(edit_frame_raw)?;

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "Ideogram 4.6 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let target_mp = megapixels.unwrap_or(IDEOGRAM46_DEFAULT_MEGAPIXELS);
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let (ar_w, ar_h) =
        resolve_ideogram_4_6_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let explicit_dimensions =
        width_opt.is_some() || height_opt.is_some() || aspect_ratio.is_some();
    let (width, height) = if width_opt.is_some() || height_opt.is_some() {
        let req_w = u64::from(width_opt.unwrap_or(ar_w));
        let req_h = u64::from(height_opt.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let size_rule = SizeRule::new(
            IDEOGRAM46_PIXEL_STRIDE,
            IDEOGRAM46_MIN_IMAGE_SIDE,
            IDEOGRAM46_MAX_IMAGE_SIDE,
        );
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

    let steps = match steps_opt {
        Some(s) => {
            if !(1..=128).contains(&s) {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..=128"
                )));
            }
            s as usize
        }
        None => IDEOGRAM46_DEFAULT_STEPS,
    };

    let guidance_scale = match guidance_opt {
        Some(g) => {
            if !g.is_finite() || !(0.0..=50.0).contains(&g) {
                return Err(ModelError::InvalidInput(format!(
                    "`guidance` ({g}) must be finite and in 0.0..=50.0"
                )));
            }
            g as f32
        }
        None => default_guidance(),
    };

    let mu = mu_opt
        .filter(|v| v.is_finite())
        .unwrap_or(IDEOGRAM46_DEFAULT_MU);
    let std = std_opt
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(IDEOGRAM46_DEFAULT_STD);
    let alpha = alpha_opt
        .filter(|v| v.is_finite())
        .unwrap_or(IDEOGRAM46_DEFAULT_ALPHA);

    let seed = seed_opt.unwrap_or(42);
    let aspect_ratio_str = aspect_ratio.map(|a| a.as_str().to_owned());

    Ok(NormalizedIdeogram46Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels,
        explicit_dimensions,
        steps,
        guidance_scale,
        seed,
        num_images: num_images.max(1),
        turbo,
        has_edit_target,
        references,
        mask,
        edit_frame,
        mu,
        std,
        alpha,
        output_format,
        adjustments,
    })
}

fn resolve_effective_dimensions(
    req: &NormalizedIdeogram46Request,
    first_ref_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
        req.explicit_dimensions,
        req.has_edit_target,
        req.edit_frame,
        first_ref_dims,
    ) {
        let target_mp = req.megapixels.unwrap_or(IDEOGRAM46_DEFAULT_MEGAPIXELS);
        return resolve_ideogram_4_6_size(fw, fh, target_mp);
    }
    Ok((req.width, req.height))
}

fn build_prepared_invocation(
    req: NormalizedIdeogram46Request,
    meta: &PrepareMeta,
) -> PreparedInvocation {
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
    if req.edit_frame.is_some() {
        features.insert("edit_frame".into(), Value::from(true));
    }

    let geometry = DenoiseGeometry::image(req.width, req.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_ideogram46_reference_tokens(
            req.width,
            req.height,
            &req.references,
        ));
    let text_pre_encode = Some(ideogram46_text_encode_request(
        &req.prompt_text,
        !req.references.is_empty(),
        None,
    ));
    let entrypoint = req.entrypoint.clone();
    let adjustments = req.adjustments.clone();
    let turbo = req.turbo;

    PreparedInvocation {
        entrypoint,
        request: Box::new(req),
        features,
        geometry: Some(geometry),
        adjustments,
        text_pre_encode,
        turbo,
        variant_override: None,
        lora_activations: BTreeMap::new(),
        session_key_tags: BTreeMap::new(),
    }
}

fn consume_generate_inputs(
    inputs: Ideogram46GenerateInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedIdeogram46Request> {
    let Ideogram46GenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        guidance,
        negative_prompt,
        turbo,
        references,
        image,
        mu,
        std,
        alpha,
        output_format,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        edit_frame,
        mask,
    } = catalog.into_fields();
    finalize_normalized_request(
        "generate",
        prompt,
        references,
        image,
        mask,
        edit_frame,
        aspect_ratio,
        megapixels,
        width,
        height,
        steps,
        guidance,
        negative_prompt,
        seed,
        num_images,
        turbo,
        mu,
        std,
        alpha,
        output_format,
        meta,
    )
}

fn consume_image_inputs(
    inputs: Ideogram46ImageInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedIdeogram46Request> {
    let Ideogram46ImageInputsFields {
        catalog,
        width,
        height,
        num_images,
        steps,
        guidance,
        negative_prompt,
        turbo,
        references,
        image,
        mu,
        std,
        alpha,
        output_format,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        mask,
    } = catalog.into_fields();
    finalize_normalized_request(
        "image",
        instructions,
        references,
        image,
        mask,
        edit_frame,
        aspect_ratio,
        Some(megapixels as f64),
        width,
        height,
        steps,
        guidance,
        negative_prompt,
        seed,
        num_images,
        turbo,
        mu,
        std,
        alpha,
        output_format,
        meta,
    )
}

// ============================================================================
// Warm ModelSession (Resident DiT + SlotPool + GraphCache + Shared Flux2Vae)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct Ideogram46RopeCacheKey {
    num_text: usize,
    ref_grids: Vec<(usize, usize)>,
    grid_h: usize,
    grid_w: usize,
}

/// Resident warm GPU/CPU session for Ideogram 4.6 dev.
///
/// Field declaration order is safety-critical: GPU buffers (`slots`, `rope_cache`, `step_graph`,
/// `transformer`, `shared_vae`) drop BEFORE `engine`.
pub struct Ideogram46Session {
    pub transformer: Ideogram46Transformer,
    pub step_graph: StepGraph,
    pub graph_cache: GraphCache<()>,
    pub slots: SlotPool,
    rope_cache: Option<(Ideogram46RopeCacheKey, RopeTable)>,
    pub shared_vae: Option<(Arc<Flux2Vae>, Option<Arc<Engine>>)>,
    pub vae_bn_stats: Ideogram46Flux2VaeBnStats,
    pub loras: Arc<LoraSet>,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub use_graphs: bool,
    pub engine: Arc<Engine>,
}

impl Ideogram46Session {
    pub fn new(
        engine: Arc<Engine>,
        transformer: Ideogram46Transformer,
        use_graphs: bool,
    ) -> Self {
        let cuda_graphs = use_graphs && engine.is_cuda();
        Self {
            transformer,
            step_graph: StepGraph::new(cuda_graphs),
            graph_cache: GraphCache::new(16),
            slots: SlotPool::new(),
            rope_cache: None,
            shared_vae: None,
            vae_bn_stats: Ideogram46Flux2VaeBnStats::none(),
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            use_graphs,
            engine,
        }
    }

    pub fn with_vae(
        mut self,
        vae: Arc<Flux2Vae>,
        vae_engine: Option<Arc<Engine>>,
        bn_stats: Ideogram46Flux2VaeBnStats,
    ) -> Self {
        self.shared_vae = Some((vae, vae_engine));
        self.vae_bn_stats = bn_stats;
        self
    }

    fn ensure_vae(
        &mut self,
        weights: &WeightSlots,
    ) -> Result<(Arc<Flux2Vae>, Option<Arc<Engine>>, Ideogram46Flux2VaeBnStats)> {
        if self.vae_bn_stats.bn_mean.is_none()
            && self.vae_bn_stats.bn_var.is_none()
            && let Some(ckpt) = weights.checkpoint("vae").or_else(|| {
                weights
                    .checkpoint("transformer")
                    .filter(|ck| ck.header().component("vae").is_some())
            })
        {
            self.vae_bn_stats = read_flux2_vae_bn_stats(ckpt)?;
        }
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            self.shared_vae = Some((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
            return Ok((
                Arc::clone(&handle.vae),
                Some(Arc::clone(&handle.engine)),
                self.vae_bn_stats.clone(),
            ));
        }
        if let Some((ref vae, ref vae_eng)) = self.shared_vae {
            return Ok((
                Arc::clone(vae),
                vae_eng.clone(),
                self.vae_bn_stats.clone(),
            ));
        }
        let vae_ckpt = weights.checkpoint("vae").or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|ck| ck.header().component("vae").is_some())
        });
        let Some(ckpt) = vae_ckpt else {
            return Err(ModelError::Weights(
                "Ideogram 4.6 checkpoint is missing required `vae` component and no shared Flux2Vae resource was bound".into(),
            ));
        };
        let vae = Arc::new(Flux2Vae::from_checkpoint(
            Arc::clone(&self.engine),
            Arc::clone(ckpt),
        )?);
        self.shared_vae = Some((Arc::clone(&vae), None));
        Ok((vae, None, self.vae_bn_stats.clone()))
    }
}

impl ModelSession for Ideogram46Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some((_, Some(ref vae_engine))) = self.shared_vae {
            out.push(Arc::clone(vae_engine));
        }
        out
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let _ = self.engine.sync_compute();
        self.loras = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.step_graph.clear_and_destroy(&self.engine);
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.step_graph.clear_and_destroy(&self.engine);
        self.slots.clear();
        self.rope_cache = None;
        if let Some((_, Some(ref vae_engine))) = self.shared_vae {
            vae_engine.release_ephemeral_buffers();
        }
        self.shared_vae = None;
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Ideogram46Plugin (`ModelPlugin` on Strassen v1)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] implementation for `_/ideogram-4-6`.
#[derive(Debug, Clone)]
pub struct Ideogram46Plugin {
    noise_source: Ideogram46NoiseSource,
    use_graphs: bool,
}

impl Default for Ideogram46Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Ideogram46Plugin {
    pub fn new() -> Self {
        Self {
            noise_source: Ideogram46NoiseSource::Xorshift64Star,
            use_graphs: true,
        }
    }

    pub fn with_noise_source(mut self, source: Ideogram46NoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn sample_initial_noise_f32(&self, seed: u64, count: usize) -> Vec<f32> {
        match self.noise_source {
            Ideogram46NoiseSource::Xorshift64Star => Noise::xorshift64star(seed).randn_f32(count),
            Ideogram46NoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(count),
            Ideogram46NoiseSource::SplitMix64 => Noise::splitmix64(seed).randn_f32(count),
        }
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedIdeogram46Request,
    ) -> Result<ModelOutput> {
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        let (dit_cfg, dit_dominant_lane, vae, vae_engine, bn_stats, lora_epoch, instance_id, session_loras) = {
            let weights = ctx.weights().clone();
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not an Ideogram46Session".into())
                })?;
            let (vae, vae_engine, bn_stats) = sess.ensure_vae(&weights)?;
            (
                sess.transformer.config.clone(),
                sess.transformer.dominant_lane,
                vae,
                vae_engine,
                bn_stats,
                sess.lora_epoch,
                sess.instance_id,
                Arc::clone(&sess.loras),
            )
        };

        // 1. Decode reference images and optional mask, resolve canvas dimensions, apply edit_frame.
        let mut ref_images: Vec<RgbImage> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
            ref_images.push(
                RgbImage::new(w as usize, h as usize, rgb)
                    .map_err(|e| ModelError::Execution(format!("reference image: {e}")))?,
            );
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 {
                    "edit".to_owned()
                } else {
                    "reference".to_owned()
                },
            });
        }
        let first_ref_dims = ref_images
            .first()
            .map(|img| (img.width as u32, img.height as u32));
        let (effective_w, effective_h) =
            resolve_effective_dimensions(&req, first_ref_dims).map_err(ModelError::InvalidInput)?;
        if effective_w == 0
            || effective_h == 0
            || !effective_w.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
            || !effective_h.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
        {
            return Err(ModelError::InvalidInput(format!(
                "Ideogram 4.6 canvas {effective_w}x{effective_h} must be non-zero multiples of {IDEOGRAM46_PIXEL_STRIDE}"
            )));
        }

        let outpaint_mask =
            apply_explicit_edit_frame(&mut ref_images, req.edit_frame, effective_w, effective_h)?;

        let mask_gray: Option<(Vec<u8>, usize, usize)> = match (req.mask.as_ref(), outpaint_mask) {
            (Some(m), Some(om)) => {
                let (w, h, rgb, _digest) = decode_staged_image_rgb(m)?;
                let user_gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|px| px[0]).collect();
                let ew = effective_w as usize;
                let eh = effective_h as usize;
                let merged = merge_user_mask_with_outpaint(
                    &user_gray,
                    w as usize,
                    h as usize,
                    om,
                    ew,
                    eh,
                )?;
                Some((merged, ew, eh))
            }
            (Some(m), None) => {
                let (w, h, rgb, _digest) = decode_staged_image_rgb(m)?;
                let gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|px| px[0]).collect();
                Some((gray, w as usize, h as usize))
            }
            (None, Some(om)) => Some((om, effective_w as usize, effective_h as usize)),
            (None, None) => None,
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 2. Encode prompt via Qwen3-VL-8B 13-layer GemmaInterleaved extraction.
        ctx.set_stage("encoding prompt");
        let llm_dim = dit_cfg.llm_features_dim;
        let has_references = !ref_images.is_empty();
        let te_out = ctx
            .text_encoder()
            .encode(&ideogram46_text_encode_request(
                &req.prompt_text,
                has_references,
                Some(llm_dim),
            ))?;
        let (num_text, got_dim) = validate_text_embed_shape(&te_out.shape, llm_dim)?;
        if num_text > IDEOGRAM46_MAX_TEXT_TOKENS {
            return Err(ModelError::InvalidInput(format!(
                "Ideogram 4.6 prompt exceeds the {IDEOGRAM46_MAX_TEXT_TOKENS} token limit; shorten the prompt and retry"
            )));
        }
        let llm_bf16 = te_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            let f32_vals = te_out.to_f32_vec();
            ctx.tap_f32("text.hidden", None, vec![num_text, got_dim], &f32_vals);
        }

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 3. Configure StepCtx with AttentionPolicy, QuantPolicy, LoRAs, and Cancel token.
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

        let grid_h = (effective_h / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let grid_w = (effective_w / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let num_img = grid_h * grid_w;
        let act_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };

        // 4. Encode reference images into 4x4 `(ph, pw, C=32)` normalized tokens via shared Flux2Vae.
        let vae_ctx_owned = vae_engine
            .as_ref()
            .map(|e| {
                let scratch = if e.is_cuda() {
                    256 * 1024 * 1024
                } else {
                    64 * 1024 * 1024
                };
                StepCtx::with_engine(Arc::clone(e), scratch)
            })
            .transpose()?;

        let mut reference_latents: Vec<Ideogram46ReferenceLatent> =
            Vec::with_capacity(ref_images.len());
        if !ref_images.is_empty() {
            ctx.set_stage("encoding reference images");
            let mut snapped_sizes = Vec::with_capacity(ref_images.len());
            let mut total_ref_tokens = 0usize;
            for (i, img) in ref_images.iter().enumerate() {
                let (sw, sh) = snap_reference_size(img.width as u32, img.height as u32);
                check_image_size(&format!("reference image {i}"), sw, sh)?;
                total_ref_tokens += snapped_reference_tokens(sw, sh) as usize;
                snapped_sizes.push((sw, sh));
            }
            if total_ref_tokens > IDEOGRAM46_MAX_REFERENCE_TOKENS {
                return Err(ModelError::InvalidInput(format!(
                    "{} reference image(s) need {total_ref_tokens} tokens, exceeding max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}",
                    ref_images.len()
                )));
            }
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
            for (img, (sw, sh)) in ref_images.iter().zip(snapped_sizes) {
                let resized;
                let src = if img.width as u32 == sw && img.height as u32 == sh {
                    img
                } else {
                    resized = resize_rgb8_bicubic(img, sw as usize, sh as usize);
                    &resized
                };
                vae_ctx.begin_step();
                let (flux2_bf16, rows_2x2, cols_2x2) =
                    vae.encode_rgb8_to_tokens(vae_ctx, &src.data, sw, sh)?;
                let (ref_f32, r_gh, r_gw) = flux2_tokens_to_ideogram46_ref_f32(
                    &flux2_bf16,
                    rows_2x2 as usize,
                    cols_2x2 as usize,
                    &bn_stats,
                )?;
                let mut tokens_bf16 = Vec::with_capacity(ref_f32.len() * 2);
                for v in ref_f32 {
                    tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                reference_latents.push(Ideogram46ReferenceLatent {
                    tokens_bf16,
                    grid_h: r_gh,
                    grid_w: r_gw,
                });
            }
        }

        let ref_grids: Vec<(usize, usize)> = reference_latents
            .iter()
            .map(|r| (r.grid_h, r.grid_w))
            .collect();
        let num_ref: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();
        let total_seq = num_text + num_ref + num_img;

        // Allocate StepCtx with sized scratch matching Ideogram46Pipeline so CUDA Graph capture
        // never resizes scratch mid-loop.
        let _ = total_seq;
        let cancel_tok = Arc::clone(ctx.cancellation());
        {
            let step_ctx = ctx.step_ctx_mut();
            step_ctx.replace_quant_policy(quant_policy);
            step_ctx.replace_attn_policy(attn_policy);
            step_ctx.set_loras(Arc::clone(&effective_loras));
            step_ctx.set_cancel(cancel_tok);
            step_ctx.begin_step();
        }

        // 5. Build V4_6_TURBO_12 logit-normal schedule & TimestepSchedule.
        //    `v4_6_turbo_12_timesteps` yields ascending rectified-flow `t` (`~0` noise -> `~1` clean);
        //    `TimestepSchedule` requires non-increasing noise sigmas `sigma = 1 - t` (`~1` -> `~0`),
        //    while `adaln_all` receives the exact ascending `timesteps_f32` expected by the DiT.
        let timesteps_f32 = v4_6_turbo_12_timesteps(
            effective_w,
            effective_h,
            req.steps,
            req.mu,
            req.std,
            req.alpha,
        );
        let schedule = ideogram46_timestep_schedule(&timesteps_f32)?;
        let active_steps = schedule.steps();
        engine.set_planned_denoise_steps(Some(active_steps));

        // 6. Borrow persistent SlotPool & GraphCache from warm session and prepare fixed-VA slots.
        let (mut warm_slots, graph_cache) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                .expect("Ideogram46Session attached");
            (std::mem::take(&mut sess.slots), sess.graph_cache.clone())
        };

        let in_ch = dit_cfg.in_channels;
        let d = dit_cfg.emb_dim;
        let adaln_dim = dit_cfg.adaln_dim;

        let (_, _) = warm_slots.allocate_or_reuse(
            ctx.step_ctx(),
            SLOT_LATENTS_F32,
            &[1, num_img, in_ch],
            DType::F32,
        )?;
        let (_, _) = warm_slots.allocate_or_reuse(
            ctx.step_ctx(),
            SLOT_V_PRED,
            &[1, num_img, in_ch],
            act_dtype,
        )?;
        let (mut zero_shift, _) =
            warm_slots.allocate_or_reuse(ctx.step_ctx(), SLOT_ZERO_SHIFT, &[d], act_dtype)?;
        let (mut img_indicator, _) =
            warm_slots.allocate_or_reuse(ctx.step_ctx(), SLOT_IMG_INDICATOR, &[d], act_dtype)?;
        let (_, _) = warm_slots.allocate_or_reuse(
            ctx.step_ctx(),
            SLOT_STEP_ADALN,
            &[1, adaln_dim],
            act_dtype,
        )?;
        let (mut cond_tokens_slot, _) = warm_slots.allocate_or_reuse(
            ctx.step_ctx(),
            SLOT_COND_TOKENS,
            &[1, num_text + num_ref, d],
            act_dtype,
        )?;

        // Populate zero_shift, img_indicator, conditioning tokens, batched AdaLN, and MRoPE.
        let (rope, adaln_all) = {
            let (step_ctx, sess_opt) = ctx.step_ctx_and_session_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                .ok_or_else(|| ModelError::Execution("Ideogram46Session missing".into()))?;
            step_ctx.begin_step();

            let zeros = vec![0.0_f32; d];
            let z = match act_dtype {
                DType::Bf16 => step_ctx.from_host_f32_as_bf16(&zeros, [d])?,
                DType::F32 => step_ctx.from_host_f32(&zeros, [d])?,
                other => {
                    let tmp = step_ctx.from_host_f32(&zeros, [d])?;
                    nn::to_dtype(step_ctx, &tmp, other)?
                }
            };
            nn::copy_into(step_ctx, &z, &mut zero_shift)?;

            let ind = sess
                .transformer
                .precompute_output_image_indicator(step_ctx, act_dtype)?;
            nn::copy_into(step_ctx, &ind, &mut img_indicator)?;

            let llm_t = {
                let raw = step_ctx.from_host_bf16(&llm_bf16, [1, num_text, llm_dim])?;
                if act_dtype == DType::Bf16 {
                    raw
                } else {
                    nn::to_dtype(step_ctx, &raw, act_dtype)?
                }
            };
            let ref_t = if num_ref > 0 {
                let ref_ch = dit_cfg.ref_in_channels;
                let mut cat_bf16 = Vec::with_capacity(num_ref * ref_ch * 2);
                for r in &reference_latents {
                    cat_bf16.extend_from_slice(&r.tokens_bf16);
                }
                let raw = step_ctx.from_host_bf16(&cat_bf16, [1, num_ref, ref_ch])?;
                Some(if act_dtype == DType::Bf16 {
                    raw
                } else {
                    nn::to_dtype(step_ctx, &raw, act_dtype)?
                })
            } else {
                None
            };
            let (fresh_cond, _, _) = sess.transformer.precompute_conditioning_scratch(
                step_ctx,
                &llm_t,
                ref_t.as_ref(),
                &zero_shift,
            )?;
            nn::copy_into(step_ctx, &fresh_cond, &mut cond_tokens_slot)?;

            let rope_key = Ideogram46RopeCacheKey {
                num_text,
                ref_grids: ref_grids.clone(),
                grid_h,
                grid_w,
            };
            let rope = if let Some((ck, cr)) = sess.rope_cache.as_ref()
                && ck == &rope_key
            {
                cr.clone()
            } else {
                let positions =
                    ideogram46_sequence_position_ids(num_text, &ref_grids, grid_h, grid_w);
                let rope_scratch = build_ideogram46_mrope(step_ctx, &dit_cfg, &positions)?;
                let persisted = persist_rope(step_ctx, &rope_scratch)?;
                sess.rope_cache = Some((rope_key, persisted.clone()));
                persisted
            };

            let adaln_all = sess.transformer.precompute_adaln_inputs(
                step_ctx,
                &timesteps_f32[..active_steps],
                act_dtype,
            )?;
            (rope, adaln_all)
        };

        let precomputed_cond = Ideogram46PrecomputedCond {
            cond_tokens: cond_tokens_slot,
            num_text_tokens: num_text,
            num_ref_tokens: num_ref,
        };

        // Align explicit inpaint/outpaint mask & snapback reference to output dimensions.
        let ew = effective_w as usize;
        let eh = effective_h as usize;
        let aligned_mask_gray = match mask_gray {
            Some((bytes, mw, mh)) if mw != ew || mh != eh => {
                let crop =
                    strassen_media::resize::cover_crop_region(mw, mh, ew, eh).map_err(|e| {
                        ModelError::InvalidInput(format!(
                            "Ideogram 4.6 mask cover-crop failed: {e}"
                        ))
                    })?;
                let mut resized = vec![0u8; ew * eh];
                for y in 0..eh {
                    let sy = crop.y + ((y * crop.height) / eh).min(crop.height - 1);
                    for x in 0..ew {
                        let sx = crop.x + ((x * crop.width) / ew).min(crop.width - 1);
                        resized[y * ew + x] = bytes[sy * mw + sx];
                    }
                }
                Some((resized, ew, eh))
            }
            other => other,
        };
        let snapback_ref: Option<RgbImage> = if aligned_mask_gray.is_some()
            && let Some(ref0) = ref_images.first()
            && (ref0.width != ew || ref0.height != eh)
        {
            let resized = strassen_media::resize::resize_cover_crop_rgb8(
                &ref0.data,
                ref0.width,
                ref0.height,
                ew,
                eh,
                strassen_media::resize::RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| {
                ModelError::InvalidInput(format!("Ideogram 4.6 snapback reference resize failed: {e}"))
            })?;
            Some(
                RgbImage::new(ew, eh, resized)
                    .map_err(|e| ModelError::Execution(format!("snapback reference image: {e}")))?,
            )
        } else {
            None
        };

        let tile_config = VaeTileConfig::full();
        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let num_images = req.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let mut final_out_dims = (effective_w, effective_h);

        let mut denoiser = DenoiseLoop::new(DenoiseConfig {
            preview_every: None,
            world_size: 1,
        })
        .with_slots(warm_slots)
        .with_graph_cache(&graph_cache);

        let batch_result: Result<()> = (|| {
            for img_idx in 0..num_images {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                let img_seed = req.seed.wrapping_add(u64::from(img_idx));
                let init_latents_f32 =
                    self.sample_initial_noise_f32(img_seed, num_img * IDEOGRAM46_IN_CHANNELS);

                // Upload initial FP32 noise into fixed-VA SLOT_LATENTS_F32.
                {
                    let mut lat_slot = denoiser
                        .slots()
                        .get(SLOT_LATENTS_F32)
                        .cloned()
                        .ok_or_else(|| {
                            ModelError::Execution("Ideogram46 missing SLOT_LATENTS_F32".into())
                        })?;
                    ctx.step_ctx().begin_step();
                    let init_t = ctx
                        .step_ctx()
                        .from_host_f32(&init_latents_f32, [1, num_img, in_ch])?;
                    nn::copy_into(ctx.step_ctx(), &init_t, &mut lat_slot)?;
                }

                ctx.set_stage("denoising");
                let _plan_guard = engine.denoise_plan_guard();
                let loras_for_resume = Arc::clone(&effective_loras);
                let use_graphs = self.use_graphs;
                let last_step_completed = Cell::new(0usize);

                let ref_count = ref_grids.len();
                let key_fn = move |step: &DenoiseStep| {
                    let mut segs = vec![
                        RefSegmentMeta {
                            role_tag: 1,
                            token_len: num_text,
                            start_offset: 0,
                        },
                        RefSegmentMeta {
                            role_tag: 2,
                            token_len: num_img,
                            start_offset: num_text + num_ref,
                        },
                    ];
                    if num_ref > 0 {
                        segs.push(RefSegmentMeta {
                            role_tag: 3u32.wrapping_add(ref_count as u32),
                            token_len: num_ref,
                            start_offset: num_text,
                        });
                    }
                    let regime = ExecutionRegime::new("ideogram_v4_6_cfg_free").with_segments(segs);
                    GraphKey::builder(0, 0)
                        .model_instance_id(instance_id)
                        .regime(&regime)
                        .lora_epoch(lora_epoch)
                        .scratch_gen(step.slot_pool_epoch)
                        .attention_policy_hash(attn_policy_hash)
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
                            .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                        {
                            sess.transformer.suspend_vmm_plans();
                        }
                        Ok(eng.reclaim_own_vmm_weights() as u64)
                    },
                    |c| {
                        let allow_plan_activate = !use_graphs || last_step_completed.get() >= 1;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                        {
                            sess.transformer
                                .resume_vmm_plans(&loras_for_resume, allow_plan_activate)?;
                        }
                        Ok(())
                    },
                    |c, slots, step| {
                        let capture_v0 = step.step_index == 0 && c.tap_enabled();
                        let delta = ideogram46_step_delta(step.sigma_now, step.sigma_next);
                        let mut latents_f32 = slots
                            .get(SLOT_LATENTS_F32)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_LATENTS_F32".into()))?;
                        let mut v_pred = slots
                            .get(SLOT_V_PRED)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_V_PRED".into()))?;
                        let mut step_adaln = slots
                            .get(SLOT_STEP_ADALN)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_STEP_ADALN".into()))?;
                        let z_shift = slots
                            .get(SLOT_ZERO_SHIFT)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_ZERO_SHIFT".into()))?;
                        let ind = slots
                            .get(SLOT_IMG_INDICATOR)
                            .cloned()
                            .ok_or_else(|| ModelError::Execution("missing SLOT_IMG_INDICATOR".into()))?;

                        let v0_host = {
                            let (step_ctx, sess_opt) = c.step_ctx_and_session_mut();
                            let sess = sess_opt
                                .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                                .ok_or_else(|| {
                                    ModelError::Execution(
                                        "Ideogram46Session missing during denoise step".into(),
                                    )
                                })?;

                            step_ctx.begin_step();
                            let x_step = if act_dtype == DType::F32 {
                                latents_f32.clone()
                            } else {
                                nn::to_dtype(step_ctx, &latents_f32, act_dtype)?
                            };
                            let step_adaln_slice = adaln_all.narrow(0, step.step_index, 1)?;
                            nn::copy_into(step_ctx, &step_adaln_slice, &mut step_adaln)?;

                            let graph_opt = if use_graphs && step_ctx.engine().is_cuda() {
                                Some(&mut sess.step_graph)
                            } else {
                                None
                            };
                            sess.transformer.forward_with_precomputed_adaln_into(
                                step_ctx,
                                &x_step,
                                &precomputed_cond,
                                &step_adaln,
                                &ind,
                                &rope,
                                &z_shift,
                                step.step_index,
                                step.total_steps,
                                graph_opt,
                                &mut v_pred,
                            )?;
                            ideogram46_gpu_euler_step_f32(
                                step_ctx,
                                &mut latents_f32,
                                &v_pred,
                                delta,
                            )?;

                            if capture_v0 {
                                Some(step_ctx.to_host_f32(&v_pred)?)
                            } else {
                                None
                            }
                        };

                        if let Some(v0) = v0_host {
                            c.tap_f32("v.step0", Some(0), vec![num_img, in_ch], &v0);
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

                let lat_slot = denoiser
                    .slots()
                    .get(SLOT_LATENTS_F32)
                    .cloned()
                    .ok_or_else(|| ModelError::Execution("missing SLOT_LATENTS_F32".into()))?;
                if ctx.tap_enabled() {
                    let tap =
                        TapSample::from_tensor("latent.final", None, ctx.step_ctx(), &lat_slot)?;
                    ctx.tap("latent.final", tap);
                }
                let final_latents_f32 = ctx.step_ctx().to_host_f32(&lat_slot)?;

                // 7. Decode final latent with shared Flux2Vae, apply optional masked diff_snapback, encode.
                if !vae.has_decoder() {
                    return Err(ModelError::Weights(
                        "Flux2Vae decoder is not loaded; cannot decode latent image".into(),
                    ));
                }
                let flux2_bf16 =
                    ideogram46_tokens_to_flux2_bf16(&final_latents_f32, grid_h, grid_w, &bn_stats)?;
                let mut decoded = {
                    let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
                    vae_ctx.begin_step();
                    vae.decode_tokens_to_rgb8(
                        vae_ctx,
                        &flux2_bf16,
                        grid_h as u32,
                        grid_w as u32,
                        tile_config,
                    )?
                };

                if aligned_mask_gray.is_some()
                    && let Some(ref0) = snapback_ref.as_ref().or_else(|| ref_images.first())
                    && decoded.width as usize == ref0.width
                    && decoded.height as usize == ref0.height
                {
                    let out_rgb = RgbImage {
                        width: decoded.width as usize,
                        height: decoded.height as usize,
                        data: decoded.to_rgb8(),
                    };
                    let snapped = diff_snapback(
                        &out_rgb,
                        ref0,
                        aligned_mask_gray
                            .as_ref()
                            .map(|(b, w, h)| (b.as_slice(), *w, *h)),
                        None,
                        SnapbackParams::default(),
                    )?;
                    for (dst, src) in decoded
                        .rgba8
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(snapped.data.as_chunks::<3>().0)
                    {
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                    }
                }

                let out_w = decoded.width;
                let out_h = decoded.height;
                let rgba = decoded.rgba8;
                final_out_dims = (out_w, out_h);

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
                ctx.set_stage("decoding");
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
            .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
        {
            sess.slots = reclaimed_slots;
        }
        batch_result?;

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.steps = req.steps;
        meta_mut.guidance_scale = req.guidance_scale;
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = bound_refs;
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

impl ModelPlugin for Ideogram46Plugin {
    type Inputs = Ideogram46GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &IDEOGRAM46_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let transformer = if let Some(ckpt) = weights.checkpoint("transformer") {
            #[cfg(feature = "cuda")]
            {
                let dit_comp = ckpt
                    .component("transformer")
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let dit_cfg = Ideogram46Config::from_component(dit_comp)?;
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                let headroom = ideogram46_activation_headroom_bytes(2048, 2048);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(ckpt),
                    "transformer",
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), headroom);
                Ideogram46Transformer::load(&dit_cfg, &loader)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ckpt;
                return Err(ModelError::Execution(
                    "Ideogram 4.6 live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<Ideogram46Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Ideogram46Config::dev);
            Ideogram46Transformer::load(&cfg, loader)?
        } else {
            return Err(ModelError::Weights(
                "Ideogram 4.6 requires `transformer` checkpoint or WeightLoader slot".into(),
            ));
        };

        let mut session = Ideogram46Session::new(engine, transformer, self.use_graphs);
        if let Some(vae_ckpt) = weights.checkpoint("vae").or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|ck| ck.header().component("vae").is_some())
        }) {
            session.vae_bn_stats = read_flux2_vae_bn_stats(vae_ckpt)?;
        }
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            session.shared_vae = Some((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
        }
        Ok(Box::new(session))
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
            "image" => "image",
            _ => "generate",
        };
        if let Some(obj) = normalized_payload.as_object() {
            for retired in ["snapback", "diff_snapback"] {
                if obj.contains_key(retired) {
                    return Err(ModelError::Schema(SchemaError::RetiredField {
                        entrypoint: ep_name,
                        field: retired.to_owned(),
                        reason: format!(
                            "The `{retired}` option is retired on Ideogram 4.6. \
                             Use `<edit:name>` in your prompt to edit an image in place, \
                             or `<name>` to use it as a reference."
                        ),
                    }));
                }
            }
            if obj.contains_key("keep_unchanged") {
                return Err(ModelError::Schema(SchemaError::RetiredField {
                    entrypoint: ep_name,
                    field: "keep_unchanged".to_owned(),
                    reason: RETIRED_KEEP_UNCHANGED_REASON.to_owned(),
                }));
            }
        }

        let req = match entrypoint {
            "" | "generate" => {
                let parsed = Ideogram46GenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(parsed, meta)?
            }
            "image" => {
                let parsed = Ideogram46ImageInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(parsed, meta)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, image)",
                    IDEOGRAM46_SPEC.id
                )));
            }
        };
        Ok(build_prepared_invocation(req, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedIdeogram46Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "Ideogram 4.6 received mismatched prepared request type".into(),
                )
            })?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut m) = req.mask {
            m.resolve("mask", MediaKind::Image, staged)?;
        }
        // Refresh probed geometry & per-ref 32px-stride reference token admission.
        let first_ref_dims = req
            .references
            .first()
            .and_then(|r| probe_staged_image_dims(&r.media));
        if let Ok((w, h)) = resolve_effective_dimensions(req, first_ref_dims) {
            prepared.geometry = Some(
                DenoiseGeometry::image(w, h)
                    .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
                    .with_reference_tokens(estimate_ideogram46_reference_tokens(
                        w,
                        h,
                        &req.references,
                    )),
            );
        }
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedIdeogram46Request>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "Ideogram 4.6 received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, &meta)?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(
                &format!("references[{i}]"),
                MediaKind::Image,
                ctx.staged_inputs(),
            )?;
        }
        if let Some(ref mut m) = req.mask {
            m.resolve("mask", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn validate_text_embed_shape(shape: &[usize], expected_dim: usize) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "Ideogram 4.6 hidden states shape {shape:?} != expected [S>0, {expected_dim}]"
        )));
    }
    Ok((shape[0], shape[1]))
}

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
    let (w, h, rgb) = strassen_media::image::decode_image_file_rgb(path)
        .map_err(|e| ModelError::Execution(format!("decode staged image {}: {e}", path.display())))?;
    Ok((w, h, rgb, digest))
}

fn apply_explicit_edit_frame(
    ref_images: &mut [RgbImage],
    edit_frame: Option<EditFrame>,
    effective_w: u32,
    effective_h: u32,
) -> Result<Option<Vec<u8>>> {
    let Some(effective_frame) = edit_frame else {
        return Ok(None);
    };
    let Some(ref0) = ref_images.first_mut() else {
        return Ok(None);
    };
    let rw = ref0.width as u32;
    let rh = ref0.height as u32;
    if effective_frame.is_identity() && !aspect_ratio_mismatches(rw, rh, effective_w, effective_h) {
        return Ok(None);
    }
    let prepared = prepare_edit_frame(
        &ref0.data,
        rw,
        rh,
        &effective_frame,
        effective_w,
        effective_h,
    )
    .map_err(ModelError::InvalidInput)?;
    let outpaint_mask = if outpaint_paste_allowed(
        prepared.mask_gray.as_deref(),
        &effective_frame,
        rw,
        rh,
        effective_w,
        effective_h,
    ) {
        prepared.mask_gray
    } else {
        None
    };
    *ref0 = RgbImage::new(
        prepared.width as usize,
        prepared.height as usize,
        prepared.rgb,
    )
    .map_err(|e| ModelError::Execution(format!("reference image: {e}")))?;
    Ok(outpaint_mask)
}

fn merge_user_mask_with_outpaint(
    user_gray: &[u8],
    mw: usize,
    mh: usize,
    mut outpaint_mask: Vec<u8>,
    ew: usize,
    eh: usize,
) -> Result<Vec<u8>> {
    if outpaint_mask.len() != ew.saturating_mul(eh) {
        return Err(ModelError::InvalidInput(format!(
            "Ideogram 4.6 outpaint mask length {} != expected {} ({ew}x{eh})",
            outpaint_mask.len(),
            ew.saturating_mul(eh)
        )));
    }
    if user_gray.len() != mw.saturating_mul(mh) {
        return Err(ModelError::InvalidInput(format!(
            "Ideogram 4.6 user mask length {} != expected {} ({mw}x{mh})",
            user_gray.len(),
            mw.saturating_mul(mh)
        )));
    }
    let crop = strassen_media::resize::cover_crop_region(mw, mh, ew, eh)
        .map_err(|e| ModelError::InvalidInput(format!("Ideogram 4.6 mask cover-crop failed: {e}")))?;
    for y in 0..eh {
        let sy = crop.y + ((y * crop.height) / eh).min(crop.height - 1);
        for x in 0..ew {
            let sx = crop.x + ((x * crop.width) / ew).min(crop.width - 1);
            let idx = y * ew + x;
            outpaint_mask[idx] = outpaint_mask[idx].max(user_gray[sy * mw + sx]);
        }
    }
    Ok(outpaint_mask)
}

fn decode_tfs_f32(dtype: &tensorfs::format::Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        tensorfs::format::Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        tensorfs::format::Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()),
        other => Err(ModelError::Weights(format!(
            "unsupported VAE BN stats dtype {other:?} (expected F32 or BF16)"
        ))),
    }
}

fn read_flux2_vae_bn_stats(vae_checkpoint: &Checkpoint) -> Result<Ideogram46Flux2VaeBnStats> {
    let comp = vae_checkpoint
        .component("vae")
        .map_err(|e| ModelError::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
    let cfg = VaeConfig::from_component(comp)?;
    if !cfg.has_batch_norm {
        return Ok(Ideogram46Flux2VaeBnStats::none());
    }
    let read_f32_vec = |key: &str| -> Result<Option<Vec<f32>>> {
        let Some(t) = comp.tensors.iter().find(|t| t.key == key) else {
            return Ok(None);
        };
        let raw = vae_checkpoint
            .read("vae", key)
            .map_err(|e| ModelError::Weights(format!("read vae.{key}: {e}")))?;
        Ok(Some(decode_tfs_f32(&t.dtype, &raw)?))
    };
    Ok(Ideogram46Flux2VaeBnStats {
        bn_mean: read_f32_vec("bn.running_mean")?,
        bn_var: read_f32_vec("bn.running_var")?,
        bn_eps: cfg.batch_norm_eps,
    })
}

fn ideogram46_timestep_schedule(timesteps_f32: &[f32]) -> strassen::Result<TimestepSchedule> {
    let sigmas_f64: Vec<f64> = timesteps_f32
        .iter()
        .map(|&t| (1.0 - f64::from(t)).clamp(0.0, 1.0))
        .collect();
    TimestepSchedule::from_sigmas(sigmas_f64)
}

#[inline]
fn ideogram46_step_delta(sigma_now: f64, sigma_next: f64) -> f32 {
    (sigma_now - sigma_next) as f32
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideogram46_plugin_prepare_enforces_retired_fields_and_size_resolution() {
        let plugin = Ideogram46Plugin::new();
        let meta = PrepareMeta {
            application: "ideogram_4_6:app".into(),
            variant_name: "ideogram-4-6-dev".into(),
            block_count: 34,
            residency_mode: Some(json!("vmm")),
            single_image_output: false,
        };

        let prep = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": "a clean modernist poster reading \"COZY\"",
                    "aspect_ratio": "16:9",
                    "megapixels": 4.0,
                    "steps": 12
                }),
                &meta,
            )
            .expect("valid generate payload must prepare cleanly");
        assert_eq!(prep.entrypoint, "generate");
        assert_eq!(prep.features["steps"], json!(12));
        let te = prep
            .text_pre_encode
            .as_ref()
            .expect("pre_encode must be populated");
        assert_eq!(te.packing.as_deref(), Some("gemma_interleaved"));
        assert_eq!(te.max_tokens, IDEOGRAM46_MAX_TEXT_TOKENS + 1);
        assert_eq!(te.max_layer, Some(IDEOGRAM46_QWEN3_VL_MAX_LAYER));
        assert_eq!(te.layer_indices.len(), 13);

        // Retired fields fail loudly even when false or null.
        for retired_key in ["snapback", "diff_snapback", "keep_unchanged"] {
            for val in [json!(true), json!(false), Value::Null] {
                let err = plugin
                    .prepare("generate", json!({ retired_key: val }), &meta)
                    .unwrap_err();
                let msg = err.to_string();
                assert!(msg.contains(retired_key), "{msg}");
                assert!(msg.contains("<edit:name>"), "{msg}");
            }
        }

        // Unknown fields fail loudly.
        assert!(
            plugin
                .prepare("generate", json!({"prompt": "hi", "bogus": 1}), &meta)
                .is_err()
        );
    }

    #[test]
    fn v4_6_turbo_12_timestep_schedule_non_increasing_and_euler_delta_parity() {
        for &(w, h, steps) in &[
            (1024u32, 1024u32, 12usize),
            (1312, 704, 12),
            (512, 512, 4),
            (1024, 1024, 1),
            (1024, 1024, 24),
        ] {
            let ts = v4_6_turbo_12_timesteps(
                w,
                h,
                steps,
                IDEOGRAM46_DEFAULT_MU,
                IDEOGRAM46_DEFAULT_STD,
                IDEOGRAM46_DEFAULT_ALPHA,
            );
            assert_eq!(ts.len(), steps + 1);
            // Verify `v4_6_turbo_12_timesteps` is strictly ascending (`t = 0 -> 1`).
            for pair in ts.windows(2) {
                assert!(pair[1] > pair[0], "expected ascending t, got {pair:?}");
            }

            let schedule = ideogram46_timestep_schedule(&ts)
                .expect("descending sigma = 1 - t must build valid TimestepSchedule");
            assert_eq!(schedule.steps(), steps);

            let sigmas = schedule.sigmas();
            for pair in sigmas.windows(2) {
                assert!(
                    pair[0] >= pair[1] && pair[0] <= 1.0 && pair[1] >= 0.0,
                    "sigmas must be non-increasing in [0, 1], got {pair:?}"
                );
            }
            for i in 0..steps {
                let (sigma_now, sigma_next) = schedule.step_pair(i).expect("valid step pair");
                let delta = ideogram46_step_delta(sigma_now, sigma_next);
                let expected = ts[i + 1] - ts[i];
                assert!(delta > 0.0, "step {i}: delta must be positive, got {delta}");
                assert!(
                    (delta - expected).abs() < 1e-6,
                    "step {i} ({w}x{h}, steps={steps}): delta={delta} != t[i+1]-t[i]={expected}"
                );
            }
        }
    }

    #[test]
    fn ideogram46_probed_reference_tokens_and_54bf79feb5_rng_parity() {
        use cozy_plugin_spec::ResolvedStagedMedia;

        let plugin = Ideogram46Plugin::new();
        assert_eq!(
            plugin.sample_initial_noise_f32(42, 32),
            strassen::noise::legacy_xorshift64star_gaussian_f32(42, 32),
        );

        let mut prep = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": {"text": "restyle <hero>", "references": [{"key": "hero", "type": "image", "file": "r0", "role": "edit"}]},
                    "width": 2048, "height": 2048
                }),
                &PrepareMeta::default(),
            )
            .unwrap();
        let mut staged = StagedInputs::new();
        let mut media = ResolvedStagedMedia::from_path("r0", MediaKind::Image, std::path::PathBuf::from("/tmp/ref1024.png"));
        (media.width, media.height) = (Some(1024), Some(1024));
        staged.insert(media);
        ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
        let geom = prep.geometry.as_ref().unwrap();
        assert_eq!((geom.width, geom.height, geom.reference_tokens), (2048, 2048, 1024));
    }
}
