//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for FLUX.3 Image Klein
//! (`_/flux.3-klein`, `cr-406` Pilot A).
//!
//! Single-source-of-truth schema flattened directly from
//! [`cozy_model_catalog::models::flux_3_klein`], compiled under `#![deny(unused_variables)]` and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every advertised field is guaranteed to
//! be consumed.

#![forbid(unsafe_code)]

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput, UpscaleInputFields,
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
use strassen::diffusion::{FlowMatchShift, TimestepSchedule, img2img_init};
use strassen::engine::Engine;
use strassen::graph::StepGraph;
use strassen::graph_cache::GraphCache;
use strassen::nn::{RopeLayout, RopeTable};
use strassen::noise::Noise;
use strassen::scheduler::f32_to_bf16_bits;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::media::{ImageOutputFormat, encode_image_rgba};
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeTileConfig};
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::{
    BoundReferenceRecord, DenoiseConfig, DenoiseLoop, DenoiseStep, DenoiseStepOutput,
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    SlotPool, TapSample, TextEncodeRequest, WeightSlots,
};

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE,
    FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE, FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS,
    FLUX3_TEXT_MAX_LAYER, FLUX3_UPSCALE_DEFAULT_DENOISE, Flux3KleinConfig, default_guidance,
    default_steps, truncate_schedule_for_denoise,
};
use crate::layout::{
    Flux3Region, crop_rgba8, parse_flux3_normalized_box_json, parse_flux3_normalized_box_slice,
    parse_flux3_regions, prepare_multi_reference_rgb, prepare_single_reference_rgb,
    reference_canvas, resolve_flux3_effective_prompt, resolve_flux3_klein_canvas_dimensions,
    resolve_flux3_klein_size,
};
use crate::model::{
    Flux3StepLayout, Flux3Transformer2DModel, SLOT_LATENT_F32, SLOT_REF_LATENTS,
    SLOT_TEXT_EMBEDS, SLOT_TEXT_EMBEDS_UNCOND, joint_position_ids, read_latent_as_bf16,
    upload_latent_f32,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const RETIRED_KEEP_UNCHANGED_REASON: &str = "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `flux.3-klein/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Klein Base, 50 steps with CFG 4: text to image, or an edit of up to ten ordered pictures.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux3GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `flux.3-klein/generate_turbo` (flattens catalog [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "The distilled Klein, 16 steps, no guidance: text to image, or an edit of up to ten ordered pictures.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux3GenerateTurboInputs {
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
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `flux.3-klein/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "FLUX.3 Klein on a canvas, upsampled: the distilled model, or Base, which loads only when asked for.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux3ImageInputs {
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
    #[cozy(alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image), alias = "image")]
    pub init_image: Option<StagedMedia>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

/// Wire input contract for `flux.3-klein/upscale` (flattens catalog [`UpscaleInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "The picture larger: Klein edits it at the size asked, the picture Lanczos-upscaled to the canvas both as the reference and, below `denoise`, as the start.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux3UpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    #[cozy(staged_media(image), max_items = 10, alias = "instructions")]
    pub prompt: Option<PromptInput>,
    pub aspect_ratio: Option<AspectRatio>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(default = true)]
    pub upscale: bool,
    pub output_format: Option<String>,
}

// ============================================================================
// Normalized Internal Request & Qwen3-VL Text Encode Builder
// ============================================================================

/// Noise PRNG selection for FLUX.3 Klein initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flux3NoiseSource {
    /// Legacy SplitMix64 + Box-Muller (`Noise::splitmix64`, reproducing Cozy 0.28 / `54bf79feb5`
    /// `DeterministicNormalRng` saved seeds bit-for-bit).
    #[default]
    SplitMix64,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, upstream parity mode).
    TorchCpu,
}

#[derive(Debug, Clone)]
struct PreparedReference {
    key: String,
    media: StagedMedia,
    is_edit: bool,
    placement_box: Option<[f64; 4]>,
}

#[derive(Debug, Clone)]
struct NormalizedFlux3Request {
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
    upscale: bool,
    denoise: f64,
    prompt_drafting: bool,
    has_edit_target: bool,
    references: Vec<PreparedReference>,
    init_image: Option<StagedMedia>,
    regions: Vec<Flux3Region>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedFlux3Request {
    fn has_placed_references(&self) -> bool {
        self.references.iter().any(|r| r.placement_box.is_some())
    }

    fn effective_prompt(&self) -> String {
        let boxes: Vec<Option<[f64; 4]>> =
            self.references.iter().map(|r| r.placement_box).collect();
        resolve_flux3_effective_prompt(
            &self.prompt_text,
            &boxes,
            !self.references.is_empty(),
            &self.regions,
        )
    }
}

/// Build the canonical Qwen3-VL-4B [`TextEncodeRequest`] for FLUX.3 Klein (layers
/// `[4, 8, 12, 16, 20, 24, 28, 32]`, `pad_multiple = 80`, `max_tokens = 4096`, `max_layer = 32`).
pub fn flux3_klein_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let mut req = TextEncodeRequest::new(formatted, FLUX3_MAX_TEXT_TOKENS)
        .with_layer_indices(FLUX3_TEXT_LAYERS.iter().map(|&l| l as i32).collect())
        .with_pad_multiple(FLUX3_PAD_MULTIPLE)
        .with_max_layer(FLUX3_TEXT_MAX_LAYER)
        .with_hf_hidden_state_index(true)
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

fn parse_direct_references(raw: Vec<Value>) -> Result<Vec<PreparedReference>> {
    if raw.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut edit_idx: Option<usize> = None;
    for (i, item) in raw.into_iter().enumerate() {
        let field = format!("references[{i}]");
        let (key, is_edit, placement_box, media) = match item {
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
                let is_edit = parse_role_is_edit(role_str.as_deref())
                    .map_err(ModelError::InvalidInput)?;
                let key = obj
                    .remove("key")
                    .or_else(|| obj.remove("name"))
                    .and_then(|v| match v {
                        Value::String(s) => Some(s),
                        _ => None,
                    })
                    .unwrap_or_default();
                let placement_box = obj
                    .remove("box")
                    .filter(|v| !v.is_null())
                    .map(|v| parse_flux3_normalized_box_json(&v, &format!("{field}.box")))
                    .transpose()
                    .map_err(ModelError::InvalidInput)?;
                let media = StagedMedia::from_wire_value(&field, Value::Object(obj))?;
                (key, is_edit, placement_box, media)
            }
            other => {
                let media = StagedMedia::from_wire_value(&field, other)?;
                (String::new(), false, None, media)
            }
        };
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        out.push(PreparedReference {
            key,
            media,
            is_edit,
            placement_box,
        });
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
    if prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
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
            key: r.name,
            media: r.media,
            is_edit,
            placement_box: None,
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

fn apply_boxes_map(
    boxes: BTreeMap<String, Vec<f64>>,
    references: &mut [PreparedReference],
) -> Result<()> {
    for (k, raw_coords) in boxes {
        let norm_box = parse_flux3_normalized_box_slice(&raw_coords, &format!("boxes.{k}"))
            .map_err(ModelError::InvalidInput)?;
        let matched_idx = references
            .iter()
            .position(|r| !r.key.is_empty() && r.key == k)
            .or_else(|| {
                k.strip_prefix("ref_image_")
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&i| i < references.len())
            })
            .or_else(|| {
                k.strip_prefix("image_")
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|n| n.checked_sub(1))
                    .filter(|&i| i < references.len())
            });
        let idx = matched_idx.ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "FLUX.3 Klein `boxes` key {k:?} does not match any reference image"
            ))
        })?;
        references[idx].placement_box = Some(norm_box);
    }
    Ok(())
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

#[allow(clippy::too_many_arguments)]
fn finalize_normalized_request(
    entrypoint: &str,
    prompt_input: PromptInput,
    direct_references: Option<Vec<Value>>,
    init_image: Option<StagedMedia>,
    boxes: BTreeMap<String, Vec<f64>>,
    raw_regions: Option<Vec<Value>>,
    prompt_drafting: bool,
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
    upscale: bool,
    denoise_opt: Option<f64>,
    output_format_opt: Option<String>,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {:?} declares a single-image output schema and cannot return num_images={num_images}",
            entrypoint
        )));
    }

    let (prompt_text, prompt_refs) = parse_prompt_references(prompt_input)?;
    let mut references = match direct_references {
        Some(raw) if !raw.is_empty() => parse_direct_references(raw)?,
        _ => prompt_refs,
    };
    apply_boxes_map(boxes, &mut references)?;
    let has_edit_target = !upscale && references.first().is_some_and(|r| r.is_edit);

    let regions = match raw_regions {
        Some(raw) => parse_flux3_regions(&raw).map_err(ModelError::InvalidInput)?,
        None => Vec::new(),
    };

    let denoise = match denoise_opt {
        Some(d) => {
            if !d.is_finite() || d <= 0.0 || d > 1.0 {
                return Err(ModelError::InvalidInput(format!(
                    "`denoise` ({d}) must be finite and in (0.0, 1.0]"
                )));
            }
            d
        }
        None => {
            if upscale {
                FLUX3_UPSCALE_DEFAULT_DENOISE
            } else {
                1.0
            }
        }
    };

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "FLUX.3 Klein supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let target_mp = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let (ar_w, ar_h) =
        resolve_flux3_klein_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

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
        let size_rule = SizeRule::new(FLUX3_PATCH_PX, FLUX3_MIN_SIDE, FLUX3_MAX_SIDE);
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
            if s < 1 || s > FLUX3_BASE_MAX_STEPS as i64 {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..={FLUX3_BASE_MAX_STEPS}"
                )));
            }
            s as usize
        }
        None => default_steps(&meta.variant_name, turbo),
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
        None => default_guidance(&meta.variant_name, turbo),
    };

    let seed = seed_opt.unwrap_or(42);
    let aspect_ratio_str = aspect_ratio.map(|a| a.as_str().to_owned());

    Ok(NormalizedFlux3Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        negative_prompt: negative_prompt.unwrap_or_default(),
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
        upscale,
        denoise,
        prompt_drafting,
        has_edit_target,
        references,
        init_image,
        regions,
        output_format,
        adjustments,
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let per_ref = u64::from(width.div_ceil(FLUX3_PATCH_PX))
        .saturating_mul(u64::from(height.div_ceil(FLUX3_PATCH_PX)));
    per_ref.saturating_mul(u64::from(ref_count)).min(u64::from(u32::MAX)) as u32
}

fn flux3_conditioning_ref_count(req: &NormalizedFlux3Request) -> u32 {
    let extra_upscale =
        usize::from(req.upscale && req.references.is_empty() && req.init_image.is_some());
    (req.references.len() + extra_upscale) as u32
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

fn build_prepared_invocation(
    req: NormalizedFlux3Request,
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
    features.insert("prompt_drafting".into(), Value::from(req.prompt_drafting));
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
    if req.upscale {
        features.insert("upscale".into(), Value::from(true));
        features.insert("denoise".into(), Value::from(req.denoise));
    }
    if req.has_edit_target {
        features.insert("edit_preserve".into(), Value::from(true));
    }

    let geometry = DenoiseGeometry::image(req.width, req.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_reference_tokens(
            req.width,
            req.height,
            flux3_conditioning_ref_count(&req),
        ));
    let effective_prompt = req.effective_prompt();
    let text_pre_encode = Some(flux3_klein_text_encode_request(&effective_prompt, None));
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
    inputs: Flux3GenerateInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let Flux3GenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        boxes,
        steps,
        regions,
        prompt_drafting,
        guidance,
        negative_prompt,
    } = catalog.into_fields();
    finalize_normalized_request(
        "generate",
        prompt,
        references,
        init_image,
        boxes,
        regions,
        prompt_drafting,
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
        upscale,
        denoise,
        output_format,
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: Flux3GenerateTurboInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let Flux3GenerateTurboInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        guidance,
        negative_prompt,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        boxes,
        steps,
        regions,
        prompt_drafting,
    } = catalog.into_fields();
    finalize_normalized_request(
        "generate_turbo",
        prompt,
        references,
        init_image,
        boxes,
        regions,
        prompt_drafting,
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
        upscale,
        denoise,
        output_format,
        meta,
    )
}

fn consume_image_inputs(
    inputs: Flux3ImageInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let Flux3ImageInputsFields {
        catalog,
        width,
        height,
        num_images,
        steps,
        guidance,
        negative_prompt,
        references,
        init_image,
        denoise,
        upscale,
        output_format,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        boxes,
        regions,
        prompt_drafting,
    } = catalog.into_fields();
    finalize_normalized_request(
        "image",
        instructions,
        references,
        init_image,
        boxes,
        regions,
        prompt_drafting,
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
        upscale,
        denoise,
        output_format,
        meta,
    )
}

fn consume_upscale_inputs(
    inputs: Flux3UpscaleInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let Flux3UpscaleInputsFields {
        catalog,
        prompt,
        aspect_ratio,
        width,
        height,
        num_images,
        steps,
        guidance,
        negative_prompt,
        turbo,
        upscale,
        output_format,
    } = inputs.into_fields();
    let UpscaleInputFields {
        image,
        megapixels,
        denoise,
        seed,
    } = catalog.into_fields();
    finalize_normalized_request(
        "upscale",
        prompt.unwrap_or_default(),
        None,
        Some(image),
        BTreeMap::new(),
        None,
        true,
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
        upscale,
        Some(denoise),
        output_format,
        meta,
    )
}

// ============================================================================
// Warm ModelSession (Resident DiT + SlotPool + GraphCache + Shared Flux2Vae)
// ============================================================================

/// Cache key for persistent 4D RoPE tables reused across warm `Flux3KleinSession` invocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flux3RopeCacheKey {
    pub rows: u32,
    pub cols: u32,
    pub txt_tokens: usize,
    pub ref_grids: Vec<(u32, u32)>,
}

/// Resident warm GPU/CPU session for FLUX.3 Klein.
///
/// Field declaration order is safety-critical: GPU buffers (`slots`, `rope_cache`,
/// `rope_uncond_cache`, `step_graph`, `transformer`, `shared_vae`) drop BEFORE `engine`.
pub struct Flux3KleinSession {
    pub transformer: Flux3Transformer2DModel,
    pub step_graph: StepGraph,
    pub graph_cache: GraphCache<()>,
    pub slots: SlotPool,
    pub rope_cache: Option<(Flux3RopeCacheKey, RopeTable)>,
    pub rope_uncond_cache: Option<(Flux3RopeCacheKey, RopeTable)>,
    pub shared_vae: Option<(Arc<Flux2Vae>, Option<Arc<Engine>>)>,
    pub loras: Arc<LoraSet>,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub use_graphs: bool,
    pub engine: Arc<Engine>,
}

impl Flux3KleinSession {
    pub fn new(
        engine: Arc<Engine>,
        transformer: Flux3Transformer2DModel,
        use_graphs: bool,
    ) -> Self {
        let cuda_graphs = use_graphs && engine.is_cuda();
        Self {
            transformer,
            step_graph: StepGraph::new(cuda_graphs),
            graph_cache: GraphCache::new(16),
            slots: SlotPool::new(),
            rope_cache: None,
            rope_uncond_cache: None,
            shared_vae: None,
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            use_graphs,
            engine,
        }
    }

    /// Reuse cached 4D interleaved RoPE table if geometry matches, or build and cache a fresh one
    /// so warm invocations preserve exact GPU VAs (0-recapture Step-0 warm CUDA Graph replay!).
    fn get_or_build_rope(
        slot: &mut Option<(Flux3RopeCacheKey, RopeTable)>,
        step_ctx: &StepCtx,
        cfg: &Flux3KleinConfig,
        rows: u32,
        cols: u32,
        txt_tokens: usize,
        ref_grids: &[(u32, u32)],
    ) -> Result<RopeTable> {
        let key = Flux3RopeCacheKey {
            rows,
            cols,
            txt_tokens,
            ref_grids: ref_grids.to_vec(),
        };
        if let Some((cached_key, cached_rope)) = slot.as_ref()
            && cached_key == &key
        {
            return Ok(cached_rope.clone());
        }
        let positions = joint_position_ids(rows, cols, txt_tokens, ref_grids);
        let rope = RopeTable::from_nd_axes(
            step_ctx,
            &positions,
            &cfg.axes_dims_rope,
            cfg.rope_theta,
            RopeLayout::Interleaved,
        )?;
        *slot = Some((key, rope.clone()));
        Ok(rope)
    }

    pub fn with_vae(mut self, vae: Arc<Flux2Vae>, vae_engine: Option<Arc<Engine>>) -> Self {
        self.shared_vae = Some((vae, vae_engine));
        self
    }

    /// Attach or refresh the shared [`Flux2Vae`] from `weights` (preferring host-pooled
    /// [`SharedFlux2VaeHandle`] for 0s reload across models, falling back to loading from the
    /// `"vae"` checkpoint).
    fn ensure_vae(&mut self, weights: &WeightSlots) -> Result<(Arc<Flux2Vae>, Option<Arc<Engine>>)> {
        if let Some(handle) = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            self.shared_vae = Some((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
            return Ok((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
        }
        if let Some((ref vae, ref vae_eng)) = self.shared_vae {
            return Ok((Arc::clone(vae), vae_eng.clone()));
        }
        let vae_ckpt = weights.checkpoint("vae").or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|ck| ck.header().component("vae").is_some())
        });
        let Some(ckpt) = vae_ckpt else {
            return Err(ModelError::Weights(
                "FLUX.3 Klein checkpoint is missing required `vae` component and no shared Flux2Vae resource was bound".into(),
            ));
        };
        let vae = Arc::new(Flux2Vae::from_checkpoint(
            Arc::clone(&self.engine),
            Arc::clone(ckpt),
        )?);
        self.shared_vae = Some((Arc::clone(&vae), None));
        Ok((vae, None))
    }
}

impl ModelSession for Flux3KleinSession {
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
        self.rope_uncond_cache = None;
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
// Flux3KleinPlugin (`ModelPlugin` on Strassen v1)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] implementation for `_/flux.3-klein`.
#[derive(Debug, Clone)]
pub struct Flux3KleinPlugin {
    noise_source: Flux3NoiseSource,
    alpha: f64,
    use_graphs: bool,
}

impl Default for Flux3KleinPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Flux3KleinPlugin {
    pub fn new() -> Self {
        Self {
            noise_source: Flux3NoiseSource::SplitMix64,
            alpha: FLUX3_ALPHA,
            use_graphs: true,
        }
    }

    /// Select initial latent noise PRNG (`SplitMix64` default for Cozy 0.28 / `54bf79feb5`
    /// saved-seed continuity, `TorchCpu` for upstream PyTorch parity).
    pub fn with_noise_source(mut self, source: Flux3NoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    /// Override the rational flow-matching shift `alpha` (defaults to `16.0`).
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Enable or disable per-block CUDA Graph capture/replay (defaults to `true`).
    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn sample_initial_noise_f32(&self, seed: u64, count: usize) -> Vec<f32> {
        let raw = match self.noise_source {
            Flux3NoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(count),
            Flux3NoiseSource::SplitMix64 => {
                Noise::splitmix64(seed ^ 0x464c_5558_3300_0001).randn_f32(count)
            }
        };
        // Exact upstream `klein.py`: `noise.to(torch.bfloat16).float()`
        raw.into_iter()
            .map(|v| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16))
            .collect()
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedFlux3Request,
    ) -> Result<ModelOutput> {
        // Ensure a Flux3KleinSession is active on `ctx` (warm host session or cold local fallback).
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        let (dit_cfg, dit_dominant_lane, vae, vae_engine, lora_epoch, instance_id, session_loras) = {
            let weights = ctx.weights().clone();
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Flux3KleinSession>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a Flux3KleinSession".into())
                })?;
            let (vae, vae_engine) = sess.ensure_vae(&weights)?;
            (
                sess.transformer.config.clone(),
                sess.transformer.manifest.dominant_lane(),
                vae,
                vae_engine,
                sess.lora_epoch,
                sess.instance_id,
                Arc::clone(&sess.loras),
            )
        };

        let expected_dim = dit_cfg.joint_attention_dim;
        let patch_px = vae.patch_px();

        // 1. Decode staged init_image & reference images and compute provenance digests.
        let mut init_decoded: Option<(u32, u32, Vec<u8>)> = None;
        let mut first_media_dims: Option<(u32, u32)> = None;
        if let Some(ref init_media) = req.init_image {
            let (w, h, rgb, _digest) = decode_staged_image_rgb(init_media)?;
            first_media_dims = Some((w, h));
            init_decoded = Some((w, h, rgb));
        }

        let mut decoded_refs: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
            if first_media_dims.is_none() {
                first_media_dims = Some((w, h));
            }
            decoded_refs.push((w, h, rgb));
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 {
                    "edit".to_owned()
                } else {
                    "reference".to_owned()
                },
            });
        }

        let (effective_w, effective_h) = resolve_flux3_klein_canvas_dimensions(
            req.width,
            req.height,
            req.explicit_dimensions,
            req.has_placed_references(),
            req.upscale || req.has_edit_target || req.init_image.is_some(),
            req.megapixels,
            first_media_dims,
        )
        .map_err(ModelError::InvalidInput)?;

        if effective_w == 0
            || effective_h == 0
            || !effective_w.is_multiple_of(patch_px)
            || !effective_h.is_multiple_of(patch_px)
        {
            return Err(ModelError::InvalidInput(format!(
                "FLUX.3 Klein canvas {effective_w}x{effective_h} must be non-zero multiples of {patch_px}"
            )));
        }

        let single_ref_crop_box = if req.references.len() == 1
            && req.init_image.is_none()
            && req.has_edit_target
            && !req.explicit_dimensions
            && !req.has_placed_references()
            && !req.upscale
            && req.megapixels.is_none()
            && let Some((ref_w, ref_h)) = first_media_dims
        {
            let ((fit_w, fit_h), (canvas_w, canvas_h)) =
                reference_canvas(ref_w.max(1), ref_h.max(1))?;
            if effective_w == canvas_w
                && effective_h == canvas_h
                && (fit_w != canvas_w || fit_h != canvas_h)
            {
                let left = (canvas_w - fit_w) / 2;
                let top = (canvas_h - fit_h) / 2;
                Some((left, top, fit_w, fit_h))
            } else {
                None
            }
        } else {
            None
        };

        let effective_prompt = req.effective_prompt();
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 2. Extract real Qwen3-VL-4B hidden states via `ctx.text_encoder()` (no silent fallback).
        let pos_out = ctx
            .text_encoder()
            .encode(&flux3_klein_text_encode_request(
                &effective_prompt,
                Some(expected_dim),
            ))?;
        let (pos_seq, pos_dim) = validate_text_embed_shape(&pos_out.shape, expected_dim, "prompt")?;
        let pos_bf16 = pos_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            let pos_f32 = pos_out.to_f32_vec();
            ctx.tap_f32("text.hidden", None, vec![pos_seq, pos_dim], &pos_f32);
        }

        let use_cfg = !dit_cfg.flow_map && req.guidance_scale > 1.0;
        let neg_pair = if use_cfg {
            let neg_out = ctx
                .text_encoder()
                .encode(&flux3_klein_text_encode_request(
                    &req.negative_prompt,
                    Some(expected_dim),
                ))?;
            let (neg_seq, _neg_dim) =
                validate_text_embed_shape(&neg_out.shape, expected_dim, "negative_prompt")?;
            Some((neg_seq, neg_out.to_bf16_bytes()))
        } else {
            None
        };

        // 3. Resolve attention policy for active quantized lane & arch.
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

        // Configure `ctx.step_ctx_mut()` policies, LoRAs, and cancel token IN-PLACE so warm
        // invocations preserve the exact same `ScratchArena` virtual address (0-recapture replay!).
        let cancel_tok = Arc::clone(ctx.cancellation());
        {
            let step_ctx = ctx.step_ctx_mut();
            step_ctx.replace_quant_policy(quant_policy);
            step_ctx.replace_attn_policy(attn_policy);
            step_ctx.set_loras(Arc::clone(&effective_loras));
            step_ctx.set_cancel(cancel_tok);
            step_ctx.begin_step();
        }

        // 4. Encode reference images & optional upscale/I2I start frame via shared `Flux2Vae`.
        let rows = effective_h / patch_px;
        let cols = effective_w / patch_px;
        let img_tokens = (rows as usize).checked_mul(cols as usize).ok_or_else(|| {
            ModelError::InvalidInput(format!("image token count overflow for {rows}x{cols}"))
        })?;

        let vae_ctx_owned = vae_engine
            .as_ref()
            .map(|e| StepCtx::with_engine(Arc::clone(e), 64 * 1024 * 1024))
            .transpose()?;

        let mut upscale_canvas_rgb: Option<Vec<u8>> = None;
        if req.upscale
            && decoded_refs.is_empty()
            && let Some((sw, sh, ref rgb)) = init_decoded
        {
            let canvas = if sw != effective_w || sh != effective_h {
                resize_cover_crop_rgb8(
                    rgb,
                    sw as usize,
                    sh as usize,
                    effective_w as usize,
                    effective_h as usize,
                    RoundingMode::HalfAwayFromZero,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
            } else {
                rgb.clone()
            };
            upscale_canvas_rgb = Some(canvas);
        }

        let mut ref_tokens_bf16 = Vec::new();
        let mut ref_grids: Vec<(u32, u32)> = Vec::new();
        let mut total_ref_tokens = 0usize;
        {
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
            vae_ctx.begin_step();
            let total_cond_refs = decoded_refs.len() + usize::from(upscale_canvas_rgb.is_some());
            for (w, h, rgb) in &decoded_refs {
                let (prep_rgb, pw, ph) = if patch_px == FLUX3_PATCH_PX {
                    if total_cond_refs <= 1 {
                        let prep = prepare_single_reference_rgb(rgb, *w, *h)?;
                        (prep.rgb8, prep.width, prep.height)
                    } else {
                        prepare_multi_reference_rgb(rgb, *w, *h)?
                    }
                } else {
                    (rgb.clone(), *w, *h)
                };
                let (toks, r, c) = vae.encode_rgb8_to_tokens(vae_ctx, &prep_rgb, pw, ph)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((r, c));
                total_ref_tokens = total_ref_tokens
                    .checked_add((r as usize) * (c as usize))
                    .ok_or_else(|| ModelError::Execution("reference token overflow".into()))?;
            }
            if let Some(ref canvas_rgb) = upscale_canvas_rgb {
                let (toks, r, c) =
                    vae.encode_rgb8_to_tokens(vae_ctx, canvas_rgb, effective_w, effective_h)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((r, c));
                total_ref_tokens = total_ref_tokens
                    .checked_add((r as usize) * (c as usize))
                    .ok_or_else(|| ModelError::Execution("reference token overflow".into()))?;
            }
        }

        // Encode optional start frame when `denoise < 1.0`.
        let start_latent_f32 = if req.denoise < 1.0
            && let Some((sw, sh, ref rgb)) = init_decoded
        {
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
            vae_ctx.begin_step();
            let canvas = if let Some(ref up_rgb) = upscale_canvas_rgb {
                up_rgb.clone()
            } else if sw != effective_w || sh != effective_h {
                resize_cover_crop_rgb8(
                    rgb,
                    sw as usize,
                    sh as usize,
                    effective_w as usize,
                    effective_h as usize,
                    RoundingMode::HalfAwayFromZero,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
            } else {
                rgb.clone()
            };
            let (start_bf16, _, _) =
                vae.encode_rgb8_to_tokens(vae_ctx, &canvas, effective_w, effective_h)?;
            Some(bf16_bytes_to_f32(&start_bf16))
        } else {
            None
        };

        // 5. Build immutable `TimestepSchedule` via `FlowMatchShift::rational(self.alpha)`.
        let base_schedule = FlowMatchShift::rational(self.alpha).schedule(req.steps.max(1));
        let schedule = if start_latent_f32.is_some() {
            let truncated = truncate_schedule_for_denoise(base_schedule.sigmas(), req.denoise)?;
            TimestepSchedule::from_sigmas(truncated)?
        } else {
            base_schedule
        };
        let active_steps = schedule.steps();
        engine.set_planned_denoise_steps(Some(active_steps));

        // 6. Reuse or build cached 4D interleaved RoPE tables on the warm session so warm runs
        //    with matching geometry keep the exact same GPU VAs (0-recapture Step-0 replay!).
        let uncond_txt_tokens = neg_pair.as_ref().map(|(s, _)| *s);
        let (rope_joint, rope_joint_uncond, mut warm_slots, graph_cache) = {
            let (step_ctx, sess_opt) = ctx.step_ctx_and_session_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Flux3KleinSession>())
                .expect("Flux3KleinSession attached");
            let r_joint = Flux3KleinSession::get_or_build_rope(
                &mut sess.rope_cache,
                step_ctx,
                &dit_cfg,
                rows,
                cols,
                pos_seq,
                &ref_grids,
            )?;
            let r_uncond = match uncond_txt_tokens {
                Some(u_txt) if u_txt == pos_seq => Some(r_joint.clone()),
                Some(u_txt) => Some(Flux3KleinSession::get_or_build_rope(
                    &mut sess.rope_uncond_cache,
                    step_ctx,
                    &dit_cfg,
                    rows,
                    cols,
                    u_txt,
                    &ref_grids,
                )?),
                None => None,
            };
            (
                r_joint,
                r_uncond,
                std::mem::take(&mut sess.slots),
                sess.graph_cache.clone(),
            )
        };

        let tile_config = VaeTileConfig::for_vram(engine.vram_budget_bytes());
        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let use_condition_cache = !dit_cfg.flow_map;
        let num_images = req.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let mut final_out_dims = (effective_w, effective_h);

        let mut layout = Flux3StepLayout::prepare(
            ctx.step_ctx(),
            &mut warm_slots,
            &dit_cfg,
            img_tokens,
            total_ref_tokens,
            ref_grids.len(),
            pos_seq,
            uncond_txt_tokens,
            rope_joint,
            rope_joint_uncond,
            lora_epoch,
            attn_policy_hash,
            instance_id,
        )?;

        // Upload invariant conditioning tensors once across the batch.
        if let Some(mut txt_slot) = warm_slots.get(SLOT_TEXT_EMBEDS).cloned() {
            ctx.step_ctx().upload_bf16_into(&mut txt_slot, &pos_bf16)?;
        }
        if let Some((_, ref neg_bf16)) = neg_pair
            && let Some(mut neg_slot) = warm_slots.get(SLOT_TEXT_EMBEDS_UNCOND).cloned()
        {
            ctx.step_ctx().upload_bf16_into(&mut neg_slot, neg_bf16)?;
        }
        if total_ref_tokens > 0
            && let Some(mut ref_slot) = warm_slots.get(SLOT_REF_LATENTS).cloned()
        {
            ctx.step_ctx()
                .upload_bf16_into(&mut ref_slot, &ref_tokens_bf16)?;
        }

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
                let noise_f32 =
                    self.sample_initial_noise_f32(img_seed, img_tokens * dit_cfg.in_channels);
                let init_f32 = if let Some(ref start_f32) = start_latent_f32 {
                    let mut blended = vec![0.0_f32; noise_f32.len()];
                    img2img_init(start_f32, &noise_f32, schedule.sigmas()[0], &mut blended)?;
                    blended
                } else {
                    noise_f32
                };
                upload_latent_f32(ctx.step_ctx(), denoiser.slots(), &init_f32)?;
                layout.cond_cached = false;

                ctx.set_stage("denoising");
                let _plan_guard = engine.denoise_plan_guard();
                let flow_map = dit_cfg.flow_map;
                let guidance = req.guidance_scale;
                let loras_for_resume = Arc::clone(&effective_loras);
                let use_graphs = self.use_graphs;
                let last_step_completed = Cell::new(0usize);

                let key_layout_ref = &layout;
                let key_fn = {
                    let img_tokens = key_layout_ref.img_tokens;
                    let txt_tokens = key_layout_ref.txt_tokens;
                    let ref_tokens = key_layout_ref.ref_tokens;
                    let ref_count = key_layout_ref.ref_count;
                    let with_cfg = key_layout_ref.with_cfg;
                    move |step: &DenoiseStep| {
                        let tag = if flow_map {
                            "flow_map"
                        } else if with_cfg {
                            "base_cfg"
                        } else {
                            "base"
                        };
                        let mut segs = vec![
                            strassen::graph_cache::RefSegmentMeta {
                                role_tag: 1,
                                token_len: img_tokens,
                                start_offset: 0,
                            },
                            strassen::graph_cache::RefSegmentMeta {
                                role_tag: 2,
                                token_len: txt_tokens,
                                start_offset: img_tokens,
                            },
                        ];
                        if ref_tokens > 0 {
                            segs.push(strassen::graph_cache::RefSegmentMeta {
                                role_tag: 3u32.wrapping_add(ref_count as u32),
                                token_len: ref_tokens,
                                start_offset: img_tokens + txt_tokens,
                            });
                        }
                        let regime =
                            strassen::graph_cache::ExecutionRegime::new(tag).with_segments(segs);
                        strassen::graph_cache::GraphKey::builder(0, 0)
                            .model_instance_id(instance_id)
                            .regime(&regime)
                            .lora_epoch(lora_epoch)
                            .scratch_gen(step.slot_pool_epoch)
                            .attention_policy_hash(attn_policy_hash)
                            .build()
                    }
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
                            .and_then(|s| s.as_any_mut().downcast_mut::<Flux3KleinSession>())
                        {
                            sess.transformer.suspend_vmm_plans();
                        }
                        Ok(eng.reclaim_own_vmm_weights() as u64)
                    },
                    |c| {
                        let allow_plan_activate = !use_graphs || last_step_completed.get() >= 1;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<Flux3KleinSession>())
                        {
                            sess.transformer
                                .resume_vmm_plans(&loras_for_resume, allow_plan_activate)?;
                        }
                        Ok(())
                    },
                    |c, slots, step| {
                        let capture_v0 = step.step_index == 0 && c.tap_enabled();
                        let vel_opt = {
                            let (step_ctx, sess_opt) = c.step_ctx_and_session_mut();
                            let sess = sess_opt
                                .and_then(|s| s.as_any_mut().downcast_mut::<Flux3KleinSession>())
                                .ok_or_else(|| {
                                    ModelError::Execution(
                                        "Flux3KleinSession missing during denoise step".into(),
                                    )
                                })?;
                            if use_cfg {
                                sess.transformer.denoise_step_cfg(
                                    step_ctx,
                                    slots,
                                    &mut layout,
                                    Some(&mut sess.step_graph),
                                    step.sigma_now as f32,
                                    step.sigma_next as f32,
                                    guidance,
                                    use_condition_cache,
                                    step.step_index,
                                    step.total_steps,
                                    capture_v0,
                                )?
                            } else {
                                sess.transformer.denoise_step(
                                    step_ctx,
                                    slots,
                                    &mut layout,
                                    Some(&mut sess.step_graph),
                                    step.sigma_now as f32,
                                    step.sigma_next as f32,
                                    use_condition_cache,
                                    step.step_index,
                                    step.total_steps,
                                    capture_v0,
                                )?
                            }
                        };
                        if let Some(v0) = vel_opt {
                            c.tap_f32(
                                "v.step0",
                                Some(0),
                                vec![img_tokens, dit_cfg.out_channels],
                                &v0,
                            );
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

                if ctx.tap_enabled()
                    && let Some(lat_t) = denoiser.slots().get(SLOT_LATENT_F32)
                {
                    let tap = TapSample::from_tensor("latent.final", None, ctx.step_ctx(), lat_t)?;
                    ctx.tap("latent.final", tap);
                }

                // 7. Decode final latent with `Flux2Vae`, apply single-ref crop, encode PNG/WebP.
                let lat_out_bf16 = read_latent_as_bf16(ctx.step_ctx(), denoiser.slots())?;
                if !vae.has_decoder() {
                    return Err(ModelError::Weights(
                        "Flux2Vae decoder is not loaded; cannot decode latent image".into(),
                    ));
                }
                let decoded = {
                    let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
                    vae_ctx.begin_step();
                    vae.decode_tokens_to_rgba8(vae_ctx, &lat_out_bf16, rows, cols, tile_config)?
                };
                let (rgba, out_w, out_h) = if let Some((left, top, crop_w, crop_h)) =
                    single_ref_crop_box
                    && crop_w > 0
                    && crop_h > 0
                    && left.saturating_add(crop_w) <= decoded.width
                    && top.saturating_add(crop_h) <= decoded.height
                {
                    (
                        crop_rgba8(&decoded.rgba8, decoded.width, left, top, crop_w, crop_h),
                        crop_w,
                        crop_h,
                    )
                } else {
                    (decoded.rgba8, decoded.width, decoded.height)
                };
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
                    Some(effective_prompt.clone()),
                )?;
                artifacts.push(artifact);
            }
            Ok(())
        })();

        // Always return fixed-VA `SlotPool` to the warm session so warm runs reuse VAs on Step 0.
        let reclaimed_slots = denoiser.into_slots();
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<Flux3KleinSession>())
        {
            sess.slots = reclaimed_slots;
        }
        batch_result?;

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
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

impl ModelPlugin for Flux3KleinPlugin {
    type Inputs = Flux3GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &FLUX3_KLEIN_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(Flux3GenerateInputs::FIELDS),
            "generate_turbo" => Some(Flux3GenerateTurboInputs::FIELDS),
            "image" => Some(Flux3ImageInputs::FIELDS),
            "upscale" => Some(Flux3UpscaleInputs::FIELDS),
            _ => None,
        }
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
                let dit_cfg = Flux3KleinConfig::from_component(dit_comp)?;
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(ckpt),
                    "transformer",
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                Flux3Transformer2DModel::load(dit_cfg, &loader)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ckpt;
                return Err(ModelError::Execution(
                    "FLUX.3 Klein live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<Flux3KleinConfig>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Flux3KleinConfig::distilled);
            Flux3Transformer2DModel::load(cfg, loader)?
        } else {
            return Err(ModelError::Weights(
                "FLUX.3 Klein requires `transformer` checkpoint or WeightLoader slot".into(),
            ));
        };

        let mut session = Flux3KleinSession::new(engine, transformer, self.use_graphs);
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
        if let Some(obj) = normalized_payload.as_object()
            && obj.contains_key("keep_unchanged")
        {
            return Err(ModelError::Schema(SchemaError::RetiredField {
                entrypoint: match entrypoint {
                    "" | "generate" => "generate",
                    "generate_turbo" => "generate_turbo",
                    "image" => "image",
                    "upscale" => "upscale",
                    _ => "generate",
                },
                field: "keep_unchanged".to_owned(),
                reason: RETIRED_KEEP_UNCHANGED_REASON.to_owned(),
            }));
        }

        let req = match entrypoint {
            "" | "generate" => {
                let parsed = Flux3GenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(parsed, meta)?
            }
            "generate_turbo" => {
                let parsed = Flux3GenerateTurboInputs::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(parsed, meta)?
            }
            "image" => {
                let parsed = Flux3ImageInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(parsed, meta)?
            }
            "upscale" => {
                let parsed = Flux3UpscaleInputs::from_wire_value(normalized_payload)?;
                consume_upscale_inputs(parsed, meta)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, generate_turbo, image, upscale)",
                    FLUX3_KLEIN_SPEC.id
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
            .downcast_mut::<NormalizedFlux3Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "FLUX.3 Klein received mismatched prepared request type".into(),
                )
            })?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut init) = req.init_image {
            init.resolve("init_image", MediaKind::Image, staged)?;
        }
        let first_media_dims = req
            .init_image
            .as_ref()
            .and_then(probe_staged_image_dims)
            .or_else(|| {
                req.references
                    .first()
                    .and_then(|r| probe_staged_image_dims(&r.media))
            });
        if let Ok((eff_w, eff_h)) = resolve_flux3_klein_canvas_dimensions(
            req.width,
            req.height,
            req.explicit_dimensions,
            req.has_placed_references(),
            req.upscale || req.has_edit_target || req.init_image.is_some(),
            req.megapixels,
            first_media_dims,
        ) {
            prepared.geometry = Some(
                DenoiseGeometry::image(eff_w, eff_h)
                    .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
                    .with_reference_tokens(estimate_reference_tokens(
                        eff_w,
                        eff_h,
                        flux3_conditioning_ref_count(req),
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
            .downcast::<NormalizedFlux3Request>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "FLUX.3 Klein received mismatched prepared request type".into(),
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
        if let Some(ref mut init) = req.init_image {
            init.resolve("init_image", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn validate_text_embed_shape(
    shape: &[usize],
    expected_dim: usize,
    label: &str,
) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "FLUX.3 Klein {label} hidden states shape {shape:?} != expected [S>0, {expected_dim}]"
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

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &pair in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(pair);
        out.push(f32::from_bits(u32::from(bits) << 16));
    }
    out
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
mod warm_va_safety_tests {
    use super::*;

    #[test]
    fn flux3_rope_cache_reuses_va_and_fresh_rope_changes_graph_key() {
        let cfg = Flux3KleinConfig {
            dim: 32,
            num_heads: 4,
            head_dim: 8,
            mlp_ratio: 2.0,
            in_channels: 16,
            cond_in_channels: 16,
            out_channels: 16,
            joint_attention_dim: 24,
            timestep_channels: 16,
            num_mode_blocks: 2,
            num_single_blocks: 2,
            eps: 1e-6,
            rope_theta: 10_000.0,
            axes_dims_rope: [2, 2, 2, 2],
            flow_map: false,
        };
        let ctx = StepCtx::new(4 * 1024 * 1024);
        let mut slots = SlotPool::new();
        let mut rope_cache = None;

        // Warm Run 1 & Warm Run 2 with identical geometry reuse the EXACT same RopeTable VA
        // and produce bit-identical GraphKey fingerprints (0-recapture warm replay!).
        let rope_1 = Flux3KleinSession::get_or_build_rope(&mut rope_cache, &ctx, &cfg, 2, 2, 4, &[])
            .unwrap();
        let rope_2 = Flux3KleinSession::get_or_build_rope(&mut rope_cache, &ctx, &cfg, 2, 2, 4, &[])
            .unwrap();
        assert_eq!(
            rope_1.cos().storage_va_fingerprint(),
            rope_2.cos().storage_va_fingerprint()
        );
        assert_eq!(
            rope_1.sin().storage_va_fingerprint(),
            rope_2.sin().storage_va_fingerprint()
        );

        let layout_1 = Flux3StepLayout::prepare(
            &ctx,
            &mut slots,
            &cfg,
            4,
            0,
            0,
            4,
            None,
            rope_1,
            None,
            0,
            11,
            1,
        )
        .unwrap();
        let fp_1 = layout_1.build_graph_key(&slots, false, true, false).fingerprint();

        let layout_2 = Flux3StepLayout::prepare(
            &ctx,
            &mut slots,
            &cfg,
            4,
            0,
            0,
            4,
            None,
            rope_2,
            None,
            0,
            11,
            1,
        )
        .unwrap();
        let fp_2 = layout_2.build_graph_key(&slots, false, true, false).fingerprint();
        assert_eq!(fp_1, fp_2, "reused cached RopeTable + SlotPool must preserve GraphKey");

        // Freshly allocated RopeTable with identical geometry MUST produce a distinct GraphKey
        // fingerprint so a stale StepGraph can NEVER replay freed RopeTable GPU memory!
        let positions = joint_position_ids(2, 2, 4, &[]);
        let rope_fresh = RopeTable::from_nd_axes(
            &ctx,
            &positions,
            &cfg.axes_dims_rope,
            cfg.rope_theta,
            RopeLayout::Interleaved,
        )
        .unwrap();
        let layout_fresh = Flux3StepLayout::prepare(
            &ctx,
            &mut slots,
            &cfg,
            4,
            0,
            0,
            4,
            None,
            rope_fresh,
            None,
            0,
            11,
            1,
        )
        .unwrap();
        let fp_fresh = layout_fresh
            .build_graph_key(&slots, false, true, false)
            .fingerprint();
        assert_ne!(
            fp_1, fp_fresh,
            "freshly allocated RopeTable must change GraphKey fingerprint to prevent Xid 31 replay"
        );
    }

    #[test]
    fn flux3_upscale_plans_conditioning_tokens_prunes_stale_slots_and_keeps_54bf79feb5_rng() {
        use cozy_plugin_spec::ResolvedStagedMedia;

        let plugin = Flux3KleinPlugin::new();
        let want: Vec<f32> = strassen::noise::legacy_deterministic_normal_f32(
            42 ^ 0x464c_5558_3300_0001,
            32,
        )
        .into_iter()
        .map(|v| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16))
        .collect();
        assert_eq!(plugin.sample_initial_noise_f32(42, 32), want);

        let mut prep = plugin
            .prepare("upscale", json!({"image": {"file": "up0"}, "megapixels": 2}), &PrepareMeta::default())
            .expect("upscale prepare");
        let g0 = prep.geometry.as_ref().unwrap();
        assert_eq!(g0.reference_tokens, (g0.width / FLUX3_PATCH_PX) * (g0.height / FLUX3_PATCH_PX));

        let mut staged = StagedInputs::new();
        let mut media = ResolvedStagedMedia::from_path("up0", MediaKind::Image, std::path::PathBuf::from("/tmp/fake.png"));
        (media.width, media.height) = (Some(1024), Some(512));
        staged.insert(media);
        ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
        let g1 = prep.geometry.as_ref().unwrap();
        assert!(g1.width > g1.height);
        assert_eq!(g1.reference_tokens, (g1.width / FLUX3_PATCH_PX) * (g1.height / FLUX3_PATCH_PX));

        let cfg = Flux3KleinConfig {
            dim: 32, num_heads: 4, head_dim: 8, mlp_ratio: 2.0, in_channels: 16,
            cond_in_channels: 16, out_channels: 16, joint_attention_dim: 24, timestep_channels: 16,
            num_mode_blocks: 1, num_single_blocks: 1, eps: 1e-6, rope_theta: 10_000.0,
            axes_dims_rope: [2, 2, 2, 2], flow_map: false,
        };
        let (ctx, mut slots, mut rc) = (StepCtx::new(4 * 1024 * 1024), SlotPool::new(), None);
        let r_e = Flux3KleinSession::get_or_build_rope(&mut rc, &ctx, &cfg, 2, 2, 4, &[(2, 2)]).unwrap();
        let r_u = Flux3KleinSession::get_or_build_rope(&mut rc, &ctx, &cfg, 2, 2, 6, &[(2, 2)]).unwrap();
        Flux3StepLayout::prepare(&ctx, &mut slots, &cfg, 4, 4, 1, 4, Some(6), r_e, Some(r_u), 0, 11, 1).unwrap();
        for s in ["ref_latents", "ref_hidden", "pred_uncond", "joint_hidden_uncond"] {
            assert!(slots.get(s).is_some());
        }
        let r_t = Flux3KleinSession::get_or_build_rope(&mut rc, &ctx, &cfg, 2, 2, 4, &[]).unwrap();
        Flux3StepLayout::prepare(&ctx, &mut slots, &cfg, 4, 0, 0, 4, None, r_t.clone(), None, 0, 11, 1).unwrap();
        for s in ["ref_latents", "ref_hidden", "pred_uncond", "text_embeds_uncond", "txt_hidden_uncond", "joint_hidden_uncond"] {
            assert!(slots.get(s).is_none(), "stale slot `{s}` must be pruned");
        }
        let epoch_before = slots.epoch();
        Flux3StepLayout::prepare(&ctx, &mut slots, &cfg, 4, 0, 0, 4, None, r_t, None, 0, 11, 1).unwrap();
        assert_eq!(slots.epoch(), epoch_before);
    }
}
