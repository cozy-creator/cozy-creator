//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **`Hunyuan-Image-3`**
//! (`_/hunyuan-image-3`, `cr-407` Wave 2B).
//!
//! Single-source-of-truth schema flattened directly from
//! [`cozy_model_catalog::models::hunyuan_image_3`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unused_variables)]`, and `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every
//! advertised field is guaranteed to be consumed.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::hunyuan_image_3::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as HUNYUAN_IMAGE_3_SPEC, ThinkInput, ThinkInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, SchemaError, StagedInputs, StagedMedia, TextArtifact,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, RefSegmentMeta};
use strassen::internal::tokenizer::Tokenizer;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::media::{ImageOutputFormat, encode_image_rgb};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result, RunCtx, WeightSlots,
};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

#[cfg(feature = "cuda")]
use crate::config::COMPONENT_NAME;
use crate::config::{
    HUNYUAN_MAX_NEW_TOKENS, HUNYUAN_MAX_PICTURES, HUNYUAN_THINK_TEMPERATURE, HUNYUAN_THINK_TOP_K,
    HUNYUAN_THINK_TOP_P, HunyuanImage3Config, ResolutionGroup, default_guidance, default_steps,
    resolve_hunyuan_image_3_size,
};
use crate::pipeline::{
    HUNYUAN_HIRES_DISTIL_STEPS, HUNYUAN_HIRES_INSTRUCT_STEPS, HUNYUAN_HIRES_THRESHOLD_MP,
    HUNYUAN_MAX_MEGAPIXELS, HUNYUAN_MIN_MEGAPIXELS, HunyuanGenerateOptions, HunyuanImage3Pipeline,
    HunyuanNoiseSource, HunyuanParityTaps, HunyuanPictureInput, extract_recaption,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const RETIRED_KEEP_UNCHANGED_REASON: &str = "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `hunyuan-image-3/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "HunyuanImage 3.0 Instruct, 50 steps with CFG 2.5: text to image, or an edit of up to three pictures.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct HunyuanGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    pub negative_prompt: Option<String>,
    #[cozy(alias = "max_tokens")]
    pub max_new_tokens: Option<u64>,
    pub output_format: Option<String>,
}

/// Wire input contract for `hunyuan-image-3/generate_turbo` (flattens catalog
/// [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "HunyuanImage 3.0 Instruct-Distil, 8 steps at guidance 2.5: text to image, or an edit of up to three pictures.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct HunyuanGenerateTurboInputs {
    #[cozy(flatten)]
    pub catalog: GenerateTurboInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub turbo: bool,
    pub negative_prompt: Option<String>,
    #[cozy(alias = "max_tokens")]
    pub max_new_tokens: Option<u64>,
    pub output_format: Option<String>,
}

/// Wire input contract for `hunyuan-image-3/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "HunyuanImage 3.0 on a canvas: Instruct-Distil (8 steps), or Instruct (50 steps).",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct HunyuanImageInputs {
    #[cozy(flatten)]
    pub catalog: ImageInput,
    #[cozy(default, max_length = 3, alias = "references", alias = "reference_images", alias = "images")]
    pub pictures: Vec<Value>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(alias = "max_tokens")]
    pub max_new_tokens: Option<u64>,
    pub output_format: Option<String>,
}

/// Wire input contract for `hunyuan-image-3/think` (flattens catalog [`ThinkInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "think",
    summary = "HunyuanImage 3.0 native think-then-recaption prompt enhancer.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct HunyuanThinkInputs {
    #[cozy(flatten)]
    pub catalog: ThinkInput,
    #[cozy(default, max_length = 3, alias = "references", alias = "reference_images")]
    pub pictures: Vec<Value>,
}

// ============================================================================
// Normalized Internal Request & Geometry / Edit-Aspect Resolution
// ============================================================================

#[derive(Debug, Clone)]
struct PreparedPicture {
    name: String,
    media: StagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct NormalizedHunyuanRequest {
    entrypoint: String,
    think_only: bool,
    prompt_text: String,
    negative_prompt: Option<String>,
    pictures: Vec<PreparedPicture>,
    has_edit_target: bool,
    /// Explicit target `(width, height)` when `aspect_ratio` or `width`/`height` was requested;
    /// `None` lets the model pick its own size unless `has_edit_target` locks to picture 0.
    target_size: Option<(usize, usize)>,
    /// Preview/telemetry canvas width & height (aligned to Pass-1/Pass-2 grid).
    planned_width: u32,
    planned_height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_size: bool,
    steps: usize,
    guidance_scale: f32,
    seed: u64,
    num_images: u32,
    turbo: bool,
    max_new_tokens: usize,
    thinking: bool,
    temperature: f32,
    top_p: f32,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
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

fn parse_direct_pictures(raw: Vec<Value>) -> Result<(Vec<PreparedPicture>, bool)> {
    if raw.len() > HUNYUAN_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut edit_idx: Option<usize> = None;
    for (i, item) in raw.into_iter().enumerate() {
        let field = format!("pictures[{i}]");
        let (name, is_edit, media) = match item {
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
                let name = obj
                    .remove("name")
                    .or_else(|| obj.remove("key"))
                    .and_then(|v| match v {
                        Value::String(s) => Some(s),
                        _ => None,
                    })
                    .unwrap_or_default();
                let media = if let Some(img_val) = obj.remove("image") {
                    StagedMedia::from_wire_value(&format!("{field}.image"), img_val)?
                } else {
                    StagedMedia::from_wire_value(&field, Value::Object(obj))?
                };
                (name, is_edit, media)
            }
            other => {
                let media = StagedMedia::from_wire_value(&field, other)?;
                (String::new(), false, media)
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
        out.push(PreparedPicture {
            name,
            media,
            is_edit,
        });
    }
    let has_edit = if let Some(idx) = edit_idx {
        if idx > 0 {
            let edited = out.remove(idx);
            out.insert(0, edited);
        }
        true
    } else {
        false
    };
    Ok((out, has_edit))
}

fn parse_prompt_pictures(prompt: PromptInput) -> Result<(String, Vec<PreparedPicture>, bool)> {
    if prompt.references.len() > HUNYUAN_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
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
        out.push(PreparedPicture {
            name: r.name,
            media: r.media,
            is_edit,
        });
    }
    let has_edit = if let Some(idx) = edit_idx {
        if idx > 0 {
            let edited = out.remove(idx);
            out.insert(0, edited);
        }
        true
    } else {
        false
    };
    Ok((prompt.text, out, has_edit))
}

/// Resolve the effective Hunyuan-Image-3 Pass-1 target size (`xs-261`, Owner decision 2026-12-17):
/// - Explicit `aspect_ratio` or `width`/`height` stands verbatim.
/// - `<edit:name>` (`has_edit_target == true`) without explicit dimensions locks `target_size` to
///   the edit image's nearest `ResolutionGroup` size.
/// - Plain reference-only and text-to-image leave `target_size = None` (native/neutral).
pub fn resolve_hunyuan_effective_target_size(
    explicit_target: Option<(usize, usize)>,
    has_edit_target: bool,
    first_pic_dims: Option<(u32, u32)>,
) -> Option<(usize, usize)> {
    if let Some(explicit) = explicit_target {
        return Some(explicit);
    }
    if has_edit_target
        && let Some((w, h)) = first_pic_dims
        && w > 0
        && h > 0
    {
        return Some(ResolutionGroup::hunyuan_1024().get_target_size(w as usize, h as usize));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn finalize_image_request(
    entrypoint: &str,
    prompt_input: PromptInput,
    direct_pictures: Vec<Value>,
    aspect_ratio: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    negative_prompt: Option<String>,
    seed_opt: Option<u64>,
    num_images: u32,
    turbo: bool,
    max_new_tokens_opt: Option<u64>,
    output_format_opt: Option<String>,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {:?} declares a single-image output schema and cannot return num_images={num_images}",
            entrypoint
        )));
    }

    let (prompt_text, prompt_pics, prompt_has_edit) = parse_prompt_pictures(prompt_input)?;
    let (pictures, has_edit_target) = if !direct_pictures.is_empty() {
        parse_direct_pictures(direct_pictures)?
    } else {
        (prompt_pics, prompt_has_edit)
    };

    let rg = ResolutionGroup::hunyuan_1024();
    let explicit_size = width_opt.is_some() || height_opt.is_some();
    if width_opt == Some(0) || height_opt == Some(0) {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let target_size = if let Some(ref ar) = aspect_ratio {
        let rw = (ar.width_part() * 1000.0).round().max(1.0) as usize;
        let rh = (ar.height_part() * 1000.0).round().max(1.0) as usize;
        Some(rg.get_target_size(rw, rh))
    } else if let (Some(w), Some(h)) = (width_opt, height_opt) {
        Some(rg.get_target_size(w as usize, h as usize))
    } else {
        None
    };

    let megapixels = match megapixels_opt {
        None => None,
        Some(raw) => {
            if !raw.is_finite() || raw <= 0.0 {
                return Err(ModelError::InvalidInput(
                    "`megapixels` must be finite and positive".into(),
                ));
            }
            Some(raw.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS))
        }
    };

    let (planned_width, planned_height) = if let (Some(w), Some(h)) = (width_opt, height_opt) {
        (w, h)
    } else {
        resolve_hunyuan_image_3_size(aspect_ratio_str.as_deref(), megapixels)
            .map_err(ModelError::InvalidInput)?
    };

    let effective_turbo = turbo
        || entrypoint == "generate_turbo"
        || meta.variant_name.to_ascii_lowercase().contains("distil");
    let steps = match steps_opt {
        Some(s) => {
            if !(1..=200).contains(&s) {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..=200"
                )));
            }
            s as usize
        }
        None => default_steps(effective_turbo),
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

    let max_new_tokens = max_new_tokens_opt
        .map(|n| (n as usize).clamp(1, 8192))
        .unwrap_or(HUNYUAN_MAX_NEW_TOKENS);

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "Hunyuan-Image-3 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let seed = seed_opt.unwrap_or(42);
    let negative_prompt = negative_prompt.filter(|s| !s.trim().is_empty());

    Ok(NormalizedHunyuanRequest {
        entrypoint: entrypoint.to_owned(),
        think_only: false,
        prompt_text,
        negative_prompt,
        pictures,
        has_edit_target,
        target_size,
        planned_width,
        planned_height,
        aspect_ratio: aspect_ratio_str,
        megapixels,
        explicit_size,
        steps,
        guidance_scale,
        seed,
        num_images: num_images.max(1),
        turbo: effective_turbo,
        max_new_tokens,
        thinking: true,
        temperature: HUNYUAN_THINK_TEMPERATURE,
        top_p: HUNYUAN_THINK_TOP_P,
        output_format,
        adjustments: Vec::new(),
    })
}

fn consume_generate_inputs(
    inputs: HunyuanGenerateInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let HunyuanGenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        negative_prompt,
        max_new_tokens,
        output_format,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        seed,
    } = catalog.into_fields();
    finalize_image_request(
        "generate",
        prompt,
        pictures,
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
        max_new_tokens,
        output_format,
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: HunyuanGenerateTurboInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let HunyuanGenerateTurboInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        negative_prompt,
        max_new_tokens,
        output_format,
    } = inputs.into_fields();
    let GenerateTurboInputFields {
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        seed,
    } = catalog.into_fields();
    finalize_image_request(
        "generate_turbo",
        prompt,
        pictures,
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
        max_new_tokens,
        output_format,
        meta,
    )
}

fn consume_image_inputs(
    inputs: HunyuanImageInputs,
    explicit_megapixels: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let HunyuanImageInputsFields {
        catalog,
        pictures,
        width,
        height,
        num_images,
        steps,
        guidance,
        negative_prompt,
        max_new_tokens,
        output_format,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
    } = catalog.into_fields();
    let effective_mp = if explicit_megapixels || (width.is_none() && height.is_none()) {
        Some(megapixels as f64)
    } else {
        None
    };
    finalize_image_request(
        "image",
        instructions,
        pictures,
        aspect_ratio,
        effective_mp,
        width,
        height,
        steps,
        guidance,
        negative_prompt,
        seed,
        num_images,
        turbo,
        max_new_tokens,
        output_format,
        meta,
    )
}

fn consume_think_inputs(inputs: HunyuanThinkInputs) -> Result<NormalizedHunyuanRequest> {
    let HunyuanThinkInputsFields { catalog, pictures } = inputs.into_fields();
    let ThinkInputFields {
        prompt,
        images,
        aspect_ratio,
        max_tokens,
        thinking,
        temperature,
        top_p,
        seed,
    } = catalog.into_fields();

    let (parsed_pics, has_edit_target) = if !pictures.is_empty() {
        parse_direct_pictures(pictures)?
    } else {
        let converted: Vec<PreparedPicture> = images
            .into_iter()
            .map(|media| PreparedPicture {
                name: String::new(),
                media,
                is_edit: false,
            })
            .collect();
        (converted, false)
    };

    let rg = ResolutionGroup::hunyuan_1024();
    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let target_size = aspect_ratio.as_ref().map(|ar| {
        let rw = (ar.width_part() * 1000.0).round().max(1.0) as usize;
        let rh = (ar.height_part() * 1000.0).round().max(1.0) as usize;
        rg.get_target_size(rw, rh)
    });
    let (planned_width, planned_height) = target_size
        .map(|(w, h)| (w as u32, h as u32))
        .unwrap_or((1024, 1024));

    let temp = match temperature {
        Some(t) => {
            if !t.is_finite() || t < 0.0 || t > 10.0 {
                return Err(ModelError::InvalidInput(format!(
                    "`temperature` ({t}) must be finite and in 0.0..=10.0"
                )));
            }
            t as f32
        }
        None => HUNYUAN_THINK_TEMPERATURE,
    };
    let nucleus = match top_p {
        Some(p) => {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(ModelError::InvalidInput(format!(
                    "`top_p` ({p}) must be finite and in (0.0, 1.0]"
                )));
            }
            p as f32
        }
        None => HUNYUAN_THINK_TOP_P,
    };

    Ok(NormalizedHunyuanRequest {
        entrypoint: "think".to_owned(),
        think_only: true,
        prompt_text: prompt,
        negative_prompt: None,
        pictures: parsed_pics,
        has_edit_target,
        target_size,
        planned_width,
        planned_height,
        aspect_ratio: aspect_ratio_str,
        megapixels: None,
        explicit_size: false,
        steps: default_steps(true),
        guidance_scale: default_guidance(),
        seed: seed.unwrap_or(42),
        num_images: 1,
        turbo: true,
        max_new_tokens: (max_tokens as usize).clamp(1, 8192),
        thinking,
        temperature: temp,
        top_p: nucleus,
        output_format: ImageFormat::Webp,
        adjustments: Vec::new(),
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let per_ref = u64::from(width.div_ceil(16)).saturating_mul(u64::from(height.div_ceil(16)));
    per_ref
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

fn build_prepared_invocation(
    req: NormalizedHunyuanRequest,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::new();
    features.insert("width".into(), Value::from(req.planned_width));
    features.insert("height".into(), Value::from(req.planned_height));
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
    features.insert("reference_count".into(), Value::from(req.pictures.len()));
    if let Some(mp) = req.megapixels {
        features.insert("megapixels".into(), Value::from(mp));
    }
    if let Some(ref neg) = req.negative_prompt {
        features.insert("negative_prompt".into(), Value::from(neg.as_str()));
    }
    if req.think_only {
        features.insert("thinking".into(), Value::from(req.thinking));
        features.insert("max_new_tokens".into(), Value::from(req.max_new_tokens));
        features.insert("temperature".into(), Value::from(req.temperature));
        features.insert("top_p".into(), Value::from(req.top_p));
    }

    let geometry = DenoiseGeometry::image(req.planned_width, req.planned_height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_reference_tokens(
            req.planned_width,
            req.planned_height,
            req.pictures.len() as u32,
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
        text_pre_encode: None,
        turbo,
        variant_override: None,
        lora_activations: BTreeMap::new(),
        session_key_tags: BTreeMap::new(),
    }
}

/// Build the structural [`GraphKey`] (`cr-416`) identifying a Hunyuan-Image-3 step geometry
/// (mode, latent grid, text/ref prefix length, active LoRA epoch, and attention policy).
#[allow(clippy::too_many_arguments)]
pub fn build_hunyuan_graph_key(
    instance_id: u64,
    use_meanflow: bool,
    cfg_distilled: bool,
    prefix_tokens: usize,
    gen_h: usize,
    gen_w: usize,
    ref_count: usize,
    lora_epoch: u64,
    attn_policy_hash: u64,
) -> GraphKey {
    let tag = if use_meanflow {
        "meanflow_distil"
    } else if cfg_distilled {
        "cfg_distilled"
    } else {
        "instruct_cfg2"
    };
    let gen_tokens = gen_h.saturating_mul(gen_w);
    let mut segs = vec![
        RefSegmentMeta {
            role_tag: 1,
            token_len: prefix_tokens,
            start_offset: 0,
        },
        RefSegmentMeta {
            role_tag: 2u32.wrapping_add(ref_count as u32),
            token_len: gen_tokens,
            start_offset: prefix_tokens,
        },
    ];
    if gen_h > 0 && gen_w > 0 {
        segs.push(RefSegmentMeta {
            role_tag: 0x4859_0000 | ((gen_h as u32) & 0xffff),
            token_len: gen_w,
            start_offset: 0,
        });
    }
    let regime = ExecutionRegime::new(tag).with_segments(segs);
    GraphKey::builder(0, 0)
        .model_instance_id(instance_id)
        .regime(&regime)
        .lora_epoch(lora_epoch)
        .attention_policy_hash(attn_policy_hash)
        .build()
}

// ============================================================================
// Warm ModelSession (Resident 83B MoE Pipeline + GraphCache)
// ============================================================================

/// Resident warm GPU/CPU session for `Hunyuan-Image-3`.
///
/// Field declaration order is safety-critical: `pipeline` (which owns `ExpertBank` and all
/// `PinnedModule` `varena` regions) drops BEFORE `engine`.
pub struct HunyuanImage3Session {
    pub pipeline: HunyuanImage3Pipeline,
    pub dit_lane: strassen::QuantLane,
    pub graph_cache: GraphCache<()>,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub engine: Arc<Engine>,
}

impl HunyuanImage3Session {
    pub fn new(
        engine: Arc<Engine>,
        pipeline: HunyuanImage3Pipeline,
        dit_lane: strassen::QuantLane,
    ) -> Self {
        Self {
            pipeline,
            dit_lane,
            graph_cache: GraphCache::new(16),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            engine,
        }
    }
}

impl ModelSession for HunyuanImage3Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let opt = (!loras.is_empty()).then_some(loras);
        self.pipeline.set_loras(opt);
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// HunyuanImage3Plugin (`ModelPlugin` on Strassen v1)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] implementation for `_/hunyuan-image-3`.
#[derive(Debug, Clone)]
pub struct HunyuanImage3Plugin {
    noise_source: HunyuanNoiseSource,
}

impl Default for HunyuanImage3Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl HunyuanImage3Plugin {
    pub fn new() -> Self {
        Self {
            noise_source: HunyuanNoiseSource::SplitMix64Legacy,
        }
    }

    /// Select initial latent noise PRNG (`SplitMix64Legacy` default vs `TorchCpu` parity mode).
    pub fn with_noise_source(mut self, source: HunyuanNoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedHunyuanRequest,
    ) -> Result<ModelOutput> {
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        let mut pictures = Vec::with_capacity(req.pictures.len());
        let mut bound_refs = Vec::with_capacity(req.pictures.len());
        for (idx, pic) in req.pictures.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&pic.media)?;
            pictures.push(HunyuanPictureInput {
                name: pic.name.clone(),
                width: w as usize,
                height: h as usize,
                rgb,
            });
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if pic.is_edit || (req.has_edit_target && idx == 0) {
                    "edit".to_owned()
                } else {
                    "reference".to_owned()
                },
            });
        }

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let (dit_lane, session_loras, use_meanflow, cfg_distilled, lora_epoch, instance_id) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<HunyuanImage3Session>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a HunyuanImage3Session".into())
                })?;
            (
                sess.dit_lane,
                sess.pipeline.loras().cloned(),
                sess.pipeline.config.use_meanflow,
                sess.pipeline.config.cfg_distilled,
                sess.lora_epoch,
                sess.instance_id,
            )
        };

        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let resolved_lane = quant_policy.resolve_lane("", dit_lane, engine.arch());
        let mut attn_policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            engine.arch(),
            resolved_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, engine.arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);
        let effective_loras = if !ctx.loras().is_empty() {
            Some(Arc::clone(ctx.loras()))
        } else {
            session_loras
        };

        let mut step_ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024 * 1024)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_cancel(Arc::clone(ctx.cancellation()));
        if let Some(ref loras) = effective_loras {
            step_ctx = step_ctx.with_loras(Arc::clone(loras));
        }

        let yield_gate = ctx.yield_gate().cloned();
        let noise_source = self.noise_source;

        if req.think_only {
            ctx.set_stage("thinking");
            let max_toks = req.max_new_tokens;
            let mut progress_steps = 0usize;
            let (cot, picked_size, peak_vram_bytes) = {
                let (_ctx_step, sess_opt, sink) = ctx.run_parts_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<HunyuanImage3Session>())
                    .ok_or_else(|| {
                        ModelError::Execution("RunCtx session is not a HunyuanImage3Session".into())
                    })?;
                sess.pipeline.set_yield_gate(yield_gate);
                sess.pipeline.set_noise_source(noise_source);

                let refs = sess
                    .pipeline
                    .encode_references(&step_ctx, &pictures, req.seed)?;
                step_ctx.begin_step();
                let pick_size = req.target_size.is_none() && !req.has_edit_target;
                let (cot, picked_size, _stats) = sess.pipeline.think_with_sampling(
                    &step_ctx,
                    &req.prompt_text,
                    &refs,
                    req.seed,
                    pick_size,
                    max_toks,
                    req.thinking,
                    req.temperature,
                    HUNYUAN_THINK_TOP_K,
                    req.top_p,
                    |tok_idx| {
                        progress_steps = tok_idx + 1;
                        if tok_idx.is_multiple_of(16) {
                            sink.on_progress(progress_steps, max_toks.max(progress_steps), None);
                        }
                    },
                )?;
                let mut peak = step_ctx.telemetry().scratch_high_water_bytes as u64;
                if let Some((used, _)) = engine.mem_info() {
                    peak = peak.max(used);
                }
                (cot, picked_size, peak)
            };

            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            if progress_steps > 0 {
                ctx.progress(progress_steps, max_toks.max(progress_steps));
            }
            let caption = extract_recaption(Some(&cot), &req.prompt_text);
            let text = match picked_size.and_then(|(w, h)| reduced_ratio_string(w, h)) {
                Some(ratio) => json!({ "recaption": caption, "aspect_ratio": ratio }).to_string(),
                None => caption,
            };
            let meta_mut = ctx.run_meta_mut();
            meta_mut.prompt = req.prompt_text;
            meta_mut.seed = req.seed;
            meta_mut.references = bound_refs;
            meta_mut.peak_vram_bytes = peak_vram_bytes;
            meta_mut.adjustments = req.adjustments;
            return Ok(ModelOutput::Text(TextArtifact {
                text,
                finish_reason: Some("stop".into()),
                prompt_tokens: None,
                completion_tokens: u32::try_from(progress_steps).ok(),
            }));
        }

        // Paint path (`generate`, `generate_turbo`, `image`).
        let first_pic_dims = pictures
            .first()
            .map(|p| (p.width as u32, p.height as u32));
        let effective_target_size = resolve_hunyuan_effective_target_size(
            req.target_size,
            req.has_edit_target,
            first_pic_dims,
        );
        // Owner decision (2026-12-18): default Hunyuan-Image-3 to 4.0 MP unless `megapixels` or
        // explicit pixel `width`/`height` was specified.
        let effective_megapixels = req
            .megapixels
            .or_else(|| (!req.explicit_size).then_some(DEFAULT_IMAGE_MEGAPIXELS));

        let extra_hires_steps =
            if effective_megapixels.is_some_and(|mp| mp > HUNYUAN_HIRES_THRESHOLD_MP) {
                if use_meanflow {
                    HUNYUAN_HIRES_DISTIL_STEPS
                } else {
                    HUNYUAN_HIRES_INSTRUCT_STEPS
                }
            } else {
                0
            };
        let planned_total_steps = req.steps.max(1) + extra_hires_steps;
        engine.set_planned_denoise_steps(Some(planned_total_steps));

        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let num_images = req.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut rewritten_prompt: Option<String> = None;
        let mut peak_vram_bytes = 0u64;
        let mut final_out_dims = (req.planned_width, req.planned_height);

        let key_h = (req.planned_height as usize) / 16;
        let key_w = (req.planned_width as usize) / 16;
        let _step_graph_key = build_hunyuan_graph_key(
            instance_id,
            use_meanflow,
            cfg_distilled,
            req.prompt_text.len(),
            key_h,
            key_w,
            pictures.len(),
            lora_epoch,
            attn_policy_hash,
        );

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let opts = HunyuanGenerateOptions {
                prompt: req.prompt_text.clone(),
                pictures: pictures.clone(),
                target_size: effective_target_size,
                target_megapixels: effective_megapixels,
                steps: req.steps.max(1),
                guidance: req.guidance_scale,
                seed: img_seed,
                // No render-time think/recaption (Owner decision 2026-12-17): render prompt as written.
                prompt_upsampling: false,
                max_new_tokens: req.max_new_tokens,
            };

            let tap_enabled = ctx.tap_enabled();
            let mut parity_taps = tap_enabled.then(HunyuanParityTaps::default);
            ctx.set_stage("generating image");
            let max_toks = opts.max_new_tokens;

            let out = {
                let (_ctx_step, sess_opt, sink) = ctx.run_parts_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<HunyuanImage3Session>())
                    .ok_or_else(|| {
                        ModelError::Execution("RunCtx session is not a HunyuanImage3Session".into())
                    })?;
                sess.pipeline.set_yield_gate(yield_gate.clone());
                sess.pipeline.set_noise_source(noise_source);
                let sink_cell = std::cell::RefCell::new(sink);
                sess.pipeline.generate_image_with_taps(
                    &step_ctx,
                    &opts,
                    parity_taps.as_mut(),
                    |tok_idx| {
                        if tok_idx.is_multiple_of(16) {
                            let mut s = sink_cell.borrow_mut();
                            s.on_stage("thinking");
                            s.on_progress(tok_idx + 1, max_toks.max(tok_idx + 1), None);
                        }
                    },
                    |step_idx, total, _step_ms| {
                        let mut s = sink_cell.borrow_mut();
                        s.on_stage("generating image");
                        s.on_progress(step_idx + 1, total.max(step_idx + 1), None);
                    },
                )?
            };

            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            if out.cot.is_some() && !out.caption.is_empty() {
                rewritten_prompt = Some(out.caption.clone());
            }
            peak_vram_bytes =
                peak_vram_bytes.max(step_ctx.telemetry().scratch_high_water_bytes as u64);
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }

            if let Some(taps) = parity_taps {
                if let Some((shape, vals)) = taps.v_step0 {
                    ctx.tap_f32("v.step0", Some(0), shape, &vals);
                }
                if let Some((shape, vals)) = taps.latent_final {
                    ctx.tap_f32("latent.final", None, shape, &vals);
                }
                let img_f32: Vec<f32> = out.rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32("image", None, vec![out.height, out.width, 3], &img_f32);
                ctx.tap_recorder_mut().set_decoded_rgb(out.rgb.clone());
            }

            let out_w = out.width as u32;
            let out_h = out.height as u32;
            final_out_dims = (out_w, out_h);
            let encoded = encode_image_rgb(&out.rgb, out_w, out_h, media_format)
                .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))?;
            ctx.set_stage("decoding");
            ctx.progress((img_idx as usize) + 1, num_images as usize);

            let artifact = ctx.emit_image(
                encoded,
                req.output_format,
                out_w,
                out_h,
                Some(img_seed),
                Some(rewritten_prompt.clone().unwrap_or_else(|| req.prompt_text.clone())),
            )?;
            artifacts.push(artifact);
        }

        let final_prompt = rewritten_prompt.unwrap_or(req.prompt_text);
        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = final_prompt;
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

impl ModelPlugin for HunyuanImage3Plugin {
    type Inputs = HunyuanGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &HUNYUAN_IMAGE_3_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let (pipeline, dit_lane) = if let Some(ckpt) =
            weights.checkpoint("transformer").or_else(|| weights.checkpoint("model"))
        {
            #[cfg(feature = "cuda")]
            {
                let comp = ckpt
                    .component(COMPONENT_NAME)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let cfg = HunyuanImage3Config::from_component(comp)?;
                let tokenizer = load_checkpoint_tokenizer(ckpt, weights)?;
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(ckpt),
                    COMPONENT_NAME,
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 1024 * 1024 * 1024);
                let dit_lane = loader.dominant_lane();
                let pipeline = HunyuanImage3Pipeline::load(&loader, &cfg)?
                    .with_tokenizer(tokenizer)?
                    .with_engine(Arc::clone(&engine));
                (pipeline, dit_lane)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ckpt;
                return Err(ModelError::Execution(
                    "Hunyuan-Image-3 live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        } else if let Some(loader) = weights.loader("transformer").or_else(|| weights.loader("model")) {
            let cfg = weights
                .resource::<HunyuanImage3Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(HunyuanImage3Config::distil);
            let dit_lane = loader.dominant_lane();
            let mut pipeline = HunyuanImage3Pipeline::load(loader, &cfg)?
                .with_engine(Arc::clone(&engine));
            if let Some(tok) = weights.resource::<Tokenizer>("tokenizer") {
                pipeline = pipeline.with_tokenizer((*tok).clone())?;
            }
            (pipeline, dit_lane)
        } else {
            return Err(ModelError::Weights(
                "Hunyuan-Image-3 requires `transformer` or `model` checkpoint / WeightLoader slot"
                    .into(),
            ));
        };

        Ok(Box::new(HunyuanImage3Session::new(engine, pipeline, dit_lane)))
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
                    "think" => "think",
                    _ => "generate",
                },
                field: "keep_unchanged".to_owned(),
                reason: RETIRED_KEEP_UNCHANGED_REASON.to_owned(),
            }));
        }

        let explicit_megapixels = normalized_payload
            .as_object()
            .and_then(|o| o.get("megapixels"))
            .is_some_and(|v| !v.is_null());

        let req = match entrypoint {
            "" | "generate" => {
                let parsed = HunyuanGenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(parsed, meta)?
            }
            "generate_turbo" => {
                let parsed = HunyuanGenerateTurboInputs::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(parsed, meta)?
            }
            "image" => {
                let parsed = HunyuanImageInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(parsed, explicit_megapixels, meta)?
            }
            "think" => {
                let parsed = HunyuanThinkInputs::from_wire_value(normalized_payload)?;
                consume_think_inputs(parsed)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, generate_turbo, image, think)",
                    HUNYUAN_IMAGE_3_SPEC.id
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
            .downcast_mut::<NormalizedHunyuanRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "Hunyuan-Image-3 received mismatched prepared request type".into(),
                )
            })?;
        for (i, pic) in req.pictures.iter_mut().enumerate() {
            pic.media
                .resolve(&format!("pictures[{i}]"), MediaKind::Image, staged)?;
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
            .downcast::<NormalizedHunyuanRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "Hunyuan-Image-3 received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, &meta)?;
        for (i, pic) in req.pictures.iter_mut().enumerate() {
            pic.media.resolve(
                &format!("pictures[{i}]"),
                MediaKind::Image,
                ctx.staged_inputs(),
            )?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

/// Read the checkpoint's embedded `tokenizer.json` asset bytes (checking `model` first, then
/// any component in the checkpoint, or a host-bound `"tokenizer"` resource).
#[cfg(feature = "cuda")]
fn load_checkpoint_tokenizer(checkpoint: &Checkpoint, weights: &WeightSlots) -> Result<Tokenizer> {
    if let Ok(comp) = checkpoint.component(COMPONENT_NAME) {
        for asset_name in comp.assets.keys() {
            if asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json") {
                let bytes = checkpoint
                    .asset(&comp.name, asset_name)
                    .map_err(|e| ModelError::Weights(format!("read {asset_name} asset: {e}")))?;
                return Ok(Tokenizer::from_json_bytes(&bytes)?);
            }
        }
    }
    for comp in checkpoint.components() {
        for asset_name in comp.assets.keys() {
            if asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json") {
                let bytes = checkpoint
                    .asset(&comp.name, asset_name)
                    .map_err(|e| ModelError::Weights(format!("read {asset_name} asset: {e}")))?;
                return Ok(Tokenizer::from_json_bytes(&bytes)?);
            }
        }
    }
    if let Some(tok) = weights.resource::<Tokenizer>("tokenizer") {
        return Ok((*tok).clone());
    }
    Err(ModelError::Weights(
        "Hunyuan-Image-3 checkpoint is missing required `tokenizer.json` asset".into(),
    ))
}

fn reduced_ratio_string(width: usize, height: usize) -> Option<String> {
    if width == 0 || height == 0 {
        return None;
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    Some(format!("{}:{}", width / a, height / a))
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
    let (w, h, rgb) = strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    Ok((w, h, rgb, digest))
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
    use crate::config::build_hunyuan_step_tape;
    use strassen::plan::{DevicePrepPlan, DynamicBound, OfflineUnknownResolver};
    use strassen_model::TapRecorder;

    #[test]
    fn model_spec_and_inputs_field_parity() {
        let plugin = HunyuanImage3Plugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/hunyuan-image-3");
        assert_eq!(spec.family, "hunyuan-image-3");

        let check_ep = |ep_name: &str, plugin_fields: &[cozy_plugin_spec::InputFieldSpec]| {
            let cat_ep = spec
                .entrypoint(ep_name)
                .unwrap_or_else(|| panic!("missing catalog entrypoint {ep_name}"));
            for cat_field in cat_ep.fields {
                assert!(
                    plugin_fields.iter().any(|f| f.name == cat_field.name),
                    "entrypoint {ep_name}: plugin inputs missing catalog field {:?}",
                    cat_field.name
                );
            }
        };
        check_ep("generate", HunyuanGenerateInputs::FIELDS);
        check_ep("generate_turbo", HunyuanGenerateTurboInputs::FIELDS);
        check_ep("image", HunyuanImageInputs::FIELDS);
        check_ep("think", HunyuanThinkInputs::FIELDS);
    }

    #[test]
    fn prepare_enforces_retired_unknown_and_defaults() {
        let plugin = HunyuanImage3Plugin::new();
        let meta = PrepareMeta::default();

        // Default 4.0 MP (`2048x2048`), 8 steps on generate_turbo, 50 on generate.
        let prep_turbo = plugin
            .prepare("generate_turbo", json!({"prompt": "A paper boat"}), &meta)
            .unwrap();
        assert_eq!(prep_turbo.features["width"], json!(2048));
        assert_eq!(prep_turbo.features["height"], json!(2048));
        assert_eq!(prep_turbo.features["steps"], json!(8));
        assert_eq!(prep_turbo.features["guidance_scale"], json!(2.5));
        assert!(prep_turbo.turbo);

        let prep_base = plugin
            .prepare(
                "generate",
                json!({"prompt": "A paper boat", "aspect_ratio": "16:9", "megapixels": 1.0}),
                &meta,
            )
            .unwrap();
        assert_eq!(prep_base.features["width"], json!(1280));
        assert_eq!(prep_base.features["height"], json!(720));
        assert_eq!(prep_base.features["steps"], json!(50));
        assert!(!prep_base.turbo);

        // Retired `keep_unchanged` refused with `SchemaError::RetiredField`.
        let err = plugin
            .prepare("generate", json!({"prompt": "hi", "keep_unchanged": true}), &meta)
            .unwrap_err();
        assert!(matches!(err, ModelError::Schema(SchemaError::RetiredField { ref field, .. }) if field == "keep_unchanged"));

        // Unknown field refused loudly.
        let unknown = plugin
            .prepare("generate", json!({"prompt": "hi", "bogus_flag": 123}), &meta)
            .unwrap_err();
        assert!(matches!(unknown, ModelError::Schema(SchemaError::UnknownField { .. })));

        // Think entrypoint consumes thinking/temperature/top_p/max_tokens.
        let prep_think = plugin
            .prepare(
                "think",
                json!({"prompt": "cat", "thinking": false, "temperature": 0.4, "top_p": 0.85, "max_tokens": 512}),
                &meta,
            )
            .unwrap();
        assert_eq!(prep_think.features["thinking"], json!(false));
        assert_eq!(prep_think.features["max_new_tokens"], json!(512));
    }

    #[test]
    fn edit_reference_promotes_to_picture_zero_and_locks_aspect() {
        let plugin = HunyuanImage3Plugin::new();
        let meta = PrepareMeta::default();
        let mut prepared = plugin
            .prepare(
                "image",
                json!({
                    "instructions": {
                        "text": "Place image 2 into image 1",
                        "references": [
                            { "key": "alice", "type": "image", "file": "in_alice", "role": "reference" },
                            { "key": "cafe", "type": "image", "file": "in_cafe", "role": "edit" }
                        ]
                    }
                }),
                &meta,
            )
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let p_alice = tmp.path().join("alice.png");
        let p_cafe = tmp.path().join("cafe.png");
        std::fs::write(&p_alice, b"dummy").unwrap();
        std::fs::write(&p_cafe, b"dummy").unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "in_alice",
            MediaKind::Image,
            p_alice,
        ));
        staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "in_cafe",
            MediaKind::Image,
            p_cafe,
        ));
        plugin.resolve_staged_prepared(&mut prepared, &staged).unwrap();

        let req = prepared.request.downcast_ref::<NormalizedHunyuanRequest>().unwrap();
        assert!(req.has_edit_target);
        assert_eq!(req.pictures.len(), 2);
        assert_eq!(req.pictures[0].name, "cafe");
        assert_eq!(req.pictures[1].name, "alice");

        // Edit target locks aspect to nearest ResolutionGroup size; plain ref stays None.
        assert_eq!(
            resolve_hunyuan_effective_target_size(None, true, Some((1920, 1080))),
            Some((1280, 720))
        );
        assert_eq!(
            resolve_hunyuan_effective_target_size(None, false, Some((1920, 1080))),
            None
        );
    }

    #[test]
    fn dry_run_tape_models_moe_max_active_experts_dynamic_bound() {
        let cfg = HunyuanImage3Config::distil();
        let tape = build_hunyuan_step_tape(&cfg, 1, 4096);
        let moe_bound = tape
            .ops
            .iter()
            .find_map(|op| op.dynamic_bound.as_ref())
            .expect("Hunyuan DryRunTape must declare DynamicBound::MaxActiveExperts");
        match moe_bound {
            DynamicBound::MaxActiveExperts {
                routed_experts,
                max_active_experts,
                bytes_per_expert,
            } => {
                assert_eq!(*routed_experts, 8);
                assert_eq!(*max_active_experts, 64);
                assert!(*bytes_per_expert > 0);
            }
            other => panic!("expected MaxActiveExperts dynamic bound, got {other:?}"),
        }
        let plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1);
        assert!(plan.dynamic_bound_peak_bytes > 0);
        assert!(plan.persistent_state_bytes > 0);
    }

    #[test]
    fn graph_key_invalidates_on_geometry_regime_and_lora_epoch() {
        let k_base = build_hunyuan_graph_key(1, true, true, 128, 64, 64, 0, 0, 0xaa);
        let k_same = build_hunyuan_graph_key(1, true, true, 128, 64, 64, 0, 0, 0xaa);
        let k_res = build_hunyuan_graph_key(1, true, true, 128, 80, 48, 0, 0, 0xaa);
        let k_regime = build_hunyuan_graph_key(1, false, false, 128, 64, 64, 0, 0, 0xaa);
        let k_lora = build_hunyuan_graph_key(1, true, true, 128, 64, 64, 0, 1, 0xaa);
        assert_eq!(k_base, k_same);
        assert_ne!(k_base, k_res);
        assert_ne!(k_base, k_regime);
        assert_ne!(k_base, k_lora);
    }

    #[test]
    fn tap_recorder_captures_hunyuan_taps_and_noise_source_parity() {
        let mut rec = TapRecorder::enabled();
        rec.record_f32("v.step0", Some(0), vec![1, 8, 4, 4], &[0.5_f32; 128]);
        rec.record_f32("latent.final", None, vec![1, 8, 4, 4], &[1.0_f32; 128]);
        assert!(rec.samples().iter().any(|s| s.name == "v.step0"));
        assert!(rec.samples().iter().any(|s| s.name == "latent.final"));

        let plugin = HunyuanImage3Plugin::new().with_noise_source(HunyuanNoiseSource::TorchCpu);
        assert_eq!(plugin.noise_source, HunyuanNoiseSource::TorchCpu);
    }
}
