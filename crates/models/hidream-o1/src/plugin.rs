//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **`HiDream-O1-Image`**
//! (`_/hidream-o1`, `cr-407` Wave 2B).
//!
//! Single-source-of-truth schema flattened directly from
//! [`cozy_model_catalog::models::hidream_o1`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unused_variables)]`, and `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every
//! advertised field is guaranteed to be consumed.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::hidream_o1::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields,
    SPEC as HIDREAM_O1_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, ModelWorkload};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::graph_cache::GraphKey;
use strassen::internal::tokenizer::Tokenizer;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::media::{ImageOutputFormat, encode_image_rgb};
use strassen_media::fit::SizeRule;
use strassen_media::image::RgbImage;
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result, RunCtx, WeightSlots,
};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

#[cfg(feature = "cuda")]
use crate::config::{HIDREAM_O1_BOI_TOKEN, HIDREAM_O1_COMPONENT_NAME};
use crate::config::{
    HIDREAM_O1_MAX_PICTURES, HIDREAM_O1_PATCH, HiDreamO1Config, default_guidance, default_steps,
    resolve_hidream_o1_size,
};
use crate::layout::{NormalizedBox, PlacedReference};
use crate::model::HiDreamO1Weights;
use crate::pipeline::{
    HiDreamNoiseSource, HiDreamO1GenerateParams, HiDreamO1Pipeline, HiDreamParityTaps,
    build_branch_graph_key,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `hidream-o1/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "HiDream-O1-Image: 50 UniPC steps with CFG 5.0 over the first 40. The model HiDream recommends for editing."
)]
pub struct HiDreamGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    pub images: Option<Vec<Value>>,
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    pub output_format: Option<String>,
}

/// Wire input contract for `hidream-o1/generate_turbo` (flattens catalog [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "HiDream-O1-Image-Dev: 28 distilled steps, no CFG. A one-picture edit samples flow-match Euler."
)]
pub struct HiDreamGenerateTurboInputs {
    #[cozy(flatten)]
    pub catalog: GenerateTurboInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(default = false)]
    pub guidance_interval: bool,
    pub images: Option<Vec<Value>>,
    pub references: Option<Vec<Value>>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    pub output_format: Option<String>,
}

// ============================================================================
// Normalized Internal Request & Placed Reference Parsing
// ============================================================================

#[derive(Debug, Clone)]
struct PreparedPicture {
    name: String,
    media: StagedMedia,
    is_edit: bool,
    box_norm: Option<NormalizedBox>,
    /// Alternate staged IDs accepted during two-phase `PrepareRequest` -> `Invoke` resolution
    /// (e.g. `.image` when default placeholder was `.file`, or `instructions.references.*`).
    alt_staged_ids: Vec<String>,
}

#[derive(Debug, Clone)]
struct NormalizedHiDreamRequest {
    entrypoint: String,
    prompt_text: String,
    negative_prompt_explicit: Option<String>,
    pictures: Vec<PreparedPicture>,
    has_edit_target: bool,
    aspect_ratio: Option<f64>,
    aspect_ratio_str: Option<String>,
    megapixels: Option<f64>,
    planned_width: u32,
    planned_height: u32,
    explicit_dimensions: bool,
    steps_explicit: Option<usize>,
    planned_steps: usize,
    guidance_explicit: Option<f32>,
    planned_guidance: f32,
    guidance_interval: bool,
    seed: u64,
    num_images: u32,
    turbo: bool,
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

fn parse_box_slice(coords: &[f64], field: &str) -> Result<NormalizedBox> {
    if coords.len() != 4 {
        return Err(ModelError::InvalidInput(format!(
            "`{field}` must have exactly 4 elements [x0, y0, x1, y1], got {}",
            coords.len()
        )));
    }
    let mut b = [0.0_f64; 4];
    for (i, &f) in coords.iter().enumerate() {
        if !f.is_finite() {
            return Err(ModelError::InvalidInput(format!(
                "`{field}[{i}]` must be finite"
            )));
        }
        b[i] = f;
    }
    Ok(b)
}

fn parse_box_value(val: &Value, field: &str) -> Result<Option<NormalizedBox>> {
    if val.is_null() {
        return Ok(None);
    }
    let arr = val.as_array().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "`{field}` must be a 4-element [x0, y0, x1, y1] array"
        ))
    })?;
    let mut coords = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let f = v.as_f64().ok_or_else(|| {
            ModelError::InvalidInput(format!("`{field}[{i}]` must be a finite number"))
        })?;
        coords.push(f);
    }
    Ok(Some(parse_box_slice(&coords, field)?))
}

fn parse_direct_pictures(
    raw: Vec<Value>,
    field_prefix: &str,
) -> Result<(Vec<PreparedPicture>, bool)> {
    let mut out = Vec::with_capacity(raw.len().min(HIDREAM_O1_MAX_PICTURES));
    let mut edit_idx: Option<usize> = None;
    for (i, item) in raw.into_iter().take(HIDREAM_O1_MAX_PICTURES).enumerate() {
        let field = format!("{field_prefix}.{i}");
        let img_placeholder = format!("{field_prefix}.{i}.image");
        let (name, is_edit, box_norm, media) = match item {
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
                let box_norm = match obj.remove("box") {
                    Some(bv) => parse_box_value(&bv, &format!("{field}.box"))?,
                    None => None,
                };
                let media = if let Some(img_val) = obj.remove("image").filter(|v| !v.is_null()) {
                    StagedMedia::from_wire_value(&img_placeholder, img_val)?
                } else if obj.is_empty() {
                    StagedMedia::new(img_placeholder.clone())?
                } else {
                    StagedMedia::from_wire_value(&img_placeholder, Value::Object(obj))?
                };
                (name, is_edit, box_norm, media)
            }
            other => {
                let media = StagedMedia::from_wire_value(&field, other)?;
                (String::new(), false, None, media)
            }
        };
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        out.push(PreparedPicture {
            name,
            media,
            is_edit,
            box_norm,
            alt_staged_ids: Vec::new(),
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

fn parse_prompt_pictures(
    prompt: PromptInput,
    used_instructions_key: bool,
) -> Result<(String, Vec<PreparedPicture>, bool)> {
    let mut out = Vec::with_capacity(prompt.references.len().min(HIDREAM_O1_MAX_PICTURES));
    let mut edit_idx: Option<usize> = None;
    for r in prompt.references.into_iter().take(HIDREAM_O1_MAX_PICTURES) {
        if r.media.kind().is_some_and(|k| k != MediaKind::Image) {
            continue;
        }
        let is_edit = parse_role_is_edit(r.role.as_deref()).map_err(ModelError::InvalidInput)?;
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        let box_norm = match r.placement_box {
            Some(ref coords) => Some(parse_box_slice(coords, "prompt.references.box")?),
            None => None,
        };
        let mut alt_staged_ids = Vec::new();
        let id = r.media.id();
        if let Some(prefix) = id.strip_suffix(".file") {
            alt_staged_ids.push(format!("{prefix}.image"));
            if used_instructions_key
                && let Some(tail) = prefix.strip_prefix("prompt.references.")
            {
                alt_staged_ids.push(format!("instructions.references.{tail}.file"));
                alt_staged_ids.push(format!("instructions.references.{tail}.image"));
            }
        }
        out.push(PreparedPicture {
            name: r.name,
            media: r.media,
            is_edit,
            box_norm,
            alt_staged_ids,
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

#[allow(clippy::too_many_arguments)]
fn finalize_normalized_request(
    entrypoint: &str,
    prompt_input: PromptInput,
    used_instructions_key: bool,
    direct_pictures: Vec<Value>,
    direct_images: Option<Vec<Value>>,
    direct_references: Option<Vec<Value>>,
    single_image: Option<StagedMedia>,
    aspect_ratio: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    negative_prompt: Option<String>,
    guidance_interval: bool,
    seed_opt: Option<u64>,
    num_images: u32,
    turbo: bool,
    output_format_opt: Option<String>,
    meta: &PrepareMeta,
) -> Result<NormalizedHiDreamRequest> {
    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {:?} declares a single-image output schema and cannot return num_images={num_images}",
            entrypoint
        )));
    }

    let (prompt_text, prompt_pics, prompt_has_edit) =
        parse_prompt_pictures(prompt_input, used_instructions_key)?;
    let (pictures, has_edit_target) = if !direct_pictures.is_empty() {
        parse_direct_pictures(direct_pictures, "pictures")?
    } else if !prompt_pics.is_empty() {
        (prompt_pics, prompt_has_edit)
    } else if let Some(imgs) = direct_images.filter(|v| !v.is_empty()) {
        parse_direct_pictures(imgs, "images")?
    } else if let Some(refs) = direct_references.filter(|v| !v.is_empty()) {
        parse_direct_pictures(refs, "references")?
    } else if let Some(single) = single_image {
        (
            vec![PreparedPicture {
                name: String::new(),
                media: single,
                is_edit: false,
                box_norm: None,
                alt_staged_ids: Vec::new(),
            }],
            false,
        )
    } else {
        (Vec::new(), false)
    };

    if width_opt == Some(0) || height_opt == Some(0) {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }

    let megapixels = match megapixels_opt {
        None => None,
        Some(mp) => {
            if !mp.is_finite() || mp <= 0.0 {
                return Err(ModelError::InvalidInput(
                    "`megapixels` must be finite and positive".into(),
                ));
            }
            Some(mp)
        }
    };

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let aspect_ratio_f64 = aspect_ratio.as_ref().map(AspectRatio::ratio);
    let (default_w, default_h) = resolve_hidream_o1_size(aspect_ratio_str.as_deref(), megapixels)
        .map_err(ModelError::InvalidInput)?;
    let explicit_dimensions = width_opt.is_some() || height_opt.is_some();
    let mut adjustments = Vec::new();
    let (planned_width, planned_height) = if explicit_dimensions {
        let req_w = u64::from(width_opt.unwrap_or(default_w));
        let req_h = u64::from(height_opt.unwrap_or(default_h));
        let size_rule = SizeRule::new(HIDREAM_O1_PATCH as u32, 64, 4096);
        let (snapped_w, snapped_h, warning) = size_rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            tracing::warn!(
                model = "hidream-o1",
                requested_width = req_w,
                requested_height = req_h,
                applied_width = snapped_w,
                applied_height = snapped_h,
                "{msg}"
            );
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
        (default_w, default_h)
    };

    let effective_turbo = turbo
        || entrypoint == "generate_turbo"
        || meta.variant_name.to_ascii_lowercase().contains("dev");
    let steps_explicit = match steps_opt {
        Some(s) => {
            if !(1..=200).contains(&s) {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..=200"
                )));
            }
            Some(s as usize)
        }
        None => None,
    };
    let planned_steps = steps_explicit.unwrap_or_else(|| default_steps(effective_turbo));

    let guidance_explicit = match guidance_opt {
        Some(g) => {
            if !g.is_finite() || !(0.0..=50.0).contains(&g) {
                return Err(ModelError::InvalidInput(format!(
                    "`guidance` ({g}) must be finite and in 0.0..=50.0"
                )));
            }
            Some(g as f32)
        }
        None => None,
    };
    let planned_guidance = guidance_explicit.unwrap_or_else(|| default_guidance(effective_turbo));

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "HiDream-O1 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    Ok(NormalizedHiDreamRequest {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        negative_prompt_explicit: negative_prompt,
        pictures,
        has_edit_target,
        aspect_ratio: aspect_ratio_f64,
        aspect_ratio_str,
        megapixels,
        planned_width,
        planned_height,
        explicit_dimensions,
        steps_explicit,
        planned_steps,
        guidance_explicit,
        planned_guidance,
        guidance_interval,
        seed: seed_opt.unwrap_or(42),
        num_images: num_images.max(1),
        turbo: effective_turbo,
        output_format,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: HiDreamGenerateInputs,
    used_instructions_key: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedHiDreamRequest> {
    let HiDreamGenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        images,
        references,
        image,
        output_format,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance,
        negative_prompt,
        guidance_interval,
    } = catalog.into_fields();
    finalize_normalized_request(
        "generate",
        prompt,
        used_instructions_key,
        pictures,
        images,
        references,
        image,
        aspect_ratio,
        megapixels,
        width,
        height,
        steps,
        guidance,
        negative_prompt,
        guidance_interval,
        seed,
        num_images,
        turbo,
        output_format,
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: HiDreamGenerateTurboInputs,
    used_instructions_key: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedHiDreamRequest> {
    let HiDreamGenerateTurboInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        steps,
        guidance,
        negative_prompt,
        guidance_interval,
        images,
        references,
        image,
        output_format,
    } = inputs.into_fields();
    let GenerateTurboInputFields {
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        seed,
    } = catalog.into_fields();
    finalize_normalized_request(
        "generate_turbo",
        prompt,
        used_instructions_key,
        pictures,
        images,
        references,
        image,
        aspect_ratio,
        megapixels,
        width,
        height,
        steps,
        guidance,
        negative_prompt,
        guidance_interval,
        seed,
        num_images,
        turbo,
        output_format,
        meta,
    )
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let per_ref = u64::from(width.div_ceil(32)).saturating_mul(u64::from(height.div_ceil(32)));
    per_ref
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

fn build_prepared_invocation(
    req: NormalizedHiDreamRequest,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::new();
    features.insert("width".into(), Value::from(req.planned_width));
    features.insert("height".into(), Value::from(req.planned_height));
    features.insert("steps".into(), Value::from(req.planned_steps));
    features.insert("guidance_scale".into(), Value::from(req.planned_guidance));
    features.insert("seed".into(), Value::from(req.seed));
    features.insert("num_images".into(), Value::from(req.num_images));
    features.insert("turbo".into(), Value::from(req.turbo));
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref ar) = req.aspect_ratio_str {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    features.insert(
        "output_format".into(),
        Value::from(req.output_format.as_str()),
    );
    features.insert("pictures".into(), Value::from(req.pictures.len()));
    features.insert(
        "guidance_interval".into(),
        Value::from(req.guidance_interval),
    );

    let geometry = DenoiseGeometry::image(req.planned_width, req.planned_height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_reference_tokens(
            req.planned_width,
            req.planned_height,
            req.pictures.len() as u32,
        ));

    let entrypoint = req.entrypoint.clone();
    let turbo = req.turbo;
    let adjustments = req.adjustments.clone();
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

/// Build the structural [`GraphKey`] (`cr-416`) identifying a HiDream-O1 denoise branch geometry.
#[allow(clippy::too_many_arguments)]
pub fn build_hidream_o1_graph_key(
    instance_id: u64,
    branch_idx: usize,
    turbo: bool,
    prefix_len: usize,
    n_target: usize,
    n_refs: usize,
    hidden_size: usize,
    attn_policy_hash: u64,
) -> GraphKey {
    build_branch_graph_key(
        instance_id,
        branch_idx,
        turbo,
        prefix_len,
        n_target,
        n_refs,
        hidden_size,
        attn_policy_hash,
    )
}

// ============================================================================
// Warm ModelSession (Resident Qwen3-VL UiT + Lazy Vision Tower)
// ============================================================================

/// Resident warm GPU/CPU session for `HiDream-O1-Image`.
///
/// Field declaration order is safety-critical: `pipeline` drops BEFORE `engine`.
pub struct HiDreamO1Session {
    pub pipeline: HiDreamO1Pipeline,
    pub instance_id: u64,
    pub engine: Arc<Engine>,
}

impl HiDreamO1Session {
    pub fn new(engine: Arc<Engine>, mut pipeline: HiDreamO1Pipeline) -> Self {
        let instance_id = NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        pipeline.set_instance_id(instance_id);
        Self {
            pipeline,
            instance_id,
            engine,
        }
    }
}

impl ModelSession for HiDreamO1Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// HiDreamO1Plugin (`ModelPlugin` on Strassen v1)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] implementation for `_/hidream-o1`.
#[derive(Debug, Clone)]
pub struct HiDreamO1Plugin {
    noise_source: HiDreamNoiseSource,
    use_graphs: bool,
}

impl Default for HiDreamO1Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl HiDreamO1Plugin {
    pub fn new() -> Self {
        Self {
            noise_source: HiDreamNoiseSource::HiDreamRngLegacy,
            use_graphs: true,
        }
    }

    /// Select initial noise PRNG (`HiDreamRngLegacy` default vs `TorchCpu` parity).
    pub fn with_noise_source(mut self, source: HiDreamNoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    /// Enable or disable per-branch CUDA Graph capture/replay (defaults to `true`).
    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedHiDreamRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        let mut placed_refs = Vec::with_capacity(req.pictures.len());
        let mut bound_refs = Vec::with_capacity(req.pictures.len());
        for (idx, pic) in req.pictures.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&pic.media)?;
            let image = RgbImage::new(w as usize, h as usize, rgb).map_err(|e| {
                ModelError::Execution(format!("hidream-o1 picture '{}': {e}", pic.name))
            })?;
            placed_refs.push(PlacedReference {
                image,
                box_norm: pic.box_norm,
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

        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let profile = ctx.profile();
        let attn_backend = ctx.attention_backend();
        let yield_gate = ctx.yield_gate().cloned();
        let cancel_flag = Arc::clone(ctx.cancellation());
        let noise_source = self.noise_source;

        {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<HiDreamO1Session>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a HiDreamO1Session".into())
                })?;
            let resolved_lane = quant_policy.resolve_lane("", sess.pipeline.dit_lane(), engine.arch());
            let mut attn_policy = AttentionPolicy::from_table_for_lane(
                ModelWorkload::ImageDit,
                profile,
                engine.arch(),
                resolved_lane,
            );
            if let Some(backend) = attn_backend {
                attn_policy = attn_policy.with_validated_backend(backend, engine.arch())?;
            }
            sess.pipeline.set_attn_policy(attn_policy);
            sess.pipeline.set_yield_gate(yield_gate);
            sess.pipeline.set_cancel_token(Some(Arc::clone(&cancel_flag)));
            sess.pipeline.set_noise_source(noise_source);
        }

        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let num_images = req.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut final_out_dims = (req.planned_width, req.planned_height);
        let mut adjustments = Vec::new();

        for img_idx in 0..num_images {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let gen_params = HiDreamO1GenerateParams {
                prompt: req.prompt_text.clone(),
                negative_prompt: req.negative_prompt_explicit.clone(),
                pictures: placed_refs.clone(),
                aspect_ratio: req.aspect_ratio,
                megapixels: req.megapixels,
                explicit_size: req
                    .explicit_dimensions
                    .then_some((req.planned_width, req.planned_height)),
                turbo: req.turbo,
                steps: req.steps_explicit,
                guidance: req.guidance_explicit,
                guidance_interval: req.guidance_interval,
                seed: img_seed,
            };

            let tap_enabled = ctx.tap_enabled();
            let mut parity_taps = tap_enabled.then(HiDreamParityTaps::default);
            let cancel_ref = Arc::clone(&cancel_flag);
            ctx.set_stage("generating image");

            let out = {
                let (_step_ctx, sess_opt, sink) = ctx.run_parts_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<HiDreamO1Session>())
                    .ok_or_else(|| {
                        ModelError::Execution("RunCtx session is not a HiDreamO1Session".into())
                    })?;
                sess.pipeline.generate_with_taps(
                    &gen_params,
                    parity_taps.as_mut(),
                    |step, total| {
                        sink.on_progress(step, total.max(step), None);
                    },
                    || cancel_ref.load(Ordering::Relaxed),
                )?
            };

            if out.cancelled || cancel_flag.load(Ordering::Acquire) {
                return Err(ModelError::Cancelled);
            }
            for w in &out.warnings {
                adjustments.push(json!({
                    "field": "layout",
                    "kind": "adjusted",
                    "reason": w,
                    "source": "handler",
                }));
            }

            if let Some(taps) = parity_taps {
                if let Some((shape, vals)) = taps.v_step0 {
                    ctx.tap_f32("v.step0", Some(0), shape, &vals);
                }
                if let Some((shape, vals)) = taps.latent_final {
                    ctx.tap_f32("latent.final", None, shape, &vals);
                }
                let img_f32: Vec<f32> = out
                    .image
                    .data
                    .iter()
                    .map(|&b| f32::from(b) / 255.0)
                    .collect();
                ctx.tap_f32(
                    "image",
                    None,
                    vec![out.height as usize, out.width as usize, 3],
                    &img_f32,
                );
                ctx.tap_recorder_mut()
                    .set_decoded_rgb(out.image.data.clone());
            }

            let encoded = match req.output_format {
                ImageFormat::Png => out.png_bytes,
                ImageFormat::Webp | ImageFormat::Jpeg => {
                    encode_image_rgb(&out.image.data, out.width, out.height, media_format)
                        .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))?
                }
            };
            final_out_dims = (out.width, out.height);
            let artifact = ctx.emit_image(
                encoded,
                req.output_format,
                out.width,
                out.height,
                Some(img_seed),
                Some(req.prompt_text.clone()),
            )?;
            artifacts.push(artifact);
        }

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.steps = req.planned_steps;
        meta_mut.guidance_scale = req.planned_guidance;
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        meta_mut.adjustments = adjustments;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

impl ModelPlugin for HiDreamO1Plugin {
    type Inputs = HiDreamGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &HIDREAM_O1_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        if let Some(ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            #[cfg(feature = "cuda")]
            {
                let tokenizer = load_checkpoint_tokenizer(ckpt, weights)?;
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                let pipeline = HiDreamO1Pipeline::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(ckpt),
                    tokenizer,
                    quant_policy,
                    self.use_graphs,
                )?;
                return Ok(Box::new(HiDreamO1Session::new(engine, pipeline)));
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ckpt;
                return Err(ModelError::Execution(
                    "HiDream-O1 live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        }

        if let Some(loader) = weights
            .loader("transformer")
            .or_else(|| weights.loader("model"))
        {
            let cfg = weights
                .resource::<HiDreamO1Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(HiDreamO1Config::full);
            let tokenizer = weights
                .resource::<Tokenizer>("tokenizer")
                .ok_or_else(|| {
                    ModelError::Weights(
                        "HiDream-O1 loader mode requires a bound `tokenizer` resource".into(),
                    )
                })?;
            let loaded_weights = HiDreamO1Weights::load(&cfg, loader)?;
            let pipeline = HiDreamO1Pipeline::new(
                Arc::clone(&engine),
                loaded_weights,
                tokenizer,
                self.use_graphs && engine.is_cuda(),
            );
            return Ok(Box::new(HiDreamO1Session::new(engine, pipeline)));
        }

        Err(ModelError::Weights(
            "HiDream-O1 requires `transformer` or `model` checkpoint / WeightLoader slot".into(),
        ))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let mut normalized = if payload.is_null() {
            json!({})
        } else {
            payload
        };

        // Filter non-image references (e.g. `type: "audio"`) out of `prompt.references` /
        // `instructions.references` before strict `PromptInput` deserialization, and allow
        // `negative_prompt` object (`{"text": "..."}`) normalization.
        let mut used_instructions_key = false;
        if let Some(obj) = normalized.as_object_mut() {
            used_instructions_key =
                !obj.contains_key("prompt") && obj.contains_key("instructions");
            for p_key in ["prompt", "instructions"] {
                if let Some(Value::Object(p_obj)) = obj.get_mut(p_key)
                    && let Some(refs_val) = p_obj.get_mut("references")
                {
                    filter_non_image_references(refs_val);
                }
            }
            if let Some(Value::Object(neg_obj)) = obj.get("negative_prompt")
                && let Some(Value::String(s)) = neg_obj.get("text")
            {
                obj.insert("negative_prompt".to_owned(), Value::String(s.clone()));
            }
        }

        let req = match entrypoint {
            "" | "generate" | "image" | "edit" | "ref" => {
                let parsed = HiDreamGenerateInputs::from_wire_value(normalized)?;
                consume_generate_inputs(parsed, used_instructions_key, meta)?
            }
            "generate_turbo" => {
                let parsed = HiDreamGenerateTurboInputs::from_wire_value(normalized)?;
                consume_generate_turbo_inputs(parsed, used_instructions_key, meta)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, generate_turbo)",
                    HIDREAM_O1_SPEC.id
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
            .downcast_mut::<NormalizedHiDreamRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput(
                    "HiDream-O1 received mismatched prepared request type".into(),
                )
            })?;
        for (i, pic) in req.pictures.iter_mut().enumerate() {
            if staged.get(pic.media.id()).is_none()
                && let Some(alt) = pic.alt_staged_ids.iter().find(|k| staged.get(k).is_some())
            {
                pic.media = StagedMedia::new(alt.clone())?;
            }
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
            .downcast::<NormalizedHiDreamRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "HiDream-O1 received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, false, &meta)?;
        for (i, pic) in req.pictures.iter_mut().enumerate() {
            if ctx.staged_inputs().get(pic.media.id()).is_none()
                && let Some(alt) = pic
                    .alt_staged_ids
                    .iter()
                    .find(|k| ctx.staged_inputs().get(k).is_some())
            {
                pic.media = StagedMedia::new(alt.clone())?;
            }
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

fn filter_non_image_references(refs_val: &mut Value) {
    let is_non_image = |v: &Value| -> bool {
        v.as_object()
            .and_then(|o| o.get("type").or_else(|| o.get("kind")))
            .and_then(Value::as_str)
            .is_some_and(|t| !t.eq_ignore_ascii_case("image"))
    };
    match refs_val {
        Value::Array(arr) => {
            arr.retain(|item| !is_non_image(item));
        }
        Value::Object(map) => {
            map.retain(|_, item| !is_non_image(item));
        }
        _ => {}
    }
}

#[cfg(feature = "cuda")]
fn load_checkpoint_tokenizer(
    checkpoint: &Checkpoint,
    weights: &WeightSlots,
) -> Result<Arc<Tokenizer>> {
    if let Some(tok) = weights.resource::<Tokenizer>("tokenizer")
        && tok.token_to_id(HIDREAM_O1_BOI_TOKEN).is_some()
    {
        return Ok(tok);
    }
    if let Some(comp) = checkpoint.header().component(HIDREAM_O1_COMPONENT_NAME) {
        for asset_name in comp.assets.keys() {
            if (asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json"))
                && let Ok(bytes) = checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    for comp in checkpoint.components() {
        for asset_name in comp.assets.keys() {
            if (asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json"))
                && let Ok(bytes) = checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    Err(ModelError::Weights(format!(
        "HiDream-O1 checkpoint is missing embedded `tokenizer.json` asset (requiring {HIDREAM_O1_BOI_TOKEN})"
    )))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::build_hidream_o1_step_tape;
    use strassen::plan::{DevicePrepPlan, DynamicBound, OfflineUnknownResolver};
    use strassen_model::TapRecorder;

    #[test]
    fn model_spec_and_inputs_field_parity() {
        let plugin = HiDreamO1Plugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/hidream-o1");
        assert_eq!(spec.family, "hidream-o1");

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
        check_ep("generate", HiDreamGenerateInputs::FIELDS);
        check_ep("generate_turbo", HiDreamGenerateTurboInputs::FIELDS);
    }

    #[test]
    fn prepare_and_two_phase_prompt_references_boxes_and_edit_promotion() {
        let plugin = HiDreamO1Plugin::new();
        let meta = PrepareMeta::default();

        // 1. Direct `pictures` with placement box & raw path rejection.
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"pictures": [{"name": "Cat", "image": {"path": "/etc/passwd"}}]}),
                    &meta
                )
                .is_err()
        );

        let prep = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": "a <Cat> on a mat",
                    "aspect_ratio": "16:9",
                    "megapixels": 3.6,
                    "guidance_interval": false,
                    "steps": 2,
                    "guidance": 4.5,
                    "width": 512,
                    "height": 512,
                    "pictures": [
                        {"name": "Cat", "image": {"file": "pictures.0.image"}, "box": [0.1, 0.2, 0.6, 0.8]}
                    ]
                }),
                &meta,
            )
            .unwrap();
        let req = prep
            .request
            .downcast_ref::<NormalizedHiDreamRequest>()
            .unwrap();
        assert_eq!(req.pictures.len(), 1);
        assert_eq!(req.pictures[0].name, "Cat");
        assert_eq!(req.pictures[0].box_norm, Some([0.1, 0.2, 0.6, 0.8]));
        assert!(!req.guidance_interval);
        assert_eq!(req.steps_explicit, Some(2));
        assert_eq!(req.guidance_explicit, Some(4.5));
        assert!(req.explicit_dimensions);

        // 2. Map-shaped `prompt.references` with `.file` / `.image` fallback, box, and audio skip.
        let tmp = tempfile::tempdir().unwrap();
        let p_subj = tmp.path().join("subject.png");
        let p_bg = tmp.path().join("bg.png");
        let p_lan = tmp.path().join("lantern.png");
        std::fs::write(&p_subj, b"dummy").unwrap();
        std::fs::write(&p_bg, b"dummy").unwrap();
        std::fs::write(&p_lan, b"dummy").unwrap();
        let mut staged = StagedInputs::new();
        staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "prompt.references.subject.file",
            MediaKind::Image,
            p_subj,
        ));
        staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "prompt.references.bg.image",
            MediaKind::Image,
            p_bg,
        ));
        staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "lantern_ref",
            MediaKind::Image,
            p_lan,
        ));

        let mut map_prep = plugin
            .prepare(
                "edit",
                json!({
                    "prompt": {
                        "text": "place <subject> in <bg> with <prop>",
                        "references": {
                            "subject": {"type": "image", "box": [0.1, 0.1, 0.5, 0.5]},
                            "bg": {"type": "IMAGE", "id": "Backdrop"},
                            "prop": {"name": "Lantern", "image": "lantern_ref"},
                            "audio_clip": {"type": "audio", "file": "/tmp/sound.wav"}
                        }
                    }
                }),
                &meta,
            )
            .unwrap();
        plugin
            .resolve_staged_prepared(&mut map_prep, &staged)
            .unwrap();
        let map_req = map_prep
            .request
            .downcast_ref::<NormalizedHiDreamRequest>()
            .unwrap();
        assert_eq!(map_req.pictures.len(), 3);
        assert_eq!(map_req.pictures[0].name, "Backdrop");
        assert_eq!(map_req.pictures[1].name, "Lantern");
        assert_eq!(map_req.pictures[2].name, "subject");
        assert_eq!(map_req.pictures[2].box_norm, Some([0.1, 0.1, 0.5, 0.5]));

        // 3. `instructions.references` + `role: "edit"` promotes edit target to index 0.
        let p_hat = tmp.path().join("hat.png");
        let p_scene = tmp.path().join("scene.png");
        std::fs::write(&p_hat, b"dummy").unwrap();
        std::fs::write(&p_scene, b"dummy").unwrap();
        let mut instr_staged = StagedInputs::new();
        instr_staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "instructions.references.0.file",
            MediaKind::Image,
            p_hat,
        ));
        instr_staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "instructions.references.1.file",
            MediaKind::Image,
            p_scene,
        ));
        let mut instr_prep = plugin
            .prepare(
                "image",
                json!({
                    "instructions": {
                        "text": "put <Hat> into <edit:Scene>",
                        "references": [
                            {"key": "Hat", "type": "image", "role": "reference"},
                            {"key": "Scene", "type": "image", "role": "edit"}
                        ]
                    }
                }),
                &meta,
            )
            .unwrap();
        plugin
            .resolve_staged_prepared(&mut instr_prep, &instr_staged)
            .unwrap();
        let instr_req = instr_prep
            .request
            .downcast_ref::<NormalizedHiDreamRequest>()
            .unwrap();
        assert!(instr_req.has_edit_target);
        assert_eq!(instr_req.pictures[0].name, "Scene");
        assert_eq!(instr_req.pictures[1].name, "Hat");
    }

    #[test]
    fn dry_run_tape_models_cfg_regime_transition_and_graph_key_invalidation() {
        let cfg = HiDreamO1Config::full();
        let tape = build_hidream_o1_step_tape(&cfg, 1, 2048, 2048, 256, 0);
        let bound = tape
            .ops
            .iter()
            .find_map(|op| op.dynamic_bound.as_ref())
            .expect("Full HiDream-O1 DryRunTape must declare DynamicBound::RegimeTransition");
        match bound {
            DynamicBound::RegimeTransition {
                regime_name,
                transition_step,
                worst_case_batch,
                extra_bytes,
            } => {
                assert_eq!(regime_name, "limited_interval_cfg_2branch");
                assert_eq!(*transition_step, 40);
                assert_eq!(*worst_case_batch, 2);
                assert!(*extra_bytes > 0);
            }
            other => panic!("expected RegimeTransition, got {other:?}"),
        }
        let plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1);
        assert!(plan.dynamic_bound_peak_bytes > 0);

        let k_cond = build_hidream_o1_graph_key(1, 0, false, 64, 4096, 0, 4096, 0x11);
        let k_same = build_hidream_o1_graph_key(1, 0, false, 64, 4096, 0, 4096, 0x11);
        let k_uncond = build_hidream_o1_graph_key(1, 1, false, 64, 4096, 0, 4096, 0x11);
        let k_dev = build_hidream_o1_graph_key(1, 0, true, 64, 4096, 0, 4096, 0x11);
        let k_ref = build_hidream_o1_graph_key(1, 0, false, 64, 4096, 1024, 4096, 0x11);
        assert_eq!(k_cond, k_same);
        assert_ne!(k_cond, k_uncond);
        assert_ne!(k_cond, k_dev);
        assert_ne!(k_cond, k_ref);

        let mut rec = TapRecorder::enabled();
        rec.record_f32("v.step0", Some(0), vec![1, 4, 3072], &[0.0_f32; 16]);
        assert!(rec.samples().iter().any(|s| s.name == "v.step0"));
    }

    #[test]
    fn explicit_size_snapping_and_single_sided_dimensions_emit_adjustment_warning() {
        let plugin = HiDreamO1Plugin::new();
        let meta = PrepareMeta::default();

        let prep = plugin.prepare("generate", json!({"prompt": "a cat", "width": 1000, "height": 777}), &meta).unwrap();
        assert_eq!((&prep.features["width"], &prep.features["height"]), (&json!(992), &json!(768)));
        assert_eq!(prep.adjustments.len(), 1);
        assert_eq!(
            (&prep.adjustments[0]["field"], &prep.adjustments[0]["kind"], &prep.adjustments[0]["requested"], &prep.adjustments[0]["applied"], &prep.adjustments[0]["source"]),
            (&json!("size"), &json!("adjusted"), &json!("1000x777"), &json!("992x768"), &json!("handler"))
        );
        assert!(prep.request.downcast_ref::<NormalizedHiDreamRequest>().unwrap().explicit_dimensions);

        let (default_w, default_h) = resolve_hidream_o1_size(None, None).unwrap();
        let single_w = plugin.prepare("generate", json!({"prompt": "a cat", "width": 1000}), &meta).unwrap();
        assert_eq!((&single_w.features["width"], &single_w.features["height"]), (&json!(992), &json!(default_h)));
        assert_eq!(single_w.adjustments[0]["applied"], json!(format!("992x{default_h}")));
        assert!(single_w.request.downcast_ref::<NormalizedHiDreamRequest>().unwrap().explicit_dimensions);

        let single_h = plugin.prepare("generate", json!({"prompt": "a cat", "height": 1024}), &meta).unwrap();
        assert_eq!((&single_h.features["width"], &single_h.features["height"]), (&json!(default_w), &json!(1024)));
        assert!(single_h.adjustments.is_empty());
        assert!(single_h.request.downcast_ref::<NormalizedHiDreamRequest>().unwrap().explicit_dimensions);

        let clamped = plugin.prepare("generate", json!({"prompt": "a cat", "width": 32, "height": 5000}), &meta).unwrap();
        assert_eq!((&clamped.features["width"], &clamped.features["height"]), (&json!(64), &json!(4096)));
        assert_eq!(clamped.adjustments.len(), 1);
    }
}
