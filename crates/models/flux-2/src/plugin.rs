//! Thin [`ModelPlugin`] and warm [`ModelSession`] adapter for **FLUX.2** (`_/flux-2`:
//! FLUX.2 `[dev]`, FLUX.2 `[klein]` 9B, and FLUX.2 `[klein]` 4B), delegating 100% of
//! graph recording, memory planning, 4-regime residency, CUDA Graph capture, and OOM step-down
//! directly to `strassen::author` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, ZERO `cozy-runtime` dependencies, ZERO backend `#[cfg]`
//!   gates, ZERO manual VMM / VRAM / graph-key / release plumbing.
//! - Every declared entrypoint (`generate`, `generate_turbo`, `image`, `upscale`) parses a
//!   typed `#[derive(ModelInputs)]` contract from `cozy_model_catalog::models::flux_2::*`.
//! - Emits canonical `cr-420` oracle parity taps (`text.hidden`, `v.step0`, `latent.final`,
//!   `image`) whenever `ctx.tap_enabled()` is active.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use cozy_model_catalog::models::flux_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX2_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    ImageArtifact, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{
    AuthorError, MemoryWeightResolver, WeightResolver, decode_f32_slice, encode_f32_slice,
};
use strassen::ctx::StepCtx;
use strassen::diffusion::{TimestepSchedule, f32_to_bf16_bits, truncate_schedule_for_denoise};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OomStepDownRunner, OpGraph, PlanError, PlanLadder, ResidencyMode, StepDownAttempt,
    StepDownOutcome, StepDownReceipt, ValId, WeightByteSource, WeightEncoding,
};
use strassen::{DType, DenoiseGeometry};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::{
    Flux2Vae, SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle, VaeTileConfig,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, crop_edit_frame_overlap_rgb8, is_pure_outpaint,
    outpaint_paste_allowed, resolve_effective_edit_frame, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgba8_masked,
};
use strassen_media::fit::SizeRule;
use strassen_model::media::parse_role_is_edit;
use strassen_model::prepare::{
    bounded_steps, denoise_strength, image_guidance, parse_aspect_or_square, take_wire_field,
};
use strassen_model::vram::resolve_image_vae;
use strassen_model::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, BoundReferenceRecord, DeferredStagedMedia, ModelError,
    ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation, Result,
    RunCtx, TextEncodeRequest, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY,
    WeightSlots, emit_rgba8_image,
};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::embed::{encode_flux2_rope_tables_f32, timestep_sinusoidal_bytes};
use crate::model::{
    derive_manifest_from_author_forward, record_flux2_graph, synthetic_tensor_values,
};
use crate::{
    EncodedReferences, FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE, FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS,
    FLUX2_PATCH_PX, FLUX2_TURBO_DEFAULT_GUIDANCE, FLUX2_TURBO_DEFAULT_STEPS, FLUX2_TURBO_SIGMAS,
    FLUX2_UPSCALE_DEFAULT_DENOISE, Flux2Config, Flux2Model, Flux2Variant, MAX_REFERENCES, MAX_SIDE,
    MIN_SIDE, UPSCALE_PROMPT, fit_canvas_size, flux2_author_recipe, flux2_schedule,
    gaussian_latent_bf16, noise_start_latent_bf16,
};

/// Maximum allowed inference steps for FLUX.2.
const FLUX2_MAX_STEPS: i64 = 100;
/// Diffusers' exact FLUX.2 `[dev]` Mistral-Small-3.2 system message.
pub const FLUX2_DEV_SYSTEM_MESSAGE: &str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation.";

// Keep the public type names tied to the catalog contracts.
pub type Flux2GenerateInputs = GenerateInput;
pub type Flux2GenerateTurboInputs = GenerateTurboInput;

// ============================================================================
// FLUX.2 Recipe, Sampling & Text-Encode Helpers
// ============================================================================

/// Default guidance scale for FLUX.2 variants via the authors' recipe table (`cm-003`):
/// - `[klein]` (`4b` / `9b`): `1.0`
/// - `[dev]` Turbo (`turbo == true`): `2.5`
/// - `[dev]` Base (`turbo == false`): `4.0`
pub fn default_flux2_guidance(variant_name: &str, turbo: bool) -> f32 {
    flux2_author_recipe(Flux2Variant::from_variant_name(variant_name), turbo).guidance
}

/// Resolve the effective `guidance` forwarded to FLUX.2 (`cr-356`):
/// - FLUX.2 Klein distilled checkpoints have `guidance_embeds == false`: omit guidance (`None`)
///   when unrequested, and fail loudly if the caller explicitly passed a non-1.0 `guidance`.
/// - FLUX.2 `[dev]` (`guidance_embeds == true`) forwards `Some(guidance_scale)`.
pub fn resolve_flux2_guidance_for_variant(
    variant_name: &str,
    explicit_guidance: bool,
    guidance_scale: f32,
) -> std::result::Result<Option<f32>, String> {
    let variant = Flux2Variant::from_variant_name(variant_name);
    if variant.is_distilled_klein() {
        if explicit_guidance && (guidance_scale - 1.0).abs() > 1e-6 {
            return Err(format!(
                "FLUX.2 Klein distilled ({variant_name}) has guidance_embeds=false and does not support `guidance`={guidance_scale} (use FLUX.2 [dev] for embedded guidance)"
            ));
        }
        return Ok(None);
    }
    Ok(Some(guidance_scale))
}

/// Resolve the effective `(turbo, steps, guidance)` for FLUX.2 execution given whether a Turbo LoRA
/// (or composed adapter view) is active (`cm-003`).
pub fn resolve_flux2_effective_sampling(
    variant_name: &str,
    turbo: bool,
    steps: usize,
    guidance_scale: f32,
    has_turbo_lora: bool,
) -> (bool, usize, f32) {
    let variant = Flux2Variant::from_variant_name(variant_name);
    if variant.is_distilled_klein() {
        return (false, steps, guidance_scale);
    }
    if turbo && !has_turbo_lora {
        let fallback = flux2_author_recipe(variant, false);
        let eff_steps = if steps == FLUX2_TURBO_DEFAULT_STEPS {
            fallback.steps
        } else {
            steps
        };
        let eff_guidance = if (guidance_scale - FLUX2_TURBO_DEFAULT_GUIDANCE).abs() < 1e-6 {
            fallback.guidance
        } else {
            guidance_scale
        };
        tracing::warn!(
            variant = variant_name,
            requested_steps = steps,
            effective_steps = eff_steps,
            effective_guidance = eff_guidance,
            "FLUX.2 [dev] turbo requested without a bound turbo_lora slot; falling back to authors' 28-step non-turbo recipe"
        );
        return (false, eff_steps, eff_guidance);
    }
    (turbo, steps, guidance_scale)
}

/// Format a prompt with Diffusers' Mistral-Small-3.2 chat template for FLUX.2 `[dev]`.
pub fn format_flux2_dev_prompt(prompt: &str) -> String {
    if prompt.contains("[SYSTEM_PROMPT]") && prompt.contains("[INST]") {
        return prompt.to_owned();
    }
    let cleaned = prompt.replace("[IMG]", "");
    format!("[SYSTEM_PROMPT]{FLUX2_DEV_SYSTEM_MESSAGE}[/SYSTEM_PROMPT][INST]{cleaned}[/INST]")
}

/// Format a prompt with Diffusers' Qwen3 chat template for FLUX.2 `[klein]`.
pub fn format_flux2_klein_prompt(prompt: &str) -> String {
    if prompt.contains("<|im_start|>") {
        return prompt.to_owned();
    }
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

/// Build the canonical [`TextEncodeRequest`] for FLUX.2 (`[dev]` Mistral-Small-3.2 layers
/// `[9, 19, 29]`, `[klein]` 9B/4B Qwen3 layers `[8, 17, 26]`).
pub fn flux2_text_encode_request(
    prompt: &str,
    variant: Flux2Variant,
    expected_hidden_dim_override: Option<usize>,
) -> TextEncodeRequest {
    let (formatted, layers, max_layer, default_dim) = match variant {
        Flux2Variant::Klein4B => (format_flux2_klein_prompt(prompt), vec![8, 17, 26], 27usize, 7680usize),
        Flux2Variant::Klein9B => (format_flux2_klein_prompt(prompt), vec![8, 17, 26], 27usize, 12288usize),
        Flux2Variant::Dev | Flux2Variant::Custom => (
            format_flux2_dev_prompt(prompt),
            vec![9, 19, 29],
            30usize,
            15360usize,
        ),
    };
    TextEncodeRequest::new(formatted, DEFAULT_TEXT_TOKEN_BUDGET as usize)
        .with_layer_indices(layers)
        .with_max_layer(max_layer)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(true, true)
        .with_pad_multiple(DEFAULT_TEXT_TOKEN_BUDGET as usize)
        .with_expected_hidden_dim(expected_hidden_dim_override.unwrap_or(default_dim))
}

// ============================================================================
// Normalized Internal Request & Input Consumption
// ============================================================================

#[derive(Debug, Clone)]
struct PreparedReference {
    media: DeferredStagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct NormalizedFlux2Request {
    pub(crate) entrypoint: String,
    pub(crate) variant_name: String,
    pub(crate) prompt_text: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) aspect_ratio: Option<String>,
    pub(crate) megapixels: Option<f64>,
    pub(crate) explicit_dimensions: bool,
    pub(crate) steps: usize,
    pub(crate) guidance_scale: f32,
    pub(crate) explicit_guidance: bool,
    pub(crate) seed: u64,
    pub(crate) num_images: u32,
    pub(crate) turbo: bool,
    pub(crate) upscale: bool,
    pub(crate) denoise: Option<f64>,
    pub(crate) has_edit_target: bool,
    references: Vec<PreparedReference>,
    pub(crate) edit_frame: Option<EditFrame>,
    pub(crate) output_format: ImageFormat,
    pub(crate) adjustments: Vec<Value>,
}

impl NormalizedFlux2Request {
    fn effective_prompt(&self) -> String {
        if self.upscale && self.prompt_text.trim().is_empty() {
            UPSCALE_PROMPT.to_owned()
        } else {
            self.prompt_text.clone()
        }
    }
}

fn parse_direct_reference_values(
    field_prefix: &str,
    single: bool,
    raw: Vec<Value>,
) -> Result<Vec<PreparedReference>> {
    if raw.len() > MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.2 supports at most {MAX_REFERENCES} reference images (got {})",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut edit_idx: Option<usize> = None;
    for (i, item) in raw.into_iter().enumerate() {
        let field = if single {
            field_prefix.to_owned()
        } else {
            format!("{field_prefix}[{i}]")
        };
        let (is_edit, media) = match item {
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
                let _ = obj.remove("key");
                let _ = obj.remove("name");
                let media = DeferredStagedMedia::from_wire_value(&field, Value::Object(obj))?;
                (is_edit, media)
            }
            other => {
                let media = DeferredStagedMedia::from_wire_value(&field, other)?;
                (false, media)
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
        out.push(PreparedReference { media, is_edit });
    }
    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
    }
    Ok(out)
}

fn parse_prompt_references(mut prompt: PromptInput) -> Result<(String, Vec<PreparedReference>)> {
    let has_edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    if prompt.references.len() > MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.2 supports at most {MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
    let refs = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(idx, r)| PreparedReference {
            media: DeferredStagedMedia::Staged(r.media),
            is_edit: idx == 0 && has_edit,
        })
        .collect();
    Ok((prompt.text, refs))
}

fn convert_and_validate_edit_frame(raw: Option<CatalogEditFrame>) -> Result<Option<EditFrame>> {
    let Some(f) = raw else {
        return Ok(None);
    };
    let frame = EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior);
    frame.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(frame))
}

#[allow(clippy::too_many_arguments)]
fn resolve_flux2_canvas_dimensions(
    params_w: u32,
    params_h: u32,
    explicit_dimensions: bool,
    upscale: bool,
    has_edit_target: bool,
    edit_frame: Option<EditFrame>,
    megapixels: Option<f64>,
    src_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
        explicit_dimensions,
        upscale || has_edit_target,
        if upscale { None } else { edit_frame },
        src_dims,
    ) {
        let target_mp = megapixels
            .filter(|mp| mp.is_finite() && *mp > 0.0)
            .unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
        let (w, h, _notes) = fit_canvas_size(fw, fh, target_mp).map_err(|e| e.to_string())?;
        return Ok((w, h));
    }
    Ok((params_w, params_h))
}

#[derive(Default)]
struct RenderOptions {
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    explicit_turbo_opt: Option<bool>,
    num_images: u32,
    denoise_opt: Option<f64>,
    upscale: bool,
    image_field: Option<Value>,
    upscale_image: Option<StagedMedia>,
}

fn normalize_flux2_request(
    entrypoint: &str,
    fields: GenerateInputFields,
    options: RenderOptions,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux2Request> {
    let GenerateInputFields {
        prompt: prompt_input,
        aspect_ratio,
        megapixels,
        seed: seed_opt,
        steps: steps_opt,
        guidance: guidance_opt,
        edit_frame: edit_frame_raw,
    } = fields;
    let RenderOptions {
        width_opt,
        height_opt,
        explicit_turbo_opt,
        num_images,
        denoise_opt,
        upscale,
        image_field,
        upscale_image,
    } = options;
    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {entrypoint:?} declares a single-image output schema and cannot return num_images={num_images}"
        )));
    }
    let variant_name = if meta.variant_name.is_empty() {
        "flux-2-klein-9b".to_owned()
    } else {
        meta.variant_name.clone()
    };
    let variant = Flux2Variant::from_variant_name(&variant_name);
    let is_distilled_klein = variant.is_distilled_klein();

    let (prompt_text, prompt_refs) = parse_prompt_references(prompt_input)?;
    let mut references = Vec::new();
    if let Some(media) = upscale_image {
        references.push(PreparedReference {
            media: DeferredStagedMedia::Staged(media),
            is_edit: false,
        });
    }
    if let Some(img_val) = image_field {
        match img_val {
            Value::Null => {}
            Value::Array(items) => {
                references.extend(parse_direct_reference_values("image", false, items)?);
            }
            other => {
                references.extend(parse_direct_reference_values("image", true, vec![other])?);
            }
        }
    }
    if references.is_empty() {
        references = prompt_refs;
    } else if !prompt_refs.is_empty() {
        references.extend(prompt_refs);
    }
    if references.len() > MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.2 supports at most {MAX_REFERENCES} reference images (got {})",
            references.len()
        )));
    }
    let edit_positions: Vec<usize> = references
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.is_edit.then_some(i))
        .collect();
    if edit_positions.len() > 1 {
        return Err(ModelError::InvalidInput(
            "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
        ));
    }
    if let Some(&idx) = edit_positions.first()
        && idx > 0
    {
        let edited = references.remove(idx);
        references.insert(0, edited);
    }
    let has_edit_target = !upscale && references.first().is_some_and(|r| r.is_edit);

    let edit_frame = convert_and_validate_edit_frame(edit_frame_raw)?;
    let denoise = denoise_strength(denoise_opt)?.or(upscale.then_some(FLUX2_UPSCALE_DEFAULT_DENOISE));

    let mut adjustments = Vec::new();
    let turbo = if is_distilled_klein {
        if explicit_turbo_opt == Some(false) {
            let reason = format!(
                "`turbo=false` ignored for {variant_name}: FLUX.2 Klein is already step-distilled to {FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS} steps at guidance {FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE}"
            );
            tracing::warn!(variant = %variant_name, "{reason}");
            adjustments.push(json!({
                "field": "turbo",
                "kind": "ignored",
                "requested": "false",
                "applied": "distilled (4 steps)",
                "reason": reason,
                "source": "handler",
            }));
        }
        false
    } else {
        entrypoint.contains("turbo") || explicit_turbo_opt.unwrap_or(true)
    };

    let recipe = flux2_author_recipe(variant, turbo);
    let steps = bounded_steps(steps_opt, recipe.steps, FLUX2_MAX_STEPS)?;

    let explicit_guidance = guidance_opt.is_some();
    let guidance_scale = image_guidance(guidance_opt, recipe.guidance)?;
    resolve_flux2_guidance_for_variant(&variant_name, explicit_guidance, guidance_scale)
        .map_err(ModelError::InvalidInput)?;

    let target_mp = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
    if !target_mp.is_finite() || target_mp <= 0.0 {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({target_mp}) must be positive"
        )));
    }
    let (rw, rh) = parse_aspect_or_square(aspect_ratio.as_ref());
    let (ar_w, ar_h, _notes) =
        fit_canvas_size(rw, rh, target_mp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    let explicit_dimensions = width_opt.is_some() || height_opt.is_some() || aspect_ratio.is_some();
    let (width, height) = if width_opt.is_some() || height_opt.is_some() {
        let req_w = u64::from(width_opt.unwrap_or(ar_w));
        let req_h = u64::from(height_opt.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let size_rule = SizeRule::new(FLUX2_PATCH_PX, MIN_SIDE, MAX_SIDE);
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

    Ok(NormalizedFlux2Request {
        entrypoint: entrypoint.to_owned(),
        variant_name,
        prompt_text,
        width,
        height,
        aspect_ratio: aspect_ratio.map(|a| a.as_str().to_owned()),
        megapixels,
        explicit_dimensions,
        steps,
        guidance_scale,
        explicit_guidance,
        seed: seed_opt.unwrap_or(42),
        num_images: num_images.max(1),
        turbo,
        upscale,
        denoise,
        has_edit_target,
        references,
        edit_frame,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    u64::from(width.div_ceil(FLUX2_PATCH_PX))
        .saturating_mul(u64::from(height.div_ceil(FLUX2_PATCH_PX)))
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

fn build_prepared_invocation(req: NormalizedFlux2Request, meta: &PrepareMeta) -> PreparedInvocation {
    let mut features = BTreeMap::from([
        ("width".into(), Value::from(req.width)),
        ("height".into(), Value::from(req.height)),
        ("steps".into(), Value::from(req.steps)),
        ("guidance_scale".into(), Value::from(req.guidance_scale)),
        ("seed".into(), Value::from(req.seed)),
        ("num_images".into(), Value::from(req.num_images)),
        ("turbo".into(), Value::from(req.turbo)),
        ("block_count".into(), Value::from(meta.block_count)),
        ("output_format".into(), Value::from(req.output_format.as_str())),
        ("reference_count".into(), Value::from(req.references.len())),
    ]);
    if let Some(ref ar) = req.aspect_ratio {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    if req.upscale {
        features.insert("upscale".into(), Value::from(true));
        if let Some(d) = req.denoise {
            features.insert("denoise".into(), Value::from(d));
        }
    }
    if req.has_edit_target {
        features.insert("edit_preserve".into(), Value::from(true));
    }
    if let Some(frame) = req.edit_frame {
        features.insert(
            "edit_frame".into(),
            json!({ "x": frame.x, "y": frame.y, "w": frame.w, "h": frame.h }),
        );
    }

    let geometry = DenoiseGeometry::image(req.width, req.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_reference_tokens(
            req.width,
            req.height,
            req.references.len() as u32,
        ))
        .with_batch(1);

    let variant = Flux2Variant::from_variant_name(&req.variant_name);
    let effective_prompt = req.effective_prompt();
    let text_pre_encode = Some(flux2_text_encode_request(&effective_prompt, variant, None));
    let mut lora_activations = BTreeMap::new();
    if !variant.is_distilled_klein() && req.turbo {
        lora_activations.insert("turbo_lora".to_owned(), 1.0);
    }

    let (entrypoint, adjustments, turbo) = (req.entrypoint.clone(), req.adjustments.clone(), req.turbo);
    PreparedInvocation {
        entrypoint,
        request: Box::new(req),
        features,
        geometry: Some(geometry),
        adjustments,
        text_pre_encode,
        turbo,
        variant_override: None,
        lora_activations,
        session_key_tags: BTreeMap::new(),
    }
}

// ============================================================================
// Unified Checkpoint / Memory WeightByteSource with Runtime LoRA Overlay
// ============================================================================

enum BaseWeightStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, String>,
        src_dtypes: BTreeMap<String, DType>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

struct Flux2WeightSource {
    base: BaseWeightStore,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl WeightByteSource for Flux2WeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let base_bytes = match &self.base {
            BaseWeightStore::Checkpoint {
                checkpoint,
                component,
                key_map,
                src_dtypes,
            } => {
                let phys = key_map.get(key).map(String::as_str).unwrap_or(key);
                let raw = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                let src_dt = src_dtypes.get(key).copied().unwrap_or(self.target_dtype);
                if src_dt == self.target_dtype {
                    raw
                } else {
                    let vals = decode_f32_slice(&raw, src_dt).map_err(|e| ExecError::Backend {
                        context: format!("decode {src_dt} for {phys}"),
                        detail: e.to_string(),
                    })?;
                    encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
                        context: format!("encode {} for {phys}", self.target_dtype),
                        detail: e.to_string(),
                    })?
                }
            }
            BaseWeightStore::Memory(map) => {
                map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?
            }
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
                    let ba: f32 =
                        (0..rank).map(|r| d.up[o * rank + r] * d.down[r * in_f + i]).sum();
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
                    if u == 0.0 {
                        continue;
                    }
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

fn dtype_to_weight_encoding(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(ModelError::Weights(format!("unsupported FLUX.2 activation dtype {other}"))),
    }
}

fn build_checkpoint_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(Flux2Config, MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let cfg = Flux2Config::from_component(comp)
        .map_err(|e| ModelError::Weights(format!("invalid FLUX.2 config: {e}")))?;
    let target_encoding = dtype_to_weight_encoding(target_dtype)?;
    let (mut resolver, mut key_map, mut src_dtypes) =
        (MemoryWeightResolver::new(), BTreeMap::new(), BTreeMap::new());
    for t in &comp.tensors {
        let src_dt = match t.dtype {
            CozyDtype::F32 => DType::F32,
            CozyDtype::F16 => DType::Fp16,
            CozyDtype::BF16 => DType::Bf16,
            _ => continue,
        };
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let canonical = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
        for alias in [t.key.clone(), canonical] {
            if !resolver.contains("model", &alias) {
                resolver
                    .insert_shaped("model", &alias, shape.clone(), target_encoding)
                    .map_err(map_author_err)?;
                key_map.insert(alias.clone(), t.key.clone());
                src_dtypes.insert(alias, src_dt);
            }
        }
        if let Some(prefix) = t.key.strip_suffix(".base_layer.weight") {
            let stripped = format!("{prefix}.weight");
            if !resolver.contains("model", &stripped) {
                resolver
                    .insert_shaped("model", &stripped, shape, target_encoding)
                    .map_err(map_author_err)?;
                key_map.insert(stripped.clone(), t.key.clone());
                src_dtypes.insert(stripped, src_dt);
            }
        }
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(Flux2WeightSource {
        base: BaseWeightStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            key_map,
            src_dtypes,
        },
        target_dtype,
        loras,
    });
    Ok((cfg, resolver, src))
}

// ============================================================================
// Resident Warm Session (`Flux2Session: ModelSession`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PlanCacheKey {
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    use_guidance: bool,
    dtype: DType,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

/// Resident warm FLUX.2 execution session cached by `PluginHost`, backed directly by
/// `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field drop order is safety-critical: `backend` and `shared_vae` MUST drop strictly before `engine`.
pub struct Flux2Session {
    pub config: Flux2Config,
    pub activation_dtype: DType,
    pub resolver: MemoryWeightResolver,
    pub backend: CudaExecBackend,
    pub shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
    pub loras: Arc<RwLock<Arc<LoraSet>>>,
    pub lora_epoch: u64,
    plan_cache: HashMap<PlanCacheKey, (OpGraph, PlanLadder)>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    pub engine: Arc<Engine>,
}

impl Flux2Session {
    /// Construct a new resident session from an authored `WeightByteSource` + `MemoryWeightResolver`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_source(
        engine: Arc<Engine>,
        config: Flux2Config,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
        activation_dtype: DType,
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
            resolver,
            backend,
            shared_vae,
            loras,
            lora_epoch: 0,
            plan_cache: HashMap::new(),
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        }
    }

    /// Construct a deterministic synthetic session (for offline & parity tests).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: Flux2Config,
        seed: u64,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        let (tensors, _) = derive_manifest_from_author_forward(&config)?;
        let encoding = dtype_to_weight_encoding(activation_dtype)?;
        let (mut resolver, mut mem) = (MemoryWeightResolver::new(), BTreeMap::new());
        for (idx, exp) in tensors.iter().enumerate() {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let vals = synthetic_tensor_values(&exp.key, idx, shape.iter().product(), seed);
            resolver
                .insert_shaped("model", &exp.key, shape, encoding)
                .map_err(map_author_err)?;
            mem.insert(
                exp.key.clone(),
                encode_f32_slice(&vals, activation_dtype).map_err(map_author_err)?,
            );
        }
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let source: Arc<dyn WeightByteSource> = Arc::new(Flux2WeightSource {
            base: BaseWeightStore::Memory(mem),
            target_dtype: activation_dtype,
            loras: Arc::clone(&loras),
        });
        Ok(Self::from_source(
            engine,
            config,
            resolver,
            source,
            loras,
            None,
            activation_dtype,
            use_graphs,
        ))
    }

    /// Loaded FLUX.2 transformer configuration.
    #[inline]
    pub fn config(&self) -> &Flux2Config {
        &self.config
    }

    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    #[allow(clippy::too_many_arguments)]
    fn run_velocity_pass(
        &mut self,
        hw_budget: &HardwareBudget,
        img_tokens: usize,
        txt_tokens: usize,
        ref_tokens: usize,
        use_guidance: bool,
        latent_bytes: Vec<u8>,
        text_bytes: Vec<u8>,
        t_sin_bytes: Vec<u8>,
        g_sin_bytes: Option<Vec<u8>>,
        cos_bytes: Vec<u8>,
        sin_bytes: Vec<u8>,
        ref_bytes: Option<Vec<u8>>,
    ) -> Result<Vec<f32>> {
        let dtype = self.activation_dtype;
        let key = PlanCacheKey {
            img_tokens,
            txt_tokens,
            ref_tokens,
            use_guidance,
            dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        if !self.plan_cache.contains_key(&key) {
            let graph = record_flux2_graph(
                &self.config,
                img_tokens,
                txt_tokens,
                ref_tokens,
                use_guidance,
                dtype,
                &self.resolver,
            )
            .map_err(map_author_err)?;
            let ladder = strassen::author::compile_plan_for(&graph, &self.backend, hw_budget)
                .map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }

        let mut ordered = vec![latent_bytes, text_bytes, t_sin_bytes];
        if use_guidance {
            let gb = g_sin_bytes.ok_or_else(|| {
                ModelError::Execution("FLUX.2 guidance pass missing g_sin embedding".into())
            })?;
            ordered.push(gb);
        }
        ordered.push(cos_bytes);
        ordered.push(sin_bytes);
        if ref_tokens > 0 {
            let rb = ref_bytes.ok_or_else(|| {
                ModelError::Execution("FLUX.2 reference pass missing ref_latents".into())
            })?;
            ordered.push(rb);
        }

        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered) {
            input_map.insert(val_id, bytes);
        }
        let out_id = graph.outputs[0];
        let (exec_out, receipt) =
            execute_plan_with_stepdown(&mut self.backend, graph, ladder, &input_map)
                .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        decode_f32_slice(&exec_out.outputs[&out_id], dtype).map_err(map_author_err)
    }
}

impl ModelSession for Flux2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(ref vae) = self.shared_vae {
            out.push(Arc::clone(&vae.engine));
        }
        out
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.backend.drain_and_release_ephemeral();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
        self.shared_vae = None;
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
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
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
// FLUX.2 ModelPlugin Implementation
// ============================================================================

/// Complete `strassen::author` [`ModelPlugin`] for **FLUX.2** (`_/flux-2`: Dev, Klein 9B, Klein 4B).
#[derive(Debug, Clone)]
pub struct Flux2Plugin {
    use_graphs: bool,
}

impl Default for Flux2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Flux2Plugin {
    pub const fn new() -> Self {
        Self { use_graphs: true }
    }

    pub const fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedFlux2Request,
    ) -> Result<ModelOutput> {
        if req.references.is_empty() && req.denoise.is_some_and(|d| d < 1.0) {
            return Err(ModelError::InvalidInput(
                "FLUX.2 `denoise < 1.0` (img2img / upscale) requires an input `image` or reference"
                    .into(),
            ));
        }

        // 1. Decode staged reference images, resolve inherited canvas dimensions, and apply
        //    zero-stretch `EditFrame` crop/outpaint to the primary edit target once up front.
        let mut decoded_refs: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
        let mut bound_refs: Vec<BoundReferenceRecord> = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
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

        let (eff_w, eff_h) = resolve_flux2_canvas_dimensions(
            req.width,
            req.height,
            req.explicit_dimensions,
            req.upscale,
            req.has_edit_target,
            req.edit_frame,
            req.megapixels,
            decoded_refs.first().map(|(w, h, _)| (*w, *h)),
        )
        .map_err(ModelError::InvalidInput)?;

        let mut outpaint_mask: Option<Vec<u8>> = None;
        let interior_preserve =
            is_pure_outpaint(req.edit_frame, &req.prompt_text, decoded_refs.len());
        if !req.upscale
            && (req.has_edit_target || req.edit_frame.is_some())
            && let Some((w0, h0, rgb0)) = decoded_refs.first_mut()
        {
            let effective_frame =
                resolve_effective_edit_frame(req.edit_frame, *w0, *h0, eff_w, eff_h);
            if effective_frame.has_outpaint() && !interior_preserve {
                if let Some(explicit) = req.edit_frame {
                    let (ov_rgb, ov_w, ov_h) = crop_edit_frame_overlap_rgb8(rgb0, *w0, *h0, &explicit)
                        .map_err(ModelError::InvalidInput)?;
                    *w0 = ov_w;
                    *h0 = ov_h;
                    *rgb0 = ov_rgb;
                }
            } else if !effective_frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, eff_w, eff_h) {
                let prepared = strassen_model::apply_primary_edit_frame_rgb(
                    rgb0,
                    (*w0, *h0),
                    (eff_w, eff_h),
                    Some(effective_frame),
                )?;
                if interior_preserve
                    && req.edit_frame.is_some()
                    && outpaint_paste_allowed(
                        prepared.mask_gray.as_deref(),
                        &effective_frame,
                        *w0,
                        *h0,
                        eff_w,
                        eff_h,
                    )
                {
                    outpaint_mask = prepared.mask_gray;
                }
                *w0 = prepared.width;
                *h0 = prepared.height;
                *rgb0 = prepared.rgb;
            }
        }

        let raw_edit_source = if req.has_edit_target && !req.upscale && outpaint_mask.is_some() {
            decoded_refs
                .first()
                .map(|(w, h, rgb)| SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone()))
                .transpose()?
        } else {
            None
        };

        // 2. Inspect loaded session config + sync LoRAs + resolve effective sampling regime.
        let active_lora_slots = ctx
            .weights()
            .resource::<Vec<String>>(ACTIVE_LORA_SLOTS_RESOURCE_KEY);
        let has_turbo_lora = active_lora_slots.as_ref().is_some_and(|slots| {
            slots.iter().any(|name| {
                name == "__composed_view__" || name.to_ascii_lowercase().contains("turbo")
            })
        }) || ctx.weights().has_slot("turbo_lora");

        let ctx_loras = Arc::clone(ctx.loras());
        let (model_cfg, effective_variant_name, act_dtype) = {
            let sess = ctx.ensure_session::<Flux2Session>(self)?;
            let needs_lora_sync = !ctx_loras.is_empty()
                && !Arc::ptr_eq(&*sess.loras.read().unwrap_or_else(|e| e.into_inner()), &ctx_loras);
            if needs_lora_sync {
                sess.set_loras(ctx_loras)?;
            }
            sess.last_residency_modes.clear();
            sess.last_step_downs = 0;
            let cfg = sess.config.clone();
            let vname = if cfg.variant == Flux2Variant::Custom {
                req.variant_name.clone()
            } else {
                Flux2Model::new(cfg.clone()).variant_name()
            };
            (cfg, vname, sess.activation_dtype)
        };

        let (eff_turbo, eff_steps, eff_guidance) = resolve_flux2_effective_sampling(
            &effective_variant_name,
            req.turbo,
            req.steps,
            req.guidance_scale,
            has_turbo_lora,
        );
        let effective_guidance_opt = if model_cfg.guidance_embeds {
            resolve_flux2_guidance_for_variant(
                &effective_variant_name,
                req.explicit_guidance,
                eff_guidance,
            )
            .map_err(ModelError::InvalidInput)?
        } else {
            resolve_flux2_guidance_for_variant(
                &effective_variant_name,
                req.explicit_guidance,
                eff_guidance,
            )
            .map_err(ModelError::InvalidInput)?;
            None
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 3. Encode prompt text embeddings (`[512, 15360|12288|7680]` BF16) BEFORE touching GPU step state.
        let effective_prompt = req.effective_prompt();
        let te_req = flux2_text_encode_request(
            &effective_prompt,
            model_cfg.variant,
            Some(model_cfg.joint_attention_dim as usize),
        );
        let text_out = ctx.text_encoder().encode(&te_req)?;
        let raw_tokens = if text_out.shape.len() == 2 {
            text_out.shape[0]
        } else {
            text_out.token_count.max(1)
        };
        let txt_dim = model_cfg.joint_attention_dim as usize;
        let raw_bf16 = text_out.to_bf16_bytes();
        let expected_raw_bytes = raw_tokens * txt_dim * 2;
        if raw_bf16.len() != expected_raw_bytes {
            return Err(ModelError::TextEncoder(format!(
                "FLUX.2 text embeddings byte len {} != expected [{raw_tokens}, {txt_dim}] BF16 ({expected_raw_bytes})",
                raw_bf16.len()
            )));
        }
        let txt_tokens = DEFAULT_TEXT_TOKEN_BUDGET as usize;
        let row_bytes = txt_dim * 2;
        let copy_rows = raw_tokens.min(txt_tokens);
        let text_bf16 = if raw_tokens == txt_tokens {
            raw_bf16
        } else {
            let mut padded = vec![0u8; txt_tokens * row_bytes];
            padded[..copy_rows * row_bytes].copy_from_slice(&raw_bf16[..copy_rows * row_bytes]);
            padded
        };
        let text_act_bytes = convert_bf16_bytes_to_dtype(&text_bf16, act_dtype)?;
        if ctx.tap_enabled() {
            let mut txt_f32 = text_out.to_f32_vec();
            txt_f32.resize(txt_tokens * txt_dim, 0.0);
            ctx.tap_f32("text.hidden", None, vec![txt_tokens, txt_dim], &txt_f32);
        }

        // 4. Encode reference images (+ optional upscale/img2img start latent) via shared Flux2Vae.
        let dit_engine = Arc::clone(ctx.engine());
        let active_denoise = req.denoise.filter(|&d| d < 1.0);
        let weights = ctx.weights().clone();
        let vae_handle = resolve_image_vae(
            &weights,
            &mut ctx.session_as_mut::<Flux2Session>()?.shared_vae,
            SHARED_FLUX2_VAE_RESOURCE_KEY,
            !decoded_refs.is_empty(),
            "FLUX.2 requires either a shared Flux2Vae resource or a bound `vae`/`model` checkpoint",
            |ck| {
                let vae = Flux2Vae::from_checkpoint(Arc::clone(&dit_engine), ck)
                    .map_err(|e| ModelError::Weights(format!("failed to load Flux2Vae: {e}")))?;
                Ok(SharedFlux2VaeHandle {
                    engine: Arc::clone(&dit_engine),
                    vae: Arc::new(vae),
                })
            },
        )?;

        let (encoded_refs, start_latent_bf16): (Option<EncodedReferences>, Option<Vec<u8>>) =
            if !decoded_refs.is_empty() {
                let vae = vae_handle.as_ref().ok_or_else(|| {
                    ModelError::Weights(
                        "FLUX.2 reference editing requires a bound `vae` / `SharedFlux2VaeHandle`"
                            .into(),
                    )
                })?;
                let enc_ctx = StepCtx::with_engine(Arc::clone(&vae.engine), 64 * 1024 * 1024)?;
                let ref_slices: Vec<(&[u8], u32, u32)> = decoded_refs
                    .iter()
                    .map(|(w, h, rgb)| (rgb.as_slice(), *w, *h))
                    .collect();
                let encoded = vae
                    .vae
                    .encode_references(&enc_ctx, &ref_slices, true)
                    .map_err(|e| ModelError::Weights(format!("FLUX.2 reference VAE encode: {e}")))?;
                let (_ref_f32, ref_stats) =
                    strassen::models::summarize_bf16_latent(&encoded.tokens_bf16);
                if ref_stats.non_finite > 0 {
                    return Err(ModelError::Execution(format!(
                        "FLUX.2 reference latent contains {} non-finite values",
                        ref_stats.non_finite
                    )));
                }
                let start_latent = if active_denoise.is_some() {
                    let (rw, rh, ref0_rgb) = &decoded_refs[0];
                    let canvas_rgb = if *rw == eff_w && *rh == eff_h {
                        ref0_rgb.clone()
                    } else {
                        strassen_model::apply_primary_edit_frame_rgb(
                            ref0_rgb,
                            (*rw, *rh),
                            (eff_w, eff_h),
                            req.edit_frame,
                        )?
                        .rgb
                    };
                    enc_ctx.begin_step();
                    let (toks, _, _) = vae
                        .vae
                        .encode_rgb8_to_tokens(&enc_ctx, &canvas_rgb, eff_w, eff_h)
                        .map_err(|e| {
                            ModelError::Weights(format!("FLUX.2 start-frame VAE encode: {e}"))
                        })?;
                    Some(toks)
                } else {
                    None
                };
                (Some(encoded), start_latent)
            } else {
                (None, None)
            };

        // 5. Build FLUX.2 flow-matching schedule, hardware budget, and 4D RoPE tables.
        let rows_u32 = eff_h / FLUX2_PATCH_PX;
        let cols_u32 = eff_w / FLUX2_PATCH_PX;
        let img_tokens = (rows_u32 as usize) * (cols_u32 as usize);
        let in_channels = model_cfg.in_channels as usize;
        let td = model_cfg.timestep_embed_dim as usize;
        let ref_grids: Vec<(u32, u32)> = encoded_refs
            .as_ref()
            .map_or_else(Vec::new, |e| e.per_ref_grids.clone());
        let ref_tokens: usize = encoded_refs.as_ref().map_or(0, |e| e.total_tokens);
        let ref_act_bytes = encoded_refs
            .as_ref()
            .filter(|e| e.total_tokens > 0)
            .map(|e| convert_bf16_bytes_to_dtype(&e.tokens_bf16, act_dtype))
            .transpose()?;

        let full_sigmas = flux2_schedule(
            eff_steps.max(1),
            img_tokens,
            eff_turbo.then_some(&FLUX2_TURBO_SIGMAS[..]),
        );
        let sigmas = match active_denoise {
            Some(d) => truncate_schedule_for_denoise(&full_sigmas, d)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
            None => full_sigmas,
        };
        let schedule = TimestepSchedule::from_sigmas(sigmas)
            .map_err(|e| ModelError::InvalidInput(format!("invalid FLUX.2 schedule: {e}")))?;
        let actual_steps = schedule.steps().max(1);
        let hw_budget = build_hardware_budget(ctx, actual_steps);
        let tile_cfg = VaeTileConfig::for_vram(hw_budget.effective_cap_bytes());

        let (cos_bytes, sin_bytes) = encode_flux2_rope_tables_f32(
            rows_u32,
            cols_u32,
            txt_tokens as u32,
            &ref_grids,
            model_cfg.attention_head_dim as usize,
        )?;
        let use_guidance = model_cfg.guidance_embeds && effective_guidance_opt.is_some();
        let g_sin_bytes = match effective_guidance_opt.filter(|_| use_guidance) {
            Some(g) => Some(timestep_sinusoidal_bytes(g, td, act_dtype)?),
            None => None,
        };

        // 6. Denoise every requested image through Strassen's `CudaExecBackend` + `OomStepDownRunner`.
        let num_images = req.num_images.max(1);
        let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let (yield_gate, cancel) = (ctx.yield_gate().cloned(), Arc::clone(ctx.cancellation()));

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let noise_bf16 = gaussian_latent_bf16(img_seed, img_tokens * in_channels);
            let init_bf16 = match (start_latent_bf16.as_deref(), active_denoise) {
                (Some(start_bf16), Some(d)) => noise_start_latent_bf16(start_bf16, &noise_bf16, d)
                    .map_err(|e| ModelError::Execution(e.to_string()))?,
                _ => noise_bf16,
            };
            let mut latent_f32 = decode_f32_slice(&init_bf16, DType::Bf16).map_err(map_author_err)?;

            ctx.set_stage("denoising");
            let mut v0_captured: Option<Vec<f32>> = None;
            {
                let _loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
                for step_idx in 0..actual_steps {
                    if ctx.is_cancelled() {
                        return Err(ModelError::Cancelled);
                    }
                    let (sigma_now, sigma_next) = schedule
                        .step_pair(step_idx)
                        .ok_or_else(|| ModelError::Execution(format!("schedule missing step {step_idx}")))?;
                    let latent_bytes = encode_f32_slice(&latent_f32, act_dtype).map_err(map_author_err)?;
                    let t_sin_bytes = timestep_sinusoidal_bytes(sigma_now as f32, td, act_dtype)?;

                    let vel_f32 = {
                        let sess = ctx.session_as_mut::<Flux2Session>()?;
                        sess.run_velocity_pass(
                            &hw_budget,
                            img_tokens,
                            txt_tokens,
                            ref_tokens,
                            use_guidance,
                            latent_bytes,
                            text_act_bytes.clone(),
                            t_sin_bytes,
                            g_sin_bytes.clone(),
                            cos_bytes.clone(),
                            sin_bytes.clone(),
                            ref_act_bytes.clone(),
                        )?
                    };

                    if img_idx == 0 && step_idx == 0 && ctx.tap_enabled() {
                        v0_captured = Some(vel_f32.clone());
                    }
                    let dt = (sigma_next - sigma_now) as f32;
                    for (x, &v) in latent_f32.iter_mut().zip(vel_f32.iter()) {
                        *x += dt * v;
                    }
                    ctx.progress_with_sigma(step_idx + 1, actual_steps, sigma_now);

                    if step_idx + 1 < actual_steps
                        && let Some(ref gate) = yield_gate
                    {
                        let sess = ctx.session_as_mut::<Flux2Session>()?;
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

            if let Some((used, _)) = dit_engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if let Some(v0) = v0_captured {
                ctx.tap_f32(
                    "v.step0",
                    Some(0),
                    vec![img_tokens, model_cfg.out_channels as usize],
                    &v0,
                );
            }
            if img_idx == 0 && ctx.tap_enabled() {
                ctx.tap_f32(
                    "latent.final",
                    Some(actual_steps.saturating_sub(1)),
                    vec![img_tokens, in_channels],
                    &latent_f32,
                );
            }
            denoised_latents.push((img_seed, latent_f32));
        }

        // 7. Decode every denoised latent through `Flux2Vae`, apply masked edit preservation when
        //    outpainting, encode lossless WebP/PNG, and emit.
        let mut artifacts: Vec<ImageArtifact> = Vec::with_capacity(denoised_latents.len());
        let mut final_out_dims = (eff_w, eff_h);
        for (idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
            let (mut rgba8, out_w, out_h) = if let Some(ref vae) = vae_handle {
                let dec_ctx = StepCtx::with_engine(Arc::clone(&vae.engine), 64 * 1024 * 1024)?;
                dec_ctx.begin_step();
                let mut lat_bf16 = Vec::with_capacity(latent_f32.len() * 2);
                for &v in &latent_f32 {
                    lat_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                let decoded = vae
                    .vae
                    .decode_tokens_to_rgba8(&dec_ctx, &lat_bf16, rows_u32, cols_u32, tile_cfg)
                    .map_err(|e| ModelError::Execution(format!("FLUX.2 VAE decode failed: {e}")))?;
                tracing::info!(
                    width = decoded.width,
                    height = decoded.height,
                    seed = img_seed,
                    stats = ?decoded.stats,
                    "FLUX.2 VAE decoded image"
                );
                (decoded.rgba8, decoded.width, decoded.height)
            } else {
                // Offline synthetic CPU fallback when no VAE weights are bound in unit tests.
                let rgb_f32 = synthetic_latent_preview_rgb(&latent_f32, eff_w, eff_h);
                let mut rgba = Vec::with_capacity((eff_w as usize) * (eff_h as usize) * 4);
                let hw = (eff_w as usize) * (eff_h as usize);
                for p in 0..hw {
                    for c in 0..3 {
                        let v = (rgb_f32[c * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0);
                        rgba.push((v * 255.0).round() as u8);
                    }
                    rgba.push(255u8);
                }
                (rgba, eff_w, eff_h)
            };
            final_out_dims = (out_w, out_h);

            if let Some(ref edit_src) = raw_edit_source {
                let (preserved, kept) = preserve_unchanged_rgba8_masked(
                    edit_src,
                    outpaint_mask.as_deref(),
                    rgba8,
                    out_w as usize,
                    out_h as usize,
                    &KeepUnchangedConfig::default(),
                )?;
                tracing::info!(
                    model = "FLUX.2",
                    width = out_w,
                    height = out_h,
                    kept_fraction = kept.fraction,
                    skipped = kept.skipped.as_deref(),
                    "FLUX.2 edit_preserve post-processing complete"
                );
                rgba8 = preserved;
            }

            ctx.set_stage("decoding");
            ctx.progress(idx + 1, num_images as usize);
            let artifact = emit_rgba8_image(
                ctx,
                &rgba8,
                out_w,
                out_h,
                req.output_format,
                Some(img_seed),
                Some(effective_prompt.clone()),
                false,
            )?;
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.echo_input("steps", eff_steps);
        meta_mut.echo_input("guidance", eff_guidance);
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

fn synthetic_latent_preview_rgb(latent_f32: &[f32], width: u32, height: u32) -> Vec<f32> {
    let hw = (width as usize) * (height as usize);
    let mut rgb = vec![0.0_f32; 3 * hw];
    if latent_f32.is_empty() {
        return rgb;
    }
    for p in 0..hw {
        for c in 0..3 {
            let v = latent_f32[(p * 3 + c) % latent_f32.len()];
            rgb[c * hw + p] = v.clamp(-1.0, 1.0);
        }
    }
    rgb
}

fn decode_staged_image_rgb(media: &DeferredStagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let media = match media {
        DeferredStagedMedia::Staged(media) => media,
        DeferredStagedMedia::Unstageable { field, raw } => {
            return Err(ModelError::Schema(SchemaError::UnresolvedStagedMedia {
                field: field.clone(),
                id: raw.clone(),
                expected_kind: MediaKind::Image,
            }));
        }
    };
    strassen_model::decode_staged_image_rgb(media)
}

fn build_hardware_budget(ctx: &RunCtx<'_>, steps: usize) -> HardwareBudget {
    let vram_cap_bytes = ctx
        .invoke_meta()
        .vram_cap_bytes
        .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
    let usable_vram_bytes = ctx
        .weights()
        .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
        .map(|v| *v)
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
        PlanError::InfeasibleFloor { .. } => {
            ModelError::Strassen(strassen::Error::OutOfMemory(err.to_string()))
        }
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_exec_err(err: ExecError) -> ModelError {
    match err {
        ExecError::OutOfMemory {
            location,
            requested_bytes,
            available_bytes,
        } => ModelError::Strassen(strassen::Error::OutOfMemory(format!(
            "{location}: requested {requested_bytes} B > available {available_bytes} B"
        ))),
        ExecError::MissingWeight { .. } => ModelError::Weights(err.to_string()),
        other => ModelError::Execution(other.to_string()),
    }
}

impl ModelPlugin for Flux2Plugin {
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &FLUX2_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let shared_vae = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY);
        let session = if let Some(ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            let comp_name = weights
                .component_name("transformer")
                .or_else(|| weights.component_name("model"))
                .unwrap_or("transformer");
            let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
            let (cfg, resolver, source) = build_checkpoint_source(
                Arc::clone(ckpt),
                comp_name,
                DType::Bf16,
                Arc::clone(&loras),
            )?;
            Flux2Session::from_source(
                engine,
                cfg,
                resolver,
                source,
                loras,
                shared_vae,
                DType::Bf16,
                self.use_graphs,
            )
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<Flux2Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Flux2Config::klein_9b);
            let mut s = Flux2Session::synthetic(
                engine,
                cfg,
                loader.synthetic_seed().unwrap_or(42),
                DType::Bf16,
                self.use_graphs,
            )?;
            s.shared_vae = shared_vae;
            s
        } else {
            return Err(ModelError::Weights(
                "FLUX.2 load_session requires a bound `transformer` or `model` slot".into(),
            ));
        };

        Ok(Box::new(session))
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
        let mut normalized_payload = self.normalize_request(ep, payload)?;
        let (fields, options) = match ep {
            "generate" => {
                let width = take_wire_field(&mut normalized_payload, "generate", "width", &[])?;
                let height = take_wire_field(&mut normalized_payload, "generate", "height", &[])?;
                let provided = normalized_payload
                    .get("num_images")
                    .or_else(|| normalized_payload.get("batch_size"))
                    .is_some();
                let num_images = take_wire_field::<u32>(
                    &mut normalized_payload,
                    "generate",
                    "num_images",
                    &["batch_size"],
                )?;
                if provided && num_images.is_none() {
                    return Err(SchemaError::InvalidType {
                        field: "num_images".into(),
                        message: "expected a count".into(),
                    }
                    .into());
                }
                let num_images = num_images.unwrap_or(1);
                if !(1..=16).contains(&num_images) {
                    return Err(SchemaError::OutOfRangeI64 {
                        field: "num_images".into(),
                        value: num_images.into(),
                        min: 1,
                        max: 16,
                    }
                    .into());
                }
                let turbo = take_wire_field(&mut normalized_payload, "generate", "turbo", &[])?;
                let image = take_wire_field(&mut normalized_payload, "generate", "image", &[])?;
                (
                    GenerateInput::from_wire_value(normalized_payload)?.into_fields(),
                    RenderOptions {
                        width_opt: width,
                        height_opt: height,
                        explicit_turbo_opt: turbo,
                        num_images,
                        image_field: image,
                        ..Default::default()
                    },
                )
            }
            "generate_turbo" => {
                let width =
                    take_wire_field(&mut normalized_payload, "generate_turbo", "width", &[])?;
                let height =
                    take_wire_field(&mut normalized_payload, "generate_turbo", "height", &[])?;
                let steps =
                    take_wire_field(&mut normalized_payload, "generate_turbo", "steps", &[])?;
                let guidance =
                    take_wire_field(&mut normalized_payload, "generate_turbo", "guidance", &[])?;
                let turbo =
                    take_wire_field(&mut normalized_payload, "generate_turbo", "turbo", &[])?;
                let GenerateTurboInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    edit_frame,
                } = GenerateTurboInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt,
                        aspect_ratio,
                        megapixels,
                        seed,
                        steps,
                        guidance,
                        edit_frame,
                    },
                    RenderOptions {
                        width_opt: width,
                        height_opt: height,
                        explicit_turbo_opt: turbo,
                        ..Default::default()
                    },
                )
            }
            "image" => {
                let ImageInputFields {
                    prompt,
                    turbo,
                    aspect_ratio,
                    megapixels,
                    seed,
                    edit_frame,
                } = ImageInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt,
                        aspect_ratio,
                        megapixels: Some(megapixels as f64),
                        seed,
                        steps: None,
                        guidance: None,
                        edit_frame,
                    },
                    RenderOptions {
                        explicit_turbo_opt: Some(turbo),
                        ..Default::default()
                    },
                )
            }
            "upscale" => {
                let UpscaleInputFields {
                    image,
                    megapixels,
                    denoise,
                    seed,
                } = UpscaleInput::from_wire_value(normalized_payload)?.into_fields();
                (
                    GenerateInputFields {
                        prompt: PromptInput::default(),
                        aspect_ratio: None,
                        megapixels: Some(megapixels as f64),
                        seed,
                        steps: None,
                        guidance: None,
                        edit_frame: None,
                    },
                    RenderOptions {
                        denoise_opt: Some(denoise),
                        upscale: true,
                        upscale_image: Some(image),
                        ..Default::default()
                    },
                )
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (expected `generate`, `generate_turbo`, `image`, or `upscale`)",
                    self.spec().id
                )));
            }
        };
        let normalized = normalize_flux2_request(ep, fields, options, meta)?;
        Ok(build_prepared_invocation(normalized, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedFlux2Request>()?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(&format!("references[{i}]"), staged)?;
        }
        if req.denoise.is_some_and(|d| d < 1.0) && req.references.is_empty() {
            return Err(ModelError::InvalidInput(
                "FLUX.2 `denoise < 1.0` (img2img / upscale) requires an input `image` or reference"
                    .into(),
            ));
        }
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = prepared.into_request::<NormalizedFlux2Request>()?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req =
            normalize_flux2_request("generate", inputs.into_fields(), RenderOptions::default(), &meta)?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(&format!("references[{i}]"), ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}
