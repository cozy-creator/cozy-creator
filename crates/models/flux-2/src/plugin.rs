//! Complete Strassen v1 [`ModelPlugin`] implementation for **FLUX.2** (`_/flux-2`:
//! FLUX.2 `[dev]`, FLUX.2 `[klein]` 9B, and FLUX.2 `[klein]` 4B — `cr-406` Wave 1B).
//!
//! Architecture invariants:
//! - Strictly `#![forbid(unsafe_code)]`, ZERO `cozy-runtime`, `sdxl`, or `qwen-image-2`
//!   dependencies.
//! - Every declared entrypoint (`generate`, `generate_turbo`, `image`, `upscale`) parses a
//!   typed `#[derive(ModelInputs)]` contract flattening `cozy_model_catalog::models::flux_2::*`.
//! - Uses Strassen's `DenoiseLoop`, fixed-VA `SlotPool`, `GraphCache`/`GraphKey`,
//!   `StepYieldGate` (`suspend_vmm_plans` / `resume_vmm_plans`), Gaussian `strassen::noise::Noise`,
//!   `strassen_components::vae::Flux2Vae` (`SharedFlux2VaeHandle`), and `strassen_media`
//!   (`EditFrame`, `preserve_unchanged_rgba8_masked`, `encode_image_rgba`).
//! - Emits canonical `cr-420` oracle parity taps (`text.hidden`, `v.step0`, `latent.final`,
//!   `image`) whenever `ctx.tap_enabled()` is active.

#![forbid(unsafe_code)]

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::flux_2::{
    GenerateInput, GenerateTurboInput, ImageInput, SPEC as FLUX2_SPEC, UpscaleInput,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    AspectRatio, ImageArtifact, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec,
    OutputArtifact, PromptInput, SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
#[cfg(any(feature = "cuda", feature = "metal"))]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::diffusion::TimestepSchedule;
use strassen::engine::Engine;
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, RefSegmentMeta};
use strassen::nn::{RopeLayout, RopeTable};
use strassen::noise::Noise;
use strassen::scheduler::{FlowScheduleKind, build_schedule, f32_to_bf16_bits};
#[cfg(any(feature = "cuda", feature = "metal"))]
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::fixture::f32_to_bf16_bytes;
use strassen_components::media::encode_image_rgba;
use strassen_components::schedule::truncate_schedule_for_denoise;
use strassen_components::vae::{
    Flux2Vae, SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle, VaeTileConfig,
};
use strassen_media::aspect::{DEFAULT_IMAGE_MEGAPIXELS, parse_aspect_pair};
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_effective_edit_frame, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgba8_masked,
};
use strassen_media::fit::SizeRule;
use strassen_media::image::{ImageOutputFormat, decode_image_file_rgb};
use strassen_model::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, BoundReferenceRecord, DenoiseConfig, DenoiseLoop, DenoiseStep,
    DenoiseStepOutput, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result, RunCtx, SlotPool, TextEncodeRequest, WeightSlots,
};

use crate::runner::{build_flux2_rope_tables, build_flux2_rope_tables_with_references};
use crate::{
    EncodedReferences, FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE, FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS,
    FLUX2_PATCH_PX, FLUX2_TURBO_DEFAULT_GUIDANCE, FLUX2_TURBO_DEFAULT_STEPS,
    FLUX2_UPSCALE_DEFAULT_DENOISE, Flux2Config, Flux2Model, Flux2StepLayout, Flux2Transformer,
    Flux2Variant, MAX_REFERENCES, MAX_SIDE, MIN_SIDE, SLOT_LATENT_X, SLOT_REF_LATENTS,
    SLOT_TEXT_EMBEDS, UPSCALE_PROMPT, fit_canvas_size, flux2_author_recipe,
    noise_start_latent_bf16,
};

/// Minimum usable GPU VRAM required to keep `AutoencoderKLFlux2` co-resident alongside a warm
/// FLUX.2 DiT (`20 GiB`).
const FLUX2_CORESIDENT_VAE_MIN_VRAM: u64 = 20 * 1024 * 1024 * 1024;
/// Minimum live free VRAM required before VAE encode/decode before evicting DiT VMM weight pages.
const FLUX2_VAE_MIN_FREE_VRAM: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum allowed inference steps for FLUX.2.
const FLUX2_MAX_STEPS: i64 = 100;
/// Diffusers' exact FLUX.2 `[dev]` Mistral-Small-3.2 system message.
pub const FLUX2_DEV_SYSTEM_MESSAGE: &str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation.";
/// Seed XOR salt matching legacy FLUX.2 latent noise derivation.
const FLUX2_NOISE_SEED_SALT: u64 = 0x464c_5558_3200_0001;

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Typed Wire Input Contracts (flattening cozy-model-catalog::models::flux_2)
// ============================================================================

/// Wire input contract for `flux-2/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "FLUX.2 Klein text-to-image and reference editing (defaults to 9B; 4B selectable via `model=`).",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux2GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub negative_prompt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    pub turbo: Option<bool>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
    pub image: Option<Value>,
    #[cozy(alias = "images", alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
}

/// Wire input contract for `flux-2/generate_turbo` (flattens catalog [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "Fast 4-step FLUX.2 Klein generation (defaults to 9B; 4B selectable via `model=`).",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux2GenerateTurboInputs {
    #[cozy(flatten)]
    pub catalog: GenerateTurboInput,
    pub negative_prompt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub turbo: Option<bool>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
    pub image: Option<Value>,
    #[cozy(alias = "images", alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
}

/// Wire input contract for `flux-2/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "FLUX.2 Klein on a canvas: defaults to FLUX.2 Klein 9B (switch to 4B in Models & LoRAs).",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux2ImageInputs {
    #[cozy(flatten)]
    pub catalog: ImageInput,
    pub negative_prompt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    #[cozy(alias = "strength")]
    pub denoise: Option<f64>,
    #[cozy(default = false)]
    pub upscale: bool,
    pub output_format: Option<String>,
    pub image: Option<Value>,
    #[cozy(alias = "images", alias = "reference_images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
}

/// Wire input contract for `flux-2/upscale` (flattens catalog [`UpscaleInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "The picture larger: FLUX.2 Klein edits it at the size asked, Lanczos-upscaled to the canvas both as the reference and, below `denoise`, as the start.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Flux2UpscaleInputs {
    #[cozy(flatten)]
    pub catalog: UpscaleInput,
    #[cozy(staged_media(image), max_items = 10, alias = "instructions")]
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
    #[cozy(default = true)]
    pub upscale: bool,
    pub edit_frame: Option<CatalogEditFrame>,
    pub output_format: Option<String>,
}

// ============================================================================
// FLUX.2 Recipe, Sampling & Text-Encode Helpers
// ============================================================================

/// Noise PRNG selection for FLUX.2 initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flux2NoiseSource {
    /// Legacy xorshift64* + Box-Muller (`Noise::xorshift64star` with `FLUX2_NOISE_SEED_SALT`,
    /// reproducing Cozy 0.28 / `54bf79feb5` saved seeds bit-for-bit).
    #[default]
    Xorshift64Star,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, parity mode).
    TorchCpu,
    /// Explicit SplitMix64 + Box-Muller (`Noise::splitmix64`).
    SplitMix64,
}

/// Default guidance scale for FLUX.2 variants via the authors' recipe table (`cm-003`):
/// - `[klein]` (`4b` / `9b`): `1.0`
/// - `[dev]` Turbo (`turbo == true`): `2.5`
/// - `[dev]` Base (`turbo == false`): `4.0`
pub fn default_flux2_guidance(variant_name: &str, turbo: bool) -> f32 {
    flux2_author_recipe(Flux2Variant::from_variant_name(variant_name), turbo).guidance
}

/// Resolve the effective `guidance` forwarded to `Flux2Transformer` (`cr-356`):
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
/// (or composed adapter view) is active (`cm-003`):
/// - FLUX.2 Klein 9B/4B always uses its distilled 4-step recipe (`turbo = false`).
/// - FLUX.2 `[dev]` runs Turbo (8 steps, guidance 2.5) only when `turbo == true` AND
///   `has_turbo_lora` is `true`; without a Turbo LoRA it falls back to the authors' 28-step /
///   guidance 4.0 trade-off (never 50 steps and never un-adapted 8-step turbo sigmas).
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
    format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

/// Build the canonical [`TextEncodeRequest`] for FLUX.2 (`[dev]` Mistral-Small-3.2 layers
/// `[9, 19, 29]`, `[klein]` 9B/4B Qwen3 layers `[8, 17, 26]`), matching
/// `LlmHiddenStateQuery::flux2` 100%.
pub fn flux2_text_encode_request(
    prompt: &str,
    variant: Flux2Variant,
    expected_hidden_dim_override: Option<usize>,
) -> TextEncodeRequest {
    let (formatted, layers, max_layer, default_dim) = match variant {
        Flux2Variant::Klein4B => (
            format_flux2_klein_prompt(prompt),
            vec![8, 17, 26],
            27usize,
            7680usize,
        ),
        Flux2Variant::Klein9B => (
            format_flux2_klein_prompt(prompt),
            vec![8, 17, 26],
            27usize,
            12288usize,
        ),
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
enum PreparedReferenceMedia {
    Staged(StagedMedia),
    /// Unstageable raw reference (e.g., raw worker filesystem path like `/etc/passwd`)
    /// deferred from `prepare` so `resolve_staged_prepared` emits the canonical `cr-359`
    /// `UnresolvedStagedMedia` (`input_not_staged`) refusal at `Invoke` time without ever
    /// resolving or touching the host filesystem.
    Unstageable { field: String, raw: String },
}

impl PreparedReferenceMedia {
    fn resolve(&mut self, fallback_field: &str, staged: &StagedInputs) -> Result<()> {
        match self {
            Self::Staged(media) => {
                media.resolve(fallback_field, MediaKind::Image, staged)?;
                Ok(())
            }
            Self::Unstageable { field, raw } => Err(ModelError::Schema(
                SchemaError::UnresolvedStagedMedia {
                    field: field.clone(),
                    id: raw.clone(),
                    expected_kind: MediaKind::Image,
                },
            )),
        }
    }
}

#[derive(Debug, Clone)]
struct PreparedReference {
    media: PreparedReferenceMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct NormalizedFlux2Request {
    entrypoint: String,
    variant_name: String,
    prompt_text: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    guidance_scale: f32,
    explicit_guidance: bool,
    seed: u64,
    num_images: u32,
    turbo: bool,
    upscale: bool,
    denoise: Option<f64>,
    has_edit_target: bool,
    references: Vec<PreparedReference>,
    edit_frame: Option<EditFrame>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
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

fn parse_wire_reference_media(field: &str, value: Value) -> Result<PreparedReferenceMedia> {
    match StagedMedia::from_wire_value(field, value) {
        Ok(media) => Ok(PreparedReferenceMedia::Staged(media)),
        Err(SchemaError::InvalidStagedMediaRef {
            field: err_field,
            value: raw,
            reason,
        }) => {
            // Empty/whitespace strings, control characters, and inline `data:` URIs fail
            // immediately at `PrepareRequest`; raw host paths / traversal paths / file URIs
            // are captured as `Unstageable` so `Invoke` refuses them with `input_not_staged`
            // (`cr-359`) without ever consulting the filesystem.
            let lower = raw.to_ascii_lowercase();
            let is_malformed_immediate = raw.is_empty()
                || raw.trim() != raw
                || raw.bytes().any(|b| b == 0 || b.is_ascii_control())
                || lower.starts_with("data:");
            if is_malformed_immediate {
                Err(ModelError::Schema(SchemaError::InvalidStagedMediaRef {
                    field: err_field,
                    value: raw,
                    reason,
                }))
            } else {
                Ok(PreparedReferenceMedia::Unstageable {
                    field: err_field,
                    raw,
                })
            }
        }
        Err(other) => Err(ModelError::Schema(other)),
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
                let media = parse_wire_reference_media(&field, Value::Object(obj))?;
                (is_edit, media)
            }
            other => {
                let media = parse_wire_reference_media(&field, other)?;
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

fn parse_prompt_references(prompt: PromptInput) -> Result<(String, Vec<PreparedReference>)> {
    let text = prompt.text;
    let mut out = Vec::with_capacity(prompt.references.len());
    let mut edit_idx: Option<usize> = None;
    for pref in prompt.references {
        let is_edit = parse_role_is_edit(pref.role.as_deref()).map_err(ModelError::InvalidInput)?;
        if is_edit {
            if edit_idx.is_some() {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                ));
            }
            edit_idx = Some(out.len());
        }
        out.push(PreparedReference {
            media: PreparedReferenceMedia::Staged(pref.media),
            is_edit,
        });
    }
    if out.len() > MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.2 supports at most {MAX_REFERENCES} reference images (got {})",
            out.len()
        )));
    }
    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
    }
    Ok((text, out))
}

fn convert_and_validate_edit_frame(
    raw: Option<CatalogEditFrame>,
) -> Result<Option<EditFrame>> {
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

#[allow(clippy::too_many_arguments)]
fn normalize_flux2_request(
    entrypoint: &str,
    prompt_input: PromptInput,
    negative_prompt: Option<String>,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    seed_opt: Option<u64>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    explicit_turbo_opt: Option<bool>,
    num_images: u32,
    denoise_opt: Option<f64>,
    upscale: bool,
    edit_frame_raw: Option<CatalogEditFrame>,
    output_format_opt: Option<String>,
    image_field: Option<Value>,
    direct_references: Option<Vec<Value>>,
    upscale_image: Option<StagedMedia>,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux2Request> {
    let _ = negative_prompt;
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
            media: PreparedReferenceMedia::Staged(media),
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
    if let Some(raw_refs) = direct_references
        && !raw_refs.is_empty()
    {
        references.extend(parse_direct_reference_values("references", false, raw_refs)?);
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

    let denoise = match denoise_opt {
        Some(d) => {
            if !d.is_finite() || d <= 0.0 || d > 1.0 {
                return Err(ModelError::InvalidInput(format!(
                    "`denoise` ({d}) must be finite and in (0.0, 1.0]"
                )));
            }
            Some(d)
        }
        None if upscale => Some(FLUX2_UPSCALE_DEFAULT_DENOISE),
        None => None,
    };

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "FLUX.2 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let mut adjustments = Vec::new();

    // Owner decision (2026-12-16) / cm-003:
    // - FLUX.2 Klein 9B & 4B are already step- and guidance-distilled to 4 steps at guidance 1.0
    //   (no turbo mode; explicit `turbo: false` is ignored with one warning).
    // - FLUX.2 [dev] runs Turbo (8 steps, guidance 2.5) by default whenever turbo_lora is bound;
    //   explicit `turbo: false` runs the authors' 28-step trade-off at guidance 4.0.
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
    let steps = match steps_opt {
        Some(s) => {
            if !(1..=FLUX2_MAX_STEPS).contains(&s) {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..={FLUX2_MAX_STEPS}"
                )));
            }
            s as usize
        }
        None => recipe.steps,
    };

    let explicit_guidance = guidance_opt.is_some();
    let guidance_scale = match guidance_opt {
        Some(g) => {
            if !g.is_finite() || !(0.0..=50.0).contains(&g) {
                return Err(ModelError::InvalidInput(format!(
                    "`guidance` ({g}) must be finite and in 0.0..=50.0"
                )));
            }
            g as f32
        }
        None => recipe.guidance,
    };

    // Fail loudly at prepare time if Klein distilled was given an explicit non-1.0 guidance.
    resolve_flux2_guidance_for_variant(&variant_name, explicit_guidance, guidance_scale)
        .map_err(ModelError::InvalidInput)?;

    let target_mp = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
    if !target_mp.is_finite() || target_mp <= 0.0 {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({target_mp}) must be positive"
        )));
    }
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let (ar_w, ar_h, _notes) = fit_canvas_size(rw, rh, target_mp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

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

    let seed = seed_opt.unwrap_or(42);
    let aspect_ratio_str = aspect_ratio.map(|a| a.as_str().to_owned());

    Ok(NormalizedFlux2Request {
        entrypoint: entrypoint.to_owned(),
        variant_name,
        prompt_text,
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels,
        explicit_dimensions,
        steps,
        guidance_scale,
        explicit_guidance,
        seed,
        num_images: num_images.max(1),
        turbo,
        upscale,
        denoise,
        has_edit_target,
        references,
        edit_frame,
        output_format,
        adjustments,
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let per_ref = u64::from(width.div_ceil(FLUX2_PATCH_PX))
        .saturating_mul(u64::from(height.div_ceil(FLUX2_PATCH_PX)));
    per_ref
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

fn build_prepared_invocation(
    req: NormalizedFlux2Request,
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
        lora_activations,
        session_key_tags: BTreeMap::new(),
    }
}

fn consume_generate_inputs(
    inputs: Flux2GenerateInputs,
    explicit_turbo_opt: Option<bool>,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux2Request> {
    let Flux2GenerateInputsFields {
        catalog,
        negative_prompt,
        width,
        height,
        num_images,
        turbo,
        denoise,
        upscale,
        output_format,
        image,
        references,
    } = inputs.into_fields();
    let cozy_model_catalog::models::flux_2::GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        guidance,
        steps,
        edit_frame,
    } = catalog.into_fields();
    normalize_flux2_request(
        "generate",
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        explicit_turbo_opt.or(turbo),
        num_images,
        denoise,
        upscale,
        edit_frame,
        output_format,
        image,
        references,
        None,
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: Flux2GenerateTurboInputs,
    explicit_turbo_opt: Option<bool>,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux2Request> {
    let Flux2GenerateTurboInputsFields {
        catalog,
        negative_prompt,
        width,
        height,
        num_images,
        steps,
        guidance,
        turbo,
        denoise,
        upscale,
        output_format,
        image,
        references,
    } = inputs.into_fields();
    let cozy_model_catalog::models::flux_2::GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
    } = catalog.into_fields();
    normalize_flux2_request(
        "generate_turbo",
        prompt,
        negative_prompt,
        aspect_ratio,
        megapixels,
        width,
        height,
        seed,
        steps,
        guidance,
        explicit_turbo_opt.or(turbo),
        num_images,
        denoise,
        upscale,
        edit_frame,
        output_format,
        image,
        references,
        None,
        meta,
    )
}

fn consume_image_inputs(
    inputs: Flux2ImageInputs,
    explicit_turbo_opt: Option<bool>,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux2Request> {
    let Flux2ImageInputsFields {
        catalog,
        negative_prompt,
        width,
        height,
        num_images,
        steps,
        guidance,
        denoise,
        upscale,
        output_format,
        image,
        references,
    } = inputs.into_fields();
    let cozy_model_catalog::models::flux_2::ImageInputFields {
        instructions,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
    } = catalog.into_fields();
    normalize_flux2_request(
        "image",
        instructions,
        negative_prompt,
        aspect_ratio,
        Some(megapixels as f64),
        width,
        height,
        seed,
        steps,
        guidance,
        explicit_turbo_opt.or(Some(turbo)),
        num_images,
        denoise,
        upscale,
        edit_frame,
        output_format,
        image,
        references,
        None,
        meta,
    )
}

fn consume_upscale_inputs(
    inputs: Flux2UpscaleInputs,
    explicit_turbo_opt: Option<bool>,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux2Request> {
    let Flux2UpscaleInputsFields {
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
        upscale,
        edit_frame,
        output_format,
    } = inputs.into_fields();
    let cozy_model_catalog::models::flux_2::UpscaleInputFields {
        image,
        megapixels,
        denoise,
        seed,
    } = catalog.into_fields();
    normalize_flux2_request(
        "upscale",
        prompt.unwrap_or_default(),
        negative_prompt,
        aspect_ratio,
        Some(megapixels as f64),
        width,
        height,
        seed,
        steps,
        guidance,
        explicit_turbo_opt.or(turbo),
        num_images,
        Some(denoise),
        upscale,
        edit_frame,
        output_format,
        None,
        None,
        Some(image),
        meta,
    )
}

// ============================================================================
// Resident Warm Session (`Flux2Session: ModelSession`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct Flux2RopeCacheKey {
    width: u32,
    height: u32,
    txt_tokens: usize,
    ref_grids: Vec<(u32, u32)>,
    head_dim: usize,
}

/// Resident warm FLUX.2 execution session cached by `PluginHost`.
///
/// Field drop order is safety-critical: GPU buffers, captured CUDA graphs, and VMM-backed
/// transformer weights MUST drop strictly before `engine`.
pub struct Flux2Session {
    graph: StepGraph,
    graph_cache: GraphCache<()>,
    slots: SlotPool,
    rope_cache: Option<(Flux2RopeCacheKey, RopeTable)>,
    transformer: Flux2Transformer,
    shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
    loras: Arc<LoraSet>,
    lora_epoch: u64,
    instance_id: u64,
    use_graphs: bool,
    engine: Arc<Engine>,
}

impl Flux2Session {
    /// Construct a new resident session directly from an already-loaded [`Flux2Transformer`].
    pub fn from_transformer(
        engine: Arc<Engine>,
        transformer: Flux2Transformer,
        shared_vae: Option<Arc<SharedFlux2VaeHandle>>,
    ) -> Self {
        let use_graphs = engine.is_cuda();
        Self {
            graph: StepGraph::new(use_graphs),
            graph_cache: GraphCache::new(8),
            slots: SlotPool::new(),
            rope_cache: None,
            transformer,
            shared_vae,
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            use_graphs,
            engine,
        }
    }

    /// Loaded FLUX.2 transformer configuration.
    pub fn config(&self) -> &Flux2Config {
        &self.transformer.config
    }

    fn clear_graphs(&mut self) {
        let _ = self.engine.sync_compute();
        self.graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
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
        self.loras = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
        self.slots.clear();
        self.rope_cache = None;
        self.engine.release_ephemeral_buffers();
        if let Some(vae) = self.shared_vae.take() {
            vae.engine.release_ephemeral_buffers();
            drop(vae);
        }
    }

    fn demote(&mut self) {
        self.release_scratch();
        let _ = self.engine.reclaim_own_vmm_weights();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// FLUX.2 ModelPlugin Implementation
// ============================================================================

/// Complete Strassen v1 [`ModelPlugin`] for **FLUX.2** (`_/flux-2`: Dev, Klein 9B, Klein 4B).
#[derive(Debug, Clone)]
pub struct Flux2Plugin {
    noise_source: Flux2NoiseSource,
}

impl Default for Flux2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Flux2Plugin {
    /// Construct the canonical FLUX.2 plugin (`Flux2NoiseSource::Xorshift64Star` default for
    /// Cozy 0.28 / `54bf79feb5` saved-seed continuity).
    pub const fn new() -> Self {
        Self {
            noise_source: Flux2NoiseSource::Xorshift64Star,
        }
    }

    /// Select an explicit initial-latent PRNG source (`Xorshift64Star`, `TorchCpu`, or `SplitMix64`).
    pub const fn with_noise_source(mut self, source: Flux2NoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    fn sample_latent_noise_bf16(&self, seed: u64, elems: usize) -> Vec<u8> {
        let mut noise = match self.noise_source {
            Flux2NoiseSource::Xorshift64Star => Noise::xorshift64star(seed ^ FLUX2_NOISE_SEED_SALT),
            Flux2NoiseSource::TorchCpu => Noise::torch_cpu(seed),
            Flux2NoiseSource::SplitMix64 => Noise::splitmix64(seed ^ FLUX2_NOISE_SEED_SALT),
        };
        let vals = noise.randn_f32(elems);
        f32_to_bf16_bytes(&vals)
    }

    fn resolve_vae_handle(
        session_vae: &mut Option<Arc<SharedFlux2VaeHandle>>,
        weights: &WeightSlots,
        dit_engine: &Arc<Engine>,
    ) -> Result<Arc<SharedFlux2VaeHandle>> {
        if let Some(shared) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            *session_vae = Some(Arc::clone(&shared));
            return Ok(shared);
        }
        if let Some(existing) = session_vae.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let vae_ck = weights
            .checkpoint("vae")
            .or_else(|| weights.checkpoint("model"))
            .or_else(|| weights.checkpoint("transformer"))
            .ok_or_else(|| {
                ModelError::Weights(
                    "FLUX.2 requires either a shared Flux2Vae resource or a bound `vae`/`model` checkpoint".into(),
                )
            })?;
        let vae_engine = Arc::clone(dit_engine);
        let vae = Flux2Vae::from_checkpoint(Arc::clone(&vae_engine), Arc::clone(vae_ck))
            .map_err(|e| ModelError::Weights(format!("failed to load Flux2Vae: {e}")))?;
        let handle = Arc::new(SharedFlux2VaeHandle {
            engine: vae_engine,
            vae: Arc::new(vae),
        });
        *session_vae = Some(Arc::clone(&handle));
        Ok(handle)
    }

    fn trim_dit_for_vae_if_tight(dit_engine: &Arc<Engine>) {
        dit_engine.release_ephemeral_buffers();
        let tight_budget = dit_engine.vram_budget_bytes() > 0
            && dit_engine.vram_budget_bytes() < FLUX2_CORESIDENT_VAE_MIN_VRAM;
        let low_free = dit_engine
            .mem_info()
            .is_some_and(|(used, total)| total.saturating_sub(used) < FLUX2_VAE_MIN_FREE_VRAM);
        if tight_budget || low_free {
            let _ = dit_engine.release_cudnn_scratch();
            let _ = dit_engine.reclaim_own_vmm_weights();
        }
    }

    fn build_rope_for_geometry(
        ctx: &StepCtx,
        width: u32,
        height: u32,
        txt_tokens: usize,
        ref_grids: &[(u32, u32)],
        head_dim: usize,
    ) -> Result<RopeTable> {
        let rows = height / FLUX2_PATCH_PX;
        let cols = width / FLUX2_PATCH_PX;
        let (cos_host, sin_host) = if ref_grids.is_empty() {
            build_flux2_rope_tables(rows, cols, txt_tokens as u32)
        } else {
            build_flux2_rope_tables_with_references(rows, cols, txt_tokens as u32, ref_grids)
        };
        let ref_tokens: usize = ref_grids
            .iter()
            .map(|&(r, c)| (r as usize) * (c as usize))
            .sum();
        let s_total = txt_tokens + (rows as usize) * (cols as usize) + ref_tokens;
        let half = head_dim / 2;
        Ok(RopeTable::from_cos_sin(
            ctx.from_host_f32(&cos_host, [s_total, half])?,
            ctx.from_host_f32(&sin_host, [s_total, half])?,
            head_dim,
            RopeLayout::Interleaved,
        )?)
    }

    fn require_session_mut<'a>(ctx: &'a mut RunCtx<'_>) -> Result<&'a mut Flux2Session> {
        ctx.session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<Flux2Session>())
            .ok_or_else(|| {
                ModelError::Execution(
                    "FLUX.2 requires a resident Flux2Session attached to RunCtx".into(),
                )
            })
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
        if !req.upscale
            && (req.has_edit_target || req.edit_frame.is_some())
            && let Some((w0, h0, rgb0)) = decoded_refs.first_mut()
        {
            let effective_frame =
                resolve_effective_edit_frame(req.edit_frame, *w0, *h0, eff_w, eff_h);
            if !effective_frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, eff_w, eff_h) {
                let prepared = prepare_edit_frame(rgb0, *w0, *h0, &effective_frame, eff_w, eff_h)
                    .map_err(ModelError::InvalidInput)?;
                if req.edit_frame.is_some()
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
                .map(|(w, h, rgb)| {
                    SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone())
                })
                .transpose()?
        } else {
            None
        };

        // 2. Inspect loaded session config + active LoRA slots to resolve effective sampling regime.
        let active_lora_slots = ctx
            .weights()
            .resource::<Vec<String>>(ACTIVE_LORA_SLOTS_RESOURCE_KEY);
        let has_turbo_lora = active_lora_slots.as_ref().is_some_and(|slots| {
            slots.iter().any(|name| {
                name == "__composed_view__" || name.to_ascii_lowercase().contains("turbo")
            })
        }) || ctx.weights().has_slot("turbo_lora");

        let (model_cfg, effective_variant_name, dit_dominant_lane, session_loras, session_lora_epoch, session_instance_id, use_graphs) = {
            let sess = Self::require_session_mut(ctx)?;
            let cfg = sess.transformer.config.clone();
            let vname = if cfg.variant == Flux2Variant::Custom {
                req.variant_name.clone()
            } else {
                Flux2Model::new(cfg.clone()).variant_name()
            };
            (
                cfg,
                vname,
                sess.transformer.manifest.dominant_lane(),
                Arc::clone(&sess.loras),
                sess.lora_epoch,
                sess.instance_id,
                sess.use_graphs,
            )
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
        // Fit to exact 512 tokens matching Diffusers & `54bf79feb5:flux2_app.rs:84` (`fit_seq_len`).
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
        if ctx.tap_enabled() {
            let mut txt_f32 = text_out.to_f32_vec();
            txt_f32.resize(txt_tokens * txt_dim, 0.0);
            ctx.tap_f32("text.hidden", None, vec![txt_tokens, txt_dim], &txt_f32);
        }

        // 4. Configure `StepCtx` with live attention policy, quant policy, LoRAs, and cancellation.
        let dit_engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let dit_lane = quant_policy.resolve_lane("", dit_dominant_lane, dit_engine.arch());
        let mut attn_policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            dit_engine.arch(),
            dit_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, dit_engine.arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);
        let effective_loras = if ctx.loras().is_empty() {
            session_loras
        } else {
            Arc::clone(ctx.loras())
        };
        let cancel_tok = Arc::clone(ctx.cancellation());
        {
            let step_ctx = ctx.step_ctx_mut();
            step_ctx.replace_quant_policy(quant_policy);
            step_ctx.replace_attn_policy(attn_policy);
            step_ctx.set_loras(Arc::clone(&effective_loras));
            step_ctx.set_cancel(cancel_tok);
            step_ctx.begin_step();
        }

        // 5. Encode reference images (+ optional upscale/img2img start latent) via shared Flux2Vae.
        let active_denoise = req.denoise.filter(|&d| d < 1.0);
        let vae_handle = if !decoded_refs.is_empty()
            || ctx
                .weights()
                .resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
                .is_some()
            || ctx.weights().has_slot("vae")
            || ctx.weights().has_slot("model")
        {
            let weights_clone = ctx.weights().clone();
            let sess = Self::require_session_mut(ctx)?;
            Some(Self::resolve_vae_handle(
                &mut sess.shared_vae,
                &weights_clone,
                &dit_engine,
            )?)
        } else {
            None
        };

        let (encoded_refs, start_latent_bf16): (Option<EncodedReferences>, Option<Vec<u8>>) =
            if !decoded_refs.is_empty() {
                let vae = vae_handle.as_ref().ok_or_else(|| {
                    ModelError::Weights(
                        "FLUX.2 reference editing requires a bound `vae` / `SharedFlux2VaeHandle`"
                            .into(),
                    )
                })?;
                Self::trim_dit_for_vae_if_tight(&dit_engine);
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
                    strassen::internal::tensor::summarize_bf16_latent(&encoded.tokens_bf16);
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
                        let eff_frame = resolve_effective_edit_frame(
                            req.edit_frame,
                            *rw,
                            *rh,
                            eff_w,
                            eff_h,
                        );
                        prepare_edit_frame(ref0_rgb, *rw, *rh, &eff_frame, eff_w, eff_h)
                            .map_err(ModelError::InvalidInput)?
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
                vae.engine.release_ephemeral_buffers();
                (Some(encoded), start_latent)
            } else {
                (None, None)
            };

        // 6. Prepare fixed-VA `SlotPool` + 4D RoPE layout on the warm `Flux2Session`.
        let rows_u32 = eff_h / FLUX2_PATCH_PX;
        let cols_u32 = eff_w / FLUX2_PATCH_PX;
        let img_tokens = (rows_u32 as usize) * (cols_u32 as usize);
        let in_channels = model_cfg.in_channels as usize;
        let ref_grids: Vec<(u32, u32)> = encoded_refs
            .as_ref()
            .map_or_else(Vec::new, |e| e.per_ref_grids.clone());
        let ref_tokens: usize = encoded_refs.as_ref().map_or(0, |e| e.total_tokens);

        let rope_key = Flux2RopeCacheKey {
            width: eff_w,
            height: eff_h,
            txt_tokens,
            ref_grids: ref_grids.clone(),
            head_dim: model_cfg.attention_head_dim as usize,
        };

        let (layout, warm_slots, graph_cache) = {
            let (step_ctx, sess_opt) = ctx.step_ctx_and_session_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<Flux2Session>())
                .ok_or_else(|| {
                    ModelError::Execution("FLUX.2 requires Flux2Session attached".into())
                })?;
            let mut rope_reallocated = false;
            let rope = if let Some((cached_key, cached_rope)) = sess.rope_cache.as_ref()
                && cached_key == &rope_key
            {
                cached_rope.clone()
            } else {
                let built = Self::build_rope_for_geometry(
                    step_ctx,
                    eff_w,
                    eff_h,
                    txt_tokens,
                    &ref_grids,
                    model_cfg.attention_head_dim as usize,
                )?;
                sess.rope_cache = Some((rope_key, built.clone()));
                rope_reallocated = true;
                built
            };
            let (layout, any_reallocated) = Flux2StepLayout::prepare(
                &mut sess.slots,
                step_ctx,
                &model_cfg,
                img_tokens,
                ref_tokens,
                txt_tokens,
                false,
                rope,
            )?;
            if any_reallocated || rope_reallocated {
                sess.clear_graphs();
            }
            if let Some(mut txt_slot) = sess.slots.get(SLOT_TEXT_EMBEDS).cloned() {
                step_ctx.upload_bf16_into(&mut txt_slot, &text_bf16)?;
            }
            if let (Some(enc_refs), Some(mut ref_slot)) =
                (encoded_refs.as_ref(), sess.slots.get(SLOT_REF_LATENTS).cloned())
            {
                step_ctx.upload_bf16_into(&mut ref_slot, &enc_refs.tokens_bf16)?;
            }
            let slots_taken = std::mem::take(&mut sess.slots);
            let cache_taken = std::mem::replace(&mut sess.graph_cache, GraphCache::new(8));
            (layout, slots_taken, cache_taken)
        };

        dit_engine.set_planned_denoise_steps(Some(eff_steps.max(1)));

        // 7. Build FLUX.2 flow-matching schedule (Turbo 8-step vs Empirical Mu-shifted, truncated
        //    when `denoise < 1.0`).
        let full_sigmas = build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens: img_tokens,
                turbo: eff_turbo,
            },
            eff_steps.max(1),
        );
        let sigmas = match active_denoise {
            Some(d) => truncate_schedule_for_denoise(&full_sigmas, d)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
            None => full_sigmas,
        };
        let actual_steps = sigmas.len().saturating_sub(1).max(1);
        let schedule = TimestepSchedule::from_sigmas(sigmas.clone())
            .map_err(|e| ModelError::InvalidInput(format!("invalid FLUX.2 schedule: {e}")))?;

        let mut denoiser = DenoiseLoop::new(DenoiseConfig::default())
            .with_slots(warm_slots)
            .with_graph_cache(&graph_cache);

        let num_images = req.num_images.max(1);
        let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;

        let batch_result: Result<()> = (|| {
            for img_idx in 0..num_images {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }
                let img_seed = req.seed.wrapping_add(u64::from(img_idx));
                let noise_bf16 =
                    self.sample_latent_noise_bf16(img_seed, img_tokens * in_channels);
                let init_bf16 = match (start_latent_bf16.as_deref(), active_denoise) {
                    (Some(start_bf16), Some(d)) => {
                        noise_start_latent_bf16(start_bf16, &noise_bf16, d)
                            .map_err(|e| ModelError::Execution(e.to_string()))?
                    }
                    _ => noise_bf16,
                };
                if let Some(mut lat_slot) = denoiser.slots().get(SLOT_LATENT_X).cloned() {
                    ctx.step_ctx().upload_bf16_into(&mut lat_slot, &init_bf16)?;
                }

                ctx.set_stage("denoising");
                let _plan_guard = dit_engine.denoise_plan_guard();
                let loras_for_resume = Arc::clone(&effective_loras);
                let last_step_completed = Cell::new(0usize);
                let mut v0_captured: Option<Vec<f32>> = None;

                let key_fn = move |step: &DenoiseStep| {
                    let tag = if eff_turbo { "turbo" } else { "base" };
                    let mut segs = vec![
                        RefSegmentMeta {
                            role_tag: 1,
                            token_len: txt_tokens,
                            start_offset: 0,
                        },
                        RefSegmentMeta {
                            role_tag: 2,
                            token_len: img_tokens,
                            start_offset: txt_tokens,
                        },
                    ];
                    if ref_tokens > 0 {
                        segs.push(RefSegmentMeta {
                            role_tag: 3,
                            token_len: ref_tokens,
                            start_offset: txt_tokens + img_tokens,
                        });
                    }
                    let regime = ExecutionRegime::new(tag).with_segments(segs);
                    GraphKey::builder(0, 0)
                        .model_instance_id(session_instance_id)
                        .regime(&regime)
                        .lora_epoch(session_lora_epoch)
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
                            .and_then(|s| s.as_any_mut().downcast_mut::<Flux2Session>())
                        {
                            sess.transformer.suspend_vmm_plans();
                        }
                        Ok(eng.reclaim_own_vmm_weights() as u64)
                    },
                    |c| {
                        let allow_plan_activate = !use_graphs || last_step_completed.get() >= 1;
                        if let Some(sess) = c
                            .session_mut()
                            .and_then(|s| s.as_any_mut().downcast_mut::<Flux2Session>())
                        {
                            sess.transformer
                                .resume_vmm_plans(&loras_for_resume, allow_plan_activate)?;
                        }
                        Ok(())
                    },
                    |c, slots, step| {
                        let t_now = step.sigma_now as f32;
                        let dt = (step.sigma_next - step.sigma_now) as f32;
                        let capture_v0 = c.tap_enabled() && img_idx == 0 && step.step_index == 0;
                        let v0 = {
                            let (step_ctx, sess_opt) = c.step_ctx_and_session_mut();
                            let sess = sess_opt
                                .and_then(|s| s.as_any_mut().downcast_mut::<Flux2Session>())
                                .ok_or_else(|| {
                                    ModelError::Execution(
                                        "Flux2Session missing during denoise step".into(),
                                    )
                                })?;
                            let graphs = sess.use_graphs.then_some(&mut sess.graph);
                            sess.transformer.denoise_step_slots(
                                step_ctx,
                                slots,
                                &layout,
                                graphs,
                                t_now,
                                effective_guidance_opt,
                                dt,
                                step.step_index,
                                actual_steps,
                                capture_v0,
                            )?
                        };
                        if let Some(v) = v0 {
                            v0_captured = Some(v);
                        }
                        last_step_completed.set(step.step_index);
                        Ok(DenoiseStepOutput::default())
                    },
                )?;
                drop(_plan_guard);
                dit_engine.sync_compute()?;

                peak_vram_bytes = peak_vram_bytes
                    .max(ctx.step_ctx().telemetry().scratch_high_water_bytes as u64);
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

                let lat_slot = denoiser.slots().get(SLOT_LATENT_X).ok_or_else(|| {
                    ModelError::Execution("FLUX.2 SlotPool missing latent_x after denoise".into())
                })?;
                let latent_f32 = ctx.step_ctx().to_host_f32(lat_slot)?;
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
            Ok(())
        })();

        // Always return fixed-VA `SlotPool` and `GraphCache` to `Flux2Session`!
        let reclaimed_slots = denoiser.into_slots();
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<Flux2Session>())
        {
            sess.slots = reclaimed_slots;
            sess.graph_cache = graph_cache;
        }
        batch_result?;

        // 8. Decode every denoised latent through `Flux2Vae`, apply masked edit preservation when
        //    outpainting, encode lossless WebP/PNG, and emit!
        Self::trim_dit_for_vae_if_tight(&dit_engine);
        let tile_cfg = VaeTileConfig::full();
        let media_fmt = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };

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
                vae.engine.release_ephemeral_buffers();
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

            if idx == 0 && ctx.tap_enabled() {
                let img_f32: Vec<f32> = rgba8.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32(
                    "image",
                    None,
                    vec![out_h as usize, out_w as usize, 4],
                    &img_f32,
                );
                let mut rgb8 = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
                for px in rgba8.as_chunks::<4>().0 {
                    rgb8.extend_from_slice(&px[..3]);
                }
                ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
            }

            let encoded_bytes = encode_image_rgba(&rgba8, out_w, out_h, media_fmt)
                .map_err(|e| ModelError::Execution(format!("FLUX.2 image encode failed: {e}")))?;
            ctx.set_stage("decoding");
            ctx.progress(idx + 1, num_images as usize);
            let artifact = ctx.emit_image(
                encoded_bytes,
                req.output_format,
                out_w,
                out_h,
                Some(img_seed),
                Some(effective_prompt.clone()),
            )?;
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.steps = eff_steps;
        meta_mut.guidance_scale = eff_guidance;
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

fn decode_staged_image_rgb(media: &PreparedReferenceMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let media = match media {
        PreparedReferenceMedia::Staged(media) => media,
        PreparedReferenceMedia::Unstageable { field, raw } => {
            return Err(ModelError::Schema(SchemaError::UnresolvedStagedMedia {
                field: field.clone(),
                id: raw.clone(),
                expected_kind: MediaKind::Image,
            }));
        }
    };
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
    let (w, h, rgb) = decode_image_file_rgb(path).map_err(|e| {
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

impl ModelPlugin for Flux2Plugin {
    type Inputs = Flux2GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &FLUX2_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "generate" => Some(Flux2GenerateInputs::FIELDS),
            "generate_turbo" => Some(Flux2GenerateTurboInputs::FIELDS),
            "image" => Some(Flux2ImageInputs::FIELDS),
            "upscale" => Some(Flux2UpscaleInputs::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let transformer = if let Some(ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            #[cfg(any(feature = "cuda", feature = "metal"))]
            {
                let comp_name = weights
                    .component_name("transformer")
                    .or_else(|| weights.component_name("model"))
                    .unwrap_or("transformer");
                let dit_comp = ckpt
                    .component(comp_name)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let dit_cfg = Flux2Config::from_component(dit_comp)
                    .map_err(|e| ModelError::Weights(format!("invalid FLUX.2 config: {e}")))?;
                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(ckpt),
                    comp_name,
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                Flux2Transformer::load(dit_cfg, &loader)?
            }
            #[cfg(not(any(feature = "cuda", feature = "metal")))]
            {
                let _ = ckpt;
                return Err(ModelError::Execution(
                    "FLUX.2 live checkpoint loading requires a CUDA or Metal build (`--features cuda`)"
                        .into(),
                ));
            }
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<Flux2Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Flux2Config::klein_9b);
            Flux2Transformer::load(cfg, loader)?
        } else {
            return Err(ModelError::Weights(
                "FLUX.2 load_session requires a bound `transformer` or `model` slot".into(),
            ));
        };

        let shared_vae = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY);
        Ok(Box::new(Flux2Session::from_transformer(
            engine,
            transformer,
            shared_vae,
        )))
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
        let normalized_payload = if payload.is_null() {
            json!({})
        } else {
            payload
        };
        let explicit_turbo_opt = normalized_payload
            .as_object()
            .and_then(|obj| obj.get("turbo"))
            .and_then(Value::as_bool);

        if let Some(obj) = normalized_payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(ep), k)?;
            }
        }

        let normalized = match ep {
            "generate" => {
                let inputs = Flux2GenerateInputs::from_wire_value(normalized_payload)?;
                consume_generate_inputs(inputs, explicit_turbo_opt, meta)?
            }
            "generate_turbo" => {
                let inputs = Flux2GenerateTurboInputs::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(inputs, explicit_turbo_opt, meta)?
            }
            "image" => {
                let inputs = Flux2ImageInputs::from_wire_value(normalized_payload)?;
                consume_image_inputs(inputs, explicit_turbo_opt, meta)?
            }
            "upscale" => {
                let inputs = Flux2UpscaleInputs::from_wire_value(normalized_payload)?;
                consume_upscale_inputs(inputs, explicit_turbo_opt, meta)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (expected `generate`, `generate_turbo`, `image`, or `upscale`)",
                    self.spec().id
                )));
            }
        };

        Ok(build_prepared_invocation(normalized, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedFlux2Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput("FLUX.2 received mismatched prepared request type".into())
            })?;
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
        let req = *prepared
            .request
            .downcast::<NormalizedFlux2Request>()
            .map_err(|_| {
                ModelError::InvalidInput("FLUX.2 received mismatched prepared request type".into())
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, None, &meta)?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Comprehensive FLUX.2 Plugin Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::ResolvedStagedMedia;
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch, StepYieldGate};
    use strassen_components::fixture::bf16_bytes_to_f32;
    use strassen_model::{
        ACTIVE_LORA_SLOTS_RESOURCE_KEY, LocalRunHarness, ModelPlugin, PrepareMeta,
        TextEncodeOutput, TextEncodeRequest, TextEncoderService, compare_against_oracle,
    };

    use super::*;
    use crate::{Flux2Config, Flux2Transformer, Flux2Variant, gaussian_latent_bf16};

    struct SyntheticFlux2TextEncoder {
        seq_len: usize,
        hidden_dim: usize,
    }

    impl TextEncoderService for SyntheticFlux2TextEncoder {
        fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
            let mut noise = Noise::torch_cpu(req.prompt.len() as u64 ^ 0x55AA);
            let vals = noise.randn_f32(self.seq_len * self.hidden_dim);
            Ok(TextEncodeOutput {
                hidden_states: vals,
                hidden_states_bf16: None,
                shape: vec![self.seq_len, self.hidden_dim],
                attention_mask: None,
                image_pad_mask: None,
                pooled: None,
                token_count: self.seq_len,
            })
        }
    }

    fn tiny_flux2_config(guidance_embeds: bool) -> Flux2Config {
        Flux2Config {
            variant: Flux2Variant::Custom,
            in_channels: 16,
            out_channels: 16,
            num_layers: 1,
            num_single_layers: 1,
            attention_head_dim: 128,
            num_attention_heads: 1,
            joint_attention_dim: 32,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            guidance_embeds,
        }
    }

    fn synthetic_flux2_session(guidance_embeds: bool) -> Flux2Session {
        let cfg = tiny_flux2_config(guidance_embeds);
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let transformer = Flux2Transformer::load(cfg, &loader).expect("load synthetic FLUX.2");
        Flux2Session::from_transformer(engine, transformer, None)
    }

    #[test]
    fn prepare_enforces_cm003_recipes_retired_fields_and_unknown_fields() {
        let plugin = Flux2Plugin::new();

        // 1. Klein 9B distilled defaults to 4 steps, guidance 1.0, turbo=false, no turbo_lora.
        let klein_meta = PrepareMeta {
            variant_name: "flux-2-klein-9b".into(),
            block_count: 32,
            ..PrepareMeta::default()
        };
        let prep = plugin
            .prepare("generate", json!({"prompt": "a red fox"}), &klein_meta)
            .expect("klein generate prepare");
        assert!(!prep.turbo);
        assert_eq!(prep.features["steps"], json!(4));
        assert_eq!(prep.features["guidance_scale"], json!(1.0));
        assert!(prep.lora_activations.is_empty());
        let te = prep.text_pre_encode.as_ref().expect("text_pre_encode");
        assert_eq!(te.layer_indices, vec![8, 17, 26]);
        assert_eq!(te.expected_hidden_dim, Some(12288));

        // 2. Klein explicit `turbo: false` emits one `"ignored"` adjustment warning (never 50 steps).
        let prep_ignored = plugin
            .prepare(
                "generate",
                json!({"prompt": "a red fox", "turbo": false}),
                &klein_meta,
            )
            .expect("klein turbo=false prepare");
        assert_eq!(prep_ignored.features["steps"], json!(4));
        assert_eq!(prep_ignored.adjustments.len(), 1);
        assert_eq!(prep_ignored.adjustments[0]["field"], json!("turbo"));
        assert_eq!(prep_ignored.adjustments[0]["kind"], json!("ignored"));

        // 3. Klein explicit guidance != 1.0 fails loudly.
        let err = plugin
            .prepare(
                "generate",
                json!({"prompt": "a red fox", "guidance": 4.0}),
                &klein_meta,
            )
            .unwrap_err();
        assert!(err.to_string().contains("guidance_embeds=false"));

        // 4. Dev defaults to Turbo (8 steps, guidance 2.5, turbo_lora requested); `turbo: false` -> 28 steps / 4.0.
        let dev_meta = PrepareMeta {
            variant_name: "flux-2-dev".into(),
            block_count: 56,
            ..PrepareMeta::default()
        };
        let dev_turbo = plugin
            .prepare("generate", json!({"prompt": "a skyline"}), &dev_meta)
            .expect("dev turbo prepare");
        assert!(dev_turbo.turbo);
        assert_eq!(dev_turbo.features["steps"], json!(8));
        assert_eq!(dev_turbo.features["guidance_scale"], json!(2.5));
        assert_eq!(dev_turbo.lora_activations.get("turbo_lora"), Some(&1.0));
        let dev_te = dev_turbo.text_pre_encode.as_ref().expect("dev te");
        assert_eq!(dev_te.layer_indices, vec![9, 19, 29]);
        assert_eq!(dev_te.expected_hidden_dim, Some(15360));
        assert!(dev_te.prompt.contains("[SYSTEM_PROMPT]"));

        let dev_base = plugin
            .prepare(
                "generate",
                json!({"prompt": "a skyline", "turbo": false}),
                &dev_meta,
            )
            .expect("dev base prepare");
        assert!(!dev_base.turbo);
        assert_eq!(dev_base.features["steps"], json!(28));
        assert_eq!(dev_base.features["guidance_scale"], json!(4.0));
        assert!(dev_base.lora_activations.is_empty());

        // 5. Retired `keep_unchanged` and unknown fields fail loudly.
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"prompt": "hi", "keep_unchanged": true}),
                    &klein_meta,
                )
                .unwrap_err()
                .to_string()
                .contains("retired")
        );
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"prompt": "hi", "bogus_flag": 123}),
                    &klein_meta,
                )
                .is_err()
        );

        // 6. Single-image output schema refuses `num_images > 1` and allows `num_images == 1`.
        let single_meta = PrepareMeta {
            single_image_output: true,
            ..klein_meta.clone()
        };
        let err = plugin
            .prepare(
                "generate",
                json!({"width": 64, "height": 64, "steps": 2, "num_images": 2}),
                &single_meta,
            )
            .unwrap_err();
        assert!(err.to_string().contains("single-image output schema"));
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"width": 64, "height": 64, "steps": 2, "num_images": 1}),
                    &single_meta,
                )
                .is_ok()
        );

        // 7. Raw worker paths defer to `UnresolvedStagedMedia` (`input_not_staged`) at resolve
        //    time and can never resolve, while inline `data:` URIs still fail at prepare time.
        let mut raw_prep = plugin
            .prepare(
                "generate",
                json!({"prompt": "restyle", "image": "/etc/passwd"}),
                &klein_meta,
            )
            .expect("raw path defers to resolve_staged_prepared for input_not_staged");
        let mut poisoned_staged = StagedInputs::new();
        poisoned_staged.insert(ResolvedStagedMedia::from_path(
            "/etc/passwd",
            MediaKind::Image,
            PathBuf::from("/etc/passwd"),
        ));
        let resolve_err =
            ModelPlugin::resolve_staged_prepared(&plugin, &mut raw_prep, &poisoned_staged)
                .expect_err("unstageable raw path must never resolve");
        assert!(matches!(
            resolve_err,
            ModelError::Schema(SchemaError::UnresolvedStagedMedia { ref field, ref id, .. })
                if field == "image" && id == "/etc/passwd"
        ));
        assert!(matches!(
            plugin
                .prepare(
                    "generate",
                    json!({"prompt": "restyle", "image": "data:image/png;base64,AAAA"}),
                    &klein_meta,
                )
                .unwrap_err(),
            ModelError::Schema(SchemaError::InvalidStagedMediaRef { .. })
        ));
    }

    #[test]
    fn resolve_effective_sampling_falls_back_when_dev_turbo_lora_missing() {
        assert_eq!(
            resolve_flux2_effective_sampling("flux-2-dev", true, 8, 2.5, true),
            (true, 8, 2.5)
        );
        assert_eq!(
            resolve_flux2_effective_sampling("flux-2-dev", true, 8, 2.5, false),
            (false, 28, 4.0)
        );
        assert_eq!(
            resolve_flux2_effective_sampling("flux-2-klein-9b", false, 4, 1.0, false),
            (false, 4, 1.0)
        );
    }

    #[test]
    fn gaussian_latent_bf16_matches_standard_normal_distribution() {
        let elems = 16_384;
        let bytes = gaussian_latent_bf16(42, elems);
        assert_eq!(bytes.len(), elems * 2);
        assert_eq!(bytes, gaussian_latent_bf16(42, elems));
        assert_ne!(bytes, gaussian_latent_bf16(43, elems));

        let vals: Vec<f64> = bf16_bytes_to_f32(&bytes)
            .into_iter()
            .map(f64::from)
            .collect();
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        let var = vals
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / (vals.len() as f64);
        let std = var.sqrt();
        assert!(mean.abs() < 0.05, "expected N(0,1) mean ~ 0, got {mean}");
        assert!((std - 1.0).abs() < 0.05, "expected N(0,1) std ~ 1, got {std}");
    }

    #[test]
    fn upscale_and_edit_frame_parse_and_validate() {
        let plugin = Flux2Plugin::new();
        let meta = PrepareMeta {
            variant_name: "flux-2-klein-9b".into(),
            ..PrepareMeta::default()
        };

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "in0",
            MediaKind::Image,
            PathBuf::from("/tmp/sample.png"),
        ));

        let mut up = plugin
            .prepare("upscale", json!({"image": {"file": "in0"}}), &meta)
            .expect("upscale prepare");
        ModelPlugin::resolve_staged_prepared(&plugin, &mut up, &staged)
            .expect("resolve upscale staged");
        assert_eq!(up.features["upscale"], json!(true));
        assert_eq!(up.features["denoise"], json!(FLUX2_UPSCALE_DEFAULT_DENOISE));
        assert!(
            up.text_pre_encode
                .as_ref()
                .unwrap()
                .prompt
                .contains(UPSCALE_PROMPT)
        );

        let framed = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": {
                        "text": "extend <hero> left and right",
                        "references": [{"key": "hero", "type": "image", "file": "in0", "role": "edit"}]
                    },
                    "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
                }),
                &meta,
            )
            .expect("framed prepare");
        assert_eq!(framed.features["edit_preserve"], json!(true));
        assert_eq!(framed.features["edit_frame"]["w"], json!(2.0));

        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"prompt": "hi", "edit_frame": {"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                    &meta,
                )
                .is_err()
        );
    }

    #[test]
    fn cpu_end_to_end_run_emits_taps_and_preempts_bit_identically() {
        let plugin = Flux2Plugin::new();
        let run_once = |with_yield: bool| {
            let sess = synthetic_flux2_session(true);
            let gate = StepYieldGate::new_arc();
            let waiter = if with_yield {
                let handle = gate.request_yield();
                Some(thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    handle.release_yield();
                    outcome
                }))
            } else {
                None
            };

            let mut harness = LocalRunHarness::new()
                .with_text_encoder(SyntheticFlux2TextEncoder {
                    seq_len: 4,
                    hidden_dim: 32,
                })
                .with_session(Box::new(sess))
                .with_yield_gate(Arc::clone(&gate))
                .with_taps_enabled();
            harness.weights.insert_resource(
                ACTIVE_LORA_SLOTS_RESOURCE_KEY,
                Arc::new(vec!["turbo_lora".to_owned()]),
            );

            let (output, report, emitted) = {
                let mut ctx = harness.ctx().expect("harness ctx");
                let dev_meta = PrepareMeta {
                    variant_name: "flux-2-dev".into(),
                    block_count: 2,
                    ..PrepareMeta::default()
                };
                let prepared = ModelPlugin::prepare(
                    &plugin,
                    "generate",
                    json!({
                        "prompt": "a luminous glass orb",
                        "width": 64,
                        "height": 64,
                        "steps": 3,
                        "turbo": false,
                        "seed": 19,
                        "guidance": 2.5,
                        "output_format": "png",
                    }),
                    &dev_meta,
                )
                .expect("prepare synthetic FLUX.2");
                let out = ModelPlugin::run_prepared(&plugin, &mut ctx, prepared)
                    .expect("synthetic FLUX.2 run");
                let report = ctx.oracle_report(plugin.spec().id, "bf16", 19);
                let emitted = ctx.take_emitted_images();
                (out, report, emitted)
            };

            if let Some(t) = waiter {
                let outcome = t.join().unwrap();
                assert!(matches!(
                    outcome,
                    strassen::YieldWaitOutcome::Yielded { step_idx: 0, .. }
                ));
            }
            assert_eq!(harness.sink.progress_events.len(), 4); // 3 denoise + 1 decode
            assert_eq!(emitted.len(), 1);
            assert_eq!(emitted[0].artifact.width, 64);
            assert_eq!(emitted[0].artifact.height, 64);
            (output, report, emitted[0].bytes.clone())
        };

        let (out_plain, rep_plain, png_plain) = run_once(false);
        let (out_yield, rep_yield, png_yield) = run_once(true);

        assert!(matches!(out_plain, ModelOutput::Image(ref img) if img.width == 64 && img.height == 64));
        assert!(matches!(out_yield, ModelOutput::Image(ref img) if img.width == 64 && img.height == 64));
        let tap_names: Vec<&str> = rep_plain.taps.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(tap_names, vec!["text.hidden", "v.step0", "latent.final", "image"]);
        assert_eq!(
            rep_plain.taps[0].shape,
            vec![DEFAULT_TEXT_TOKEN_BUDGET as usize, 32],
            "FLUX.2 text embeddings must be zero-padded to 512 tokens"
        );
        let cmp = compare_against_oracle(&rep_plain, &rep_yield, 0.9999, 60.0).unwrap();
        assert!(cmp.passed, "yield preemption must stay bit-identical: {cmp:?}");
        assert_eq!(png_plain, png_yield, "emitted PNG must be bit-identical across StepYieldGate yield");
    }

    #[test]
    fn text_encode_requests_512_pad_multiple_and_default_noise_matches_54bf79feb5() {
        for variant in [Flux2Variant::Dev, Flux2Variant::Klein9B, Flux2Variant::Klein4B] {
            let te = flux2_text_encode_request("a red fox", variant, None);
            assert_eq!(te.max_tokens, DEFAULT_TEXT_TOKEN_BUDGET as usize);
            assert_eq!(te.pad_multiple, Some(DEFAULT_TEXT_TOKEN_BUDGET as usize));
        }

        let plugin = Flux2Plugin::new();
        let got = plugin.sample_latent_noise_bf16(42, 32);
        let want = f32_to_bf16_bytes(
            &strassen::noise::legacy_xorshift64star_gaussian_f32(
                42 ^ FLUX2_NOISE_SEED_SALT,
                32,
            ),
        );
        assert_eq!(got, want, "FLUX.2 default noise must reproduce 54bf79feb5 bit-for-bit");

        let torch_plugin = Flux2Plugin::new().with_noise_source(Flux2NoiseSource::TorchCpu);
        assert_eq!(
            torch_plugin.sample_latent_noise_bf16(42, 32),
            f32_to_bf16_bytes(&Noise::torch_cpu(42).randn_f32(32)),
        );
    }
}
