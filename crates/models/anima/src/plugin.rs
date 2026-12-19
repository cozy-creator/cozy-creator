//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **`Anima Base 1.0`** (`_/anima`,
//! `cr-407` Wave 2B).
//!
//! Single-source-of-truth schema flattened directly from [`cozy_model_catalog::models::anima`],
//! compiled under `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`, and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every advertised field is guaranteed to
//! be consumed.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::anima::{
    GenerateInput, GenerateInputFields, ImageInput, ImageInputFields, SPEC as ANIMA_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta};
use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};
#[cfg(feature = "cuda")]
use strassen::internal::tokenizer::TokenizerKind;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::DenoiseGeometry;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::media::{ImageOutputFormat, encode_image_rgba};
#[cfg(feature = "cuda")]
use strassen_components::vae::qwen_image::QwenImage21VaeConfig;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{RoundingMode, cover_crop_region, resize_cover_crop_rgb8};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, ModelError, ModelPlugin, ModelSession,
    PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest, WeightSlots,
};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

use crate::conditioner::AnimaTextConditioner;
#[cfg(feature = "cuda")]
use crate::config::{ANIMA_CONDITIONER_COMPONENT, ANIMA_TRANSFORMER_COMPONENT, anima_vae_config};
use crate::config::{
    ANIMA_CARD_NEGATIVE, ANIMA_INPAINT_FADE_PX, ANIMA_INPAINT_FREED_SIGMA, ANIMA_INPAINT_GROW_PX,
    ANIMA_MAX_MEGAPIXELS, ANIMA_MAX_TEXT_TOKENS, ANIMA_MIN_MEGAPIXELS, ANIMA_PATCH_PX,
    AnimaConfig, AnimaTextConditionerConfig, default_guidance, default_steps, resolve_anima_size,
};
use crate::model::CosmosTransformer3DModel;
use crate::pipeline::{
    AnimaGenerateParams, AnimaInpaintInput, AnimaNoiseSource, AnimaParityTaps, AnimaPipeline,
    AnimaStartImage, AnimaVae,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const RETIRED_REFERENCE_STRENGTH_REASON: &str =
    "The `reference_strength` option is retired on Anima; Anima does not support image prompt references.";

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `anima/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Anima Base 1.0 image, as a WebP: from words, an inpaint control map, or a start picture.",
    retired("reference_strength" => "The `reference_strength` option is retired on Anima; Anima does not support image prompt references.")
)]
pub struct AnimaGenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    pub output_format: Option<String>,
    pub loras: Option<Vec<Value>>,
}

/// Wire input contract for `anima/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "Anima Base 1.0 on a canvas: `generate` from the box. A start picture or inpaint mask makes it an edit.",
    retired("reference_strength" => "The `reference_strength` option is retired on Anima; Anima does not support image prompt references.")
)]
pub struct AnimaImageInputs {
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
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(default = 0.15, range(0.0..=1.0))]
    pub cfg_interval_start: f64,
    #[cozy(default = 0.70, range(0.0..=1.0))]
    pub cfg_interval_stop: f64,
    #[cozy(default = 0.0, range(0.0..=1.0))]
    pub first_block_cache: f64,
    pub output_format: Option<String>,
    pub loras: Option<Vec<Value>>,
}

// ============================================================================
// Normalized Internal Request & Qwen3-0.6B Text Encode Builder
// ============================================================================

/// Request-level caller LoRA descriptor parsed from `payload.loras` (slot-bound only).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimaLoraSpec {
    pub slot: String,
    pub strength: f32,
}

#[derive(Debug, Clone)]
struct NormalizedAnimaRequest {
    entrypoint: String,
    prompt_text: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    steps: usize,
    guidance_scale: f32,
    cfg_interval_start: f64,
    cfg_interval_stop: f64,
    first_block_cache: f32,
    seed: u64,
    num_images: u32,
    turbo: bool,
    image: Option<StagedMedia>,
    strength: f64,
    mask_image: Option<StagedMedia>,
    inpaint_control: Option<StagedMedia>,
    loras: Vec<AnimaLoraSpec>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

/// Build the canonical `Qwen3-0.6B` [`TextEncodeRequest`] for Anima (`FinalNorm`, raw prompt with
/// NO chat template, `add_special_tokens = false`, `parse_special = false`, `max_tokens = 512`,
/// empty prompt -> `[1, D]` zeros).
pub fn anima_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(prompt, ANIMA_MAX_TEXT_TOKENS)
        .with_include_final_norm(true)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(false)
        .with_chat_template_tokens(false, false)
        .with_empty_prompt_zeros(true);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

fn parse_control_entries(control: Vec<Value>) -> Result<Option<StagedMedia>> {
    let mut inpaint_control = None;
    for (idx, item) in control.into_iter().enumerate() {
        let Some(cobj) = item.as_object() else {
            return Err(ModelError::InvalidInput(format!(
                "`control[{idx}]` must be an object"
            )));
        };
        let kind = cobj
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let strength = match cobj.get("strength") {
            None | Some(Value::Null) => 1.0_f32,
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "`control[{idx}].strength` must be a finite number"
                    ))
                })? as f32;
                if !s.is_finite() || s < 0.0 {
                    return Err(ModelError::InvalidInput(format!(
                        "`control[{idx}].strength` ({s}) must be finite and >= 0.0"
                    )));
                }
                s
            }
        };
        if kind == "inpaint" {
            if strength > 0.0
                && inpaint_control.is_none()
                && let Some(img_val) = cobj.get("image").filter(|v| !v.is_null())
            {
                inpaint_control = Some(StagedMedia::from_wire_value(
                    &format!("control[{idx}].image"),
                    img_val.clone(),
                )?);
            }
        } else if strength > 0.0 {
            return Err(ModelError::InvalidInput(format!(
                "Anima does not support `{kind}` control inputs yet (at `control[{idx}]`). Currently only `inpaint` is supported."
            )));
        }
    }
    Ok(inpaint_control)
}

fn parse_lora_specs(raw: Option<Vec<Value>>) -> Result<Vec<AnimaLoraSpec>> {
    let Some(items) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let Some(lobj) = item.as_object() else {
            return Err(ModelError::InvalidInput(format!(
                "`loras[{idx}]` must be an object"
            )));
        };
        if lobj.get("path").is_some_and(|v| !v.is_null()) {
            return Err(ModelError::InvalidInput(format!(
                "`loras[{idx}].path` is not allowed; bind LoRAs through model slots instead"
            )));
        }
        let slot = lobj
            .get("slot")
            .or_else(|| lobj.get("name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| {
                ModelError::InvalidInput(format!("`loras[{idx}]` must specify a bound `slot`"))
            })?;
        let strength = match lobj.get("strength").or_else(|| lobj.get("scale")) {
            None | Some(Value::Null) => 1.0_f32,
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| {
                    ModelError::InvalidInput(format!("`loras[{idx}].strength` must be a number"))
                })?;
                if !s.is_finite() {
                    return Err(ModelError::InvalidInput(format!(
                        "`loras[{idx}].strength` must be finite"
                    )));
                }
                s as f32
            }
        };
        out.push(AnimaLoraSpec { slot, strength });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn finalize_normalized_request(
    entrypoint: &str,
    prompt_text: String,
    negative_prompt_opt: Option<String>,
    negative_prompt_explicit: bool,
    aspect_ratio: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    cfg_interval_start: f64,
    cfg_interval_stop: f64,
    first_block_cache: f64,
    seed_opt: Option<u64>,
    num_images: u32,
    turbo: bool,
    image: Option<StagedMedia>,
    strength: f64,
    mask_image: Option<StagedMedia>,
    control: Vec<Value>,
    loras_raw: Option<Vec<Value>>,
    output_format_opt: Option<String>,
    meta: &PrepareMeta,
) -> Result<NormalizedAnimaRequest> {
    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {:?} declares a single-image output schema and cannot return num_images={num_images}",
            entrypoint
        )));
    }
    if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
        return Err(ModelError::InvalidInput(format!(
            "`strength` ({strength}) must be finite and in (0.0, 1.0]"
        )));
    }
    if !cfg_interval_start.is_finite() || !(0.0..=1.0).contains(&cfg_interval_start) {
        return Err(ModelError::InvalidInput(format!(
            "`cfg_interval_start` ({cfg_interval_start}) must be finite and in [0.0, 1.0]"
        )));
    }
    if !cfg_interval_stop.is_finite() || !(0.0..=1.0).contains(&cfg_interval_stop) {
        return Err(ModelError::InvalidInput(format!(
            "`cfg_interval_stop` ({cfg_interval_stop}) must be finite and in [0.0, 1.0]"
        )));
    }
    if !first_block_cache.is_finite() || !(0.0..=1.0).contains(&first_block_cache) {
        return Err(ModelError::InvalidInput(format!(
            "`first_block_cache` ({first_block_cache}) must be finite and in [0.0, 1.0]"
        )));
    }

    let inpaint_control = parse_control_entries(control)?;
    let loras = parse_lora_specs(loras_raw)?;

    let megapixels = match megapixels_opt {
        None => None,
        Some(mp) => {
            if !mp.is_finite() || !(ANIMA_MIN_MEGAPIXELS..=ANIMA_MAX_MEGAPIXELS).contains(&mp) {
                return Err(ModelError::InvalidInput(format!(
                    "`megapixels` ({mp}) must be in {ANIMA_MIN_MEGAPIXELS}..={ANIMA_MAX_MEGAPIXELS}"
                )));
            }
            Some(mp)
        }
    };

    if width_opt == Some(0) || height_opt == Some(0) {
        return Err(ModelError::InvalidInput(
            "`width` and `height` must be positive integers".into(),
        ));
    }
    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (default_w, default_h) =
        resolve_anima_size(aspect_ratio_str.as_deref(), megapixels)
            .map_err(ModelError::InvalidInput)?;
    let mut adjustments = Vec::new();
    let (width, height) = if width_opt.is_some() || height_opt.is_some() {
        let req_w = u64::from(width_opt.unwrap_or(default_w));
        let req_h = u64::from(height_opt.unwrap_or(default_h));
        let size_rule = SizeRule::new(ANIMA_PATCH_PX, 64, 4096);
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
        (default_w, default_h)
    };

    let steps = match steps_opt {
        Some(s) => {
            if !(1..=200).contains(&s) {
                return Err(ModelError::InvalidInput(format!(
                    "`steps` ({s}) must be in 1..=200"
                )));
            }
            s as usize
        }
        None => default_steps(),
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

    let negative_prompt = if negative_prompt_explicit {
        negative_prompt_opt.unwrap_or_default()
    } else {
        negative_prompt_opt.unwrap_or_else(|| ANIMA_CARD_NEGATIVE.to_owned())
    };

    let output_format = match output_format_opt.as_deref() {
        Some(raw) => ImageFormat::parse(raw)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "Anima supports lossless `webp` or `png` output_format".into(),
        ));
    }

    Ok(NormalizedAnimaRequest {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        negative_prompt,
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        steps,
        guidance_scale,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache: first_block_cache as f32,
        seed: seed_opt.unwrap_or(42),
        num_images: num_images.max(1),
        turbo,
        image,
        strength,
        mask_image,
        inpaint_control,
        loras,
        output_format,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: AnimaGenerateInputs,
    negative_prompt_explicit: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedAnimaRequest> {
    let AnimaGenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        output_format,
        loras,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        image,
        strength,
        control,
        steps,
        guidance,
        negative_prompt,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache,
        mask,
    } = catalog.into_fields();
    finalize_normalized_request(
        "generate",
        prompt,
        negative_prompt,
        negative_prompt_explicit,
        aspect_ratio,
        megapixels,
        width,
        height,
        steps,
        guidance,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache,
        seed,
        num_images,
        turbo,
        image,
        strength,
        mask,
        control,
        loras,
        output_format,
        meta,
    )
}

fn consume_image_inputs(
    inputs: AnimaImageInputs,
    negative_prompt_explicit: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedAnimaRequest> {
    let AnimaImageInputsFields {
        catalog,
        width,
        height,
        num_images,
        steps,
        guidance,
        turbo,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache,
        output_format,
        loras,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        image,
        strength,
        control,
        aspect_ratio,
        megapixels: mp_str,
        negative_prompt,
        seed,
        mask,
    } = catalog.into_fields();
    let mp_val: f64 = mp_str
        .trim()
        .parse()
        .map_err(|_| ModelError::InvalidInput(format!("invalid `megapixels` value {mp_str:?}")))?;
    finalize_normalized_request(
        "image",
        instructions,
        negative_prompt,
        negative_prompt_explicit,
        aspect_ratio,
        Some(mp_val),
        width,
        height,
        steps,
        guidance,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache,
        seed,
        num_images,
        turbo,
        image,
        strength,
        mask,
        control,
        loras,
        output_format,
        meta,
    )
}

fn build_prepared_invocation(
    req: NormalizedAnimaRequest,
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
    features.insert(
        "cfg_interval_start".into(),
        Value::from(req.cfg_interval_start),
    );
    features.insert(
        "cfg_interval_stop".into(),
        Value::from(req.cfg_interval_stop),
    );
    if req.first_block_cache > 0.0 {
        features.insert(
            "first_block_cache".into(),
            Value::from(req.first_block_cache),
        );
    }
    if req.image.is_some() {
        features.insert("img2img".into(), Value::from(true));
        features.insert("strength".into(), Value::from(req.strength));
    }
    if req.mask_image.is_some() || req.inpaint_control.is_some() {
        features.insert("inpaint".into(), Value::from(true));
    }
    if !req.loras.is_empty() {
        features.insert("lora_count".into(), Value::from(req.loras.len()));
    }

    let geometry = DenoiseGeometry::image(req.width, req.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET);
    let text_pre_encode = (!req.prompt_text.is_empty())
        .then(|| anima_text_encode_request(&req.prompt_text, None));

    let mut lora_activations = BTreeMap::new();
    for spec in &req.loras {
        lora_activations.insert(spec.slot.clone(), spec.strength);
    }

    let entrypoint = req.entrypoint.clone();
    let turbo = req.turbo;
    let adjustments = req.adjustments.clone();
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

/// Build the structural [`GraphKey`] (`cr-416`) identifying an Anima Cosmos DiT step geometry
/// (explicitly distinguishing `B=1` unguided steps vs step-4+ `B=2` batched CFG regime).
#[allow(clippy::too_many_arguments)]
pub fn build_anima_graph_key(
    instance_id: u64,
    batch: usize,
    img_tokens: usize,
    txt_tokens: usize,
    hidden_size: usize,
    lora_epoch: u64,
    attn_policy_hash: u64,
) -> GraphKey {
    let tag = if batch >= 2 {
        "batched_cfg_b2"
    } else {
        "unguided_b1"
    };
    let regime = ExecutionRegime::new(tag).with_segments(vec![
        RefSegmentMeta {
            role_tag: 1,
            token_len: img_tokens,
            start_offset: 0,
        },
        RefSegmentMeta {
            role_tag: 2,
            token_len: txt_tokens,
            start_offset: img_tokens,
        },
        RefSegmentMeta {
            role_tag: 0x414E_0000 | (batch as u32),
            token_len: hidden_size,
            start_offset: 0,
        },
    ]);
    GraphKey::builder(0, batch as u16)
        .model_instance_id(instance_id)
        .regime(&regime)
        .lora_epoch(lora_epoch)
        .attention_policy_hash(attn_policy_hash)
        .build()
}

// ============================================================================
// Warm ModelSession (Resident Cosmos DiT + AnimaTextConditioner + QwenImageRgb VAE)
// ============================================================================

/// Resident warm GPU/CPU session for `Anima Base 1.0`.
///
/// Field declaration order is safety-critical: `pipeline` drops BEFORE `engine`.
pub struct AnimaSession {
    pub pipeline: AnimaPipeline,
    pub t5_tokenizer: Arc<Tokenizer>,
    pub dit_lane: strassen::QuantLane,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub engine: Arc<Engine>,
}

impl AnimaSession {
    pub fn new(
        engine: Arc<Engine>,
        pipeline: AnimaPipeline,
        t5_tokenizer: Arc<Tokenizer>,
        dit_lane: strassen::QuantLane,
    ) -> Self {
        Self {
            pipeline,
            t5_tokenizer,
            dit_lane,
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            engine,
        }
    }
}

impl ModelSession for AnimaSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        self.pipeline.set_loras(loras);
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
// AnimaPlugin (`ModelPlugin` on Strassen v1)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] implementation for `_/anima`.
#[derive(Debug, Clone)]
pub struct AnimaPlugin {
    noise_source: AnimaNoiseSource,
    use_graphs: bool,
}

impl Default for AnimaPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimaPlugin {
    pub fn new() -> Self {
        Self {
            noise_source: AnimaNoiseSource::DeterministicNormalLegacy,
            use_graphs: true,
        }
    }

    /// Select initial latent noise PRNG (`DeterministicNormalLegacy` default vs `TorchCpu` parity).
    pub fn with_noise_source(mut self, source: AnimaNoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    /// Enable or disable per-step CUDA Graph capture/replay (defaults to `true`).
    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedAnimaRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let profile = ctx.profile();
        let attn_backend = ctx.attention_backend();
        let yield_gate = ctx.yield_gate().cloned();
        let cancel_flag = Arc::clone(ctx.cancellation());
        let noise_source = self.noise_source;
        let use_graphs = self.use_graphs;

        validate_requested_lora_slots(ctx.weights(), &req.loras)?;
        let ctx_loras = Arc::clone(ctx.loras());

        let (src_dim, t5_tokenizer) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<AnimaSession>())
                .ok_or_else(|| ModelError::Execution("RunCtx session is not an AnimaSession".into()))?;
            let resolved_lane = quant_policy.resolve_lane("", sess.dit_lane, engine.arch());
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
            sess.pipeline.set_noise_source(noise_source);
            sess.pipeline.graphs_enabled = use_graphs;

            if !ctx_loras.is_empty() {
                sess.pipeline.set_loras(Arc::clone(&ctx_loras));
            }
            (
                sess.pipeline.conditioner.config.source_dim,
                Arc::clone(&sess.t5_tokenizer),
            )
        };

        // 1. Extract positive (and optional negative) Qwen3-0.6B `FinalNorm` hidden states + T5 IDs.
        let pos_out = ctx
            .text_encoder()
            .encode(&anima_text_encode_request(&req.prompt_text, Some(src_dim)))?;
        let (pos_seq, pos_dim) = validate_text_embed_shape(&pos_out.shape, src_dim, "prompt")?;
        let pos_bf16 = pos_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            let pos_f32 = pos_out.to_f32_vec();
            ctx.tap_f32("text.hidden", None, vec![pos_seq, pos_dim], &pos_f32);
        }
        let pos_t5 = t5_tokenizer.encode_with_options(&req.prompt_text, EncodeOptions::t5_512());

        let mut interval = (req.cfg_interval_start, req.cfg_interval_stop);
        if interval.0 > interval.1 {
            interval = (interval.1, interval.0);
        }
        let guided = (req.guidance_scale - 1.0).abs() > 1e-6 && interval.0 < interval.1;

        let neg_data = if guided {
            let neg_out = ctx.text_encoder().encode(&anima_text_encode_request(
                &req.negative_prompt,
                Some(src_dim),
            ))?;
            let (neg_seq, _neg_dim) =
                validate_text_embed_shape(&neg_out.shape, src_dim, "negative_prompt")?;
            let neg_bf16 = neg_out.to_bf16_bytes();
            let neg_t5 =
                t5_tokenizer.encode_with_options(&req.negative_prompt, EncodeOptions::t5_512());
            Some((neg_bf16, neg_seq, neg_t5))
        } else {
            None
        };

        // 2. Prepare optional img2img start image or feathered inpaint input.
        let (start_image, inpaint) = if let Some(ref ctrl) = req.inpaint_control {
            let mask_01 = decode_mask_plane(ctrl, req.width, req.height, true)?;
            let (start_rgb, eff_strength) = match &req.image {
                Some(img) => (decode_and_resize_rgb(img, req.width, req.height)?, req.strength),
                None => (decode_and_resize_rgb(ctrl, req.width, req.height)?, 1.0),
            };
            (
                None,
                Some(AnimaInpaintInput {
                    start: AnimaStartImage {
                        rgb: start_rgb,
                        width: req.width,
                        height: req.height,
                        strength: eff_strength,
                    },
                    mask_01,
                    grow_px: ANIMA_INPAINT_GROW_PX,
                    fade_px: ANIMA_INPAINT_FADE_PX,
                    freed_sigma: ANIMA_INPAINT_FREED_SIGMA,
                }),
            )
        } else if let Some(ref mask_src) = req.mask_image {
            let img_src = req.image.as_ref().ok_or_else(|| {
                ModelError::InvalidInput("Anima `mask_image` requires a start `image`".into())
            })?;
            let mask_01 = decode_mask_plane(mask_src, req.width, req.height, false)?;
            let start_rgb = decode_and_resize_rgb(img_src, req.width, req.height)?;
            (
                None,
                Some(AnimaInpaintInput {
                    start: AnimaStartImage {
                        rgb: start_rgb,
                        width: req.width,
                        height: req.height,
                        strength: req.strength,
                    },
                    mask_01,
                    grow_px: ANIMA_INPAINT_GROW_PX,
                    fade_px: ANIMA_INPAINT_FADE_PX,
                    freed_sigma: ANIMA_INPAINT_FREED_SIGMA,
                }),
            )
        } else if let Some(ref img_src) = req.image {
            let start_rgb = decode_and_resize_rgb(img_src, req.width, req.height)?;
            (
                Some(AnimaStartImage {
                    rgb: start_rgb,
                    width: req.width,
                    height: req.height,
                    strength: req.strength,
                }),
                None,
            )
        } else {
            (None, None)
        };

        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let num_images = req.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut final_out_dims = (req.width, req.height);

        let batch_result: Result<()> = (|| {
            for img_idx in 0..num_images {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(ModelError::Cancelled);
                }
                let img_seed = req.seed.wrapping_add(u64::from(img_idx));
                let gen_params = AnimaGenerateParams {
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    guidance_scale: req.guidance_scale,
                    cfg_interval: interval,
                    first_block_cache: req.first_block_cache,
                    seed: img_seed,
                    start_image: start_image.clone(),
                    inpaint: inpaint.clone(),
                    ..AnimaGenerateParams::default()
                };

                let neg_ref = neg_data
                    .as_ref()
                    .map(|(bf16, seq, t5)| (bf16.as_slice(), *seq, t5.input_ids.as_slice()));

                let tap_enabled = ctx.tap_enabled();
                let mut parity_taps = tap_enabled.then(AnimaParityTaps::default);
                ctx.set_stage("denoise");

                let out = {
                    let (_step_ctx, sess_opt, sink) = ctx.run_parts_mut();
                    let sess = sess_opt
                        .and_then(|s| s.as_any_mut().downcast_mut::<AnimaSession>())
                        .ok_or_else(|| {
                            ModelError::Execution("RunCtx session is not an AnimaSession".into())
                        })?;
                    sess.pipeline.generate_with_taps(
                        Arc::clone(&engine),
                        &gen_params,
                        &pos_bf16,
                        pos_seq,
                        &pos_t5.input_ids,
                        neg_ref,
                        Some(Arc::clone(&cancel_flag)),
                        parity_taps.as_mut(),
                        |step, total| {
                            sink.on_progress(step, total.max(step), None);
                        },
                    )?
                };

                if out.cancelled || cancel_flag.load(Ordering::Acquire) {
                    return Err(ModelError::Cancelled);
                }

                let rgba = out.image.ok_or_else(|| {
                    ModelError::Execution(
                        "AnimaPipeline produced no decoded image (VAE missing)".into(),
                    )
                })?;
                let out_w = rgba.width as u32;
                let out_h = rgba.height as u32;
                final_out_dims = (out_w, out_h);

                if let Some(taps) = parity_taps {
                    if let Some((shape, vals)) = taps.v_step0 {
                        ctx.tap_f32("v.step0", Some(0), shape, &vals);
                    }
                    if let Some((shape, vals)) = taps.latent_final {
                        ctx.tap_f32("latent.final", None, shape, &vals);
                    }
                    let img_f32: Vec<f32> =
                        rgba.data.iter().map(|&b| f32::from(b) / 255.0).collect();
                    ctx.tap_f32("image", None, vec![rgba.height, rgba.width, 4], &img_f32);
                    let mut rgb8 = Vec::with_capacity(rgba.width * rgba.height * 3);
                    for px in rgba.data.as_chunks::<4>().0 {
                        rgb8.extend_from_slice(&px[..3]);
                    }
                    ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
                }

                let encoded = encode_image_rgba(&rgba.data, out_w, out_h, media_format)
                    .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))?;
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

        batch_result?;

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.steps = req.steps;
        meta_mut.guidance_scale = req.guidance_scale;
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.peak_vram_bytes = peak_vram_bytes;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

impl ModelPlugin for AnimaPlugin {
    type Inputs = AnimaGenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &ANIMA_SPEC
    }

    fn validate_before_load(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_ref::<NormalizedAnimaRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput("Anima received mismatched prepared request type".into())
            })?;
        validate_requested_lora_slots(weights, &req.loras)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        if let Some(dit_ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            #[cfg(feature = "cuda")]
            {
                let vae_source = weights
                    .checkpoint("vae")
                    .filter(|c| c.header().component("vae").is_some())
                    .or_else(|| {
                        dit_ckpt
                            .header()
                            .component("vae")
                            .is_some()
                            .then_some(dit_ckpt)
                    })
                    .cloned()
                    .ok_or_else(|| {
                        ModelError::Weights(
                            "Anima checkpoint is missing required `vae` component and no companion VAE binding was provided"
                                .into(),
                        )
                    })?;
                let cond_source = weights
                    .checkpoint(ANIMA_CONDITIONER_COMPONENT)
                    .filter(|c| c.header().component(ANIMA_CONDITIONER_COMPONENT).is_some())
                    .or_else(|| {
                        weights
                            .checkpoints()
                            .find(|(_, c)| {
                                c.header().component(ANIMA_CONDITIONER_COMPONENT).is_some()
                            })
                            .map(|(_, c)| c)
                    })
                    .or_else(|| {
                        dit_ckpt
                            .header()
                            .component(ANIMA_CONDITIONER_COMPONENT)
                            .is_some()
                            .then_some(dit_ckpt)
                    })
                    .cloned()
                    .ok_or_else(|| {
                        ModelError::Weights(
                            "Anima checkpoint is missing required `text_conditioner` component and no companion binding was provided"
                                .into(),
                        )
                    })?;

                let quant_policy = weights
                    .resource::<QuantPolicy>("quant_policy")
                    .map(|q| (*q).clone())
                    .unwrap_or_else(QuantPolicy::auto);

                let dit_comp = dit_ckpt
                    .component(ANIMA_TRANSFORMER_COMPONENT)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let dit_cfg = AnimaConfig::from_component(dit_comp)?;
                let dit_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(dit_ckpt),
                    ANIMA_TRANSFORMER_COMPONENT,
                    quant_policy,
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                let transformer = CosmosTransformer3DModel::load(&dit_cfg, &dit_loader)?;
                let dit_lane = dit_loader.dominant_lane();

                let cond_comp = cond_source
                    .component(ANIMA_CONDITIONER_COMPONENT)
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let cond_cfg = AnimaTextConditionerConfig::from_component(cond_comp)?;
                let cond_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&cond_source),
                    ANIMA_CONDITIONER_COMPONENT,
                    QuantPolicy::force_bf16(),
                )?;
                let mut conditioner = AnimaTextConditioner::load(cond_cfg, &cond_loader)?;
                if cond_source
                    .tensor(ANIMA_CONDITIONER_COMPONENT, "embed.weight")
                    .is_ok_and(|t| t.dtype == tensorfs::format::Dtype::BF16)
                    && let Ok(embed_raw) =
                        cond_source.read(ANIMA_CONDITIONER_COMPONENT, "embed.weight")
                {
                    conditioner = conditioner.with_host_embed_bf16(embed_raw)?;
                }

                let vae_comp = vae_source
                    .component("vae")
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                    .unwrap_or_else(|_| anima_vae_config());
                let vae_loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    vae_source,
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                let vae = AnimaVae::load(vae_cfg, &vae_loader)
                    .map_err(|e| ModelError::Weights(format!("Anima VAE load failed: {e}")))?;

                let t5_tokenizer = load_anima_t5_tokenizer(dit_ckpt, weights)?;
                let pipeline = AnimaPipeline::new(transformer, conditioner, Some(vae))
                    .with_loras(LoraSet::empty_arc())
                    .with_graphs_enabled(self.use_graphs);
                return Ok(Box::new(AnimaSession::new(
                    engine,
                    pipeline,
                    t5_tokenizer,
                    dit_lane,
                )));
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = dit_ckpt;
                return Err(ModelError::Execution(
                    "Anima live checkpoint loading requires a CUDA build (`--features cuda`)"
                        .into(),
                ));
            }
        }

        if let Some(dit_loader) = weights.loader("transformer") {
            let dit_cfg = weights
                .resource::<AnimaConfig>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(AnimaConfig::tiny_test);
            let transformer = CosmosTransformer3DModel::load(&dit_cfg, dit_loader)?;
            let dit_lane = dit_loader.dominant_lane();

            let cond_loader = weights.loader("text_conditioner").ok_or_else(|| {
                ModelError::Weights(
                    "Anima loader mode requires `text_conditioner` WeightLoader slot".into(),
                )
            })?;
            let cond_cfg = weights
                .resource::<AnimaTextConditionerConfig>("conditioner_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(AnimaTextConditionerConfig::tiny_test);
            let conditioner = AnimaTextConditioner::load(cond_cfg, cond_loader)?;

            let vae = if let Some(vae_loader) = weights.loader("vae") {
                let vae_cfg = weights
                    .resource::<strassen_components::vae::qwen_image::QwenImage21VaeConfig>(
                        "vae_config",
                    )
                    .map(|c| (*c).clone())
                    .unwrap_or_else(crate::config::anima_vae_config);
                Some(
                    AnimaVae::load(vae_cfg, vae_loader)
                        .map_err(|e| ModelError::Weights(format!("Anima VAE load failed: {e}")))?,
                )
            } else {
                None
            };

            let t5_tokenizer = weights
                .resource::<Tokenizer>("tokenizer_2")
                .or_else(|| weights.resource::<Tokenizer>("tokenizer"))
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Anima loader mode requires a bound `tokenizer_2` (T5 Unigram) resource"
                            .into(),
                    )
                })?;

            let pipeline = AnimaPipeline::new(transformer, conditioner, vae)
                .with_graphs_enabled(self.use_graphs && engine.is_cuda());
            return Ok(Box::new(AnimaSession::new(
                engine,
                pipeline,
                t5_tokenizer,
                dit_lane,
            )));
        }

        Err(ModelError::Weights(
            "Anima requires `transformer` checkpoint or WeightLoader slot".into(),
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

        let mut negative_prompt_explicit = false;
        if let Some(obj) = normalized.as_object_mut() {
            // cr-356 / Owner Rule #2: refuse retired `reference_strength` loudly!
            if obj.contains_key("reference_strength") {
                return Err(ModelError::Schema(SchemaError::RetiredField {
                    entrypoint: match entrypoint {
                        "" | "generate" => "generate",
                        "image" => "image",
                        _ => "generate",
                    },
                    field: "reference_strength".to_owned(),
                    reason: RETIRED_REFERENCE_STRENGTH_REASON.to_owned(),
                }));
            }

            // Refuse `references` / `pictures` arrays loudly (Anima has no IP-Adapter wired).
            for forbidden in ["references", "pictures"] {
                if let Some(val) = obj.get(forbidden).filter(|v| !v.is_null()) {
                    let arr = val.as_array().ok_or_else(|| {
                        ModelError::InvalidInput(format!("`{forbidden}` must be a JSON array"))
                    })?;
                    if !arr.is_empty() {
                        return Err(ModelError::InvalidInput(
                            "Anima does not support `references` / `pictures` conditioning (use `image` for img2img or `control` with `kind: \"inpaint\"`)"
                                .into(),
                        ));
                    }
                    obj.remove(forbidden);
                }
            }

            // Normalize structured prompt object `{"text": ...}` (refusing mentioned references loudly!).
            for p_key in ["prompt", "instructions"] {
                if let Some(Value::Object(p_obj)) = obj.get(p_key) {
                    if let Some(refs_val) = p_obj.get("references").filter(|v| !v.is_null()) {
                        let non_empty = match refs_val {
                            Value::Array(a) => !a.is_empty(),
                            Value::Object(m) => !m.is_empty(),
                            _ => true,
                        };
                        if non_empty {
                            return Err(ModelError::InvalidInput(
                                "Anima does not support mentioned reference pictures (use `image` for img2img or `control` with `kind: \"inpaint\"`)"
                                    .into(),
                            ));
                        }
                    }
                    let text = match p_obj.get("text") {
                        None | Some(Value::Null) => String::new(),
                        Some(Value::String(s)) => s.clone(),
                        Some(_) => {
                            return Err(ModelError::InvalidInput(format!(
                                "`{p_key}.text` must be a string"
                            )));
                        }
                    };
                    obj.insert(p_key.to_owned(), Value::String(text));
                }
            }

            negative_prompt_explicit = obj
                .get("negative_prompt")
                .is_some_and(|v| !v.is_null());

            // Normalize numeric `megapixels` on `image` entrypoint (which declares choices("1","2.25","4"))
            // AND string `megapixels` on `generate` entrypoint (which declares Option<f64>).
            if entrypoint == "image" {
                if let Some(mp_val) = obj.get("megapixels")
                    && let Some(n) = mp_val.as_f64()
                {
                    let formatted = if (n - 1.0).abs() < 1e-9 {
                        "1".to_owned()
                    } else if (n - 2.25).abs() < 1e-9 {
                        "2.25".to_owned()
                    } else if (n - 4.0).abs() < 1e-9 {
                        "4".to_owned()
                    } else {
                        n.to_string()
                    };
                    obj.insert("megapixels".to_owned(), Value::String(formatted));
                }
            } else if let Some(Value::String(s)) = obj.get("megapixels").cloned() {
                let parsed: f64 = s.trim().parse().map_err(|_| {
                    ModelError::InvalidInput(format!("invalid `megapixels` value {s:?}"))
                })?;
                if !parsed.is_finite() {
                    return Err(ModelError::InvalidInput(
                        "`megapixels` must be finite".into(),
                    ));
                }
                obj.insert("megapixels".to_owned(), json!(parsed));
            }
        }

        let req = match entrypoint {
            "" | "generate" => {
                let parsed = AnimaGenerateInputs::from_wire_value(normalized)?;
                consume_generate_inputs(parsed, negative_prompt_explicit, meta)?
            }
            "image" => {
                let parsed = AnimaImageInputs::from_wire_value(normalized)?;
                consume_image_inputs(parsed, negative_prompt_explicit, meta)?
            }
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, image)",
                    ANIMA_SPEC.id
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
            .downcast_mut::<NormalizedAnimaRequest>()
            .ok_or_else(|| {
                ModelError::InvalidInput("Anima received mismatched prepared request type".into())
            })?;
        if let Some(ref mut img) = req.image {
            img.resolve("image", MediaKind::Image, staged)?;
        }
        if let Some(ref mut mask) = req.mask_image {
            mask.resolve("mask", MediaKind::Image, staged)?;
        }
        if let Some(ref mut ctrl) = req.inpaint_control {
            ctrl.resolve("control.inpaint.image", MediaKind::Image, staged)?;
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
            .downcast::<NormalizedAnimaRequest>()
            .map_err(|_| {
                ModelError::InvalidInput("Anima received mismatched prepared request type".into())
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let neg_explicit = inputs.catalog.negative_prompt.is_some();
        let mut req = consume_generate_inputs(inputs, neg_explicit, &meta)?;
        if let Some(ref mut img) = req.image {
            img.resolve("image", MediaKind::Image, ctx.staged_inputs())?;
        }
        if let Some(ref mut mask) = req.mask_image {
            mask.resolve("mask", MediaKind::Image, ctx.staged_inputs())?;
        }
        if let Some(ref mut ctrl) = req.inpaint_control {
            ctrl.resolve(
                "control.inpaint.image",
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

#[cfg(feature = "cuda")]
fn load_anima_t5_tokenizer(
    primary_checkpoint: &Checkpoint,
    weights: &WeightSlots,
) -> Result<Arc<Tokenizer>> {
    if let Some(tok) = weights.resource::<Tokenizer>("tokenizer_2")
        && tok.kind() == TokenizerKind::Unigram
    {
        return Ok(tok);
    }
    if let Some(comp) = primary_checkpoint.header().component("t5_tokenizer") {
        for asset_name in comp.assets.keys() {
            if (asset_name == "tokenizer.json" || asset_name.ends_with("/tokenizer.json"))
                && let Ok(bytes) = primary_checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
                && tok.kind() == TokenizerKind::Unigram
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    for comp in primary_checkpoint.components() {
        for asset_name in comp.assets.keys() {
            if asset_name.ends_with("t5_tokenizer/tokenizer.json")
                && let Ok(bytes) = primary_checkpoint.asset(&comp.name, asset_name)
                && let Ok(tok) = Tokenizer::from_json_bytes(&bytes)
                && tok.kind() == TokenizerKind::Unigram
            {
                return Ok(Arc::new(tok));
            }
        }
    }
    Err(ModelError::Weights(
        "Anima checkpoint is missing required `t5_tokenizer/tokenizer.json` (Unigram) asset".into(),
    ))
}

fn validate_requested_lora_slots(weights: &WeightSlots, specs: &[AnimaLoraSpec]) -> Result<()> {
    let adapter_slots = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
    for spec in specs {
        let bound = weights.checkpoint(&spec.slot).is_some()
            || adapter_slots
                .as_ref()
                .is_some_and(|slots| slots.iter().any(|s| s.slot_name == spec.slot));
        if !bound {
            return Err(ModelError::InvalidInput(format!(
                "requested Anima LoRA slot {:?} is not bound",
                spec.slot
            )));
        }
    }
    Ok(())
}

fn validate_text_embed_shape(
    shape: &[usize],
    expected_dim: usize,
    label: &str,
) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "Anima {label} Qwen3 hidden states shape {shape:?} != expected [S>0, {expected_dim}]"
        )));
    }
    Ok((shape[0], shape[1]))
}

fn decode_staged_path(media: &StagedMedia) -> Result<&std::path::Path> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })
}

fn decode_and_resize_rgb(media: &StagedMedia, target_w: u32, target_h: u32) -> Result<Vec<u8>> {
    let path = decode_staged_path(media)?;
    let (sw, sh, rgb) = strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    if sw == target_w && sh == target_h {
        return Ok(rgb);
    }
    resize_cover_crop_rgb8(
        &rgb,
        sw as usize,
        sh as usize,
        target_w as usize,
        target_h as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| ModelError::InvalidInput(format!("failed to resize Anima start image: {e}")))
}

fn decode_mask_plane(
    media: &StagedMedia,
    target_w: u32,
    target_h: u32,
    from_transparent_alpha: bool,
) -> Result<Vec<f32>> {
    let path = decode_staged_path(media)?;
    let (mw, mh, rgba) = strassen_media::image::decode_image_file_rgba(path).map_err(|e| {
        ModelError::Execution(format!("decode staged mask {}: {e}", path.display()))
    })?;
    let crop = cover_crop_region(mw as usize, mh as usize, target_w as usize, target_h as usize)
        .map_err(|e| ModelError::InvalidInput(format!("failed to cover-crop Anima mask: {e}")))?;
    let mut out = vec![0.0_f32; (target_w as usize) * (target_h as usize)];
    for y in 0..target_h as usize {
        let sy = crop.y
            + (((y as u64) * (crop.height as u64) / (target_h as u64))
                .min((crop.height - 1) as u64) as usize);
        for x in 0..target_w as usize {
            let sx = crop.x
                + (((x as u64) * (crop.width as u64) / (target_w as u64))
                    .min((crop.width - 1) as u64) as usize);
            let idx = (sy * (mw as usize) + sx) * 4;
            let val = if from_transparent_alpha {
                if rgba[idx + 3] < 128 { 1.0 } else { 0.0 }
            } else {
                let luma = (f32::from(rgba[idx])
                    + f32::from(rgba[idx + 1])
                    + f32::from(rgba[idx + 2]))
                    / (3.0 * 255.0);
                if luma >= 0.5 { 1.0 } else { 0.0 }
            };
            out[y * (target_w as usize) + x] = val;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        ANIMA_DEFAULT_CFG_INTERVAL_START, ANIMA_DEFAULT_STEPS, build_anima_step_tape,
    };
    use strassen::plan::{DevicePrepPlan, DynamicBound, OfflineUnknownResolver};
    use strassen_model::TapRecorder;

    #[test]
    fn model_spec_and_inputs_field_parity() {
        let plugin = AnimaPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/anima");
        assert_eq!(spec.family, "anima");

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
        check_ep("generate", AnimaGenerateInputs::FIELDS);
        check_ep("image", AnimaImageInputs::FIELDS);
    }

    #[test]
    fn prepare_sizing_controls_loras_and_loud_refusals() {
        let plugin = AnimaPlugin::new();
        let meta = PrepareMeta::default();

        // Owner decision (2026-12-18): default 4.0 MP (`2048x2048` 1:1, `2720x1536` 16:9).
        assert_eq!(resolve_anima_size(None, None).unwrap(), (2048, 2048));
        assert_eq!(resolve_anima_size(Some("16:9"), None).unwrap(), (2720, 1536));
        assert_eq!(resolve_anima_size(Some("1:1"), Some(2.25)).unwrap(), (1536, 1536));
        assert_eq!(resolve_anima_size(Some("1:1"), Some(1.0)).unwrap(), (1024, 1024));

        // Canvas `image` box payload with structured prompt & string megapixels.
        let prep = plugin
            .prepare(
                "image",
                json!({
                    "instructions": {"text": "a cat"},
                    "megapixels": "2.25",
                    "cfg_interval_start": 0.15,
                    "cfg_interval_stop": 0.70,
                    "first_block_cache": 0.05,
                    "strength": 0.85
                }),
                &meta,
            )
            .unwrap();
        let req = prep
            .request
            .downcast_ref::<NormalizedAnimaRequest>()
            .unwrap();
        assert_eq!(req.prompt_text, "a cat");
        assert_eq!(req.negative_prompt, ANIMA_CARD_NEGATIVE);
        assert_eq!(req.width, 1536);
        assert_eq!(req.height, 1536);
        assert!((req.strength - 0.85).abs() < 1e-6);

        // Explicit empty `negative_prompt: ""` overrides ANIMA_CARD_NEGATIVE.
        let prep_empty_neg = plugin
            .prepare(
                "generate",
                json!({"prompt": "sakura", "negative_prompt": ""}),
                &meta,
            )
            .unwrap();
        let req_neg = prep_empty_neg
            .request
            .downcast_ref::<NormalizedAnimaRequest>()
            .unwrap();
        assert_eq!(req_neg.negative_prompt, "");

        // Unsupported control kinds with strength > 0 refused loudly; strength == 0 allowed.
        for kind in ["depth", "pose", "lineart", "sketch"] {
            let err = plugin
                .prepare(
                    "generate",
                    json!({"control": [{"kind": kind, "strength": 0.8}]}),
                    &meta,
                )
                .unwrap_err()
                .to_string();
            assert!(err.contains(kind) && err.contains("inpaint"));
            assert!(
                plugin
                    .prepare(
                        "generate",
                        json!({"control": [{"kind": kind, "strength": 0.0}]}),
                        &meta
                    )
                    .is_ok()
            );
        }

        // Retired `reference_strength` refused via `SchemaError::RetiredField`.
        let retired = plugin
            .prepare(
                "generate",
                json!({"prompt": "sakura", "reference_strength": 0.5}),
                &meta,
            )
            .unwrap_err();
        assert!(matches!(
            retired,
            ModelError::Schema(SchemaError::RetiredField { ref field, .. })
                if field == "reference_strength"
        ));

        // Mentioned reference pictures & `loras[i].path` refused loudly.
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({
                        "prompt": {
                            "text": "portrait of <hero>",
                            "references": [{"key": "hero", "type": "image", "file": "ref_0"}]
                        }
                    }),
                    &meta
                )
                .is_err()
        );
        assert!(
            plugin
                .prepare(
                    "generate",
                    json!({"prompt": "hi", "loras": [{"slot": "s", "path": "/tmp/a.safetensors"}]}),
                    &meta
                )
                .is_err()
        );
    }

    #[test]
    fn dry_run_tape_models_step4_batch_transition_and_graph_key_invalidation() {
        let cfg = AnimaConfig::canonical();
        let tape = build_anima_step_tape(
            &cfg,
            1,
            2048,
            2048,
            512,
            ANIMA_DEFAULT_CFG_INTERVAL_START,
            ANIMA_DEFAULT_STEPS,
        );
        let bound = tape
            .ops
            .iter()
            .find_map(|op| op.dynamic_bound.as_ref())
            .expect("Anima DryRunTape must declare step-4 DynamicBound::RegimeTransition");
        match bound {
            DynamicBound::RegimeTransition {
                regime_name,
                transition_step,
                worst_case_batch,
                extra_bytes,
            } => {
                assert_eq!(regime_name, "batched_cfg_b2");
                assert_eq!(*transition_step, 4);
                assert_eq!(*worst_case_batch, 2);
                assert!(*extra_bytes > 0);
            }
            other => panic!("expected RegimeTransition, got {other:?}"),
        }
        let plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1);
        assert!(plan.dynamic_bound_peak_bytes > 0);
        assert!(plan.persistent_state_bytes > 0);

        let k_b1 = build_anima_graph_key(1, 1, 16384, 512, 2048, 0, 0xaa);
        let k_b1_same = build_anima_graph_key(1, 1, 16384, 512, 2048, 0, 0xaa);
        let k_b2 = build_anima_graph_key(1, 2, 16384, 512, 2048, 0, 0xaa);
        let k_res = build_anima_graph_key(1, 1, 4096, 512, 2048, 0, 0xaa);
        let k_lora = build_anima_graph_key(1, 1, 16384, 512, 2048, 1, 0xaa);
        assert_eq!(k_b1, k_b1_same);
        assert_ne!(k_b1, k_b2);
        assert_ne!(k_b1, k_res);
        assert_ne!(k_b1, k_lora);

        let req = anima_text_encode_request("1girl, sakura", Some(1024));
        assert!(req.include_final_norm);
        assert!(req.empty_prompt_zeros);
        assert!(!req.add_special_tokens);
        assert!(!req.parse_special);
        assert_eq!(req.max_tokens, 512);
        assert_eq!(req.expected_hidden_dim, Some(1024));

        let mut rec = TapRecorder::enabled();
        rec.record_f32("v.step0", Some(0), vec![1, 16, 4, 4], &[0.1_f32; 256]);
        assert!(rec.samples().iter().any(|s| s.name == "v.step0"));
    }

    #[test]
    fn explicit_size_snapping_emits_adjustment_warning() {
        let plugin = AnimaPlugin::new();
        let meta = PrepareMeta::default();

        let prep = plugin.prepare("generate", json!({"prompt": "sakura", "width": 1000, "height": 777}), &meta).unwrap();
        assert_eq!((&prep.features["width"], &prep.features["height"]), (&json!(1008), &json!(784)));
        assert_eq!(prep.adjustments.len(), 1);
        assert_eq!(
            (&prep.adjustments[0]["field"], &prep.adjustments[0]["kind"], &prep.adjustments[0]["requested"], &prep.adjustments[0]["applied"], &prep.adjustments[0]["source"]),
            (&json!("size"), &json!("adjusted"), &json!("1000x777"), &json!("1008x784"), &json!("handler"))
        );

        let single = plugin.prepare("generate", json!({"prompt": "sakura", "width": 1003}), &meta).unwrap();
        assert_eq!((&single.features["width"], &single.features["height"]), (&json!(1008), &json!(2048)));
        assert_eq!(single.adjustments[0]["applied"], json!("1008x2048"));

        let clamped = plugin.prepare("generate", json!({"prompt": "sakura", "width": 32, "height": 5000}), &meta).unwrap();
        assert_eq!((&clamped.features["width"], &clamped.features["height"]), (&json!(64), &json!(4096)));
        assert_eq!(clamped.adjustments.len(), 1);

        let exact = plugin.prepare("generate", json!({"prompt": "sakura", "width": 1024, "height": 1024}), &meta).unwrap();
        assert!(exact.adjustments.is_empty());
    }

    #[test]
    fn payload_loras_map_to_per_slot_activations_and_validate_bound_slots() {
        let plugin = AnimaPlugin::new();
        let prep = plugin
            .prepare("generate", json!({"prompt": "1girl", "loras": [{"slot": "style_a", "strength": 0.65}, {"slot": "muted_b", "strength": 0.0}]}), &PrepareMeta::default())
            .unwrap();
        assert_eq!(prep.lora_activations.len(), 2);
        assert!((prep.lora_activations["style_a"] - 0.65).abs() < 1e-6);
        assert_eq!(prep.lora_activations["muted_b"], 0.0);

        let err = plugin.validate_before_load(&prep, &WeightSlots::new()).unwrap_err().to_string();
        assert!(err.contains("style_a") && err.contains("not bound"));

        let tmp = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::open(tmp.path()).unwrap();
        let obj = store.put_bytes(&[0u8; 16]).unwrap();
        let hdr = tensorfs::format::Header::new(
            vec![obj], None,
            vec![tensorfs::format::Component { name: "transformer".into(), class: tensorfs::format::ClassRef::new("cozy", "0", "lora"), config: tensorfs::format::Config::new(), tensors: vec![], assets: BTreeMap::new(), config_file: None }],
            BTreeMap::new(),
        ).unwrap();
        let ck = Arc::new(store.checkpoint(&store.put_bytes(&hdr.to_cbor().unwrap()).unwrap()).unwrap());
        let mut weights = WeightSlots::new();
        for slot in ["style_a", "muted_b", "ambient_c"] {
            weights.insert_checkpoint(slot, Arc::clone(&ck), None);
        }
        assert!(plugin.validate_before_load(&prep, &weights).is_ok());
        assert!(!prep.lora_activations.contains_key("ambient_c"));
    }
}
