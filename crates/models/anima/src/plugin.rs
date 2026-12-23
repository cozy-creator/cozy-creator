//! Thin [`ModelPlugin`] and warm [`ModelSession`] adapter for **`Anima Base 1.0`** (`_/anima`),
//! delegating all planning, residency, graph capture, and execution directly to [`AnimaPipeline`]
//! (`strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use cozy_model_catalog::models::anima::{
    GenerateInput, GenerateInputFields, ImageInput, ImageInputFields, SPEC as ANIMA_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs,
    StagedMedia,
};
use serde_json::{Value, json};
use strassen::DType;
use strassen::DenoiseGeometry;
use strassen::adapter::{LoraSet, QuantPolicy};
use strassen::engine::Engine;
use strassen::tokenizer::{EncodeOptions, Tokenizer, TokenizerKind};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::qwen_image::QwenImage21VaeConfig;
use strassen_media::resize::{RoundingMode, cover_crop_region, resize_cover_crop_rgb8};
use strassen_model::media::staged_image_path as decode_staged_path;
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation,
    Result, RunCtx, TextEncodeRequest, VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY,
    WeightSlots, open_component_loader,
};
use tensorfs::store::Checkpoint;

use crate::conditioner::AnimaTextConditioner;
use crate::config::{
    ANIMA_CARD_NEGATIVE, ANIMA_CONDITIONER_COMPONENT, ANIMA_DEFAULT_CFG_INTERVAL_START,
    ANIMA_DEFAULT_CFG_INTERVAL_STOP, ANIMA_INPAINT_FADE_PX, ANIMA_INPAINT_FREED_SIGMA,
    ANIMA_INPAINT_GROW_PX, ANIMA_MAX_MEGAPIXELS, ANIMA_MAX_TEXT_TOKENS, ANIMA_MIN_MEGAPIXELS,
    AnimaConfig, AnimaTextConditionerConfig, anima_vae_config, default_guidance, default_steps,
    resolve_anima_size,
};
use crate::model::{CosmosTransformer3DModel, default_hw_budget};
use crate::pipeline::{
    AnimaGenerateParams, AnimaInpaintInput, AnimaParityTaps, AnimaPipeline, AnimaStartImage,
    AnimaVae,
};

// ============================================================================
// Normalized Internal Request & Qwen3-0.6B Text Encode Builder
// ============================================================================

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
    image: Option<StagedMedia>,
    strength: f64,
    mask_image: Option<StagedMedia>,
    inpaint_control: Option<StagedMedia>,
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

#[allow(clippy::too_many_arguments)]
fn finalize_normalized_request(
    entrypoint: &str,
    prompt_text: String,
    negative_prompt_opt: Option<String>,
    negative_prompt_explicit: bool,
    aspect_ratio: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    cfg_interval_start: f64,
    cfg_interval_stop: f64,
    first_block_cache: f64,
    seed_opt: Option<u64>,
    image: Option<StagedMedia>,
    strength: f64,
    mask_image: Option<StagedMedia>,
    control: Vec<Value>,
) -> Result<NormalizedAnimaRequest> {
    if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
        return Err(ModelError::InvalidInput(format!(
            "`denoise` ({strength}) must be finite and in (0.0, 1.0]"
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

    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let (width, height) = resolve_anima_size(aspect_ratio_str.as_deref(), megapixels)
        .map_err(ModelError::InvalidInput)?;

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
        image,
        strength,
        mask_image,
        inpaint_control,
    })
}

fn consume_generate_inputs(
    inputs: GenerateInput,
    negative_prompt_explicit: bool,
) -> Result<NormalizedAnimaRequest> {
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        image,
        denoise: strength,
        control,
        steps,
        guidance,
        negative_prompt,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache,
        mask,
    } = inputs.into_fields();
    finalize_normalized_request(
        "generate",
        prompt,
        negative_prompt,
        negative_prompt_explicit,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        cfg_interval_start,
        cfg_interval_stop,
        first_block_cache,
        seed,
        image,
        strength,
        mask,
        control,
    )
}

fn consume_image_inputs(
    inputs: ImageInput,
    negative_prompt_explicit: bool,
) -> Result<NormalizedAnimaRequest> {
    let ImageInputFields {
        prompt,
        image,
        denoise: strength,
        control,
        aspect_ratio,
        megapixels: mp_str,
        negative_prompt,
        seed,
        mask,
    } = inputs.into_fields();
    let mp_val: f64 = mp_str
        .trim()
        .parse()
        .map_err(|_| ModelError::InvalidInput(format!("invalid `megapixels` value {mp_str:?}")))?;
    finalize_normalized_request(
        "image",
        prompt,
        negative_prompt,
        negative_prompt_explicit,
        aspect_ratio,
        Some(mp_val),
        None,
        None,
        ANIMA_DEFAULT_CFG_INTERVAL_START,
        ANIMA_DEFAULT_CFG_INTERVAL_STOP,
        0.0,
        seed,
        image,
        strength,
        mask,
        control,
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
    features.insert("num_images".into(), Value::from(1u32));
    features.insert("turbo".into(), Value::from(false));
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref ar) = req.aspect_ratio {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    features.insert("output_format".into(), Value::from(ImageFormat::Webp.as_str()));
    features.insert("cfg_interval_start".into(), Value::from(req.cfg_interval_start));
    features.insert("cfg_interval_stop".into(), Value::from(req.cfg_interval_stop));
    if req.first_block_cache > 0.0 {
        features.insert("first_block_cache".into(), Value::from(req.first_block_cache));
    }
    if req.image.is_some() {
        features.insert("img2img".into(), Value::from(true));
        features.insert("strength".into(), Value::from(req.strength));
    }
    if req.mask_image.is_some() || req.inpaint_control.is_some() {
        features.insert("inpaint".into(), Value::from(true));
    }

    let geometry =
        DenoiseGeometry::image(req.width, req.height).with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET);
    let text_pre_encode =
        (!req.prompt_text.is_empty()).then(|| anima_text_encode_request(&req.prompt_text, None));

    let entrypoint = req.entrypoint.clone();
    PreparedInvocation {
        features,
        geometry: Some(geometry),
        adjustments: Vec::new(),
        text_pre_encode,
        turbo: false,
        ..PreparedInvocation::new(entrypoint, req)
    }
}

// ============================================================================
// Warm ModelSession (Resident Cosmos DiT + AnimaTextConditioner + QwenImageRgb VAE)
// ============================================================================

/// Resident warm GPU/CPU session for `Anima Base 1.0`.
///
/// Field declaration order ensures `pipeline` drops BEFORE `engine`.
pub struct AnimaSession {
    pub pipeline: AnimaPipeline,
    pub t5_tokenizer: Arc<Tokenizer>,
    pub lora_epoch: u64,
    pub engine: Arc<Engine>,
}

impl AnimaSession {
    pub fn new(
        engine: Arc<Engine>,
        pipeline: AnimaPipeline,
        t5_tokenizer: Arc<Tokenizer>,
    ) -> Self {
        Self {
            pipeline,
            t5_tokenizer,
            lora_epoch: 0,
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
        self.pipeline.drain_ephemeral();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// AnimaPlugin (`ModelPlugin` Thin Adapter)
// ============================================================================

/// Strassen [`ModelPlugin`] implementation for `_/anima`.
#[derive(Debug, Clone)]
pub struct AnimaPlugin {
    use_graphs: bool,
}

impl Default for AnimaPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimaPlugin {
    pub fn new() -> Self {
        Self { use_graphs: true }
    }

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
        ctx.ensure_session::<AnimaSession>(self)?;

        let engine = Arc::clone(ctx.engine());
        let usable_hint = ctx
            .weights()
            .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let cap_hint = ctx
            .invoke_meta()
            .vram_cap_bytes
            .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
        let mut hw_budget = default_hw_budget(&engine, usable_hint, cap_hint);
        hw_budget.steps = req.steps.max(1);

        let yield_gate = ctx.yield_gate().cloned();
        let cancel_flag = Arc::clone(ctx.cancellation());
        let ctx_loras = Arc::clone(ctx.loras());

        let (src_dim, t5_tokenizer) = {
            let sess = ctx.session_as_mut::<AnimaSession>()?;
            sess.pipeline.set_hw_budget(hw_budget);
            sess.pipeline.set_yield_gate(yield_gate);
            if !ctx_loras.is_empty() && !Arc::ptr_eq(&sess.pipeline.loras, &ctx_loras) {
                sess.set_loras(Arc::clone(&ctx_loras))?;
            }
            (
                sess.pipeline.conditioner.config.source_dim,
                Arc::clone(&sess.t5_tokenizer),
            )
        };

        // 1. Extract positive (and optional negative) Qwen3-0.6B `FinalNorm` hidden states + T5 IDs.
        ctx.set_stage("loading text encoder");
        let pos_req = anima_text_encode_request(&req.prompt_text, Some(src_dim));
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
        let (pos_seq, pos_dim) = validate_text_embed_shape(&pos_out.shape, src_dim, "prompt")?;
        let pos_bf16 = pos_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            ctx.tap_f32("text.hidden", None, vec![pos_seq, pos_dim], &pos_out.to_f32_vec());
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
                ModelError::InvalidInput("Anima `mask` requires a start `image`".into())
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

        if cancel_flag.load(Ordering::Acquire) {
            return Err(ModelError::Cancelled);
        }
        let gen_params = AnimaGenerateParams {
            width: req.width,
            height: req.height,
            steps: req.steps,
            guidance_scale: req.guidance_scale,
            cfg_interval: interval,
            first_block_cache: req.first_block_cache,
            seed: req.seed,
            start_image,
            inpaint,
            ..AnimaGenerateParams::default()
        };

        let neg_ref = neg_data
            .as_ref()
            .map(|(bf16, seq, t5)| (bf16.as_slice(), *seq, t5.input_ids.as_slice()));

        let tap_enabled = ctx.tap_enabled();
        let mut parity_taps = tap_enabled.then(AnimaParityTaps::default);
        ctx.set_stage("denoising");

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
            ModelError::Execution("AnimaPipeline produced no decoded image (VAE missing)".into())
        })?;
        let (out_w, out_h) = (rgba.width as u32, rgba.height as u32);

        if let Some(taps) = parity_taps {
            if let Some((shape, vals)) = taps.v_step0 {
                ctx.tap_f32("v.step0", Some(0), shape, &vals);
            }
            if let Some((shape, vals)) = taps.latent_final {
                ctx.tap_f32("latent.final", None, shape, &vals);
            }
        }

        ctx.set_stage("decoding");
        let artifact = strassen_model::emit_rgba8_image(
            ctx,
            &rgba.data,
            out_w,
            out_h,
            ImageFormat::Webp,
            Some(req.seed),
            Some(req.prompt_text.clone()),
            false,
        )?;

        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);
        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = out_w;
        meta_mut.height = out_h;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
        meta_mut.seed = req.seed;
        meta_mut.format = ImageFormat::Webp;
        meta_mut.peak_vram_bytes = peak_vram_bytes;

        Ok(ModelOutput::Image(artifact))
    }
}

impl ModelPlugin for AnimaPlugin {
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &ANIMA_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let usable_hint = weights
            .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let cap_hint = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let hw_budget = default_hw_budget(&engine, usable_hint, cap_hint);
        let shared_loras = Arc::new(RwLock::new(LoraSet::empty_arc()));

        if let Some(dit_ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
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
                        .find(|(_, c)| c.header().component(ANIMA_CONDITIONER_COMPONENT).is_some())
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

            let transformer = CosmosTransformer3DModel::from_checkpoint(
                Arc::clone(&engine),
                Arc::clone(dit_ckpt),
                Arc::clone(&shared_loras),
                self.use_graphs,
                hw_budget,
            )?;
            let conditioner = AnimaTextConditioner::from_checkpoint(
                Arc::clone(&engine),
                cond_source,
                shared_loras,
                hw_budget,
            )?;

            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| anima_vae_config());
            let vae_loader =
                open_component_loader(&engine, &vae_source, "vae", QuantPolicy::force_bf16())?;
            let vae = AnimaVae::load(vae_cfg, &vae_loader)
                .map_err(|e| ModelError::Weights(format!("Anima VAE load failed: {e}")))?;

            let t5_tokenizer = load_anima_t5_tokenizer(dit_ckpt, weights)?;
            let pipeline = AnimaPipeline::new(transformer, conditioner, Some(vae));
            return Ok(Box::new(AnimaSession::new(engine, pipeline, t5_tokenizer)));
        }

        if let Some(dit_loader) = weights.loader("transformer") {
            let dit_cfg = weights
                .resource::<AnimaConfig>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(AnimaConfig::tiny_test);
            let dit_seed = dit_loader.synthetic_seed().unwrap_or(42);
            let transformer = CosmosTransformer3DModel::synthetic(
                Arc::clone(&engine),
                dit_cfg,
                dit_seed,
                DType::Bf16,
                Arc::clone(&shared_loras),
                self.use_graphs,
            )?;

            let cond_loader = weights.loader("text_conditioner").ok_or_else(|| {
                ModelError::Weights(
                    "Anima loader mode requires `text_conditioner` WeightLoader slot".into(),
                )
            })?;
            let cond_cfg = weights
                .resource::<AnimaTextConditionerConfig>("conditioner_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(AnimaTextConditionerConfig::tiny_test);
            let conditioner = AnimaTextConditioner::synthetic(
                Arc::clone(&engine),
                cond_cfg,
                cond_loader.synthetic_seed().unwrap_or(dit_seed + 1),
                DType::Bf16,
                shared_loras,
            )?;

            let vae = if let Some(vae_loader) = weights.loader("vae") {
                let vae_cfg = weights
                    .resource::<QwenImage21VaeConfig>("vae_config")
                    .map(|c| (*c).clone())
                    .unwrap_or_else(anima_vae_config);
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

            let mut pipeline = AnimaPipeline::new(transformer, conditioner, vae);
            pipeline.set_hw_budget(hw_budget);
            return Ok(Box::new(AnimaSession::new(engine, pipeline, t5_tokenizer)));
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
        let canonical_ep = match entrypoint {
            "" | "generate" => "generate",
            "image" => "image",
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, image)",
                    ANIMA_SPEC.id
                )));
            }
        };
        let mut normalized = self.normalize_request(canonical_ep, payload)?;
        let mut negative_prompt_explicit = false;
        if let Some(obj) = normalized.as_object_mut() {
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

            if let Some(Value::Object(p_obj)) = obj.get("prompt") {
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
                        return Err(ModelError::InvalidInput(
                            "`prompt.text` must be a string".into(),
                        ));
                    }
                };
                obj.insert("prompt".to_owned(), Value::String(text));
            }

            negative_prompt_explicit = obj.get("negative_prompt").is_some_and(|v| !v.is_null());

            if canonical_ep == "image" {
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
                    return Err(ModelError::InvalidInput("`megapixels` must be finite".into()));
                }
                obj.insert("megapixels".to_owned(), json!(parsed));
            }
        }

        let req = match canonical_ep {
            "image" => {
                let parsed = ImageInput::from_wire_value(normalized)?;
                consume_image_inputs(parsed, negative_prompt_explicit)?
            }
            _ => {
                let parsed = GenerateInput::from_wire_value(normalized)?;
                consume_generate_inputs(parsed, negative_prompt_explicit)?
            }
        };
        Ok(build_prepared_invocation(req, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedAnimaRequest>()?;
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
        self.execute_normalized(ctx, prepared.into_request::<NormalizedAnimaRequest>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let neg_explicit = inputs.negative_prompt.is_some();
        let req = consume_generate_inputs(inputs, neg_explicit)?;
        let mut prepared = PreparedInvocation::new(GenerateInput::ENTRYPOINT, req);
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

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
    use crate::model::{populate_synthetic_cosmos_weights, record_cosmos_dit_graph};
    use cozy_plugin_spec::SchemaError;
    use strassen::SmArch;
    use strassen::exec::CudaExecBackend;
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
        check_ep("generate", GenerateInput::FIELDS);
        check_ep("image", ImageInput::FIELDS);
    }

    #[test]
    fn prepare_sizing_controls_and_loud_refusals() {
        let plugin = AnimaPlugin::new();
        let meta = PrepareMeta::default();

        assert_eq!(resolve_anima_size(None, None).unwrap(), (2048, 2048));
        assert_eq!(resolve_anima_size(Some("16:9"), None).unwrap(), (2720, 1536));
        assert_eq!(resolve_anima_size(Some("1:1"), Some(2.25)).unwrap(), (1536, 1536));
        assert_eq!(resolve_anima_size(Some("1:1"), Some(1.0)).unwrap(), (1024, 1024));

        let prep = plugin
            .prepare(
                "image",
                json!({
                    "prompt": {"text": "a cat"},
                    "megapixels": "2.25",
                    "denoise": 0.85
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

        let prep_empty_neg = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": "sakura",
                    "negative_prompt": "",
                    "cfg_interval_start": 0.15,
                    "cfg_interval_stop": 0.70,
                    "first_block_cache": 0.05
                }),
                &meta,
            )
            .unwrap();
        let req_neg = prep_empty_neg
            .request
            .downcast_ref::<NormalizedAnimaRequest>()
            .unwrap();
        assert_eq!(req_neg.negative_prompt, "");
        assert!((req_neg.cfg_interval_start - 0.15).abs() < 1e-6);
        assert!((req_neg.cfg_interval_stop - 0.70).abs() < 1e-6);
        assert!((req_neg.first_block_cache - 0.05).abs() < 1e-6);

        for kind in ["depth", "pose", "lineart", "sketch"] {
            let err = plugin
                .prepare("generate", json!({"control": [{"kind": kind, "strength": 0.8}]}), &meta)
                .unwrap_err()
                .to_string();
            assert!(err.contains(kind) && err.contains("inpaint"));
            assert!(
                plugin
                    .prepare("generate", json!({"control": [{"kind": kind, "strength": 0.0}]}), &meta)
                    .is_ok()
            );
        }

        let retired = plugin
            .prepare("generate", json!({"prompt": "sakura", "reference_strength": 0.5}), &meta)
            .unwrap_err();
        assert!(matches!(
            retired,
            ModelError::Schema(SchemaError::RetiredField { ref field, .. })
                if field == "reference_strength"
        ));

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

        for bad in [
            json!({"prompt": "sakura", "width": 1000, "height": 777}),
            json!({"prompt": "hi", "loras": [{"slot": "s", "strength": 0.5}]}),
            json!({"prompt": "hi", "output_format": "png"}),
        ] {
            let err = plugin.prepare("generate", bad, &meta).unwrap_err();
            assert!(matches!(err, ModelError::Schema(SchemaError::UnknownField { .. })));
        }
    }

    // Replaces legacy `GraphKey` invalidation test with `OpGraph::fingerprint` distinctness
    // across `(batch=1 vs batch=2, resolution, txt_tokens)` on `strassen::author`.
    #[test]
    fn graph_fingerprint_invalidation_text_encode_request_and_tap_recorder() {
        let cfg = AnimaConfig::tiny_test();
        let mut be = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
        let res = populate_synthetic_cosmos_weights(&cfg, 7, DType::Bf16, &mut be).unwrap();

        let g_b1 = record_cosmos_dit_graph(&cfg, 1, 4, 4, 8, DType::Bf16, &res).unwrap();
        let g_b1_same = record_cosmos_dit_graph(&cfg, 1, 4, 4, 8, DType::Bf16, &res).unwrap();
        let g_b2 = record_cosmos_dit_graph(&cfg, 2, 4, 4, 8, DType::Bf16, &res).unwrap();
        let g_res = record_cosmos_dit_graph(&cfg, 1, 8, 8, 8, DType::Bf16, &res).unwrap();
        let g_txt = record_cosmos_dit_graph(&cfg, 1, 4, 4, 12, DType::Bf16, &res).unwrap();
        assert_eq!(g_b1.fingerprint, g_b1_same.fingerprint);
        assert_ne!(g_b1.fingerprint, g_b2.fingerprint);
        assert_ne!(g_b1.fingerprint, g_res.fingerprint);
        assert_ne!(g_b1.fingerprint, g_txt.fingerprint);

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
}
