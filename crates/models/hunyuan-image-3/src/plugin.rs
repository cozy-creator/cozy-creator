//! Strassen [`ModelPlugin`] and warm [`ModelSession`] for **`Hunyuan-Image-3`**
//! (`_/hunyuan-image-3`) backed by `strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`.
//!
//! Single-source-of-truth schema flattened directly from
//! [`cozy_model_catalog::models::hunyuan_image_3`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unused_variables)]`, and `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every
//! advertised field is guaranteed to be consumed. Zero `#[cfg(feature = "cuda")]`, zero manual
//! VRAM/graph/lane/reclaim plumbing.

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
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, PromptInput,
    StagedInputs, StagedMedia, TextArtifact,
};
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionBackend, InferenceProfile, LoraSet, QuantPolicy, QuantPreference,
};
use strassen::engine::Engine;
use strassen::exec::HardwareBudget;
use strassen::tokenizer::Tokenizer;
use strassen::{DType, DenoiseGeometry, QuantLane};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin,
    PrepareMeta, PreparedInvocation, Result, RunCtx, VRAM_BUDGET_BYTES_RESOURCE_KEY,
    VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots, decode_staged_image_rgb,
};
use tensorfs::store::Checkpoint;

use crate::config::{
    COMPONENT_NAME, HUNYUAN_MAX_NEW_TOKENS, HUNYUAN_MAX_PICTURES, HUNYUAN_THINK_TEMPERATURE,
    HUNYUAN_THINK_TOP_K, HUNYUAN_THINK_TOP_P, HunyuanImage3Config, ResolutionGroup,
    default_guidance, default_steps, resolve_hunyuan_image_3_size,
};
use crate::pipeline::{
    HUNYUAN_HIRES_DISTIL_STEPS, HUNYUAN_HIRES_INSTRUCT_STEPS, HUNYUAN_HIRES_THRESHOLD_MP,
    HUNYUAN_MAX_MEGAPIXELS, HUNYUAN_MIN_MEGAPIXELS, HunyuanGenerateOptions, HunyuanImage3Pipeline,
    HunyuanParityTaps, HunyuanPictureInput, extract_recaption,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Request Settings Validation (`#5355`: Loud Refusal of Unsupported Overrides)
// ============================================================================

fn validate_quant_policy_supported(policy: &QuantPolicy, act_dtype: DType) -> Result<()> {
    let allowed_lane = match act_dtype {
        DType::Bf16 => QuantLane::Bf16,
        DType::Fp16 => QuantLane::Fp16,
        _ => QuantLane::Bf16,
    };
    let pref_ok = matches!(
        (policy.preference, act_dtype),
        (QuantPreference::Auto, _)
            | (QuantPreference::ForceBf16, DType::Bf16)
            | (QuantPreference::ForceFp16, DType::Fp16)
    );
    let overrides_ok = policy
        .layer_overrides
        .values()
        .all(|&lane| lane == allowed_lane);
    if !pref_ok || !overrides_ok {
        return Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 strassen::author dense execution path cannot honor explicit quant policy {policy:?} on {act_dtype}"
        )));
    }
    Ok(())
}

fn validate_request_settings(ctx: &RunCtx<'_>, act_dtype: DType) -> Result<()> {
    if let Some(backend) = ctx.attention_backend()
        && backend != AttentionBackend::Auto
    {
        return Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 strassen::author selects attention kernels from the Strassen kernel table and cannot honor explicit attention backend {backend:?}"
        )));
    }
    validate_quant_policy_supported(ctx.quant_policy(), act_dtype)?;
    match ctx.profile() {
        InferenceProfile::Exact | InferenceProfile::Quality => Ok(()),
        other => Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 strassen::author lossless execution path cannot honor explicit inference profile {other:?}"
        ))),
    }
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
    pictures: Vec<PreparedPicture>,
    has_edit_target: bool,
    target_size: Option<(usize, usize)>,
    planned_width: u32,
    planned_height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    steps: usize,
    guidance_scale: f32,
    seed: u64,
    turbo: bool,
    max_new_tokens: usize,
    thinking: bool,
    temperature: f32,
    top_p: f32,
}

fn parse_direct_pictures(raw: Vec<Value>) -> Result<(Vec<PreparedPicture>, bool)> {
    if raw.len() > HUNYUAN_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
            raw.len()
        )));
    }
    let mut direct = PromptInput::default();
    for (i, value) in raw.into_iter().enumerate() {
        let field = format!("pictures[{i}]");
        let mut name = String::new();
        let mut role = None;
        let media = if let Value::Object(mut obj) = value {
            role = serde_json::from_value(obj.remove("role").unwrap_or(Value::Null))
                .map_err(|e| ModelError::InvalidInput(format!("{field}.role: {e}")))?;
            name = obj
                .remove("name")
                .or_else(|| obj.remove("key"))
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            match obj.remove("image") {
                Some(image) => StagedMedia::from_wire_value(&format!("{field}.image"), image)?,
                None => StagedMedia::from_wire_value(&field, Value::Object(obj))?,
            }
        } else {
            StagedMedia::from_wire_value(&field, value)?
        };
        direct.references.push(cozy_plugin_spec::PromptReference {
            name,
            role,
            media,
            description: None,
            placement_box: None,
            asset_type: None,
            use_audio: false,
            voice_owner: None,
            character_sheet: None,
            began_s: None,
        });
    }
    let (_, pictures, edit) = parse_prompt_pictures(direct)?;
    Ok((pictures, edit))
}

fn parse_prompt_pictures(mut prompt: PromptInput) -> Result<(String, Vec<PreparedPicture>, bool)> {
    if prompt.references.len() > HUNYUAN_MAX_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
            prompt.references.len()
        )));
    }
    let edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    let pictures = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(i, r)| PreparedPicture {
            name: r.name,
            media: r.media,
            is_edit: i == 0 && edit,
        })
        .collect();
    Ok((prompt.text, pictures, edit))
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
    steps_opt: Option<i64>,
    guidance_opt: Option<f64>,
    seed_opt: Option<u64>,
    turbo: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let (prompt_text, prompt_pics, prompt_has_edit) = parse_prompt_pictures(prompt_input)?;
    let (pictures, has_edit_target) = if !direct_pictures.is_empty() {
        parse_direct_pictures(direct_pictures)?
    } else {
        (prompt_pics, prompt_has_edit)
    };

    let rg = ResolutionGroup::hunyuan_1024();
    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let target_size = aspect_ratio.as_ref().map(|ar| {
        let rw = (ar.width_part() * 1000.0).round().max(1.0) as usize;
        let rh = (ar.height_part() * 1000.0).round().max(1.0) as usize;
        rg.get_target_size(rw, rh)
    });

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

    let (planned_width, planned_height) =
        resolve_hunyuan_image_3_size(aspect_ratio_str.as_deref(), megapixels)
            .map_err(ModelError::InvalidInput)?;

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

    Ok(NormalizedHunyuanRequest {
        entrypoint: entrypoint.to_owned(),
        think_only: false,
        prompt_text,
        pictures,
        has_edit_target,
        target_size,
        planned_width,
        planned_height,
        aspect_ratio: aspect_ratio_str,
        megapixels,
        steps,
        guidance_scale,
        seed: seed_opt.unwrap_or(42),
        turbo: effective_turbo,
        max_new_tokens: HUNYUAN_MAX_NEW_TOKENS,
        thinking: true,
        temperature: HUNYUAN_THINK_TEMPERATURE,
        top_p: HUNYUAN_THINK_TOP_P,
    })
}

fn consume_generate_inputs(
    inputs: GenerateInput,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let GenerateInputFields {
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        seed,
    } = inputs.into_fields();
    finalize_image_request(
        "generate",
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        seed,
        false,
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: GenerateTurboInput,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let GenerateTurboInputFields {
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        seed,
    } = inputs.into_fields();
    finalize_image_request(
        "generate_turbo",
        prompt,
        pictures,
        aspect_ratio,
        megapixels,
        steps,
        guidance,
        seed,
        true,
        meta,
    )
}

fn consume_image_inputs(
    inputs: ImageInput,
    meta: &PrepareMeta,
) -> Result<NormalizedHunyuanRequest> {
    let ImageInputFields {
        prompt,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
    } = inputs.into_fields();
    finalize_image_request(
        "image",
        prompt,
        Vec::new(),
        aspect_ratio,
        Some(megapixels as f64),
        None,
        None,
        seed,
        turbo,
        meta,
    )
}

fn consume_think_inputs(inputs: ThinkInput) -> Result<NormalizedHunyuanRequest> {
    let ThinkInputFields {
        prompt,
        images,
        aspect_ratio,
        max_tokens,
        thinking,
        temperature,
        top_p,
        seed,
    } = inputs.into_fields();

    let parsed_pics: Vec<PreparedPicture> = images
        .into_iter()
        .map(|media| PreparedPicture {
            name: String::new(),
            media,
            is_edit: false,
        })
        .collect();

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
            if !t.is_finite() || !(0.0..=10.0).contains(&t) {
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
        pictures: parsed_pics,
        has_edit_target: false,
        target_size,
        planned_width,
        planned_height,
        aspect_ratio: aspect_ratio_str,
        megapixels: None,
        steps: default_steps(true),
        guidance_scale: default_guidance(),
        seed: seed.unwrap_or(42),
        turbo: true,
        max_new_tokens: (max_tokens as usize).clamp(1, 8192),
        thinking,
        temperature: temp,
        top_p: nucleus,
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
    features.insert("num_images".into(), Value::from(1u32));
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
        Value::from(ImageFormat::Webp.as_str()),
    );
    features.insert("reference_count".into(), Value::from(req.pictures.len()));
    if let Some(mp) = req.megapixels {
        features.insert("megapixels".into(), Value::from(mp));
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
    let turbo = req.turbo;
    PreparedInvocation {
        features,
        geometry: Some(geometry),
        adjustments: Vec::new(),
        text_pre_encode: None,
        turbo,
        ..PreparedInvocation::new(entrypoint, req)
    }
}

// ============================================================================
// Warm ModelSession (Resident `strassen::author` 83B MoE Pipeline)
// ============================================================================

/// Resident warm GPU/CPU session for `Hunyuan-Image-3`.
///
/// Field declaration order is safety-critical: `pipeline` (owning `CudaExecBackend`) drops
/// BEFORE `engine`.
pub struct HunyuanImage3Session {
    pub pipeline: HunyuanImage3Pipeline,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub engine: Arc<Engine>,
}

impl HunyuanImage3Session {
    pub fn new(engine: Arc<Engine>, pipeline: HunyuanImage3Pipeline) -> Self {
        Self {
            pipeline,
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
        self.pipeline.release_ephemeral();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// HunyuanImage3Plugin (`ModelPlugin` on `strassen::author`)
// ============================================================================

/// Strassen [`ModelPlugin`] implementation for `_/hunyuan-image-3`.
#[derive(Debug, Clone)]
pub struct HunyuanImage3Plugin {
    use_graphs: bool,
}

impl Default for HunyuanImage3Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl HunyuanImage3Plugin {
    pub fn new() -> Self {
        Self { use_graphs: true }
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedHunyuanRequest,
    ) -> Result<ModelOutput> {
        validate_request_settings(ctx, DType::Bf16)?;
        ctx.ensure_session::<HunyuanImage3Session>(self)?;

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

        let engine = Arc::clone(ctx.engine());
        let cancel_token = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let req_loras = (!ctx.loras().is_empty()).then(|| Arc::clone(ctx.loras()));

        if req.think_only {
            let hw_budget = build_hardware_budget(ctx, 1);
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
                let prev_loras = sess.pipeline.loras();
                if let Some(ref loras) = req_loras {
                    sess.pipeline.set_loras(Some(Arc::clone(loras)));
                }
                sess.pipeline.set_hardware_budget(hw_budget);
                sess.pipeline.set_cancel_token(Arc::clone(&cancel_token));
                sess.pipeline.set_yield_gate(yield_gate);

                let refs_res = sess.pipeline.encode_references(&pictures, req.seed);
                let think_res = refs_res.and_then(|refs| {
                    let pick_size = req.target_size.is_none() && !req.has_edit_target;
                    sess.pipeline.think_with_sampling(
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
                                sink.on_progress(
                                    progress_steps,
                                    max_toks.max(progress_steps),
                                    None,
                                );
                            }
                        },
                    )
                });
                if req_loras.is_some() {
                    sess.pipeline.set_loras(prev_loras);
                }
                let (cot, picked_size, _stats) = think_res?;
                let peak = engine.mem_info().map_or(0, |(used, _)| used);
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
            return Ok(ModelOutput::Text(TextArtifact {
                text,
                finish_reason: Some("stop".into()),
                prompt_tokens: None,
                completion_tokens: u32::try_from(progress_steps).ok(),
            }));
        }

        // Paint path (`generate`, `generate_turbo`, `image`).
        let use_meanflow = {
            let sess = ctx.session_as_mut::<HunyuanImage3Session>()?;
            sess.pipeline.config.use_meanflow
        };
        let first_pic_dims = pictures
            .first()
            .map(|p| (p.width as u32, p.height as u32));
        let effective_target_size = resolve_hunyuan_effective_target_size(
            req.target_size,
            req.has_edit_target,
            first_pic_dims,
        );
        // Owner decision (2026-12-18): default Hunyuan-Image-3 to 4.0 MP unless `megapixels`
        // was specified.
        let effective_megapixels = req.megapixels.or(Some(DEFAULT_IMAGE_MEGAPIXELS));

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
        let hw_budget = build_hardware_budget(ctx, planned_total_steps);

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let opts = HunyuanGenerateOptions {
            prompt: req.prompt_text.clone(),
            pictures,
            target_size: effective_target_size,
            target_megapixels: effective_megapixels,
            steps: req.steps.max(1),
            guidance: req.guidance_scale,
            seed: req.seed,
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
            let prev_loras = sess.pipeline.loras();
            if let Some(ref loras) = req_loras {
                sess.pipeline.set_loras(Some(Arc::clone(loras)));
            }
            sess.pipeline.set_hardware_budget(hw_budget);
            sess.pipeline.set_cancel_token(Arc::clone(&cancel_token));
            sess.pipeline.set_yield_gate(yield_gate);

            let sink_cell = std::cell::RefCell::new(sink);
            let res = sess.pipeline.generate_image_with_taps(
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
            );
            if req_loras.is_some() {
                sess.pipeline.set_loras(prev_loras);
            }
            res?
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let rewritten_prompt = (out.cot.is_some() && !out.caption.is_empty()).then_some(out.caption);
        let peak_vram_bytes = engine.mem_info().map_or(0, |(used, _)| used);

        if let Some(taps) = parity_taps {
            if let Some((shape, vals)) = taps.v_step0 {
                ctx.tap_f32("v.step0", Some(0), shape, &vals);
            }
            if let Some((shape, vals)) = taps.latent_final {
                ctx.tap_f32("latent.final", None, shape, &vals);
            }
        }

        let out_w = out.width as u32;
        let out_h = out.height as u32;
        ctx.set_stage("decoding");
        let final_prompt = rewritten_prompt.unwrap_or(req.prompt_text);
        let artifact = strassen_model::emit_rgb8_image(
            ctx,
            &out.rgb,
            out_w,
            out_h,
            ImageFormat::Webp,
            Some(req.seed),
            Some(final_prompt.clone()),
        )?;
        ctx.progress(1, 1);

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = final_prompt;
        meta_mut.width = out_w;
        meta_mut.height = out_h;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
        meta_mut.seed = req.seed;
        meta_mut.format = ImageFormat::Webp;
        meta_mut.references = bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;

        Ok(ModelOutput::Image(artifact))
    }
}

impl ModelPlugin for HunyuanImage3Plugin {
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &HUNYUAN_IMAGE_3_SPEC
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let quant_policy = weights.quant_policy();
        validate_quant_policy_supported(&quant_policy, DType::Bf16)?;

        let pipeline = if let Some(ckpt) = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
        {
            let comp_name = weights
                .component_name("transformer")
                .or_else(|| weights.component_name("model"))
                .unwrap_or(COMPONENT_NAME);
            let tokenizer = load_checkpoint_tokenizer(ckpt, weights)?;
            HunyuanImage3Pipeline::from_checkpoint(
                Arc::clone(&engine),
                Arc::clone(ckpt),
                comp_name,
                DType::Bf16,
                self.use_graphs,
            )?
            .with_tokenizer(tokenizer)?
        } else if let Some(loader) = weights
            .loader("transformer")
            .or_else(|| weights.loader("model"))
        {
            let cfg = weights
                .resource::<HunyuanImage3Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(HunyuanImage3Config::distil);
            let seed = loader.synthetic_seed().unwrap_or(42);
            let mut pipeline =
                HunyuanImage3Pipeline::synthetic(Arc::clone(&engine), cfg, DType::Bf16, seed)?;
            if let Some(tok) = weights.resource::<Tokenizer>("tokenizer") {
                pipeline = pipeline.with_tokenizer((*tok).clone())?;
            }
            pipeline
        } else {
            return Err(ModelError::Weights(
                "Hunyuan-Image-3 requires `transformer` or `model` checkpoint / WeightLoader slot"
                    .into(),
            ));
        };

        Ok(Box::new(HunyuanImage3Session::new(engine, pipeline)))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let canonical_ep = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" => "generate_turbo",
            "image" => "image",
            "think" => "think",
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}` (supported: generate, generate_turbo, image, think)",
                    HUNYUAN_IMAGE_3_SPEC.id
                )));
            }
        };
        let normalized_payload = self.normalize_request(canonical_ep, payload)?;

        let req = match canonical_ep {
            "generate" => {
                let parsed = GenerateInput::from_wire_value(normalized_payload)?;
                consume_generate_inputs(parsed, meta)?
            }
            "generate_turbo" => {
                let parsed = GenerateTurboInput::from_wire_value(normalized_payload)?;
                consume_generate_turbo_inputs(parsed, meta)?
            }
            "image" => {
                let parsed = ImageInput::from_wire_value(normalized_payload)?;
                consume_image_inputs(parsed, meta)?
            }
            "think" => {
                let parsed = ThinkInput::from_wire_value(normalized_payload)?;
                consume_think_inputs(parsed)?
            }
            _ => unreachable!(),
        };
        Ok(build_prepared_invocation(req, meta))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedHunyuanRequest>()?;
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
        self.execute_normalized(ctx, prepared.into_request::<NormalizedHunyuanRequest>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let req = consume_generate_inputs(inputs, &meta)?;
        let mut prepared = PreparedInvocation::new(GenerateInput::ENTRYPOINT, req);
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

/// Read the checkpoint's embedded `tokenizer.json` asset bytes (checking `model` first, then
/// any component in the checkpoint, or a host-bound `"tokenizer"` resource).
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

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::SchemaError;
    use strassen_model::TapRecorder;

    #[test]
    fn direct_and_prompt_picture_roles_have_identical_stable_order() {
        let raw = vec![
            json!({"name":"one","image":"a"}),
            json!({"name":"two","image":"b","role":"edit"}),
            json!({"name":"three","image":"c"}),
        ];
        let prompt = PromptInput::from_wire_value("prompt", json!({"references":raw})).unwrap();
        let (_, from_prompt, edited) = parse_prompt_pictures(prompt).unwrap();
        let (direct, direct_edited) = parse_direct_pictures(raw).unwrap();
        assert!(edited && direct_edited);
        for pictures in [direct, from_prompt] {
            assert_eq!(
                pictures.iter().map(|p| p.media.id()).collect::<Vec<_>>(),
                ["b", "a", "c"]
            );
            assert!(pictures[0].is_edit && !pictures[1].is_edit && !pictures[2].is_edit);
        }
        assert!(
            parse_direct_pictures(vec![
                json!({"role":"edit","image":"a"}),
                json!({"role":"edit","image":"b"})
            ])
            .is_err()
        );
    }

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
        check_ep("generate", GenerateInput::FIELDS);
        check_ep("generate_turbo", GenerateTurboInput::FIELDS);
        check_ep("image", ImageInput::FIELDS);
        check_ep("think", ThinkInput::FIELDS);
    }

    #[test]
    fn prepare_enforces_retired_unknown_and_defaults() {
        let plugin = HunyuanImage3Plugin::new();
        let meta = PrepareMeta::default();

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

        let err = plugin
            .prepare(
                "generate",
                json!({"prompt": "hi", "keep_unchanged": true}),
                &meta,
            )
            .unwrap_err();
        assert!(
            matches!(err, ModelError::Schema(SchemaError::RetiredField { ref field, .. }) if field == "keep_unchanged")
        );

        let unknown = plugin
            .prepare("generate", json!({"prompt": "hi", "bogus_flag": 123}), &meta)
            .unwrap_err();
        assert!(matches!(unknown, ModelError::Schema(SchemaError::UnknownField { .. })));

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
                    "prompt": {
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
        plugin
            .resolve_staged_prepared(&mut prepared, &staged)
            .unwrap();

        let req = prepared
            .request
            .downcast_ref::<NormalizedHunyuanRequest>()
            .unwrap();
        assert!(req.has_edit_target);
        assert_eq!(req.pictures.len(), 2);
        assert_eq!(req.pictures[0].name, "cafe");
        assert_eq!(req.pictures[1].name, "alice");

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
    fn tap_recorder_captures_hunyuan_taps() {
        let mut rec = TapRecorder::enabled();
        rec.record_f32("v.step0", Some(0), vec![1, 8, 4, 4], &[0.5_f32; 128]);
        rec.record_f32("latent.final", None, vec![1, 8, 4, 4], &[1.0_f32; 128]);
        assert!(rec.samples().iter().any(|s| s.name == "v.step0"));
        assert!(rec.samples().iter().any(|s| s.name == "latent.final"));
    }
}
