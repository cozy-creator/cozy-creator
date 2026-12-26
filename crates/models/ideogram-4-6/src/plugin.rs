//! Thin [`ModelPlugin`] and warm [`ModelSession`] adapter for Ideogram 4.6 dev
//! (`_/ideogram-4-6`), delegating all planning, residency, graph capture, and execution directly
//! to [`Ideogram46Pipeline`] (`strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`).

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::ideogram_4_6::{
    GenerateInput, GenerateInputFields, ImageInput, ImageInputFields, SPEC as IDEOGRAM46_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::DType;
use strassen::DenoiseGeometry;
use strassen::adapter::LoraSet;
use strassen::diffusion::TimestepSchedule;
use strassen::engine::Engine;
use strassen::noise::Noise;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeConfig};
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, crop_edit_frame_overlap_rgb8, is_pure_outpaint,
    outpaint_paste_allowed, prepare_edit_frame, resolve_inherited_canvas_aspect,
};
use strassen_media::image::RgbImage;
use strassen_model::output::{ImageTaps, emit_rgba8_image_with_taps};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin,
    PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest,
    VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots,
    decode_staged_image_rgb,
};
use tensorfs::store::Checkpoint;

use crate::config::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_IN_CHANNELS, IDEOGRAM46_MAX_ASPECT_RATIO,
    IDEOGRAM46_MAX_IMAGE_PIXELS, IDEOGRAM46_MAX_IMAGE_SIDE, IDEOGRAM46_MAX_REFERENCE_TOKENS,
    IDEOGRAM46_MAX_TEXT_TOKENS, IDEOGRAM46_MIN_IMAGE_SIDE, IDEOGRAM46_PIXEL_STRIDE,
    IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS, IDEOGRAM46_QWEN3_VL_MAX_LAYER, Ideogram46Config,
    ideogram46_format_prompt, snapped_reference_tokens, v4_6_turbo_12_timesteps,
};
use crate::pipeline::{
    Ideogram46DenoiseConditioning, Ideogram46Flux2VaeBnStats, Ideogram46GenerateParams,
    Ideogram46Pipeline, default_hw_budget,
};
use crate::snapback::{SnapbackParams, diff_snapback};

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

// ============================================================================
// Normalized Internal Request & Qwen3-VL-8B Text Encode Builder
// ============================================================================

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

fn parse_prompt_references(mut prompt: PromptInput) -> Result<(String, Vec<PreparedReference>)> {
    let edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    let refs = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(i, r)| PreparedReference {
            media: r.media,
            is_edit: i == 0 && edit,
        })
        .collect();
    Ok((prompt.text, refs))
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
    let ef = EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior);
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
    mask: Option<StagedMedia>,
    edit_frame_raw: Option<cozy_model_catalog::shared::EditFrame>,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    steps_opt: Option<i64>,
    seed_opt: Option<u64>,
) -> Result<NormalizedIdeogram46Request> {
    let (prompt_text, references) = parse_prompt_references(prompt_input)?;
    let has_edit_target = references.first().is_some_and(|r| r.is_edit);
    let edit_frame = convert_catalog_edit_frame(edit_frame_raw)?;

    let target_mp = megapixels.unwrap_or(IDEOGRAM46_DEFAULT_MEGAPIXELS);
    let (rw, rh) = parse_aspect_pair_u32(aspect_ratio.as_ref());
    let (width, height) =
        resolve_ideogram_4_6_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;
    let explicit_dimensions = aspect_ratio.is_some();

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

    Ok(NormalizedIdeogram46Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        width,
        height,
        aspect_ratio: aspect_ratio.map(|a| a.as_str().to_owned()),
        megapixels,
        explicit_dimensions,
        steps,
        guidance_scale: default_guidance(),
        seed: seed_opt.unwrap_or(42),
        num_images: 1,
        turbo: false,
        has_edit_target,
        references,
        mask,
        edit_frame,
        mu: IDEOGRAM46_DEFAULT_MU,
        std: IDEOGRAM46_DEFAULT_STD,
        alpha: IDEOGRAM46_DEFAULT_ALPHA,
        output_format: ImageFormat::Webp,
        adjustments: Vec::new(),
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
    features.insert("output_format".into(), Value::from(req.output_format.as_str()));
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
    let (entrypoint, adjustments, turbo) = (req.entrypoint.clone(), req.adjustments.clone(), req.turbo);

    PreparedInvocation {
        features,
        geometry: Some(geometry),
        adjustments,
        text_pre_encode,
        turbo,
        ..PreparedInvocation::new(entrypoint, req)
    }
}

fn consume_generate_inputs(inputs: GenerateInput) -> Result<NormalizedIdeogram46Request> {
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        edit_frame,
        mask,
    } = inputs.into_fields();
    finalize_normalized_request(
        "generate",
        prompt,
        mask,
        edit_frame,
        aspect_ratio,
        megapixels,
        steps,
        seed,
    )
}

fn consume_image_inputs(inputs: ImageInput) -> Result<NormalizedIdeogram46Request> {
    let ImageInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        mask,
    } = inputs.into_fields();
    finalize_normalized_request(
        "image",
        prompt,
        mask,
        edit_frame,
        aspect_ratio,
        Some(megapixels as f64),
        None,
        seed,
    )
}

// ============================================================================
// Warm ModelSession (Persists Ideogram46Pipeline + PlanLadders + CudaExecBackend)
// ============================================================================

/// Resident warm GPU/CPU session for Ideogram 4.6 dev backed by `strassen::author` +
/// `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field declaration order ensures `pipeline` drops BEFORE `engine`.
pub struct Ideogram46Session {
    pub pipeline: Ideogram46Pipeline,
    pub engine: Arc<Engine>,
}

impl Ideogram46Session {
    pub fn from_pipeline(engine: Arc<Engine>, pipeline: Ideogram46Pipeline) -> Self {
        Self { pipeline, engine }
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: Ideogram46Config,
        seed: u64,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        let pipeline =
            Ideogram46Pipeline::synthetic(Arc::clone(&engine), config, seed, activation_dtype, use_graphs)?;
        Ok(Self { pipeline, engine })
    }

    pub fn with_vae(
        mut self,
        vae: Arc<Flux2Vae>,
        vae_engine: Option<Arc<Engine>>,
        bn_stats: Ideogram46Flux2VaeBnStats,
    ) -> Self {
        self.pipeline = self.pipeline.with_shared_vae(vae, vae_engine, bn_stats);
        self
    }

    fn ensure_vae(&mut self, weights: &WeightSlots) -> Result<()> {
        if self.pipeline.vae_bn_stats().bn_mean.is_none()
            && self.pipeline.vae_bn_stats().bn_var.is_none()
            && let Some(ckpt) = weights.checkpoint("vae").or_else(|| {
                weights
                    .checkpoint("transformer")
                    .filter(|ck| ck.header().component("vae").is_some())
            })
        {
            self.pipeline.set_vae_bn_stats(read_flux2_vae_bn_stats(ckpt)?);
        }
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            self.pipeline
                .set_shared_vae(Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine)));
            return Ok(());
        }
        if self.pipeline.has_vae() {
            return Ok(());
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
        self.pipeline.set_shared_vae(vae, None);
        Ok(())
    }
}

impl ModelSession for Ideogram46Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(vae_engine) = self.pipeline.vae_engine() {
            out.push(Arc::clone(vae_engine));
        }
        out
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        self.pipeline.set_loras(loras);
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.pipeline.drain_ephemeral();
        self.pipeline.detach_shared_vae();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Ideogram46Plugin (`ModelPlugin` Thin Adapter)
// ============================================================================

/// Strassen [`ModelPlugin`] implementation for `_/ideogram-4-6`.
#[derive(Debug, Clone)]
pub struct Ideogram46Plugin {
    use_graphs: bool,
}

impl Default for Ideogram46Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Ideogram46Plugin {
    pub fn new() -> Self {
        Self { use_graphs: true }
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    pub(crate) fn sample_initial_noise_f32(seed: u64, count: usize) -> Vec<f32> {
        Noise::torch_cpu(seed).randn_f32(count)
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedIdeogram46Request,
    ) -> Result<ModelOutput> {
        let engine = Arc::clone(ctx.engine());
        let usable_hint = ctx
            .weights()
            .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let cap_hint = ctx
            .invoke_meta()
            .vram_cap_bytes
            .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
        let hw_budget = default_hw_budget(&engine, usable_hint, cap_hint);
        let ctx_loras = Arc::clone(ctx.loras());

        let dit_cfg = {
            let weights = ctx.weights().clone();
            let sess = ctx.ensure_session::<Ideogram46Session>(self)?;
            sess.pipeline.set_hw_budget(hw_budget);
            let needs_lora_sync = !ctx_loras.is_empty()
                && !Arc::ptr_eq(
                    &*sess.pipeline.loras_handle().read().unwrap_or_else(|e| e.into_inner()),
                    &ctx_loras,
                );
            if needs_lora_sync {
                sess.set_loras(ctx_loras)?;
            }
            sess.ensure_vae(&weights)?;
            sess.pipeline.config().clone()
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

        let interior_preserve =
            is_pure_outpaint(req.edit_frame, &req.prompt_text, ref_images.len());
        let outpaint_mask = apply_explicit_edit_frame(
            &mut ref_images,
            req.edit_frame,
            effective_w,
            effective_h,
            interior_preserve,
        )?;

        let mask_gray: Option<(Vec<u8>, usize, usize)> = match (req.mask.as_ref(), outpaint_mask) {
            (Some(m), Some(om)) => {
                let (w, h, rgb, _) = decode_staged_image_rgb(m)?;
                let user_gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|px| px[0]).collect();
                let (ew, eh) = (effective_w as usize, effective_h as usize);
                let merged = merge_user_mask_with_outpaint(&user_gray, w as usize, h as usize, om, ew, eh)?;
                Some((merged, ew, eh))
            }
            (Some(m), None) => {
                let (w, h, rgb, _) = decode_staged_image_rgb(m)?;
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
        ctx.set_stage("loading text encoder");
        let llm_dim = dit_cfg.llm_features_dim;
        let has_references = !ref_images.is_empty();
        let te_req = ideogram46_text_encode_request(&req.prompt_text, has_references, Some(llm_dim));
        let mut saw_encoding_stage = false;
        let (te_out, _) = {
            let (te, sink) = ctx.text_encoder_and_sink_mut();
            te.encode_with_tags_and_stage(&te_req, &mut |stage| {
                if stage == "encoding prompt" {
                    saw_encoding_stage = true;
                }
                sink.on_stage(stage);
            })?
        };
        if !saw_encoding_stage {
            ctx.set_stage("encoding prompt");
        }
        let (num_text, got_dim) = validate_text_embed_shape(&te_out.shape, llm_dim)?;
        if num_text > IDEOGRAM46_MAX_TEXT_TOKENS {
            return Err(ModelError::InvalidInput(format!(
                "Ideogram 4.6 prompt exceeds the {IDEOGRAM46_MAX_TEXT_TOKENS} token limit; shorten the prompt and retry"
            )));
        }
        let llm_bf16 = te_out.to_bf16_bytes();
        if ctx.tap_enabled() {
            ctx.tap_f32("text.hidden", None, vec![num_text, got_dim], &te_out.to_f32_vec());
        }

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 3. Encode reference images into 4x4 `(ph, pw, C=32)` normalized tokens via shared Flux2Vae.
        let reference_latents = if !ref_images.is_empty() {
            ctx.set_stage("encoding reference images");
            let sess = ctx.session_as_mut::<Ideogram46Session>()?;
            sess.pipeline
                .encode_reference_images(&ref_images)
                .map_err(|e| match e {
                    strassen::Error::Config(msg) => ModelError::InvalidInput(msg),
                    other => ModelError::from(other),
                })?
        } else {
            Vec::new()
        };

        let cond = Ideogram46DenoiseConditioning {
            llm_features_bf16: llm_bf16,
            num_text_tokens: num_text,
            llm_features_dim: llm_dim,
            reference_latents,
        };

        let grid_h = (effective_h / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let grid_w = (effective_w / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let num_img = grid_h * grid_w;
        let in_ch = dit_cfg.in_channels;

        // Align explicit inpaint/outpaint mask & snapback reference to output dimensions.
        let (ew, eh) = (effective_w as usize, effective_h as usize);
        let aligned_mask_gray = match mask_gray {
            Some((bytes, mw, mh)) if mw != ew || mh != eh => {
                let crop = strassen_media::resize::cover_crop_region(mw, mh, ew, eh).map_err(|e| {
                    ModelError::InvalidInput(format!("Ideogram 4.6 mask cover-crop failed: {e}"))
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

        let num_images = req.num_images.max(1);
        let cancel_arc = Arc::clone(ctx.cancellation());
        let yield_gate_arc = ctx.yield_gate().cloned();
        let tap_enabled = ctx.tap_enabled();
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let mut final_out_dims = (effective_w, effective_h);

        let timesteps_f32 = v4_6_turbo_12_timesteps(
            effective_w,
            effective_h,
            req.steps,
            req.mu,
            req.std,
            req.alpha,
        );
        let schedule = ideogram46_timestep_schedule(&timesteps_f32)?;
        engine.set_planned_denoise_steps(Some(schedule.steps()));

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let init_latents_f32 =
                Self::sample_initial_noise_f32(img_seed, num_img * IDEOGRAM46_IN_CHANNELS);

            let gen_params = Ideogram46GenerateParams {
                width: effective_w,
                height: effective_h,
                steps: req.steps,
                mu: req.mu,
                std: req.std,
                alpha: req.alpha,
                seed: img_seed,
                snapback: false,
                snapback_params: SnapbackParams::default(),
            };

            let mut v0_captured: Option<Vec<f32>> = None;
            let mut tap_v0_fn = |v: &[f32]| {
                v0_captured = Some(v.to_vec());
            };

            ctx.set_stage("denoising");
            let denoise_out = {
                let (_, sess_opt, sink) = ctx.run_parts_mut();
                let sess = sess_opt
                    .and_then(|s| s.as_any_mut().downcast_mut::<Ideogram46Session>())
                    .ok_or_else(|| ModelError::Execution("Ideogram46Session missing".into()))?;
                sess.pipeline.denoise_with_hooks(
                    &gen_params,
                    &cond,
                    init_latents_f32,
                    yield_gate_arc.as_ref(),
                    Some(cancel_arc.as_ref()),
                    tap_enabled.then_some(&mut tap_v0_fn as &mut dyn FnMut(&[f32])),
                    |step_num, total| {
                        let sigma = schedule
                            .step_pair(step_num.saturating_sub(1))
                            .map(|(s, _)| s);
                        sink.on_progress(step_num, total, sigma);
                    },
                    || cancel_arc.load(std::sync::atomic::Ordering::Acquire),
                )?
            };
            if denoise_out.cancelled || ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            if let Some(v0) = v0_captured {
                ctx.tap_f32("v.step0", Some(0), vec![num_img, in_ch], &v0);
            }
            if tap_enabled {
                ctx.tap_f32(
                    "latent.final",
                    None,
                    vec![1, num_img, in_ch],
                    &denoise_out.latents_f32,
                );
            }
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }

            // 4. Decode final latent with shared Flux2Vae, apply optional masked diff_snapback, encode.
            ctx.set_stage("decoding");
            let mut decoded = {
                let sess = ctx.session_as_mut::<Ideogram46Session>()?;
                if !sess.pipeline.vae().is_some_and(Flux2Vae::has_decoder) {
                    return Err(ModelError::Weights(
                        "Flux2Vae decoder is not loaded; cannot decode latent image".into(),
                    ));
                }
                sess.pipeline
                    .decode_latents_to_rgb8(&denoise_out.latents_f32, grid_h, grid_w)?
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

            final_out_dims = (decoded.width, decoded.height);
            let artifact = emit_rgba8_image_with_taps(
                ctx,
                &decoded.rgba8,
                decoded.width,
                decoded.height,
                req.output_format,
                Some(img_seed),
                Some(req.prompt_text.clone()),
                false,
                ImageTaps::Every,
            )?;
            ctx.progress((img_idx as usize) + 1, num_images as usize);
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.echo_input("steps", req.steps);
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
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &IDEOGRAM46_SPEC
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

        let pipeline = if let Some(ckpt) = weights.checkpoint("transformer") {
            Ideogram46Pipeline::from_checkpoint(
                Arc::clone(&engine),
                Arc::clone(ckpt),
                self.use_graphs,
                hw_budget,
            )?
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights
                .resource::<Ideogram46Config>("transformer_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(Ideogram46Config::dev);
            Ideogram46Pipeline::synthetic(
                Arc::clone(&engine),
                cfg,
                loader.synthetic_seed().unwrap_or(42),
                DType::Bf16,
                self.use_graphs,
            )?
            .with_hw_budget(hw_budget)
        } else {
            return Err(ModelError::Weights(
                "Ideogram 4.6 requires `transformer` checkpoint or WeightLoader slot".into(),
            ));
        };

        let mut session = Ideogram46Session::from_pipeline(engine, pipeline);
        if let Some(vae_ckpt) = weights.checkpoint("vae").or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|ck| ck.header().component("vae").is_some())
        }) {
            session
                .pipeline
                .set_vae_bn_stats(read_flux2_vae_bn_stats(vae_ckpt)?);
        }
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            session
                .pipeline
                .set_shared_vae(Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine)));
        }
        Ok(Box::new(session))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep_name = match entrypoint {
            "" | "generate" => "generate",
            "image" => "image",
            _ => "generate",
        };
        let normalized_payload = self.normalize_request(ep_name, payload)?;

        let req = match entrypoint {
            "" | "generate" => {
                let parsed = GenerateInput::from_wire_value(normalized_payload)?;
                consume_generate_inputs(parsed)?
            }
            "image" => {
                let parsed = ImageInput::from_wire_value(normalized_payload)?;
                consume_image_inputs(parsed)?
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
        let req = prepared.request_mut::<NormalizedIdeogram46Request>()?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut m) = req.mask {
            m.resolve("mask", MediaKind::Image, staged)?;
        }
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
        self.execute_normalized(ctx, prepared.into_request::<NormalizedIdeogram46Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let req = consume_generate_inputs(inputs)?;
        let mut prepared = PreparedInvocation::new(GenerateInput::ENTRYPOINT, req);
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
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

fn apply_explicit_edit_frame(
    ref_images: &mut [RgbImage],
    edit_frame: Option<EditFrame>,
    effective_w: u32,
    effective_h: u32,
    allow_interior_lock: bool,
) -> Result<Option<Vec<u8>>> {
    let Some(effective_frame) = edit_frame else {
        return Ok(None);
    };
    let Some(ref0) = ref_images.first_mut() else {
        return Ok(None);
    };
    let (rw, rh) = (ref0.width as u32, ref0.height as u32);
    if effective_frame.is_identity() && !aspect_ratio_mismatches(rw, rh, effective_w, effective_h) {
        return Ok(None);
    }
    if effective_frame.has_outpaint() && !allow_interior_lock {
        let (ov_rgb, ov_w, ov_h) =
            crop_edit_frame_overlap_rgb8(&ref0.data, rw, rh, &effective_frame)
                .map_err(ModelError::InvalidInput)?;
        *ref0 = RgbImage::new(ov_w as usize, ov_h as usize, ov_rgb)
            .map_err(|e| ModelError::Execution(format!("reference image: {e}")))?;
        return Ok(None);
    }
    let prepared = prepare_edit_frame(&ref0.data, rw, rh, &effective_frame, effective_w, effective_h)
        .map_err(ModelError::InvalidInput)?;
    let outpaint_mask = if allow_interior_lock
        && outpaint_paste_allowed(
            prepared.mask_gray.as_deref(),
            &effective_frame,
            rw,
            rh,
            effective_w,
            effective_h,
        )
    {
        prepared.mask_gray
    } else {
        None
    };
    *ref0 = RgbImage::new(prepared.width as usize, prepared.height as usize, prepared.rgb)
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
            .map(|&b| strassen::diffusion::bf16_bits_to_f32(u16::from_le_bytes(b)))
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[inline]
    fn ideogram46_step_delta(sigma_now: f64, sigma_next: f64) -> f32 {
        (sigma_now - sigma_next) as f32
    }

    #[test]
    fn ideogram46_plugin_prepare_enforces_retired_fields_and_size_resolution() {
        let plugin = Ideogram46Plugin::new();
        let meta = PrepareMeta {
            application: "ideogram_4_6:app".into(),
            variant_name: "ideogram-4-6-dev".into(),
            block_count: 34,
            residency_mode: Some(json!("vmm")),
            single_image_output: false,
            encode_only: false,
            profile: None,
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
    fn ideogram46_probed_reference_tokens_and_torch_cpu_noise() {
        use cozy_plugin_spec::ResolvedStagedMedia;

        let plugin = Ideogram46Plugin::new();
        assert_eq!(
            Ideogram46Plugin::sample_initial_noise_f32(42, 32),
            Noise::torch_cpu(42).randn_f32(32),
        );

        let mut prep = plugin
            .prepare(
                "generate",
                json!({
                    "prompt": {"text": "restyle <hero>", "references": [{"key": "hero", "type": "image", "file": "r0", "role": "edit"}]},
                    "aspect_ratio": "1:1", "megapixels": 4.0
                }),
                &PrepareMeta::default(),
            )
            .unwrap();
        let mut staged = StagedInputs::new();
        let mut media = ResolvedStagedMedia::from_path(
            "r0",
            MediaKind::Image,
            std::path::PathBuf::from("/tmp/ref1024.png"),
        );
        (media.width, media.height) = (Some(1024), Some(1024));
        staged.insert(media);
        ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
        let geom = prep.geometry.as_ref().unwrap();
        assert_eq!((geom.width, geom.height, geom.reference_tokens), (2048, 2048, 1024));
    }
}
