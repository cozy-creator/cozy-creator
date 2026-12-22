//! Thin `ModelPlugin` and warm `ModelSession` adapter for FLUX.3 Image Klein (`_/flux.3-klein`),
//! running DiT + `AutoencoderKLFlux2` end-to-end inside [`HostAuthorSession`] through
//! `strassen::prelude` (`Request<'r>`, `Tensor<'r>`, `State<'r>`, `Ops<'g>`, `Sampler`, `NdRope`).

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{LoraSet, ModelWorkload};
use strassen::author::{AuthorError, AuthorResult, CheckpointWeightStore};
use strassen::exec::StagePrefetchPolicy;
use strassen::prelude::{
    DType, Guidance, HostTensor, Layout, Ops, Prompt, Request, Sampler, SamplerKind, StepBranch,
    StepInfo, Tensor, TensorDesc, Value as OpValue,
};
use strassen::{DenoiseGeometry, Engine, QuantLane};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
    mount_autoencoder_kl_slot,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::image::rgba8_to_rgb8;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::diffusion::{
    DecodedImagePixels, DecodedRgbTapView, FloatTapView, ImageTaps, STAGE_DECODING,
    STAGE_DENOISING, StandardDiffusionTaps, SupportedPolicies, detect_component_quant_lane,
    planar_f32_neg1_pos1_to_rgba8, rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
};
use strassen_model::media::probe_staged_image_dims;
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance, take_wire_field};
use strassen_model::{
    BoundReferenceRecord, HostAuthorSession, ModelError, ModelPlugin, ModelSession,
    NormalizedModelPlugin, PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest,
    WeightSlots, decode_staged_image_rgb,
};

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE, FLUX3_MAX_TEXT_TOKENS,
    FLUX3_MIN_SIDE, FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER,
    FLUX3_UPSCALE_DEFAULT_DENOISE, Flux3KleinConfig, alpha_shift_schedule, default_guidance,
    default_steps, truncate_schedule_for_denoise,
};
use crate::layout::{
    Flux3Region, crop_rgba8, parse_flux3_normalized_box_slice, parse_flux3_regions,
    prepare_multi_reference_rgb, prepare_single_reference_rgb, reference_canvas,
    resolve_flux3_effective_prompt, resolve_flux3_klein_canvas_dimensions,
    resolve_flux3_klein_size,
};
use crate::model::{
    derive_manifest_from_author_forward, flux3_klein_cached_step_forward,
    flux3_klein_conditions_forward, flux3_klein_forward, flux3_rope_tables,
    timestep_sinusoidal_host_tensor,
};

pub type Flux3GenerateInputs = GenerateInput;
pub type Flux3GenerateInputsFields = GenerateInputFields;

const VAE_SLOT: &str = "vae";

// ============================================================================
// Normalized Request & Canonical Qwen3-VL Text Encode Builder
// ============================================================================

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
        let boxes: Vec<_> = self.references.iter().map(|r| r.placement_box).collect();
        resolve_flux3_effective_prompt(
            &self.prompt_text,
            &boxes,
            !self.references.is_empty(),
            &self.regions,
        )
    }

    fn conditioning_ref_count(&self) -> u32 {
        (self.references.len()
            + usize::from(self.upscale && self.references.is_empty() && self.init_image.is_some()))
            as u32
    }
}

fn format_klein_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
}

/// Canonical Qwen3-VL-4B [`TextEncodeRequest`] for FLUX.3 Klein (layers `[4..=32]`,
/// `pad_multiple = 80`, `max_tokens = 4096`, `max_layer = 32`).
pub fn flux3_klein_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(format_klein_chat_prompt(prompt), FLUX3_MAX_TEXT_TOKENS)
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

#[derive(Default)]
struct RenderOptions {
    init_image: Option<StagedMedia>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    turbo: bool,
    upscale: bool,
    denoise_opt: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn make_fields(
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    seed: Option<u64>,
    steps: Option<i64>,
    boxes: BTreeMap<String, Vec<f64>>,
    regions: Option<Vec<Value>>,
    prompt_drafting: bool,
) -> GenerateInputFields {
    GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance: None,
        boxes,
        regions,
        prompt_drafting,
        negative_prompt: None,
    }
}

fn finalize_normalized_request(
    entrypoint: &str,
    mut fields: GenerateInputFields,
    opts: RenderOptions,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let has_edit = strassen_model::media::order_edit_reference(&mut fields.prompt, true)?.is_some();
    if fields.prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            fields.prompt.references.len()
        )));
    }
    let mut references: Vec<PreparedReference> = fields
        .prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(idx, r)| PreparedReference {
            key: r.name,
            media: r.media,
            placement_box: None,
            is_edit: idx == 0 && has_edit,
        })
        .collect();
    for (k, raw_coords) in fields.boxes {
        let norm_box = parse_flux3_normalized_box_slice(&raw_coords, &format!("boxes.{k}"))
            .map_err(ModelError::InvalidInput)?;
        let idx = references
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
            })
            .ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "FLUX.3 Klein `boxes` key {k:?} does not match any reference image"
                ))
            })?;
        references[idx].placement_box = Some(norm_box);
    }

    let regions = match fields.regions {
        Some(raw) => parse_flux3_regions(&raw).map_err(ModelError::InvalidInput)?,
        None => Vec::new(),
    };
    let denoise = denoise_strength(opts.denoise_opt)?.unwrap_or(if opts.upscale {
        FLUX3_UPSCALE_DEFAULT_DENOISE
    } else {
        1.0
    });
    let (rw, rh) = fields
        .aspect_ratio
        .as_ref()
        .map_or((1, 1), |ar: &AspectRatio| {
            (
                (ar.width_part() * 1000.0).round().max(1.0) as u32,
                (ar.height_part() * 1000.0).round().max(1.0) as u32,
            )
        });
    let (ar_w, ar_h) = resolve_flux3_klein_size(
        rw,
        rh,
        fields.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS),
    )
    .map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let explicit_dimensions =
        opts.width_opt.is_some() || opts.height_opt.is_some() || fields.aspect_ratio.is_some();
    let (width, height) = if opts.width_opt.is_some() || opts.height_opt.is_some() {
        let (req_w, req_h) = (
            u64::from(opts.width_opt.unwrap_or(ar_w)),
            u64::from(opts.height_opt.unwrap_or(ar_h)),
        );
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let (sw, sh, warning) = SizeRule::new(FLUX3_PATCH_PX, FLUX3_MIN_SIDE, FLUX3_MAX_SIDE)
            .snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size", "kind": "adjusted", "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{sw}x{sh}"), "reason": msg, "source": "handler",
            }));
        }
        (sw, sh)
    } else {
        (ar_w, ar_h)
    };

    Ok(NormalizedFlux3Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text: fields.prompt.text,
        negative_prompt: fields.negative_prompt.unwrap_or_default(),
        width,
        height,
        aspect_ratio: fields.aspect_ratio.map(|a| a.as_str().to_owned()),
        megapixels: fields.megapixels,
        explicit_dimensions,
        steps: bounded_steps(
            fields.steps,
            default_steps(&meta.variant_name, opts.turbo),
            FLUX3_BASE_MAX_STEPS as i64,
        )?,
        guidance_scale: image_guidance(
            fields.guidance,
            default_guidance(&meta.variant_name, opts.turbo),
        )?,
        seed: fields.seed.unwrap_or(42),
        num_images: 1,
        turbo: opts.turbo,
        upscale: opts.upscale,
        denoise,
        prompt_drafting: fields.prompt_drafting,
        has_edit_target: !opts.upscale && references.first().is_some_and(|r| r.is_edit),
        references,
        init_image: opts.init_image,
        regions,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    u64::from(width.div_ceil(FLUX3_PATCH_PX))
        .saturating_mul(u64::from(height.div_ceil(FLUX3_PATCH_PX)))
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

fn build_prepared_invocation(
    req: NormalizedFlux3Request,
    meta: &PrepareMeta,
) -> PreparedInvocation {
    let mut features = BTreeMap::from([
        ("width".into(), Value::from(req.width)),
        ("height".into(), Value::from(req.height)),
        ("steps".into(), Value::from(req.steps)),
        ("guidance_scale".into(), Value::from(req.guidance_scale)),
        ("seed".into(), Value::from(req.seed)),
        ("num_images".into(), Value::from(req.num_images)),
        ("turbo".into(), Value::from(req.turbo)),
        ("block_count".into(), Value::from(meta.block_count)),
        ("prompt_drafting".into(), Value::from(req.prompt_drafting)),
        (
            "output_format".into(),
            Value::from(req.output_format.as_str()),
        ),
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
            req.conditioning_ref_count(),
        ));
    let text_pre_encode = Some(flux3_klein_text_encode_request(
        &req.effective_prompt(),
        None,
    ));
    let (entrypoint, adjustments, turbo) =
        (req.entrypoint.clone(), req.adjustments.clone(), req.turbo);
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

// ============================================================================
// Warm `ModelSession` Owned Strictly by `HostAuthorSession`
// ============================================================================

/// Warm FLUX.3 Klein session backed by [`HostAuthorSession`] + [`CheckpointWeightStore`]
/// hosting both the native DiT (`"model"` slot: INT8/FP8/NVFP4/BF16) and unified
/// `AutoencoderKLFlux2` (`"vae"` slot) under ONE unified VRAM budget.
pub struct Flux3KleinSession {
    pub config: Flux3KleinConfig,
    pub active_lane: QuantLane,
    pub vae_config: Option<AutoencoderKlConfig>,
    pub dit_prefix_keys: Vec<String>,
    pub host: HostAuthorSession,
}

impl Flux3KleinSession {
    fn ensure_vae_mounted(&mut self, weights: &WeightSlots) -> Result<AutoencoderKlConfig> {
        if let Some(ref cfg) = self.vae_config {
            return Ok(cfg.clone());
        }
        let primary = weights.require_checkpoint("transformer")?;
        let (ckpt, comp) = weights
            .find_component(primary, &["vae"], &["vae"])
            .ok_or_else(|| ModelError::Weights("FLUX.3 Klein missing `vae` checkpoint".into()))?;
        let cfg = mount_autoencoder_kl_slot(self.host.store(), VAE_SLOT, ckpt, &comp)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        self.vae_config = Some(cfg.clone());
        Ok(cfg)
    }
}

impl ModelSession for Flux3KleinSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.host.engine())]
    }
    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        self.host.sync_loras(&loras)
    }
    fn release_scratch(&mut self) {
        self.host.drain_for_yield();
    }
    fn demote(&mut self) {
        self.host.drain_all_for_release();
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Pure On-Device `Request<'r>` Execution Body (0 B Per-Step Host Copies)
// ============================================================================

struct PreparedRefInput {
    rgb_nchw_bf16: HostTensor,
    rows: u32,
    cols: u32,
}

struct KleinRunEnv {
    dit_cfg: Flux3KleinConfig,
    vae_cfg: AutoencoderKlConfig,
    effective_prompt: String,
    negative_prompt: String,
    rows: u32,
    cols: u32,
    sampler: Sampler,
    use_cfg: bool,
    seed: u64,
    num_images: u32,
    references: Vec<PreparedRefInput>,
    start_rgb_bf16: Option<HostTensor>,
    start_matches_last_ref: bool,
    capture_taps: bool,
}

struct KleinImageOutput {
    decoded_nchw: HostTensor,
    init_noise: Option<Vec<f32>>,
    final_latent: Option<Vec<f32>>,
}

struct KleinRunOutput {
    prompt_embeds: Option<(Vec<usize>, Vec<f32>)>,
    images: Vec<KleinImageOutput>,
}

struct BaseCachedCond<'r> {
    pos: (Tensor<'r>, Tensor<'r>),
    neg: Option<(Tensor<'r>, Tensor<'r>)>,
    refs: Option<(Tensor<'r>, Tensor<'r>)>,
}

fn cast_if_needed<'g>(ops: &Ops<'g>, x: OpValue<'g>, target: DType) -> AuthorResult<OpValue<'g>> {
    if ops.dtype(x)? == target {
        Ok(x)
    } else {
        ops.cast(x, target)
    }
}

fn validate_text_tensor(t: &Tensor<'_>, expected_dim: usize, label: &str) -> AuthorResult<usize> {
    let shape = t.shape();
    if shape.len() != 2
        || shape[0] == 0
        || shape[0] > FLUX3_MAX_TEXT_TOKENS
        || shape[1] != expected_dim
    {
        return Err(AuthorError::InvalidShape {
            op: format!("encode_text({label})"),
            detail: format!(
                "FLUX.3 Klein {label} hidden states shape {shape:?} != [1..={FLUX3_MAX_TEXT_TOKENS}, {expected_dim}]"
            ),
        });
    }
    Ok(shape[0])
}

#[allow(clippy::too_many_arguments)]
async fn compute_base_cond<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    img_tokens: usize,
    txt_seq: usize,
    t_zero: &Tensor<'r>,
    txt: &Tensor<'r>,
    cos_j: &Tensor<'r>,
    sin_j: &Tensor<'r>,
    ref_latents: Option<Tensor<'r>>,
) -> AuthorResult<Vec<Tensor<'r>>> {
    req.compute_many(
        &(
            t_zero.clone(),
            txt.clone(),
            cos_j.clone(),
            sin_j.clone(),
            ref_latents,
        ),
        |ops, (tz, t, cj, sj, rl)| {
            let txt_bf16 = cast_if_needed(ops, t, DType::Bf16)?;
            let refs = match rl {
                Some(r) => {
                    let (start, rlen) = (img_tokens + txt_seq, ops.shape(r)?[0]);
                    Some((
                        r,
                        ops.slice(cj, 0, start, rlen)?,
                        ops.slice(sj, 0, start, rlen)?,
                    ))
                }
                None => None,
            };
            flux3_klein_conditions_forward(
                ops,
                cfg,
                tz,
                txt_bf16,
                ops.slice(cj, 0, img_tokens, txt_seq)?,
                ops.slice(sj, 0, img_tokens, txt_seq)?,
                refs,
            )
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_cached_dit_step<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    x_f32: &Tensor<'r>,
    t_sin: &Tensor<'r>,
    txt_pair: &(Tensor<'r>, Tensor<'r>),
    cos_j: &Tensor<'r>,
    sin_j: &Tensor<'r>,
    ref_pair: &Option<(Tensor<'r>, Tensor<'r>)>,
) -> AuthorResult<Tensor<'r>> {
    req.compute(
        &(
            x_f32.clone(),
            t_sin.clone(),
            txt_pair.0.clone(),
            txt_pair.1.clone(),
            cos_j.clone(),
            sin_j.clone(),
            ref_pair.clone(),
        ),
        |ops, (x, t, txt_h, mod_txt, cj, sj, rc)| {
            let v = flux3_klein_cached_step_forward(
                ops,
                cfg,
                ops.cast(x, DType::Bf16)?,
                t,
                txt_h,
                mod_txt,
                cj,
                sj,
                rc,
            )?;
            ops.cast(v, DType::F32)
        },
    )
    .await
}

async fn run_flux3_klein_request<'a, 'r>(
    req: &'a mut Request<'r>,
    env: &'a KleinRunEnv,
) -> AuthorResult<KleinRunOutput> {
    let dit_cfg = &env.dit_cfg;
    let img_tokens = (env.rows as usize) * (env.cols as usize);

    // 1. Prompt encoding (TE cold/warm stages + overlapped DiT prefix DMA handled by HostAuthorSession).
    let pos_text = req
        .encode_text(&Prompt::from_text(format_klein_chat_prompt(
            &env.effective_prompt,
        )))
        .await?;
    let pos_seq = validate_text_tensor(&pos_text, dit_cfg.joint_attention_dim, "prompt")?;
    let prompt_embeds = if env.capture_taps {
        let host = req.readback(&pos_text).await?;
        Some((host.shape().to_vec(), host.to_f32()?))
    } else {
        None
    };
    let neg_pair = if env.use_cfg {
        let neg_text = req
            .encode_text(&Prompt::from_text(format_klein_chat_prompt(
                &env.negative_prompt,
            )))
            .await?;
        let neg_seq = validate_text_tensor(&neg_text, dit_cfg.joint_attention_dim, "negative")?;
        Some((neg_seq, neg_text))
    } else {
        None
    };

    // 2. Encode references & optional upscale/img2img start frame untiled-first on-device via VAE slot.
    let mut ref_grids = Vec::with_capacity(env.references.len());
    let mut encoded_refs = Vec::with_capacity(env.references.len());
    for r in &env.references {
        let toks =
            encode_flux2_rgb_adaptive(req, r.rgb_nchw_bf16.clone(), VAE_SLOT, &env.vae_cfg).await?;
        ref_grids.push((r.rows, r.cols));
        encoded_refs.push(toks);
    }
    let start_latent = if env.start_matches_last_ref {
        encoded_refs.last().cloned()
    } else if let Some(ref start_rgb) = env.start_rgb_bf16 {
        Some(encode_flux2_rgb_adaptive(req, start_rgb.clone(), VAE_SLOT, &env.vae_cfg).await?)
    } else {
        None
    };
    let ref_latents = match encoded_refs.len() {
        0 => None,
        1 => encoded_refs.pop(),
        n => {
            let cat = req
                .compute(&encoded_refs, |ops, rs| ops.concat(&rs, 0))
                .await?;
            for (idx, r) in encoded_refs.into_iter().enumerate() {
                if !(env.start_matches_last_ref && idx + 1 == n) {
                    req.release(r);
                }
            }
            Some(cat)
        }
    };

    // 3. Pre-import 4D NdRope tables & sinusoidal timestep embeddings ONCE before step 0.
    let rope_pos = flux3_rope_tables(env.rows, env.cols, pos_seq, &ref_grids, dit_cfg)?;
    let cos_pos = req.import(rope_pos.cos_host_tensor(DType::F32)?).await?;
    let sin_pos = req.import(rope_pos.sin_host_tensor(DType::F32)?).await?;
    let neg_rope = match &neg_pair {
        Some((n_seq, _)) if *n_seq != pos_seq => {
            let r = flux3_rope_tables(env.rows, env.cols, *n_seq, &ref_grids, dit_cfg)?;
            Some((
                req.import(r.cos_host_tensor(DType::F32)?).await?,
                req.import(r.sin_host_tensor(DType::F32)?).await?,
            ))
        }
        Some(_) => Some((cos_pos.clone(), sin_pos.clone())),
        None => None,
    };

    let active_steps = env.sampler.num_steps();
    let t_zero = req
        .import(timestep_sinusoidal_host_tensor(
            0.0,
            dit_cfg.timestep_channels,
        )?)
        .await?;
    let mut t_sins = Vec::with_capacity(active_steps);
    let mut t_targets = dit_cfg.flow_map.then(|| Vec::with_capacity(active_steps));
    for idx in 0..active_steps {
        t_sins.push(
            req.import(timestep_sinusoidal_host_tensor(
                env.sampler.sigmas[idx],
                dit_cfg.timestep_channels,
            )?)
            .await?,
        );
        if let Some(ref mut tts) = t_targets {
            tts.push(
                req.import(timestep_sinusoidal_host_tensor(
                    env.sampler.sigmas[idx + 1],
                    dit_cfg.timestep_channels,
                )?)
                .await?,
            );
        }
    }

    // 4. For Base (`flow_map = false`), cache text + reference conditioning ONCE on-device.
    let base_cached = if !dit_cfg.flow_map {
        let pos_outs = compute_base_cond(
            req,
            dit_cfg,
            img_tokens,
            pos_seq,
            &t_zero,
            &pos_text,
            &cos_pos,
            &sin_pos,
            ref_latents.clone(),
        )
        .await?;
        let neg = match (&neg_pair, &neg_rope) {
            (Some((n_seq, n_txt)), Some((cn, sn))) => {
                let n_outs = compute_base_cond(
                    req, dit_cfg, img_tokens, *n_seq, &t_zero, n_txt, cn, sn, None,
                )
                .await?;
                Some((n_outs[0].clone(), n_outs[1].clone()))
            }
            _ => None,
        };
        Some(BaseCachedCond {
            pos: (pos_outs[0].clone(), pos_outs[1].clone()),
            neg,
            refs: (pos_outs.len() >= 4).then(|| (pos_outs[2].clone(), pos_outs[3].clone())),
        })
    } else {
        None
    };

    // 5. On-device FP32-state denoising loop (0 B per-step host copies; single DiT graph fingerprint).
    let mut images = Vec::with_capacity(env.num_images.max(1) as usize);
    for img_idx in 0..env.num_images.max(1) {
        req.check_cancelled()?;
        let noise_bf16 = req.noise(
            env.seed.wrapping_add(u64::from(img_idx)),
            (vec![img_tokens, dit_cfg.in_channels], DType::Bf16),
        )?;
        let init_latent = match start_latent {
            Some(ref start) => {
                let t0 = env.sampler.sigmas[0];
                let blended = req
                    .compute(&(start.clone(), noise_bf16.clone()), |ops, (s, n)| {
                        let (sf, nf) = (
                            cast_if_needed(ops, s, DType::F32)?,
                            cast_if_needed(ops, n, DType::F32)?,
                        );
                        ops.add(ops.scale(sf, 1.0 - t0)?, ops.scale(nf, t0)?)
                    })
                    .await?;
                req.release(noise_bf16);
                blended
            }
            None => {
                let lat = req
                    .compute(&noise_bf16, |ops, n| ops.cast(n, DType::F32))
                    .await?;
                req.release(noise_bf16);
                lat
            }
        };
        let init_noise = if env.capture_taps {
            Some(req.readback(&init_latent).await?.to_f32()?)
        } else {
            None
        };

        let mut state = req.state(init_latent).await?;
        req.stage(STAGE_DENOISING);

        for step_idx in 0..active_steps {
            req.check_cancelled()?;
            let (sigma, sigma_next) = (
                env.sampler.sigmas[step_idx],
                env.sampler.sigmas[step_idx + 1],
            );
            let step = StepInfo {
                index: step_idx,
                total: active_steps,
                sigma,
                sigma_next,
                dt: sigma_next - sigma,
                branch: StepBranch::Single,
            };
            let prev_x = state.current().clone();
            let vel = if let Some(ref cached) = base_cached {
                let v_cond = run_cached_dit_step(
                    req,
                    dit_cfg,
                    &prev_x,
                    &t_sins[step_idx],
                    &cached.pos,
                    &cos_pos,
                    &sin_pos,
                    &cached.refs,
                )
                .await?;
                if env.use_cfg {
                    let (cn, sn) = neg_rope.as_ref().expect("CFG neg_rope");
                    let v_uncond = run_cached_dit_step(
                        req,
                        dit_cfg,
                        &prev_x,
                        &t_sins[step_idx],
                        cached.neg.as_ref().expect("CFG neg"),
                        cn,
                        sn,
                        &cached.refs,
                    )
                    .await?;
                    let guided = req
                        .compute(&(v_cond.clone(), v_uncond.clone()), |ops, (c, u)| {
                            env.sampler.apply_guidance_op(ops, c, Some(u), step)
                        })
                        .await?;
                    req.release(v_cond);
                    req.release(v_uncond);
                    guided
                } else {
                    v_cond
                }
            } else {
                let t_target = t_targets.as_ref().map(|v| v[step_idx].clone());
                req.compute(
                    &(
                        prev_x.clone(),
                        pos_text.clone(),
                        t_sins[step_idx].clone(),
                        t_zero.clone(),
                        cos_pos.clone(),
                        sin_pos.clone(),
                        t_target,
                        ref_latents.clone(),
                    ),
                    |ops, (x_f32, txt, t_sin, tz, cj, sj, tt, rl)| {
                        let v = flux3_klein_forward(
                            ops,
                            dit_cfg,
                            ops.cast(x_f32, DType::Bf16)?,
                            cast_if_needed(ops, txt, DType::Bf16)?,
                            t_sin,
                            tz,
                            cj,
                            sj,
                            tt,
                            rl,
                        )?;
                        ops.cast(v, DType::F32)
                    },
                )
                .await?
            };

            req.advance(&mut state, &vel, |ops, x, v| {
                env.sampler.step_op(ops, x, v, step)
            })
            .await?;
            req.release(vel);
            req.release(prev_x);
            req.progress(step_idx + 1, active_steps, STAGE_DENOISING);
            req.maybe_yield(step_idx, active_steps)?;
        }

        let final_latent_dev = state.finish();
        let final_latent = if env.capture_taps {
            Some(req.readback(&final_latent_dev).await?.to_f32()?)
        } else {
            None
        };

        // 6. Untiled-first VAE decode on-device under the unified HostAuthorSession budget.
        req.stage(STAGE_DECODING);
        let decoded_nchw = decode_flux2_tokens_adaptive(
            req,
            &final_latent_dev,
            env.rows as usize,
            env.cols as usize,
            VAE_SLOT,
            &env.vae_cfg,
        )
        .await?;
        req.release(final_latent_dev);
        images.push(KleinImageOutput {
            decoded_nchw,
            init_noise,
            final_latent,
        });
    }

    Ok(KleinRunOutput {
        prompt_embeds,
        images,
    })
}

// ============================================================================
// Flux3KleinPlugin (`ModelPlugin` Thin Adapter)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Flux3KleinPlugin {
    alpha: f64,
}

impl Default for Flux3KleinPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Flux3KleinPlugin {
    pub fn new() -> Self {
        Self { alpha: FLUX3_ALPHA }
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedFlux3Request,
    ) -> Result<ModelOutput> {
        let _ = ctx.ensure_session::<Flux3KleinSession>(self)?;
        ctx.with_session_split(|sess_dyn, ctx| {
            let sess = sess_dyn
                .as_any_mut()
                .downcast_mut::<Flux3KleinSession>()
                .ok_or_else(|| ModelError::Execution("missing Flux3KleinSession".into()))?;
            self.execute_with_session(sess, ctx, req)
        })
        .ok_or_else(|| ModelError::Execution("Flux3KleinSession not attached".into()))?
    }

    fn execute_with_session(
        &self,
        sess: &mut Flux3KleinSession,
        ctx: &mut RunCtx<'_>,
        req: NormalizedFlux3Request,
    ) -> Result<ModelOutput> {
        // 1. Honor or loudly refuse request policies (#5355).
        let supported = SupportedPolicies::for_native_checkpoint_lane(
            ModelWorkload::ImageDit,
            sess.active_lane,
        );
        ctx.validate_author_policy("flux-3-klein", &supported)?;

        let vae_cfg = sess.ensure_vae_mounted(ctx.weights())?;
        let (dit_cfg, patch_px) = (sess.config.clone(), vae_cfg.patch_px());

        // 2. Decode staged references & optional start frame.
        let mut init_decoded = None;
        let mut first_media_dims = None;
        if let Some(ref init_media) = req.init_image {
            let (w, h, rgb, _) = decode_staged_image_rgb(init_media)?;
            first_media_dims = Some((w, h));
            init_decoded = Some((w, h, rgb));
        }
        let mut decoded_refs = Vec::with_capacity(req.references.len());
        let mut bound_refs = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
            first_media_dims.get_or_insert((w, h));
            decoded_refs.push((w, h, rgb));
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 {
                    "edit"
                } else {
                    "reference"
                }
                .into(),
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
                "FLUX.3 Klein canvas {effective_w}x{effective_h} must be multiples of {patch_px}"
            )));
        }

        let single_ref_crop_box = if req.references.len() == 1
            && req.init_image.is_none()
            && req.has_edit_target
            && !req.explicit_dimensions
            && !req.has_placed_references()
            && !req.upscale
            && req.megapixels.is_none()
            && let Some((rw, rh)) = first_media_dims
        {
            let ((fw, fh), (cw, ch)) = reference_canvas(rw.max(1), rh.max(1))?;
            (effective_w == cw && effective_h == ch && (fw != cw || fh != ch))
                .then(|| ((cw - fw) / 2, (ch - fh) / 2, fw, fh))
        } else {
            None
        };

        let upscale_canvas_rgb = if req.upscale
            && decoded_refs.is_empty()
            && let Some((sw, sh, ref rgb)) = init_decoded
        {
            Some(resize_to_canvas(rgb, sw, sh, effective_w, effective_h)?)
        } else {
            None
        };
        let total_cond_refs = decoded_refs.len() + usize::from(upscale_canvas_rgb.is_some());
        let mut prepared_refs = Vec::with_capacity(total_cond_refs);
        for (w, h, rgb) in decoded_refs {
            let (prep_rgb, pw, ph) = if patch_px != FLUX3_PATCH_PX {
                (rgb, w, h)
            } else if total_cond_refs <= 1 {
                let p = prepare_single_reference_rgb(&rgb, w, h)?;
                (p.rgb8, p.width, p.height)
            } else {
                prepare_multi_reference_rgb(&rgb, w, h)?
            };
            prepared_refs.push(PreparedRefInput {
                rgb_nchw_bf16: rgb8_to_bf16_nchw_host(&prep_rgb, pw, ph)?,
                rows: ph / patch_px,
                cols: pw / patch_px,
            });
        }
        let mut start_matches_last_ref = false;
        let mut start_rgb_bf16 = None;
        if let Some(ref canvas_rgb) = upscale_canvas_rgb {
            prepared_refs.push(PreparedRefInput {
                rgb_nchw_bf16: rgb8_to_bf16_nchw_host(canvas_rgb, effective_w, effective_h)?,
                rows: effective_h / patch_px,
                cols: effective_w / patch_px,
            });
            start_matches_last_ref = req.denoise < 1.0;
        } else if req.denoise < 1.0
            && let Some((sw, sh, ref rgb)) = init_decoded
        {
            let canvas = resize_to_canvas(rgb, sw, sh, effective_w, effective_h)?;
            start_rgb_bf16 = Some(rgb8_to_bf16_nchw_host(&canvas, effective_w, effective_h)?);
        }

        // 3. Build exact FLUX.3 Klein alpha-shifted Sampler & Guidance.
        let mut sigmas_f64 = alpha_shift_schedule(req.steps.max(1), self.alpha);
        if start_matches_last_ref || start_rgb_bf16.is_some() {
            sigmas_f64 = truncate_schedule_for_denoise(&sigmas_f64, req.denoise)?;
        }
        let use_cfg = !dit_cfg.flow_map && req.guidance_scale > 1.0;
        let guidance = if use_cfg {
            Guidance::Cfg {
                scale: req.guidance_scale,
            }
        } else {
            Guidance::None
        };
        let sampler = Sampler::from_sigmas(
            SamplerKind::FlowEuler,
            sigmas_f64.iter().map(|&s| s as f32).collect(),
        )
        .and_then(|s| s.with_guidance(guidance))
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let active_steps = sampler.num_steps();

        let effective_prompt = req.effective_prompt();
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 4. Cold-boot prefetch DiT LoopPrefix weights via PinnedDmaRing BEFORE req.encode_text (cr-429).
        let _ = sess.host.prefetch_di_t_prefix_keys(
            ctx,
            "model",
            &sess.dit_prefix_keys,
            StagePrefetchPolicy::default(),
        );
        sess.host
            .set_text_encode_template(Some(flux3_klein_text_encode_request(
                "",
                Some(dit_cfg.joint_attention_dim),
            )));

        let (rows, cols) = (effective_h / patch_px, effective_w / patch_px);
        let img_tokens = (rows as usize) * (cols as usize);
        let env = KleinRunEnv {
            dit_cfg: dit_cfg.clone(),
            vae_cfg,
            effective_prompt: effective_prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            rows,
            cols,
            sampler,
            use_cfg,
            seed: req.seed,
            num_images: req.num_images.max(1),
            references: prepared_refs,
            start_rgb_bf16,
            start_matches_last_ref,
            capture_taps: ctx.tap_enabled(),
        };
        let run_out = sess
            .host
            .run_request_with(ctx, active_steps, &env, |r, e| {
                Box::pin(run_flux3_klein_request(r, e))
            })?;

        // 5. Encode image artifacts & emit standardized 4-tap diffusion oracle when enabled.
        let peak_vram_bytes = ctx.engine().mem_info().map_or(0, |(used, _)| used);
        let num_images = run_out.images.len();
        let mut artifacts = Vec::with_capacity(num_images);
        let mut final_out_dims = (effective_w, effective_h);

        for (img_idx, img_out) in run_out.images.into_iter().enumerate() {
            let img_seed = req.seed.wrapping_add(img_idx as u64);
            let s = img_out.decoded_nchw.shape().to_vec();
            let (out_c, dec_h, dec_w) = (s[1], s[2] as u32, s[3] as u32);
            let planar_f32 = img_out
                .decoded_nchw
                .to_f32()
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            let raw_rgba = planar_f32_neg1_pos1_to_rgba8(&planar_f32, out_c, dec_w, dec_h)?;
            let (rgba, out_w, out_h) = if let Some((l, t, cw, ch)) = single_ref_crop_box
                && cw > 0
                && ch > 0
                && l.saturating_add(cw) <= dec_w
                && t.saturating_add(ch) <= dec_h
            {
                (crop_rgba8(&raw_rgba, dec_w, l, t, cw, ch), cw, ch)
            } else {
                (raw_rgba, dec_w, dec_h)
            };
            final_out_dims = (out_w, out_h);

            if ctx.tap_enabled() && img_idx == 0 {
                let rgb8 = rgba8_to_rgb8(&rgba);
                let latent_shape = [img_tokens, dit_cfg.in_channels];
                ctx.emit_standard_diffusion_taps(&StandardDiffusionTaps {
                    prompt_embeds: run_out.prompt_embeds.as_ref().map(|(sh, v)| FloatTapView {
                        shape: sh.as_slice(),
                        values: v.as_slice(),
                        step: None,
                    }),
                    init_noise: img_out.init_noise.as_deref().map(|v| FloatTapView {
                        shape: &latent_shape,
                        values: v,
                        step: Some(0),
                    }),
                    final_latent: img_out.final_latent.as_deref().map(|v| FloatTapView {
                        shape: &latent_shape,
                        values: v,
                        step: None,
                    }),
                    decoded_rgb: Some(DecodedRgbTapView {
                        width: out_w,
                        height: out_h,
                        rgb8: &rgb8,
                    }),
                })?;
            }

            ctx.progress(img_idx + 1, num_images);
            artifacts.push(ctx.encode_image_artifact(
                DecodedImagePixels::Rgba8 {
                    bytes: &rgba,
                    keep_alpha: false,
                },
                out_w,
                out_h,
                req.output_format,
                Some(img_seed),
                Some(effective_prompt.clone()),
                ImageTaps::Every,
            )?);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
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
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &FLUX3_KLEIN_SPEC
    }

    fn uses_legacy_shared_flux2_vae(&self) -> bool {
        false
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let ckpt = weights.require_checkpoint("transformer")?;
        let comp = ckpt
            .component("transformer")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let config = Flux3KleinConfig::from_component(comp)?;
        let active_lane = detect_component_quant_lane(comp);

        let store = Arc::new(CheckpointWeightStore::new());
        store
            .mount_checkpoint("model", Arc::clone(ckpt), "transformer")
            .map_err(|e| ModelError::Weights(e.to_string()))?;

        let vae_config = weights
            .find_component(ckpt, &["vae"], &["vae"])
            .map(|(vae_ckpt, vae_comp)| {
                mount_autoencoder_kl_slot(&store, VAE_SLOT, vae_ckpt, &vae_comp)
                    .map_err(|e| ModelError::Weights(e.to_string()))
            })
            .transpose()?;

        let (_, groups) = derive_manifest_from_author_forward(&config)?;
        let dit_prefix_keys = groups
            .into_iter()
            .filter(|g| g.name == "pinned_shared" || g.name.starts_with("mode_blocks.image."))
            .flat_map(|g| g.tensor_keys)
            .collect();

        let host = HostAuthorSession::open_for_session(engine, weights, store)?;
        Ok(Box::new(Flux3KleinSession {
            config,
            active_lane,
            vae_config,
            dit_prefix_keys,
            host,
        }))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" | "image" | "upscale" => entrypoint,
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}`",
                    FLUX3_KLEIN_SPEC.id
                )));
            }
        };
        let mut norm = self.normalize_request(ep, payload)?;
        let (fields, opts) = match ep {
            "generate" => {
                let width_opt = take_wire_field(&mut norm, "generate", "width", &[])?;
                let height_opt = take_wire_field(&mut norm, "generate", "height", &[])?;
                (
                    GenerateInput::from_wire_value(norm)?.into_fields(),
                    RenderOptions {
                        width_opt,
                        height_opt,
                        ..Default::default()
                    },
                )
            }
            "generate_turbo" => {
                let f: GenerateTurboInputFields =
                    GenerateTurboInput::from_wire_value(norm)?.into_fields();
                (
                    make_fields(
                        f.prompt,
                        f.aspect_ratio,
                        f.megapixels,
                        f.seed,
                        f.steps,
                        f.boxes,
                        f.regions,
                        f.prompt_drafting,
                    ),
                    RenderOptions {
                        turbo: true,
                        ..Default::default()
                    },
                )
            }
            "image" => {
                let f: ImageInputFields = ImageInput::from_wire_value(norm)?.into_fields();
                (
                    make_fields(
                        f.prompt,
                        f.aspect_ratio,
                        Some(f.megapixels as f64),
                        f.seed,
                        None,
                        f.boxes,
                        f.regions,
                        f.prompt_drafting,
                    ),
                    RenderOptions {
                        turbo: f.turbo,
                        ..Default::default()
                    },
                )
            }
            "upscale" => {
                let f: UpscaleInputFields = UpscaleInput::from_wire_value(norm)?.into_fields();
                (
                    make_fields(
                        PromptInput::default(),
                        None,
                        Some(f.megapixels as f64),
                        f.seed,
                        None,
                        BTreeMap::new(),
                        None,
                        true,
                    ),
                    RenderOptions {
                        init_image: Some(f.image),
                        turbo: true,
                        upscale: true,
                        denoise_opt: Some(f.denoise),
                        ..Default::default()
                    },
                )
            }
            _ => unreachable!(),
        };
        Ok(build_prepared_invocation(
            finalize_normalized_request(ep, fields, opts, meta)?,
            meta,
        ))
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedFlux3Request>()?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut init) = req.init_image {
            init.resolve("image", MediaKind::Image, staged)?;
        }
        let first_dims = req
            .init_image
            .as_ref()
            .and_then(probe_staged_image_dims)
            .or_else(|| {
                req.references
                    .first()
                    .and_then(|r| probe_staged_image_dims(&r.media))
            });
        if let Ok((ew, eh)) = resolve_flux3_klein_canvas_dimensions(
            req.width,
            req.height,
            req.explicit_dimensions,
            req.has_placed_references(),
            req.upscale || req.has_edit_target || req.init_image.is_some(),
            req.megapixels,
            first_dims,
        ) {
            prepared.geometry = Some(
                DenoiseGeometry::image(ew, eh)
                    .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
                    .with_reference_tokens(estimate_reference_tokens(
                        ew,
                        eh,
                        req.conditioning_ref_count(),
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
        self.execute_normalized(ctx, prepared.into_request::<NormalizedFlux3Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = finalize_normalized_request(
            "generate",
            inputs.into_fields(),
            RenderOptions::default(),
            &PrepareMeta::default(),
        )?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(
                &format!("references[{i}]"),
                MediaKind::Image,
                ctx.staged_inputs(),
            )?;
        }
        if let Some(ref mut init) = req.init_image {
            init.resolve("image", MediaKind::Image, ctx.staged_inputs())?;
        }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn resize_to_canvas(rgb: &[u8], sw: u32, sh: u32, ew: u32, eh: u32) -> Result<Vec<u8>> {
    if sw == ew && sh == eh {
        return Ok(rgb.to_vec());
    }
    resize_cover_crop_rgb8(
        rgb,
        sw as usize,
        sh as usize,
        ew as usize,
        eh as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

fn rgb8_to_bf16_nchw_host(rgb8: &[u8], width: u32, height: u32) -> Result<HostTensor> {
    let bf16 = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(rgb8, 3, 3, width, height)?;
    HostTensor::from_raw(
        TensorDesc::new(
            vec![1, 3, height as usize, width as usize],
            DType::Bf16,
            Layout::Nchw,
        ),
        bf16,
    )
    .map_err(|e| ModelError::InvalidInput(e.to_string()))
}
