//! Pure typed `#[entrypoint]` + `req.sample` implementation of Qwen-Image 2.1 (`_/qwen-image-2`):
//! ZERO raw request JSON, ZERO double-parsing, ZERO `resolved_slot_configs` round-trip,
//! and ONE immutable resolved layout shared by admission & execution
//! (`Owner decision 2026-12-22`, `cr-455`, `GEMINI-NEXT-11` §6).

#![forbid(unsafe_code)]

use std::sync::Arc;

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateTurboInput, ImageInput, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use qwen_lm::qwen3_vl;
use serde::{Deserialize, Serialize};
use strassen::Error;
use strassen::prelude::*;
use strassen_components::vae::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, mount_qwen_image_vae_bf16,
    postprocess_decoded_nchw_f32, qwen_image_vae_decode_packed_on_request,
    qwen_image_vae_encode_packed_on_request,
};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, OutpaintStrategy, aspect_ratio_mismatches,
    is_blank_edit_prompt, is_pure_outpaint,
};
use strassen_media::edit_preserve::SourceImage;
use strassen_media::resize::{RoundingMode, resize_lanczos3_plane_u8};
use strassen_model::diffusion::{
    ImageRefPrepPolicy, STAGE_DECODING, STAGE_DENOISING, compute_aspect_snapped_size,
    concat_optional_tensors, enter_text_encode_stage, finish_rgba8_webp_output, import_rope_pair,
    prepare_staged_image_references, reference_conditioned_torch_cpu_noise,
    resize_rgba8_and_white_rgb8, validate_text_hidden_seq,
};
use strassen_model::geometry::validate_megapixels;
use strassen_model::media::{
    renumber_promoted_angle_ref_labels, shift_angle_ref_labels, take_edit_references,
};
use strassen_model::prepare::positive_steps;
use strassen_model::{
    BoundaryOverrides, BoundaryWirePolicy, CustomSlotMountFn, EntrypointPrepareHints,
    ImageCanvasSpec, ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitPrepareSummary,
    ImageDitRequestInput, ImageDitResolvedLayout, ModelError, PDD_SLOT, PddPlan,
    StepCheckpointReader, StepCheckpointWriter, TensorDtypeCheck, TextEncodeRefMedia,
    TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx, image_dit_package,
    plan_image_dit_geometry, preserve_outpaint_rgba8, resolve_prepared_or,
    validate_ref_grids_tokens,
};

use crate::model::{forward_prefix, forward_step, least_bytes};
use crate::{
    QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_IMG_TOKENS_PER_SLOT, QWEN2_SIZE_MULTIPLE,
    QwenImage2Config, QwenImage2SchedulerConfig, build_joint_layout, build_qwen2_schedule,
    qwen2_model_timestep, timestep_sinusoidal_bf16,
};

pub const QWEN2_MAX_REFERENCES: usize = 10;
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";

const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;
const QWEN2_I2I_NOISE_DOMAIN: &str = "qwen-image-2.i2i-noise-stream/1:";
/// Empirically proven Qwen-Image 2.1 outpaint strategy (`cl-1463`, 2026-12-23 GPU A/B):
/// opaque `White` padded canvas dominates all 4 geometries (`SSIM=0.86/0.88/0.61/0.86`, zero bars,
/// zero poster-frame hallucination, zero smear blobs) paired with post-decode `PixelPaste`.
pub const QWEN2_OUTPAINT_STRATEGY: OutpaintStrategy = OutpaintStrategy::PaddedCanvas {
    fill: OutpaintFill::White,
};
pub const QWEN2_OUTPAINT_BLEND: OutpaintBlendMode = OutpaintBlendMode::PixelPaste;
const QWEN2_CANVAS: ImageCanvasSpec = ImageCanvasSpec {
    aspect_grid: QWEN2_SIZE_MULTIPLE,
    override_grid: QWEN2_SIZE_MULTIPLE,
    min_side: 64,
    max_side: 8192,
    override_max_side: 4096,
    max_pixels: QWEN2_MAX_PIXELS,
    patch_px: QWEN2_VAE_SCALE_FACTOR,
};

/// Canonical Qwen-Image 2.1 ChatML system prefix dropped from conditioning hidden states.
pub const QWEN_IMAGE_2_SYS_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Format a prompt + `num_images` ordered reference images into the exact Qwen-Image 2.1 ChatML
/// template (`QWEN_IMAGE_2_SYS_PREFIX` + `<|im_start|>user\n<image1><__media__>...{body}<|im_end|>\n<|im_start|>assistant\n`).
pub fn format_qwen_image_2_prompt(prompt: &str, num_images: usize) -> String {
    let body = if prompt.is_empty() { " " } else { prompt };
    if num_images == 0 {
        if prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX) {
            return prompt.to_owned();
        }
        return format!(
            "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        );
    }
    let mut out = String::with_capacity(
        QWEN_IMAGE_2_SYS_PREFIX.len() + num_images * 24 + body.len() + 48,
    );
    out.push_str(QWEN_IMAGE_2_SYS_PREFIX);
    out.push_str("<|im_start|>user\n");
    for pic_idx in 1..=num_images {
        if pic_idx > 1 {
            out.push(' ');
        }
        out.push_str(&format!("<image{pic_idx}><__media__>"));
    }
    out.push_str(body);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n");
    out
}

// ============================================================================
// Public Domain Helpers
// ============================================================================

pub fn default_steps(turbo: bool) -> usize {
    if turbo { QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1) } else { QWEN2_DEFAULT_STEPS }
}

pub fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    (prompt.len().div_ceil(3).saturating_add(64) as u32).clamp(256, 8192)
}

pub fn calculate_qwen2_reference_dimensions(width: u32, height: u32) -> strassen::Result<(u32, u32)> {
    compute_aspect_snapped_size(
        width, height, QWEN2_REFERENCE_ALIGN, QWEN2_REFERENCE_ALIGN, 8192,
        Some(QWEN2_REFERENCE_TARGET_AREA as u64), None,
    )
    .map_err(|e| Error::Config(e.to_string()))
}

pub fn qwen_image_2_text_encode_request(
    prompt: impl Into<String>,
    references: Vec<TextEncodeRefMedia>,
    drop_idx: usize,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let raw_prompt = prompt.into();
    let num_images = references
        .iter()
        .filter(|r| matches!(r, TextEncodeRefMedia::Image(_)))
        .count();
    let formatted = format_qwen_image_2_prompt(&raw_prompt, num_images);
    let mut req = TextEncodeRequest::new(formatted, 0)
        .with_pre_final_norm(true)
        .with_concat_layers(true)
        .with_hf_hidden_state_index(false)
        .with_chat_template_tokens(false, true)
        .with_drop_prefix(QWEN_IMAGE_2_SYS_PREFIX)
        .with_drop_idx(drop_idx)
        .with_return_image_pad_mask(true)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Derive Qwen-Image 2.1's initial latent [`NoiseSpec`] matching upstream Diffusers
/// `QwenImage21Pipeline.prepare_latents` channel-major draw order (`[0, 2, 1]`).
///
/// - **Text-to-image (`ref_digests.is_empty()`):** stream `0` (`NoiseKey::new(seed, 0, 0)`),
///   matching `torch.randn((1, 1, C, H, W), seed).view(1, C, H*W).transpose(1, 2)` bit-for-bit.
/// - **Reference editing / multi-ref (`!ref_digests.is_empty()`):** deterministic non-zero stream
///   (`| 1`) hashed from ordered reference content digests via
///   [`reference_conditioned_torch_cpu_noise`], preventing rectified-flow same-noise self-resonance.
pub fn qwen2_latent_noise_spec(
    seed: u64,
    target_len: usize,
    channels: usize,
    ref_digests: &[String],
) -> NoiseSpec {
    reference_conditioned_torch_cpu_noise(
        seed,
        QWEN2_I2I_NOISE_DOMAIN,
        ref_digests,
        [1, target_len, channels],
        DType::F32,
    )
    .with_draw_order([0, 2, 1])
}

// ============================================================================
// Immutable Resolved Request Layout Shared by Admission & Execution
// ============================================================================

pub type Qwen2ResolvedLayout = ImageDitResolvedLayout;

// ============================================================================
// Pure `#[entrypoint]` Functions (`generate`, `generate_turbo`, `image`, `upscale`)
// ============================================================================

#[entrypoint(package = "_/qwen-image-2")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "generate", || qwen2_from_generate(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn generate_turbo(req: &mut Request<'_>, input: GenerateTurboInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "generate_turbo", || qwen2_from_turbo(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "image", || qwen2_from_image(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "upscale", || qwen2_from_upscale(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

fn resolve_qwen2_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fallback: impl FnOnce() -> ImageDitRequestInput,
) -> Result<Arc<Qwen2ResolvedLayout>> {
    resolve_prepared_or(req, &format!("qwen_image_2::{entrypoint}"), || {
        build_qwen2_layout(entrypoint, fallback(), BoundaryOverrides::default(), false).map(|(l, _)| l)
    })
}

const QWEN2_CHECKPOINT_KIND: &str = "qwen-image-2";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Qwen2ResumeMeta {
    seed: u64,
    eff_w: u32,
    eff_h: u32,
    turbo: bool,
    text_seq_len: usize,
    has_padded_tokens: bool,
    ref_grids: Vec<(u32, u32)>,
}

struct Qwen2ResumeState {
    next_step: usize,
    meta: Qwen2ResumeMeta,
    latent: HostTensor,
    prompt_embeds: HostTensor,
    ref_latents: Option<HostTensor>,
    image_pad_mask: Option<Vec<bool>>,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<SourceImage>,
}

fn decode_qwen2_resume_checkpoint(
    raw: &[u8],
    layout: &Qwen2ResolvedLayout,
    cfg: &QwenImage2Config,
    eff_w: u32,
    eff_h: u32,
    target_len: usize,
    expected_steps: usize,
) -> Result<Qwen2ResumeState> {
    let op = "qwen_image_2::resume_checkpoint";
    let packed_in_ch = cfg.packed_in_channels() as usize;
    let mut ckpt =
        StepCheckpointReader::<Qwen2ResumeMeta>::open(raw, QWEN2_CHECKPOINT_KIND, expected_steps)?;
    if (ckpt.meta.eff_w, ckpt.meta.eff_h) != (eff_w, eff_h) {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("checkpoint canvas {}x{} != request canvas {eff_w}x{eff_h}", ckpt.meta.eff_w, ckpt.meta.eff_h),
        });
    }
    if ckpt.meta.turbo != layout.turbo || ckpt.meta.seed != layout.seed {
        return Err(AuthorError::InvalidOp {
            op: op.into(),
            detail: format!("checkpoint turbo/seed ({}, {}) != request ({}, {})", ckpt.meta.turbo, ckpt.meta.seed, layout.turbo, layout.seed),
        });
    }
    let total_ref_tokens = validate_ref_grids_tokens(
        &ckpt.meta.ref_grids, layout.references.len(), QWEN2_MAX_REFERENCES, 1, QWEN2_IMG_TOKENS_PER_SLOT, op,
    )?;
    let text_seq_exp = ckpt.meta.text_seq_len;
    let latent = ckpt.take_host_tensor("latent", &[1, target_len, packed_in_ch], TensorDtypeCheck::Exact(DType::F32))?;
    let (prompt_embeds, prompt_seq) = ckpt.take_seq_host_tensor(
        "prompt_embeds", cfg.context_in_dim as usize, Some(text_seq_exp), None, TensorDtypeCheck::AnyFloat,
    )?;
    let ref_latents = (total_ref_tokens > 0)
        .then(|| ckpt.take_host_tensor("ref_latents", &[1, total_ref_tokens, packed_in_ch], TensorDtypeCheck::AnyFloat))
        .transpose()?;
    let image_pad_mask = ckpt.take_bool_mask("image_pad_mask", prompt_seq)?;
    let (outpaint_mask, edit_source) = ckpt.take_outpaint_artifacts(eff_w, eff_h, !layout.upscale)?;
    let next_step = ckpt.next_step;
    let meta = ckpt.finish()?;
    Ok(Qwen2ResumeState { next_step, meta, latent, prompt_embeds, ref_latents, image_pad_mask, outpaint_mask, edit_source })
}

async fn run_qwen2_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &Qwen2ResolvedLayout,
) -> Result<Image> {
    let t_req0 = std::time::Instant::now();
    let cfg: QwenImage2Config = req.config(DIT_SLOT)?;
    let vae_cfg: QwenImage21VaeConfig = req.config(VAE_SLOT)?;
    let pdd_plan: Option<PddPlan> = req.config(PDD_SLOT).ok();
    if layout.turbo && pdd_plan.is_none() {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::turbo".into(),
            detail: "Qwen-Image 2.1 `turbo: true` requires a bound Fun-Acc PDD adapter (`turbo_lora`)".into(),
        });
    }

    let vae_scale = vae_cfg.spatial_scale_factor();
    let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));
    if !layout.width.is_multiple_of(align) || !layout.height.is_multiple_of(align) {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::canvas".into(),
            detail: format!("Qwen-Image 2.1 dimensions ({}x{}) must be multiples of {align}", layout.width, layout.height),
        });
    }

    let (eff_w, eff_h) = (layout.width, layout.height);
    let (target_lat_h, target_lat_w) = (eff_h / vae_scale, eff_w / vae_scale);
    let target_len = (target_lat_h as usize).saturating_mul(target_lat_w as usize);
    let packed_in_ch = cfg.packed_in_channels() as usize;

    // Precompute deterministic flow schedule & sinusoidal timestep table (shared by fresh + resume).
    let sigmas_f64 = match pdd_plan.as_ref() {
        Some(plan) => plan.sigmas.clone(),
        None => build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), layout.steps.max(1), target_len),
    };
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::sigmas(sigmas_f64.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
        PredictionKind::Velocity,
    )?;
    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
    let actual_steps = steps_vec.len().max(1);
    let t_dim = cfg.timestep_embed_dim as usize;
    let t_sins: Vec<_> = steps_vec
        .iter()
        .map(|st| {
            let s = sigmas_f64.get(st.index()).copied().unwrap_or_else(|| f64::from(st.sigma()));
            HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
                timestep_sinusoidal_bf16(&[qwen2_model_timestep(s)], t_dim),
            )
        })
        .collect::<Result<_>>()?;
    sampler = sampler.with_tensor_table("t_sin", t_sins)?;

    // Resume fast path (`cr-497`): when `Invoke.resume_checkpoint` is present, skip Qwen3-VL
    // text encoding and QwenImage21VAE reference encoding completely!
    let (
        start_step,
        has_native_te,
        te_ms,
        prompt_embeds,
        text_seq_len,
        has_padded_tokens,
        image_pad_mask,
        ref_latents,
        ref_grids,
        outpaint_mask,
        edit_source,
        init_f32,
    ) = if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let ckpt = decode_qwen2_resume_checkpoint(
            &resume_bytes,
            layout,
            &cfg,
            eff_w,
            eff_h,
            target_len,
            sampler.num_steps(),
        )?;
        let prompt_embeds = req.import(ckpt.prompt_embeds).await?;
        let text_seq_len = validate_text_hidden_seq(
            &prompt_embeds,
            cfg.context_in_dim as usize,
            None,
            "qwen_image_2::resume_checkpoint",
        )?;
        let ref_latents = match ckpt.ref_latents {
            Some(ht) => Some(req.import(ht).await?),
            None => None,
        };
        let init_f32 = req.import(ckpt.latent).await?;
        (
            ckpt.next_step,
            false,
            0.0_f64,
            prompt_embeds,
            text_seq_len,
            ckpt.meta.has_padded_tokens,
            ckpt.image_pad_mask,
            ref_latents,
            ckpt.meta.ref_grids,
            ckpt.outpaint_mask,
            ckpt.edit_source,
            init_f32,
        )
    } else {
        // 1. Preprocess staged references for VLM + 4-channel RGBA QwenImage21VAE + edit preservation.
        let interior_preserve = !layout.upscale
            && is_pure_outpaint(
                layout.edit_frame,
                &layout.effective_prompt,
                layout.references.len(),
            );
        let prep_refs = prepare_staged_image_references(
            req,
            layout,
            ImageRefPrepPolicy {
                op_prefix: "qwen_image_2",
                vae_in_channels: vae_cfg.in_channels,
                patch_px: vae_scale,
                outpaint_fill: QWEN2_OUTPAINT_STRATEGY.fill_or(OutpaintFill::White),
                outpaint_blend: if interior_preserve {
                    QWEN2_OUTPAINT_BLEND
                } else {
                    OutpaintBlendMode::None
                },
                allow_outpaint_padding: interior_preserve,
                allow_pixel_preserve: interior_preserve,
                stage_vlm_media: true,
            },
            |r, _| Ok((r.prep_width, r.prep_height)),
            |rgba, (w, h), r| {
                let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                    rgba, w, h, r.prep_width, r.prep_height, RoundingMode::TiesToEven, "qwen_image_2",
                )?;
                Ok((r_rgba, Some(r_rgb), r.prep_width, r.prep_height))
            },
        )
        .await?;
        let ref_digests = layout.ref_digests(false, false);

        // 2. Encode prompt (+ ordered reference images) via Qwen3-VL directly on-device (`P3`).
        let has_native_te = enter_text_encode_stage(req, TE_SLOT);
        let t_te0 = std::time::Instant::now();
        let formatted = format_qwen_image_2_prompt(&layout.effective_prompt, prep_refs.vlm_media.len());
        let overflow = if prep_refs.vlm_media.is_empty() { Overflow::Truncate } else { Overflow::Fail };
        let drop_prefix = if has_native_te {
            req.tokenize(TE_SLOT, QWEN_IMAGE_2_SYS_PREFIX, &TokenizeOpts {
                add_special_tokens: false, parse_special: true, max_tokens: None, pad_to: None,
            })?
            .len() as u32
        } else {
            0
        };
        let te_spec = TextEncode::raw(&qwen3_vl::MODEL, &formatted)
            .with_media(&prep_refs.vlm_media)
            .with_taps(Taps::pre_final_norm())
            .with_special(false, true)
            .with_drop_prefix(drop_prefix)
            .with_overflow(overflow);
        let encoded = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
        let te_ms = t_te0.elapsed().as_secs_f64() * 1000.0;
        req.tap("text.hidden", &encoded.hidden)?;

        let text_seq_len = validate_text_hidden_seq(
            &encoded.hidden, cfg.context_in_dim as usize, None, "qwen_image_2::encode_text",
        )?;
        let has_padded_tokens = encoded.meta.kinds.iter().any(|&k| k == TokenKind::Pad);

        // 3. Encode optional reference images on device via unified Qwen-Image VAE.
        let mut enc_refs = Vec::with_capacity(prep_refs.vae_inputs.len());
        for ht in &prep_refs.vae_inputs {
            enc_refs.push(qwen_image_vae_encode_packed_on_request(req, VAE_SLOT, ht, &vae_cfg).await?);
        }
        let ref_latents = concat_optional_tensors(req, enc_refs, 1).await?;

        let noise_spec = qwen2_latent_noise_spec(
            layout.seed, target_len, packed_in_ch, &ref_digests,
        );
        let init_f32 = req.noise(&noise_spec)?;
        req.tap("init.noise", &init_f32)?;

        (
            0usize,
            has_native_te,
            te_ms,
            encoded.hidden,
            text_seq_len,
            has_padded_tokens,
            encoded.meta.image_pad_mask,
            ref_latents,
            prep_refs.grids,
            prep_refs.outpaint_mask,
            prep_refs.edit_source,
            init_f32,
        )
    };

    // 4. Derive 3-axis interleaved M-RoPE (`NdRope`) + block-causal prefix KV cache (deterministic).
    let joint = build_joint_layout(
        text_seq_len, (target_lat_h, target_lat_w), &ref_grids,
        image_pad_mask.as_deref(), has_padded_tokens, cfg.axes_dims_rope,
    )
    .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::build_joint_layout".into(), detail: e.to_string() })?;
    let (cos_prefix, sin_prefix) = import_rope_pair(req, &joint.rope.slice_tokens(0, joint.prefix_len)?, DType::F32).await?;
    let (cos_target, sin_target) = import_rope_pair(req, &joint.rope.slice_tokens(joint.prefix_len, joint.target_len)?, DType::F32).await?;

    let t_zero_sin = req
        .import(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
            timestep_sinusoidal_bf16(&[0.0], t_dim),
        )?)
        .await?;

    let t_prefix0 = std::time::Instant::now();
    let (prefix_runs, prefix_segments) = (&joint.prefix_runs, &joint.token_metadata.prefix_segments);
    let prefix_kv: Vec<Tensor<'r>> = req
        .compute_many(
            &((&prompt_embeds, &ref_latents), (&t_zero_sin, &cos_prefix, &sin_prefix)),
            |ops, ((p, refs), (t0, cp, sp))| {
                forward_prefix(ops, p, refs, t0, cp, sp, prefix_runs, prefix_segments, &cfg)
            },
        )
        .await?;
    let prefix_ms = t_prefix0.elapsed().as_secs_f64() * 1000.0;

    // 5. On-device FP32 denoising strictly through resumable `req.sample_resumable(...)`.
    let t_denoise0 = std::time::Instant::now();
    req.stage(STAGE_DENOISING);
    let attention = req.dense_attention();
    let pdd_steps = pdd_plan.as_ref().map(|p| p.steps);
    let cond = (&cos_target, &sin_target, &prefix_kv);
    let sample_outcome = req
        .sample_resumable(init_f32, start_step, &sampler, &cond, |ops, x_f32, st, (ct, st_r, pkv)| {
            let pdd_step = pdd_steps.map(|n| st.index().min(n.saturating_sub(1)));
            forward_step(ops, x_f32, st.tensor("t_sin")?, ct, st_r, &pkv, &cfg, pdd_step, &attention)
        })
        .await?;
    let final_latent = match sample_outcome {
        SampleOutcome::Completed(t) => t,
        SampleOutcome::Paused {
            state_tensors,
            next_step,
            total_steps,
        } => {
            let cur_lat_t = state_tensors.into_iter().next().ok_or_else(|| {
                AuthorError::InvalidOp {
                    op: "qwen_image_2::pause".into(),
                    detail: "paused sampler returned empty state_tensors".into(),
                }
            })?;
            let meta = Qwen2ResumeMeta {
                seed: layout.seed,
                eff_w,
                eff_h,
                turbo: layout.turbo,
                text_seq_len,
                has_padded_tokens,
                ref_grids,
            };
            let mut w = StepCheckpointWriter::new(QWEN2_CHECKPOINT_KIND, next_step, total_steps, meta);
            w.push_tensor(req, "latent", &cur_lat_t).await?;
            w.push_tensor(req, "prompt_embeds", &prompt_embeds).await?;
            w.push_opt_tensor(req, "ref_latents", ref_latents.as_ref()).await?;
            w.push_opt_bool_mask("image_pad_mask", image_pad_mask.as_deref())?;
            w.push_outpaint_artifacts(outpaint_mask.as_deref(), edit_source.as_ref())?;
            match w.finish_paused(req)? {}
        }
    };
    let denoise_ms = t_denoise0.elapsed().as_secs_f64() * 1000.0;
    // The decoder needs their room.
    drop(prefix_kv);
    req.tap("latent.final", &final_latent)?;

    // 6. Unified Qwen-Image VAE decode + optional masked edit preservation + WebP encode.
    req.stage(STAGE_DECODING);
    let t_vae0 = std::time::Instant::now();
    let decoded_nchw =
        qwen_image_vae_decode_packed_on_request(req, VAE_SLOT, &final_latent, eff_w, eff_h, &vae_cfg)
            .await?;
    let vae_ms = t_vae0.elapsed().as_secs_f64() * 1000.0;

    let decoded = postprocess_decoded_nchw_f32(
        &decoded_nchw.to_f32()?, vae_cfg.out_channels, eff_h as usize, eff_w as usize,
    )
    .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::vae_postprocess".into(), detail: e.to_string() })?;
    let (out_w, out_h) = (decoded.width, decoded.height);
    let mut rgba = decoded.into_rgba8();
    if layout.upscale {
        // The model decodes transparency of its own; an upscale keeps its picture's outline.
        let picture = req.staged_image(&layout.references[0].artifact_id)?;
        let picture = req.open_image(&picture).await?;
        let (width, height) = (picture.width() as usize, picture.height() as usize);
        keep_outline(&mut rgba, (out_w as usize, out_h as usize), &picture.to_rgba8()?, (width, height))?;
    } else if is_pure_outpaint(layout.edit_frame, &layout.effective_prompt, layout.references.len())
    {
        rgba = preserve_outpaint_rgba8(
            rgba, out_w, out_h, outpaint_mask.as_deref(), edit_source.as_ref(), "qwen_image_2::edit_preserve",
        )?;
    }

    tracing::info!(
        native_te = has_native_te, resumed = start_step > 0, start_step, turbo = layout.turbo,
        steps = actual_steps, refs = layout.references.len(), te_ms = format_args!("{te_ms:.1}"),
        prefix_ms = format_args!("{prefix_ms:.1}"), denoise_ms = format_args!("{denoise_ms:.1}"),
        vae_ms = format_args!("{vae_ms:.1}"),
        total_ms = format_args!("{:.1}", t_req0.elapsed().as_secs_f64() * 1000.0),
        "Qwen-Image 2.1 pure #[entrypoint] stage timings"
    );
    req.set_output_meta("steps", serde_json::json!(actual_steps));
    finish_rgba8_webp_output(req, rgba, out_w, out_h, None).await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage` (0 Raw JSON!)
// ============================================================================

fn catalog_edit_frame(f: &CatalogEditFrame) -> EditFrame {
    EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior)
}
fn qwen2_from_generate(i: &GenerateInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, false, i.edit_frame.as_ref().map(catalog_edit_frame))
}
fn qwen2_from_turbo(i: &GenerateTurboInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, true, i.edit_frame.as_ref().map(catalog_edit_frame))
}
fn qwen2_from_image(i: &ImageInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, i.turbo, i.edit_frame.as_ref().map(catalog_edit_frame))
}
/// Gives `rgba` the alpha of `picture`, resized to it.
fn keep_outline(rgba: &mut [u8], (out_w, out_h): (usize, usize), picture: &[u8], (w, h): (usize, usize)) -> Result<()> {
    let alpha: Vec<u8> = picture.as_chunks::<4>().0.iter().map(|px| px[3]).collect();
    let alpha = resize_lanczos3_plane_u8(&alpha, w, h, out_w, out_h, RoundingMode::TiesToEven)
        .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::keep_outline".into(), detail: e.to_string() })?;
    for (px, alpha) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(alpha) {
        px[3] = alpha;
    }
    Ok(())
}

/// What `upscale` asks for, after the card of ausboss's Restore LoRA (se-147). The person's words follow it and never replace it:
/// asked for nothing, the model redraws freely and can even make an opaque picture transparent (cr-559).
fn upscale_request(said: &str, has_references: bool) -> String {
    let picture = if has_references { "<image1>" } else { "the picture" };
    let request = format!(
        "Restore {picture} at a higher resolution: remove the blur, noise and JPEG compression artifacts and recover sharp, \
         clean detail and edges, keeping the same composition, subject, line work and colours."
    );
    if said.trim().is_empty() { request } else { format!("{request}\n\n{said}") }
}

fn qwen2_from_upscale(i: &UpscaleInput) -> ImageDitRequestInput {
    ImageDitRequestInput {
        prompt: i.prompt.clone(), megapixels: Some(i.megapixels), seed: i.seed,
        turbo: true, upscale: true, init_image: Some(i.image.clone()), ..Default::default()
    }
}

fn resolve_ref_dims(
    upscale: bool, has_edit_target: bool, edit_frame: Option<EditFrame>,
    allow_outpaint_padding: bool, ref_count: usize, idx: usize,
    src_w: u32, src_h: u32, canvas_w: u32, canvas_h: u32,
) -> strassen_model::Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(ModelError::InvalidInput(format!("Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}")));
    }
    if idx == 0 && (upscale || has_edit_target || edit_frame.is_some()) {
        if !upscale && !allow_outpaint_padding && ref_count > 1 {
            // For multi-ref edits (`ref_count > 1`), cap `<image1>` to upstream
            // `QwenImage21Pipeline`'s 1 MP condition area using the cropped/overlap aspect ratio
            // (handling no-frame, pure-crop, and outpaint uniformly with zero letterbox slabs) so
            // 4+ references never blow the 32-layer BF16 prefix KV budget on 24–32 GiB GPUs.
            let (rw, rh) = edit_frame.map_or((src_w, src_h), |ef| ef.overlap_dimensions(src_w, src_h));
            return Ok(calculate_qwen2_reference_dimensions(rw, rh)?);
        }
        if let Some(ef) = edit_frame
            && !upscale
            && ef.has_outpaint()
            && !allow_outpaint_padding
        {
            // Clean unpadded overlap conditioning (`cr-584`): keep source overlap's unstretched
            // aspect ratio so `<image1>` is neither white-padded nor cover-cropped.
            let (ov_w, ov_h) = ef.overlap_dimensions(src_w, src_h);
            let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
            return QWEN2_CANVAS.resolve_aspect_size("Qwen-Image 2.1", ov_w, ov_h, canvas_mp);
        }
        if upscale || edit_frame.is_some() || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h) {
            return if u64::from(canvas_w) * u64::from(canvas_h) <= QWEN2_MAX_PIXELS {
                Ok((canvas_w, canvas_h))
            } else {
                QWEN2_CANVAS.resolve_aspect_size("Qwen-Image 2.1", canvas_w, canvas_h, 16.0)
            };
        }
        let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
        return QWEN2_CANVAS.resolve_aspect_size("Qwen-Image 2.1", src_w, src_h, canvas_mp);
    }
    Ok(calculate_qwen2_reference_dimensions(src_w, src_h)?)
}

fn build_qwen2_layout(
    entrypoint: &str,
    mut f: ImageDitRequestInput,
    overrides: BoundaryOverrides,
    is_staged: bool,
) -> strassen_model::Result<(Qwen2ResolvedLayout, ImageDitPrepareSummary)> {
    validate_megapixels(f.megapixels)?;
    let (prompt_text, mut references, edit) =
        take_edit_references(std::mem::take(&mut f.prompt), "Qwen-Image 2.1", QWEN2_MAX_REFERENCES)?;
    let mut upscale_source_prepended = false;
    if f.upscale && let Some(img) = f.init_image.take() {
        if references.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} extra reference images"
            )));
        }
        references.insert(0, img);
        upscale_source_prepended = true;
    }

    f.turbo = entrypoint.contains("turbo") || f.turbo;
    let steps = positive_steps(overrides.steps, default_steps(f.turbo))?;
    let has_edit_target = !f.upscale && edit.is_some();

    let prompt_ref_count = references.len().saturating_sub(usize::from(upscale_source_prepended));
    let renumbered = match edit.filter(|&i| i > 0) {
        Some(orig) => renumber_promoted_angle_ref_labels(&prompt_text, orig, prompt_ref_count),
        None => prompt_text,
    };
    let effective_prompt = if upscale_source_prepended {
        let extra = references.len() - 1;
        upscale_request(&shift_angle_ref_labels(&renumbered, extra), extra > 0)
    } else {
        renumbered
    };

    let interior_preserve =
        !f.upscale && is_pure_outpaint(f.edit_frame, &effective_prompt, references.len());
    if interior_preserve {
        // Carry the resolved Workflow (1) pure-outpaint decision into `layout.edit_frame` so
        // filling a blank prompt below never flips `is_pure_outpaint` back to `false` at run time.
        f.edit_frame = f.edit_frame.map(|ef| ef.with_preserve_interior(true));
    }
    // When the user leaves the prompt blank (empty or bare `<image1>` tag from Canvas) on a
    // Workflow (1) pure outpaint, `OutpaintFill::White` needs an explicit continuation prompt so
    // Qwen-Image 2.1 extends the scene instead of keeping the padded border margins blank.
    let effective_prompt = if interior_preserve && is_blank_edit_prompt(&effective_prompt) {
        "Extend <image1> naturally to expand the scene seamlessly to the edges of the frame, continuing the existing environment, lighting, textures, and background while keeping the original subject and composition unchanged.".to_owned()
    } else {
        effective_prompt
    };
    let planned = plan_image_dit_geometry(
        ImageDitGeometryPolicy {
            model_name: "Qwen-Image 2.1", ref_id_prefix: "qwen2_ref", init_id_prefix: "qwen2_init",
            canvas: QWEN2_CANVAS, block_inheritance: false,
            inherits_target: f.upscale || has_edit_target, has_edit_target,
            fallback_ref_dims: Some((1024, 1024)),
        },
        &f, &references, (overrides.width, overrides.height), is_staged,
        |idx, sw, sh, ew, eh, ef| {
            resolve_ref_dims(f.upscale, has_edit_target, ef, interior_preserve, references.len(), idx, sw, sh, ew, eh)
        },
    )?;

    let edit_preserve = interior_preserve && planned.edit_frame.is_some_and(|ef| ef.has_outpaint());
    let text_tokens = estimate_qwen2_text_tokens(&effective_prompt);
    Ok(planned.finish(f, ImageDitPlanExtras {
        effective_prompt, steps, guidance_scale: None, denoise: 1.0, upscale_denoise: None,
        text_tokens, edit_preserve, single_ref_crop_box: None,
    }))
}

fn finalize_qwen2_hints(
    spec: ImageDitRequestInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let (layout, summary) = build_qwen2_layout(ctx.entrypoint, spec, *ctx.overrides, ctx.is_staged)?;
    let (turbo, upscale) = (layout.turbo, layout.upscale);
    let (references, target) = (layout.total_ref_tokens as usize, (layout.rows * layout.cols) as usize);
    let mut hints = EntrypointPrepareHints::from_image_dit_summary(ctx, summary, layout);
    if references > 0 {
        let least = least_bytes(references, target, &QwenImage2Config::base_21());
        hints.geometry = hints.geometry.map(|geometry| geometry.with_least_bytes(least));
    }
    if turbo { hints.lora_activations.insert("turbo_lora".into(), 1.0); }
    if upscale { hints.lora_activations.insert("restore_lora".into(), 1.0); }
    Ok(hints)
}

fn qwen_image_vae_mount() -> CustomSlotMountFn {
    Arc::new(|_engine, store, weights, slot_configs, _resources| {
        let ckpt = weights
            .checkpoint(VAE_SLOT)
            .or_else(|| weights.checkpoint_by_leaf(VAE_SLOT))
            .or_else(|| weights.checkpoint("transformer"))
            .or_else(|| weights.checkpoint_by_leaf("transformer"))
            .or_else(|| weights.checkpoint(DIT_SLOT))
            .or_else(|| weights.checkpoint_by_leaf(DIT_SLOT))
            .ok_or_else(|| {
                ModelError::Weights(format!("missing required Qwen-Image VAE checkpoint slot `{VAE_SLOT}`"))
            })?;
        if !ckpt.header().is_v2() {
            return Err(ModelError::Weights(
                tensorfs::format::V2_REQUIRED_ERROR.into(),
            ));
        }
        let comp_name = if ckpt.header().component(VAE_SLOT).is_some() {
            VAE_SLOT
        } else {
            weights
                .component_name(VAE_SLOT)
                .filter(|c| ckpt.header().component(c).is_some())
                .unwrap_or(VAE_SLOT)
        };
        let vae_comp = ckpt.component(comp_name).map_err(|e| {
            ModelError::Weights(format!("Qwen-Image VAE component `{comp_name}`: {e}"))
        })?;
        let vae_cfg = QwenImage21VaeConfig::from_config(vae_comp).map_err(|e| {
            ModelError::Weights(format!("invalid Qwen-Image VAE config in `{comp_name}`: {e}"))
        })?;
        mount_qwen_image_vae_bf16(store, VAE_SLOT, Arc::clone(ckpt), comp_name).map_err(|e| {
            ModelError::Weights(format!("mount Qwen-Image VAE slot `{VAE_SLOT}`: {e}"))
        })?;
        let vae_cfg_json = serde_json::to_value(&vae_cfg)
            .map_err(|e| ModelError::Weights(format!("serialize Qwen-Image VAE config: {e}")))?;
        slot_configs.insert(VAE_SLOT.into(), vae_cfg_json);
        Ok(())
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering Qwen-Image 2.1's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &QWEN_IMAGE_2_SPEC,
        BoundaryWirePolicy::image_dit(),
        qwen_image_vae_mount(),
        QwenImage2Config::from_config,
        None,
        Some((|| qwen_image_2_text_encode_request("", Vec::new(), 0, Some(QwenImage2Config::base_21().context_in_dim as usize))) as fn() -> TextEncodeRequest),
        true,
    )
    .with_entrypoint(&GENERATE_REGISTRATION, |i: &GenerateInput, ctx| finalize_qwen2_hints(qwen2_from_generate(i), ctx))
    .with_entrypoint(&GENERATE_TURBO_REGISTRATION, |i: &GenerateTurboInput, ctx| finalize_qwen2_hints(qwen2_from_turbo(i), ctx))
    .with_entrypoint(&IMAGE_REGISTRATION, |i: &ImageInput, ctx| finalize_qwen2_hints(qwen2_from_image(i), ctx))
    .with_entrypoint(&UPSCALE_REGISTRATION, |i: &UpscaleInput, ctx| finalize_qwen2_hints(qwen2_from_upscale(i), ctx))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use cozy_plugin_spec::{MediaKind, StagedInputs};
    use serde_json::json;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::author::CheckpointWeightStore;
    use strassen::engine::Engine;
    use strassen::exec::WeightByteSource;
    use strassen::yield_gate::StepYieldGate;
    use strassen::{SmArch, WeightResolver};
    use strassen_model::{
        HostAuthorSession, InvocationEnv, InvokeMeta, LocalRunHarness, PrepareMeta,
        VRAM_CAP_BYTES_RESOURCE_KEY, read_pdd_plan,
    };

    use super::*;

    fn make_cpu_host_with_proj(cap: Option<u64>) -> (HostAuthorSession, Arc<CheckpointWeightStore>) {
        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32(WeightSlot::DEFAULT, "proj.weight", [4, 4], &eye)
            .unwrap();
        let host =
            HostAuthorSession::open_for_cpu_test(Arc::clone(&engine), cap, Arc::clone(&store))
                .unwrap();
        (host, store)
    }

    fn make_proj_lora(name: &str, out_dim: usize, in_dim: usize, delta_scale: f32) -> Arc<LoraSet> {
        let mut up = vec![0.0_f32; out_dim];
        up[0] = delta_scale;
        let mut down = vec![0.0_f32; in_dim];
        down[0] = 1.0;
        let layer = LoraLayerDelta::new(
            "proj",
            out_dim,
            in_dim,
            1,
            1.0,
            up,
            down,
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            name,
            LoraFormat::StandardLora,
            1.0,
            vec![layer],
        )))
    }

    fn eval_proj(host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>) -> Vec<f32> {
        host.run_request(env, 1, |req| {
            Box::pin(async move {
                let x = req
                    .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                    .await?;
                let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    }

    #[test]
    fn entrypoints_register_with_real_wire_schema_hashes_and_executable_descriptors() {
        let pkg = package();
        let reg = pkg.build_registry().unwrap();
        for op in ["generate", "generate_turbo", "image", "upscale"] {
            let entry = pkg.find_registration(op).expect("registered entrypoint");
            assert_ne!(entry.schema_hash(), 0);
            let desc = (entry.descriptor)();
            let fn_json = desc.to_package_function_json();
            assert_eq!(fn_json["module"], "_/qwen-image-2");
            assert_eq!(fn_json["export"], op);
            assert_eq!(
                fn_json["schema_hash"],
                format!("{:016x}", entry.schema_hash())
            );
        }
        assert_eq!(GENERATE.schema_hash(), GENERATE_REGISTRATION.schema_hash());
        assert_eq!(
            GENERATE_TURBO.schema_hash(),
            GENERATE_TURBO_REGISTRATION.schema_hash()
        );
        assert!(reg.describe("_/qwen-image-2", "generate_turbo").is_some());
        assert!(reg.describe("_/qwen-image-2", "upscale").is_some());
    }

    #[test]
    fn qwen2_schedule_turbo_pdd_plan_prepare_and_prompt_wrapping_contracts() {
        let sigmas = build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), 40, 4096);
        assert_eq!(sigmas.len(), 41);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(sigmas[40], 0.0);
        for w in sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {w:?}");
        }

        let valid_pdd =
            br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.91,0.78,0.55,0.0]}"#;
        let plan = read_pdd_plan(valid_pdd).unwrap();
        assert_eq!(plan.steps, 4);
        assert_eq!(plan.sigmas.len(), 5);
        assert!(
            read_pdd_plan(
                br#"{"pdd_num_steps":4,"pdd_block_size":2,"pdd_sigmas":[1.0,0.5,0.2,0.1,0.0]}"#
            )
            .is_err()
        );
        assert!(read_pdd_plan(br#"{"pdd_num_steps":4,"pdd_sigmas":[1.0,0.0]}"#).is_err());

        let f0 = format_qwen_image_2_prompt("a fox", 0);
        assert_eq!(
            f0,
            format!(
                "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\na fox<|im_end|>\n<|im_start|>assistant\n"
            )
        );
        let f2 = format_qwen_image_2_prompt("Combine <image1> and <image2>", 2);
        assert!(f2.contains(
            "<|im_start|>user\n<image1><__media__> <image2><__media__>Combine <image1> and <image2><|im_end|>\n<|im_start|>assistant\n"
        ));

        let pkg = package();
        let meta = PrepareMeta::default();
        let prep = pkg
            .prepare_invocation(
                "generate",
                json!({"prompt": "editorial photo", "width": 1024, "height": 1024}),
                &meta,
                None,
            )
            .unwrap();
        assert!(!prep.turbo);
        assert!(prep.lora_activations.is_empty());
        assert!(prep.resolved_slot_configs.is_empty());
        assert!(prep.decoded_input.is_present());
        assert_eq!(prep.features["steps"], json!(40));
        assert_eq!(prep.features["seed"], json!(42));

        let prep_turbo = pkg
            .prepare_invocation(
                "generate_turbo",
                json!({"prompt": "glass orb", "width": 1024, "height": 1024}),
                &meta,
                None,
            )
            .unwrap();
        assert!(prep_turbo.turbo);
        assert_eq!(prep_turbo.lora_activations.get("turbo_lora"), Some(&1.0));
        assert_eq!(prep_turbo.features["steps"], json!(4));
        assert!(!prep_turbo.output_meta.has_alpha);

        let prep_upscale = pkg
            .prepare_invocation(
                "upscale",
                json!({"image": "img0", "megapixels": 4.0}),
                &meta,
                None,
            )
            .unwrap();
        assert!(prep_upscale.turbo);
        assert_eq!(prep_upscale.lora_activations.get("turbo_lora"), Some(&1.0));
        assert_eq!(prep_upscale.lora_activations.get("restore_lora"), Some(&1.0));
        assert_eq!(
            prep_upscale.output_meta.prompt,
            "Restore the picture at a higher resolution: remove the blur, noise and JPEG compression artifacts and recover sharp, \
             clean detail and edges, keeping the same composition, subject, line work and colours."
        );
        assert_eq!(upscale_request("the sign says OPEN", false), format!("{}\n\nthe sign says OPEN", prep_upscale.output_meta.prompt));
        let prep_said = pkg
            .prepare_invocation(
                "upscale",
                json!({"image": "img0", "prompt": {"text": "the lettering of <image1>", "references": {"image1": "img1"}}}),
                &meta,
                None,
            )
            .unwrap();
        assert_eq!(prep_said.output_meta.prompt, upscale_request("the lettering of <image2>", true));
        assert!(prep_said.output_meta.prompt.starts_with("Restore <image1> at"));

        // An opaque picture stays opaque whatever the model decoded, and a transparent one keeps its outline.
        let mut made = [[9, 9, 9, 0]; 16].concat();
        keep_outline(&mut made, (4, 4), &[[1, 2, 3, 255]; 4].concat(), (2, 2)).unwrap();
        assert_eq!(made, [[9, 9, 9, 255]; 16].concat());
        let half = [[0, 0, 0, 0], [0, 0, 0, 255], [0, 0, 0, 0], [0, 0, 0, 255]].concat();
        keep_outline(&mut made, (4, 4), &half, (2, 2)).unwrap();
        assert!(made.chunks_exact(16).all(|row| row[3] == 0 && row[15] == 255 && row[7] < row[11]));

        assert_eq!(
            calculate_qwen2_reference_dimensions(1500, 2000).unwrap(),
            (896, 1184)
        );
        assert!(
            pkg.prepare_invocation(
                "generate",
                json!({"prompt": "hi", "keep_unchanged": true}),
                &meta,
                None,
            )
            .is_err()
        );
        for ep in ["generate", "generate_turbo", "image"] {
            for val in [true, false] {
                let err = pkg
                    .prepare_invocation(
                        ep,
                        json!({"prompt": "glass orb", "transparent": val}),
                        &meta,
                        None,
                    )
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ModelError::Schema(cozy_plugin_spec::SchemaError::RetiredField {
                            ref field,
                            ref reason,
                            ..
                        }) if field == "transparent" && reason.contains("birefnet")
                    ),
                    "expected retired-field refusal for qwen-image-2/{ep} transparent={val}, got: {err:?}"
                );
            }
        }
    }

    #[test]
    fn staged_reference_resolves_exact_geometry_shared_by_admission_and_execution() {
        let dir = tempfile::tempdir().unwrap();
        let ref_path = dir.path().join("ref1500x2000.png");
        let rgb = vec![128u8; 1500 * 2000 * 3];
        let png = strassen_media::image::encode_png_rgb(&rgb, 1500, 2000).unwrap();
        std::fs::write(&ref_path, png).unwrap();

        let mut staged = StagedInputs::default();
        let mut item =
            cozy_plugin_spec::ResolvedStagedMedia::from_path("img0", MediaKind::Image, ref_path);
        item.width = Some(1500);
        item.height = Some(2000);
        item.media_type = "image/png".into();
        staged.insert(item);

        let pkg = package();
        let hints = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "portrait of <ref>", "references": { "ref": "img0" } },
                    "width": 1024,
                    "height": 1024
                }),
                &PrepareMeta::default(),
                Some(&staged),
            )
            .unwrap();
        let geom = hints.geometry.expect("geometry");
        let layout = hints.prepared_state::<Qwen2ResolvedLayout>().expect("typed layout");
        assert!(hints.resolved_slot_configs.is_empty());
        assert_eq!((layout.references[0].prep_width, layout.references[0].prep_height), (896, 1184));
        assert_eq!(layout.total_ref_tokens, 4144);
        assert_eq!(geom.reference_tokens, layout.total_ref_tokens);
        assert!(geom.least_bytes > 4144 * (512 << 10), "a reference's keys and values take half a MiB for each token");
        assert!(layout.references[0].digest.starts_with("sha256:"));
        assert_eq!(hints.output_meta.references[0].digest, layout.references[0].digest);
    }

    #[test]
    fn qwen2_noise_spec_matches_diffusers_t2i_and_wires_bound_ref_digests_into_request_noise() {
        let t2i = qwen2_latent_noise_spec(42, 4096, 64, &[]);
        assert_eq!(t2i.key.seed, 42);
        assert_eq!(t2i.key.stream, 0);
        assert_eq!(t2i.draw_order.as_deref(), Some(&[0, 2, 1][..]));

        let ref_a = vec!["sha256:aaaa1111".to_owned()];
        let ref_b = vec!["sha256:bbbb2222".to_owned()];
        let i2i_a1 = qwen2_latent_noise_spec(42, 4096, 64, &ref_a);
        let i2i_a2 = qwen2_latent_noise_spec(42, 4096, 64, &ref_a);
        let i2i_b = qwen2_latent_noise_spec(42, 4096, 64, &ref_b);
        assert_eq!(i2i_a1, i2i_a2);
        assert_ne!(i2i_a1.key.stream, 0);
        assert_ne!(i2i_a1.key.stream, i2i_b.key.stream);
        assert_eq!(i2i_a1.draw_order.as_deref(), Some(&[0, 2, 1][..]));

        let ab = qwen2_latent_noise_spec(42, 4096, 64, &["sha256:aaaa".into(), "sha256:bbbb".into()]);
        let ba = qwen2_latent_noise_spec(42, 4096, 64, &["sha256:bbbb".into(), "sha256:aaaa".into()]);
        assert_ne!(ab.key.stream, ba.key.stream);

        let (mut host, _) = make_cpu_host_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();
        let draw = |host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>, digests: &[String]| {
            let spec = qwen2_latent_noise_spec(42, 8, 4, digests);
            host.run_request(env, 1, move |req| {
                Box::pin(async move {
                    let t = req.noise(&spec)?;
                    req.readback(&t).await
                })
            })
            .unwrap()
            .to_f32()
            .unwrap()
        };
        let n_t2i = draw(&mut host, &mut env, &[]);
        let n_a1 = draw(&mut host, &mut env, &ref_a);
        let n_a2 = draw(&mut host, &mut env, &ref_a);
        let n_b = draw(&mut host, &mut env, &ref_b);
        assert_eq!(n_a1, n_a2);
        assert_ne!(n_t2i, n_a1);
        assert_ne!(n_a1, n_b);
    }

    #[test]
    fn turbo_pdd_heads_and_adapters_commit_and_rollback_atomically_with_slot_revisions() {
        let (mut host, store) = make_cpu_host_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let eval_with_loras = |host: &mut HostAuthorSession,
                               harness: &mut LocalRunHarness,
                               loras: &Arc<LoraSet>|
         -> Vec<f32> {
            let mut env = harness.env().with_loras(Arc::clone(loras));
            eval_proj(host, &mut env)
        };

        let make_plan = |steps: usize| PddPlan {
            steps,
            sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
            heads_shape: [steps, 2, 2],
        };
        let make_heads = |val: f32| HostTensor::from_f32(&vec![val; 4 * 2 * 2], [4, 2, 2]).unwrap();
        let empty = LoraSet::empty_arc();

        let rev0 = store.revision();
        let slot_revs0 = store.slot_revisions();
        assert!(store.resolve(PDD_SLOT, "pdd_head.0.weight").is_err());
        let bad_first_lora = make_proj_lora("pdd_bad_first", 8, 8, 5.0);
        let bad_first_heads = make_heads(9.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &bad_first_lora,
                Some((PDD_SLOT, "pdd_head", Some(&bad_first_heads))),
                Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev0);
        assert_eq!(store.slot_revisions(), slot_revs0);
        assert!(store.resolve(PDD_SLOT, "pdd_head.0.weight").is_err());
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &empty),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let lora_a = make_proj_lora("pdd_a", 4, 4, 1.0);
        let heads_a = make_heads(2.0);
        host.sync_loras_with_dim0_slices(
            &lora_a,
            Some((PDD_SLOT, "pdd_head", Some(&heads_a))),
            Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
        )
        .unwrap();
        let rev_a = store.revision();
        let slot_revs_a = store.slot_revisions();
        assert!(rev_a > rev0);
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &lora_a),
            vec![2.0, 2.0, 3.0, 4.0]
        );

        let lora_b_bad = make_proj_lora("pdd_b_bad", 8, 8, 7.0);
        let heads_b = make_heads(9.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &lora_b_bad,
                Some((PDD_SLOT, "pdd_head", Some(&heads_b))),
                Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev_a);
        assert_eq!(store.slot_revisions(), slot_revs_a);
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &lora_a),
            vec![2.0, 2.0, 3.0, 4.0]
        );
        let h0_after = store
            .load_weight_bytes(PDD_SLOT, "pdd_head.0.weight")
            .unwrap();
        let vals_after: Vec<f32> = h0_after
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_after, vec![2.0; 4]);

        let bad_heads = HostTensor::from_f32(&[3.0; 4], [4]).unwrap();
        let good_lora_b = make_proj_lora("pdd_good_b", 4, 4, 3.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &good_lora_b,
                Some((PDD_SLOT, "pdd_head", Some(&bad_heads))),
                Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev_a);
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &lora_a),
            vec![2.0, 2.0, 3.0, 4.0]
        );

        host.sync_loras_with_dim0_slices(
            &empty,
            Some((PDD_SLOT, "pdd_head", None)),
            Some((PDD_SLOT, None)),
        )
        .unwrap();
        assert!(store.resolve(PDD_SLOT, "pdd_head.0.weight").is_err());
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &empty),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn s5_telemetry_demote_and_req_sample_cooperative_yield_gate() {
        let cap = 32 * 1024 * 1024u64;
        let (mut host, _) = make_cpu_host_with_proj(Some(cap));
        let mut harness = LocalRunHarness::new();
        harness
            .weights
            .insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(cap));
        let gate = Arc::new(StepYieldGate::new());
        let handle = gate.request_yield();
        let yielded_flag = Arc::new(AtomicBool::new(false));
        let yielded_bg = Arc::clone(&yielded_flag);
        let waiter = std::thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            if matches!(outcome, strassen::YieldWaitOutcome::Yielded { .. }) {
                yielded_bg.store(true, Ordering::Release);
            }
            handle.release_yield();
        });
        harness.yield_gate = Some(Arc::clone(&gate));

        let mut env = harness.env().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(cap),
            ..Default::default()
        });

        let out = host
            .run_request(&mut env, 3, |req| {
                Box::pin(async move {
                    let x = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                        .await?;
                    let sampler = Sampler::new(
                        SamplerKind::Euler,
                        Grid::sigmas(vec![1.0, 0.66, 0.33, 0.0], SigmaSpace::Flow)?,
                        PredictionKind::Velocity,
                    )?;
                    let fin = req
                        .sample(x, &sampler, &(), |ops, cur, _st, ()| {
                            let y = ops.linear("proj", cur, 4)?;
                            ops.scale(y, 0.0)
                        })
                        .await?;
                    req.readback(&fin).await
                })
            })
            .unwrap();
        waiter.join().unwrap();
        assert_eq!(out.to_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            yielded_flag.load(Ordering::Acquire),
            "req.sample must cooperatively yield when StepYieldGate requests yield"
        );

        let vram = host.last_request_vram_telemetry();
        assert_eq!(vram.vram_cap_bytes, Some(cap));
        assert!(vram.peak_vram_bytes >= vram.end_residency_bytes);
        assert!(vram.peak_vram_bytes > 0);
        assert!(!vram.sample_source.is_empty());
        assert!(!vram.sample_interval.is_empty());

        assert!(host.resident_pinned_weight_count() >= 1);
        assert!(host.resident_gpu_bytes() > 0);
        host.demote();
        assert_eq!(host.resident_pinned_weight_count(), 0);
        assert_eq!(host.resident_gpu_bytes(), 0);
    }

    #[test]
    fn turbo_without_bound_pdd_overlay_refuses_loudly_through_operation_registry() {
        let pkg = package();
        let reg = pkg.build_registry().unwrap();
        let (mut host, _) = make_cpu_host_with_proj(None);
        host.set_slot_config_json(
            DIT_SLOT,
            serde_json::to_value(QwenImage2Config::base_21()).unwrap(),
        );
        host.set_slot_config_json(
            VAE_SLOT,
            serde_json::to_value(QwenImage21VaeConfig::qwen_image_21()).unwrap(),
        );
        let hints = pkg
            .prepare_invocation(
                "generate_turbo",
                json!({"prompt": "a red fox", "width": 512, "height": 512}),
                &PrepareMeta::default(),
                None,
            )
            .unwrap();
        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();
        let err = host
            .run_entrypoint(
                &mut env,
                &reg,
                "_/qwen-image-2",
                "generate_turbo",
                Some(GENERATE_TURBO.schema_hash()),
                &hints,
                Default::default(),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("turbo_lora"),
            "expected missing turbo_lora refusal, got: {err}"
        );
        assert!(host.artifact_store().lock().unwrap().snapshot_ids().is_empty());
        assert_eq!(host.artifact_store().lock().unwrap().retained_bytes(), 0);
    }

    #[test]
    fn qwen2_step_checkpoint_roundtrips_t2i_and_ref_outpaint() {
        let tiny_cfg = QwenImage2Config {
            variant: crate::QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 4,
            out_channels: 4,
            num_layers: 1,
            num_attention_heads: 1,
            attention_head_dim: 8,
            context_in_dim: 4,
            timestep_embed_dim: 4,
            mlp_ratio: 2,
            axes_dims_rope: [2, 2, 4],
            eps: 1e-6,
            causal_condition: true,
        };
        let latent =
            HostTensor::from_f32(&[0.25_f32, -0.5, 1.5, -2.0, 0.1, 0.2, 0.3, 0.4], [1, 2, 4])
                .unwrap();
        let prompt = HostTensor::from_f32_as(&[1.0_f32; 12], [1, 3, 4], DType::Bf16).unwrap();

        let pack_raw = |next_step: usize,
                        total_steps: usize,
                        meta: Qwen2ResumeMeta,
                        lat: &HostTensor,
                        pe: &HostTensor,
                        refs: Option<&HostTensor>,
                        pad_mask: Option<&[bool]>,
                        out_mask: Option<&[u8]>,
                        src: Option<&SourceImage>| {
            let mut w = StepCheckpointWriter::new(QWEN2_CHECKPOINT_KIND, next_step, total_steps, meta);
            w.push_host_tensor("latent", lat.clone()).unwrap();
            w.push_host_tensor("prompt_embeds", pe.clone()).unwrap();
            w.push_opt_host_tensor("ref_latents", refs.cloned()).unwrap();
            w.push_opt_bool_mask("image_pad_mask", pad_mask).unwrap();
            w.push_outpaint_artifacts(out_mask, src).unwrap();
            w.finish().unwrap()
        };

        // 1. Minimal T2I checkpoint.
        let t2i_layout = package()
            .prepare_invocation(
                "generate",
                json!({"prompt": "fox", "width": 64, "height": 64, "seed": 42}),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        let raw_t2i = pack_raw(
            2,
            40,
            Qwen2ResumeMeta {
                seed: 42,
                eff_w: 64,
                eff_h: 64,
                turbo: false,
                text_seq_len: 3,
                has_padded_tokens: false,
                ref_grids: vec![],
            },
            &latent,
            &prompt,
            None,
            None,
            None,
            None,
        );
        let dec_t2i =
            decode_qwen2_resume_checkpoint(&raw_t2i, &t2i_layout, &tiny_cfg, 64, 64, 2, 40)
                .unwrap();
        assert_eq!((dec_t2i.next_step, dec_t2i.meta.seed), (2, 42));
        assert_eq!((dec_t2i.meta.eff_w, dec_t2i.meta.eff_h, dec_t2i.meta.turbo), (64, 64, false));
        assert_eq!(dec_t2i.latent, latent);
        assert_eq!(dec_t2i.prompt_embeds, prompt);
        assert!(dec_t2i.ref_latents.is_none());
        assert!(dec_t2i.image_pad_mask.is_none());
        assert!(dec_t2i.outpaint_mask.is_none());
        assert!(dec_t2i.edit_source.is_none());

        // 2. Multi-ref + image_pad_mask + outpaint_mask + RGBA8 SourceImage checkpoint.
        let refs = HostTensor::from_f32_as(&[0.5_f32; 16], [1, 4, 4], DType::Bf16).unwrap();
        let pad_mask = vec![false, true, false];
        let valid_out_mask = vec![255u8; 64 * 64];
        let valid_src = SourceImage::rgba8(64, 64, vec![12u8; 64 * 64 * 4]).unwrap();
        let mut layout = package()
            .prepare_invocation(
                "generate_turbo",
                json!({
                    "prompt": { "text": "edit <ref>", "references": { "ref": "img0" } },
                    "width": 64,
                    "height": 64,
                    "seed": 7
                }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        let base_meta = Qwen2ResumeMeta {
            seed: 7,
            eff_w: 64,
            eff_h: 64,
            turbo: true,
            text_seq_len: 3,
            has_padded_tokens: true,
            ref_grids: vec![(2, 2)],
        };
        let raw_full = pack_raw(
            2,
            4,
            base_meta.clone(),
            &latent,
            &prompt,
            Some(&refs),
            Some(&pad_mask),
            Some(&valid_out_mask),
            Some(&valid_src),
        );
        let dec_full =
            decode_qwen2_resume_checkpoint(&raw_full, &layout, &tiny_cfg, 64, 64, 2, 4).unwrap();
        assert!(dec_full.meta.turbo && dec_full.meta.has_padded_tokens);
        assert_eq!(dec_full.meta.ref_grids, vec![(2, 2)]);
        assert_eq!(dec_full.ref_latents.as_ref(), Some(&refs));
        assert_eq!(dec_full.image_pad_mask.as_deref(), Some(pad_mask.as_slice()));
        assert_eq!(dec_full.outpaint_mask.as_deref(), Some(valid_out_mask.as_slice()));
        let dec_src = dec_full.edit_source.expect("edit_source");
        assert_eq!((dec_src.width, dec_src.height, dec_src.channels), (64, 64, 4));
        assert_eq!(dec_src.pixels, valid_src.pixels);

        // 3. Truncated bytes & adversarial resume validation fail closed.
        assert!(
            decode_qwen2_resume_checkpoint(
                &raw_t2i[..raw_t2i.len() - 3], &t2i_layout, &tiny_cfg, 64, 64, 2, 40,
            )
            .is_err()
        );
        // Mismatched total_steps, seed, overflowing ref_grids, oversized/non-float tensors, upscale outpaint.
        assert!(decode_qwen2_resume_checkpoint(&raw_full, &layout, &tiny_cfg, 64, 64, 2, 8).is_err());
        {
            let mut m = base_meta.clone();
            m.seed = 999;
            let raw = pack_raw(2, 4, m, &latent, &prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let mut m = base_meta.clone();
            m.ref_grids = vec![(u32::MAX, u32::MAX)];
            let raw = pack_raw(2, 4, m, &latent, &prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let big_refs = HostTensor::from_f32_as(&[0.5_f32; 32], [1, 8, 4], DType::Bf16).unwrap();
            let raw = pack_raw(2, 4, base_meta.clone(), &latent, &prompt, Some(&big_refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let u8_refs = HostTensor::from_raw(TensorDesc::contiguous(vec![1, 4, 4], DType::U8), vec![0u8; 16]).unwrap();
            let raw = pack_raw(2, 4, base_meta.clone(), &latent, &prompt, Some(&u8_refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let u8_prompt = HostTensor::from_raw(TensorDesc::contiguous(vec![1, 3, 4], DType::U8), vec![0u8; 12]).unwrap();
            let raw = pack_raw(2, 4, base_meta, &latent, &u8_prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            layout.upscale = true;
            assert!(decode_qwen2_resume_checkpoint(&raw_full, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
    }

    #[test]
    fn qwen2_sample_resumable_pause_and_resume_is_bit_exact_for_base_and_turbo_pdd() {
        let cfg = QwenImage2Config {
            variant: crate::QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 4,
            out_channels: 4,
            num_layers: 1,
            num_attention_heads: 1,
            attention_head_dim: 8,
            context_in_dim: 4,
            timestep_embed_dim: 4,
            mlp_ratio: 2,
            axes_dims_rope: [2, 2, 4],
            eps: 1e-6,
            causal_condition: true,
        };
        let (d, ff, in_c, ctx_c, t_c, hd) = (8usize, 16, 4, 4, 4, 8);
        let store = Arc::new(CheckpointWeightStore::new());
        let diag = |rows: usize, cols: usize, s: f32| -> Vec<f32> {
            let mut w = vec![0.0_f32; rows * cols];
            for i in 0..rows.min(cols) {
                w[i * cols + i] = s * (1.0 + (i as f32) * 0.05);
            }
            w
        };
        store.insert_bf16(DIT_SLOT, "img_in.weight", [d, in_c], &diag(d, in_c, 0.2)).unwrap();
        store.insert_bf16(DIT_SLOT, "txt_in.text_norm.weight", [ctx_c], &vec![0.1; ctx_c]).unwrap();
        store.insert_bf16(DIT_SLOT, "txt_in.in_layer.weight", [d, ctx_c], &diag(d, ctx_c, 0.25)).unwrap();
        store.insert_bf16(DIT_SLOT, "txt_in.out_layer.weight", [d, d], &diag(d, d, 0.25)).unwrap();
        store.insert_bf16(DIT_SLOT, "time_text_embed.timestep_embedder.linear_1.weight", [d, t_c], &diag(d, t_c, 0.3)).unwrap();
        store.insert_bf16(DIT_SLOT, "time_text_embed.timestep_embedder.linear_2.weight", [d, d], &diag(d, d, 0.3)).unwrap();
        store.insert_bf16(DIT_SLOT, "modulation.1.weight", [4 * d, d], &diag(4 * d, d, 0.1)).unwrap();
        store.insert_bf16(DIT_SLOT, "norm_out.linear.weight", [d, d], &diag(d, d, 0.15)).unwrap();
        store.insert_bf16(DIT_SLOT, "proj_out.weight", [in_c, d], &diag(in_c, d, 0.2)).unwrap();
        let p = "transformer_blocks.0";
        for leaf in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
            store.insert_bf16(DIT_SLOT, format!("{p}.{leaf}.weight"), [d, d], &diag(d, d, 0.15)).unwrap();
        }
        store.insert_bf16(DIT_SLOT, format!("{p}.attn.norm_q.weight"), [hd], &vec![1.0; hd]).unwrap();
        store.insert_bf16(DIT_SLOT, format!("{p}.attn.norm_k.weight"), [hd], &vec![1.0; hd]).unwrap();
        store.insert_bf16(DIT_SLOT, format!("{p}.img_mlp.gate_layer.weight"), [ff, d], &diag(ff, d, 0.1)).unwrap();
        store.insert_bf16(DIT_SLOT, format!("{p}.img_mlp.proj.weight"), [ff, d], &diag(ff, d, 0.1)).unwrap();
        store.insert_bf16(DIT_SLOT, format!("{p}.img_mlp.out.weight"), [d, ff], &diag(d, ff, 0.1)).unwrap();
        for step in 0..4 {
            // Distinct per-step PDD heads prove resumed `st.index()` selects the exact right head!
            let s = 0.15 + (step as f32) * 0.07;
            store.insert_bf16(PDD_SLOT, format!("pdd_head.{step}.weight"), [in_c, d], &diag(in_c, d, s)).unwrap();
        }

        let prompt_ht = HostTensor::from_f32_as(
            &[0.5, -0.25, 0.75, 0.1, -0.3, 0.4, 0.2, -0.6, 0.15, -0.45, 0.35, 0.25],
            [1, 3, ctx_c],
            DType::Bf16,
        )
        .unwrap();
        let ref_ht = HostTensor::from_f32_as(
            &[0.2, 0.4, -0.1, 0.3, -0.2, 0.1, 0.5, -0.4, 0.3, -0.1, 0.2, 0.6, 0.1, 0.2, -0.3, 0.4],
            [1, 4, in_c],
            DType::Bf16,
        )
        .unwrap();
        let init_ht = HostTensor::from_f32(
            &[0.8, -0.4, 0.2, 1.1, -0.7, 0.3, -0.9, 0.5, 0.1, 0.6, -0.2, 0.4, -0.5, 0.9, 0.3, -0.8],
            [1, 4, in_c],
        )
        .unwrap();
        let sigmas = [1.0_f64, 0.75, 0.5, 0.25, 0.0];

        let run_segment = |host: &mut HostAuthorSession,
                           turbo: bool,
                           resume: Option<Vec<u8>>,
                           pause_after: Option<usize>|
         -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)> {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_after.is_some() {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let meta = InvokeMeta {
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            };
            let mut env = harness.env().with_invoke_meta(meta);
            let cfg_c = cfg.clone();
            let prompt_c = prompt_ht.clone();
            let ref_c = ref_ht.clone();
            let init_c = init_ht.clone();
            let gate_c = Arc::clone(&gate);
            let res = host.run_request(&mut env, 4, move |req| {
                Box::pin(async move {
                    let mut sampler = Sampler::new(
                        SamplerKind::Euler,
                        Grid::sigmas(sigmas.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
                        PredictionKind::Velocity,
                    )?;
                    let t_sins: Vec<_> = sampler
                        .steps()
                        .map(|st| {
                            HostTensor::from_raw(
                                TensorDesc::contiguous(vec![1, t_c], DType::Bf16),
                                timestep_sinusoidal_bf16(&[qwen2_model_timestep(sigmas[st.index()])], t_c),
                            )
                        })
                        .collect::<Result<_>>()?;
                    sampler = sampler.with_tensor_table("t_sin", t_sins)?;

                    let (start_step, pe, rl, lat, ref_grids, img_pad_mask) =
                        if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                            let mut ck = StepCheckpointReader::<Qwen2ResumeMeta>::open(
                                &raw,
                                QWEN2_CHECKPOINT_KIND,
                                4,
                            )?;
                            assert_eq!(ck.meta.turbo, turbo);
                            let pe_ht = ck.take_host_tensor("prompt_embeds", &[1, 3, ctx_c], TensorDtypeCheck::AnyFloat)?;
                            let rl_ht = ck.take_host_tensor("ref_latents", &[1, 4, in_c], TensorDtypeCheck::AnyFloat)?;
                            let lat_ht = ck.take_host_tensor("latent", &[1, 4, in_c], TensorDtypeCheck::Exact(DType::F32))?;
                            let mask = ck.take_bool_mask("image_pad_mask", 3)?;
                            let ns = ck.next_step;
                            let meta = ck.finish()?;
                            (
                                ns,
                                req.import(pe_ht).await?,
                                Some(req.import(rl_ht).await?),
                                req.import(lat_ht).await?,
                                meta.ref_grids,
                                mask,
                            )
                        } else {
                            (
                                0usize,
                                req.import(prompt_c).await?,
                                Some(req.import(ref_c).await?),
                                req.import(init_c).await?,
                                vec![(2u32, 2u32)],
                                Some(vec![false, true, false]),
                            )
                        };

                    let joint = build_joint_layout(
                        3, (2, 2), &ref_grids, img_pad_mask.as_deref(), false, cfg_c.axes_dims_rope,
                    )
                    .map_err(|e| AuthorError::InvalidOp { op: "joint".into(), detail: e.to_string() })?;
                    let (cp, sp) = import_rope_pair(req, &joint.rope.slice_tokens(0, joint.prefix_len)?, DType::F32).await?;
                    let (ct, st_r) = import_rope_pair(req, &joint.rope.slice_tokens(joint.prefix_len, joint.target_len)?, DType::F32).await?;
                    let t0 = req
                        .import(HostTensor::from_raw(
                            TensorDesc::contiguous(vec![1, t_c], DType::Bf16),
                            timestep_sinusoidal_bf16(&[0.0], t_c),
                        )?)
                        .await?;
                    let prefix_kv = req
                        .compute_many(&((&pe, &rl), (&t0, &cp, &sp)), |ops, ((p, r), (tz, c, s))| {
                            forward_prefix(ops, p, r, tz, c, s, &joint.prefix_runs, &joint.token_metadata.prefix_segments, &cfg_c)
                        })
                        .await?;

                    if let Some(target_pause) = pause_after {
                        // Trigger clean yield immediately if we want to pause after `start_step + 1` == `target_pause`.
                        if target_pause == start_step + 1 {
                            gate_c.request_clean_yield();
                        }
                    }
                    let attention = req.dense_attention();
                    let pdd_steps = turbo.then_some(4usize);
                    let cond = (&ct, &st_r, &prefix_kv);
                    match req
                        .sample_resumable(lat, start_step, &sampler, &cond, |ops, x, st, (c, s, pkv)| {
                            let pdd_step = pdd_steps.map(|n| st.index().min(n.saturating_sub(1)));
                            forward_step(ops, x, st.tensor("t_sin")?, c, s, &pkv, &cfg_c, pdd_step, &attention)
                        })
                        .await?
                    {
                        SampleOutcome::Completed(fin) => req.readback(&fin).await?.to_f32(),
                        SampleOutcome::Paused { state_tensors, next_step, total_steps } => {
                            let meta = Qwen2ResumeMeta {
                                seed: 42,
                                eff_w: 32,
                                eff_h: 32,
                                turbo,
                                text_seq_len: 3,
                                has_padded_tokens: false,
                                ref_grids,
                            };
                            let mut w = StepCheckpointWriter::new(
                                QWEN2_CHECKPOINT_KIND,
                                next_step,
                                total_steps,
                                meta,
                            );
                            w.push_tensor(req, "latent", &state_tensors[0]).await?;
                            w.push_tensor(req, "prompt_embeds", &pe).await?;
                            w.push_opt_tensor(req, "ref_latents", rl.as_ref()).await?;
                            w.push_opt_bool_mask("image_pad_mask", img_pad_mask.as_deref())?;
                            match w.finish_paused(req)? {}
                        }
                    }
                })
            });
            match res {
                Ok(v) => Ok(v),
                Err(ModelError::Paused {
                    state: Some(state),
                    next_step,
                    total_steps,
                }) => Err((next_step, total_steps, state.bytes().to_vec())),
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        };

        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store)
            .unwrap()
            .with_default_slot(DIT_SLOT);
        for turbo in [false, true] {
            let uninterrupted = run_segment(&mut host, turbo, None, None).unwrap();
            // Double pause (0 -> 1 -> 2 -> 4) exercising both base proj_out and distinct PDD heads!
            let (ns1, tot1, ckpt1) = run_segment(&mut host, turbo, None, Some(1)).unwrap_err();
            assert_eq!((ns1, tot1), (1, 4));
            let (ns2, tot2, ckpt2) = run_segment(&mut host, turbo, Some(ckpt1), Some(2)).unwrap_err();
            assert_eq!((ns2, tot2), (2, 4));
            let resumed = run_segment(&mut host, turbo, Some(ckpt2), None).unwrap();
            assert_eq!(
                resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                uninterrupted.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "qwen-image-2 (turbo={turbo}) double pause+resume must be bit-exact to uninterrupted run"
            );
        }
    }

    #[test]
    fn qwen_image_2_text_encode_request_formats_empty_prompt_with_sys_prefix() {
        let req = qwen_image_2_text_encode_request("", Vec::new(), 0, Some(3584));
        let expected = format_qwen_image_2_prompt("", 0);
        assert_eq!(req.prompt, expected);
        assert!(
            req.prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX),
            "empty prompt must still carry QWEN_IMAGE_2_SYS_PREFIX so drop_prefix matches"
        );
        assert!(
            req.prompt.len() > QWEN_IMAGE_2_SYS_PREFIX.len(),
            "formatted empty prompt must have user/assistant tokens beyond drop_prefix"
        );
        assert_eq!(req.drop_prefix.as_deref(), Some(QWEN_IMAGE_2_SYS_PREFIX));
        assert_eq!(req.drop_idx, 0);
        assert_eq!(req.expected_hidden_dim, Some(3584));
    }

    #[test]
    fn headlock_multi_ref_edit_frame_keeps_clean_unpadded_image1_without_white_slab_while_pure_outpaint_keeps_white_pad() {
        use cozy_plugin_spec::ResolvedStagedMedia;
        use strassen_model::diffusion::prepare_image_reference_rgba;

        let pkg = package();
        let meta = PrepareMeta::default();
        let headlock_frame = EditFrame::rect(-0.0954, 0.0, 1.5155, 0.9354);
        let pure_frame = headlock_frame.with_preserve_interior(true);
        let frame_json = json!({
            "x": headlock_frame.x,
            "y": headlock_frame.y,
            "w": headlock_frame.w,
            "h": headlock_frame.h,
        });
        let pure_frame_json = json!({
            "x": pure_frame.x,
            "y": pure_frame.y,
            "w": pure_frame.w,
            "h": pure_frame.h,
            "preserve_interior": true,
        });
        let make_staged = |entries: &[(&str, u32, u32)]| -> StagedInputs {
            let mut staged = StagedInputs::default();
            for (idx, &(id, w, h)) in entries.iter().enumerate() {
                let mut item = ResolvedStagedMedia::from_path(
                    id,
                    MediaKind::Image,
                    std::path::PathBuf::from(format!("/virtual/{id}.png")),
                );
                item.width = Some(w);
                item.height = Some(h);
                item.sha256 = Some(format!("{:064x}", idx + 1));
                staged.insert(item);
            }
            staged
        };

        // Solid green portrait source (`100x160`): any accidental `OutpaintFill::White` slab
        // will immediately show up as pure `[255, 255, 255]` pixels!
        let (sw, sh) = (100u32, 160u32);
        let green_rgba = [20u8, 200, 20, 255].repeat((sw * sh) as usize);

        // 1. Exact `headlock.27` 4-ref Character swap with outpaint `edit_frame`:
        //    ZERO white padding slabs, ZERO pixel paste, portrait aspect preserved on `<image1>`.
        let staged_4 = make_staged(&[
            ("hold", sw, sh),
            ("char_face", 1024, 1024),
            ("char_body", 1024, 1536),
            ("sophia", 1024, 1024),
        ]);
        let swap_prompt = "Edit <image1> to replace the seated woman with <image2> and <image3> and the standing woman with <image4> in a dark stone dungeon.";
        let hints_4 = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": swap_prompt,
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "edit"},
                            {"key": "Character face", "type": "image", "file": "char_face", "role": "reference"},
                            {"key": "Character body", "type": "image", "file": "char_body", "role": "reference"},
                            {"key": "sophia", "type": "image", "file": "sophia", "role": "reference"}
                        ]
                    },
                    "aspect_ratio": "1:1",
                    "edit_frame": &frame_json
                }),
                &meta,
                Some(&staged_4),
            )
            .unwrap();
        assert!(hints_4.features.get("edit_preserve").is_none());
        let layout_4 = hints_4.prepared_state::<Qwen2ResolvedLayout>().unwrap();
        let ref0 = &layout_4.references[0];
        assert!(
            ref0.prep_width < ref0.prep_height,
            "unpadded portrait overlap must preserve portrait aspect (got {}x{})",
            ref0.prep_width,
            ref0.prep_height
        );
        assert!(
            u64::from(ref0.prep_width) * u64::from(ref0.prep_height) <= 1_200_000,
            "4-ref <image1> must stay near upstream 1 MP cap to avoid 32-layer BF16 KV OOM (got {}x{})",
            ref0.prep_width,
            ref0.prep_height
        );
        let interior_4 = layout_4.has_edit_target
            && is_pure_outpaint(
                layout_4.edit_frame,
                &layout_4.effective_prompt,
                layout_4.references.len(),
            );
        assert!(!interior_4);
        let prep_4 = prepare_image_reference_rgba(
            &green_rgba,
            (sw, sh),
            0,
            &layout_4,
            Some(headlock_frame),
            ImageRefPrepPolicy {
                op_prefix: "qwen_image_2",
                vae_in_channels: 4,
                patch_px: QWEN2_VAE_SCALE_FACTOR,
                outpaint_fill: QWEN2_OUTPAINT_STRATEGY.fill_or(OutpaintFill::White),
                outpaint_blend: OutpaintBlendMode::None,
                allow_outpaint_padding: false,
                allow_pixel_preserve: false,
                stage_vlm_media: true,
            },
            |_| Ok((ref0.prep_width, ref0.prep_height)),
            |rgba, (w, h)| {
                let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                    rgba, w, h, ref0.prep_width, ref0.prep_height, RoundingMode::TiesToEven, "qwen_image_2",
                )?;
                Ok((r_rgba, Some(r_rgb), ref0.prep_width, ref0.prep_height))
            },
        )
        .unwrap();
        assert!(prep_4.outpaint_mask.is_none());
        assert!(prep_4.edit_source.is_none());
        assert!(
            prep_4.rgba.chunks_exact(4).all(|px| px[1] > 180 && px[0] < 40 && px[2] < 40),
            "4-ref swap must NEVER inject white padding slabs into <image1>"
        );
        assert!(
            prep_4.vlm_rgb.as_ref().unwrap().chunks_exact(3).all(|px| px[1] > 180 && px[0] < 40 && px[2] < 40),
            "4-ref swap must NEVER inject white padding slabs into VLM <image1>"
        );

        // 2. Workflow (1) Pure Outpainting (`preserve_interior: true`) keeps `OutpaintFill::White`
        //    + `PixelPaste` (`cl-1463` intact).
        let staged_1 = make_staged(&[("hold", sw, sh)]);
        let pure_prompt = "Extend <image1> seamlessly beyond the right border, continuing the green studio backdrop.";
        let hints_1 = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": pure_prompt,
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "edit"}
                        ]
                    },
                    "aspect_ratio": "1:1",
                    "edit_frame": &pure_frame_json
                }),
                &meta,
                Some(&staged_1),
            )
            .unwrap();
        assert_eq!(hints_1.features.get("edit_preserve"), Some(&json!(true)));
        let layout_1 = hints_1.prepared_state::<Qwen2ResolvedLayout>().unwrap();
        let ref0_1 = &layout_1.references[0];
        let mut small_layout_1 = (*layout_1).clone();
        small_layout_1.width = 128;
        small_layout_1.height = 128;
        let prep_1 = prepare_image_reference_rgba(
            &green_rgba,
            (sw, sh),
            0,
            &small_layout_1,
            Some(pure_frame),
            ImageRefPrepPolicy {
                op_prefix: "qwen_image_2",
                vae_in_channels: 4,
                patch_px: QWEN2_VAE_SCALE_FACTOR,
                outpaint_fill: QWEN2_OUTPAINT_STRATEGY.fill_or(OutpaintFill::White),
                outpaint_blend: QWEN2_OUTPAINT_BLEND,
                allow_outpaint_padding: true,
                allow_pixel_preserve: true,
                stage_vlm_media: true,
            },
            |_| Ok((128, 128)),
            |rgba, (w, h)| {
                let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                    rgba, w, h, ref0_1.prep_width, ref0_1.prep_height, RoundingMode::TiesToEven, "qwen_image_2",
                )?;
                Ok((r_rgba, Some(r_rgb), ref0_1.prep_width, ref0_1.prep_height))
            },
        )
        .unwrap();
        assert!(prep_1.outpaint_mask.is_some());
        assert!(prep_1.edit_source.is_some());
        // Rightmost column in outpaint margin is solid white (`[255, 255, 255, 255]`).
        let right_px = &prep_1.rgba[(64 * 128 + 127) * 4..(64 * 128 + 127) * 4 + 4];
        assert_eq!(right_px, &[255, 255, 255, 255]);

        // 3. Direct single-ref `role: "reference"` + `edit_frame.preserve_interior: true`
        //    (without `role: "edit"`) also honors Workflow (1) Pure Outpainting consistently.
        let hints_ref = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": pure_prompt,
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "reference"}
                        ]
                    },
                    "aspect_ratio": "1:1",
                    "edit_frame": &pure_frame_json
                }),
                &meta,
                Some(&staged_1),
            )
            .unwrap();
        assert_eq!(hints_ref.features.get("edit_preserve"), Some(&json!(true)));

        // 4. Blank-prompt single-image outpaint (both empty `""` and Canvas bare `"<image1>"`)
        //    auto-enables pure outpainting, stamps `preserve_interior: true` onto the resolved
        //    layout, and supplies a continuation prompt so `OutpaintFill::White` never leaves
        //    white margins blank.
        for blank_text in ["", "<image1>"] {
            let hints_blank = pkg
                .prepare_invocation(
                    "image",
                    json!({
                        "prompt": {
                            "text": blank_text,
                            "references": [
                                {"key": "hold", "type": "image", "file": "hold", "role": "edit"}
                            ]
                        },
                        "aspect_ratio": "1:1",
                        "edit_frame": &frame_json
                    }),
                    &meta,
                    Some(&staged_1),
                )
                .unwrap();
            assert_eq!(hints_blank.features.get("edit_preserve"), Some(&json!(true)));
            let layout_blank = hints_blank.prepared_state::<Qwen2ResolvedLayout>().unwrap();
            assert!(layout_blank.edit_frame.is_some_and(|ef| ef.preserve_interior));
            assert!(!is_blank_edit_prompt(&layout_blank.effective_prompt));
            assert!(is_pure_outpaint(
                layout_blank.edit_frame,
                &layout_blank.effective_prompt,
                layout_blank.references.len()
            ));
        }

        // 5. Multi-ref pure crop (portrait 1000x1600 cropped to landscape 5:4 box) sizes `<image1>`
        //    from the cropped overlap aspect ratio (landscape, <=1.2 MP) so no white letterbox
        //    bars are injected.
        let crop_frame_json = json!({"x": 0.0, "y": 0.25, "w": 1.0, "h": 0.5});
        let staged_crop = make_staged(&[
            ("hold", 1000, 1600),
            ("char_face", 1024, 1024),
        ]);
        let hints_crop = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": "Replace the subject in <image1> with <image2> in a rainy alley.",
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "edit"},
                            {"key": "char_face", "type": "image", "file": "char_face", "role": "reference"}
                        ]
                    },
                    "edit_frame": &crop_frame_json
                }),
                &meta,
                Some(&staged_crop),
            )
            .unwrap();
        let layout_crop = hints_crop.prepared_state::<Qwen2ResolvedLayout>().unwrap();
        let ref0_crop = &layout_crop.references[0];
        assert!(
            ref0_crop.prep_width > ref0_crop.prep_height,
            "multi-ref landscape crop of portrait source must produce landscape <image1> (got {}x{})",
            ref0_crop.prep_width,
            ref0_crop.prep_height
        );
        assert!(
            u64::from(ref0_crop.prep_width) * u64::from(ref0_crop.prep_height) <= 1_200_000,
            "multi-ref pure crop <image1> must stay near 1 MP cap (got {}x{})",
            ref0_crop.prep_width,
            ref0_crop.prep_height
        );
    }
}
