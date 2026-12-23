//! Pure typed `#[entrypoint]` + `req.sample` implementation of Qwen-Image 2.1 (`_/qwen-image-2`):
//! ZERO raw request JSON, ZERO double-parsing, ZERO `resolved_slot_configs` round-trip, ZERO
//! `ModelPlugin`/`ModelSession`, and ONE immutable resolved layout shared by admission & execution
//! (`Owner decision 2026-12-22`, `cr-455`, `GEMINI-NEXT-11` §6).

#![forbid(unsafe_code)]

use std::sync::Arc;

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateTurboInput, ImageInput, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput,
};
use strassen::Error;
use strassen::prelude::*;
use strassen_components::media::SourceImage;
use strassen_components::vae::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, postprocess_decoded_nchw_f32,
    qwen_image_vae_decode_packed_on_request, qwen_image_vae_encode_packed_on_request,
};
use qwen_lm::qwen3_vl;
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, OutpaintStrategy, aspect_ratio_mismatches,
};
use strassen_media::resize::RoundingMode;
use strassen_model::diffusion::{
    STAGE_DECODING, STAGE_DENOISING, bytes_to_vae_bf16_nchw, compute_aspect_snapped_size,
    concat_optional_tensors, enter_text_encode_stage, finish_rgba8_webp_output, import_rope_pair,
    reference_conditioned_torch_cpu_noise, resize_rgba8_and_white_rgb8, validate_text_hidden_seq,
};
use strassen_model::geometry::validate_megapixels;
use strassen_model::media::{
    renumber_promoted_angle_ref_labels, shift_angle_ref_labels, take_edit_references,
};
use strassen_model::prepare::positive_steps;
use strassen_model::{
    BoundaryOverrides, BoundaryWirePolicy, EntrypointPrepareHints, ImageCanvasSpec,
    ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitPrepareSummary, ImageDitRequestInput,
    ImageDitResolvedLayout, ImageDitVaeKind, ModelError, PddPlan, ResolvedImageRef,
    TextEncodeRefMedia, TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx,
    active_primary_edit_frame, image_dit_package, plan_image_dit_geometry,
    prepare_conditioned_edit_frame_rgba_with_fill, preserve_outpaint_rgba8, resolve_prepared_or,
};

use crate::model::{forward_prefix, forward_step};
use crate::pdd::QWEN2_PDD_SLOT;
use crate::{
    QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QwenImage2Config,
    QwenImage2SchedulerConfig, build_joint_layout, build_qwen2_schedule, qwen2_model_timestep,
    timestep_sinusoidal_bf16,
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

/// Canonical Qwen-Image 2.1 tap selection: pre-final-norm (`l_out-35` on 36-layer 8B/4B).
pub fn qwen_image_2_taps(num_layers: u32) -> Taps {
    if num_layers == 0 {
        Taps::pre_final_norm()
    } else {
        Taps::single(Tap::BlockOut(num_layers - 1))
    }
}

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

/// Build an on-device raw Qwen-Image 2.1 [`TextEncode`] specification from a pre-formatted
/// [`format_qwen_image_2_prompt`] string, preserving exact system-prefix drop, assistant suffix,
/// ordered `<imageN><__media__>` framing, `image_pad_mask`, and `Tap::PreFinalNorm`.
pub fn qwen_image_2_raw_encode<'a>(
    formatted_prompt: &'a str,
    media: &'a [Media],
    drop_prefix: u32,
    num_layers: u32,
) -> TextEncode<'a> {
    TextEncode::raw(&qwen3_vl::MODEL, formatted_prompt)
        .with_media(media)
        .with_taps(qwen_image_2_taps(num_layers))
        .with_special(false, true)
        .with_drop_prefix(drop_prefix)
        .with_overflow(if media.is_empty() {
            Overflow::Truncate
        } else {
            Overflow::Fail
        })
}

/// Build a canonical Qwen-Image 2.1 [`TextEncode`] specification preserving ordered multi-reference
/// media, system-prefix drop, and pre-final-norm tap.
pub fn qwen_image_2_encode<'a>(
    prompt: &'a str,
    media: &'a [Media],
    system_prompt: Option<&'a str>,
    drop_prefix: u32,
    num_layers: u32,
) -> TextEncode<'a> {
    let mut enc = TextEncode::chat(&qwen3_vl::MODEL, prompt)
        .with_media(media)
        .with_taps(qwen_image_2_taps(num_layers))
        .with_special(false, true)
        .with_drop_prefix(drop_prefix);
    if let Some(sys) = system_prompt {
        enc = enc.with_system(sys, true);
    }
    enc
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

pub fn resolve_qwen_image_2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    QWEN2_CANVAS
        .resolve_aspect_size("Qwen-Image 2.1", aspect_w, aspect_h, target_megapixels)
        .map_err(|e| e.to_string())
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
    let mut req = TextEncodeRequest::new(prompt, 0)
        .with_pre_final_norm(true)
        .with_concat_layers(true)
        .with_hf_hidden_state_index(false)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode("qwen_image_2")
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

/// Immutable resolved reference entry & request layout shared by admission and execution.
pub type Qwen2ResolvedRef = ResolvedImageRef;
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

async fn run_qwen2_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &Qwen2ResolvedLayout,
) -> Result<Image> {
    let t_req0 = std::time::Instant::now();
    let cfg: QwenImage2Config = req.config(DIT_SLOT)?;
    let vae_cfg: QwenImage21VaeConfig = req.config(VAE_SLOT)?;
    let pdd_plan: Option<PddPlan> = req.config(QWEN2_PDD_SLOT).ok();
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

    let edit_frame = layout.edit_frame_parsed("qwen_image_2::edit_frame")?;
    let (eff_w, eff_h) = (layout.width, layout.height);

    // 1. Preprocess staged references for VLM + 4-channel RGBA QwenImage21VAE + edit preservation.
    let mut media_handles: Vec<Media> = Vec::with_capacity(layout.references.len());
    let mut ref_tensors: Vec<HostTensor> = Vec::with_capacity(layout.references.len());
    let mut ref_grids: Vec<(u32, u32)> = Vec::with_capacity(layout.references.len());
    let mut ref_digests: Vec<String> = Vec::with_capacity(layout.references.len());
    let mut raw_edit_source: Option<SourceImage> = None;
    let mut outpaint_mask: Option<Vec<u8>> = None;

    for (idx, r) in layout.references.iter().enumerate() {
        let img_handle = req.staged_image(&r.artifact_id)?;
        let host_img = req.open_image(&img_handle).await?;
        let (w, h, rgba, tw, th) =
            (host_img.width(), host_img.height(), host_img.to_rgba8()?, r.prep_width, r.prep_height);
        ref_digests.push(r.digest.clone());

        let (vlm_rgb, vae_rgba) = if let Some(ef) = active_primary_edit_frame(
            idx, layout.upscale, layout.has_edit_target, edit_frame, (w, h), (eff_w, eff_h),
        ) {
            let fill = match QWEN2_OUTPAINT_STRATEGY {
                OutpaintStrategy::PaddedCanvas { fill } => fill,
                _ => OutpaintFill::White,
            };
            let framed = prepare_conditioned_edit_frame_rgba_with_fill(
                &rgba, (w, h), (eff_w, eff_h), (tw, th), &ef,
                layout.has_edit_target && QWEN2_OUTPAINT_BLEND == OutpaintBlendMode::PixelPaste,
                fill, "qwen_image_2",
            )?;
            outpaint_mask = framed.outpaint_mask;
            if framed.edit_source.is_some() {
                raw_edit_source = framed.edit_source;
            }
            (framed.vlm_rgb, framed.vae_rgba)
        } else {
            let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                &rgba, w, h, tw, th, RoundingMode::TiesToEven, "qwen_image_2",
            )?;
            (r_rgb, r_rgba)
        };
        let vlm_img = req.stage_host_image(HostImage::from_rgb8(tw, th, vlm_rgb)?)?;
        media_handles.push(Media::Image(vlm_img));
        ref_tensors.push(bytes_to_vae_bf16_nchw(&vae_rgba, 4, vae_cfg.in_channels, tw, th, "qwen_image_2::vae_ref")?);
        ref_grids.push((th / vae_scale, tw / vae_scale));
    }

    // 2. Encode prompt (+ ordered reference images) via Qwen3-VL directly on-device (`P3`).
    let has_native_te = enter_text_encode_stage(req, TE_SLOT);
    let t_te0 = std::time::Instant::now();
    let encoded = if has_native_te {
        let drop_prefix = req
            .tokenize(TE_SLOT, QWEN_IMAGE_2_SYS_PREFIX, &TokenizeOpts {
                add_special_tokens: false, parse_special: true, max_tokens: None, pad_to: None,
            })?
            .len() as u32;
        let formatted = format_qwen_image_2_prompt(&layout.effective_prompt, media_handles.len());
        req.reusable()
            .encode_text(TE_SLOT, &qwen_image_2_raw_encode(&formatted, &media_handles, drop_prefix, 0))
            .await?
    } else {
        req.reusable()
            .encode_text(TE_SLOT, &qwen_image_2_encode(&layout.effective_prompt, &media_handles, None, 0, 0))
            .await?
    };
    let te_ms = t_te0.elapsed().as_secs_f64() * 1000.0;
    req.tap("text.hidden", &encoded.hidden)?;

    let text_seq_len = validate_text_hidden_seq(
        &encoded.hidden, cfg.context_in_dim as usize, None, "qwen_image_2::encode_text",
    )?;
    let has_padded_tokens = encoded.meta.kinds.iter().any(|&k| k == TokenKind::Pad);

    // 3. Encode optional reference images on device via unified Qwen-Image VAE.
    let mut enc_refs = Vec::with_capacity(ref_tensors.len());
    for ht in &ref_tensors {
        enc_refs.push(qwen_image_vae_encode_packed_on_request(req, VAE_SLOT, ht, &vae_cfg).await?);
    }
    let ref_latents = concat_optional_tensors(req, enc_refs, 1).await?;

    // 4. Derive 3-axis interleaved M-RoPE (`NdRope`) + block-causal prefix KV cache.
    let joint = build_joint_layout(
        text_seq_len, (eff_h / vae_scale, eff_w / vae_scale), &ref_grids,
        encoded.meta.image_pad_mask.as_deref(), has_padded_tokens, cfg.axes_dims_rope,
    )
    .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::build_joint_layout".into(), detail: e.to_string() })?;
    let (cos_prefix, sin_prefix) = import_rope_pair(req, &joint.rope.slice_tokens(0, joint.prefix_len)?, DType::F32).await?;
    let (cos_target, sin_target) = import_rope_pair(req, &joint.rope.slice_tokens(joint.prefix_len, joint.target_len)?, DType::F32).await?;

    let t_dim = cfg.timestep_embed_dim as usize;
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
            &((&encoded.hidden, &ref_latents), (&t_zero_sin, &cos_prefix, &sin_prefix)),
            |ops, ((p, refs), (t0, cp, sp))| {
                forward_prefix(ops, p, refs, t0, cp, sp, prefix_runs, prefix_segments, &cfg)
            },
        )
        .await?;
    let prefix_ms = t_prefix0.elapsed().as_secs_f64() * 1000.0;

    // 5. Sampler + precomputed `t_sin` tensor table + Diffusers-parity initial noise.
    let sigmas_f64 = match pdd_plan.as_ref() {
        Some(plan) => plan.sigmas.clone(),
        None => build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), layout.steps.max(1), joint.target_len),
    };
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::sigmas(sigmas_f64.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
        PredictionKind::Velocity,
    )?;
    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
    let actual_steps = steps_vec.len().max(1);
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

    let noise_spec = qwen2_latent_noise_spec(
        layout.seed, joint.target_len, cfg.packed_in_channels() as usize, &ref_digests,
    );
    let init_f32 = req.noise(&noise_spec)?;
    req.tap("init.noise", &init_f32)?;

    // 6. On-device FP32 denoising strictly through canonical `req.sample(...)`.
    let t_denoise0 = std::time::Instant::now();
    req.stage(STAGE_DENOISING);
    let attention = req.dense_attention();
    let pdd_steps = pdd_plan.as_ref().map(|p| p.steps);
    let cond = (&cos_target, &sin_target, &prefix_kv);
    let final_latent = req
        .sample(init_f32, &sampler, &cond, |ops, x_f32, st, (ct, st_r, pkv)| {
            let pdd_step = pdd_steps.map(|n| st.index().min(n.saturating_sub(1)));
            forward_step(ops, x_f32, st.tensor("t_sin")?, ct, st_r, &pkv, &cfg, pdd_step, &attention)
        })
        .await?;
    let denoise_ms = t_denoise0.elapsed().as_secs_f64() * 1000.0;
    req.tap("latent.final", &final_latent)?;

    // 7. Unified Qwen-Image VAE decode + optional masked edit preservation + WebP encode.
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
    let rgba = if layout.has_edit_target && !layout.upscale {
        preserve_outpaint_rgba8(
            decoded.into_rgba8(), out_w, out_h, outpaint_mask.as_deref(),
            raw_edit_source.as_ref(), "qwen_image_2::edit_preserve",
        )?
    } else {
        decoded.into_rgba8()
    };

    tracing::info!(
        native_te = has_native_te, turbo = layout.turbo, steps = actual_steps,
        refs = layout.references.len(), te_ms = format_args!("{te_ms:.1}"),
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

fn ef_rect(ef: &Option<cozy_model_catalog::shared::EditFrame>) -> Option<[f64; 4]> {
    ef.as_ref().map(|e| [e.x, e.y, e.w, e.h])
}

fn qwen2_from_generate(i: &GenerateInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, false, ef_rect(&i.edit_frame))
}
fn qwen2_from_turbo(i: &GenerateTurboInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, true, ef_rect(&i.edit_frame))
}
fn qwen2_from_image(i: &ImageInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, i.turbo, ef_rect(&i.edit_frame))
}
fn qwen2_from_upscale(i: &UpscaleInput) -> ImageDitRequestInput {
    ImageDitRequestInput {
        prompt: i.prompt.clone(), megapixels: Some(i.megapixels), seed: i.seed,
        turbo: true, upscale: true, init_image: Some(i.image.clone()), ..Default::default()
    }
}

fn resolve_ref_dims(
    upscale: bool, has_edit_target: bool, edit_frame: Option<EditFrame>, idx: usize,
    src_w: u32, src_h: u32, canvas_w: u32, canvas_h: u32,
) -> strassen_model::Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(ModelError::InvalidInput(format!("Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}")));
    }
    if idx == 0 && (upscale || has_edit_target || edit_frame.is_some()) {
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
    let effective_prompt = if upscale_source_prepended && references.len() > 1 {
        shift_angle_ref_labels(&renumbered, references.len() - 1)
    } else {
        renumbered
    };

    let planned = plan_image_dit_geometry(
        ImageDitGeometryPolicy {
            model_name: "Qwen-Image 2.1", ref_id_prefix: "qwen2_ref", init_id_prefix: "qwen2_init",
            canvas: QWEN2_CANVAS, block_inheritance: false,
            inherits_target: f.upscale || has_edit_target, has_edit_target,
            fallback_ref_dims: Some((1024, 1024)),
        },
        &f, &references, (overrides.width, overrides.height), is_staged,
        |idx, sw, sh, ew, eh, ef| resolve_ref_dims(f.upscale, has_edit_target, ef, idx, sw, sh, ew, eh),
    )?;

    let edit_preserve = has_edit_target && planned.edit_frame.is_some_and(|ef| ef.has_outpaint());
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
    let mut hints = EntrypointPrepareHints::from_image_dit_summary(ctx, summary, layout);
    if turbo { hints.lora_activations.insert("turbo_lora".into(), 1.0); }
    if upscale { hints.lora_activations.insert("restore_lora".into(), 1.0); }
    Ok(hints)
}

/// Declarative typed [`TypedEntrypointPackage`] registering Qwen-Image 2.1's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &QWEN_IMAGE_2_SPEC,
        BoundaryWirePolicy::image_dit(),
        ImageDitVaeKind::QwenImage,
        QwenImage2Config::from_component,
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
        HostAuthorSession, InvokeMeta, LocalRunHarness, PrepareMeta, RunCtx,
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

    fn eval_proj(host: &mut HostAuthorSession, ctx: &mut RunCtx<'_>) -> Vec<f32> {
        host.run_request(ctx, 1, |req| {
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
        let mut ctx = harness.ctx().unwrap();
        let draw = |host: &mut HostAuthorSession, ctx: &mut RunCtx<'_>, digests: &[String]| {
            let spec = qwen2_latent_noise_spec(42, 8, 4, digests);
            host.run_request(ctx, 1, move |req| {
                Box::pin(async move {
                    let t = req.noise(&spec)?;
                    req.readback(&t).await
                })
            })
            .unwrap()
            .to_f32()
            .unwrap()
        };
        let n_t2i = draw(&mut host, &mut ctx, &[]);
        let n_a1 = draw(&mut host, &mut ctx, &ref_a);
        let n_a2 = draw(&mut host, &mut ctx, &ref_a);
        let n_b = draw(&mut host, &mut ctx, &ref_b);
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
            let mut ctx = harness.ctx().unwrap().with_loras(Arc::clone(loras));
            eval_proj(host, &mut ctx)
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
        assert!(store.resolve(QWEN2_PDD_SLOT, "pdd_head.0.weight").is_err());
        let bad_first_lora = make_proj_lora("pdd_bad_first", 8, 8, 5.0);
        let bad_first_heads = make_heads(9.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &bad_first_lora,
                Some((QWEN2_PDD_SLOT, "pdd_head", Some(&bad_first_heads))),
                Some((QWEN2_PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev0);
        assert_eq!(store.slot_revisions(), slot_revs0);
        assert!(store.resolve(QWEN2_PDD_SLOT, "pdd_head.0.weight").is_err());
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &empty),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let lora_a = make_proj_lora("pdd_a", 4, 4, 1.0);
        let heads_a = make_heads(2.0);
        host.sync_loras_with_dim0_slices(
            &lora_a,
            Some((QWEN2_PDD_SLOT, "pdd_head", Some(&heads_a))),
            Some((QWEN2_PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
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
                Some((QWEN2_PDD_SLOT, "pdd_head", Some(&heads_b))),
                Some((QWEN2_PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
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
            .load_weight_bytes(QWEN2_PDD_SLOT, "pdd_head.0.weight")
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
                Some((QWEN2_PDD_SLOT, "pdd_head", Some(&bad_heads))),
                Some((QWEN2_PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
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
            Some((QWEN2_PDD_SLOT, "pdd_head", None)),
            Some((QWEN2_PDD_SLOT, None)),
        )
        .unwrap();
        assert!(store.resolve(QWEN2_PDD_SLOT, "pdd_head.0.weight").is_err());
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

        let mut ctx = harness.ctx().unwrap().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(cap),
            ..Default::default()
        });

        let out = host
            .run_request(&mut ctx, 3, |req| {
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
        let mut ctx = harness.ctx().unwrap();
        let err = host
            .run_entrypoint(
                &mut ctx,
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
}
