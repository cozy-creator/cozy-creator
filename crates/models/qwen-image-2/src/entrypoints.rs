//! Pure `#[entrypoint]` + `req.sample` implementation of Qwen-Image 2.1 (`_/qwen-image-2`)
//! with ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO handwritten denoise loop, and ONE immutable
//! resolved staged-media layout shared by both admission and execution (`Owner decision 2026-12-22`,
//! `#5418`, `#5423`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, PromptInput, StagedInputs, StagedMedia,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen::{DenoiseGeometry, Error};
use strassen_components::media::SourceImage;
use strassen_components::vae::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, postprocess_decoded_nchw_f32,
    qwen_image_vae_decode_packed_on_request, qwen_image_vae_encode_packed_on_request,
};
use strassen_llm::qwen3_vl::{
    QWEN_IMAGE_2_SYS_PREFIX, format_qwen_image_2_prompt, qwen_image_2_encode,
    qwen_image_2_raw_encode,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, preserve_unchanged_rgba8_masked};
use strassen_media::fit::SizeRule;
use strassen_media::image::composite_rgba8_over_white;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    STAGE_DECODING, STAGE_DENOISING, STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER,
    compute_aspect_snapped_size, reference_conditioned_noise_stream,
    rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
};
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPackage, EntrypointPrepareHints, EntrypointSlotMount,
    PrepareMeta, SlotMountKind, StagedMediaRegistration, WarmSessionKeySpec,
};
use strassen_model::media::{
    probe_staged_image_dims, renumber_promoted_angle_ref_labels, shift_angle_ref_labels,
    staged_image_path, take_edit_references,
};
use strassen_model::prepare::{normalize_request_for_spec, positive_steps, take_wire_field};
use strassen_model::{BoundReferenceRecord, ModelError, PddPlan, TextEncodeRefMedia, TextEncodeRequest, WeightSlots};

use crate::model::{forward_prefix, forward_step};
use crate::pdd::QWEN2_PDD_SLOT;
use crate::{
    QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QwenImage2Config,
    QwenImage2SchedulerConfig, build_joint_layout, build_qwen2_schedule, qwen2_model_timestep,
    timestep_sinusoidal_bf16,
};

pub const QWEN2_MAX_REFERENCES: usize = 10;
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;
pub const QWEN2_TRANSPARENT_PROMPT_PREFIX: &str = "This is an RGBA image with transparency. ";
pub const QWEN2_TRANSPARENT_PROMPT_SUFFIX: &str =
    " The image has alpha channel and the background is transparent.";

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";
const LAYOUT_CONFIG_SLOT: &str = "qwen2_layout";

const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;
const QWEN2_I2I_NOISE_DOMAIN: &str = "qwen-image-2.i2i-noise-stream/1:";
const QWEN2_INT8_ATTN_MIN_TOKENS: usize = 2048;

// ============================================================================
// Public Domain Helpers
// ============================================================================

pub fn default_steps(turbo: bool) -> usize {
    if turbo {
        QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1)
    } else {
        QWEN2_DEFAULT_STEPS
    }
}

pub fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    (prompt.len().div_ceil(3).saturating_add(64) as u32).clamp(256, 8192)
}

pub fn resolve_qwen_image_2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Qwen-Image 2.1 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Qwen-Image 2.1 `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let area = (target_megapixels * (1u64 << 20) as f64).clamp(64.0 * 64.0, QWEN2_MAX_PIXELS as f64)
        as u64;
    let (mut w, mut h) = compute_aspect_snapped_size(
        aspect_w,
        aspect_h,
        QWEN2_SIZE_MULTIPLE,
        64,
        8192,
        Some(area),
        None,
    )
    .map_err(|e| e.to_string())?;
    while u64::from(w) * u64::from(h) > QWEN2_MAX_PIXELS {
        if w >= h && w > 64 {
            w -= QWEN2_SIZE_MULTIPLE;
        } else if h > 64 {
            h -= QWEN2_SIZE_MULTIPLE;
        } else {
            break;
        }
    }
    Ok((w, h))
}

pub fn calculate_qwen2_reference_dimensions(
    width: u32,
    height: u32,
) -> strassen::Result<(u32, u32)> {
    compute_aspect_snapped_size(
        width,
        height,
        QWEN2_REFERENCE_ALIGN,
        QWEN2_REFERENCE_ALIGN,
        8192,
        Some(QWEN2_REFERENCE_TARGET_AREA as u64),
        None,
    )
    .map_err(|e| Error::Config(e.to_string()))
}

pub fn wrap_qwen_image_2_transparent_prompt(prompt: &str, transparent: bool) -> String {
    if !transparent {
        return prompt.to_owned();
    }
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return format!(
            "{}{}",
            QWEN2_TRANSPARENT_PROMPT_PREFIX.trim_end(),
            QWEN2_TRANSPARENT_PROMPT_SUFFIX
        );
    }
    let has_prefix = trimmed.starts_with(QWEN2_TRANSPARENT_PROMPT_PREFIX);
    let has_suffix = trimmed.ends_with(QWEN2_TRANSPARENT_PROMPT_SUFFIX.trim_start());
    if has_prefix && has_suffix {
        return trimmed.to_owned();
    }
    let body = if has_prefix {
        trimmed.to_owned()
    } else {
        format!("{QWEN2_TRANSPARENT_PROMPT_PREFIX}{trimmed}")
    };
    if has_suffix {
        body
    } else if body.ends_with(['.', '!', '?']) {
        format!("{body}{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    } else {
        format!("{body}.{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    }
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
///   [`reference_conditioned_noise_stream`], preventing rectified-flow same-noise self-resonance.
pub fn qwen2_latent_noise_spec(
    seed: u64,
    target_len: usize,
    channels: usize,
    ref_digests: &[String],
) -> NoiseSpec {
    let stream = reference_conditioned_noise_stream(QWEN2_I2I_NOISE_DOMAIN, ref_digests);
    NoiseSpec::new(
        Rng::TorchCpu,
        NoiseKey::new(seed, stream, 0),
        [1, target_len, channels],
        DType::F32,
    )
    .with_draw_order([0, 2, 1])
}

// ============================================================================
// Immutable Resolved Request Layout Shared by Admission & Execution
// ============================================================================

/// Immutable resolved reference entry computed ONCE after staging and reused by BOTH admission
/// geometry estimation and `#[entrypoint]` execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen2ResolvedRef {
    pub artifact_id: String,
    pub digest: String,
    pub is_edit: bool,
    pub src_width: u32,
    pub src_height: u32,
    pub prep_width: u32,
    pub prep_height: u32,
}

/// Immutable resolved request geometry computed ONCE after staging and injected into
/// `req.config::<Qwen2ResolvedLayout>("qwen2_layout")` so admission and execution NEVER drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen2ResolvedLayout {
    pub effective_prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub seed: u64,
    pub turbo: bool,
    pub upscale: bool,
    pub has_edit_target: bool,
    pub edit_frame: Option<[f64; 4]>,
    pub transparent: bool,
    pub references: Vec<Qwen2ResolvedRef>,
    pub total_ref_tokens: u32,
}

impl Qwen2ResolvedLayout {
    fn edit_frame_parsed(&self) -> Result<Option<EditFrame>> {
        match self.edit_frame {
            Some([x, y, w, h]) => {
                let frame = EditFrame { x, y, w, h };
                frame.validate().map_err(|e| AuthorError::InvalidOp {
                    op: "qwen_image_2::edit_frame".into(),
                    detail: e,
                })?;
                Ok(Some(frame))
            }
            None => Ok(None),
        }
    }
}

// ============================================================================
// Pure `#[entrypoint]` Functions (`generate`, `generate_turbo`, `image`, `upscale`)
// ============================================================================

#[entrypoint(package = "_/qwen-image-2")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> Result<Image> {
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = input.into_fields();
    let layout = resolve_or_fallback_layout(
        req,
        "generate",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: Some(megapixels),
            width: None,
            height: None,
            seed,
            steps: None,
            turbo: false,
            upscale: false,
            upscale_image: None,
            edit_frame,
            transparent,
        },
    )?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn generate_turbo(req: &mut Request<'_>, input: GenerateTurboInput) -> Result<Image> {
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = input.into_fields();
    let layout = resolve_or_fallback_layout(
        req,
        "generate_turbo",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: Some(megapixels),
            width: None,
            height: None,
            seed,
            steps: None,
            turbo: true,
            upscale: false,
            upscale_image: None,
            edit_frame,
            transparent,
        },
    )?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let ImageInputFields {
        prompt,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        transparent,
    } = input.into_fields();
    let layout = resolve_or_fallback_layout(
        req,
        "image",
        CommonQwen2Fields {
            prompt,
            aspect_ratio,
            megapixels: Some(megapixels),
            width: None,
            height: None,
            seed,
            steps: None,
            turbo,
            upscale: false,
            upscale_image: None,
            edit_frame,
            transparent,
        },
    )?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> Result<Image> {
    let UpscaleInputFields {
        image,
        prompt,
        megapixels,
        seed,
    } = input.into_fields();
    let layout = resolve_or_fallback_layout(
        req,
        "upscale",
        CommonQwen2Fields {
            prompt,
            aspect_ratio: None,
            megapixels: Some(megapixels),
            width: None,
            height: None,
            seed,
            steps: None,
            turbo: true,
            upscale: true,
            upscale_image: Some(image),
            edit_frame: None,
            transparent: false,
        },
    )?;
    run_qwen2_entrypoint(req, &layout).await
}

fn resolve_or_fallback_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fields: CommonQwen2Fields,
) -> Result<Qwen2ResolvedLayout> {
    if let Ok(resolved) = req.config::<Qwen2ResolvedLayout>(LAYOUT_CONFIG_SLOT) {
        return Ok(resolved);
    }
    let built = build_resolved_layout(entrypoint, fields, None).map_err(|e| {
        AuthorError::InvalidOp {
            op: format!("qwen_image_2::{entrypoint}"),
            detail: e.to_string(),
        }
    })?;
    Ok(built.layout)
}

fn resize_rgba8_and_rgb8(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let rgb_over_white = composite_rgba8_over_white(rgba);
    if src_w == dst_w && src_h == dst_h {
        return Ok((rgba.to_vec(), rgb_over_white));
    }
    let r_rgba = resize_cover_crop_rgba8(
        rgba,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen_image_2::resize_rgba".into(),
        detail: format!("Qwen-Image 2.1 RGBA resize failed: {e}"),
    })?;
    let r_rgb = resize_cover_crop_rgb8(
        &rgb_over_white,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen_image_2::resize_rgb".into(),
        detail: format!("Qwen-Image 2.1 VLM RGB resize failed: {e}"),
    })?;
    Ok((r_rgba, r_rgb))
}

fn rgba8_to_vae_host_tensor(
    rgba: &[u8],
    w: u32,
    h: u32,
    dst_channels: usize,
) -> Result<HostTensor> {
    let bytes = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(rgba, 4, dst_channels, w, h)
        .map_err(|e| AuthorError::InvalidOp {
            op: "qwen_image_2::rgba_to_vae_host_tensor".into(),
            detail: e.to_string(),
        })?;
    HostTensor::from_raw(
        TensorDesc::new(
            vec![1, dst_channels, h as usize, w as usize],
            DType::Bf16,
            Layout::Nchw,
        ),
        bytes,
    )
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
            detail:
                "Qwen-Image 2.1 `turbo: true` requires a bound Fun-Acc PDD adapter (`turbo_lora`)"
                    .into(),
        });
    }

    let vae_scale = vae_cfg.spatial_scale_factor();
    let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));
    if !layout.width.is_multiple_of(align) || !layout.height.is_multiple_of(align) {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::canvas".into(),
            detail: format!(
                "Qwen-Image 2.1 dimensions ({}x{}) must be multiples of {align}",
                layout.width, layout.height
            ),
        });
    }

    let edit_frame = layout.edit_frame_parsed()?;
    let (eff_w, eff_h) = (layout.width, layout.height);

    // 1. Preprocess staged reference images into:
    //    - resized raw RGB8 handles in ArtifactStore (for Qwen3-VL VLM with deterministic content
    //      digest enabling `.reusable()` TE cache hits and automatic RAII cleanup via host guard),
    //    - 4-channel RGBA BF16 NCHW HostTensors for QwenImage21VAE,
    //    - optional `outpaint_mask` + `raw_edit_source` for masked edit preservation.
    let mut media_handles: Vec<Media> = Vec::with_capacity(layout.references.len());
    let mut ref_tensors: Vec<HostTensor> = Vec::with_capacity(layout.references.len());
    let mut ref_grids: Vec<(u32, u32)> = Vec::with_capacity(layout.references.len());
    let mut ref_digests: Vec<String> = Vec::with_capacity(layout.references.len());
    let mut raw_edit_source: Option<SourceImage> = None;
    let mut outpaint_mask: Option<Vec<u8>> = None;

    for (idx, r) in layout.references.iter().enumerate() {
        let img_handle = req.staged_image(&r.artifact_id)?;
        let host_img = req.open_image(&img_handle).await?;
        let (w, h) = (host_img.width(), host_img.height());
        let rgba = host_img.to_rgba8()?;
        let (tw, th) = (r.prep_width, r.prep_height);
        ref_digests.push(r.digest.clone());

        let is_primary_edit =
            idx == 0 && !layout.upscale && (layout.has_edit_target || edit_frame.is_some());
        if is_primary_edit
            && let Some(ef) = edit_frame
            && (!ef.is_identity() || aspect_ratio_mismatches(w, h, eff_w, eff_h))
        {
            let rgb_white = composite_rgba8_over_white(&rgba);
            let full_rgb = prepare_edit_frame(&rgb_white, w, h, &ef, eff_w, eff_h).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "qwen_image_2::edit_frame".into(),
                    detail: e,
                }
            })?;
            outpaint_mask = full_rgb.mask_gray;
            let full_rgba =
                prepare_edit_frame_rgba8(&rgba, w, h, &ef, eff_w, eff_h).map_err(|e| {
                    AuthorError::InvalidOp {
                        op: "qwen_image_2::edit_frame".into(),
                        detail: e,
                    }
                })?;
            if layout.has_edit_target
                && outpaint_paste_allowed(outpaint_mask.as_deref(), &ef, w, h, eff_w, eff_h)
            {
                raw_edit_source = Some(
                    SourceImage::rgba8(eff_w as usize, eff_h as usize, full_rgba.clone()).map_err(
                        |e| AuthorError::InvalidOp {
                            op: "qwen_image_2::edit_source".into(),
                            detail: e.to_string(),
                        },
                    )?,
                );
            }
            let (vlm_rgb, vae_rgba) = if (tw, th) == (eff_w, eff_h) {
                (full_rgb.rgb, full_rgba)
            } else {
                (
                    prepare_edit_frame(&rgb_white, w, h, &ef, tw, th)
                        .map_err(|e| AuthorError::InvalidOp {
                            op: "qwen_image_2::edit_frame".into(),
                            detail: e,
                        })?
                        .rgb,
                    prepare_edit_frame_rgba8(&rgba, w, h, &ef, tw, th).map_err(|e| {
                        AuthorError::InvalidOp {
                            op: "qwen_image_2::edit_frame".into(),
                            detail: e,
                        }
                    })?,
                )
            };
            let vlm_img = req.stage_host_image(HostImage::from_rgb8(tw, th, vlm_rgb)?)?;
            media_handles.push(Media::Image(vlm_img));
            ref_tensors.push(rgba8_to_vae_host_tensor(&vae_rgba, tw, th, vae_cfg.in_channels)?);
            ref_grids.push((th / vae_scale, tw / vae_scale));
            continue;
        }

        let (r_rgba, r_rgb) = resize_rgba8_and_rgb8(&rgba, w, h, tw, th)?;
        let vlm_img = req.stage_host_image(HostImage::from_rgb8(tw, th, r_rgb)?)?;
        media_handles.push(Media::Image(vlm_img));
        ref_tensors.push(rgba8_to_vae_host_tensor(&r_rgba, tw, th, vae_cfg.in_channels)?);
        ref_grids.push((th / vae_scale, tw / vae_scale));
    }

    // 2. Encode prompt (+ ordered reference images) via Qwen3-VL directly on-device (`P3`) with
    //    `.reusable()` enabled on BOTH native and fallback branches (`#5418`).
    let has_native_te = req.tokenizer(TE_SLOT).is_ok();
    req.stage(if has_native_te {
        STAGE_ENCODING_PROMPT
    } else {
        STAGE_LOADING_TEXT_ENCODER
    });
    let t_te0 = std::time::Instant::now();
    let encoded = if has_native_te {
        let drop_prefix = req
            .tokenize(
                TE_SLOT,
                QWEN_IMAGE_2_SYS_PREFIX,
                &TokenizeOpts {
                    add_special_tokens: false,
                    parse_special: true,
                    max_tokens: None,
                    pad_to: None,
                },
            )?
            .len() as u32;
        let formatted = format_qwen_image_2_prompt(&layout.effective_prompt, media_handles.len());
        let te_spec = qwen_image_2_raw_encode(&formatted, &media_handles, drop_prefix, 0);
        req.reusable().encode_text(TE_SLOT, &te_spec).await?
    } else {
        let te_spec = qwen_image_2_encode(&layout.effective_prompt, &media_handles, None, 0, 0);
        req.reusable().encode_text(TE_SLOT, &te_spec).await?
    };
    let te_ms = t_te0.elapsed().as_secs_f64() * 1000.0;
    req.tap("text.hidden", &encoded.hidden)?;

    let expected_ctx_dim = cfg.context_in_dim as usize;
    let text_seq_len = match encoded.hidden.shape() {
        &[s, c] if s > 0 && c == expected_ctx_dim => s,
        &[1, s, c] if s > 0 && c == expected_ctx_dim => s,
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen_image_2::encode_text".into(),
                detail: format!(
                    "Qwen3-VL hidden shape {other:?} != expected [S>0, {expected_ctx_dim}]"
                ),
            });
        }
    };
    let has_padded_tokens = encoded.meta.kinds.iter().any(|&k| k == TokenKind::Pad);

    // 3. Encode optional reference images on device via unified Qwen-Image VAE.
    let ref_latents: Option<Tensor<'r>> = if ref_tensors.is_empty() {
        None
    } else {
        let mut enc_refs = Vec::with_capacity(ref_tensors.len());
        for ht in &ref_tensors {
            enc_refs.push(
                qwen_image_vae_encode_packed_on_request(req, VAE_SLOT, ht, &vae_cfg).await?,
            );
        }
        if enc_refs.len() == 1 {
            Some(enc_refs.remove(0))
        } else {
            Some(req.compute(&enc_refs, |ops, rs| ops.concat(&rs, 1)).await?)
        }
    };

    // 4. Derive 3-axis interleaved M-RoPE (`NdRope`) + block-causal prefix layout once per request.
    let target_grid = (eff_h / vae_scale, eff_w / vae_scale);
    let joint = build_joint_layout(
        text_seq_len,
        target_grid,
        &ref_grids,
        encoded.meta.image_pad_mask.as_deref(),
        has_padded_tokens,
        cfg.axes_dims_rope,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen_image_2::build_joint_layout".into(),
        detail: e.to_string(),
    })?;
    let prefix_rope = joint.rope.slice_tokens(0, joint.prefix_len)?;
    let target_rope = joint.rope.slice_tokens(joint.prefix_len, joint.target_len)?;
    let cos_prefix = req.import(prefix_rope.cos_host_tensor(DType::F32)?).await?;
    let sin_prefix = req.import(prefix_rope.sin_host_tensor(DType::F32)?).await?;
    let cos_target = req.import(target_rope.cos_host_tensor(DType::F32)?).await?;
    let sin_target = req.import(target_rope.sin_host_tensor(DType::F32)?).await?;

    let t_dim = cfg.timestep_embed_dim as usize;
    let t_zero_sin = req
        .import(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
            timestep_sinusoidal_bf16(&[0.0], t_dim),
        )?)
        .await?;

    // 5. Run `forward_prefix` ONCE: all 64 `(k_prefix, v_prefix)` stay 100% on device.
    let t_prefix0 = std::time::Instant::now();
    let prefix_runs = &joint.prefix_runs;
    let prefix_segments = &joint.token_metadata.prefix_segments;
    let prefix_kv: Vec<Tensor<'r>> = req
        .compute_many(
            &(
                (&encoded.hidden, &ref_latents),
                (&t_zero_sin, &cos_prefix, &sin_prefix),
            ),
            |ops, ((p, refs), (t0, cp, sp))| {
                forward_prefix(
                    ops,
                    p,
                    refs,
                    t0,
                    cp,
                    sp,
                    prefix_runs,
                    prefix_segments,
                    &cfg,
                )
            },
        )
        .await?;
    let prefix_ms = t_prefix0.elapsed().as_secs_f64() * 1000.0;

    // 6. Build Sampler with precomputed `t_sin` tensor table (0 B H2D inside denoise loop!).
    let sigmas_f64 = match pdd_plan.as_ref() {
        Some(plan) => plan.sigmas.clone(),
        None => build_qwen2_schedule(
            &QwenImage2SchedulerConfig::base_21(),
            layout.steps.max(1),
            joint.target_len,
        ),
    };
    let sigmas_f32: Vec<f32> = sigmas_f64.iter().map(|&s| s as f32).collect();
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::sigmas(sigmas_f32, SigmaSpace::Flow)?,
        PredictionKind::Velocity,
    )?;
    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
    let actual_steps = steps_vec.len().max(1);
    let mut t_sins = Vec::with_capacity(steps_vec.len());
    for st in &steps_vec {
        let sigma_f64 = sigmas_f64
            .get(st.index())
            .copied()
            .unwrap_or_else(|| f64::from(st.sigma()));
        let t_val = qwen2_model_timestep(sigma_f64);
        t_sins.push(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
            timestep_sinusoidal_bf16(&[t_val], t_dim),
        )?);
    }
    sampler = sampler.with_tensor_table("t_sin", t_sins)?;

    // 7. Initial latent noise (`[0, 2, 1]` Diffusers draw order + reference-digest stream `| 1`).
    let in_c = cfg.packed_in_channels() as usize;
    let noise_spec = qwen2_latent_noise_spec(layout.seed, joint.target_len, in_c, &ref_digests);
    let init_f32 = req.noise(&noise_spec)?;
    req.tap("init.noise", &init_f32)?;

    // 8. On-device FP32 denoising strictly through canonical `req.sample(...)`!
    //    - Base (40 steps): `pdd_steps == None` -> never reads `st.index()` -> 1 CUDA Graph
    //      capture + 39 zero-copy replays with 0 B H2D per step!
    //    - Turbo (4-step PDD): `pdd_steps == Some(4)` -> binds per-step `pdd:pdd_head.{step}`!
    let t_denoise0 = std::time::Instant::now();
    req.stage(STAGE_DENOISING);
    let use_int8_attn = req.use_int8_attention() && joint.target_len >= QWEN2_INT8_ATTN_MIN_TOKENS;
    let exact_attn_layers: &[usize] = if use_int8_attn { &[0] } else { &[] };
    let pdd_steps = pdd_plan.as_ref().map(|p| p.steps);
    let cond = (&cos_target, &sin_target, &prefix_kv);
    let final_latent = req
        .sample(init_f32, &sampler, &cond, |ops, x_f32, st, (ct, st_r, pkv)| {
            let t_sin = st.tensor("t_sin")?;
            let pdd_step = pdd_steps.map(|n| st.index().min(n.saturating_sub(1)));
            forward_step(
                ops,
                x_f32,
                t_sin,
                ct,
                st_r,
                &pkv,
                &cfg,
                pdd_step,
                use_int8_attn,
                exact_attn_layers,
            )
        })
        .await?;
    let denoise_ms = t_denoise0.elapsed().as_secs_f64() * 1000.0;
    req.tap("latent.final", &final_latent)?;

    // 9. On-device unified Qwen-Image VAE decode (untiled-first + adaptive tiled fallback on OOM).
    req.stage(STAGE_DECODING);
    let t_vae0 = std::time::Instant::now();
    let decoded_nchw = qwen_image_vae_decode_packed_on_request(
        req,
        VAE_SLOT,
        &final_latent,
        eff_w,
        eff_h,
        &vae_cfg,
    )
    .await?;
    let vae_ms = t_vae0.elapsed().as_secs_f64() * 1000.0;

    let pixels_f32 = decoded_nchw.to_f32()?;
    let decoded = postprocess_decoded_nchw_f32(
        &pixels_f32,
        vae_cfg.out_channels,
        eff_h as usize,
        eff_w as usize,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen_image_2::vae_postprocess".into(),
        detail: e.to_string(),
    })?;
    let (out_w, out_h) = (decoded.width, decoded.height);
    let mut rgba = decoded.into_rgba8();
    if layout.has_edit_target
        && !layout.upscale
        && let Some(mask) = outpaint_mask.as_deref()
        && let Some(src) = raw_edit_source.as_ref()
    {
        let (preserved, _) = preserve_unchanged_rgba8_masked(
            src,
            Some(mask),
            rgba,
            out_w as usize,
            out_h as usize,
            &KeepUnchangedConfig::default(),
        )
        .map_err(|e| AuthorError::InvalidOp {
            op: "qwen_image_2::edit_preserve".into(),
            detail: e.to_string(),
        })?;
        rgba = preserved;
    }

    tracing::info!(
        native_te = has_native_te,
        turbo = layout.turbo,
        steps = actual_steps,
        refs = layout.references.len(),
        te_ms = format_args!("{te_ms:.1}"),
        prefix_ms = format_args!("{prefix_ms:.1}"),
        denoise_ms = format_args!("{denoise_ms:.1}"),
        vae_ms = format_args!("{vae_ms:.1}"),
        total_ms = format_args!("{:.1}", t_req0.elapsed().as_secs_f64() * 1000.0),
        "Qwen-Image 2.1 pure #[entrypoint] stage timings"
    );

    req.set_output_meta("steps", json!(actual_steps));
    let enc = if layout.transparent {
        ImageEncode::rgba_webp()
    } else {
        ImageEncode::webp()
    };
    let host_image = HostImage::from_rgba8(out_w, out_h, rgba)?;
    req.image_from_host(host_image, &enc).await
}

// ============================================================================
// Pure Preparation & Declarative `EntrypointPackage`
// ============================================================================

struct CommonQwen2Fields {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width: Option<u32>,
    height: Option<u32>,
    seed: Option<u64>,
    steps: Option<i64>,
    turbo: bool,
    upscale: bool,
    upscale_image: Option<StagedMedia>,
    edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    transparent: bool,
}

struct BuiltLayout {
    layout: Qwen2ResolvedLayout,
    aspect_ratio: Option<String>,
    adjustments: Vec<Value>,
    staged_media: Vec<StagedMediaRegistration>,
    bound_refs: Vec<BoundReferenceRecord>,
    has_outpaint: bool,
}

fn digest_file(path: &std::path::Path) -> String {
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let mut hash = tensorfs::sha256::Sha256::new();
    if std::io::copy(&mut file, &mut hash).is_err() {
        return String::new();
    }
    format!("sha256:{}", tensorfs::sha256::hex(&hash.finish()))
}

fn resolve_ref_dims(
    upscale: bool,
    has_edit_target: bool,
    edit_frame: Option<EditFrame>,
    idx: usize,
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
) -> strassen_model::Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(ModelError::InvalidInput(format!(
            "Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}"
        )));
    }
    if idx == 0 && (upscale || has_edit_target || edit_frame.is_some()) {
        if upscale
            || edit_frame.is_some()
            || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h)
        {
            return if u64::from(canvas_w) * u64::from(canvas_h) <= QWEN2_MAX_PIXELS {
                Ok((canvas_w, canvas_h))
            } else {
                resolve_qwen_image_2_size(canvas_w, canvas_h, 16.0)
                    .map_err(ModelError::InvalidInput)
            };
        }
        let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
        return resolve_qwen_image_2_size(src_w, src_h, canvas_mp)
            .map_err(ModelError::InvalidInput);
    }
    Ok(calculate_qwen2_reference_dimensions(src_w, src_h)?)
}

fn token_count_for_dims(w: u32, h: u32) -> u32 {
    (w / QWEN2_VAE_SCALE_FACTOR)
        .max(1)
        .saturating_mul((h / QWEN2_VAE_SCALE_FACTOR).max(1))
}

fn build_resolved_layout(
    entrypoint: &str,
    f: CommonQwen2Fields,
    staged: Option<&StagedInputs>,
) -> strassen_model::Result<BuiltLayout> {
    strassen_model::geometry::validate_megapixels(f.megapixels)?;
    let (prompt_text, mut references, edit) =
        take_edit_references(f.prompt, "Qwen-Image 2.1", QWEN2_MAX_REFERENCES)?;
    let mut upscale_source_prepended = false;
    if f.upscale
        && let Some(img) = f.upscale_image
    {
        if references.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} extra reference images"
            )));
        }
        references.insert(0, img);
        upscale_source_prepended = true;
    }

    let edit_frame = strassen_model::geometry::validated_edit_frame(
        f.edit_frame.map(|ef| [ef.x, ef.y, ef.w, ef.h]),
    )?;
    let eff_turbo = entrypoint.contains("turbo") || f.turbo;
    let explicit_dimensions = f.width.is_some() || f.height.is_some() || f.aspect_ratio.is_some();
    let (rw, rh) = strassen_model::geometry::aspect_pair_u32(f.aspect_ratio.as_ref());
    let (ar_w, ar_h) =
        resolve_qwen_image_2_size(rw, rh, f.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
            .map_err(ModelError::InvalidInput)?;
    let ((base_w, base_h), adjustments) = strassen_model::geometry::resolve_image_overrides(
        (f.width, f.height),
        (ar_w, ar_h),
        SizeRule::new(QWEN2_SIZE_MULTIPLE, 64, 4096),
    )?;
    let steps = positive_steps(f.steps, default_steps(eff_turbo))?;
    let has_edit_target = !f.upscale && edit.is_some();
    let promoted_edit_from_index = edit.filter(|&i| i > 0);
    let effective_megapixels = if f.upscale {
        Some(f.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
    } else {
        f.megapixels
    };

    let prompt_ref_count = references
        .len()
        .saturating_sub(usize::from(upscale_source_prepended));
    let renumbered = match promoted_edit_from_index {
        Some(orig) => renumber_promoted_angle_ref_labels(&prompt_text, orig, prompt_ref_count),
        None => prompt_text,
    };
    let aligned = if upscale_source_prepended && references.len() > 1 {
        shift_angle_ref_labels(&renumbered, references.len() - 1)
    } else {
        renumbered
    };
    let effective_prompt = wrap_qwen_image_2_transparent_prompt(&aligned, f.transparent);

    let mut first_media_dims: Option<(u32, u32)> = None;
    if let Some(staged_in) = staged {
        for (i, r) in references.iter_mut().enumerate() {
            r.resolve(&format!("reference_images[{i}]"), MediaKind::Image, staged_in)?;
            if first_media_dims.is_none() {
                first_media_dims = probe_staged_image_dims(r);
            }
        }
    }

    let (eff_w, eff_h) = if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
        explicit_dimensions,
        f.upscale || has_edit_target,
        if f.upscale { None } else { edit_frame },
        first_media_dims,
    ) {
        resolve_qwen_image_2_size(fw, fh, effective_megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
            .map_err(ModelError::InvalidInput)?
    } else {
        (base_w, base_h)
    };

    let mut staged_media = Vec::new();
    let mut bound_refs = Vec::new();
    let mut resolved_refs = Vec::with_capacity(references.len());
    let mut total_ref_tokens = 0u32;

    for (idx, media) in references.iter().enumerate() {
        let (src_w, src_h) = probe_staged_image_dims(media).unwrap_or((1024, 1024));
        let (prep_w, prep_h) = resolve_ref_dims(
            f.upscale,
            has_edit_target,
            edit_frame,
            idx,
            src_w,
            src_h,
            eff_w,
            eff_h,
        )?;
        total_ref_tokens = total_ref_tokens.saturating_add(token_count_for_dims(prep_w, prep_h));
        let art_id = format!("qwen2_ref_{idx}");
        let mut digest = String::new();
        if staged.is_some() {
            let path = staged_image_path(media)?.to_path_buf();
            digest = digest_file(&path);
            staged_media.push(StagedMediaRegistration {
                artifact_id: art_id.clone(),
                path,
                media_type: "image/png".into(),
            });
            bound_refs.push(BoundReferenceRecord {
                digest: digest.clone(),
                role: if has_edit_target && idx == 0 {
                    "edit".into()
                } else {
                    "reference".into()
                },
            });
        }
        resolved_refs.push(Qwen2ResolvedRef {
            artifact_id: art_id,
            digest,
            is_edit: has_edit_target && idx == 0,
            src_width: src_w,
            src_height: src_h,
            prep_width: prep_w,
            prep_height: prep_h,
        });
    }

    let has_outpaint = has_edit_target && edit_frame.is_some_and(|ef| ef.has_outpaint());
    Ok(BuiltLayout {
        layout: Qwen2ResolvedLayout {
            effective_prompt,
            width: eff_w,
            height: eff_h,
            steps,
            seed: f.seed.unwrap_or(42),
            turbo: eff_turbo,
            upscale: f.upscale,
            has_edit_target,
            edit_frame: edit_frame.map(|ef| [ef.x, ef.y, ef.w, ef.h]),
            transparent: f.transparent,
            references: resolved_refs,
            total_ref_tokens,
        },
        aspect_ratio: f.aspect_ratio.map(|a| a.as_str().to_owned()),
        adjustments,
        staged_media,
        bound_refs,
        has_outpaint,
    })
}

fn prepare_qwen2(
    entrypoint: &str,
    payload: Value,
    meta: &PrepareMeta,
    staged: Option<&StagedInputs>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let ep = match entrypoint {
        "" | "generate" => "generate",
        "generate_turbo" | "image" | "upscale" => entrypoint,
        other => {
            return Err(ModelError::InvalidInput(format!(
                "package `{}` does not support entrypoint `{other}`",
                QWEN_IMAGE_2_SPEC.id
            )));
        }
    };
    let mut norm = normalize_request_for_spec(&QWEN_IMAGE_2_SPEC, ep, payload)?;
    let mp_set = !norm["megapixels"].is_null();
    let (fields, dispatch_payload) = match ep {
        "generate" => {
            let width = take_wire_field(&mut norm, "generate", "width", &[])?;
            let height = take_wire_field(&mut norm, "generate", "height", &[])?;
            let parsed = GenerateInput::from_wire_value(norm.clone())?;
            let GenerateInputFields {
                prompt,
                aspect_ratio,
                megapixels,
                seed,
                edit_frame,
                transparent,
            } = parsed.into_fields();
            (
                CommonQwen2Fields {
                    prompt,
                    aspect_ratio,
                    megapixels: mp_set.then_some(megapixels),
                    width,
                    height,
                    seed,
                    steps: None,
                    turbo: false,
                    upscale: false,
                    upscale_image: None,
                    edit_frame,
                    transparent,
                },
                norm,
            )
        }
        "generate_turbo" => {
            let width = take_wire_field(&mut norm, "generate_turbo", "width", &[])?;
            let height = take_wire_field(&mut norm, "generate_turbo", "height", &[])?;
            let steps = take_wire_field(&mut norm, "generate_turbo", "steps", &[])?;
            let parsed = GenerateTurboInput::from_wire_value(norm.clone())?;
            let GenerateTurboInputFields {
                prompt,
                aspect_ratio,
                megapixels,
                seed,
                edit_frame,
                transparent,
            } = parsed.into_fields();
            (
                CommonQwen2Fields {
                    prompt,
                    aspect_ratio,
                    megapixels: mp_set.then_some(megapixels),
                    width,
                    height,
                    seed,
                    steps,
                    turbo: true,
                    upscale: false,
                    upscale_image: None,
                    edit_frame,
                    transparent,
                },
                norm,
            )
        }
        "image" => {
            let width = take_wire_field(&mut norm, "image", "width", &[])?;
            let height = take_wire_field(&mut norm, "image", "height", &[])?;
            let parsed = ImageInput::from_wire_value(norm.clone())?;
            let ImageInputFields {
                prompt,
                turbo,
                aspect_ratio,
                megapixels,
                seed,
                edit_frame,
                transparent,
            } = parsed.into_fields();
            (
                CommonQwen2Fields {
                    prompt,
                    aspect_ratio,
                    megapixels: mp_set.then_some(megapixels),
                    width,
                    height,
                    seed,
                    steps: None,
                    turbo,
                    upscale: false,
                    upscale_image: None,
                    edit_frame,
                    transparent,
                },
                norm,
            )
        }
        "upscale" => {
            let parsed = UpscaleInput::from_wire_value(norm.clone())?;
            let UpscaleInputFields {
                image,
                prompt,
                megapixels,
                seed,
            } = parsed.into_fields();
            (
                CommonQwen2Fields {
                    prompt,
                    aspect_ratio: None,
                    megapixels: Some(megapixels),
                    width: None,
                    height: None,
                    seed,
                    steps: None,
                    turbo: true,
                    upscale: true,
                    upscale_image: Some(image),
                    edit_frame: None,
                    transparent: false,
                },
                norm,
            )
        }
        _ => unreachable!(),
    };

    let built = build_resolved_layout(ep, fields, staged)?;
    let layout = &built.layout;

    let mut features = BTreeMap::from([
        ("width".into(), Value::from(layout.width)),
        ("height".into(), Value::from(layout.height)),
        ("steps".into(), Value::from(layout.steps)),
        ("seed".into(), Value::from(layout.seed)),
        ("num_images".into(), Value::from(1u32)),
        ("turbo".into(), Value::from(layout.turbo)),
        ("block_count".into(), Value::from(meta.block_count)),
        ("output_format".into(), Value::from(ImageFormat::Webp.as_str())),
        ("reference_count".into(), Value::from(layout.references.len())),
    ]);
    if let Some(ref ar) = built.aspect_ratio {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    if built.has_outpaint {
        features.insert("edit_preserve".into(), Value::from(true));
    }
    if layout.transparent {
        features.insert("transparent".into(), Value::from(true));
    }

    let geometry = DenoiseGeometry::image(layout.width, layout.height)
        .with_text_tokens(estimate_qwen2_text_tokens(&layout.effective_prompt))
        .with_reference_tokens(layout.total_ref_tokens);

    let mut hints = EntrypointPrepareHints::new(ep, dispatch_payload);
    hints.features = features;
    hints.geometry = Some(geometry);
    hints.adjustments = built.adjustments.clone();
    hints.turbo = layout.turbo;
    hints.steps_hint = layout.steps.max(1);
    if layout.turbo {
        hints.lora_activations.insert("turbo_lora".into(), 1.0);
    }
    if layout.upscale {
        hints.lora_activations.insert("restore_lora".into(), 1.0);
    }
    hints.staged_media = built.staged_media;
    hints.resolved_slot_configs.insert(
        LAYOUT_CONFIG_SLOT.into(),
        serde_json::to_value(layout).map_err(|e| ModelError::Execution(e.to_string()))?,
    );
    hints.output_meta.prompt = layout.effective_prompt.clone();
    hints.output_meta.width = layout.width;
    hints.output_meta.height = layout.height;
    hints.output_meta.seed = layout.seed;
    hints.output_meta.format = ImageFormat::Webp;
    hints.output_meta.has_alpha = layout.transparent;
    hints.output_meta.single_image_result = true;
    hints.output_meta.references = built.bound_refs;
    hints.output_meta.adjustments = built.adjustments;
    hints.output_meta.echo_input("steps", layout.steps);
    Ok(hints)
}

fn extract_qwen2_dit_config(
    ckpt: &tensorfs::store::Checkpoint,
    comp_name: &str,
) -> strassen_model::Result<Value> {
    let comp = ckpt
        .component(comp_name)
        .map_err(|e| ModelError::Weights(format!("missing `{comp_name}` component: {e}")))?;
    let cfg = QwenImage2Config::from_component(comp)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    serde_json::to_value(&cfg).map_err(|e| ModelError::Weights(e.to_string()))
}

fn qwen2_fallback_te_template() -> TextEncodeRequest {
    qwen_image_2_text_encode_request(
        "",
        Vec::new(),
        0,
        Some(QwenImage2Config::base_21().context_in_dim as usize),
    )
}

fn qwen2_mount_plan(
    weights: &WeightSlots,
    _hints: &EntrypointPrepareHints,
) -> strassen_model::Result<EntrypointMountPlan> {
    let primary = weights
        .checkpoint("transformer")
        .or_else(|| weights.checkpoint("model"))
        .or_else(|| weights.checkpoint("primary"));
    let vae = weights
        .checkpoint("vae")
        .filter(|ck| ck.header().component("vae").is_some())
        .or_else(|| {
            primary.and_then(|p| p.header().component("vae").is_some().then_some(p))
        })
        .or_else(|| weights.checkpoint("vae"));
    let warm_key = primary.map(|p| {
        let mut spec = WarmSessionKeySpec::new().with_primary_sha(p.id().sha256.clone());
        if let Some(v) = vae {
            spec = spec.with_vae_tag(v.id().sha256.clone());
        }
        if let Some(te) = weights
            .checkpoint("text_encoder")
            .or_else(|| weights.checkpoint_by_leaf("text_encoder"))
        {
            spec = spec.with_flag("text_encoder", te.id().sha256.clone());
        }
        spec
    });

    Ok(EntrypointMountPlan {
        default_slot: DIT_SLOT.into(),
        slots: vec![
            EntrypointSlotMount {
                slot_name: DIT_SLOT.into(),
                weight_slot: "transformer".into(),
                fallback_weight_slots: vec!["model".into()],
                required: true,
                kind: SlotMountKind::CheckpointComponent {
                    preferred_components: vec!["transformer".into(), "model".into()],
                    allow_fallback_component: false,
                    validate_config_json: None,
                    extract_slot_config: Some(extract_qwen2_dit_config),
                },
            },
            EntrypointSlotMount {
                slot_name: VAE_SLOT.into(),
                weight_slot: VAE_SLOT.into(),
                fallback_weight_slots: vec!["transformer".into(), "model".into()],
                required: true,
                kind: SlotMountKind::QwenImageVae {
                    preferred_components: vec![VAE_SLOT.into()],
                    fallback_from_primary: true,
                },
            },
            EntrypointSlotMount {
                slot_name: TE_SLOT.into(),
                weight_slot: TE_SLOT.into(),
                fallback_weight_slots: vec![],
                required: false,
                kind: SlotMountKind::NativeTextEncoder {
                    max_layers: None,
                    fallback_template: Some(qwen2_fallback_te_template),
                },
            },
        ],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![DIT_SLOT.into(), VAE_SLOT.into(), TE_SLOT.into()],
        warm_key,
        primary_quant_slot: Some(("transformer".into(), Some("transformer".into()))),
        text_encode_template: None,
        concurrent_llm_worker: false,
    })
}

/// Declarative [`EntrypointPackage`] registering Qwen-Image 2.1's 4 `#[entrypoint]` operations
/// (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO `ModelPlugin` / `ModelSession`.
pub fn package() -> EntrypointPackage {
    EntrypointPackage {
        spec: &QWEN_IMAGE_2_SPEC,
        companion_specs: &[],
        companion_slots: &[],
        entrypoints: &[
            &GENERATE_REGISTRATION,
            &GENERATE_TURBO_REGISTRATION,
            &IMAGE_REGISTRATION,
            &UPSCALE_REGISTRATION,
        ],
        workload: Some(ModelWorkload::ImageDit),
        resolve_alias: None,
        wire_fields: None,
        prepare: prepare_qwen2,
        mount_plan: Some(qwen2_mount_plan),
        validate_before_load: None,
        is_excluded_adapter_slot: None,
        resolve_request_adapters: None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use serde_json::json;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::author::CheckpointWeightStore;
    use strassen::engine::Engine;
    use strassen::exec::WeightByteSource;
    use strassen::yield_gate::StepYieldGate;
    use strassen::{SmArch, WeightResolver};
    use strassen_model::{
        HostAuthorSession, InvokeMeta, LocalRunHarness, RunCtx, VRAM_CAP_BYTES_RESOURCE_KEY,
        read_pdd_plan,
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

        let wrapped = wrap_qwen_image_2_transparent_prompt("glass vase", true);
        assert!(wrapped.starts_with(QWEN2_TRANSPARENT_PROMPT_PREFIX));
        assert!(wrapped.ends_with(QWEN2_TRANSPARENT_PROMPT_SUFFIX.trim_start()));
        assert_eq!(wrap_qwen_image_2_transparent_prompt(&wrapped, true), wrapped);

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
        assert_eq!(prep.features["steps"], json!(40));
        assert_eq!(prep.features["seed"], json!(42));

        let prep_turbo = pkg
            .prepare_invocation(
                "generate_turbo",
                json!({"prompt": "glass orb", "transparent": true, "width": 1024, "height": 1024}),
                &meta,
                None,
            )
            .unwrap();
        assert!(prep_turbo.turbo);
        assert_eq!(prep_turbo.lora_activations.get("turbo_lora"), Some(&1.0));
        assert_eq!(prep_turbo.features["steps"], json!(4));
        assert!(prep_turbo.output_meta.has_alpha);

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
        let layout: Qwen2ResolvedLayout =
            serde_json::from_value(hints.resolved_slot_configs[LAYOUT_CONFIG_SLOT].clone())
                .unwrap();
        // 1500x2000 -> calculate_qwen2_reference_dimensions -> (896, 1184) -> (56 * 74 = 4,144 tokens)!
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

        // 1. Failed FIRST activation (no prior PDD heads): valid heads + incompatible 8x8 LoRA.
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

        // 2. Valid Turbo PDD A activation -> heads=2.0, LoRA A (+1.0).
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

        // 3. Failed REPLACEMENT activation (heads=9.0 + incompatible 8x8 LoRA) -> keeps A intact!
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

        // 4. Failed activation with invalid rank-1 heads tensor + valid LoRA B -> untouched A!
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

        // 5. Deactivate Turbo -> Base clears PDD overrides cleanly and restores identity output.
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
                false,
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("turbo_lora"),
            "expected missing turbo_lora refusal, got: {err}"
        );
        // S3: RAII ArtifactCleanupGuard leaves zero leaked artifacts even on early error!
        assert!(host.artifact_store().lock().unwrap().snapshot_ids().is_empty());
        assert_eq!(host.artifact_store().lock().unwrap().retained_bytes(), 0);
    }
}
