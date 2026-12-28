//! Pure typed `#[entrypoint]` + `req.sample_resumable` implementation of Ideogram 4.6 dev
//! (`_/ideogram-4-6`): ZERO raw request JSON, ZERO double-parsing, ONE immutable resolved layout
//! shared by admission & execution, native 4×4 reference patchify (`32 px` stride up to 16 MP),
//! `cr-497` step-boundary pause/resume, `cr-665` Workflow (1)/(2) `edit_frame`, and `cr-667`
//! automatic drift-less localized edit snapback.

#![forbid(unsafe_code)]

use std::sync::Arc;

use cozy_model_catalog::models::ideogram_4_6::{
    GenerateInput, ImageInput, SPEC as IDEOGRAM46_SPEC,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use qwen_lm::qwen3_vl;
use serde::{Deserialize, Serialize};
use strassen::adapter::has_outlier_key_gain;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_autoencoder_kl_nchw_adaptive, encode_autoencoder_kl_nchw_adaptive,
    mount_autoencoder_kl_slot,
};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, is_blank_edit_prompt, is_pure_outpaint,
    outpaint_paste_allowed, settle_pure_outpaint,
};
use strassen_media::BINARY_MEGAPIXEL;
use strassen_media::edit_preserve::{SourceImage, paste_original_rgba8};
use strassen_media::fit::SizeRule;
use strassen_media::image::{WEBP_VP8L_MAX_DIMENSION, composite_rgba8_over_white, rgb8_to_rgba8};
use strassen_media::latent_roi::{
    LatentRoiGate, LatentRoiGateConfig, latent_roi_halo_px_for_stride,
};
use strassen_media::resize::{RoundingMode, resize_bicubic_rgb8, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    ImageRefPrepPolicy, STAGE_DECODING, STAGE_DENOISING, concat_optional_tensors,
    decoded_host_tensor_to_rgba8, enter_text_encode_stage, finish_rgba8_webp_output,
    prepare_staged_image_references, reference_conditioned_torch_cpu_noise,
    validate_text_hidden_seq,
};
use strassen_model::geometry::{
    aspect_pair_u32, resolve_image_overrides, validate_megapixels, validated_edit_frame,
};
use strassen_model::prepare::{
    ImageDitPlanExtras, ImageDitRequestInput, ImageDitResolvedLayout, ResolvedImageRef,
    bounded_steps, stage_image_references,
};
use strassen_model::staged_media::order_edit_reference;
use strassen_model::{
    BoundaryWirePolicy, CustomSlotMountFn, EntrypointPrepareHints, ImageDitPrepareSummary,
    ModelError, PrepareMeta, StepCheckpointReader, StepCheckpointWriter, TensorDtypeCheck,
    TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx,
    active_primary_edit_frame, apply_in_place_edit_snapback_rgba8_with_gate, image_dit_package,
    load_full_res_edit_snapback_source, resolve_prepared_or, should_apply_in_place_edit_snapback,
    vae_slot_mount,
};

use crate::config::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MEGAPIXELS, IDEOGRAM46_DEFAULT_MU,
    IDEOGRAM46_DEFAULT_STD, IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_MAX_ASPECT_RATIO,
    IDEOGRAM46_MAX_IMAGE_PIXELS, IDEOGRAM46_MAX_IMAGE_SIDE,
    IDEOGRAM46_MAX_REFERENCE_TOKENS, IDEOGRAM46_MAX_STEPS, IDEOGRAM46_MAX_TEXT_TOKENS,
    IDEOGRAM46_MIN_IMAGE_SIDE, IDEOGRAM46_PIXEL_STRIDE, IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS,
    IDEOGRAM46_QWEN3_VL_MAX_LAYER, IDEOGRAM46_REF_PIXEL_STRIDE, Ideogram46Config,
    check_image_size, ideogram46_format_prompt, resolve_ideogram_4_6_size, snap_reference_size,
    snapped_reference_tokens, v4_6_turbo_12_timesteps,
};
use crate::model::{
    ideogram46_conditioning_forward, ideogram46_latent_nchw_to_ref_tokens_ops,
    ideogram46_latent_norm_host_tensors, ideogram46_rope_host_tensors,
    ideogram46_sequence_position_ids, ideogram46_sinusoidal_host_tensor, ideogram46_step_forward,
    ideogram46_tokens_to_latent_nchw_ops,
};

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";
const IDEOGRAM46_OUTLIER_QK_LAYERS_RESOURCE_KEY: &str = "ideogram_4_6.outlier_qk_layers";
const IDEOGRAM46_CHECKPOINT_KIND: &str = "ideogram-4-6";
const IDEOGRAM46_I2I_NOISE_DOMAIN: &str = "ideogram-4-6.i2i-noise-stream/1:";

/// Default step count for Ideogram 4.6 (`12`, CFG-free `V4_6_TURBO_12`).
pub const fn default_steps() -> usize {
    IDEOGRAM46_DEFAULT_STEPS
}

/// Default guidance scale for Ideogram 4.6 (CFG-free `1.0`).
pub const fn default_guidance() -> f32 {
    1.0
}

/// Canonical Qwen3-VL-8B-Instruct 13-layer raw interleaved taps (`l_out-{0,3,...,33,35}`) packed
/// as `(S, D, L) -> (S, D * L)` via [`LayerPack::Interleaved`].
pub fn ideogram46_taps() -> Taps {
    Taps::layers(
        IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS
            .iter()
            .map(|&l| l as u32),
        LayerPack::Interleaved,
    )
}

/// Canonical fallback [`TextEncodeRequest`] for host-bridged Qwen3-VL-8B extraction.
pub fn ideogram46_text_encode_request(
    prompt: &str,
    has_references: bool,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = ideogram46_format_prompt(prompt, has_references);
    let mut req = TextEncodeRequest::new(formatted, IDEOGRAM46_MAX_TEXT_TOKENS)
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
        .with_chat_template_tokens(false, true)
        .with_fail_on_overflow(true);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Derive Ideogram 4.6's initial FP32 latent [`NoiseSpec`] (`[1, num_img, in_channels]`):
/// - **Text-to-image (`ref_digests.is_empty()`):** stream `0` (`NoiseSpec::torch_cpu`), exact
///   bit-for-bit match with upstream `torch.randn` at `seed`.
/// - **Reference editing (`!ref_digests.is_empty()`):** deterministic non-zero stream hashed from
///   ordered reference content digests preventing rectified-flow same-noise self-resonance.
pub fn ideogram46_latent_noise_spec(
    seed: u64,
    num_img: usize,
    in_channels: usize,
    ref_digests: &[String],
) -> NoiseSpec {
    reference_conditioned_torch_cpu_noise(
        seed,
        IDEOGRAM46_I2I_NOISE_DOMAIN,
        ref_digests,
        [1, num_img, in_channels],
        DType::F32,
    )
}

/// Immutable resolved request layout shared between admission preparation and execution.
#[derive(Debug, Clone, PartialEq)]
pub struct IdeogramResolvedLayout {
    pub common: ImageDitResolvedLayout,
    /// The size the picture is given back at. An edit's has its source's own shape, which `common`'s canvas, on multiples of
    /// 32 pixels, only comes near.
    pub output: (u32, u32),
}

// ============================================================================
// Pure `#[entrypoint]` Functions (`generate`, `image`)
// ============================================================================

#[entrypoint(package = "_/ideogram-4-6")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> Result<Image> {
    let layout = resolve_ideogram_layout(req, "generate", || generate_request(&input))?;
    run_ideogram_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/ideogram-4-6")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let layout = resolve_ideogram_layout(req, "image", || image_request(&input))?;
    run_ideogram_entrypoint(req, &layout).await
}

fn resolve_ideogram_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fallback: impl FnOnce() -> ImageDitRequestInput,
) -> Result<Arc<IdeogramResolvedLayout>> {
    resolve_prepared_or(req, &format!("ideogram_4_6::{entrypoint}"), || {
        build_ideogram_layout(fallback(), (None, None), &PrepareMeta::default(), false)
            .map(|(l, _)| l)
    })
}

async fn encode_ideogram_prompt<'r>(
    req: &mut Request<'r>,
    prompt: &str,
    has_references: bool,
    expected_dim: usize,
) -> Result<(Tensor<'r>, usize)> {
    let formatted = ideogram46_format_prompt(prompt, has_references);
    let te_spec = TextEncode::raw(&qwen3_vl::MODEL, &formatted)
        .with_taps(ideogram46_taps())
        .with_special(false, true)
        .with_max_tokens(IDEOGRAM46_MAX_TEXT_TOKENS as u32)
        .with_overflow(Overflow::Fail);
    let encoded = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
    let seq = validate_text_hidden_seq(
        &encoded.hidden,
        expected_dim,
        Some(IDEOGRAM46_MAX_TEXT_TOKENS),
        "ideogram_4_6::encode_prompt",
    )?;
    let hidden_bf16 = if encoded.hidden.dtype() == DType::Bf16 {
        encoded.hidden
    } else {
        req.compute(&encoded.hidden, |ops, h| ops.cast(h, DType::Bf16))
            .await?
    };
    Ok((hidden_bf16, seq))
}

fn ideogram_ref_prep_policy(
    vae_in_channels: usize,
    allow_interior_preserve: bool,
) -> ImageRefPrepPolicy<'static> {
    ImageRefPrepPolicy {
        op_prefix: "ideogram_4_6",
        vae_in_channels,
        patch_px: IDEOGRAM46_REF_PIXEL_STRIDE,
        outpaint_fill: OutpaintFill::EdgeSmear,
        outpaint_blend: if allow_interior_preserve {
            OutpaintBlendMode::PixelPaste
        } else {
            OutpaintBlendMode::None
        },
        allow_outpaint_padding: allow_interior_preserve,
        allow_pixel_preserve: allow_interior_preserve,
        // Ideogram 4.6 places reference MRoPE coordinates in a disjoint namespace from output
        // coordinates (offset 65536), so Workflow (2) Edit + Canvas Expansion cleanly crops
        // reference 0 to its unpadded overlap and snaps to 32 px stride with zero margin fill.
        unpadded_outpaint_placement: false,
        stage_vlm_media: false,
    }
}

/// The whole reference stretched to the size it was planned at, multiples of 32, as `_encode_reference_image` does (`image.resize(size, BICUBIC)`).
/// Only what an `edit_frame` leaves of a picture can be longer than 6:1 here, and loses its ends instead.
fn ideogram_standard_ref_rgba(
    rgba: &[u8],
    (src_w, src_h): (u32, u32),
    (sw, sh): (u32, u32),
) -> Result<(Vec<u8>, Option<Vec<u8>>, u32, u32)> {
    check_image_size("reference image", sw, sh).map_err(|e| AuthorError::InvalidOp {
        op: "ideogram_4_6::ref_size".into(),
        detail: e.to_string(),
    })?;
    let (from, to) = ((src_w, src_h), (sw, sh));
    let buf = if f64::from(src_w.max(src_h)) > IDEOGRAM46_MAX_ASPECT_RATIO * f64::from(src_w.min(src_h)) {
        let [fw, fh, tw, th] = [from.0, from.1, to.0, to.1].map(|side| side as usize);
        let cropped = resize_cover_crop_rgba8(rgba, fw, fh, tw, th, RoundingMode::HalfAwayFromZero);
        cropped.map_err(|e| AuthorError::InvalidOp { op: "ideogram_4_6::ref_crop".into(), detail: e.to_string() })?
    } else {
        stretched_rgba8(rgba, from, to)?
    };
    Ok((buf, None, sw, sh))
}

fn stretched_rgba8(rgba: &[u8], from: (u32, u32), to: (u32, u32)) -> Result<Vec<u8>> {
    if from == to {
        return Ok(rgba.to_vec());
    }
    let rgb = composite_rgba8_over_white(rgba);
    let rgb = resize_bicubic_rgb8(&rgb, from.0 as usize, from.1 as usize, to.0 as usize, to.1 as usize);
    let rgb = rgb.map_err(|e| AuthorError::InvalidOp {
        op: "ideogram_4_6::stretch".into(),
        detail: e.to_string(),
    })?;
    Ok(rgb8_to_rgba8(&rgb))
}

/// Inspect `layers.{i}.attention.{norm_q,norm_k}.weight` via
/// [`CheckpointWeightStore::read_f32`] and [`strassen::adapter::has_outlier_key_gain`] to find
/// every transformer block whose Q or K RMSNorm gain carries an outlier channel
/// (`max(|w|) >= KEY_GAIN_CREST * rms(w)`), always including block `0` (matching
/// `qwen-image-2` / `minimax-h3` `Int8Mma` protection at `head_dim = 256`).
pub fn detect_ideogram46_outlier_qk_layers(
    store: &CheckpointWeightStore,
    slot: &str,
    num_layers: usize,
) -> Vec<usize> {
    let mut layers = Vec::new();
    if num_layers > 0 {
        layers.push(0);
    }
    for i in 1..num_layers {
        let is_outlier = ["norm_q", "norm_k"].iter().any(|norm| {
            let key = format!("layers.{i}.attention.{norm}.weight");
            store
                .read_f32(slot, &key)
                .ok()
                .is_some_and(|vals| has_outlier_key_gain(&vals))
        });
        if is_outlier {
            layers.push(i);
        }
    }
    layers
}

fn resolve_ideogram46_attention(req: &Request<'_>) -> DenseAttention {
    let base = req.dense_attention();
    match req.host_resource::<Vec<usize>>(IDEOGRAM46_OUTLIER_QK_LAYERS_RESOURCE_KEY) {
        Some(layers) => base.with_outlier_layers(layers.iter().copied()),
        None => base,
    }
}

// ============================================================================
// Step-Boundary Pause / Resume State (`cr-497`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct IdeogramResumeMeta {
    seed: u64,
    grid_h: usize,
    grid_w: usize,
    num_text: usize,
    ref_grids: Vec<(usize, usize)>,
}

struct IdeogramResumeState {
    next_step: usize,
    meta: IdeogramResumeMeta,
    latent: HostTensor,
    cond_tokens: HostTensor,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<SourceImage>,
}

fn decode_ideogram_resume_checkpoint(
    raw: &[u8],
    layout: &IdeogramResolvedLayout,
    cfg: &Ideogram46Config,
    grid_h: usize,
    grid_w: usize,
    expected_steps: usize,
) -> Result<IdeogramResumeState> {
    let op = "ideogram_4_6::resume_checkpoint";
    let mut ckpt = StepCheckpointReader::<IdeogramResumeMeta>::open(
        raw,
        IDEOGRAM46_CHECKPOINT_KIND,
        expected_steps,
    )?;
    if (ckpt.meta.grid_h, ckpt.meta.grid_w) != (grid_h, grid_w) || ckpt.meta.seed != layout.common.seed {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint grid/seed ({}x{}, {}) != request ({grid_h}x{grid_w}, {})",
                ckpt.meta.grid_h, ckpt.meta.grid_w, ckpt.meta.seed, layout.common.seed
            ),
        });
    }
    if ckpt.meta.ref_grids.len() != layout.common.references.len() {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint ref_grids count {} != request references {}",
                ckpt.meta.ref_grids.len(),
                layout.common.references.len()
            ),
        });
    }
    let total_ref_tokens: usize = ckpt
        .meta
        .ref_grids
        .iter()
        .try_fold(0usize, |acc, &(rh, rw)| {
            if rh == 0 || rw == 0 {
                return Err(AuthorError::InvalidShape {
                    op: op.into(),
                    detail: format!("non-positive checkpoint ref grid {rh}x{rw}"),
                });
            }
            acc.checked_add(rh.checked_mul(rw).ok_or_else(|| AuthorError::InvalidShape {
                op: op.into(),
                detail: "checkpoint ref token count overflow".into(),
            })?)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op.into(),
                detail: "checkpoint total ref token count overflow".into(),
            })
        })?;
    if total_ref_tokens > IDEOGRAM46_MAX_REFERENCE_TOKENS {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint reference tokens ({total_ref_tokens}) exceed {IDEOGRAM46_MAX_REFERENCE_TOKENS}"
            ),
        });
    }
    if ckpt.meta.num_text == 0 && total_ref_tokens == 0 {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: "checkpoint must have at least one text or reference token".into(),
        });
    }
    if ckpt.meta.num_text > IDEOGRAM46_MAX_TEXT_TOKENS {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint num_text ({}) exceeds {IDEOGRAM46_MAX_TEXT_TOKENS}",
                ckpt.meta.num_text
            ),
        });
    }
    let num_img = grid_h * grid_w;
    let cond_len = ckpt.meta.num_text + total_ref_tokens;
    let latent = ckpt.take_host_tensor(
        "latent",
        &[1, num_img, cfg.in_channels],
        TensorDtypeCheck::Exact(DType::F32),
    )?;
    let cond_tokens = ckpt.take_host_tensor(
        "cond_tokens",
        &[1, cond_len, cfg.emb_dim],
        TensorDtypeCheck::AnyFloat,
    )?;
    let allow_outpaint =
        !layout.common.references.is_empty() && layout.common.edit_frame.is_some();
    let (outpaint_mask, edit_source) =
        ckpt.take_outpaint_artifacts(layout.common.width, layout.common.height, allow_outpaint)?;
    let next_step = ckpt.next_step;
    let meta = ckpt.finish()?;
    Ok(IdeogramResumeState {
        next_step,
        meta,
        latent,
        cond_tokens,
        outpaint_mask,
        edit_source,
    })
}

// ============================================================================
// Main Execution Pipeline
// ============================================================================

async fn run_ideogram_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &IdeogramResolvedLayout,
) -> Result<Image> {
    let cfg: Ideogram46Config = req.config(DIT_SLOT)?;
    let vae_cfg: AutoencoderKlConfig = req.config(VAE_SLOT)?;
    let attention = resolve_ideogram46_attention(req);

    let (eff_w, eff_h) = (layout.common.width, layout.common.height);
    if eff_w == 0
        || eff_h == 0
        || !eff_w.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
        || !eff_h.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
    {
        return Err(AuthorError::InvalidOp {
            op: "ideogram_4_6::canvas".into(),
            detail: format!(
                "Ideogram 4.6 dimensions ({eff_w}x{eff_h}) must be positive multiples of {IDEOGRAM46_PIXEL_STRIDE}"
            ),
        });
    }
    let (grid_h, grid_w) = (
        (eff_h / IDEOGRAM46_PIXEL_STRIDE) as usize,
        (eff_w / IDEOGRAM46_PIXEL_STRIDE) as usize,
    );
    let num_img = grid_h * grid_w;
    let has_references = !layout.common.references.is_empty();

    // Precompute ascending logit-normal `V4_6_TURBO_12` flow schedule and sin-first `t_sin` table.
    let timesteps = v4_6_turbo_12_timesteps(
        eff_w,
        eff_h,
        layout.common.steps.max(1),
        IDEOGRAM46_DEFAULT_MU,
        IDEOGRAM46_DEFAULT_STD,
        IDEOGRAM46_DEFAULT_ALPHA,
    );
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::Times {
            t: timesteps,
            increasing: true,
        },
        PredictionKind::Velocity,
    )?;
    let t_sins: Vec<HostTensor> = sampler
        .steps()
        .map(|st| ideogram46_sinusoidal_host_tensor(st.sigma(), cfg.emb_dim, DType::Bf16))
        .collect::<Result<_>>()?;
    sampler = sampler.with_tensor_table("t_sin", t_sins)?;

    // Upload tiny [1, 128] FP32 shift/scale/inv_scale constants once (512 B each).
    let (shift_ht, scale_ht, inv_scale_ht) = ideogram46_latent_norm_host_tensors()?;
    let shift_dev = req.import(shift_ht).await?;
    let scale_dev = req.import(scale_ht).await?;

    // Fresh vs `cr-497` resume fast path: on resume, skip TE, reference VAE, and `llm_cond_proj`.
    let (
        start_step,
        init_f32,
        cond_tokens,
        num_text,
        ref_grids,
        outpaint_mask,
        raw_edit_source,
        primary_ref_nchw,
    ) =
        if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
            let ckpt = decode_ideogram_resume_checkpoint(
                &resume_bytes,
                layout,
                &cfg,
                grid_h,
                grid_w,
                sampler.num_steps(),
            )?;
            let init_f32 = req.import(ckpt.latent).await?;
            let cond_raw = req.import(ckpt.cond_tokens).await?;
            let cond_tokens = if cond_raw.dtype() == DType::Bf16 {
                cond_raw
            } else {
                req.compute(&cond_raw, |ops, c| ops.cast(c, DType::Bf16))
                    .await?
            };
            (
                ckpt.next_step,
                init_f32,
                cond_tokens,
                ckpt.meta.num_text,
                ckpt.meta.ref_grids,
                ckpt.outpaint_mask,
                ckpt.edit_source,
                None,
            )
        } else {
            // 1. Prompt encoding via native Qwen3-VL-8B-Instruct 13-layer `LayerPack::Interleaved`.
            let _ = enter_text_encode_stage(req, TE_SLOT);
            let (llm_bf16, num_text) = encode_ideogram_prompt(
                req,
                &layout.common.effective_prompt,
                has_references,
                cfg.llm_features_dim,
            )
            .await?;
            req.tap("text.hidden", &llm_bf16)?;

            // 2. Reference image preparation + raw NCHW Flux2 KL VAE encode + on-device 4x4 patchify.
            let interior_preserve = is_pure_outpaint(
                layout.common.edit_frame,
                &layout.common.effective_prompt,
                layout.common.references.len(),
            );
            let prep_refs = prepare_staged_image_references(
                req,
                &layout.common,
                ideogram_ref_prep_policy(vae_cfg.in_channels, interior_preserve),
                |_, (cw, ch)| Ok(snap_reference_size(cw, ch)),
                |rgba, dims, r| ideogram_standard_ref_rgba(rgba, dims, (r.prep_width, r.prep_height)),
            )
            .await?;

            let ref_grids: Vec<(usize, usize)> = prep_refs
                .grids
                .iter()
                .map(|&(gh, gw)| (gh as usize, gw as usize))
                .collect();
            // An edit whose reference isn't on the canvas's grid comes back squeezed (cr-762).
            for (r, &(rows, cols)) in layout.common.references.iter().zip(&prep_refs.grids) {
                if (cols * IDEOGRAM46_REF_PIXEL_STRIDE, rows * IDEOGRAM46_REF_PIXEL_STRIDE) != (r.prep_width, r.prep_height) {
                    return Err(AuthorError::InvalidOp {
                        op: "ideogram_4_6::reference_grid".into(),
                        detail: format!("a reference planned at {}x{} has {cols}x{rows} tokens", r.prep_width, r.prep_height),
                    });
                }
            }
            let total_ref_tokens: usize = ref_grids.iter().map(|&(gh, gw)| gh * gw).sum();
            if total_ref_tokens > IDEOGRAM46_MAX_REFERENCE_TOKENS {
                return Err(AuthorError::InvalidOp {
                    op: "ideogram_4_6::reference_tokens".into(),
                    detail: format!(
                        "{} reference image(s) need {total_ref_tokens} tokens, exceeding max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}",
                        ref_grids.len()
                    ),
                });
            }

            let will_snapback_fresh = should_apply_in_place_edit_snapback(
                layout.common.has_edit_target,
                false,
                interior_preserve,
                layout.common.edit_frame,
                has_references,
            );
            let mut primary_ref_nchw: Option<Vec<f32>> = None;
            let ref_latents = if prep_refs.vae_inputs.is_empty() {
                None
            } else {
                let inv_scale_dev = req.import(inv_scale_ht).await?;
                let mut packed_refs = Vec::with_capacity(prep_refs.vae_inputs.len());
                for (idx, vae_ht) in prep_refs.vae_inputs.into_iter().enumerate() {
                    let raw_nchw =
                        encode_autoencoder_kl_nchw_adaptive(req, vae_ht, VAE_SLOT, &vae_cfg)
                            .await?;
                    if idx == 0
                        && will_snapback_fresh
                        && raw_nchw.shape()
                            == [1, vae_cfg.latent_channels, grid_h * 2, grid_w * 2]
                    {
                        primary_ref_nchw = Some(req.readback(&raw_nchw).await?.to_f32()?);
                    }
                    let tokens = req
                        .compute(
                            &(&raw_nchw, &shift_dev, &inv_scale_dev),
                            |ops, (z, sh, isc)| {
                                ideogram46_latent_nchw_to_ref_tokens_ops(ops, z, sh, isc)
                            },
                        )
                        .await?;
                    drop(raw_nchw);
                    packed_refs.push(tokens);
                }
                drop(inv_scale_dev);
                concat_optional_tensors(req, packed_refs, 1).await?
            };

            // 3. Project step-invariant conditioning (`llm_cond_proj` + `ref_latent_proj` +
            //    modality indicators) ONCE before denoising so the 468 MiB `llm_cond_proj` weight
            //    stays outside per-step VRAM residency, then immediately drop raw features.
            let cond_tokens = req
                .reusable()
                .compute(&(&llm_bf16, &ref_latents), |ops, (llm, refs)| {
                    ideogram46_conditioning_forward(ops, &cfg, Some(llm), refs)
                })
                .await?;
            drop((llm_bf16, ref_latents));

            let ref_digests = layout.common.ref_digests(false, true);
            let init_f32 = req.noise(&ideogram46_latent_noise_spec(
                layout.common.seed,
                num_img,
                cfg.in_channels,
                &ref_digests,
            ))?;

            (
                0usize,
                init_f32,
                cond_tokens,
                num_text,
                ref_grids,
                prep_refs.outpaint_mask,
                prep_refs.edit_source,
                primary_ref_nchw,
            )
        };

    // 4. Deterministic FP64 interleaved 3D MRoPE tables (`[text | ref_1..ref_k | img@65536]`).
    let positions = ideogram46_sequence_position_ids(num_text, &ref_grids, grid_h, grid_w);
    let (cos_ht, sin_ht) = ideogram46_rope_host_tensors(&cfg, &positions)?;
    let cos_dev = req.import(cos_ht).await?;
    let sin_dev = req.import(sin_ht).await?;

    // 5. CFG-free 12-step ascending FP32 Euler denoising via `req.sample_resumable`.
    req.stage(STAGE_DENOISING);
    let cond = (&cond_tokens, &cos_dev, &sin_dev);
    let sample_outcome = req
        .sample_resumable(
            init_f32,
            start_step,
            &sampler,
            &cond,
            |ops, x_f32, st, (ct, cos, sin)| {
                ideogram46_step_forward(
                    ops,
                    &cfg,
                    ops.cast(x_f32, DType::Bf16)?,
                    ct,
                    st.tensor("t_sin")?,
                    cos,
                    sin,
                    &attention,
                )
            },
        )
        .await?;

    let final_latent = match sample_outcome {
        SampleOutcome::Completed(t) => t,
        SampleOutcome::Paused {
            state_tensors,
            next_step,
            total_steps,
        } => {
            let cur_lat_t = state_tensors
                .into_iter()
                .next()
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "ideogram_4_6::pause".into(),
                    detail: "paused sampler returned empty state_tensors".into(),
                })?;
            let meta = IdeogramResumeMeta {
                seed: layout.common.seed,
                grid_h,
                grid_w,
                num_text,
                ref_grids,
            };
            let mut w = StepCheckpointWriter::new(
                IDEOGRAM46_CHECKPOINT_KIND,
                next_step,
                total_steps,
                meta,
            );
            w.push_tensor(req, "latent", &cur_lat_t).await?;
            w.push_tensor(req, "cond_tokens", &cond_tokens).await?;
            w.push_outpaint_artifacts(outpaint_mask.as_deref(), raw_edit_source.as_ref())?;
            match w.finish_paused(req)? {}
        }
    };
    req.tap("latent.final", &final_latent)?;
    // Release DiT conditioning & RoPE tensors BEFORE VAE decode for tight 6 GiB VRAM caps.
    drop((cond_tokens, cos_dev, sin_dev));

    // 6. On-device 2x2 FP32 denorm/unpatchify -> raw NCHW AutoencoderKLFlux2 decode (0 BN round-trip).
    req.stage(STAGE_DECODING);
    let raw_latent_nchw = req
        .compute(&(&final_latent, &shift_dev, &scale_dev), |ops, (lat, sh, sc)| {
            ideogram46_tokens_to_latent_nchw_ops(ops, lat, sh, sc, grid_h, grid_w)
        })
        .await?;
    drop((final_latent, shift_dev, scale_dev));

    let outer_roi_gate = if let Some(ref z_src_f32) = primary_ref_nchw {
        let z_out_f32 = req.readback(&raw_latent_nchw).await?.to_f32()?;
        LatentRoiGate::from_latent_diff(
            &z_out_f32,
            z_src_f32,
            vae_cfg.latent_channels,
            grid_h * 2,
            grid_w * 2,
            latent_roi_halo_px_for_stride(8),
            &LatentRoiGateConfig::for_vae_stride(8),
        )
        .ok()
    } else {
        None
    };
    drop(primary_ref_nchw);

    let rgb_host =
        decode_autoencoder_kl_nchw_adaptive(req, &raw_latent_nchw, VAE_SLOT, &vae_cfg).await?;
    drop(raw_latent_nchw);
    let decoded = decoded_host_tensor_to_rgba8(
        &rgb_host,
        vae_cfg.out_channels,
        eff_w,
        eff_h,
        "ideogram_4_6::decode",
    )?;
    let mut rgba_full = stretched_rgba8(&decoded, (eff_w, eff_h), layout.output)?;
    let (eff_w, eff_h) = layout.output;

    // 7. Post-decode edit preservation / Snapback:
    //    - Workflow (1) pure outpaint: crisp feathered `paste_original_rgba8`
    //    - In-place edit / pure crop (`<edit:name>`): `cr-667`/`cr-766` latent-guided localized edit snapback
    //    - Workflow (2) Edit + Canvas Expansion / plain multi-ref / T2I: raw output
    let interior_preserve_post = has_references
        && is_pure_outpaint(
            layout.common.edit_frame,
            &layout.common.effective_prompt,
            layout.common.references.len(),
        );
    let rgba_out = if let (Some(mask), Some(canvas), Some(frame), Some(source)) = (
        &outpaint_mask,
        &raw_edit_source,
        &layout.common.edit_frame,
        layout.common.references.first(),
    ) {
        let paste = outpaint_paste_allowed(
            Some(mask),
            frame,
            source.src_width,
            source.src_height,
            eff_w,
            eff_h,
        );
        paste_original_rgba8(&mut rgba_full, canvas, mask, paste).map_err(|e| {
            AuthorError::InvalidOp {
                op: "ideogram_4_6::paste_original".into(),
                detail: e.to_string(),
            }
        })?;
        rgba_full
    } else if should_apply_in_place_edit_snapback(
        layout.common.has_edit_target,
        false,
        interior_preserve_post,
        layout.common.edit_frame,
        has_references,
    ) {
        if let Some(gate) = outer_roi_gate.as_ref().filter(|g| g.global_bypass) {
            tracing::info!(
                model = "ideogram-4-6",
                out_w = eff_w,
                out_h = eff_h,
                latent_gate_bypass = gate.bypass_reason.map_or("global_edit", |r| r.as_str()),
                "in-place edit snapback bypassed via latent outer ROI gate"
            );
            rgba_full
        } else {
            let src = load_full_res_edit_snapback_source(
                req,
                &layout.common.references[0].artifact_id,
                layout.common.edit_frame,
                "ideogram_4_6::edit_snapback",
            )
            .await?;
            apply_in_place_edit_snapback_rgba8_with_gate(
                &src,
                rgba_full,
                eff_w,
                eff_h,
                outer_roi_gate.as_ref(),
                "ideogram-4-6",
            )?
        }
    } else {
        rgba_full
    };

    req.set_output_meta("steps", serde_json::json!(layout.common.steps));
    req.set_output_meta("guidance", serde_json::json!(default_guidance()));
    finish_rgba8_webp_output(req, rgba_out, eff_w, eff_h, None).await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage` (0 Raw JSON!)
// ============================================================================

fn catalog_edit_frame(f: &CatalogEditFrame) -> EditFrame {
    EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior)
}

fn generate_request(i: &GenerateInput) -> ImageDitRequestInput {
    let mut request = ImageDitRequestInput::for_prompt(
        i.prompt.clone(),
        i.aspect_ratio.clone(),
        i.megapixels,
        i.seed,
        false,
        i.edit_frame.as_ref().map(catalog_edit_frame),
    );
    request.steps = i.steps;
    request
}

fn image_request(i: &ImageInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(
        i.prompt.clone(),
        i.aspect_ratio.clone(),
        Some(i.megapixels as f64),
        i.seed,
        false,
        i.edit_frame.as_ref().map(catalog_edit_frame),
    )
}

/// What names the size of an edit.
#[derive(Clone, Copy)]
struct EditSize {
    /// The edited picture, or what a frame shows of it.
    shown: (u32, u32),
    framed: bool,
    shape: Option<(u32, u32)>,
    megapixels: Option<f64>,
    /// Width and height themselves.
    exact: Option<(u32, u32)>,
}

impl EditSize {
    /// The canvas, and the size the result is given back at. None if the picture gets another shape: then there's nothing to line up.
    ///
    /// The model lays the picture on its reference token by token, two of the canvas on one of the reference. So both have one size, on the
    /// reference's steps of 32, or the picture slips by a token here and there (cr-762). As in `pipeline_ideogram4_6.py` that's the source's own size,
    /// snapped, and the result is stretched back to the source's shape. Where a size is named it's the same as if the source had been brought to it before.
    fn canvas_and_output(self) -> Option<((u32, u32), (u32, u32))> {
        let ratio = |(w, h): (u32, u32)| f64::from(w) / f64::from(h);
        let shape = self.exact.or(self.shape).unwrap_or(self.shown);
        if !self.framed && (ratio(shape) / ratio(self.shown) - 1.0).abs() > 0.01 {
            return None;
        }
        // A frame brings the picture to the canvas's shape itself.
        let picture = if self.framed { shape } else { self.shown };
        let pixels = |(w, h): (u32, u32)| f64::from(w) * f64::from(h);
        let at = |area: f64| {
            let side = |side: u32| (f64::from(side) * (area / pixels(picture)).sqrt()).round().max(1.0) as u32;
            (side(picture.0), side(picture.1))
        };
        if let Some(exact) = self.exact {
            let canvas = snap_reference_size(exact.0, exact.1);
            return Some((canvas, if self.framed { canvas } else { exact }));
        }
        if !self.framed && self.shape.is_none() && self.megapixels.is_none() {
            return Some((snap_reference_size(picture.0, picture.1), picture));
        }
        let area = self.megapixels.unwrap_or(IDEOGRAM46_DEFAULT_MEGAPIXELS) * BINARY_MEGAPIXEL;
        let (w, h) = at(area.min(IDEOGRAM46_MAX_IMAGE_PIXELS as f64));
        let canvas = snap_reference_size(w, h);
        Some((canvas, if self.framed { canvas } else { at(pixels(canvas)) }))
    }
}

fn build_ideogram_layout(
    mut spec: ImageDitRequestInput,
    dim_overrides: (Option<u32>, Option<u32>),
    _meta: &PrepareMeta,
    is_staged: bool,
) -> strassen_model::Result<(IdeogramResolvedLayout, ImageDitPrepareSummary)> {
    let has_edit = order_edit_reference(&mut spec.prompt, true)?.is_some();
    let ref_media: Vec<_> = std::mem::take(&mut spec.prompt.references)
        .into_iter()
        .map(|r| r.media)
        .collect();
    let has_edit_target = has_edit && !ref_media.is_empty();
    let mut effective_prompt = spec.prompt.text.clone();
    let mut edit_frame = validated_edit_frame(spec.edit_frame)?;
    let interior_preserve = settle_pure_outpaint(
        &mut edit_frame,
        &mut effective_prompt,
        ref_media.len(),
        "image 1",
    );

    validate_megapixels(spec.megapixels)?;
    let target_mp = spec
        .megapixels
        .unwrap_or(IDEOGRAM46_DEFAULT_MEGAPIXELS);
    let (rw, rh) = aspect_pair_u32(spec.aspect_ratio.as_ref());
    let (ar_w, ar_h) =
        resolve_ideogram_4_6_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;
    let ((base_w, base_h), adjustments) = resolve_image_overrides(
        dim_overrides,
        (ar_w, ar_h),
        SizeRule::new(
            IDEOGRAM46_PIXEL_STRIDE,
            IDEOGRAM46_MIN_IMAGE_SIDE,
            IDEOGRAM46_MAX_IMAGE_SIDE,
        ),
    )?;

    let batch = stage_image_references("ideogram_ref", &ref_media, has_edit_target, is_staged)?;
    let first_media_dims = batch
        .resolved
        .first()
        .filter(|r| r.src_width > 0 && r.src_height > 0)
        .map(|r| (r.src_width, r.src_height));

    // Only an edit target (`<edit:name>`) or a frame gives the canvas its shape; plain style/subject references never do.
    let frame = edit_frame.filter(|frame| !frame.is_identity());
    let exact = (dim_overrides != (None, None)).then_some((base_w, base_h));
    // Before the picture is there its size isn't known: then a frame has the shape that's asked for.
    let shown = match first_media_dims {
        Some((w, h)) => Some(frame.map_or((w, h), |frame| frame.framed_dimensions(w, h))),
        None => edit_frame.is_some().then_some((base_w, base_h)),
    };
    let lined_up = shown.filter(|_| has_edit_target || edit_frame.is_some()).and_then(|shown| {
        let shape = spec.aspect_ratio.is_some().then_some((rw, rh));
        // A frame around the whole picture still fits it into another shape.
        let size = EditSize { shown, framed: frame.is_some(), shape, megapixels: spec.megapixels, exact };
        size.canvas_and_output().or_else(|| EditSize { framed: edit_frame.is_some(), ..size }.canvas_and_output())
    });
    let ((width, height), output) = lined_up.unwrap_or(((base_w, base_h), (base_w, base_h)));
    if output.0.max(output.1) > WEBP_VP8L_MAX_DIMENSION {
        return Err(ModelError::InvalidInput(format!(
            "the edited picture would be {}x{}, and WebP holds at most {WEBP_VP8L_MAX_DIMENSION} pixels a side; set `megapixels`",
            output.0, output.1
        )));
    }
    check_image_size("Ideogram 4.6 output canvas", width, height)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    // Compute exact 32 px 4x4 reference token budget & enforce `<= 20480` at prepare time.
    let mut total_ref_tokens = 0u32;
    // Before the pictures are there their sizes aren't known, and nothing is refused for them.
    let sizes_known = batch.resolved.iter().all(|r| r.src_width > 0 && r.src_height > 0);
    let others: u32 = batch.resolved.iter().skip(1).map(|r| snapped_reference_tokens(r.src_width.max(1), r.src_height.max(1))).sum();
    // Beside many others there may be no room for the edited picture at the canvas's size. Then it keeps its own.
    let room = others.saturating_add(snapped_reference_tokens(width, height)) as usize <= IDEOGRAM46_MAX_REFERENCE_TOKENS;
    let mut references: Vec<ResolvedImageRef> = Vec::with_capacity(batch.resolved.len());
    // An edit comes back squeezed if one token of its reference isn't two of the canvas on each side (cr-762).
    let on_canvas = |(w, h): (u32, u32)| {
        let tokens = |side: u32| side / IDEOGRAM46_REF_PIXEL_STRIDE * (IDEOGRAM46_REF_PIXEL_STRIDE / IDEOGRAM46_PIXEL_STRIDE);
        if (tokens(w), tokens(h)) == (width / IDEOGRAM46_PIXEL_STRIDE, height / IDEOGRAM46_PIXEL_STRIDE) {
            Ok((w, h))
        } else {
            Err(ModelError::InvalidInput(format!("the edited picture would be seen at {w}x{h} and painted at {width}x{height}")))
        }
    };
    for (idx, mut r) in batch.resolved.into_iter().enumerate() {
        let (src_w, src_h) = if r.src_width > 0 && r.src_height > 0 {
            (r.src_width, r.src_height)
        } else {
            (width, height)
        };
        let (prep_w, prep_h) = if let Some(active_ef) = active_primary_edit_frame(
            idx,
            false,
            has_edit_target,
            edit_frame,
            (src_w, src_h),
            (width, height),
        ) {
            if active_ef.has_outpaint() && !interior_preserve {
                let (_, _, ov_w, ov_h) = active_ef
                    .overlap_crop_rect(src_w, src_h)
                    .map_err(ModelError::InvalidInput)?;
                snap_reference_size(ov_w, ov_h)
            } else {
                on_canvas(snap_reference_size(width, height))?
            }
        } else {
            // `snap_reference_size` keeps within 6:1, which for a longer picture would squeeze it.
            if f64::from(src_w.max(src_h)) > IDEOGRAM46_MAX_ASPECT_RATIO * f64::from(src_w.min(src_h)) {
                return Err(ModelError::InvalidInput(format!(
                    "reference image {idx} is {src_w}x{src_h}; Ideogram 4.6 takes an aspect ratio of at most {IDEOGRAM46_MAX_ASPECT_RATIO}:1"
                )));
            }
            if idx == 0 && lined_up.is_some() && room { on_canvas((width, height))? } else { snap_reference_size(src_w, src_h) }
        };
        check_image_size(&format!("reference image {idx}"), prep_w, prep_h)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        r.src_width = src_w;
        r.src_height = src_h;
        r.prep_width = prep_w;
        r.prep_height = prep_h;
        total_ref_tokens = total_ref_tokens.saturating_add(snapped_reference_tokens(prep_w, prep_h));
        references.push(r);
    }
    if sizes_known && (total_ref_tokens as usize) > IDEOGRAM46_MAX_REFERENCE_TOKENS {
        return Err(ModelError::InvalidInput(format!(
            "{} reference image(s) need {total_ref_tokens} tokens, exceeding max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}",
            references.len()
        )));
    }

    let steps = bounded_steps(spec.steps, default_steps(), IDEOGRAM46_MAX_STEPS as i64)?;
    let edit_preserve = interior_preserve
        || (references.is_empty()
            && edit_frame.is_some_and(|ef| {
                ef.has_outpaint()
                    && (ef.preserve_interior || is_blank_edit_prompt(&effective_prompt))
            }));
    let seed = spec.seed.unwrap_or(42);
    let extras = ImageDitPlanExtras {
        effective_prompt: effective_prompt.clone(),
        steps,
        guidance_scale: Some(default_guidance()),
        denoise: 1.0,
        upscale_denoise: None,
        text_tokens: 512,
        edit_preserve,
        single_ref_crop_box: None,
    };
    let summary = ImageDitPrepareSummary {
        prompt: effective_prompt.clone(),
        width,
        height,
        steps: extras.steps,
        seed,
        turbo: false,
        text_tokens: extras.text_tokens,
        reference_tokens: total_ref_tokens,
        reference_count: references.len(),
        aspect_ratio: spec.aspect_ratio.map(|a| a.as_str().to_owned()),
        guidance_scale: extras.guidance_scale,
        upscale_denoise: None,
        edit_preserve: extras.edit_preserve,
        transparent: false,
        adjustments,
        staged_media: batch.staged_media,
        staged_media_digests: batch.staged_media_digests,
        bound_references: batch.bound_references,
    };
    let common = ImageDitResolvedLayout {
        effective_prompt,
        negative_prompt: String::new(),
        width,
        height,
        rows: height / IDEOGRAM46_PIXEL_STRIDE,
        cols: width / IDEOGRAM46_PIXEL_STRIDE,
        steps: extras.steps,
        guidance_scale: default_guidance(),
        seed,
        turbo: false,
        upscale: false,
        denoise: 1.0,
        has_edit_target,
        edit_frame,
        references,
        init_artifact_id: None,
        init_digest: None,
        single_ref_crop_box: None,
        total_ref_tokens,
    };
    Ok((
        IdeogramResolvedLayout {
            common,
            output,
        },
        summary,
    ))
}

fn finalize_ideogram_hints(
    spec: ImageDitRequestInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let (layout, summary) = build_ideogram_layout(
        spec,
        (ctx.overrides.width, ctx.overrides.height),
        ctx.meta,
        ctx.is_staged,
    )?;
    let output = layout.output;
    let mut hints = EntrypointPrepareHints::from_image_dit_summary(ctx, summary, layout);
    (hints.output_meta.width, hints.output_meta.height) = output;
    Ok(hints)
}

fn ideogram46_custom_mounts() -> CustomSlotMountFn {
    let mount_vae = vae_slot_mount(VAE_SLOT, DIT_SLOT, |store, slot, ckpt, comp| {
        mount_autoencoder_kl_slot(store, slot, ckpt, comp)
            .map_err(|e| ModelError::Weights(format!("mount AutoencoderKLFlux2 slot `{slot}`: {e}")))
    });
    Arc::new(move |engine, store, weights, slot_configs, resources| {
        mount_vae(engine, store, weights, slot_configs, resources)?;
        let num_layers = slot_configs
            .get(DIT_SLOT)
            .and_then(|v| serde_json::from_value::<Ideogram46Config>(v.clone()).ok())
            .map_or_else(|| Ideogram46Config::dev().num_layers, |c| c.num_layers);
        let outlier_layers = detect_ideogram46_outlier_qk_layers(store, DIT_SLOT, num_layers);
        if outlier_layers.len() > 1 {
            tracing::info!(
                ?outlier_layers,
                "Ideogram 4.6 QK-norm outlier blocks protected with lossless exact attention"
            );
        }
        resources.insert(
            IDEOGRAM46_OUTLIER_QK_LAYERS_RESOURCE_KEY.to_owned(),
            Arc::new(outlier_layers),
        );
        Ok(())
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering Ideogram 4.6's 2 `#[entrypoint]`
/// operations (`generate`, `image`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &IDEOGRAM46_SPEC,
        BoundaryWirePolicy::image_dit_single(),
        ideogram46_custom_mounts(),
        Ideogram46Config::from_config,
        Some(IDEOGRAM46_QWEN3_VL_MAX_LAYER),
        Some(
            (|| {
                ideogram46_text_encode_request(
                    "",
                    false,
                    Some(Ideogram46Config::dev().llm_features_dim),
                )
            }) as fn() -> TextEncodeRequest,
        ),
        true,
    )
    .with_entrypoint(&GENERATE_REGISTRATION, |i: &GenerateInput, ctx| {
        finalize_ideogram_hints(generate_request(i), ctx)
    })
    .with_entrypoint(&IMAGE_REGISTRATION, |i: &ImageInput, ctx| {
        finalize_ideogram_hints(image_request(i), ctx)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
    use serde_json::json;

    fn staged_item(id: &str, path: std::path::PathBuf, sha: &str, w: u32, h: u32) -> ResolvedStagedMedia {
        let mut item = ResolvedStagedMedia::from_path(id, MediaKind::Image, path);
        item.media_type = "image/png".into();
        item.sha256 = Some(format!("sha256:{}", sha.repeat(8)));
        item.width = Some(w);
        item.height = Some(h);
        item
    }

    fn dummy_png_staged(w: u32, h: u32) -> (tempfile::NamedTempFile, StagedInputs) {
        let mut img = vec![0u8; (w as usize) * (h as usize) * 3];
        for (i, b) in img.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let png = strassen_media::image::encode_png_rgb(&img, w, h).unwrap();
        let tmp = tempfile::Builder::new().suffix(".png").tempfile().unwrap();
        std::fs::write(tmp.path(), png).unwrap();
        let staged = StagedInputs::new().with(staged_item(
            "img0",
            tmp.path().to_path_buf(),
            "deadbeef",
            w,
            h,
        ));
        (tmp, staged)
    }

    #[test]
    fn package_registration_retired_fields_and_taps_contract() {
        let pkg = package();
        assert_eq!(pkg.spec().id, "_/ideogram-4-6");
        assert!(pkg.spec().entrypoints.iter().any(|e| e.name == "generate"));
        assert!(pkg.spec().entrypoints.iter().any(|e| e.name == "image"));
        let taps = ideogram46_taps();
        // `QWEN3_VL_ACTIVATION_LAYERS`, each layer's output before the final norm.
        assert_eq!(taps, Taps::layers([0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35], LayerPack::Interleaved));
        assert_eq!(taps.pack, LayerPack::Interleaved);

        let meta = PrepareMeta::default();
        for retired in ["snapback", "diff_snapback", "keep_unchanged", "instructions"] {
            let err = pkg
                .prepare_invocation("generate", json!({ "prompt": "hi", retired: true }), &meta, None)
                .unwrap_err();
            assert!(
                err.to_string().contains(retired),
                "retired field {retired} must be refused loudly, got: {err}"
            );
        }
    }

    #[test]
    fn ref_token_admission_uses_32px_stride_and_enforces_20480_cap_and_6to1_aspect() {
        let pkg = package();
        let meta = PrepareMeta::default();

        // 4096x4096 reference -> 128x128 = 16384 tokens (valid, <= 20480; would be 65536 at 16px!).
        let (_f1, mut staged_4k) = dummy_png_staged(64, 64);
        staged_4k.insert(staged_item("big1", _f1.path().to_path_buf(), "aaaaaaaa", 4096, 4096));
        let hints = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "edit <edit:big1>", "references": { "big1": "big1" } },
                    "megapixels": 4.0
                }),
                &meta,
                Some(&staged_4k),
            )
            .unwrap();
        assert_eq!(hints.geometry.as_ref().unwrap().reference_tokens, 16_384);

        // Two 4096x4096 references -> 32768 tokens > 20480 -> refused at prepare time!
        staged_4k.insert(staged_item("big2", _f1.path().to_path_buf(), "bbbbbbbb", 4096, 4096));
        let over = pkg.prepare_invocation(
            "generate",
            json!({
                "prompt": {
                    "text": "combine <big1> and <big2>",
                    "references": { "big1": "big1", "big2": "big2" }
                }
            }),
            &meta,
            Some(&staged_4k),
        );
        assert!(over.is_err(), "two 16MP refs (32768 tokens) must exceed 20480 cap");

        // 10:1 aspect ratio clamps cleanly to <= 6:1.
        let ar_hints = pkg
            .prepare_invocation(
                "generate",
                json!({ "prompt": "banner", "aspect_ratio": "10:1", "megapixels": 1.0 }),
                &meta,
                None,
            )
            .unwrap();
        let w = ar_hints.features["width"].as_u64().unwrap();
        let h = ar_hints.features["height"].as_u64().unwrap();
        assert!((w as f64) <= 6.0 * (h as f64) + 1e-9, "got {w}x{h} > 6:1");
        assert_eq!(w % 16, 0);
        assert_eq!(h % 16, 0);
    }

    #[test]
    fn edit_frame_workflow1_workflow2_pure_crop_and_in_place_snapback_gates() {
        let pkg = package();
        let meta = PrepareMeta::default();
        let (_f, staged) = dummy_png_staged(1024, 512);

        // Plain reference (`<img0>`, NOT `<edit:img0>`) does NOT inherit 2:1 aspect ratio!
        let plain_ref = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "in the style of <img0>", "references": { "img0": "img0" } },
                    "megapixels": 1.0
                }),
                &meta,
                Some(&staged),
            )
            .unwrap();
        assert_eq!(plain_ref.features["width"], json!(1024));
        assert_eq!(plain_ref.features["height"], json!(1024));
        assert!(plain_ref.features.get("edit_preserve").is_none());

        // Workflow (1): Pure Outpaint (`preserve_interior: true`) sets `edit_preserve = true`.
        let wf1 = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "<edit:img0>", "references": { "img0": "img0" } },
                    "edit_frame": { "x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0, "preserve_interior": true },
                    "megapixels": 1.0
                }),
                &meta,
                Some(&staged),
            )
            .unwrap();
        assert_eq!(wf1.features.get("edit_preserve"), Some(&json!(true)));

        // Workflow (2): Edit + Canvas Expansion (`preserve_interior: false` + edit prompt) has NO interior lock.
        let wf2 = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "change sky to sunset on <edit:img0>", "references": { "img0": "img0" } },
                    "edit_frame": { "x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0, "preserve_interior": false },
                    "megapixels": 1.0
                }),
                &meta,
                Some(&staged),
            )
            .unwrap();
        assert!(wf2.features.get("edit_preserve").is_none());

        // Pure Crop (`x=0.25, w=0.5`) has NO `edit_preserve` outpaint lock, and enables cr-667 in-place snapback.
        let crop_ef = EditFrame::rect(0.25, 0.0, 0.5, 1.0);
        assert!(should_apply_in_place_edit_snapback(true, false, false, Some(crop_ef), true));
        assert!(should_apply_in_place_edit_snapback(true, false, false, None, true));
        // Outpaint Workflow 1 & 2 do NOT run cr-667 in-place snapback (WF1 uses paste_original; WF2 unlocked).
        let outpaint_ef = EditFrame::rect(-0.25, 0.0, 1.5, 1.0);
        assert!(!should_apply_in_place_edit_snapback(true, false, true, Some(outpaint_ef), true));
        assert!(!should_apply_in_place_edit_snapback(true, false, false, Some(outpaint_ef), true));
        // Plain reference (`has_edit_target == false`) does NOT run cr-667 snapback.
        assert!(!should_apply_in_place_edit_snapback(false, false, false, None, true));

        // T2I noise uses stream 0; I2I uses deterministic non-zero reference-conditioned stream.
        let n_t2i = ideogram46_latent_noise_spec(42, 64, 128, &[]);
        let n_i2i = ideogram46_latent_noise_spec(42, 64, 128, &["deadbeef".into()]);
        assert_eq!(n_t2i.key.stream, 0);
        assert_ne!(n_i2i.key.stream, 0);
    }

    #[test]
    fn snap_reference_size_clamps_6to1_and_narrow_wf2_overlaps() {
        // P1-3: 272x1600 (5.88:1) previously floored to 256x1600 (6.25:1) and failed check_image_size.
        let (sw, sh) = snap_reference_size(272, 1600);
        assert_eq!((sw, sh), (256, 1536));
        check_image_size("272x1600", sw, sh).unwrap();

        // Narrow Workflow (2) overlap crops (< 256 px or > 6:1) scale cleanly and pass check_image_size.
        for (w, h, want) in [
            (128, 1024, (256, 1536)),
            (160, 320, (256, 512)),
            (128, 128, (256, 256)),
            (4096, 4096, (4096, 4096)),
            (8192, 8192, (4096, 4096)),
        ] {
            let got = snap_reference_size(w, h);
            assert_eq!(got, want, "snap_reference_size({w}, {h})");
            check_image_size("snapped", got.0, got.1).unwrap();
        }

        // Prepare-time Workflow (2) ref token admission matches actual overlap crop dims.
        let pkg = package();
        let meta = PrepareMeta::default();
        let (_f, staged) = dummy_png_staged(1024, 1024);
        // Overlap is x=[0.875, 1.0] (128x1024) -> snaps to 256x1536 -> 8 * 48 = 384 tokens!
        let wf2_narrow = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "expand right side of <edit:img0>", "references": { "img0": "img0" } },
                    "edit_frame": { "x": 0.875, "y": 0.0, "w": 1.0, "h": 1.0, "preserve_interior": false },
                    "megapixels": 1.0
                }),
                &meta,
                Some(&staged),
            )
            .unwrap();
        assert_eq!(wf2_narrow.geometry.as_ref().unwrap().reference_tokens, 384);

        // P1-2: Bridged fallback TextEncodeRequest enforces Overflow::Fail at 2048 tokens.
        let te_req = ideogram46_text_encode_request("hello", false, Some(53248));
        assert_eq!(te_req.max_tokens, IDEOGRAM46_MAX_TEXT_TOKENS);
        assert!(te_req.fail_on_overflow);
    }

    /// What the model sees and what it paints have one shape, and the result has its source's.
    #[test]
    fn an_edit_comes_back_in_its_sources_shape() {
        let edit = |(w, h): (u32, u32), megapixels: Option<f64>| {
            let (_f, mut staged) = dummy_png_staged(8, 8);
            staged.insert(staged_item("source", _f.path().to_path_buf(), "cccccccc", w, h));
            let edited = json!([{ "key": "source", "type": "image", "file": "source", "role": "edit" }]);
            let mut request = json!({ "prompt": { "text": "make <edit:source> brighter", "references": edited } });
            if let Some(megapixels) = megapixels {
                request["megapixels"] = json!(megapixels);
            }
            package().prepare_invocation("generate", request, &PrepareMeta::default(), Some(&staged))
        };
        let canvas = |hints: &EntrypointPrepareHints| {
            let side = |name: &str| hints.features[name].as_u64().unwrap() as u32;
            (side("width"), side("height"))
        };
        for (source, megapixels, painted, output) in [
            ((1920, 1080), None, (1920, 1056), (1920, 1080)),
            ((1920, 1080), Some(4.0), (2720, 1536), (2725, 1533)),
            ((2496, 1664), Some(4.0), (2496, 1664), (2496, 1664)),
            ((2524, 1683), Some(4.0), (2496, 1664), (2496, 1664)),
            ((1248, 832), Some(4.0), (2496, 1664), (2496, 1664)),
            ((1080, 1350), None, (1056, 1344), (1080, 1350)),
            ((1536, 1024), None, (1536, 1024), (1536, 1024)),
            ((200, 300), None, (256, 384), (200, 300)),
            ((1920, 1080), Some(1000.0), (5440, 3072), (5451, 3066)),
        ] {
            let hints = edit(source, megapixels).unwrap();
            assert_eq!((canvas(&hints), (hints.output_meta.width, hints.output_meta.height)), (painted, output), "{source:?} {megapixels:?}");
        }
        // Every size, whatever names it: what the model paints is what its reference can be, in the picture's shape.
        for (w, h) in (300u32..4300).step_by(211).flat_map(|w| (300u32..4300).step_by(307).map(move |h| (w, h))) {
            if f64::from(w.max(h)) > 5.5 * f64::from(w.min(h)) { continue; }
            let plain = EditSize { shown: (w, h), framed: false, shape: None, megapixels: None, exact: None };
            for megapixels in [None, Some(0.5), Some(1.0), Some(2.0), Some(4.0), Some(16.0)] {
                for size in [EditSize { megapixels, ..plain }, EditSize { megapixels, shape: Some((w, h)), ..plain }, EditSize { megapixels, framed: true, ..plain }, EditSize { exact: Some((w, h)), ..plain }] {
                    let ((cw, ch), _) = size.canvas_and_output().unwrap();
                    assert_eq!(snap_reference_size(cw, ch), (cw, ch), "{w}x{h} at {megapixels:?} is painted at {cw}x{ch}, which no reference can be");
                    let apart = f64::from(cw) * f64::from(h) / (f64::from(ch) * f64::from(w)) - 1.0;
                    assert!(apart.abs() < 32.0 / f64::from(cw.min(ch)) + 0.01, "{w}x{h} at {megapixels:?} is painted at {cw}x{ch}");
                }
            }
            assert!(EditSize { shape: Some((w * 2, h)), ..plain }.canvas_and_output().is_none());
        }
        // A shape, a frame, or other pictures beside it. `(what is asked for, canvas, the edited reference)`.
        let asked = |(w, h): (u32, u32), more: serde_json::Value, others: usize| {
            let (_f, mut staged) = dummy_png_staged(8, 8);
            staged.insert(staged_item("source", _f.path().to_path_buf(), "cccccccc", w, h));
            let mut references = vec![json!({ "key": "source", "type": "image", "file": "source", "role": "edit" })];
            for i in 0..others {
                let key = format!("other{i}");
                staged.insert(staged_item(&key, _f.path().to_path_buf(), "dddddddd", 2048, 2048));
                references.push(json!({ "key": key, "type": "image", "file": key }));
            }
            let mut request = json!({ "prompt": { "text": "make <edit:source> brighter", "references": references } });
            for (name, value) in more.as_object().unwrap() { request[name.as_str()] = value.clone(); }
            let hints = package().prepare_invocation("generate", request, &PrepareMeta::default(), Some(&staged)).unwrap();
            (canvas(&hints), hints.geometry.as_ref().unwrap().reference_tokens)
        };
        let of = |(w, h): (u32, u32)| w / 32 * (h / 32);
        for (source, more, painted) in [
            ((2496, 1664), json!({ "aspect_ratio": "3:2", "megapixels": 4.0, "edit_frame": { "x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0 } }), (2496, 1664)),
            ((3000, 1664), json!({ "aspect_ratio": "3:2", "megapixels": 4.0, "edit_frame": { "x": 0.1, "y": 0.0, "w": 0.832, "h": 1.0 } }), (2496, 1664)),
            ((6000, 4000), json!({ "aspect_ratio": "3:2" }), (2496, 1664)),
            ((640, 427), json!({ "aspect_ratio": "3:2" }), (2496, 1664)),
            ((1144, 915), json!({ "aspect_ratio": "5:4", "megapixels": 1.0 }), (1120, 896)),
        ] {
            assert_eq!(asked(source, more.clone(), 0), (painted, of(painted)), "{source:?} {more}");
        }
        let ((w, h), tokens) = asked((1248, 832), json!({ "megapixels": 16.0 }), 2);
        assert!(w * h > 15 * 1024 * 1024 && tokens == of((1248, 832)) + 2 * of((2048, 2048)), "{w}x{h}, {tokens}");
        let refused = |source| edit(source, None).unwrap_err().to_string();
        assert!(refused((18_000, 4_000)).contains("WebP"), "{}", refused((18_000, 4_000)));
        assert!(edit((18_000, 4_000), Some(4.0)).is_ok());
        assert!(refused((1_900, 300)).contains("6:1"), "{}", refused((1_900, 300)));
    }

    /// Every column of a ramp from black to white is still there after the way to the model's size and back.
    #[test]
    fn a_stretched_picture_is_whole() {
        let (w, h) = (1080u32, 40u32);
        let ramp: Vec<u8> = (0..w * h).flat_map(|i| [(i % w * 255 / (w - 1)) as u8; 3].into_iter().chain([255])).collect();
        let (there, _, tw, th) = ideogram_standard_ref_rgba(&ramp.repeat(8), (w, h * 8), snap_reference_size(w, h * 8)).unwrap();
        assert_eq!((tw, th), (1056, 320));
        let back = stretched_rgba8(&there, (tw, th), (w, h * 8)).unwrap();
        assert!(back.iter().zip(&ramp.repeat(8)).all(|(a, b)| a.abs_diff(*b) <= 1));

        // What a frame leaves of a picture may be a strip. It keeps its proportions: 8:1 in, the middle 6:1 of it out.
        let strip: Vec<u8> = (0..1024 * 128u32).flat_map(|i| [(i / 512) as u8; 3].into_iter().chain([255])).collect();
        let (cut, _, cw, ch) = ideogram_standard_ref_rgba(&strip, (128, 1024), snap_reference_size(128, 1024)).unwrap();
        assert_eq!((cw, ch), (256, 1536));
        assert!((cut[0] as i32 - 32).abs() <= 1 && (cut[cut.len() - 4] as i32 - 223).abs() <= 1, "{} {}", cut[0], cut[cut.len() - 4]);
    }

    /// cr-693: what the catalogue says of the canvas is what Ideogram 4.6 actually produces.
    #[test]
    fn the_catalogue_has_the_models_canvas() {
        let said = IDEOGRAM46_SPEC.canvas.expect("ideogram-4-6 canvas policy");
        assert_eq!(
            (
                said.grid,
                said.min_side,
                said.max_side,
                (said.max_mp * strassen_media::BINARY_MEGAPIXEL) as u64,
                said.default_mp,
            ),
            (
                IDEOGRAM46_PIXEL_STRIDE,
                IDEOGRAM46_MIN_IMAGE_SIDE,
                IDEOGRAM46_MAX_IMAGE_SIDE,
                crate::config::IDEOGRAM46_MAX_IMAGE_PIXELS,
                IDEOGRAM46_DEFAULT_MEGAPIXELS,
            )
        );
    }

    #[test]
    fn detect_outlier_qk_layers_scans_norm_q_and_norm_k_and_always_includes_layer_0() {
        let store = CheckpointWeightStore::new();
        let flat = vec![1.0_f32; 256];
        let mut spiky = vec![1.0_f32; 256];
        spiky[7] = 12.0; // crest = 12 / rms(~1.24) > KEY_GAIN_CREST

        for i in 0..6 {
            let q_vals = if i == 2 { &spiky } else { &flat };
            let k_vals = if i == 4 { &spiky } else { &flat };
            store
                .insert_bf16(
                    DIT_SLOT,
                    format!("layers.{i}.attention.norm_q.weight"),
                    [256],
                    q_vals,
                )
                .unwrap();
            store
                .insert_bf16(
                    DIT_SLOT,
                    format!("layers.{i}.attention.norm_k.weight"),
                    [256],
                    k_vals,
                )
                .unwrap();
        }
        let detected = detect_ideogram46_outlier_qk_layers(&store, DIT_SLOT, 6);
        assert_eq!(detected, vec![0, 2, 4]);
    }
}
