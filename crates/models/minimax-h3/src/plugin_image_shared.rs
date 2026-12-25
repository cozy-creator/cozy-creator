//! Shared `req.sample(...)` denoising, request preparation, text encoding, VAE decode, and
//! mount-plan helpers deduplicated across `minimax-h3-image` and `p-h3-image` (`cr-474`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::convert::Infallible;

use cozy_plugin_spec::ImageFormat;
use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, ModelWorkload};
use strassen::prelude::*;
use strassen::QuantLane;
use strassen_media::edit_frame::{
    DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, OutpaintFill, aspect_ratio_mismatches,
    prepare_edit_frame_with_options,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8_masked,
};
use strassen_model::diffusion::{
    apply_flow_outpaint_velocity, attach_flow_outpaint_tables, prepare_flow_outpaint_from_host,
};
use strassen_model::step_checkpoint::expect_tensor;
use strassen_model::{
    FlowOutpaintHost, ResolvedImageRef, StepCheckpointReader, StepCheckpointWriter,
    TensorDtypeCheck, checked_grid_area, expect_flow_outpaint_host, reference_conditioned_seed,
    validate_ref_grids_tokens,
};

use crate::image_h3::unpatchify_h3_image_rows;
use crate::runner::{
    H3AdalnSource, H3DitBlockSpec, H3PackedSegment, PrecomputedAdalnTables, dynamic_linear_f32,
    forward_h3_dit_blocks, linear_auto_cast,
};
use crate::video_vae::decoder::{H3ViTDecoderConfig, decode_h3_vit_image_rgb8};
use crate::{MinimaxH3Config, build_h3_rope_tables, h3_token_tags_from_token_kinds};

pub(crate) const VAE_ENCODER_SLOT: &str = "vae_encoder";
pub(crate) const VAE_DECODER_SLOT: &str = "vae_decoder";
pub(crate) const TE_SLOT: &str = "text_encoder";

pub(crate) fn invalid_op(op: &str, detail: impl ToString) -> AuthorError {
    AuthorError::InvalidOp { op: op.into(), detail: detail.to_string() }
}

pub(crate) async fn open_staged_references(
    req: &mut Request<'_>,
    references: &[ResolvedImageRef],
) -> AuthorResult<Vec<(u32, u32, Vec<u8>)>> {
    let mut images = Vec::with_capacity(references.len());
    for r in references {
        let handle = req.staged_image(&r.artifact_id)?;
        let host_img = req.open_image(&handle).await?;
        let rgb = host_img.to_rgb8()?;
        images.push((host_img.width(), host_img.height(), rgb));
    }
    Ok(images)
}

pub(crate) fn apply_h3_edit_frame(
    edit_frame: Option<EditFrame>,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    target_width: u32,
    target_height: u32,
    vae_grid: u32,
    fill: OutpaintFill,
) -> strassen::Result<(Option<Vec<u8>>, Option<(u32, u32, u32, u32)>)> {
    let Some(frame) = edit_frame else {
        return Ok((None, None));
    };
    let (mut mask, mut overlap_tok_rect) = (None, None);
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, target_width, target_height))
    {
        let p = prepare_edit_frame_with_options(
            rgb0, *w0, *h0, &frame, target_width, target_height, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
        )
        .map_err(strassen::Error::Config)?;
        if p.mask_gray.is_some() {
            let (ox, oy, ow, oh) = p.overlap_rect;
            overlap_tok_rect =
                Some((ox / vae_grid, oy / vae_grid, ow.div_ceil(vae_grid), oh.div_ceil(vae_grid)));
        }
        mask = p.mask_gray;
        (*w0, *h0, *rgb0) = (p.width, p.height, p.rgb);
    }
    Ok((mask, overlap_tok_rect))
}

pub(crate) fn validate_even_latent_grid(
    target_width: u32,
    target_height: u32,
    ratio: u32,
    op: &str,
) -> AuthorResult<(u32, u32)> {
    let (lat_h, lat_w) = (target_height / ratio, target_width / ratio);
    if lat_h == 0 || lat_w == 0 || !lat_h.is_multiple_of(2) || !lat_w.is_multiple_of(2) {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("target latent grid ({lat_h}x{lat_w}) must be positive even"),
        });
    }
    Ok((lat_h, lat_w))
}

pub(crate) fn build_edit_preserve_source(
    paste_allowed: bool,
    ref_decoded: &[(u32, u32, Vec<u8>)],
) -> AuthorResult<Option<SourceImage>> {
    if !paste_allowed {
        return Ok(None);
    }
    ref_decoded
        .first()
        .map(|(w, h, rgb)| SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone()))
        .transpose()
        .map_err(|e| invalid_op("SourceImage::from_rgb8", e))
}

pub(crate) async fn encode_qwen3_vl_prompt<'r>(
    req: &mut Request<'r>,
    formatted_prompt: &str,
    media_items: &[Media],
    taps: Taps,
    expected_hidden_dim: usize,
    op: &str,
) -> AuthorResult<(Tensor<'r>, usize, Vec<u8>)> {
    let te_spec = TextEncode::raw(&qwen_lm::qwen3_vl::MODEL, formatted_prompt)
        .with_media(media_items)
        .with_taps(taps)
        .with_special(false, true);
    let encoded = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
    let hidden_last = encoded.hidden.shape().last().copied().unwrap_or(0);
    if hidden_last != expected_hidden_dim {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("Qwen3-VL hidden_dim {hidden_last} != expected {expected_hidden_dim}"),
        });
    }
    let tags = h3_token_tags_from_token_kinds(&encoded.meta.kinds);
    Ok((encoded.hidden, encoded.meta.token_count, tags))
}

pub(crate) async fn resolve_adaln_source(
    req: &mut Request<'_>,
    dit_cfg: &MinimaxH3Config,
    static_src: Option<&H3AdalnSource>,
    req_t: &[f32],
    req_pairs: &[(f32, u8)],
) -> AuthorResult<H3AdalnSource> {
    if let Some(src) = static_src {
        return Ok(src.clone());
    }
    let pre = PrecomputedAdalnTables::compute_on_request(req, "model", dit_cfg, req_t, req_pairs, DType::Bf16).await?;
    Ok(H3AdalnSource::Precomputed(pre))
}

pub(crate) fn push_text_tag_segments(
    segments: &mut Vec<H3PackedSegment>,
    token_tags: &[u8],
    text_len: usize,
    max_tag: u8,
) -> AuthorResult<()> {
    if text_len == 0 || token_tags.len() < text_len {
        return Err(AuthorError::InvalidShape {
            op: "push_text_tag_segments".into(),
            detail: format!("invalid text_len={text_len} for {} tags", token_tags.len()),
        });
    }
    for (idx, &tag) in token_tags[..text_len].iter().enumerate() {
        if tag > max_tag {
            return Err(invalid_op("push_text_tag_segments", format!("invalid token tag {tag} (max {max_tag})")));
        }
        if let Some(last) = segments.last_mut().filter(|s| s.tag == tag && s.start + s.len == idx) {
            last.len += 1;
        } else {
            segments.push(H3PackedSegment { start: idx, len: 1, t_slot: 0, tag });
        }
    }
    Ok(())
}

pub(crate) fn resolve_image_attn_and_seed(
    req: &Request<'_>,
    dit_lane: QuantLane,
    base_seed: u64,
    noise_domain: &str,
    references: &[ResolvedImageRef],
) -> AuthorResult<(AttentionPolicy, u64)> {
    let attn_policy = req.attention_policy(AttentionPolicyRequest::Workload {
        workload: ModelWorkload::ImageDit,
        quant_lane: dit_lane,
        override_backend: None,
    })?;
    let digests: Vec<String> = references.iter().map(|r| r.digest.clone()).collect();
    Ok((attn_policy, reference_conditioned_seed(base_seed, noise_domain, &digests)))
}

// ============================================================================
// Shared Step-Boundary Checkpoint Codec (`cr-497`) for H3 Image DiTs
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum H3ImageCheckpointKind {
    MinimaxH3Image,
    PH3Image,
}

impl H3ImageCheckpointKind {
    pub(crate) const fn checkpoint_kind(self) -> &'static str {
        match self {
            Self::MinimaxH3Image => "minimax-h3-image",
            Self::PH3Image => "p-h3-image",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct H3ImageResumeMeta {
    pub(crate) first_step: usize,
    pub(crate) target_width: u32,
    pub(crate) target_height: u32,
    pub(crate) target_lat_h: u32,
    pub(crate) target_lat_w: u32,
    pub(crate) text_len: usize,
    pub(crate) cond_len: usize,
    pub(crate) token_tags: Vec<u8>,
    pub(crate) ref_grids: Vec<(u32, u32)>,
}

pub(crate) struct H3ImageResumeState {
    pub(crate) next_step: usize,
    pub(crate) meta: H3ImageResumeMeta,
    pub(crate) state: HostTensor,
    pub(crate) refined_text: HostTensor,
    pub(crate) cond_rows: Option<HostTensor>,
    pub(crate) latent_blend: Option<FlowOutpaintHost>,
    pub(crate) outpaint_mask: Option<Vec<u8>>,
    pub(crate) edit_source: Option<SourceImage>,
}

pub(crate) struct H3ImagePausedState {
    pub(crate) next_step: usize,
    pub(crate) total_steps: usize,
    pub(crate) state: HostTensor,
    pub(crate) refined_text: HostTensor,
    pub(crate) cond_rows: Option<HostTensor>,
    pub(crate) latent_blend: Option<FlowOutpaintHost>,
}

fn build_h3_image_checkpoint_writer(
    kind: H3ImageCheckpointKind,
    paused: H3ImagePausedState,
    meta: H3ImageResumeMeta,
    outpaint_mask: Option<&[u8]>,
    edit_source: Option<&SourceImage>,
) -> AuthorResult<StepCheckpointWriter<H3ImageResumeMeta>> {
    let mut w = StepCheckpointWriter::new(
        kind.checkpoint_kind(),
        paused.next_step,
        paused.total_steps,
        meta,
    );
    w.push_host_tensor("state", paused.state)?;
    w.push_host_tensor("refined_text", paused.refined_text)?;
    w.push_opt_host_tensor("cond_rows", paused.cond_rows)?;
    w.push_flow_outpaint_host(paused.latent_blend)?;
    w.push_outpaint_artifacts(outpaint_mask, edit_source)?;
    Ok(w)
}

pub(crate) fn finish_h3_image_paused(
    req: &mut Request<'_>,
    kind: H3ImageCheckpointKind,
    paused: H3ImagePausedState,
    meta: H3ImageResumeMeta,
    outpaint_mask: Option<&[u8]>,
    edit_source: Option<&SourceImage>,
) -> AuthorResult<Infallible> {
    build_h3_image_checkpoint_writer(kind, paused, meta, outpaint_mask, edit_source)?
        .finish_paused(req)
}

pub(crate) struct H3ImageResumeExpect<'a> {
    pub(crate) op: &'a str,
    pub(crate) expected_first_step: usize,
    pub(crate) expected_total_steps: usize,
    pub(crate) expected_ref_count: usize,
    pub(crate) max_pictures: usize,
    pub(crate) ratio: u32,
    pub(crate) vae_grid: u32,
    pub(crate) norm_width: u32,
    pub(crate) norm_height: u32,
    pub(crate) can_inherit_canvas: bool,
    pub(crate) min_side: u32,
    pub(crate) max_side: u32,
    pub(crate) max_megapixels: f64,
    pub(crate) hidden_size: usize,
    pub(crate) patch_dim: usize,
    pub(crate) max_token_tag: u8,
    pub(crate) mode: H3ImageSampleMode,
    pub(crate) allow_latent_blend: bool,
    pub(crate) allow_outpaint_artifacts: bool,
}

/// Fail-closed decode + validation of an H3 image step checkpoint against the current request
/// layout and model config BEFORE any GPU tensor import or packed-layout allocation (`cr-497`).
pub(crate) fn decode_h3_image_resume_checkpoint(
    raw: &[u8],
    kind: H3ImageCheckpointKind,
    expect: &H3ImageResumeExpect<'_>,
) -> AuthorResult<(H3ImageResumeState, u32, u32)> {
    let op = expect.op;
    let mut ckpt = StepCheckpointReader::<H3ImageResumeMeta>::open(
        raw,
        kind.checkpoint_kind(),
        expect.expected_total_steps,
    )?;
    if ckpt.meta.first_step != expect.expected_first_step {
        return Err(invalid_op(op, format!("checkpoint first_step {} != expected {}", ckpt.meta.first_step, expect.expected_first_step)));
    }
    let (tw, th) = (ckpt.meta.target_width, ckpt.meta.target_height);
    if !expect.can_inherit_canvas {
        if tw != expect.norm_width || th != expect.norm_height {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint canvas {tw}x{th} != request canvas {}x{} (canvas inheritance inactive)",
                    expect.norm_width, expect.norm_height
                ),
            });
        }
    } else {
        if tw < expect.min_side
            || tw > expect.max_side
            || th < expect.min_side
            || th > expect.max_side
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint canvas {tw}x{th} outside allowed side bounds [{}..={}]",
                    expect.min_side, expect.max_side
                ),
            });
        }
        if expect.vae_grid == 0
            || !tw.is_multiple_of(expect.vae_grid)
            || !th.is_multiple_of(expect.vae_grid)
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!("checkpoint canvas {tw}x{th} not aligned to vae_grid {}", expect.vae_grid),
            });
        }
        let pixels = u64::from(tw)
            .checked_mul(u64::from(th))
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op.into(),
                detail: format!("checkpoint canvas {tw}x{th} overflows pixel count"),
            })?;
        let max_pixels = ((expect.max_megapixels * 1_048_576.0).ceil() as u64)
            .saturating_add(u64::from(expect.max_side).saturating_mul(u64::from(expect.vae_grid)));
        if pixels > max_pixels {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!("checkpoint canvas {tw}x{th} ({pixels} px) exceeds max {max_pixels} px"),
            });
        }
    }
    if expect.ratio == 0 || !tw.is_multiple_of(expect.ratio) || !th.is_multiple_of(expect.ratio) {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("checkpoint canvas {tw}x{th} not divisible by VAE ratio {}", expect.ratio),
        });
    }
    let (lat_h, lat_w) = validate_even_latent_grid(tw, th, expect.ratio, op)?;
    if (lat_h, lat_w) != (ckpt.meta.target_lat_h, ckpt.meta.target_lat_w) {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint latent grid {}x{} != derived {lat_h}x{lat_w}",
                ckpt.meta.target_lat_h, ckpt.meta.target_lat_w
            ),
        });
    }
    let target_rows = checked_grid_area(lat_h / 2, lat_w / 2, op)?;
    let ref_rows = validate_ref_grids_tokens(
        &ckpt.meta.ref_grids, expect.expected_ref_count, expect.max_pictures, 2, 1, op,
    )?;
    if ref_rows != ckpt.meta.cond_len {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("checkpoint cond_len {} != summed ref_grids rows {ref_rows}", ckpt.meta.cond_len),
        });
    }
    if ckpt.meta.text_len == 0
        || ckpt.meta.token_tags.len() != ckpt.meta.text_len
        || ckpt.meta.token_tags.iter().any(|&t| t > expect.max_token_tag)
    {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint invalid text_len={} / token_tags len {} (max tag {})",
                ckpt.meta.text_len,
                ckpt.meta.token_tags.len(),
                expect.max_token_tag
            ),
        });
    }
    let v_elems = target_rows
        .checked_mul(expect.patch_dim)
        .ok_or_else(|| AuthorError::InvalidShape {
            op: op.into(),
            detail: "checkpoint target video elements overflow usize".into(),
        })?;
    let expected_state_shape: Vec<usize> = match expect.mode {
        H3ImageSampleMode::PddSingle { .. } => vec![target_rows, expect.patch_dim],
        H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
            let total_elems = audio_rows
                .checked_mul(audio_dim)
                .and_then(|a| v_elems.checked_add(a))
                .ok_or_else(|| AuthorError::InvalidShape {
                    op: op.into(),
                    detail: "checkpoint coupled state elements overflow usize".into(),
                })?;
            vec![total_elems]
        }
    };
    let text_len = ckpt.meta.text_len;
    let cond_len = ckpt.meta.cond_len;
    let state = ckpt.take_host_tensor("state", &expected_state_shape, TensorDtypeCheck::Exact(DType::F32))?;
    let refined_text =
        ckpt.take_host_tensor("refined_text", &[text_len, expect.hidden_size], TensorDtypeCheck::AnyFloat)?;
    let cond_rows = (cond_len > 0)
        .then(|| ckpt.take_host_tensor("cond_rows", &[cond_len, expect.patch_dim], TensorDtypeCheck::Exact(DType::F32)))
        .transpose()?;
    let latent_blend =
        ckpt.take_flow_outpaint_host(target_rows, expect.patch_dim, expect.allow_latent_blend)?;
    let (outpaint_mask, edit_source) =
        ckpt.take_outpaint_artifacts(tw, th, expect.allow_outpaint_artifacts)?;
    let next_step = ckpt.next_step;
    let meta = ckpt.finish()?;
    Ok((
        H3ImageResumeState {
            next_step,
            meta,
            state,
            refined_text,
            cond_rows,
            latent_blend,
            outpaint_mask,
            edit_source,
        },
        lat_h,
        lat_w,
    ))
}

// ============================================================================
// Shared High-Level `req.sample_resumable(...)` H3 Image Denoising Driver
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum H3ImageSampleMode {
    /// `minimax-h3-image`: single `[target_len, patch_dim]` state with per-step FP32 PDD heads.
    PddSingle { has_dynamic_heads: bool },
    /// `p-h3-image`: coupled 1D `[target_len * patch_dim + audio_rows * audio_dim]` state.
    CoupledAudio { audio_rows: usize, audio_dim: usize },
}

pub(crate) enum H3ImageSampleInput {
    Fresh {
        cond_rows_f32: Option<Vec<f32>>,
        target_rows_f32: Vec<f32>,
        dummy_audio_f32: Option<Vec<f32>>,
        /// Optional `(z_orig_rows_f32, keep_weights_f32)` for rectified-flow early-step outpaint.
        latent_outpaint: Option<(Vec<f32>, Vec<f32>)>,
    },
    Resumed {
        start_step: usize,
        state: HostTensor,
        cond_rows: Option<HostTensor>,
        latent_blend: Option<(HostTensor, HostTensor, HostTensor)>,
    },
}

pub(crate) enum H3ImageSampleOutcome {
    Completed(Vec<f32>),
    Paused(H3ImagePausedState),
}

pub(crate) struct H3ImageSampleParams<'a> {
    pub(crate) dit_cfg: &'a MinimaxH3Config,
    pub(crate) adaln_source: &'a H3AdalnSource,
    pub(crate) segments: &'a [H3PackedSegment],
    pub(crate) step_slot_timesteps: &'a [Vec<f32>],
    pub(crate) step_norm_timesteps: &'a [Vec<f32>],
    pub(crate) sigmas: &'a [f32],
    pub(crate) pdd_heads: Option<&'a [(HostTensor, HostTensor)]>,
    pub(crate) position_ids: &'a [[f64; 3]],
    pub(crate) text_len: usize,
    pub(crate) cond_len: usize,
    pub(crate) target_len: usize,
    pub(crate) total_tokens: usize,
    pub(crate) attn_policy: &'a AttentionPolicy,
    pub(crate) outlier_key_blocks: &'a [bool],
    pub(crate) mode: H3ImageSampleMode,
}

/// Build an increasing data-ward rectified-flow `Grid::Times` [`Sampler`] (`t = 1 - sigma`,
/// `dt = t_{k+1} - t_k == sigma_k - sigma_{k+1}` bit-for-bit) with pre-uploaded per-step AdaLN
/// and optional PDD head tensor tables (`0 B` H2D per step, 1× compiled graph when dense).
pub(crate) fn build_h3_times_sampler(
    sigmas: &[f32],
    adaln_steps: Vec<(HostTensor, HostTensor)>,
    pdd_heads: Option<&[(HostTensor, HostTensor)]>,
) -> AuthorResult<Sampler> {
    let times: Vec<f32> = sigmas.iter().map(|&s| 1.0_f32 - s).collect();
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::Times { t: times, increasing: true },
        PredictionKind::Velocity,
    )?;
    let (blk_adalns, norm_adalns): (Vec<_>, Vec<_>) = adaln_steps.into_iter().unzip();
    sampler = sampler.with_tensor_table("adaln", blk_adalns)?.with_tensor_table("norm_out", norm_adalns)?;
    if let Some(heads) = pdd_heads && !heads.is_empty() {
        let (head_ws, head_bs): (Vec<_>, Vec<_>) = heads.iter().cloned().unzip();
        sampler = sampler.with_tensor_table("pdd_head_w", head_ws)?.with_tensor_table("pdd_head_b", head_bs)?;
    }
    Ok(sampler)
}

#[inline]
fn cast_if_needed<'g>(ops: &Ops<'g>, v: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
    if ops.dtype(v)? != target { ops.cast(v, target) } else { Ok(v) }
}

#[allow(clippy::too_many_arguments)]
fn modulate_h3_norm_out<'g>(
    ops: &Ops<'g>,
    hidden: Value<'g>,
    offset: usize,
    len: usize,
    norm_out_step: Value<'g>,
    norm_row_idx: usize,
    h: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let row = ops.reshape(ops.slice(norm_out_step, 0, norm_row_idx, 1)?, [2, h])?;
    let (sh, sc) = (ops.slice(row, 0, 0, 1)?, ops.slice(row, 0, 1, 1)?);
    let seg_h = ops.reshape(ops.slice(hidden, 0, offset, len)?, [1, len, h])?;
    ops.reshape(
        ops.modulate(
            seg_h,
            &Mod { shift: Some(sh), scale: sc, rows: Rows::PerBatch },
            Norm::rms(NormWeight::Plain("norm_out.norm")),
            eps,
        )?,
        [len, h],
    )
}

/// Execute the full on-device H3 image denoising loop strictly through resumable
/// [`Request::sample_resumable`], returning either denoised target patch rows
/// (`[target_len * patch_dim]` in `f32`) or the compact step-boundary pause state (`cr-497`).
pub(crate) async fn sample_h3_image_dit<'r>(
    req: &mut Request<'r>,
    refined_text: &Tensor<'r>,
    input: H3ImageSampleInput,
    params: &H3ImageSampleParams<'_>,
) -> AuthorResult<H3ImageSampleOutcome> {
    req.stage("denoising");

    let (h_dim, patch_dim) = (params.dit_cfg.hidden_size as usize, params.dit_cfg.video_patch_dim() as usize);
    let num_steps = params.step_slot_timesteps.len();
    let step_adalns = params
        .step_slot_timesteps
        .iter()
        .zip(params.step_norm_timesteps.iter())
        .map(|(slot_ts, norm_ts)| {
            params
                .adaln_source
                .pack_step_tensors(params.dit_cfg.num_layers, h_dim, params.segments, slot_ts, norm_ts, DType::Bf16)
                .map_err(|e| invalid_op("pack_step_tensors", e))
        })
        .collect::<AuthorResult<Vec<_>>>()?;
    let sampler = build_h3_times_sampler(params.sigmas, step_adalns, params.pdd_heads)?;

    let (cos_f32, sin_f32) = build_h3_rope_tables(
        params.position_ids, params.dit_cfg.rope_freq_dim, params.dit_cfg.rope_theta,
    );
    let half = params.dit_cfg.rotary_dim() / 2;
    let cos_dev = req.import(HostTensor::from_f32(&cos_f32, vec![params.total_tokens, half])?).await?;
    let sin_dev = req.import(HostTensor::from_f32(&sin_f32, vec![params.total_tokens, half])?).await?;

    let v_elems = params.target_len * patch_dim;
    let (start_step, cond_dev, init_latent, sampler, latent_blend) = match input {
        H3ImageSampleInput::Fresh {
            cond_rows_f32,
            target_rows_f32,
            dummy_audio_f32,
            latent_outpaint,
        } => {
            let cond_dev = match cond_rows_f32.as_deref().filter(|_| params.cond_len > 0) {
                Some(rows) => {
                    Some(req.import(HostTensor::from_f32(rows, vec![params.cond_len, patch_dim])?).await?)
                }
                None => None,
            };
            let init_latent = match params.mode {
                H3ImageSampleMode::PddSingle { .. } => {
                    req.import(HostTensor::from_f32(&target_rows_f32, vec![params.target_len, patch_dim])?).await?
                }
                H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
                    let a_elems = audio_rows * audio_dim;
                    let audio = dummy_audio_f32.as_deref().ok_or_else(|| {
                        invalid_op("sample_h3_image_dit", "CoupledAudio requires dummy_audio_f32")
                    })?;
                    if target_rows_f32.len() != v_elems || audio.len() != a_elems {
                        return Err(AuthorError::InvalidShape {
                            op: "sample_h3_image_dit".into(),
                            detail: format!(
                                "coupled init len mismatch: video {}!={v_elems}, audio {}!={a_elems}",
                                target_rows_f32.len(),
                                audio.len()
                            ),
                        });
                    }
                    let mut flat = Vec::with_capacity(v_elems + a_elems);
                    flat.extend_from_slice(&target_rows_f32);
                    flat.extend_from_slice(audio);
                    req.import(HostTensor::from_f32(&flat, vec![v_elems + a_elems])?).await?
                }
            };
            let (sampler, latent_blend) = if matches!(params.mode, H3ImageSampleMode::PddSingle { .. })
                && let Some((z0, kw)) = latent_outpaint.as_ref()
            {
                prepare_flow_outpaint_from_host(
                    req, sampler, z0, &init_latent, kw, params.target_len, patch_dim, true,
                )
                .await?
            } else {
                (sampler, None)
            };
            (0usize, cond_dev, init_latent, sampler, latent_blend)
        }
        H3ImageSampleInput::Resumed {
            start_step,
            state,
            cond_rows,
            latent_blend,
        } => {
            let op = "sample_h3_image_dit::resume";
            if start_step == 0 || start_step >= sampler.num_steps() {
                return Err(invalid_op(
                    op,
                    format!("resumed start_step {start_step} outside 1..{}", sampler.num_steps()),
                ));
            }
            let expected_state: Vec<usize> = match params.mode {
                H3ImageSampleMode::PddSingle { .. } => vec![params.target_len, patch_dim],
                H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
                    vec![v_elems + audio_rows * audio_dim]
                }
            };
            expect_tensor(&state, &expected_state, TensorDtypeCheck::Exact(DType::F32), op, "state")?;
            let cond_dev = match (params.cond_len > 0, cond_rows) {
                (true, Some(ht)) => {
                    expect_tensor(&ht, &[params.cond_len, patch_dim], TensorDtypeCheck::Exact(DType::F32), op, "cond_rows")?;
                    Some(req.import(ht).await?)
                }
                (false, None) => None,
                _ => return Err(invalid_op(op, format!("inconsistent cond_rows for cond_len={}", params.cond_len))),
            };
            let init_latent = req.import(state).await?;
            let (sampler, latent_blend) = match latent_blend {
                Some(blend) => {
                    if !matches!(params.mode, H3ImageSampleMode::PddSingle { .. }) {
                        return Err(invalid_op(op, "latent_blend checkpoint only valid for PddSingle mode"));
                    }
                    expect_flow_outpaint_host(&blend, params.target_len, patch_dim, op)?;
                    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
                    let sampler = attach_flow_outpaint_tables(sampler, &steps_vec, true)?;
                    let (z0, eps0, kw) = blend;
                    (sampler, Some((req.import(z0).await?, req.import(eps0).await?, req.import(kw).await?)))
                }
                None => (sampler, None),
            };
            (start_step, cond_dev, init_latent, sampler, latent_blend)
        }
    };

    let cond = (&cond_dev, refined_text, &cos_dev, &sin_dev, &latent_blend);
    let sample_outcome = req
        .sample_resumable(
            init_latent,
            start_step,
            &sampler,
            &cond,
            |ops, cur_x, st, (cond_v, txt_v, cos_v, sin_v, lb)| {
                let (adaln_step, norm_out_step) = (st.tensor("adaln")?, st.tensor("norm_out")?);
                let act_dtype = ops.dtype(adaln_step)?;
                let step_idx = if params.attn_policy.backend.is_sparse() { st.index() } else { 0 };
                let spec = H3DitBlockSpec {
                    segments: params.segments.to_vec(),
                    step_idx,
                    total_steps: num_steps,
                    global_seq_len: params.total_tokens,
                    protected_prefix: params.text_len + params.cond_len,
                    attn_policy: params.attn_policy.clone(),
                    outlier_key_blocks: params.outlier_key_blocks.to_vec(),
                    sequence_parallel: false,
                    ff_stripes: 1,
                    fold_norm_weights: false,
                };

                let (v_x, audio_in) = match params.mode {
                    H3ImageSampleMode::PddSingle { .. } => (cur_x, None),
                    H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
                        let v = ops.reshape(ops.slice(cur_x, 0, 0, v_elems)?, [params.target_len, patch_dim])?;
                        let a = ops.reshape(ops.slice(cur_x, 0, v_elems, audio_rows * audio_dim)?, [audio_rows, audio_dim])?;
                        (v, Some((a, audio_rows, audio_dim)))
                    }
                };

                let mut packed_parts = Vec::with_capacity(4);
                if params.text_len > 0 {
                    packed_parts.push(cast_if_needed(ops, txt_v, act_dtype)?);
                }
                if let Some(cv) = cond_v && params.cond_len > 0 {
                    let c_h = linear_auto_cast(ops, "proj_in", cv, h_dim, BiasMode::Required)?;
                    packed_parts.push(cast_if_needed(ops, c_h, act_dtype)?);
                }
                let prefix_rows = packed_parts
                    .iter()
                    .try_fold(0usize, |acc, &v| Ok::<_, AuthorError>(acc + ops.shape(v)?[0]))?;
                let video_offset = if let Some((a_x, audio_rows, _)) = audio_in {
                    let a_h = linear_auto_cast(ops, "audio_proj_in", a_x, h_dim, BiasMode::Required)?;
                    packed_parts.push(cast_if_needed(ops, a_h, act_dtype)?);
                    prefix_rows + audio_rows
                } else {
                    prefix_rows
                };
                let v_h = linear_auto_cast(ops, "proj_in", v_x, h_dim, BiasMode::Required)?;
                packed_parts.push(cast_if_needed(ops, v_h, act_dtype)?);

                let packed_in = if packed_parts.len() == 1 { packed_parts[0] } else { ops.concat(&packed_parts, 0)? };
                let hidden = forward_h3_dit_blocks(ops, params.dit_cfg, &spec, packed_in, adaln_step, cos_v, sin_v)?;
                let v_norm = modulate_h3_norm_out(
                    ops, hidden, video_offset, params.target_len, norm_out_step, 0, h_dim, params.dit_cfg.final_norm_eps,
                )?;

                match params.mode {
                    H3ImageSampleMode::PddSingle { has_dynamic_heads } => {
                        let v_pred = if has_dynamic_heads {
                            dynamic_linear_f32(ops, v_norm, st.tensor("pdd_head_w")?, st.tensor("pdd_head_b")?)?
                        } else {
                            let pred = linear_auto_cast(
                                ops, &format!("pdd_proj_out.{}", st.index()), v_norm, patch_dim, BiasMode::Required,
                            )?;
                            cast_if_needed(ops, pred, DType::F32)?
                        };
                        apply_flow_outpaint_velocity(ops, v_pred, v_x, st, lb)
                    }
                    H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
                        let v_pred = cast_if_needed(
                            ops, linear_auto_cast(ops, "proj_out", v_norm, patch_dim, BiasMode::Required)?, DType::F32,
                        )?;
                        let a_norm = modulate_h3_norm_out(
                            ops, hidden, prefix_rows, audio_rows, norm_out_step, 1, h_dim, params.dit_cfg.final_norm_eps,
                        )?;
                        let a_pred = cast_if_needed(
                            ops, linear_auto_cast(ops, "audio_proj_out", a_norm, audio_dim, BiasMode::Required)?, DType::F32,
                        )?;
                        ops.concat(&[ops.reshape(v_pred, [v_elems])?, ops.reshape(a_pred, [audio_rows * audio_dim])?], 0)
                    }
                }
            },
        )
        .await?;

    match sample_outcome {
        SampleOutcome::Completed(final_latent) => {
            let mut denoised_rows = req.readback(&final_latent).await?.to_f32()?;
            if matches!(params.mode, H3ImageSampleMode::CoupledAudio { .. }) {
                denoised_rows.truncate(v_elems);
            }
            req.check_cancelled()?;
            Ok(H3ImageSampleOutcome::Completed(denoised_rows))
        }
        SampleOutcome::Paused {
            state_tensors,
            next_step,
            total_steps,
        } => {
            let cur_state = state_tensors.into_iter().next().ok_or_else(|| {
                invalid_op("sample_h3_image_dit::pause", "paused sampler returned empty state_tensors")
            })?;
            let state_ht = req.readback(&cur_state).await?;
            let refined_text_ht = req.readback(refined_text).await?;
            let cond_rows_ht = match cond_dev.as_ref() {
                Some(cd) => Some(req.readback(cd).await?),
                None => None,
            };
            let latent_blend_ht = match latent_blend.as_ref() {
                Some((z0, eps0, kw)) => Some((
                    req.readback(z0).await?,
                    req.readback(eps0).await?,
                    req.readback(kw).await?,
                )),
                None => None,
            };
            Ok(H3ImageSampleOutcome::Paused(H3ImagePausedState {
                next_step,
                total_steps,
                state: state_ht,
                refined_text: refined_text_ht,
                cond_rows: cond_rows_ht,
                latent_blend: latent_blend_ht,
            }))
        }
    }
}

// ============================================================================
// Shared Post-Denoise VAE Decode + OOM Retry + Edit Preserve + Output Encode
// ============================================================================

pub(crate) struct H3ImageDecodeSpec<'a> {
    pub(crate) dec_cfg: &'a H3ViTDecoderConfig,
    pub(crate) vae_decoder_dtype: DType,
    pub(crate) latent_shape: &'a [usize],
    pub(crate) relieve_bytes: u64,
    pub(crate) pre_relieve_if_tight: bool,
    pub(crate) decode_op_name: &'a str,
    pub(crate) output_tap_name: &'a str,
    pub(crate) output_format: ImageFormat,
}

pub(crate) async fn decode_and_finish_h3_image(
    req: &mut Request<'_>,
    latent: &[f32],
    raw_edit_source: Option<&SourceImage>,
    outpaint_mask: Option<&[u8]>,
    spec: &H3ImageDecodeSpec<'_>,
) -> AuthorResult<Image> {
    req.stage("decoding");
    let mut cur_free = req.memory_phase(MemoryPhase::Inspect).free_vram_bytes;
    if spec.pre_relieve_if_tight && cur_free > 0 && cur_free < spec.relieve_bytes {
        cur_free = req
            .memory_phase(MemoryPhase::PreDecode {
                min_free_bytes: spec.relieve_bytes,
                aggressive: false,
            })
            .free_vram_bytes;
    }
    let chunk = match decode_h3_vit_image_rgb8(
        req, VAE_DECODER_SLOT, spec.dec_cfg, latent, spec.latent_shape, spec.vae_decoder_dtype, true, cur_free,
    )
    .await
    .map_err(|e| e.into_author_error(spec.decode_op_name))
    {
        Ok(c) => c,
        Err(err) if err.is_oom() && req.check_cancelled().is_ok() => {
            let retry_free = req
                .memory_phase(MemoryPhase::PreDecode {
                    min_free_bytes: spec.relieve_bytes,
                    aggressive: true,
                })
                .free_vram_bytes;
            decode_h3_vit_image_rgb8(
                req, VAE_DECODER_SLOT, spec.dec_cfg, latent, spec.latent_shape, spec.vae_decoder_dtype, true, retry_free,
            )
            .await
            .map_err(|e| e.into_author_error(spec.decode_op_name))?
        }
        Err(other) => return Err(other),
    };

    let (out_w, out_h) = (chunk.width as u32, chunk.height as u32);
    let rgb = if let (Some(src), Some(mask)) = (raw_edit_source, outpaint_mask) {
        preserve_unchanged_rgb8_masked(
            src, Some(mask), &chunk.data, out_w as usize, out_h as usize, &KeepUnchangedConfig::default(),
        )
        .map_err(|e| invalid_op("preserve_unchanged_rgb8_masked", e))?
        .0
    } else {
        chunk.data
    };
    if req.tap_enabled() {
        let sample: Vec<f32> = rgb.iter().take(4096).map(|&b| f32::from(b) / 255.0).collect();
        req.tap_host_f32(spec.output_tap_name, None, vec![out_h as usize, out_w as usize, 3], &sample);
    }
    let encode_cfg = match spec.output_format {
        ImageFormat::Png => ImageEncode::png(),
        ImageFormat::Webp | ImageFormat::Jpeg => ImageEncode::webp(),
    };
    req.image_from_host(HostImage::from_rgb8(out_w, out_h, rgb)?, &encode_cfg).await
}

pub(crate) fn unpatchify_h3_target_rows(
    denoised_rows: &[f32],
    target_lat_h: u32,
    target_lat_w: u32,
) -> AuthorResult<Vec<f32>> {
    unpatchify_h3_image_rows(denoised_rows, target_lat_h, target_lat_w)
        .map_err(|e| invalid_op("unpatchify_h3_image_rows", e))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::author::CheckpointWeightStore;
    use strassen_model::{HostAuthorSession, LocalRunHarness};

    use super::*;
    use crate::image_h3::{H3_IMAGE_STEPS, h3_image_sigmas_f32, h3_image_timesteps};
    use crate::p_h3_image::{PH3_IMAGE_STEPS, ph3_image_sigmas_f32};

    fn dummy_pairs(steps: usize, w_shape: [usize; 2], b_shape: [usize; 1]) -> Vec<(HostTensor, HostTensor)> {
        (0..steps)
            .map(|s| {
                let v = (s + 1) as f32;
                (
                    HostTensor::from_f32(&vec![v; w_shape[0] * w_shape[1]], w_shape).unwrap(),
                    HostTensor::from_f32(&vec![v; b_shape[0]], b_shape).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn h3_image_and_ph3_times_samplers_match_sigma_dt_and_run_req_sample_bit_exact() {
        let (h3_sigs, h3_ts) = (h3_image_sigmas_f32(), h3_image_timesteps());
        let heads = dummy_pairs(H3_IMAGE_STEPS, [2, 2], [2]);
        let h3_sampler = build_h3_times_sampler(&h3_sigs, dummy_pairs(H3_IMAGE_STEPS, [2, 2], [2]), Some(&heads)).unwrap();
        for (i, st) in h3_sampler.steps().enumerate() {
            assert_eq!(st.dt().to_bits(), (h3_sigs[i] - h3_sigs[i + 1]).to_bits());
            assert_eq!(st.timestep().to_bits(), h3_ts[i].to_bits());
        }

        let ph3_sigs = ph3_image_sigmas_f32();
        for first_step in [0usize, 3] {
            let steps = PH3_IMAGE_STEPS - first_step;
            let s = build_h3_times_sampler(&ph3_sigs[first_step..], dummy_pairs(steps, [2, 2], [2]), None).unwrap();
            for (rel, st) in s.steps().enumerate() {
                assert_eq!(st.dt().to_bits(), (ph3_sigs[first_step + rel] - ph3_sigs[first_step + rel + 1]).to_bits());
            }
        }

        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), Arc::new(CheckpointWeightStore::new())).unwrap();
        let mut env = harness.env();

        let single_out = host
            .run_request(&mut env, H3_IMAGE_STEPS, move |req| {
                Box::pin(async move {
                    let x0 = req.import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2])?).await?;
                    let fin = req
                        .sample(x0, &h3_sampler, &(), |_ops, _cur, st, ()| {
                            let _ = (st.tensor("norm_out")?, st.tensor("pdd_head_w")?, st.tensor("pdd_head_b")?);
                            st.tensor("adaln")
                        })
                        .await?;
                    req.readback(&fin).await
                })
            })
            .unwrap()
            .to_f32()
            .unwrap();
        let mut expected = [1.0_f32, 2.0, 3.0, 4.0];
        for i in 0..H3_IMAGE_STEPS {
            let dt = h3_sigs[i] - h3_sigs[i + 1];
            for slot in &mut expected {
                *slot += dt * ((i + 1) as f32);
            }
        }
        assert_eq!(single_out, expected);

        let coupled_sampler = build_h3_times_sampler(&ph3_sigs[5..], dummy_pairs(PH3_IMAGE_STEPS - 5, [2, 2], [2]), None).unwrap();
        let coupled_out = host
            .run_request(&mut env, PH3_IMAGE_STEPS - 5, move |req| {
                Box::pin(async move {
                    let flat0 = req.import(HostTensor::from_f32(&[1.0, -2.0, 3.0, -4.0, 0.5, -0.5], [6])?).await?;
                    let fin = req
                        .sample(flat0, &coupled_sampler, &(), |ops, cur, st, ()| {
                            let _ = (st.tensor("adaln")?, st.tensor("norm_out")?);
                            let v = ops.reshape(ops.slice(cur, 0, 0, 4)?, [2, 2])?;
                            let a = ops.reshape(ops.slice(cur, 0, 4, 2)?, [1, 2])?;
                            ops.concat(&[ops.reshape(v, [4])?, ops.reshape(a, [2])?], 0)
                        })
                        .await?;
                    req.readback(&fin).await
                })
            })
            .unwrap()
            .to_f32()
            .unwrap();
        let mut expected_c = [1.0_f32, -2.0, 3.0, -4.0, 0.5, -0.5];
        for i in 5..PH3_IMAGE_STEPS {
            let dt = ph3_sigs[i] - ph3_sigs[i + 1];
            for slot in &mut expected_c {
                *slot += dt * *slot;
            }
        }
        assert_eq!(coupled_out, expected_c);
    }

    #[test]
    fn h3_image_step_checkpoint_roundtrips_minimax_and_ph3_and_rejects_mismatch() {
        let state = HostTensor::from_f32(&[0.5_f32, -0.25, 1.0, -1.5, 0.2, 0.3, -0.4, 0.8], [2, 4]).unwrap();
        let text = HostTensor::from_f32_as(&[0.25_f32; 16], [2, 8], DType::Bf16).unwrap();
        let cond = HostTensor::from_f32(&[0.75_f32; 8], [2, 4]).unwrap();
        let z0 = HostTensor::from_f32(&[0.1_f32; 8], [2, 4]).unwrap();
        let eps0 = HostTensor::from_f32(&[-0.2_f32; 8], [2, 4]).unwrap();
        let kw = HostTensor::from_f32(&[1.0_f32, 0.0], [2, 1]).unwrap();
        let valid_mask = vec![255u8; 64 * 32];
        let valid_src = SourceImage::rgb8(64, 32, vec![77u8; 64 * 32 * 3]).unwrap();

        let base_meta = H3ImageResumeMeta {
            first_step: 0,
            target_width: 64,
            target_height: 32,
            target_lat_h: 2,
            target_lat_w: 4,
            text_len: 2,
            cond_len: 2,
            token_tags: vec![1, 0],
            ref_grids: vec![(2, 4)],
        };
        let base_expect = |can_inherit_canvas: bool, allow_outpaint: bool| H3ImageResumeExpect {
            op: "test::resume",
            expected_first_step: 0,
            expected_total_steps: 6,
            expected_ref_count: 1,
            max_pictures: 16,
            ratio: 16,
            vae_grid: 32,
            norm_width: 64,
            norm_height: 32,
            can_inherit_canvas,
            min_side: 32,
            max_side: 8192,
            max_megapixels: 20.0,
            hidden_size: 8,
            patch_dim: 4,
            max_token_tag: 1,
            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
            allow_latent_blend: true,
            allow_outpaint_artifacts: allow_outpaint,
        };

        let raw_h3 = build_h3_image_checkpoint_writer(
            H3ImageCheckpointKind::MinimaxH3Image,
            H3ImagePausedState {
                next_step: 2,
                total_steps: 6,
                state: state.clone(),
                refined_text: text.clone(),
                cond_rows: Some(cond.clone()),
                latent_blend: Some((z0.clone(), eps0.clone(), kw.clone())),
            },
            base_meta.clone(),
            Some(&valid_mask),
            Some(&valid_src),
        )
        .unwrap()
        .finish()
        .unwrap();
        let (dec_h3, lat_h, lat_w) = decode_h3_image_resume_checkpoint(
            &raw_h3, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, true),
        )
        .unwrap();
        assert_eq!((lat_h, lat_w), (2, 4));
        assert_eq!((dec_h3.next_step, dec_h3.meta.first_step), (2, 0));
        assert_eq!(dec_h3.meta.token_tags, vec![1, 0]);
        assert_eq!(dec_h3.state, state);
        assert_eq!(dec_h3.refined_text, text);
        assert_eq!(dec_h3.cond_rows.as_ref(), Some(&cond));
        assert_eq!(dec_h3.latent_blend, Some((z0, eps0, kw)));
        assert_eq!(dec_h3.outpaint_mask.as_deref(), Some(valid_mask.as_slice()));
        let dec_src = dec_h3.edit_source.expect("edit_source");
        assert_eq!((dec_src.width, dec_src.height, dec_src.channels), (64, 32, 3));
        assert_eq!(dec_src.pixels, valid_src.pixels);

        // Cross-kind feeding MUST refuse loudly.
        assert!(
            decode_h3_image_resume_checkpoint(
                &raw_h3, H3ImageCheckpointKind::PH3Image, &base_expect(false, true),
            )
            .is_err()
        );

        // P-H3-Image coupled `[video | dummy_audio]` + `first_step = 2` upscale checkpoint.
        let coupled = HostTensor::from_f32(&[1.0_f32, 2.0, 3.0, 4.0, -0.5, 0.5, 0.1, -0.1, 0.2, 0.3], [10]).unwrap();
        let ph3_meta = H3ImageResumeMeta {
            first_step: 2,
            target_width: 64,
            target_height: 32,
            target_lat_h: 2,
            target_lat_w: 4,
            text_len: 2,
            cond_len: 0,
            token_tags: vec![1, 1],
            ref_grids: vec![],
        };
        let ph3_expect = H3ImageResumeExpect {
            expected_first_step: 2,
            expected_ref_count: 0,
            mode: H3ImageSampleMode::CoupledAudio { audio_rows: 1, audio_dim: 2 },
            allow_latent_blend: false,
            ..base_expect(false, false)
        };
        let raw_ph3 = build_h3_image_checkpoint_writer(
            H3ImageCheckpointKind::PH3Image,
            H3ImagePausedState {
                next_step: 3,
                total_steps: 6,
                state: coupled.clone(),
                refined_text: text.clone(),
                cond_rows: None,
                latent_blend: None,
            },
            ph3_meta,
            None,
            None,
        )
        .unwrap()
        .finish()
        .unwrap();
        let (dec_ph3, _, _) = decode_h3_image_resume_checkpoint(
            &raw_ph3, H3ImageCheckpointKind::PH3Image, &ph3_expect,
        )
        .unwrap();
        assert_eq!((dec_ph3.next_step, dec_ph3.meta.first_step), (3, 2));
        assert_eq!(dec_ph3.state, coupled);
        assert!(dec_ph3.latent_blend.is_none());
        assert!(
            decode_h3_image_resume_checkpoint(
                &raw_ph3[..raw_ph3.len() - 3], H3ImageCheckpointKind::PH3Image, &ph3_expect,
            )
            .is_err()
        );

        // Adversarial resume validation & overflow-safe layout checks (`cr-497`).
        let pack_h3 = |meta: H3ImageResumeMeta, txt: &HostTensor| {
            build_h3_image_checkpoint_writer(
                H3ImageCheckpointKind::MinimaxH3Image,
                H3ImagePausedState {
                    next_step: 2,
                    total_steps: 6,
                    state: state.clone(),
                    refined_text: txt.clone(),
                    cond_rows: Some(cond.clone()),
                    latent_blend: None,
                },
                meta,
                Some(&valid_mask),
                Some(&valid_src),
            )
            .unwrap()
            .finish()
            .unwrap()
        };
        // Mismatched total_steps fails closed.
        let mut wrong_steps = base_expect(false, true);
        wrong_steps.expected_total_steps = 8;
        assert!(decode_h3_image_resume_checkpoint(&raw_h3, H3ImageCheckpointKind::MinimaxH3Image, &wrong_steps).is_err());

        // T2I / non-inheritable request must reject mismatched canvas dimensions.
        {
            let mut m = base_meta.clone();
            m.target_width = 96;
            m.target_lat_w = 6;
            let raw = pack_h3(m, &text);
            assert!(decode_h3_image_resume_checkpoint(&raw, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, true)).is_err());
        }
        // Inheritable request must reject out-of-bounds / overflowing canvas dimensions.
        {
            let mut m = base_meta.clone();
            m.target_width = u32::MAX - 31;
            m.target_height = u32::MAX - 31;
            let raw = pack_h3(m, &text);
            assert!(decode_h3_image_resume_checkpoint(&raw, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(true, true)).is_err());
        }
        // Overflowing ref_grids must fail closed in both resume validator and packed layout builders.
        {
            let mut m = base_meta.clone();
            m.ref_grids = vec![(u32::MAX - 1, u32::MAX - 1)];
            let raw = pack_h3(m, &text);
            assert!(decode_h3_image_resume_checkpoint(&raw, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, true)).is_err());
            assert!(crate::image_h3::build_h3_image_packed_layout(&[1], &[(u32::MAX - 1, u32::MAX - 1)], 4, 4).is_err());
            assert!(crate::p_h3_image::build_ph3_image_packed_layout(&[1], &[(u32::MAX - 1, u32::MAX - 1)], 4, 4).is_err());
        }
        // Non-float refined_text & unexpected outpaint artifacts on non-outpaint/upscale resume fail closed.
        {
            let u8_txt = HostTensor::from_raw(TensorDesc::contiguous(vec![2, 8], DType::U8), vec![0u8; 16]).unwrap();
            let raw = pack_h3(base_meta, &u8_txt);
            assert!(decode_h3_image_resume_checkpoint(&raw, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, true)).is_err());
        }
        assert!(decode_h3_image_resume_checkpoint(&raw_h3, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, false)).is_err());
    }

    #[test]
    fn h3_image_and_ph3_sample_resumable_pause_resume_is_bit_exact() {
        use std::collections::BTreeMap;
        use strassen::yield_gate::StepYieldGate;
        use strassen_model::{InvokeMeta, ModelError};

        use crate::p_h3_image::ph3_image_timesteps;
        use crate::runner::{PrecomputedAdalnTables, canonical_f32_bits};

        let mut dit_cfg = MinimaxH3Config::fl2va();
        dit_cfg.num_layers = 1;
        dit_cfg.num_refiner_layers = 0;
        dit_cfg.hidden_size = 8;
        dit_cfg.text_dim = 8;
        dit_cfg.num_attention_heads = 1;
        dit_cfg.attention_head_dim = 8;
        dit_cfg.ffn_dim = 16;
        dit_cfg.in_channels = 1; // video_patch_dim = 1 * 2 * 2 = 4
        dit_cfg.rope_freq_dim = 1; // rotary_dim = 6 <= attention_head_dim = 8 (partial RoPE)

        let (h, ff, p_dim, a_dim) = (8usize, 16, 4, 4);
        let store = Arc::new(CheckpointWeightStore::new());
        let diag = |rows: usize, cols: usize, s: f32| -> Vec<f32> {
            let mut w = vec![0.0_f32; rows * cols];
            for i in 0..rows.min(cols) {
                w[i * cols + i] = s * (1.0 + (i as f32) * 0.05);
            }
            w
        };
        store.insert_f32("model", "proj_in.weight", [h, p_dim], &diag(h, p_dim, 0.25)).unwrap();
        store.insert_f32("model", "proj_in.bias", [h], &[0.02; 8]).unwrap();
        store.insert_f32("model", "audio_proj_in.weight", [h, a_dim], &diag(h, a_dim, 0.2)).unwrap();
        store.insert_f32("model", "audio_proj_in.bias", [h], &[-0.01; 8]).unwrap();
        store.insert_f32("model", "proj_out.weight", [p_dim, h], &diag(p_dim, h, 0.2)).unwrap();
        store.insert_f32("model", "proj_out.bias", [p_dim], &[0.01; 4]).unwrap();
        store.insert_f32("model", "audio_proj_out.weight", [a_dim, h], &diag(a_dim, h, 0.15)).unwrap();
        store.insert_f32("model", "audio_proj_out.bias", [a_dim], &[-0.02; 4]).unwrap();
        store.insert_f32("model", "norm_out.norm.weight", [h], &[1.0; 8]).unwrap();
        let bp = "transformer_blocks.0";
        store.insert_bf16("model", format!("{bp}.norm1.weight"), [h], &[1.0; 8]).unwrap();
        store.insert_bf16("model", format!("{bp}.norm2.weight"), [h], &[1.0; 8]).unwrap();
        for leaf in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
            store.insert_bf16("model", format!("{bp}.{leaf}.weight"), [h, h], &diag(h, h, 0.12)).unwrap();
        }
        store.insert_bf16("model", format!("{bp}.attn.norm_q.weight"), [h], &[1.0; 8]).unwrap();
        store.insert_bf16("model", format!("{bp}.attn.norm_k.weight"), [h], &[1.0; 8]).unwrap();
        store.insert_bf16("model", format!("{bp}.ff.net.0.proj.weight"), [2 * ff, h], &diag(2 * ff, h, 0.1)).unwrap();
        store.insert_bf16("model", format!("{bp}.ff.net.2.weight"), [h, ff], &diag(h, ff, 0.1)).unwrap();

        let make_adaln = |timesteps: &[f32]| -> H3AdalnSource {
            let mut timestep_to_idx = BTreeMap::new();
            let mut norm_out_f32 = Vec::new();
            let mut pair_to_row = BTreeMap::new();
            let mut blk0 = Vec::new();
            for (ti, &t) in timesteps.iter().enumerate() {
                timestep_to_idx.insert(canonical_f32_bits(t), ti);
                let shift = 0.01 * (ti as f32);
                let scale = 0.05 * ((ti + 1) as f32);
                norm_out_f32.extend(std::iter::repeat_n(shift, h));
                norm_out_f32.extend(std::iter::repeat_n(scale, h));
                for tag in 0u8..3 {
                    let row_idx = pair_to_row.len();
                    pair_to_row.insert((ti, tag), row_idx);
                    for col in 0..6 {
                        let v = 0.02 * ((ti + 1) as f32) + 0.01 * (tag as f32) + 0.005 * (col as f32);
                        blk0.extend(std::iter::repeat_n(v, h));
                    }
                }
            }
            H3AdalnSource::Precomputed(PrecomputedAdalnTables {
                hidden_size: h,
                timestep_to_idx,
                norm_out_f32,
                pair_to_row,
                block_rows_f32: vec![blk0],
            })
        };

        let mut host = HostAuthorSession::open_cpu(strassen::engine::Engine::cpu(strassen::SmArch::Sm89), store)
            .unwrap()
            .with_default_slot("model");
        let tmp = tempfile::tempdir().unwrap();
        let ckpt_path = tmp.path().join("h3_img_step.bin");

        // --- Case 1: MiniMax-H3-Image (6-step PddSingle + per-step PDD heads + LatentEarly outpaint) ---
        let h3_ts = h3_image_timesteps();
        let h3_sigs = h3_image_sigmas_f32();
        let h3_adaln = make_adaln(&h3_ts);
        let h3_pdd_heads: Vec<(HostTensor, HostTensor)> = (0..H3_IMAGE_STEPS)
            .map(|s| {
                let scale = 0.15 + 0.04 * (s as f32);
                (
                    HostTensor::from_f32(&diag(p_dim, h, scale), [p_dim, h]).unwrap(),
                    HostTensor::from_f32(&vec![0.01 * (s as f32); p_dim], [p_dim]).unwrap(),
                )
            })
            .collect();
        let h3_text_ht = HostTensor::from_f32_as(&[0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.2, -0.1], [1, h], DType::Bf16).unwrap();
        let h3_cond = vec![0.3_f32, -0.2, 0.4, 0.1];
        let h3_target = vec![0.9_f32, -0.6, 0.4, 1.2, -0.5, 0.7, -0.8, 0.3];
        let h3_z0 = vec![0.25_f32, 0.5, -0.25, 0.75, -0.1, 0.2, 0.3, -0.4];
        let h3_kw = vec![1.0_f32, 0.0]; // token 0 interior (clamped early against z0 & eps0!), token 1 margin
        let h3_segs = vec![
            H3PackedSegment { start: 0, len: 1, t_slot: 0, tag: 1 },
            H3PackedSegment { start: 1, len: 1, t_slot: 0, tag: 0 },
            H3PackedSegment { start: 2, len: 2, t_slot: 0, tag: 0 },
        ];
        let h3_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 1.0]];
        let h3_slot_ts: Vec<Vec<f32>> = h3_ts.iter().map(|&t| vec![t]).collect();
        let h3_norm_ts: Vec<Vec<f32>> = h3_ts.iter().map(|&t| vec![t]).collect();

        let run_h3_seg = |host: &mut HostAuthorSession, resume: Option<Vec<u8>>, pause_after: Option<usize>|
            -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)>
        {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_after.is_some() {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                pause_checkpoint_path: Some(ckpt_path.clone()),
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            });
            let (cfg_c, adaln_c, segs_c, slot_c, norm_c, heads_c, pos_c) = (
                dit_cfg.clone(), h3_adaln.clone(), h3_segs.clone(), h3_slot_ts.clone(),
                h3_norm_ts.clone(), h3_pdd_heads.clone(), h3_pos.clone(),
            );
            let (txt_c, cond_c, tgt_c, z0_c, kw_c, gate_c) = (
                h3_text_ht.clone(), h3_cond.clone(), h3_target.clone(), h3_z0.clone(), h3_kw.clone(), Arc::clone(&gate),
            );
            let res = host.run_request(&mut env, H3_IMAGE_STEPS, move |req| {
                Box::pin(async move {
                    let (refined_text, input, start_step) =
                        if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                            let mut ck = StepCheckpointReader::<H3ImageResumeMeta>::open(
                                &raw,
                                H3ImageCheckpointKind::MinimaxH3Image.checkpoint_kind(),
                                H3_IMAGE_STEPS,
                            )?;
                            let rt_ht = ck.take_host_tensor("refined_text", &[1, h], TensorDtypeCheck::AnyFloat)?;
                            let st_ht = ck.take_host_tensor("state", &[2, p_dim], TensorDtypeCheck::Exact(DType::F32))?;
                            let cr_ht = Some(ck.take_host_tensor("cond_rows", &[1, p_dim], TensorDtypeCheck::Exact(DType::F32))?);
                            let lb_ht = ck.take_flow_outpaint_host(2, p_dim, true)?;
                            let ns = ck.next_step;
                            let _ = ck.finish()?;
                            let rt = req.import(rt_ht).await?;
                            (
                                rt,
                                H3ImageSampleInput::Resumed {
                                    start_step: ns,
                                    state: st_ht,
                                    cond_rows: cr_ht,
                                    latent_blend: lb_ht,
                                },
                                ns,
                            )
                        } else {
                            (
                                req.import(txt_c).await?,
                                H3ImageSampleInput::Fresh {
                                    cond_rows_f32: Some(cond_c),
                                    target_rows_f32: tgt_c,
                                    dummy_audio_f32: None,
                                    latent_outpaint: Some((z0_c, kw_c)),
                                },
                                0usize,
                            )
                        };
                    if pause_after == Some(start_step + 1) {
                        gate_c.request_clean_yield();
                    }
                    let attn_policy = AttentionPolicy::default();
                    match sample_h3_image_dit(
                        req,
                        &refined_text,
                        input,
                        &H3ImageSampleParams {
                            dit_cfg: &cfg_c,
                            adaln_source: &adaln_c,
                            segments: &segs_c,
                            step_slot_timesteps: &slot_c,
                            step_norm_timesteps: &norm_c,
                            sigmas: &h3_sigs,
                            pdd_heads: Some(&heads_c),
                            position_ids: &pos_c,
                            text_len: 1,
                            cond_len: 1,
                            target_len: 2,
                            total_tokens: 4,
                            attn_policy: &attn_policy,
                            outlier_key_blocks: &[false],
                            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
                        },
                    )
                    .await?
                    {
                        H3ImageSampleOutcome::Completed(rows) => Ok(rows),
                        H3ImageSampleOutcome::Paused(paused) => match finish_h3_image_paused(
                            req,
                            H3ImageCheckpointKind::MinimaxH3Image,
                            paused,
                            H3ImageResumeMeta {
                                first_step: 0,
                                target_width: 64,
                                target_height: 32,
                                target_lat_h: 4,
                                target_lat_w: 2,
                                text_len: 1,
                                cond_len: 1,
                                token_tags: vec![1],
                                ref_grids: vec![(2, 2)],
                            },
                            None,
                            None,
                        )? {},
                    }
                })
            });
            match res {
                Ok(v) => Ok(v),
                Err(ModelError::Paused {
                    checkpoint_path: Some(p), next_step, total_steps,
                }) => Err((next_step, total_steps, std::fs::read(p).unwrap())),
                Err(other) => panic!("unexpected h3-image error: {other:?}"),
            }
        };

        let h3_full = run_h3_seg(&mut host, None, None).unwrap();
        // Pause at step 1 (inside early outpaint clamp window!) -> step 2 -> complete (6 steps).
        let (ns1, tot1, ck1) = run_h3_seg(&mut host, None, Some(1)).unwrap_err();
        assert_eq!((ns1, tot1), (1, H3_IMAGE_STEPS));
        let (ns2, tot2, ck2) = run_h3_seg(&mut host, Some(ck1), Some(2)).unwrap_err();
        assert_eq!((ns2, tot2), (2, H3_IMAGE_STEPS));
        let h3_resumed = run_h3_seg(&mut host, Some(ck2), None).unwrap();
        assert_eq!(
            h3_resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            h3_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "minimax-h3-image pause+resume with PDD heads + LatentEarly outpaint must be bit-exact"
        );

        // --- Case 2: P-H3-Image (CoupledAudio + upscale `first_step = 2` -> 6 active steps) ---
        let ph3_sigs = ph3_image_sigmas_f32();
        let ph3_all_ts = ph3_image_timesteps();
        let ph3_first = 2usize;
        let ph3_active_ts = &ph3_all_ts[ph3_first..PH3_IMAGE_STEPS];
        let ph3_active_steps = ph3_active_ts.len();
        let ph3_adaln = make_adaln(&ph3_all_ts);
        let ph3_audio = vec![0.4_f32, -0.3, 0.2, 0.6, -0.5, 0.1, 0.7, -0.2]; // 2 audio rows * 4 dim
        let ph3_segs = vec![
            H3PackedSegment { start: 0, len: 1, t_slot: 0, tag: 1 },
            H3PackedSegment { start: 1, len: 2, t_slot: 1, tag: 2 },
            H3PackedSegment { start: 3, len: 2, t_slot: 0, tag: 0 },
        ];
        let ph3_pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
        ];
        let ph3_slot_ts: Vec<Vec<f32>> = ph3_active_ts.iter().map(|&t| vec![t, t]).collect();
        let ph3_norm_ts: Vec<Vec<f32>> = ph3_active_ts.iter().map(|&t| vec![t, t]).collect();

        let run_ph3_seg = |host: &mut HostAuthorSession, resume: Option<Vec<u8>>, pause_after: Option<usize>|
            -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)>
        {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_after.is_some() {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                pause_checkpoint_path: Some(ckpt_path.clone()),
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            });
            let (cfg_c, adaln_c, segs_c, slot_c, norm_c, pos_c) = (
                dit_cfg.clone(), ph3_adaln.clone(), ph3_segs.clone(), ph3_slot_ts.clone(),
                ph3_norm_ts.clone(), ph3_pos.clone(),
            );
            let (txt_c, tgt_c, aud_c, gate_c) = (
                h3_text_ht.clone(), h3_target.clone(), ph3_audio.clone(), Arc::clone(&gate),
            );
            let res = host.run_request(&mut env, ph3_active_steps, move |req| {
                Box::pin(async move {
                    let (refined_text, input, start_step) =
                        if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                            let mut ck = StepCheckpointReader::<H3ImageResumeMeta>::open(
                                &raw,
                                H3ImageCheckpointKind::PH3Image.checkpoint_kind(),
                                ph3_active_steps,
                            )?;
                            assert_eq!(ck.meta.first_step, ph3_first);
                            let rt_ht = ck.take_host_tensor("refined_text", &[1, h], TensorDtypeCheck::AnyFloat)?;
                            let st_ht = ck.take_host_tensor("state", &[2 * p_dim + 2 * a_dim], TensorDtypeCheck::Exact(DType::F32))?;
                            let ns = ck.next_step;
                            let _ = ck.finish()?;
                            let rt = req.import(rt_ht).await?;
                            (
                                rt,
                                H3ImageSampleInput::Resumed {
                                    start_step: ns,
                                    state: st_ht,
                                    cond_rows: None,
                                    latent_blend: None,
                                },
                                ns,
                            )
                        } else {
                            (
                                req.import(txt_c).await?,
                                H3ImageSampleInput::Fresh {
                                    cond_rows_f32: None,
                                    target_rows_f32: tgt_c,
                                    dummy_audio_f32: Some(aud_c),
                                    latent_outpaint: None,
                                },
                                0usize,
                            )
                        };
                    if pause_after == Some(start_step + 1) {
                        gate_c.request_clean_yield();
                    }
                    let attn_policy = AttentionPolicy::default();
                    match sample_h3_image_dit(
                        req,
                        &refined_text,
                        input,
                        &H3ImageSampleParams {
                            dit_cfg: &cfg_c,
                            adaln_source: &adaln_c,
                            segments: &segs_c,
                            step_slot_timesteps: &slot_c,
                            step_norm_timesteps: &norm_c,
                            sigmas: &ph3_sigs[ph3_first..],
                            pdd_heads: None,
                            position_ids: &pos_c,
                            text_len: 1,
                            cond_len: 0,
                            target_len: 2,
                            total_tokens: 5,
                            attn_policy: &attn_policy,
                            outlier_key_blocks: &[false],
                            mode: H3ImageSampleMode::CoupledAudio { audio_rows: 2, audio_dim: a_dim },
                        },
                    )
                    .await?
                    {
                        H3ImageSampleOutcome::Completed(rows) => Ok(rows),
                        H3ImageSampleOutcome::Paused(paused) => match finish_h3_image_paused(
                            req,
                            H3ImageCheckpointKind::PH3Image,
                            paused,
                            H3ImageResumeMeta {
                                first_step: ph3_first,
                                target_width: 64,
                                target_height: 32,
                                target_lat_h: 4,
                                target_lat_w: 2,
                                text_len: 1,
                                cond_len: 0,
                                token_tags: vec![1],
                                ref_grids: vec![],
                            },
                            None,
                            None,
                        )? {},
                    }
                })
            });
            match res {
                Ok(v) => Ok(v),
                Err(ModelError::Paused {
                    checkpoint_path: Some(p), next_step, total_steps,
                }) => Err((next_step, total_steps, std::fs::read(p).unwrap())),
                Err(other) => panic!("unexpected p-h3-image error: {other:?}"),
            }
        };

        let ph3_full = run_ph3_seg(&mut host, None, None).unwrap();
        let (pns1, ptot1, pck1) = run_ph3_seg(&mut host, None, Some(1)).unwrap_err();
        assert_eq!((pns1, ptot1), (1, ph3_active_steps));
        let (pns2, ptot2, pck2) = run_ph3_seg(&mut host, Some(pck1), Some(2)).unwrap_err();
        assert_eq!((pns2, ptot2), (2, ph3_active_steps));
        let ph3_resumed = run_ph3_seg(&mut host, Some(pck2), None).unwrap();
        assert_eq!(
            ph3_resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ph3_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "p-h3-image CoupledAudio + upscale first_step pause+resume must be bit-exact"
        );
    }
}
