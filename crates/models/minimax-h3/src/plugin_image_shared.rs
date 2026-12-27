//! Shared `req.sample(...)` denoising, request preparation, text encoding, VAE decode, and
//! mount-plan helpers deduplicated across `minimax-h3-image` and `p-h3-image` (`cr-474`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::convert::Infallible;
use std::sync::Arc;

use cozy_plugin_spec::{ImageFormat, StagedMedia};
use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload};
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen::QuantLane;
use strassen_media::edit_frame::{
    DEFAULT_EDIT_FRAME_FEATHER_PX, EditFrame, OutpaintFill, UnpaddedOverlapPlacement,
    aspect_ratio_mismatches, crop_unpadded_overlap_rgb8, overlap_patches,
    plan_unpadded_overlap_placement, prepare_edit_frame_with_options,
};
use strassen_media::edit_preserve::{SourceImage, paste_original_rgba8};
use strassen_model::diffusion::{
    FlowOutpaintDevice, apply_flow_outpaint_velocity, attach_flow_outpaint_tables,
    blend_flow_outpaint_velocity, encode_image_dit_prompt, outpaint_early_clamp_steps,
    prepare_flow_outpaint_from_host,
};
use strassen_model::entrypoint_pkg::{
    EntrypointPrepareHints, ImageDitPrepareSummary, TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::step_checkpoint::expect_tensor;
use strassen_model::{
    FlowOutpaintHost, ModelError, ResolvedImageRef, Result as ModelResult, StepCheckpointReader,
    StepCheckpointWriter, TensorDtypeCheck, TextEncodeRequest, TypedPrepareCtx, WeightSlots,
    apply_in_place_edit_snapback_rgb8, checked_grid_area, detect_component_quant_lane,
    estimate_reference_tokens, expect_flow_outpaint_host, load_full_res_edit_snapback_source,
    prefetch_checkpoint_needs, reference_conditioned_seed, stage_image_references,
    validate_ref_grids_tokens,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    align_h3_dit_on_store, h3_trunk_need_set, load_base_adaln_tables_from_checkpoint,
    load_side_file_adaln_tables,
};
use crate::image_h3::unpatchify_h3_image_rows;
use crate::pdd::AdalnTableLayout;
use crate::runner::{
    H3AdalnSource, H3BlockKvMode, H3DitBlockSpec, H3PackRun, H3PackedSegment, H3Ref2VaStepSpec,
    PrecomputedAdalnTables, canonical_f32_bits, detect_outlier_key_blocks, forward_h3_dit_blocks,
    forward_h3_ref2va_dit_velocities, forward_h3_single_dit_block, linear_auto_cast,
    load_h3_block_norm_weights_from_store, pack_h3_ref2va_step_inputs,
    project_h3_modality_velocity_f32,
};
use crate::video_vae::decoder::{H3ViTDecoderConfig, decode_h3_vit_image_rgb8};
use crate::{
    MinimaxH3Config, MinimaxH3Modulation, build_h3_rope_tables, h3_token_tags_from_token_kinds,
};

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

/// Result of applying an explicit `edit_frame` to `<Picture 1>` in `minimax-h3-image` / `p-h3-image`.
#[derive(Debug, Default)]
pub(crate) struct H3AppliedEditFrame {
    /// Workflow (1) pure-outpaint pixel mask (`None` on Workflow (2) and pure crop).
    pub(crate) outpaint_mask: Option<Vec<u8>>,
    /// Workflow (1) pure-outpaint `LatentEarly` overlap patch rect inside `(target_lat_h/2, target_lat_w/2)`.
    pub(crate) overlap_tok_rect: Option<(u32, u32, u32, u32)>,
    /// Workflow (2) edit + canvas expansion exact unpadded overlap placement inside
    /// `(target_width, target_height)` (`None` on Workflow (1) and pure crop, `cr-665`).
    pub(crate) unpadded_placement: Option<UnpaddedOverlapPlacement>,
}

pub(crate) fn apply_h3_edit_frame(
    edit_frame: Option<EditFrame>,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    target_width: u32,
    target_height: u32,
    vae_grid: u32,
    fill: OutpaintFill,
    allow_outpaint_padding: bool,
) -> strassen::Result<H3AppliedEditFrame> {
    let Some(frame) = edit_frame else {
        return Ok(H3AppliedEditFrame::default());
    };
    let mut out = H3AppliedEditFrame::default();
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, target_width, target_height))
    {
        if frame.has_outpaint() && !allow_outpaint_padding {
            // Workflow (2) Edit + Canvas Expansion (`cr-584`, `cr-665`): crop `<Picture 1>` cleanly
            // to the source overlap with ZERO smeared padding, ZERO outpaint mask, and ZERO latent
            // lock, and record its exact `vae_grid`-aligned sub-rectangle placement inside
            // `(target_width, target_height)` for 1:1 VAE scaling + shifted RoPE anchoring.
            let placement = plan_unpadded_overlap_placement(
                *w0, *h0, target_width, target_height, &frame, vae_grid,
            )
            .map_err(strassen::Error::Config)?;
            let (ov_rgb, ov_w, ov_h) = crop_unpadded_overlap_rgb8(rgb0, *w0, *h0, &placement)
                .map_err(strassen::Error::Config)?;
            (*w0, *h0, *rgb0) = (ov_w, ov_h, ov_rgb);
            out.unpadded_placement = Some(placement);
            return Ok(out);
        }
        let p = prepare_edit_frame_with_options(
            rgb0, *w0, *h0, &frame, target_width, target_height, DEFAULT_EDIT_FRAME_FEATHER_PX, fill,
        )
        .map_err(strassen::Error::Config)?;
        if p.mask_gray.is_some() {
            out.overlap_tok_rect = overlap_patches(p.overlap_rect, vae_grid);
        }
        out.outpaint_mask = p.mask_gray;
        (*w0, *h0, *rgb0) = (p.width, p.height, p.rgb);
    }
    Ok(out)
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
    let (encoded, _) =
        encode_image_dit_prompt(req, TE_SLOT, &te_spec, expected_hidden_dim, None, false, op).await?;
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
    // `PrecomputedAdalnTables::compute_on_request` runs `sinusoid -> linear_1 -> silu -> linear_2 -> silu`
    // in F32 and casts `temb` to `DType::Bf16` strictly after the final `silu` (`cr-669`).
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

const fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    #[serde(default)]
    pub(crate) ref_compressed_coords: Option<Vec<CompressedRefCoords>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) primary_ref_rope_offset: Option<(u32, u32)>,
    #[serde(default = "default_true")]
    pub(crate) outpaint_paste: bool,
}

pub(crate) struct H3ImageResumeState {
    pub(crate) next_step: usize,
    pub(crate) meta: H3ImageResumeMeta,
    pub(crate) state: HostTensor,
    pub(crate) audio_state: Option<HostTensor>,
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
    pub(crate) audio_state: Option<HostTensor>,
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
    w.push_opt_host_tensor("audio_state", paused.audio_state)?;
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

#[derive(Clone, Copy)]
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
    let raw_ref_rows = validate_ref_grids_tokens(
        &ckpt.meta.ref_grids, expect.expected_ref_count, expect.max_pictures, 2, 1, op,
    )?;
    let ref_rows = match ckpt.meta.ref_compressed_coords.as_deref() {
        Some(compressed) => validate_compressed_ref_coords(&ckpt.meta.ref_grids, compressed, 2)
            .map_err(|e| AuthorError::InvalidShape {
                op: op.into(),
                detail: e.to_string(),
            })?,
        None => raw_ref_rows,
    };
    if ref_rows != ckpt.meta.cond_len {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("checkpoint cond_len {} != summed ref_grids rows {ref_rows}", ckpt.meta.cond_len),
        });
    }
    if let Some((ro, co)) = ckpt.meta.primary_ref_rope_offset {
        let Some(&(rh, rw)) = ckpt.meta.ref_grids.first() else {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: "checkpoint primary_ref_rope_offset present with empty ref_grids".into(),
            });
        };
        if ro.checked_add(rh / 2).is_none_or(|end| end > lat_h / 2)
            || co.checked_add(rw / 2).is_none_or(|end| end > lat_w / 2)
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint primary_ref_rope_offset ({ro}, {co}) + patch grid ({}x{}) exceeds target ({}x{})",
                    rh / 2,
                    rw / 2,
                    lat_h / 2,
                    lat_w / 2
                ),
            });
        }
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
    let text_len = ckpt.meta.text_len;
    let cond_len = ckpt.meta.cond_len;
    let state = ckpt.take_host_tensor("state", &[target_rows, expect.patch_dim], TensorDtypeCheck::Exact(DType::F32))?;
    let audio_state = match expect.mode {
        H3ImageSampleMode::PddSingle { .. } => None,
        H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
            Some(ckpt.take_host_tensor("audio_state", &[audio_rows, audio_dim], TensorDtypeCheck::Exact(DType::F32))?)
        }
    };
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
            audio_state,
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
// Shared High-Level Resumable H3 Image Denoising Driver
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum H3ImageSampleMode {
    /// `minimax-h3-image`: single `[target_len, patch_dim]` state with per-step FP32 PDD heads.
    PddSingle { has_dynamic_heads: bool },
    /// `p-h3-image`: coupled 2-stream `([target_len, patch_dim], [audio_rows, audio_dim])`
    /// natively on [`Request::sample_streams_resumable`].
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
        audio_state: Option<HostTensor>,
        cond_rows: Option<HostTensor>,
        latent_blend: Option<FlowOutpaintHost>,
    },
}

pub(crate) enum H3ImageSampleOutcome {
    Completed(Vec<f32>),
    Paused(H3ImagePausedState),
}

/// Minimum conditioning reference token count required before engaging per-block 3-tier
/// `strassen::KvCache` in `minimax-h3-image` and `p-h3-image` (`cr-612`). Tiny single-reference
/// runs stay on the monolithic CUDA-graphed sampler; larger / multi-reference runs engage 3-tier
/// FP8 KV caching. Configurable on [`H3ImageKvPolicy`] so unit tests can set `0`.
pub(crate) const H3_DEFAULT_KV_MIN_COND_TOKENS: usize = 1024;

/// Whether H3-Image and P-H3-Image keep the K and V of the references between steps. Off in every profile: it saved a tenth of the time, and
/// a pale second panel shone through under a menu that was to be kept (cr-612).
const KEEPS_KV: bool = false;

/// 3-tier [`strassen::KvCache`] conditioning-video prefix caching policy for `minimax-h3-image`
/// and `p-h3-image` (`cr-612`):
/// - `InferenceProfile::Exact`: disabled (100% unpruned + uncached bit-exact control).
/// - `Quality` / `Fast`, where [`KEEPS_KV`]: FP8 E4M3FN 3-tier `KvCache` (`Auto` VRAM → PinnedHost → Disk) caching
///   ONLY strictly step-invariant conditioning reference tokens `U = [text_len..text_len+cond_len)`
///   (constant `t = 0.999`) while keeping step-varying text `P = [0..text_len)` live, with one
///   mid-loop refresh at `total_steps / 2` (guarded to `< total_steps - 1`) to refresh Step-0
///   Gaussian-noise bidirectional attention.
/// - `Aggressive`: same 3-tier FP8 `KvCache` with 0 mid-loop refreshes (`refresh_step = None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H3ImageKvPolicy {
    pub(crate) enabled: bool,
    pub(crate) storage_dtype: KvStorageDType,
    pub(crate) policy: KvResidencyPolicy,
    pub(crate) encrypt_disk: bool,
    pub(crate) min_cond_tokens: usize,
    pub(crate) refresh_step: Option<usize>,
}

impl H3ImageKvPolicy {
    pub(crate) const fn disabled() -> Self {
        Self {
            enabled: false,
            storage_dtype: KvStorageDType::Bf16,
            policy: KvResidencyPolicy::Auto,
            encrypt_disk: false,
            min_cond_tokens: H3_DEFAULT_KV_MIN_COND_TOKENS,
            refresh_step: None,
        }
    }

    pub(crate) fn for_profile(profile: InferenceProfile, total_steps: usize) -> Self {
        let mid_refresh = {
            let rs = total_steps / 2;
            (rs > 0 && rs + 1 < total_steps).then_some(rs)
        };
        match profile {
            InferenceProfile::Exact => Self::disabled(),
            InferenceProfile::Quality | InferenceProfile::Fast => Self {
                enabled: KEEPS_KV,
                storage_dtype: KvStorageDType::Fp8E4m3,
                policy: KvResidencyPolicy::Auto,
                encrypt_disk: false,
                min_cond_tokens: H3_DEFAULT_KV_MIN_COND_TOKENS,
                refresh_step: mid_refresh,
            },
            InferenceProfile::Aggressive => Self {
                enabled: KEEPS_KV,
                storage_dtype: KvStorageDType::Fp8E4m3,
                policy: KvResidencyPolicy::Auto,
                encrypt_disk: false,
                min_cond_tokens: H3_DEFAULT_KV_MIN_COND_TOKENS,
                refresh_step: None,
            },
            _ => Self {
                enabled: KEEPS_KV,
                storage_dtype: KvStorageDType::Fp8E4m3,
                policy: KvResidencyPolicy::Auto,
                encrypt_disk: false,
                min_cond_tokens: H3_DEFAULT_KV_MIN_COND_TOKENS,
                refresh_step: mid_refresh,
            },
        }
    }
}

/// Verify that the conditioning reference span `U = [p_len..p_len + u_len)` is cleanly aligned
/// to segment boundaries and uses strictly step-invariant AdaLN timesteps across
/// `start_step..num_steps`. Text tokens `P = [0..p_len)` use
/// step-varying `AdaLN(ts[s_idx])` and are NEVER cached.
fn h3_cond_span_is_step_invariant(
    segments: &[H3PackedSegment],
    step_slot_timesteps: &[Vec<f32>],
    start_step: usize,
    num_steps: usize,
    p_len: usize,
    u_len: usize,
) -> bool {
    if u_len == 0 || start_step >= num_steps || step_slot_timesteps.len() < num_steps {
        return false;
    }
    let u_end = p_len.saturating_add(u_len);
    let mut covered = 0usize;
    for seg in segments {
        let seg_end = seg.start.saturating_add(seg.len);
        if seg_end <= p_len || seg.start >= u_end {
            continue;
        }
        if seg.start < p_len || seg_end > u_end {
            return false;
        }
        let Some(&t0) = step_slot_timesteps[start_step].get(seg.t_slot) else {
            return false;
        };
        let t0_bits = canonical_f32_bits(t0);
        for step_ts in &step_slot_timesteps[(start_step + 1)..num_steps] {
            let Some(&ts) = step_ts.get(seg.t_slot) else {
                return false;
            };
            if canonical_f32_bits(ts) != t0_bits {
                return false;
            }
        }
        covered = covered.saturating_add(seg.len);
    }
    covered == u_len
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
    pub(crate) block_norm_weights: Option<&'a [(Vec<f32>, Vec<f32>)]>,
    pub(crate) mode: H3ImageSampleMode,
    pub(crate) kv_policy: H3ImageKvPolicy,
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

/// With so few steps (H3-Image has 6, P-H3-Image 8) a cache pays only on the card: with four references on an RTX 5090 it took 61.9 s from RAM
/// and 34.9 s without one.
const H3_IMAGE_KV_ONLY_ON_CARD_MAX_STEPS: usize = 12;

/// Where the cache of the references' K and V lies, or `None` if there's better none. Whether there is one depends only on how large card and
/// RAM are ([`Request::place_kv_cache`]), since it changes the picture.
#[allow(clippy::too_many_arguments)]
fn h3_image_kv_cache_place(
    req: &mut Request<'_>,
    cfg: &MinimaxH3Config,
    spec: &H3DitBlockSpec,
    total_tokens: usize,
    u_len: usize,
    num_steps: usize,
    dtype: KvStorageDType,
    policy_override: KvResidencyPolicy,
) -> AuthorResult<Option<KvResidencyPolicy>> {
    let (h, layers) = (cfg.hidden_size as usize, cfg.num_layers);
    let values = 2 * u_len as u64 * cfg.attn_inner_dim() as u64;
    let needs = KvCacheNeeds {
        layers,
        layer: values * if dtype == KvStorageDType::Bf16 { 2 } else { 1 },
        // Static rows wait beside the steps, and the block at work has its K and V in BF16 as
        // they are read and used.
        beside: 4 * values + (total_tokens * h * 2) as u64,
        // For 6–8 step image models, reloading all 50 DiT blocks every step when they cannot stay
        // resident beside the cache costs more than whole steps (cr-595).
        outweighs_loading: false,
        only_on_card: num_steps <= H3_IMAGE_KV_ONLY_ON_CARD_MAX_STEPS,
    };
    let rope = TensorDesc::contiguous([total_tokens, cfg.rotary_dim() / 2], DType::F32);
    let inputs = [
        ("x", TensorDesc::contiguous([total_tokens, h], DType::Bf16)),
        ("adaln", TensorDesc::contiguous([layers, spec.segments.len() * 6, h], DType::Bf16)),
        ("cos", rope.clone()),
        ("sin", rope),
    ];
    let place = req.place_kv_cache(&inputs, needs, |ops, v| {
        forward_h3_dit_blocks(ops, cfg, spec, v[0], v[1], v[2], v[3])
    })?;
    Ok(place.map(|place| if policy_override == KvResidencyPolicy::Auto { place } else { policy_override }))
}

#[allow(clippy::too_many_arguments)]
async fn sample_h3_image_dit_with_kv_cache<'r>(
    req: &mut Request<'r>,
    refined_text: &Tensor<'r>,
    cond_dev: Option<&Tensor<'r>>,
    static_packed: &Tensor<'r>,
    mut cur_v: Tensor<'r>,
    mut cur_a: Option<Tensor<'r>>,
    fresh_outpaint: Option<(Vec<f32>, Vec<f32>)>,
    resumed_blend: Option<FlowOutpaintHost>,
    cos_f32: &[f32],
    sin_f32: &[f32],
    cos_full_dev: &Tensor<'r>,
    sin_full_dev: &Tensor<'r>,
    full_pack_runs: &[H3PackRun],
    target_audio_len: usize,
    start_step: usize,
    ff_stripes_capture: usize,
    kv_policy: KvResidencyPolicy,
    params: &H3ImageSampleParams<'_>,
) -> AuthorResult<H3ImageSampleOutcome> {
    let cfg = params.dit_cfg;
    let (h_dim, patch_dim) = (cfg.hidden_size as usize, cfg.video_patch_dim() as usize);
    let num_steps = params.step_slot_timesteps.len();
    // Keep step-varying text `P = [0..p_len)` LIVE on every step;
    // cache ONLY strictly step-invariant conditioning reference tokens `U = [p_len..u_end)`!
    let p_len = params.text_len;
    let u_len = params.cond_len;
    let u_end = p_len + u_len;
    let live_len = p_len + target_audio_len + params.target_len;
    let half = cfg.rotary_dim() / 2;
    let fold_norm_weights = params.block_norm_weights.is_some();

    let mut live_segments = Vec::with_capacity(params.segments.len());
    for seg in params.segments {
        let seg_end = seg.start.saturating_add(seg.len);
        if seg_end <= p_len {
            live_segments.push(*seg);
        } else if seg.start >= u_end {
            live_segments.push(H3PackedSegment {
                start: seg.start - u_len,
                len: seg.len,
                t_slot: seg.t_slot,
                tag: seg.tag,
            });
        }
    }
    let live_seg_sum: usize = live_segments.iter().map(|s| s.len).sum();
    if live_segments.is_empty() || live_seg_sum != live_len {
        return Err(invalid_op(
            "sample_h3_image_dit_with_kv_cache",
            format!("live segments sum {live_seg_sum} != live_len {live_len}"),
        ));
    }

    let mut live_pack_runs = Vec::with_capacity(3);
    if p_len > 0 {
        live_pack_runs.push(H3PackRun::Static {
            offset: 0,
            len: p_len,
        });
    }
    if target_audio_len > 0 {
        live_pack_runs.push(H3PackRun::TargetAudio {
            offset: 0,
            len: target_audio_len,
        });
    }
    live_pack_runs.push(H3PackRun::TargetVideo {
        offset: 0,
        len: params.target_len,
    });

    let mut cos_live = Vec::with_capacity(live_len * half);
    let mut sin_live = Vec::with_capacity(live_len * half);
    cos_live.extend_from_slice(&cos_f32[..p_len * half]);
    cos_live.extend_from_slice(&cos_f32[u_end * half..params.total_tokens * half]);
    sin_live.extend_from_slice(&sin_f32[..p_len * half]);
    sin_live.extend_from_slice(&sin_f32[u_end * half..params.total_tokens * half]);
    let cos_live_dev = req
        .import(HostTensor::from_f32(&cos_live, vec![live_len, half])?)
        .await?;
    let sin_live_dev = req
        .import(HostTensor::from_f32(&sin_live, vec![live_len, half])?)
        .await?;

    let latent_blend: Option<FlowOutpaintDevice<'r>> =
        if let Some((z0, kw)) = fresh_outpaint.as_ref()
            && z0.len() == params.target_len.saturating_mul(patch_dim)
            && kw.len() == params.target_len
        {
            let z0_dev = req
                .import(HostTensor::from_f32(z0, vec![params.target_len, patch_dim])?)
                .await?;
            let kw_dev = req
                .import(HostTensor::from_f32(kw, vec![params.target_len, 1])?)
                .await?;
            Some((z0_dev, cur_v.clone(), kw_dev))
        } else if let Some((z0, eps0, kw)) = resumed_blend {
            Some((
                req.import(z0).await?,
                req.import(eps0).await?,
                req.import(kw).await?,
            ))
        } else {
            None
        };

    let ff_stripes_live = req
        .memory_phase(MemoryPhase::PreDenoise {
            rows: live_len,
            ffn_dim: cfg.ffn_dim as usize,
        })
        .ffn_row_stripes;
    let kv_cfg = KvCacheConfig::for_diffusion_prefix(
        cfg.num_layers,
        params.kv_policy.storage_dtype,
        kv_policy,
        params.kv_policy.encrypt_disk,
    );
    let mut kv_cache = req.create_kv_cache(kv_cfg)?;

    // If memory runs out mid-step after placement, drop the cache cleanly and finish with whole
    // steps (retrying a failed reuse step as a whole step, `cr-595`).
    let give_up = |cache: &mut KvCache<'r>, s_idx: usize, err: AuthorError| {
        if !err.is_oom() {
            return Err(err);
        }
        tracing::warn!(
            step = s_idx,
            error = %err,
            "H3-Image K/V cache given up on OOM; continuing with whole steps"
        );
        cache.clear()
    };

    let active_refresh_step = params
        .kv_policy
        .refresh_step
        .filter(|&rs| rs > start_step && rs + 1 < num_steps);
    let times: Vec<f32> = params.sigmas.iter().map(|&s| 1.0_f32 - s).collect();
    let clamp_steps = outpaint_early_clamp_steps(num_steps);
    let t_run = std::time::Instant::now();
    let (mut caches, mut kv_populated) = (true, false);
    let mut capture_steps = 0usize;
    let mut cached_steps = 0usize;

    let mut s_idx = start_step;
    while s_idx < num_steps {
        req.check_cancelled()?;
        let is_capture = !kv_populated || active_refresh_step == Some(s_idx);
        let mut write_kv = caches && is_capture && s_idx + 1 < num_steps;
        let active_segs: &[H3PackedSegment] = if is_capture {
            params.segments
        } else {
            &live_segments
        };
        let (adaln_h, norm_h) = params
            .adaln_source
            .pack_step_tensors_with_norms(
                cfg.num_layers,
                h_dim,
                active_segs,
                &params.step_slot_timesteps[s_idx],
                &params.step_norm_timesteps[s_idx],
                DType::Bf16,
                params.block_norm_weights,
            )
            .map_err(|e| invalid_op("pack_step_tensors_with_norms", e))?;
        let adaln_dev = req.import(adaln_h).await?;
        let norm_out_dev = req.import(norm_h).await?;

        let active_pack_runs = if is_capture {
            full_pack_runs
        } else {
            live_pack_runs.as_slice()
        };
        let need_static = is_capture || p_len > 0;
        let mut cur = req
            .compute(
                &(
                    &cur_v,
                    cur_a.as_ref(),
                    need_static.then_some(static_packed),
                ),
                |ops, (v_in, a_in, st_in)| {
                    let (packed, _, _) = pack_h3_ref2va_step_inputs(
                        ops,
                        cfg,
                        active_pack_runs,
                        params.target_len,
                        target_audio_len,
                        DType::Bf16,
                        v_in,
                        a_in,
                        st_in,
                        None,
                    )?;
                    Ok(packed)
                },
            )
            .await?;

        let block_spec = H3DitBlockSpec {
            segments: active_segs.to_vec(),
            step_idx: if params.attn_policy.backend.is_sparse() {
                s_idx
            } else {
                0
            },
            total_steps: num_steps,
            global_seq_len: params.total_tokens,
            // Always keep `protected_prefix = p_len` so Sol sink
            // protection stays exact across both Capture and Reuse when sparse attention is on.
            protected_prefix: p_len,
            attn_policy: params.attn_policy.clone(),
            outlier_key_blocks: params.outlier_key_blocks.to_vec(),
            sequence_parallel: false,
            ff_stripes: if is_capture {
                ff_stripes_capture
            } else {
                ff_stripes_live
            },
            fold_norm_weights,
        };

        if is_capture {
            capture_steps += 1;
            for blk_idx in 0..cfg.num_layers {
                req.check_cancelled()?;
                if write_kv {
                    let filled = req
                        .compute_many(
                            &(&cur, &adaln_dev, cos_full_dev, sin_full_dev),
                            |ops, (x, ad, c, s)| {
                                let (h_out, kv_opt) = forward_h3_single_dit_block(
                                    ops,
                                    cfg,
                                    &block_spec,
                                    blk_idx,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::Capture {
                                        u_start: p_len,
                                        u_len,
                                    },
                                )?;
                                let (k_u, v_u) = kv_opt.expect("Capture returns (k_u, v_u)");
                                Ok(vec![h_out, k_u, v_u])
                            },
                        )
                        .await;
                    let computed = filled.is_ok();
                    let kept = filled.and_then(|mut outs| {
                        let v_u = outs.pop().expect("v_u");
                        let k_u = outs.pop().expect("k_u");
                        // Drop previous full-sequence activation BEFORE writing `(k_u, v_u)` into
                        // `kv_cache` so VRAM headroom is reclaimed immediately for FP8 encoding.
                        cur = outs.pop().expect("h_out");
                        kv_cache.write_layer(blk_idx, &k_u, &v_u)
                    });
                    if let Err(err) = kept {
                        give_up(&mut kv_cache, s_idx, err)?;
                        (caches, kv_populated, write_kv) = (false, false, false);
                    }
                    if computed {
                        continue;
                    }
                }
                cur = req
                    .compute(
                        &(&cur, &adaln_dev, cos_full_dev, sin_full_dev),
                        |ops, (x, ad, c, s)| {
                            let (h_out, _) = forward_h3_single_dit_block(
                                ops,
                                cfg,
                                &block_spec,
                                blk_idx,
                                x,
                                ad,
                                c,
                                s,
                                H3BlockKvMode::None,
                            )?;
                            Ok(h_out)
                        },
                    )
                    .await?;
            }
            if write_kv {
                kv_populated = true;
            }
        } else {
            let passed = async {
                kv_cache.prefetch_layer(0)?;
                for blk_idx in 0..cfg.num_layers {
                    req.check_cancelled()?;
                    let (k_u, v_u) = kv_cache.read_layer(blk_idx)?;
                    if blk_idx + 1 < cfg.num_layers {
                        kv_cache.prefetch_layer(blk_idx + 1)?;
                    }
                    let next_cur = req
                        .compute(
                            &(
                                (&cur, &adaln_dev),
                                (&cos_live_dev, &sin_live_dev),
                                (&k_u, &v_u),
                            ),
                            |ops, ((x, ad), (c, s), (ku, vu))| {
                                let (h_out, _) = forward_h3_single_dit_block(
                                    ops,
                                    cfg,
                                    &block_spec,
                                    blk_idx,
                                    x,
                                    ad,
                                    c,
                                    s,
                                    H3BlockKvMode::Reuse {
                                        p_len,
                                        k_u: ku,
                                        v_u: vu,
                                    },
                                )?;
                                Ok(h_out)
                            },
                        )
                        .await?;
                    drop((k_u, v_u));
                    cur = next_cur;
                }
                Ok::<_, AuthorError>(())
            };
            if let Err(err) = passed.await {
                give_up(&mut kv_cache, s_idx, err)?;
                (caches, kv_populated) = (false, false);
                continue;
            }
            cached_steps += 1;
        }

        let dt = times[s_idx + 1] - times[s_idx];
        let dt_dev = req.import(HostTensor::from_f32(&[dt], vec![1])?).await?;
        let live_tail_offset = if is_capture { u_end } else { p_len };

        match params.mode {
            H3ImageSampleMode::PddSingle { has_dynamic_heads } => {
                let pdd_pair = if has_dynamic_heads {
                    let (w_ht, b_ht) = params
                        .pdd_heads
                        .and_then(|hs| hs.get(s_idx))
                        .ok_or_else(|| {
                            invalid_op("sample_h3_image_dit_with_kv_cache", format!("missing pdd_head.{s_idx}"))
                        })?;
                    Some((req.import(w_ht.clone()).await?, req.import(b_ht.clone()).await?))
                } else {
                    None
                };
                let op_scalars = if latent_blend.is_some() {
                    let sn = times[s_idx + 1];
                    let inv_dt = if dt.abs() > 1e-6 { 1.0 / dt } else { 0.0 };
                    let strength = if s_idx < clamp_steps && dt.abs() > 1e-6 { 1.0 } else { 0.0 };
                    Some((
                        req.import(HostTensor::from_f32(&[sn], vec![1, 1])?).await?,
                        req.import(HostTensor::from_f32(&[1.0 - sn], vec![1, 1])?).await?,
                        req.import(HostTensor::from_f32(&[inv_dt], vec![1, 1])?).await?,
                        req.import(HostTensor::from_f32(&[strength], vec![1, 1])?).await?,
                    ))
                } else {
                    None
                };
                let v_offset = live_tail_offset;
                let proj_name = if has_dynamic_heads {
                    "proj_out".to_owned()
                } else {
                    format!("pdd_proj_out.{s_idx}")
                };
                let next_v = req
                    .compute(
                        &(
                            (&cur, &norm_out_dev, &cur_v, &dt_dev),
                            pdd_pair.as_ref().map(|(w, b)| (w, b)),
                            latent_blend.as_ref(),
                            op_scalars.as_ref(),
                        ),
                        |ops, ((hid, norm_out, xv, dt_v), pdd_v, lb, opsc)| {
                            let v_h = if v_offset == 0 && ops.shape(hid)?[0] == params.target_len {
                                hid
                            } else {
                                ops.slice(hid, 0, v_offset, params.target_len)?
                            };
                            let v_pred = project_h3_modality_velocity_f32(
                                ops,
                                cfg,
                                v_h,
                                params.target_len,
                                norm_out,
                                0,
                                &proj_name,
                                patch_dim,
                                pdd_v,
                            )?;
                            let v_eff = match (lb, opsc) {
                                (Some((z0, eps0, kw)), Some((w_z0, w_eps0, inv_dt, str_v))) => {
                                    blend_flow_outpaint_velocity(
                                        ops, v_pred, xv, z0, eps0, kw, w_z0, w_eps0, inv_dt, str_v,
                                    )?
                                }
                                _ => v_pred,
                            };
                            ops.add(xv, ops.scale_by(v_eff, dt_v)?)
                        },
                    )
                    .await?;
                cur_v = next_v;
            }
            H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
                let a_offset = live_tail_offset;
                let v_offset = a_offset + audio_rows;
                let cur_a_in = cur_a.as_ref().expect("CoupledAudio initialized audio stream");
                let mut outs = req
                    .compute_many(
                        &((&cur, &norm_out_dev), (&cur_v, cur_a_in, &dt_dev)),
                        |ops, ((hid, norm_out), (xv, xa, dt_v))| {
                            let v_h = ops.slice(hid, 0, v_offset, params.target_len)?;
                            let v_pred = project_h3_modality_velocity_f32(
                                ops,
                                cfg,
                                v_h,
                                params.target_len,
                                norm_out,
                                0,
                                "proj_out",
                                patch_dim,
                                None,
                            )?;
                            let next_v = ops.add(xv, ops.scale_by(v_pred, dt_v)?)?;
                            let a_h = ops.slice(hid, 0, a_offset, audio_rows)?;
                            let a_pred = project_h3_modality_velocity_f32(
                                ops,
                                cfg,
                                a_h,
                                audio_rows,
                                norm_out,
                                1,
                                "audio_proj_out",
                                audio_dim,
                                None,
                            )?;
                            let next_a = ops.add(xa, ops.scale_by(a_pred, dt_v)?)?;
                            Ok(vec![next_v, next_a])
                        },
                    )
                    .await?;
                cur_a = Some(outs.pop().expect("next_a"));
                cur_v = outs.pop().expect("next_v");
            }
        }

        drop((cur, adaln_dev, norm_out_dev, dt_dev));
        req.sync_compute()?;
        req.sampled(s_idx + 1, num_steps, "denoising", true);

        if matches!(
            req.check_yield_at_step(s_idx, num_steps)?,
            YieldCheck::YieldNow
        ) {
            drop(kv_cache);
            let state = req.readback(&cur_v).await?;
            let audio_state = match cur_a.as_ref() {
                Some(ca) => Some(req.readback(ca).await?),
                None => None,
            };
            let refined_text_ht = req.readback(refined_text).await?;
            let cond_rows_ht = match cond_dev {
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
            return Ok(H3ImageSampleOutcome::Paused(H3ImagePausedState {
                next_step: s_idx + 1,
                total_steps: num_steps,
                state,
                audio_state,
                refined_text: refined_text_ht,
                cond_rows: cond_rows_ht,
                latent_blend: latent_blend_ht,
            }));
        }
        let _ = req.maybe_yield(s_idx, num_steps)?;
        s_idx += 1;
    }

    let kv_stats = kv_cache.stats().ok();
    // Release all Tier 0 VRAM / Tier 1 pinned host RAM / Tier 2 ephemeral disk files immediately
    // BEFORE latent readback and VAE decode.
    drop(kv_cache);

    tracing::info!(
        capture_steps,
        cached_steps,
        ?kv_policy,
        refresh_step = ?active_refresh_step,
        live_text_tokens = p_len,
        cached_cond_tokens = u_len,
        live_tokens = live_len,
        kv_storage = ?params.kv_policy.storage_dtype,
        vram_layers = kv_stats.as_ref().map_or(0, |s| s.vram_layers),
        host_layers = kv_stats.as_ref().map_or(0, |s| s.host_layers),
        disk_layers = kv_stats.as_ref().map_or(0, |s| s.disk_layers),
        prefetch_hits = kv_stats.as_ref().map_or(0, |s| s.prefetch_hits),
        prefetch_misses = kv_stats.as_ref().map_or(0, |s| s.prefetch_misses),
        elapsed_ms = format_args!("{:.1}", t_run.elapsed().as_secs_f64() * 1000.0),
        "H3-Image 3-tier KvCache denoising complete"
    );

    let denoised_rows = req.readback(&cur_v).await?.to_f32()?;
    req.check_cancelled()?;
    Ok(H3ImageSampleOutcome::Completed(denoised_rows))
}

#[allow(clippy::too_many_arguments)]
fn h3_image_step_forward<'g>(
    ops: &Ops<'g>,
    cfg: &MinimaxH3Config,
    base_spec: &H3Ref2VaStepSpec,
    v_x: Value<'g>,
    a_x: Option<Value<'g>>,
    st: &Step<'g>,
    static_v: Option<Value<'g>>,
    cos_v: Value<'g>,
    sin_v: Value<'g>,
    step_idx: usize,
    video_proj_name: Option<String>,
    pdd_v: Option<(Value<'g>, Value<'g>)>,
) -> AuthorResult<(Option<Value<'g>>, Option<Value<'g>>)> {
    let mut spec = base_spec.clone();
    spec.blocks.step_idx = step_idx;
    spec.video_proj_name = video_proj_name;
    forward_h3_ref2va_dit_velocities(
        ops, cfg, &spec, v_x, a_x, static_v, None,
        st.tensor("adaln")?, st.tensor("norm_out")?, cos_v, sin_v, pdd_v, None,
    )
}

/// Execute the full on-device H3 image denoising loop through the unified
/// [`forward_h3_ref2va_dit_velocities`] DiT forward pass (`Request::sample_resumable` for
/// single-stream `minimax-h3-image`, `Request::sample_streams_resumable` for coupled 2-stream
/// `p-h3-image`), returning either denoised target patch rows (`[target_len * patch_dim]` in `f32`)
/// or the compact step-boundary pause state (`cr-497`).
pub(crate) async fn sample_h3_image_dit<'r>(
    req: &mut Request<'r>,
    refined_text: &Tensor<'r>,
    input: H3ImageSampleInput,
    params: &H3ImageSampleParams<'_>,
) -> AuthorResult<H3ImageSampleOutcome> {
    req.stage("denoising");

    let (h_dim, patch_dim) = (params.dit_cfg.hidden_size as usize, params.dit_cfg.video_patch_dim() as usize);
    let num_steps = params.step_slot_timesteps.len();
    if num_steps == 0 || params.step_norm_timesteps.len() != num_steps || params.sigmas.len() != num_steps + 1 {
        return Err(invalid_op(
            "sample_h3_image_dit",
            format!("inconsistent schedule lengths: slot={num_steps} norm={} sigmas={}", params.step_norm_timesteps.len(), params.sigmas.len()),
        ));
    }
    if let H3ImageSampleMode::CoupledAudio { audio_dim, .. } = params.mode
        && audio_dim != params.dit_cfg.audio_in_channels as usize
    {
        return Err(AuthorError::InvalidShape {
            op: "sample_h3_image_dit".into(),
            detail: format!("CoupledAudio audio_dim {audio_dim} != dit_cfg.audio_in_channels {}", params.dit_cfg.audio_in_channels),
        });
    }

    let (start_step, cond_dev, init_v, init_a, fresh_outpaint, resumed_blend) = match input {
        H3ImageSampleInput::Fresh {
            cond_rows_f32,
            target_rows_f32,
            dummy_audio_f32,
            latent_outpaint,
        } => {
            let cond_dev = match (params.cond_len > 0, cond_rows_f32.as_deref()) {
                (true, Some(rows)) => {
                    Some(req.import(HostTensor::from_f32(rows, vec![params.cond_len, patch_dim])?).await?)
                }
                (false, None) => None,
                _ => return Err(invalid_op("sample_h3_image_dit", format!("inconsistent cond_rows_f32 for cond_len={}", params.cond_len))),
            };
            let init_v = req.import(HostTensor::from_f32(&target_rows_f32, vec![params.target_len, patch_dim])?).await?;
            let init_a = match params.mode {
                H3ImageSampleMode::PddSingle { .. } => None,
                H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
                    let audio = dummy_audio_f32.as_deref().ok_or_else(|| {
                        invalid_op("sample_h3_image_dit", "CoupledAudio requires dummy_audio_f32")
                    })?;
                    Some(req.import(HostTensor::from_f32(audio, vec![audio_rows, audio_dim])?).await?)
                }
            };
            (0usize, cond_dev, init_v, init_a, latent_outpaint, None)
        }
        H3ImageSampleInput::Resumed {
            start_step,
            state,
            audio_state,
            cond_rows,
            latent_blend,
        } => {
            const OP: &str = "sample_h3_image_dit::resume";
            let f32_dt = TensorDtypeCheck::Exact(DType::F32);
            if start_step == 0 || start_step >= num_steps {
                return Err(invalid_op(OP, format!("resumed start_step {start_step} outside 1..{num_steps}")));
            }
            expect_tensor(&state, &[params.target_len, patch_dim], f32_dt, OP, "state")?;
            let init_a = match (params.mode, audio_state) {
                (H3ImageSampleMode::PddSingle { .. }, None) => None,
                (H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim }, Some(a_ht)) => {
                    expect_tensor(&a_ht, &[audio_rows, audio_dim], f32_dt, OP, "audio_state")?;
                    Some(req.import(a_ht).await?)
                }
                _ => return Err(invalid_op(OP, "audio_state presence mismatches H3ImageSampleMode")),
            };
            let cond_dev = match (params.cond_len > 0, cond_rows) {
                (true, Some(ht)) => {
                    expect_tensor(&ht, &[params.cond_len, patch_dim], f32_dt, OP, "cond_rows")?;
                    Some(req.import(ht).await?)
                }
                (false, None) => None,
                _ => return Err(invalid_op(OP, format!("inconsistent cond_rows for cond_len={}", params.cond_len))),
            };
            if let Some(ref blend) = latent_blend {
                if !matches!(params.mode, H3ImageSampleMode::PddSingle { .. }) {
                    return Err(invalid_op(OP, "latent_blend checkpoint only valid for PddSingle mode"));
                }
                expect_flow_outpaint_host(blend, params.target_len, patch_dim, OP)?;
            }
            let init_v = req.import(state).await?;
            (start_step, cond_dev, init_v, init_a, None, latent_blend)
        }
    };

    // Pre-project static `[refined_text | proj_in(cond_rows)]` ONCE before step 0 (mirrors
    // `runner.rs::forward_h3_project_static_rows`, eliminating redundant `proj_in(cond)` every step).
    let static_len = params.text_len + params.cond_len;
    let static_packed: Option<Tensor<'r>> = if static_len == 0 {
        None
    } else if params.cond_len == 0 && refined_text.dtype() == DType::Bf16 {
        Some(refined_text.clone())
    } else {
        Some(
            req.compute(&(refined_text, cond_dev.as_ref()), |ops, (txt_v, cv_opt)| {
                let mut parts = Vec::with_capacity(2);
                if params.text_len > 0 {
                    parts.push(cast_if_needed(ops, txt_v, DType::Bf16)?);
                }
                if let Some(cv) = cv_opt && params.cond_len > 0 {
                    let c_h = linear_auto_cast(ops, "proj_in", cv, h_dim, BiasMode::Required)?;
                    parts.push(cast_if_needed(ops, c_h, DType::Bf16)?);
                }
                if parts.len() == 1 { Ok(parts[0]) } else { ops.concat(&parts, 0) }
            })
            .await?,
        )
    };

    let (cos_f32, sin_f32) = build_h3_rope_tables(
        params.position_ids, params.dit_cfg.rope_freq_dim, params.dit_cfg.rope_theta,
    );
    let half = params.dit_cfg.rotary_dim() / 2;
    let cos_dev = req.import(HostTensor::from_f32(&cos_f32, vec![params.total_tokens, half])?).await?;
    let sin_dev = req.import(HostTensor::from_f32(&sin_f32, vec![params.total_tokens, half])?).await?;

    let fold_norm_weights = params.block_norm_weights.is_some();
    let mem_capture = req.memory_phase(MemoryPhase::PreDenoise {
        rows: params.total_tokens,
        ffn_dim: params.dit_cfg.ffn_dim as usize,
    });
    let ff_stripes = mem_capture.ffn_row_stripes;
    let mut pack_runs = Vec::with_capacity(3);
    if static_len > 0 {
        pack_runs.push(H3PackRun::Static { offset: 0, len: static_len });
    }
    let target_audio_len = match params.mode {
        H3ImageSampleMode::PddSingle { .. } => 0,
        H3ImageSampleMode::CoupledAudio { audio_rows, .. } => {
            pack_runs.push(H3PackRun::TargetAudio { offset: 0, len: audio_rows });
            audio_rows
        }
    };
    pack_runs.push(H3PackRun::TargetVideo { offset: 0, len: params.target_len });

    let whole_step = H3DitBlockSpec {
        segments: params.segments.to_vec(),
        step_idx: 0,
        total_steps: num_steps,
        global_seq_len: params.total_tokens,
        protected_prefix: static_len,
        attn_policy: params.attn_policy.clone(),
        outlier_key_blocks: params.outlier_key_blocks.to_vec(),
        sequence_parallel: false,
        ff_stripes,
        fold_norm_weights,
    };

    // 3-tier FP8/BF16 `strassen::KvCache` path (`cr-595` / `cr-612`): engaged on non-`Exact`
    // profiles when sufficient step-invariant conditioning reference tokens
    // (`cond_len >= min_cond_tokens`) are present, >= 2 steps remain, AND `Request::place_kv_cache`
    // confirms the model's blocks fit beside the cache on the card (or in pinned host RAM).
    // Text tokens `P = [0..text_len)` stay live on every step (they receive step-varying
    // `AdaLN(ts[s_idx])`); only step-invariant `U = [text_len..text_len+cond_len)` is cached.
    if params.kv_policy.enabled
        && params.cond_len > 0
        && params.cond_len >= params.kv_policy.min_cond_tokens
        && static_len > 0
        && params.dit_cfg.num_layers > 0
        && num_steps.saturating_sub(start_step) >= 2
        && h3_cond_span_is_step_invariant(
            params.segments,
            params.step_slot_timesteps,
            start_step,
            num_steps,
            params.text_len,
            params.cond_len,
        )
        && let Some(ref static_dev) = static_packed
        && let Some(resolved_kv_policy) = h3_image_kv_cache_place(
            req,
            params.dit_cfg,
            &whole_step,
            params.total_tokens,
            params.cond_len,
            num_steps,
            params.kv_policy.storage_dtype,
            params.kv_policy.policy,
        )?
    {
        return sample_h3_image_dit_with_kv_cache(
            req,
            refined_text,
            cond_dev.as_ref(),
            static_dev,
            init_v,
            init_a,
            fresh_outpaint,
            resumed_blend,
            &cos_f32,
            &sin_f32,
            &cos_dev,
            &sin_dev,
            &pack_runs,
            target_audio_len,
            start_step,
            ff_stripes,
            resolved_kv_policy,
            params,
        )
        .await;
    }

    let base_spec = H3Ref2VaStepSpec {
        blocks: whole_step,
        pack_runs,
        target_video_len: params.target_len,
        target_audio_len,
        update_video: true,
        update_audio: target_audio_len > 0,
        video_proj_name: None,
    };

    let pack_adaln_range = |range: std::ops::Range<usize>| -> AuthorResult<Vec<(HostTensor, HostTensor)>> {
        params.step_slot_timesteps[range.clone()]
            .iter()
            .zip(params.step_norm_timesteps[range].iter())
            .map(|(slot_ts, norm_ts)| {
                params
                    .adaln_source
                    .pack_step_tensors_with_norms(
                        params.dit_cfg.num_layers, h_dim, params.segments, slot_ts, norm_ts,
                        DType::Bf16, params.block_norm_weights,
                    )
                    .map_err(|e| invalid_op("pack_step_tensors_with_norms", e))
            })
            .collect()
    };

    let (sample_outcome, latent_blend): (SampleOutcome<'r, Tensor<'r>>, Option<FlowOutpaintDevice<'r>>) =
        match params.mode {
            H3ImageSampleMode::PddSingle { has_dynamic_heads } => {
                let sampler = build_h3_times_sampler(params.sigmas, pack_adaln_range(0..num_steps)?, params.pdd_heads)?;
                let (sampler, latent_blend) = if let Some((z0, kw)) = fresh_outpaint.as_ref() {
                    prepare_flow_outpaint_from_host(req, sampler, z0, &init_v, kw, params.target_len, patch_dim, true).await?
                } else if let Some((z0, eps0, kw)) = resumed_blend {
                    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
                    let sampler = attach_flow_outpaint_tables(sampler, &steps_vec, true)?;
                    (sampler, Some((req.import(z0).await?, req.import(eps0).await?, req.import(kw).await?)))
                } else {
                    (sampler, None)
                };
                let cond = (static_packed.as_ref(), &cos_dev, &sin_dev, &latent_blend);
                let out = req
                    .sample_resumable(init_v, start_step, &sampler, &cond, |ops, cur_x, st, (static_v, cos_v, sin_v, lb)| {
                        let step_idx = if params.attn_policy.backend.is_sparse() { st.index() } else { 0 };
                        let (proj, pdd_v) = if has_dynamic_heads {
                            (None, Some((st.tensor("pdd_head_w")?, st.tensor("pdd_head_b")?)))
                        } else {
                            (Some(format!("pdd_proj_out.{}", st.index())), None)
                        };
                        let (v_pred, _) = h3_image_step_forward(
                            ops, params.dit_cfg, &base_spec, cur_x, None, st, static_v, cos_v, sin_v,
                            step_idx, proj, pdd_v,
                        )?;
                        let v_pred = v_pred.ok_or_else(|| invalid_op("sample_h3_image_dit", "missing video velocity"))?;
                        apply_flow_outpaint_velocity(ops, v_pred, cur_x, st, lb)
                    })
                    .await?;
                (out, latent_blend)
            }
            H3ImageSampleMode::CoupledAudio { .. } => {
                let init_a = init_a.expect("CoupledAudio initialized audio stream");
                let times: Vec<f32> = params.sigmas.iter().map(|&s| 1.0_f32 - s).collect();
                let dts: Vec<f32> = times[start_step..].windows(2).map(|w| w[1] - w[0]).collect();
                let (blk_adalns, norm_adalns): (Vec<_>, Vec<_>) =
                    pack_adaln_range(start_step..num_steps)?.into_iter().unzip();
                let sched = StreamUpdateSchedule::from_dts(dts)?;
                let ms_sampler = MultiStreamSampler::new(vec![sched.clone(), sched])?
                    .with_step_window(start_step, num_steps)?
                    .with_progress_stage(Some("denoising"))
                    .with_tensor_table("adaln", blk_adalns)?
                    .with_tensor_table("norm_out", norm_adalns)?;
                let cond = (static_packed.as_ref(), &cos_dev, &sin_dev);
                let out = match req
                    .sample_streams_resumable(vec![init_v, init_a], &ms_sampler, &cond, |ops, xs, st, (static_v, cos_v, sin_v)| {
                        let step_idx = if params.attn_policy.backend.is_sparse() { start_step + st.index() } else { 0 };
                        let (v_pred, a_pred) = h3_image_step_forward(
                            ops, params.dit_cfg, &base_spec, xs[0], Some(xs[1]), st, static_v, cos_v, sin_v,
                            step_idx, None, None,
                        )?;
                        Ok(vec![v_pred, a_pred])
                    })
                    .await?
                {
                    SampleOutcome::Completed(mut ts) => SampleOutcome::Completed(ts.remove(0)),
                    SampleOutcome::Paused { state_tensors, next_step, total_steps } => {
                        SampleOutcome::Paused { state_tensors, next_step, total_steps }
                    }
                };
                (out, None)
            }
        };

    match sample_outcome {
        SampleOutcome::Completed(final_v) => {
            let denoised_rows = req.readback(&final_v).await?.to_f32()?;
            req.check_cancelled()?;
            Ok(H3ImageSampleOutcome::Completed(denoised_rows))
        }
        SampleOutcome::Paused { state_tensors, next_step, total_steps } => {
            let mut it = state_tensors.into_iter();
            let cur_v = it.next().ok_or_else(|| {
                invalid_op("sample_h3_image_dit::pause", "paused sampler returned empty state_tensors")
            })?;
            let state = req.readback(&cur_v).await?;
            let audio_state = match it.next() { Some(cur_a) => Some(req.readback(&cur_a).await?), None => None };
            let refined_text = req.readback(refined_text).await?;
            let cond_rows = match cond_dev.as_ref() { Some(cd) => Some(req.readback(cd).await?), None => None };
            let latent_blend = match latent_blend.as_ref() {
                Some((z0, eps0, kw)) => Some((req.readback(z0).await?, req.readback(eps0).await?, req.readback(kw).await?)),
                None => None,
            };
            Ok(H3ImageSampleOutcome::Paused(H3ImagePausedState {
                next_step, total_steps, state, audio_state, refined_text, cond_rows, latent_blend,
            }))
        }
    }
}

// ============================================================================
// Shared Image Prepare, Trunk Mount, and Package Slot Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_h3_image_prepare_hints<T: Send + Sync + 'static>(
    ctx: &TypedPrepareCtx<'_>,
    prompt: String,
    width: u32,
    height: u32,
    steps: usize,
    seed: u64,
    megapixels: f64,
    aspect_ratio: Option<String>,
    upscale_denoise: Option<f64>,
    edit_preserve: bool,
    ref_prefix: &str,
    references: &[StagedMedia],
    has_edit_target: bool,
    build_prepared: impl FnOnce(Vec<ResolvedImageRef>) -> T,
) -> ModelResult<EntrypointPrepareHints> {
    let staged = stage_image_references(ref_prefix, references, has_edit_target, ctx.is_staged)?;
    let ref_count = references.len();
    let summary = ImageDitPrepareSummary {
        prompt, width, height, steps, seed,
        turbo: false,
        text_tokens: 128,
        reference_tokens: estimate_reference_tokens(width, height, 32, ref_count as u32),
        reference_count: ref_count,
        aspect_ratio,
        guidance_scale: None,
        upscale_denoise,
        edit_preserve,
        transparent: false,
        adjustments: Vec::new(),
        staged_media: staged.staged_media,
        staged_media_digests: staged.staged_media_digests,
        bound_references: staged.bound_references,
    };
    let mut hints = EntrypointPrepareHints::from_image_dit_summary(ctx, summary, build_prepared(staged.resolved));
    hints.set_feature("megapixels", megapixels);
    Ok(hints)
}

pub(crate) type MountedH3ImageDitTrunk = (
    QuantLane,
    Option<H3AdalnSource>,
    Vec<bool>,
    Option<Vec<(Vec<f32>, Vec<f32>)>>,
);

/// Mount an H3 image DiT trunk onto `"model"`, prefetching any selective side-file AdaLN table,
/// detecting outlier blocks, and loading per-block `(norm1.weight, norm2.weight)` for Pass B/E
/// folded-norm execution.
pub(crate) fn mount_h3_image_dit_trunk(
    store: &CheckpointWeightStore,
    primary_ck: &Arc<Checkpoint>,
    dit_cfg: &mut MinimaxH3Config,
    pruned_layout_fallback: Option<&AdalnTableLayout>,
) -> ModelResult<MountedH3ImageDitTrunk> {
    let dit_comp = primary_ck.component("transformer").map_err(|e| ModelError::Weights(e.to_string()))?;
    let dit_lane = detect_component_quant_lane(dit_comp);
    let mut side_tables = None;
    if let Some(needs) = h3_trunk_need_set(primary_ck, "transformer")? {
        prefetch_checkpoint_needs(primary_ck, &needs)?;
        dit_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
        side_tables = load_side_file_adaln_tables(primary_ck, "transformer", "default", dit_cfg)?;
    }
    align_h3_dit_on_store(store, "model", primary_ck, "transformer")?;
    let outlier_key_blocks = detect_outlier_key_blocks(store, "model", dit_cfg.num_layers);
    let block_norm_weights = load_h3_block_norm_weights_from_store(
        store, "model", dit_cfg.num_layers, dit_cfg.hidden_size as usize,
    );
    let static_adaln = if let Some(tbls) = side_tables {
        Some(H3AdalnSource::Tables(tbls))
    } else if let Some(layout) = pruned_layout_fallback {
        Some(
            H3AdalnSource::from_store_tables(
                store, "model", layout.clone(), dit_cfg.num_layers, dit_cfg.hidden_size as usize,
            )
            .map_err(|e| ModelError::Weights(e.to_string()))?,
        )
    } else {
        let tbls = load_base_adaln_tables_from_checkpoint(primary_ck, "transformer", dit_cfg)?;
        if dit_cfg.modulation == MinimaxH3Modulation::AdalnPruned && tbls.is_none() {
            return Err(ModelError::Weights("H3 image AdaLN-pruned checkpoint missing baked AdaLN tables".into()));
        }
        tbls.map(H3AdalnSource::Tables)
    };
    Ok((dit_lane, static_adaln, outlier_key_blocks, block_norm_weights))
}

pub(crate) fn h3_image_package_with_vae_slots(
    pkg: TypedEntrypointPackage,
    text_template: TextEncodeRequest,
    extra_roles: &'static [&'static str],
    warm_key: impl Fn(&WeightSlots) -> Option<WarmSessionKeySpec> + Send + Sync + 'static,
) -> TypedEntrypointPackage {
    pkg.with_resolve_alias(|_, ep, _| ep.trim().eq_ignore_ascii_case("image").then_some("generate"))
        .map_mount_plan(move |weights, _, plan| {
            let mut plan = plan.with_host_text_encoder_template(text_template.clone());
            for slot in &mut plan.slots {
                if slot.slot_name == "vae" {
                    slot.slot_name = VAE_DECODER_SLOT.into();
                }
            }
            plan.declared_roles.retain(|r| r != "vae");
            plan.declared_roles.extend(extra_roles.iter().map(|&r| r.into()));
            plan.warm_key = warm_key(weights);
            Ok(plan)
        })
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
    /// Whether Workflow (1) pure outpaint pastes original interior pixels (`true`) or performs
    /// colour-only matching (`false`, when source was upscaled `> 1.25x`).
    pub(crate) outpaint_paste: bool,
    /// Optional `(primary_ref_artifact_id, edit_frame, model_label)` for automatic drift-less
    /// localized edit snapback (`cr-667`) on in-place `<edit:name>` runs (non-upscale, non-outpaint).
    pub(crate) in_place_snapback: Option<(&'a str, Option<EditFrame>, &'a str)>,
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
    let chunk = decode_h3_vit_image_rgb8(
        req,
        VAE_DECODER_SLOT,
        spec.dec_cfg,
        latent,
        spec.latent_shape,
        spec.vae_decoder_dtype,
        true,
        cur_free,
        spec.relieve_bytes,
    )
    .await
    .map_err(|e| e.into_author_error(spec.decode_op_name))?;

    let (out_w, out_h) = (chunk.width as u32, chunk.height as u32);
    let rgb = if let (Some(src), Some(mask)) = (raw_edit_source, outpaint_mask) {
        let mut rgba = strassen_media::image::rgb8_to_rgba8(&chunk.data);
        paste_original_rgba8(&mut rgba, src, mask, spec.outpaint_paste)
            .map_err(|e| invalid_op("paste_original_rgba8", e))?;
        strassen_media::image::rgba8_to_rgb8(&rgba)
    } else if let Some((ref_artifact_id, edit_frame, model_label)) = spec.in_place_snapback {
        let src = load_full_res_edit_snapback_source(
            req,
            ref_artifact_id,
            edit_frame,
            "h3_image::edit_snapback",
        )
        .await?;
        apply_in_place_edit_snapback_rgb8(&src, chunk.data, out_w, out_h, model_label)?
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

        let coupled_times: Vec<f32> = ph3_sigs[5..].iter().map(|&s| 1.0_f32 - s).collect();
        let coupled_dts: Vec<f32> = coupled_times.windows(2).map(|w| w[1] - w[0]).collect();
        let (blk_t, norm_t): (Vec<_>, Vec<_>) = dummy_pairs(PH3_IMAGE_STEPS - 5, [2, 2], [2]).into_iter().unzip();
        let sched = StreamUpdateSchedule::from_dts(coupled_dts).unwrap();
        let coupled_ms = MultiStreamSampler::new(vec![sched.clone(), sched])
            .unwrap()
            .with_tensor_table("adaln", blk_t)
            .unwrap()
            .with_tensor_table("norm_out", norm_t)
            .unwrap();
        let (out_v, out_a) = host
            .run_request(&mut env, PH3_IMAGE_STEPS - 5, move |req| {
                Box::pin(async move {
                    let v0 = req.import(HostTensor::from_f32(&[1.0, -2.0, 3.0, -4.0], [2, 2])?).await?;
                    let a0 = req.import(HostTensor::from_f32(&[0.5, -0.5], [1, 2])?).await?;
                    let fins = req
                        .sample_streams(vec![v0, a0], &coupled_ms, &(), |_ops, xs, st, ()| {
                            let _ = (st.tensor("adaln")?, st.tensor("norm_out")?);
                            Ok(vec![Some(xs[0]), Some(xs[1])])
                        })
                        .await?;
                    Ok((req.readback(&fins[0]).await?.to_f32()?, req.readback(&fins[1]).await?.to_f32()?))
                })
            })
            .unwrap();
        let mut exp_v = [1.0_f32, -2.0, 3.0, -4.0];
        let mut exp_a = [0.5_f32, -0.5];
        for i in 5..PH3_IMAGE_STEPS {
            let dt = ph3_sigs[i] - ph3_sigs[i + 1];
            for slot in &mut exp_v { *slot += dt * *slot; }
            for slot in &mut exp_a { *slot += dt * *slot; }
        }
        assert_eq!(out_v, exp_v);
        assert_eq!(out_a, exp_a);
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
            ref_compressed_coords: None,
            primary_ref_rope_offset: None,
            outpaint_paste: false,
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
                audio_state: None,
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
        assert!(!dec_h3.meta.outpaint_paste, "outpaint_paste=false must round-trip through checkpoint");
        assert_eq!(dec_h3.meta.token_tags, vec![1, 0]);
        assert_eq!(dec_h3.state, state);
        assert!(dec_h3.audio_state.is_none());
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

        // P-H3-Image coupled 2-stream `(state, audio_state)` + `first_step = 2` upscale checkpoint.
        let ph3_v = HostTensor::from_f32(&[1.0_f32, 2.0, 3.0, 4.0, -0.5, 0.5, 0.1, -0.1], [2, 4]).unwrap();
        let ph3_a = HostTensor::from_f32(&[0.2_f32, 0.3], [1, 2]).unwrap();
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
            ref_compressed_coords: None,
            primary_ref_rope_offset: None,
            outpaint_paste: true,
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
                state: ph3_v.clone(),
                audio_state: Some(ph3_a.clone()),
                refined_text: text.clone(),
                cond_rows: None,
                latent_blend: None,
            },
            ph3_meta.clone(),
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
        assert_eq!(dec_ph3.state, ph3_v);
        assert_eq!(dec_ph3.audio_state.as_ref(), Some(&ph3_a));
        assert!(dec_ph3.latent_blend.is_none());
        assert!(
            decode_h3_image_resume_checkpoint(
                &raw_ph3[..raw_ph3.len() - 3], H3ImageCheckpointKind::PH3Image, &ph3_expect,
            )
            .is_err()
        );
        // Workflow (2) `primary_ref_rope_offset` round-trips cleanly and rejects out-of-bounds offsets fail-closed (`cr-665`).
        let mut wf2_meta = base_meta.clone();
        wf2_meta.cond_len = 1;
        wf2_meta.ref_grids = vec![(2, 2)];
        wf2_meta.primary_ref_rope_offset = Some((0, 1));
        let cond_1 = HostTensor::from_f32(&[0.75_f32; 4], [1, 4]).unwrap();
        let raw_wf2 = build_h3_image_checkpoint_writer(
            H3ImageCheckpointKind::MinimaxH3Image,
            H3ImagePausedState {
                next_step: 2,
                total_steps: 6,
                state: state.clone(),
                audio_state: None,
                refined_text: text.clone(),
                cond_rows: Some(cond_1.clone()),
                latent_blend: None,
            },
            wf2_meta.clone(),
            None,
            None,
        )
        .unwrap()
        .finish()
        .unwrap();
        let (dec_wf2, _, _) = decode_h3_image_resume_checkpoint(
            &raw_wf2, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, false),
        )
        .unwrap();
        assert_eq!(dec_wf2.meta.primary_ref_rope_offset, Some((0, 1)));
        assert!(dec_wf2.latent_blend.is_none());
        assert!(dec_wf2.outpaint_mask.is_none());

        let mut bad_offset_meta = wf2_meta;
        bad_offset_meta.primary_ref_rope_offset = Some((0, 2)); // 2 + (2/2) = 3 > target_lat_w/2 (2)
        let raw_bad_off = build_h3_image_checkpoint_writer(
            H3ImageCheckpointKind::MinimaxH3Image,
            H3ImagePausedState {
                next_step: 2,
                total_steps: 6,
                state: state.clone(),
                audio_state: None,
                refined_text: text.clone(),
                cond_rows: Some(cond_1),
                latent_blend: None,
            },
            bad_offset_meta,
            None,
            None,
        )
        .unwrap()
        .finish()
        .unwrap();
        assert!(
            decode_h3_image_resume_checkpoint(
                &raw_bad_off, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, false),
            )
            .is_err(),
            "out-of-bounds primary_ref_rope_offset must fail closed"
        );
        // Missing audio_state in CoupledAudio and unexpected audio_state in PddSingle fail closed.
        let raw_ph3_missing_a = build_h3_image_checkpoint_writer(
            H3ImageCheckpointKind::PH3Image,
            H3ImagePausedState {
                next_step: 3, total_steps: 6, state: ph3_v, audio_state: None,
                refined_text: text.clone(), cond_rows: None, latent_blend: None,
            },
            ph3_meta, None, None,
        )
        .unwrap()
        .finish()
        .unwrap();
        assert!(decode_h3_image_resume_checkpoint(&raw_ph3_missing_a, H3ImageCheckpointKind::PH3Image, &ph3_expect).is_err());
        let raw_h3_extra_a = build_h3_image_checkpoint_writer(
            H3ImageCheckpointKind::MinimaxH3Image,
            H3ImagePausedState {
                next_step: 2, total_steps: 6, state: state.clone(), audio_state: Some(ph3_a),
                refined_text: text.clone(), cond_rows: Some(cond.clone()), latent_blend: None,
            },
            base_meta.clone(), None, None,
        )
        .unwrap()
        .finish()
        .unwrap();
        assert!(decode_h3_image_resume_checkpoint(&raw_h3_extra_a, H3ImageCheckpointKind::MinimaxH3Image, &base_expect(false, true)).is_err());

        // Adversarial resume validation & overflow-safe layout checks (`cr-497`).
        let pack_h3 = |meta: H3ImageResumeMeta, txt: &HostTensor| {
            build_h3_image_checkpoint_writer(
                H3ImageCheckpointKind::MinimaxH3Image,
                H3ImagePausedState {
                    next_step: 2,
                    total_steps: 6,
                    state: state.clone(),
                    audio_state: None,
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
        use strassen_model::InvokeMeta;

        use crate::p_h3_image::ph3_image_timesteps;

        let mut dit_cfg = MinimaxH3Config::fl2va();
        dit_cfg.num_layers = 1;
        dit_cfg.num_refiner_layers = 0;
        dit_cfg.hidden_size = 8;
        dit_cfg.text_dim = 8;
        dit_cfg.num_attention_heads = 1;
        dit_cfg.attention_head_dim = 8;
        dit_cfg.ffn_dim = 16;
        dit_cfg.in_channels = 1; // video_patch_dim = 1 * 2 * 2 = 4
        dit_cfg.audio_in_channels = 4;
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
        let norm1_w = [1.0_f32, 0.85, 1.15, 0.95, 1.05, 0.9, 1.1, 1.0];
        let norm2_w = [0.95_f32, 1.1, 0.9, 1.05, 0.85, 1.15, 1.0, 0.92];
        store.insert_bf16("model", format!("{bp}.norm1.weight"), [h], &norm1_w).unwrap();
        store.insert_bf16("model", format!("{bp}.norm2.weight"), [h], &norm2_w).unwrap();
        let folded_norms = load_h3_block_norm_weights_from_store(&store, "model", 1, h).expect("block norms");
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

        let mut host = HostAuthorSession::open_cpu(
            strassen::engine::Engine::cpu(strassen::SmArch::Sm89),
            Arc::clone(&store),
        )
        .unwrap()
        .with_default_slot("model");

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

        let run_h3_seg = |host: &mut HostAuthorSession, resume: Option<Vec<u8>>, pause_after: Option<usize>, use_folded: bool|
            -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)>
        {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_after.is_some() {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            });
            let (cfg_c, adaln_c, segs_c, slot_c, norm_c, heads_c, pos_c, norms_c) = (
                dit_cfg.clone(), h3_adaln.clone(), h3_segs.clone(), h3_slot_ts.clone(),
                h3_norm_ts.clone(), h3_pdd_heads.clone(), h3_pos.clone(),
                use_folded.then(|| folded_norms.clone()),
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
                                    audio_state: None,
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
                            block_norm_weights: norms_c.as_deref(),
                            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
                            kv_policy: H3ImageKvPolicy::disabled(),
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
                                ref_compressed_coords: None,
                                primary_ref_rope_offset: None,
                                outpaint_paste: true,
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
                    state: Some(state), next_step, total_steps,
                }) => Err((next_step, total_steps, state.bytes().to_vec())),
                Err(other) => panic!("unexpected h3-image error: {other:?}"),
            }
        };

        let h3_full = run_h3_seg(&mut host, None, None, true).unwrap();
        let h3_unfolded = run_h3_seg(&mut host, None, None, false).unwrap();
        let h3_max_diff = h3_full.iter().zip(h3_unfolded.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(h3_max_diff < 5e-3, "minimax-h3-image folded vs unfolded norm max_diff={h3_max_diff}");
        // Pause at step 1 (inside early outpaint clamp window!) -> step 2 -> complete (6 steps).
        let (ns1, tot1, ck1) = run_h3_seg(&mut host, None, Some(1), true).unwrap_err();
        assert_eq!((ns1, tot1), (1, H3_IMAGE_STEPS));
        let (ns2, tot2, ck2) = run_h3_seg(&mut host, Some(ck1), Some(2), true).unwrap_err();
        assert_eq!((ns2, tot2), (2, H3_IMAGE_STEPS));
        let h3_resumed = run_h3_seg(&mut host, Some(ck2), None, true).unwrap();
        assert_eq!(
            h3_resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            h3_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "minimax-h3-image pause+resume with PDD heads + LatentEarly outpaint must be bit-exact"
        );

        // --- Case 2: P-H3-Image (CoupledAudio via sample_streams_resumable + upscale `first_step = 2`) ---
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

        let run_ph3_seg = |host: &mut HostAuthorSession, resume: Option<Vec<u8>>, pause_after: Option<usize>, use_folded: bool|
            -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)>
        {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_after.is_some() {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            });
            let (cfg_c, adaln_c, segs_c, slot_c, norm_c, pos_c, norms_c) = (
                dit_cfg.clone(), ph3_adaln.clone(), ph3_segs.clone(), ph3_slot_ts.clone(),
                ph3_norm_ts.clone(), ph3_pos.clone(),
                use_folded.then(|| folded_norms.clone()),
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
                            let st_ht = ck.take_host_tensor("state", &[2, p_dim], TensorDtypeCheck::Exact(DType::F32))?;
                            let au_ht = ck.take_host_tensor("audio_state", &[2, a_dim], TensorDtypeCheck::Exact(DType::F32))?;
                            let ns = ck.next_step;
                            let _ = ck.finish()?;
                            let rt = req.import(rt_ht).await?;
                            (
                                rt,
                                H3ImageSampleInput::Resumed {
                                    start_step: ns,
                                    state: st_ht,
                                    audio_state: Some(au_ht),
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
                            block_norm_weights: norms_c.as_deref(),
                            mode: H3ImageSampleMode::CoupledAudio { audio_rows: 2, audio_dim: a_dim },
                            kv_policy: H3ImageKvPolicy::disabled(),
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
                                ref_compressed_coords: None,
                                primary_ref_rope_offset: None,
                                outpaint_paste: true,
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
                    state: Some(state), next_step, total_steps,
                }) => Err((next_step, total_steps, state.bytes().to_vec())),
                Err(other) => panic!("unexpected p-h3-image error: {other:?}"),
            }
        };

        let ph3_full = run_ph3_seg(&mut host, None, None, true).unwrap();
        let ph3_unfolded = run_ph3_seg(&mut host, None, None, false).unwrap();
        let ph3_max_diff = ph3_full.iter().zip(ph3_unfolded.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(ph3_max_diff < 5e-3, "p-h3-image folded vs unfolded norm max_diff={ph3_max_diff}");
        let (pns1, ptot1, pck1) = run_ph3_seg(&mut host, None, Some(1), true).unwrap_err();
        assert_eq!((pns1, ptot1), (1, ph3_active_steps));
        let (pns2, ptot2, pck2) = run_ph3_seg(&mut host, Some(pck1), Some(2), true).unwrap_err();
        assert_eq!((pns2, ptot2), (2, ph3_active_steps));
        let ph3_resumed = run_ph3_seg(&mut host, Some(pck2), None, true).unwrap();
        assert_eq!(
            ph3_resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ph3_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "p-h3-image CoupledAudio + upscale first_step pause+resume must be bit-exact"
        );
    }

    #[test]
    fn h3_and_ph3_spatial_prune_rope_coords_and_kv_cache_parity_invariants() {
        use std::collections::BTreeMap;
        use strassen::yield_gate::StepYieldGate;
        use strassen_model::InvokeMeta;

        use crate::image_h3::{
            H3_IMAGE_LATENT_CHANNELS, H3_IMAGE_NOISE_AUG, H3_IMAGE_STEPS,
            build_h3_image_packed_layout, build_h3_image_packed_layout_with_compressed_refs,
            h3_image_sigmas_f32, h3_image_timesteps,
            pack_h3_image_condition_and_target_latents_with_prune,
        };
        use crate::p_h3_image::{
            build_ph3_image_packed_layout, build_ph3_image_packed_layout_with_compressed_refs,
            ph3_image_sigmas_f32, ph3_image_timesteps,
        };

        // 1. Continuous `(y, x)` RoPE coordinate invariants for BOTH `minimax-h3-image` and `p-h3-image`:
        //    8×8 latent grid = 4×4 patch grid (16 patches), 2 text tokens, 4×4 target latent (2×2 patches).
        let text_tags = [1u8, 1u8];
        let full_h3 = build_h3_image_packed_layout(&text_tags, &[(8, 8)], 4, 4).unwrap();
        let comp_coords = vec![Some(vec![(0.0_f32, 0.0_f32), (0.5_f32, 2.5_f32), (3.0_f32, 2.0_f32)])];
        let comp_h3 = build_h3_image_packed_layout_with_compressed_refs(
            &text_tags,
            &[(8, 8, None)],
            Some(&comp_coords),
            4,
            4,
        )
        .unwrap();
        assert_eq!(comp_h3.reference_rows, 3);
        assert_eq!(comp_h3.target_rows, full_h3.target_rows);
        // Kept 1×1 patches `(0, 0)` and `(3, 2)` MUST match unpruned FP64 coords bit-for-bit!
        assert_eq!(comp_h3.position_ids[2], full_h3.position_ids[2]);
        assert_eq!(comp_h3.position_ids[4], full_h3.position_ids[2 + 3 * 4 + 2]);
        // 2×2 pooled centroid `(0.5, 2.5)` MUST equal exact unquantized midpoint of patches (0,2), (0,3), (1,2), (1,3)!
        let p02 = full_h3.position_ids[2 + 2];
        let p13 = full_h3.position_ids[2 + 4 + 3];
        let mid = [p02[0], 0.5 * (p02[1] + p13[1]), 0.5 * (p02[2] + p13[2])];
        for axis in 0..3 {
            assert!(
                (comp_h3.position_ids[3][axis] - mid[axis]).abs() < 1e-12,
                "H3 centroid axis {axis} drift: got={} expected={}",
                comp_h3.position_ids[3][axis],
                mid[axis]
            );
        }
        // ALL target image tokens MUST stay bit-exact invariant to reference compression!
        assert_eq!(
            &comp_h3.position_ids[comp_h3.output_indices.clone()],
            &full_h3.position_ids[full_h3.output_indices.clone()]
        );

        // Same continuous RoPE + dummy-audio + target invariance for `p-h3-image`:
        let full_ph3 = build_ph3_image_packed_layout(&text_tags, &[(8, 8)], 4, 4).unwrap();
        let comp_ph3 = build_ph3_image_packed_layout_with_compressed_refs(
            &text_tags,
            &[(8, 8, None)],
            Some(&comp_coords),
            4,
            4,
        )
        .unwrap();
        assert_eq!(comp_ph3.condition_rows, 3);
        assert_eq!(comp_ph3.position_ids[2], full_ph3.position_ids[2]);
        assert_eq!(comp_ph3.position_ids[4], full_ph3.position_ids[2 + 3 * 4 + 2]);
        assert_eq!(
            &comp_ph3.position_ids[comp_ph3.audio_indices.clone()],
            &full_ph3.position_ids[full_ph3.audio_indices.clone()]
        );
        assert_eq!(
            &comp_ph3.position_ids[comp_ph3.target_video_indices.clone()],
            &full_ph3.position_ids[full_ph3.target_video_indices.clone()]
        );

        // 2. White-canvas character sheet compresses cleanly under `Quality` conservative config even
        //    with 0.1% `noise_aug` (0.999), leaves `target_rows` bit-identical, and respects `protect_first_ref`.
        let (rh, rw) = (24u32, 24u32); // 12×12 = 144 patches
        let mut ref_lat = vec![0.0_f32; H3_IMAGE_LATENT_CHANNELS * (rh as usize) * (rw as usize)];
        for py in 0..12 {
            for px in 0..12 {
                let is_fg = (4..8).contains(&py) && (4..8).contains(&px);
                for c in 0..H3_IMAGE_LATENT_CHANNELS {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let val = if is_fg {
                                if (py + px + c + dy + dx).is_multiple_of(2) { 1.5 } else { -1.5 }
                            } else {
                                2.0
                            };
                            ref_lat[(c * rh as usize + py * 2 + dy) * rw as usize + px * 2 + dx] = val;
                        }
                    }
                }
            }
        }
        let ref_noise: Vec<f32> = (0..ref_lat.len()).map(|i| (((i * 37) % 19) as f32 - 9.0) * 0.1).collect();
        let target_init = vec![0.25_f32; H3_IMAGE_LATENT_CHANNELS * 4 * 4];
        let cons = SpatialRefPruneConfig::conservative();
        let pack = |refs: usize, latents: &[f32], guide: Option<&SpatialRgbGuide>, protect_first_ref: bool| {
            pack_h3_image_condition_and_target_latents_with_prune(
                &vec![(rh, rw, latents); refs],
                &vec![(rh, rw, ref_noise.as_slice()); refs],
                &target_init,
                4,
                4,
                H3_IMAGE_NOISE_AUG,
                Some(&cons),
                guide.map(|g| vec![g.clone(); refs]).as_deref(),
                protect_first_ref,
            )
            .unwrap()
        };
        let pruned = pack(2, &ref_lat, None, false);
        assert!(pruned.cond_row_count < 288, "expected white-canvas compression, got {}", pruned.cond_row_count);
        assert!(pruned.ref_compressed_coords.is_some());
        let protected = pack(2, &ref_lat, None, true);
        assert_eq!(protected.cond_row_count, 144 + pruned.cond_row_count / 2, "protect_first_ref must keep ref 0 100% uncompressed");
        assert_eq!(pruned.target_rows, protected.target_rows);

        // 2a. RGB-guided H3 packing compresses noisy unit-variance VAE latents cleanly over a
        //     2×2-patched `(rh/2 × rw/2 = 12×12)` grid while preserving exact mixed 1×1 vectors!
        let noisy_ref_lat: Vec<f32> = (0..ref_lat.len())
            .map(|i| ((((i.wrapping_mul(1_103_515_245).wrapping_add(12345)) >> 8) & 0xff) as f32 / 128.0) - 1.0)
            .collect();
        let (img_h, img_w) = (12 * 16usize, 12 * 16usize);
        let mut sheet_rgb = vec![255u8; img_w * img_h * 3];
        for py in 0..img_h {
            let gy = py / 16;
            for px in 0..img_w {
                let gx = px / 16;
                if (4..8).contains(&gy) && (4..8).contains(&gx) {
                    let off = (py * img_w + px) * 3;
                    let stripe = ((px + py) % 4) < 2;
                    sheet_rgb[off] = if stripe { 200 } else { 30 };
                    sheet_rgb[off + 1] = if stripe { 120 } else { 40 };
                    sheet_rgb[off + 2] = if stripe { 80 } else { 150 };
                }
            }
        }
        let rgb_guide = SpatialRgbGuide::from_rgb8(&sheet_rgb, img_w, img_h, (rh / 2) as usize, (rw / 2) as usize).unwrap();
        assert_eq!(pack(2, &noisy_ref_lat, None, false).cond_row_count, 288, "noisy VAE latents alone must drop 0");
        let noisy_rgb_guided = pack(2, &noisy_ref_lat, Some(&rgb_guide), false);
        assert!(
            noisy_rgb_guided.cond_row_count < 160,
            "RGB-guided H3 packing must compress white margins on noisy latents, got {}",
            noisy_rgb_guided.cond_row_count
        );
        assert!(noisy_rgb_guided.ref_compressed_coords.is_some());
        assert_eq!(noisy_rgb_guided.target_rows, protected.target_rows);
        let lone = pack(1, &noisy_ref_lat, Some(&rgb_guide), false);
        assert_eq!(lone.cond_row_count, 144, "a lone reference stays whole");
        assert!(lone.ref_compressed_coords.is_none());

        // 2a-ii. Targeted `WhiteMarginPruneConfig` (`cr-677`): active even in `Quality`
        // (`prune_cfg = None`) and on a lone non-edit character sheet, preserves 100% of an edit
        // `<Picture 1>` base (`protect_first_ref = true`), and leaves a sage-green wall untouched!
        let wm_cfg = WhiteMarginPruneConfig::default();
        let mut sage_rgb = vec![0u8; img_w * img_h * 3];
        for px in sage_rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&[184, 200, 180]);
        }
        let sage_guide =
            SpatialRgbGuide::from_rgb8(&sage_rgb, img_w, img_h, (rh / 2) as usize, (rw / 2) as usize)
                .unwrap();

        let wm_single_sheet = crate::image_h3::pack_h3_image_condition_and_target_latents_with_pruning(
            &[(rh, rw, &noisy_ref_lat)],
            &[(rh, rw, ref_noise.as_slice())],
            &target_init,
            4,
            4,
            H3_IMAGE_NOISE_AUG,
            None,
            Some(&wm_cfg),
            Some(std::slice::from_ref(&rgb_guide)),
            false,
        )
        .unwrap();
        // 4×4 foreground + 1-token halo = 6×6 = 36 kept / 144 total -> 108 dropped (75%)!
        assert_eq!(wm_single_sheet.cond_row_count, 36);
        assert_eq!(wm_single_sheet.white_margin_pruned.len(), 1);
        assert_eq!(wm_single_sheet.white_margin_pruned[0].ref_idx, 0);
        assert_eq!(wm_single_sheet.white_margin_pruned[0].kept_tokens, 36);
        assert_eq!(wm_single_sheet.white_margin_pruned[0].dropped_tokens, 108);
        let wm_layout = build_h3_image_packed_layout_with_compressed_refs(
            &text_tags,
            &[(rh, rw, None)],
            wm_single_sheet.ref_compressed_coords.as_deref(),
            4,
            4,
        )
        .unwrap();
        assert_eq!(wm_layout.reference_rows, 36);
        let wm_ph3_layout = build_ph3_image_packed_layout_with_compressed_refs(
            &text_tags,
            &[(rh, rw, None)],
            wm_single_sheet.ref_compressed_coords.as_deref(),
            4,
            4,
        )
        .unwrap();
        assert_eq!(wm_ph3_layout.condition_rows, 36);

        // Edit `<Picture 1>` (`protect_first_ref = true`) MUST NEVER be pruned even if white-bordered,
        // while non-edit `<Picture 2>` (character sheet) IS pruned and `<Picture 3>` (sage wall) stays whole!
        let wm_edit_plus_refs = crate::image_h3::pack_h3_image_condition_and_target_latents_with_pruning(
            &[
                (rh, rw, &noisy_ref_lat),
                (rh, rw, &noisy_ref_lat),
                (rh, rw, &noisy_ref_lat),
            ],
            &[
                (rh, rw, ref_noise.as_slice()),
                (rh, rw, ref_noise.as_slice()),
                (rh, rw, ref_noise.as_slice()),
            ],
            &target_init,
            4,
            4,
            H3_IMAGE_NOISE_AUG,
            None,
            Some(&wm_cfg),
            Some(&[rgb_guide.clone(), rgb_guide.clone(), sage_guide]),
            true,
        )
        .unwrap();
        assert_eq!(wm_edit_plus_refs.cond_row_count, 144 + 36 + 144);
        assert_eq!(wm_edit_plus_refs.white_margin_pruned.len(), 1);
        assert_eq!(wm_edit_plus_refs.white_margin_pruned[0].ref_idx, 1);

        // 2b. `H3ImageKvPolicy::for_profile` invariants: `Exact` disabled, `Quality`/`Fast`
        //     mid-loop refresh at `total_steps / 2` (< `total_steps - 1`), `Aggressive` 0 refreshes,
        //     and `min_cond_tokens == H3_DEFAULT_KV_MIN_COND_TOKENS` (1024). No profile has the cache on.
        let pol_exact = H3ImageKvPolicy::for_profile(InferenceProfile::Exact, H3_IMAGE_STEPS);
        assert!(!pol_exact.enabled && pol_exact.refresh_step.is_none());
        let pol_qual_6 = H3ImageKvPolicy::for_profile(InferenceProfile::Quality, H3_IMAGE_STEPS);
        assert!(!pol_qual_6.enabled && pol_qual_6.refresh_step == Some(3) && pol_qual_6.min_cond_tokens == H3_DEFAULT_KV_MIN_COND_TOKENS);
        let pol_fast_8 = H3ImageKvPolicy::for_profile(InferenceProfile::Fast, PH3_IMAGE_STEPS);
        assert!(!pol_fast_8.enabled && pol_fast_8.refresh_step == Some(4) && pol_fast_8.min_cond_tokens == H3_DEFAULT_KV_MIN_COND_TOKENS);
        let pol_aggr_6 = H3ImageKvPolicy::for_profile(InferenceProfile::Aggressive, H3_IMAGE_STEPS);
        assert!(!pol_aggr_6.enabled && pol_aggr_6.refresh_step.is_none() && pol_aggr_6.min_cond_tokens == H3_DEFAULT_KV_MIN_COND_TOKENS);
        assert_eq!(H3ImageKvPolicy::for_profile(InferenceProfile::Quality, 2).refresh_step, None);

        // 3. `KvCache` BF16 single-step Capture-vs-Reuse numerical parity (with LIVE text `p_len=1`
        //    and cached step-invariant `cond` `u_start=1, u_len=2`), multi-step uncached-vs-cached
        //    parity (both `PddSingle` and `CoupledAudio`), 3-tier bit-exactness, `min_cond_tokens`
        //    gate fallback, and `cr-497` pause/resume with `ref_compressed_coords`!
        let mut dit_cfg = MinimaxH3Config::fl2va();
        dit_cfg.num_layers = 2;
        dit_cfg.num_refiner_layers = 0;
        dit_cfg.hidden_size = 8;
        dit_cfg.text_dim = 8;
        dit_cfg.num_attention_heads = 1;
        dit_cfg.attention_head_dim = 8;
        dit_cfg.ffn_dim = 16;
        dit_cfg.in_channels = 1;
        dit_cfg.audio_in_channels = 4;
        dit_cfg.rope_freq_dim = 1;

        let (h, ff, p_dim, a_dim) = (8usize, 16, 4, 4);
        let store = Arc::new(CheckpointWeightStore::new());
        let diag = |rows: usize, cols: usize, s: f32| -> Vec<f32> {
            let mut w = vec![0.0_f32; rows * cols];
            for i in 0..rows.min(cols) {
                w[i * cols + i] = s * (1.0 + (i as f32) * 0.04);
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
        for l in 0..dit_cfg.num_layers {
            let bp = format!("transformer_blocks.{l}");
            store.insert_bf16("model", format!("{bp}.norm1.weight"), [h], &[1.0; 8]).unwrap();
            store.insert_bf16("model", format!("{bp}.norm2.weight"), [h], &[1.0; 8]).unwrap();
            for leaf in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                store.insert_bf16("model", format!("{bp}.{leaf}.weight"), [h, h], &diag(h, h, 0.1 + 0.02 * l as f32)).unwrap();
            }
            store.insert_bf16("model", format!("{bp}.attn.norm_q.weight"), [h], &[1.0; 8]).unwrap();
            store.insert_bf16("model", format!("{bp}.attn.norm_k.weight"), [h], &[1.0; 8]).unwrap();
            store.insert_bf16("model", format!("{bp}.ff.net.0.proj.weight"), [2 * ff, h], &diag(2 * ff, h, 0.1)).unwrap();
            store.insert_bf16("model", format!("{bp}.ff.net.2.weight"), [h, ff], &diag(h, ff, 0.1)).unwrap();
        }
        let folded_norms = load_h3_block_norm_weights_from_store(&store, "model", dit_cfg.num_layers, h).unwrap();

        let make_adaln = |timesteps: &[f32]| -> H3AdalnSource {
            let mut timestep_to_idx = BTreeMap::new();
            let mut norm_out_f32 = Vec::new();
            let mut pair_to_row = BTreeMap::new();
            let mut block_rows_f32 = vec![Vec::new(); dit_cfg.num_layers];
            for (ti, &t) in timesteps.iter().enumerate() {
                timestep_to_idx.insert(canonical_f32_bits(t), ti);
                norm_out_f32.extend(std::iter::repeat_n(0.01 * ti as f32, h));
                norm_out_f32.extend(std::iter::repeat_n(0.05 * (ti + 1) as f32, h));
                for tag in 0u8..3 {
                    let row_idx = pair_to_row.len();
                    pair_to_row.insert((ti, tag), row_idx);
                    for l in 0..dit_cfg.num_layers {
                        for col in 0..6 {
                            let v = 0.02 * (ti + 1) as f32 + 0.01 * tag as f32 + 0.004 * (col + l) as f32;
                            block_rows_f32[l].extend(std::iter::repeat_n(v, h));
                        }
                    }
                }
            }
            H3AdalnSource::Precomputed(PrecomputedAdalnTables {
                hidden_size: h,
                timestep_to_idx,
                norm_out_f32,
                pair_to_row,
                block_rows_f32,
            })
        };

        let mut host = HostAuthorSession::open_cpu(
            strassen::engine::Engine::cpu(strassen::SmArch::Sm89),
            Arc::clone(&store),
        )
        .unwrap()
        .with_default_slot("model");

        let h3_ts = h3_image_timesteps();
        let h3_sigs = h3_image_sigmas_f32();
        let mut all_ts = h3_ts.to_vec();
        all_ts.push(H3_IMAGE_NOISE_AUG);
        let h3_adaln = make_adaln(&all_ts);
        let text_ht = HostTensor::from_f32_as(&[0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.2, -0.1], [1, h], DType::Bf16).unwrap();
        let cond_f32 = vec![0.3_f32, -0.2, 0.4, 0.1, -0.5, 0.2, 0.1, -0.3]; // 2 cond rows
        let target_f32 = vec![0.9_f32, -0.6, 0.4, 1.2, -0.5, 0.7, -0.8, 0.3]; // 2 target rows
        let full_segs = vec![
            H3PackedSegment { start: 0, len: 1, t_slot: 0, tag: 1 },
            H3PackedSegment { start: 1, len: 2, t_slot: 1, tag: 0 },
            H3PackedSegment { start: 3, len: 2, t_slot: 0, tag: 0 },
        ];
        // Live segments keep step-varying text `P = [0..1)` live and exclude cached `U = [1..3)`.
        let live_segs = vec![
            H3PackedSegment { start: 0, len: 1, t_slot: 0, tag: 1 },
            H3PackedSegment { start: 1, len: 2, t_slot: 0, tag: 0 },
        ];
        let pos_ids = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.5, 0.5],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 1.0],
        ];
        let (cos_f32, sin_f32) = build_h3_rope_tables(&pos_ids, dit_cfg.rope_freq_dim, dit_cfg.rope_theta);
        let half = dit_cfg.rotary_dim() / 2;

        // 3a. Single-step exact BF16 Capture (`u_start=1, u_len=2`) -> Reuse (`p_len=1` live text)
        //     parity vs uncached full-sequence forward!
        let (uncached_out, reused_out) = {
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env();
            let (cfg_c, adaln_c, fsegs, lsegs, norms_c) = (
                dit_cfg.clone(), h3_adaln.clone(), full_segs.clone(), live_segs.clone(), folded_norms.clone(),
            );
            let (txt_c, cond_c, tgt_c, cos_c, sin_c) = (
                text_ht.clone(), cond_f32.clone(), target_f32.clone(), cos_f32.clone(), sin_f32.clone(),
            );
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let txt_dev = req.import(txt_c).await?;
                    let cond_dev = req.import(HostTensor::from_f32(&cond_c, [2, p_dim])?).await?;
                    let tgt_dev = req.import(HostTensor::from_f32(&tgt_c, [2, p_dim])?).await?;
                    let static_dev = req
                        .compute(&(&txt_dev, &cond_dev), |ops, (t, c)| {
                            let ch = linear_auto_cast(ops, "proj_in", c, h, BiasMode::Required)?;
                            ops.concat(&[cast_if_needed(ops, t, DType::Bf16)?, cast_if_needed(ops, ch, DType::Bf16)?], 0)
                        })
                        .await?;
                    let cos_full = req.import(HostTensor::from_f32(&cos_c, [5, half])?).await?;
                    let sin_full = req.import(HostTensor::from_f32(&sin_c, [5, half])?).await?;
                    let mut cos_live_v = cos_c[..half].to_vec();
                    cos_live_v.extend_from_slice(&cos_c[3 * half..]);
                    let mut sin_live_v = sin_c[..half].to_vec();
                    sin_live_v.extend_from_slice(&sin_c[3 * half..]);
                    let cos_live = req.import(HostTensor::from_f32(&cos_live_v, [3, half])?).await?;
                    let sin_live = req.import(HostTensor::from_f32(&sin_live_v, [3, half])?).await?;
                    let (ad_full_h, _) = adaln_c
                        .pack_step_tensors_with_norms(cfg_c.num_layers, h, &fsegs, &[h3_ts[0], H3_IMAGE_NOISE_AUG], &[h3_ts[0]], DType::Bf16, Some(&norms_c))
                        .unwrap();
                    let (ad_live_h, _) = adaln_c
                        .pack_step_tensors_with_norms(cfg_c.num_layers, h, &lsegs, &[h3_ts[0], H3_IMAGE_NOISE_AUG], &[h3_ts[0]], DType::Bf16, Some(&norms_c))
                        .unwrap();
                    let ad_full = req.import(ad_full_h).await?;
                    let ad_live = req.import(ad_live_h).await?;

                    let full_runs = [H3PackRun::Static { offset: 0, len: 3 }, H3PackRun::TargetVideo { offset: 0, len: 2 }];
                    let live_runs = [H3PackRun::Static { offset: 0, len: 1 }, H3PackRun::TargetVideo { offset: 0, len: 2 }];
                    let mut h_full = req
                        .compute(&(&tgt_dev, &static_dev), |ops, (v, st)| {
                            Ok(pack_h3_ref2va_step_inputs(ops, &cfg_c, &full_runs, 2, 0, DType::Bf16, v, None, Some(st), None)?.0)
                        })
                        .await?;
                    let mut h_live = req
                        .compute(&(&tgt_dev, &static_dev), |ops, (v, st)| {
                            Ok(pack_h3_ref2va_step_inputs(ops, &cfg_c, &live_runs, 2, 0, DType::Bf16, v, None, Some(st), None)?.0)
                        })
                        .await?;

                    let full_spec = H3DitBlockSpec {
                        segments: fsegs,
                        step_idx: 0,
                        total_steps: 1,
                        global_seq_len: 5,
                        protected_prefix: 1,
                        attn_policy: AttentionPolicy::default(),
                        outlier_key_blocks: vec![false; cfg_c.num_layers],
                        sequence_parallel: false,
                        ff_stripes: 1,
                        fold_norm_weights: true,
                    };
                    let live_spec = H3DitBlockSpec {
                        segments: lsegs,
                        protected_prefix: 1,
                        ..full_spec.clone()
                    };

                    let mut kv = req.create_kv_cache(KvCacheConfig::new(cfg_c.num_layers))?;
                    for l in 0..cfg_c.num_layers {
                        let mut outs = req
                            .compute_many(&(&h_full, &ad_full, &cos_full, &sin_full), |ops, (x, ad, c, s)| {
                                let (ho, kv_o) = forward_h3_single_dit_block(
                                    ops, &cfg_c, &full_spec, l, x, ad, c, s, H3BlockKvMode::Capture { u_start: 1, u_len: 2 },
                                )?;
                                let (ku, vu) = kv_o.unwrap();
                                Ok(vec![ho, ku, vu])
                            })
                            .await?;
                        let vu = outs.pop().unwrap();
                        let ku = outs.pop().unwrap();
                        h_full = outs.pop().unwrap();
                        kv.write_layer(l, &ku, &vu)?;
                    }
                    for l in 0..cfg_c.num_layers {
                        let (ku, vu) = kv.read_layer(l)?;
                        h_live = req
                            .compute(&((&h_live, &ad_live), (&cos_live, &sin_live), (&ku, &vu)), |ops, ((x, ad), (c, s), (k, v))| {
                                Ok(forward_h3_single_dit_block(
                                    ops, &cfg_c, &live_spec, l, x, ad, c, s, H3BlockKvMode::Reuse { p_len: 1, k_u: k, v_u: v },
                                )?.0)
                            })
                            .await?;
                    }
                    let full_live_rows = req
                        .compute(&h_full, |ops, x| ops.concat(&[ops.slice(x, 0, 0, 1)?, ops.slice(x, 0, 3, 2)?], 0))
                        .await?;
                    Ok((req.readback(&full_live_rows).await?.to_f32()?, req.readback(&h_live).await?.to_f32()?))
                })
            })
            .unwrap()
        };
        let step_max_diff = uncached_out
            .iter()
            .zip(reused_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            step_max_diff < 1e-3,
            "H3-Image BF16 KvCache single-step live-text reuse must match uncached full-seq (max_diff={step_max_diff})"
        );

        // 3b. Multi-step uncached-vs-cached parity (with mid-loop refresh at `total_steps / 2`),
        //     `min_cond_tokens` gate fallback, and 3-tier (`ForceVram`, `ForceHost`, `ForceDisk`
        //     encrypted) bit-identical outputs on `PddSingle` (with `LatentEarly` outpaint)!
        let pdd_heads: Vec<(HostTensor, HostTensor)> = (0..H3_IMAGE_STEPS)
            .map(|s| {
                (
                    HostTensor::from_f32(&diag(p_dim, h, 0.15 + 0.02 * s as f32), [p_dim, h]).unwrap(),
                    HostTensor::from_f32(&vec![0.01 * s as f32; p_dim], [p_dim]).unwrap(),
                )
            })
            .collect();
        let slot_ts: Vec<Vec<f32>> = h3_ts.iter().map(|&t| vec![t, H3_IMAGE_NOISE_AUG]).collect();
        let norm_ts: Vec<Vec<f32>> = h3_ts.iter().map(|&t| vec![t]).collect();
        let work_dir = tempfile::tempdir().unwrap();
        let run_h3_with_policy = |host: &mut HostAuthorSession, kv_policy: H3ImageKvPolicy| -> Vec<f32> {
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env().with_work_dir(work_dir.path());
            let (cfg_c, adaln_c, fsegs, st_c, nt_c, heads_c, pos_c, norms_c) = (
                dit_cfg.clone(), h3_adaln.clone(), full_segs.clone(), slot_ts.clone(),
                norm_ts.clone(), pdd_heads.clone(), pos_ids.clone(), folded_norms.clone(),
            );
            let (txt_c, cond_c, tgt_c) = (text_ht.clone(), cond_f32.clone(), target_f32.clone());
            host.run_request(&mut env, H3_IMAGE_STEPS, move |req| {
                Box::pin(async move {
                    let rt = req.import(txt_c).await?;
                    let attn_policy = AttentionPolicy::default();
                    let H3ImageSampleOutcome::Completed(rows) = sample_h3_image_dit(
                        req,
                        &rt,
                        H3ImageSampleInput::Fresh {
                            cond_rows_f32: Some(cond_c),
                            target_rows_f32: tgt_c,
                            dummy_audio_f32: None,
                            latent_outpaint: Some((vec![0.1_f32; 8], vec![1.0, 0.0])),
                        },
                        &H3ImageSampleParams {
                            dit_cfg: &cfg_c,
                            adaln_source: &adaln_c,
                            segments: &fsegs,
                            step_slot_timesteps: &st_c,
                            step_norm_timesteps: &nt_c,
                            sigmas: &h3_sigs,
                            pdd_heads: Some(&heads_c),
                            position_ids: &pos_c,
                            text_len: 1,
                            cond_len: 2,
                            target_len: 2,
                            total_tokens: 5,
                            attn_policy: &attn_policy,
                            outlier_key_blocks: &[false, false],
                            block_norm_weights: Some(&norms_c),
                            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
                            kv_policy,
                        },
                    )
                    .await?
                    else {
                        panic!("unexpected pause");
                    };
                    Ok(rows)
                })
            })
            .unwrap()
        };
        let uncached_h3 = run_h3_with_policy(&mut host, H3ImageKvPolicy::disabled());
        // `min_cond_tokens = 1024` with `cond_len = 2` MUST fall back bit-identically to uncached!
        let gated_h3 = run_h3_with_policy(&mut host, H3ImageKvPolicy { enabled: true, ..H3ImageKvPolicy::for_profile(InferenceProfile::Quality, H3_IMAGE_STEPS) });
        assert_eq!(
            uncached_h3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            gated_h3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "H3-Image min_cond_tokens gate must keep small cond_len on exact uncached path"
        );
        let cached_h3_bf16 = run_h3_with_policy(
            &mut host,
            H3ImageKvPolicy {
                enabled: true,
                storage_dtype: KvStorageDType::Bf16,
                policy: KvResidencyPolicy::ForceVram,
                encrypt_disk: false,
                min_cond_tokens: 0,
                refresh_step: Some(H3_IMAGE_STEPS / 2),
            },
        );
        let h3_bf16_diff = uncached_h3
            .iter()
            .zip(cached_h3_bf16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            h3_bf16_diff < 5e-2,
            "H3-Image multi-step BF16 KvCache (live text + mid refresh) must closely track uncached (max_diff={h3_bf16_diff})"
        );
        let fp8_pol = |policy: KvResidencyPolicy, encrypt_disk: bool| H3ImageKvPolicy {
            enabled: true,
            storage_dtype: KvStorageDType::Fp8E4m3,
            policy,
            encrypt_disk,
            min_cond_tokens: 0,
            refresh_step: Some(H3_IMAGE_STEPS / 2),
        };
        let vram_out = run_h3_with_policy(&mut host, fp8_pol(KvResidencyPolicy::ForceVram, false));
        let host_out = run_h3_with_policy(&mut host, fp8_pol(KvResidencyPolicy::ForceHost, false));
        let disk_out = run_h3_with_policy(&mut host, fp8_pol(KvResidencyPolicy::ForceDisk, true));
        let h3_fp8_diff = uncached_h3
            .iter()
            .zip(vram_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            h3_fp8_diff < 5e-2,
            "H3-Image multi-step FP8 KvCache must closely track uncached (max_diff={h3_fp8_diff})"
        );
        assert_eq!(vram_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), host_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(vram_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), disk_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        // 3c. `p-h3-image` CoupledAudio multi-step uncached-vs-cached parity + 3-tier bit-exactness!
        let ph3_ts = ph3_image_timesteps();
        let ph3_sigs = ph3_image_sigmas_f32();
        let mut ph3_all_ts = ph3_ts.to_vec();
        ph3_all_ts.push(H3_IMAGE_NOISE_AUG);
        let ph3_adaln = make_adaln(&ph3_all_ts);
        let ph3_segs = vec![
            H3PackedSegment { start: 0, len: 1, t_slot: 0, tag: 1 },
            H3PackedSegment { start: 1, len: 2, t_slot: 2, tag: 0 },
            H3PackedSegment { start: 3, len: 2, t_slot: 1, tag: 2 },
            H3PackedSegment { start: 5, len: 2, t_slot: 0, tag: 0 },
        ];
        let ph3_pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.5, 0.5],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 1.0],
        ];
        let ph3_slot_ts: Vec<Vec<f32>> = ph3_ts.iter().map(|&t| vec![t, t, t.max(H3_IMAGE_NOISE_AUG)]).collect();
        let ph3_norm_ts: Vec<Vec<f32>> = ph3_ts.iter().map(|&t| vec![t, t]).collect();
        let run_ph3_with_policy = |host: &mut HostAuthorSession, kv_policy: H3ImageKvPolicy| -> Vec<f32> {
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env();
            let (cfg_c, adaln_c, segs_c, st_c, nt_c, pos_c, norms_c) = (
                dit_cfg.clone(), ph3_adaln.clone(), ph3_segs.clone(), ph3_slot_ts.clone(),
                ph3_norm_ts.clone(), ph3_pos.clone(), folded_norms.clone(),
            );
            let (txt_c, cond_c, tgt_c) = (text_ht.clone(), cond_f32.clone(), target_f32.clone());
            host.run_request(&mut env, PH3_IMAGE_STEPS, move |req| {
                Box::pin(async move {
                    let rt = req.import(txt_c).await?;
                    let attn_policy = AttentionPolicy::default();
                    let H3ImageSampleOutcome::Completed(rows) = sample_h3_image_dit(
                        req,
                        &rt,
                        H3ImageSampleInput::Fresh {
                            cond_rows_f32: Some(cond_c),
                            target_rows_f32: tgt_c,
                            dummy_audio_f32: Some(vec![0.1_f32; 8]),
                            latent_outpaint: None,
                        },
                        &H3ImageSampleParams {
                            dit_cfg: &cfg_c,
                            adaln_source: &adaln_c,
                            segments: &segs_c,
                            step_slot_timesteps: &st_c,
                            step_norm_timesteps: &nt_c,
                            sigmas: &ph3_sigs,
                            pdd_heads: None,
                            position_ids: &pos_c,
                            text_len: 1,
                            cond_len: 2,
                            target_len: 2,
                            total_tokens: 7,
                            attn_policy: &attn_policy,
                            outlier_key_blocks: &[false, false],
                            block_norm_weights: Some(&norms_c),
                            mode: H3ImageSampleMode::CoupledAudio { audio_rows: 2, audio_dim: a_dim },
                            kv_policy,
                        },
                    )
                    .await?
                    else {
                        panic!("unexpected pause");
                    };
                    Ok(rows)
                })
            })
            .unwrap()
        };
        let ph3_uncached = run_ph3_with_policy(&mut host, H3ImageKvPolicy::disabled());
        let ph3_vram = run_ph3_with_policy(
            &mut host,
            H3ImageKvPolicy {
                enabled: true,
                storage_dtype: KvStorageDType::Fp8E4m3,
                policy: KvResidencyPolicy::ForceVram,
                encrypt_disk: false,
                min_cond_tokens: 0,
                refresh_step: Some(PH3_IMAGE_STEPS / 2),
            },
        );
        let ph3_host = run_ph3_with_policy(
            &mut host,
            H3ImageKvPolicy {
                enabled: true,
                storage_dtype: KvStorageDType::Fp8E4m3,
                policy: KvResidencyPolicy::ForceHost,
                encrypt_disk: false,
                min_cond_tokens: 0,
                refresh_step: Some(PH3_IMAGE_STEPS / 2),
            },
        );
        let ph3_diff = ph3_uncached
            .iter()
            .zip(ph3_vram.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            ph3_diff < 5e-2,
            "P-H3-Image multi-step CoupledAudio KvCache must closely track uncached (max_diff={ph3_diff})"
        );
        assert_eq!(ph3_vram.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), ph3_host.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        // 3d. `cr-497` pause/resume round-trip with `KvCache` enabled + `ref_compressed_coords = Some(...)`!
        let compressed_meta_coords = vec![Some(vec![(0.0_f32, 0.0_f32), (0.5_f32, 0.5_f32)])];
        let resume_expect = H3ImageResumeExpect {
            op: "test::kv_resume",
            expected_first_step: 0,
            expected_total_steps: H3_IMAGE_STEPS,
            expected_ref_count: 1,
            max_pictures: 16,
            ratio: 16,
            vae_grid: 32,
            norm_width: 32,
            norm_height: 64,
            can_inherit_canvas: false,
            min_side: 32,
            max_side: 8192,
            max_megapixels: 20.0,
            hidden_size: h,
            patch_dim: p_dim,
            max_token_tag: 1,
            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
            allow_latent_blend: true,
            allow_outpaint_artifacts: false,
        };
        let run_kv_pause_seg = |host: &mut HostAuthorSession, resume: Option<Vec<u8>>, pause_immediately: bool|
            -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)>
        {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_immediately {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            });
            let (cfg_c, adaln_c, fsegs, st_c, nt_c, heads_c, pos_c, norms_c) = (
                dit_cfg.clone(), h3_adaln.clone(), full_segs.clone(), slot_ts.clone(),
                norm_ts.clone(), pdd_heads.clone(), pos_ids.clone(), folded_norms.clone(),
            );
            let (txt_c, cond_c, tgt_c, coords_c, gate_c) = (
                text_ht.clone(), cond_f32.clone(), target_f32.clone(), compressed_meta_coords.clone(), Arc::clone(&gate),
            );
            let exp_c = H3ImageResumeExpect {
                op: resume_expect.op,
                ..resume_expect
            };
            let res = host.run_request(&mut env, H3_IMAGE_STEPS, move |req| {
                Box::pin(async move {
                    let (rt, input) = if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                        let (dec, _, _) = decode_h3_image_resume_checkpoint(
                            &raw, H3ImageCheckpointKind::MinimaxH3Image, &exp_c,
                        )?;
                        assert_eq!(dec.meta.ref_compressed_coords.as_ref(), Some(&coords_c));
                        let rt = req.import(dec.refined_text).await?;
                        (
                            rt,
                            H3ImageSampleInput::Resumed {
                                start_step: dec.next_step,
                                state: dec.state,
                                audio_state: None,
                                cond_rows: dec.cond_rows,
                                latent_blend: dec.latent_blend,
                            },
                        )
                    } else {
                        (
                            req.import(txt_c).await?,
                            H3ImageSampleInput::Fresh {
                                cond_rows_f32: Some(cond_c),
                                target_rows_f32: tgt_c,
                                dummy_audio_f32: None,
                                latent_outpaint: Some((vec![0.1_f32; 8], vec![1.0, 0.0])),
                            },
                        )
                    };
                    if pause_immediately {
                        gate_c.request_clean_yield();
                    }
                    let attn_policy = AttentionPolicy::default();
                    match sample_h3_image_dit(
                        req,
                        &rt,
                        input,
                        &H3ImageSampleParams {
                            dit_cfg: &cfg_c,
                            adaln_source: &adaln_c,
                            segments: &fsegs,
                            step_slot_timesteps: &st_c,
                            step_norm_timesteps: &nt_c,
                            sigmas: &h3_sigs,
                            pdd_heads: Some(&heads_c),
                            position_ids: &pos_c,
                            text_len: 1,
                            cond_len: 2,
                            target_len: 2,
                            total_tokens: 5,
                            attn_policy: &attn_policy,
                            outlier_key_blocks: &[false, false],
                            block_norm_weights: Some(&norms_c),
                            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
                            kv_policy: H3ImageKvPolicy {
                                enabled: true,
                                storage_dtype: KvStorageDType::Fp8E4m3,
                                policy: KvResidencyPolicy::ForceVram,
                                encrypt_disk: false,
                                min_cond_tokens: 0,
                                refresh_step: Some(H3_IMAGE_STEPS / 2),
                            },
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
                                target_width: 32,
                                target_height: 64,
                                target_lat_h: 4,
                                target_lat_w: 2,
                                text_len: 1,
                                cond_len: 2,
                                token_tags: vec![1],
                                ref_grids: vec![(4, 4)],
                                ref_compressed_coords: Some(coords_c),
                                primary_ref_rope_offset: None,
                                outpaint_paste: true,
                            },
                            None,
                            None,
                        )? {},
                    }
                })
            });
            match res {
                Ok(v) => Ok(v),
                Err(ModelError::Paused { state: Some(state), next_step, total_steps }) => {
                    Err((next_step, total_steps, state.bytes().to_vec()))
                }
                Err(other) => panic!("unexpected kv pause/resume error: {other:?}"),
            }
        };
        let (ns, tot, ckpt_bytes) = run_kv_pause_seg(&mut host, None, true).unwrap_err();
        assert_eq!((ns, tot), (1, H3_IMAGE_STEPS));
        let kv_resumed = run_kv_pause_seg(&mut host, Some(ckpt_bytes), false).unwrap();
        let kv_resume_diff = uncached_h3
            .iter()
            .zip(kv_resumed.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            kv_resume_diff < 5e-2,
            "H3-Image KvCache cr-497 pause/resume with ref_compressed_coords must closely track uncached (max_diff={kv_resume_diff})"
        );

        // 3e. A card of 6 MiB has no room for the cache.
        {
            let mut tight_harness = LocalRunHarness::new().with_engine(
                strassen::engine::Engine::cpu_with_vram_budget(strassen::SmArch::Sm120, 6 << 20),
            );
            let mut tight_host = HostAuthorSession::open_cpu(
                Arc::clone(&tight_harness.engine),
                Arc::clone(&store),
            )
            .unwrap()
            .with_default_slot("model");
            let mut env = tight_harness.env();
            let (cfg_c, adaln_c, fsegs, st_c, nt_c, heads_c, pos_c, norms_c) = (
                dit_cfg.clone(), h3_adaln.clone(), full_segs.clone(), slot_ts.clone(),
                norm_ts.clone(), pdd_heads.clone(), pos_ids.clone(), folded_norms.clone(),
            );
            let (txt_c, cond_c, tgt_c) = (text_ht.clone(), cond_f32.clone(), target_f32.clone());
            let tight_out = tight_host
                .run_request(&mut env, H3_IMAGE_STEPS, move |req| {
                    Box::pin(async move {
                        let attn_policy = AttentionPolicy::default();
                        let whole_spec = H3DitBlockSpec {
                            segments: fsegs.clone(),
                            step_idx: 0,
                            total_steps: H3_IMAGE_STEPS,
                            global_seq_len: 5,
                            protected_prefix: 3,
                            attn_policy: attn_policy.clone(),
                            outlier_key_blocks: vec![false, false],
                            sequence_parallel: false,
                            ff_stripes: 1,
                            fold_norm_weights: true,
                        };
                        assert_eq!(
                            h3_image_kv_cache_place(
                                req, &cfg_c, &whole_spec, 5, 2, H3_IMAGE_STEPS,
                                KvStorageDType::Fp8E4m3, KvResidencyPolicy::Auto,
                            )?,
                            None,
                            "6 MiB card must decline H3-Image KvCache via place_kv_cache"
                        );
                        let rt = req.import(txt_c).await?;
                        let H3ImageSampleOutcome::Completed(rows) = sample_h3_image_dit(
                            req,
                            &rt,
                            H3ImageSampleInput::Fresh {
                                cond_rows_f32: Some(cond_c),
                                target_rows_f32: tgt_c,
                                dummy_audio_f32: None,
                                latent_outpaint: Some((vec![0.1_f32; 8], vec![1.0, 0.0])),
                            },
                            &H3ImageSampleParams {
                                dit_cfg: &cfg_c,
                                adaln_source: &adaln_c,
                                segments: &fsegs,
                                step_slot_timesteps: &st_c,
                                step_norm_timesteps: &nt_c,
                                sigmas: &h3_sigs,
                                pdd_heads: Some(&heads_c),
                                position_ids: &pos_c,
                                text_len: 1,
                                cond_len: 2,
                                target_len: 2,
                                total_tokens: 5,
                                attn_policy: &attn_policy,
                                outlier_key_blocks: &[false, false],
                                block_norm_weights: Some(&norms_c),
                                mode: H3ImageSampleMode::PddSingle { has_dynamic_heads: true },
                                kv_policy: H3ImageKvPolicy {
                                    enabled: true,
                                    storage_dtype: KvStorageDType::Fp8E4m3,
                                    policy: KvResidencyPolicy::Auto,
                                    encrypt_disk: false,
                                    min_cond_tokens: 0,
                                    refresh_step: Some(H3_IMAGE_STEPS / 2),
                                },
                            },
                        )
                        .await?
                        else {
                            panic!("unexpected pause");
                        };
                        Ok(rows)
                    })
                })
                .unwrap();
            assert_eq!(
                tight_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                uncached_h3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "tight card must decline KvCache via place_kv_cache and match uncached whole steps bit-for-bit"
            );
        }
    }
}
