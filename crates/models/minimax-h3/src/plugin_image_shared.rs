//! Shared `req.sample(...)` denoising, request preparation, text encoding, VAE decode, and
//! mount-plan helpers deduplicated across `minimax-h3-image` and `p-h3-image` (`cr-474`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{AspectRatio, ImageFormat, PromptInput, StagedMedia};
use strassen::adapter::AttentionPolicy;
use strassen::prelude::*;
use strassen::{DenoiseGeometry, QuantLane};
use strassen_media::edit_frame::EditFrame;
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8_masked,
};
use strassen_model::entrypoint_pkg::{
    CustomSlotMountFn, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    SlotMountKind, StagedMediaRegistration, WarmSessionKeySpec,
};
use strassen_model::{
    BoundReferenceRecord, ModelError, Result as ModelResult, TextEncodeRequest, TypedPrepareCtx,
    estimate_reference_tokens, reference_conditioned_seed, resolve_image_attention_policy_for_lane,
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

#[derive(Debug, Clone)]
pub(crate) struct PreparedImageReference {
    pub(crate) media: StagedMedia,
    pub(crate) is_edit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedStagedImageRef {
    pub(crate) artifact_id: String,
    pub(crate) digest: String,
    pub(crate) is_edit: bool,
}

pub(crate) struct StagedImageRefs {
    pub(crate) resolved: Vec<ResolvedStagedImageRef>,
    pub(crate) staged_media: Vec<StagedMediaRegistration>,
    pub(crate) staged_digests: BTreeMap<String, String>,
    pub(crate) bound: Vec<BoundReferenceRecord>,
}

pub(crate) fn invalid_op(op: &str, detail: impl ToString) -> AuthorError {
    AuthorError::InvalidOp { op: op.into(), detail: detail.to_string() }
}

pub(crate) fn resolve_prepared_or_fallback<L: Send + Sync + 'static>(
    req: &Request<'_>,
    op: &str,
    build: impl FnOnce() -> ModelResult<L>,
) -> AuthorResult<Arc<L>> {
    match req.prepared::<L>() {
        Some(l) => Ok(l),
        None => build().map(Arc::new).map_err(|e| invalid_op(op, e)),
    }
}

pub(crate) fn parse_prompt_references(
    mut prompt: PromptInput,
    max_pics: usize,
    label: &str,
) -> ModelResult<(String, Vec<PreparedImageReference>, bool)> {
    if prompt.references.len() > max_pics {
        return Err(ModelError::InvalidInput(format!(
            "{label} accepts at most {max_pics} reference pictures (got {})",
            prompt.references.len()
        )));
    }
    let edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    let pictures = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(idx, r)| PreparedImageReference { media: r.media, is_edit: edit && idx == 0 })
        .collect();
    Ok((prompt.text, pictures, edit))
}

pub(crate) fn stage_prepared_image_refs(
    prefix: &str,
    references: &[PreparedImageReference],
    is_staged: bool,
) -> ModelResult<StagedImageRefs> {
    let (mut resolved, mut staged_media, mut staged_digests, mut bound) =
        (Vec::with_capacity(references.len()), Vec::new(), BTreeMap::new(), Vec::new());
    for (idx, r) in references.iter().enumerate() {
        let artifact_id = format!("{prefix}_{idx}");
        let mut digest = String::new();
        if is_staged {
            let (reg, dig) = StagedMediaRegistration::from_staged_image(artifact_id.clone(), &r.media)?;
            if !dig.is_empty() {
                staged_digests.insert(artifact_id.clone(), dig.clone());
                digest = dig;
            } else {
                digest = r.media.id().to_owned();
            }
            staged_media.push(reg);
            bound.push(BoundReferenceRecord {
                digest: digest.clone(),
                role: if r.is_edit { "edit" } else { "reference" }.to_owned(),
            });
        }
        resolved.push(ResolvedStagedImageRef { artifact_id, digest, is_edit: r.is_edit });
    }
    Ok(StagedImageRefs { resolved, staged_media, staged_digests, bound })
}

pub(crate) async fn open_staged_references(
    req: &mut Request<'_>,
    references: &[ResolvedStagedImageRef],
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

pub(crate) fn convert_edit_frame(raw: Option<CatalogEditFrame>) -> ModelResult<Option<EditFrame>> {
    raw.map(|f| {
        let frame = EditFrame { x: f.x, y: f.y, w: f.w, h: f.h };
        frame.validate().map_err(ModelError::InvalidInput)?;
        Ok(frame)
    })
    .transpose()
}

pub(crate) fn parse_megapixels_and_aspect(
    megapixels_opt: Option<f64>,
    default_mp: f64,
    min_mp: f64,
    max_mp: f64,
    label: &str,
    aspect_ratio_opt: Option<AspectRatio>,
) -> ModelResult<(f64, Option<String>, (f64, f64))> {
    let megapixels = match megapixels_opt {
        None => default_mp,
        Some(mp) if mp.is_finite() && mp >= min_mp && mp <= max_mp => mp,
        Some(mp) => {
            return Err(ModelError::InvalidInput(format!(
                "{label} `megapixels` ({mp}) must be in [{min_mp}..={max_mp}]"
            )));
        }
    };
    let aspect_ratio = aspect_ratio_opt.map(|ar| ar.as_str().trim().to_owned()).filter(|s| !s.is_empty());
    let pair = match aspect_ratio.as_deref() {
        Some(ar) => strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| ModelError::InvalidInput(e.to_string()))?,
        None => (1.0, 1.0),
    };
    Ok((megapixels, aspect_ratio, pair))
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
    references: &[ResolvedStagedImageRef],
) -> AuthorResult<(AttentionPolicy, u64)> {
    let attn_policy = resolve_image_attention_policy_for_lane(
        req.sm_arch(), req.inference_profile(), req.attention_backend(), dit_lane,
    )
    .map_err(|e| invalid_op("resolve_image_attention_policy_for_lane", e))?;
    let digests: Vec<String> = references.iter().map(|r| r.digest.clone()).collect();
    Ok((attn_policy, reference_conditioned_seed(base_seed, noise_domain, &digests)))
}

// ============================================================================
// Shared `EntrypointPrepareHints` & `EntrypointMountPlan` Builders
// ============================================================================

pub(crate) struct H3ImageHintSpec<'a> {
    pub(crate) prompt: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) steps: usize,
    pub(crate) megapixels: f64,
    pub(crate) upscale: Option<bool>,
    pub(crate) denoise: Option<f64>,
    pub(crate) seed: u64,
    pub(crate) num_images: u32,
    pub(crate) reference_count: usize,
    pub(crate) edit_preserve: bool,
    pub(crate) output_format: ImageFormat,
    pub(crate) aspect_ratio: Option<&'a str>,
}

pub(crate) fn build_h3_image_hints<S: Send + Sync + 'static>(
    ctx: &TypedPrepareCtx<'_>,
    state: S,
    staged: StagedImageRefs,
    spec: H3ImageHintSpec<'_>,
) -> EntrypointPrepareHints {
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint).with_prepared_state(state);
    hints.set_feature("width", spec.width);
    hints.set_feature("height", spec.height);
    hints.set_feature("steps", spec.steps);
    hints.set_feature("megapixels", spec.megapixels);
    if let Some(upscale) = spec.upscale {
        hints.set_feature("upscale", upscale);
        if upscale && let Some(denoise) = spec.denoise {
            hints.set_feature("denoise", denoise);
        }
    }
    hints.set_feature("seed", spec.seed);
    hints.set_feature("num_images", spec.num_images);
    hints.set_feature("reference_count", spec.reference_count);
    if spec.edit_preserve {
        hints.set_feature("edit_preserve", true);
    }
    hints.set_feature("output_format", spec.output_format.as_str());
    if let Some(ar) = spec.aspect_ratio {
        hints.set_feature("aspect_ratio", ar);
    }
    hints.set_feature("block_count", ctx.meta.block_count);
    if let Some(ref mode) = ctx.meta.residency_mode {
        hints.set_feature("residency_mode", mode.clone());
    }
    hints.geometry = Some(
        DenoiseGeometry::image(spec.width, spec.height)
            .with_text_tokens(128)
            .with_reference_tokens(estimate_reference_tokens(spec.width, spec.height, 32, spec.reference_count as u32)),
    );
    hints.steps_hint = spec.steps;
    hints.staged_media = staged.staged_media;
    hints.staged_media_digests = staged.staged_digests;
    hints.output_meta.prompt = spec.prompt;
    hints.output_meta.width = spec.width;
    hints.output_meta.height = spec.height;
    hints.output_meta.seed = spec.seed;
    hints.output_meta.format = spec.output_format;
    hints.output_meta.single_image_result = true;
    hints.output_meta.references = staged.bound;
    hints.output_meta.echo_input("steps", spec.steps);
    hints
}

pub(crate) fn build_h3_image_mount_plan(
    mount: CustomSlotMountFn,
    declared_roles: Vec<String>,
    warm_key: Option<WarmSessionKeySpec>,
    text_encode_template: TextEncodeRequest,
) -> EntrypointMountPlan {
    EntrypointMountPlan {
        default_slot: "model".into(),
        slots: vec![EntrypointSlotMount {
            slot_name: "model".into(),
            weight_slot: "transformer".into(),
            fallback_weight_slots: vec!["model".into()],
            required: true,
            kind: SlotMountKind::Custom { mount },
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles,
        warm_key,
        primary_quant_slot: Some(("transformer".into(), Some("transformer".into()))),
        text_encode_template: Some(text_encode_template),
        concurrent_llm_worker: false,
    }
}

// ============================================================================
// Shared High-Level `req.sample(...)` H3 Image Denoising Driver
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum H3ImageSampleMode {
    /// `minimax-h3-image`: single `[target_len, patch_dim]` state with per-step FP32 PDD heads.
    PddSingle { has_dynamic_heads: bool },
    /// `p-h3-image`: coupled 1D `[target_len * patch_dim + audio_rows * audio_dim]` state.
    CoupledAudio { audio_rows: usize, audio_dim: usize },
}

/// Optional rectified-flow early-step latent outpaint compositing inputs (`cl-1463`).
pub(crate) struct H3LatentOutpaintSpec<'a> {
    /// Clean patchified primary reference latent rows (`[target_len * patch_dim]`, `f32`).
    pub(crate) z_orig_rows_f32: &'a [f32],
    /// Per-token keep weights (`[target_len]`, `1.0` = interior overlap, `0.0` = margin).
    pub(crate) keep_weights_f32: &'a [f32],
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
    pub(crate) latent_outpaint: Option<H3LatentOutpaintSpec<'a>>,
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

/// Execute the full on-device H3 image denoising loop strictly through canonical [`Request::sample`],
/// returning denoised target patch rows (`[target_len * patch_dim]` in `f32`).
pub(crate) async fn sample_h3_image_dit<'r>(
    req: &mut Request<'r>,
    refined_text: &Tensor<'r>,
    cond_rows_f32: Option<&[f32]>,
    target_rows_f32: &[f32],
    dummy_audio_f32: Option<&[f32]>,
    params: &H3ImageSampleParams<'_>,
) -> AuthorResult<Vec<f32>> {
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
    let mut sampler = build_h3_times_sampler(params.sigmas, step_adalns, params.pdd_heads)?;

    let (cos_f32, sin_f32) = build_h3_rope_tables(
        params.position_ids, params.dit_cfg.rope_freq_dim, params.dit_cfg.rope_theta,
    );
    let half = params.dit_cfg.rotary_dim() / 2;
    let cond_dev = match cond_rows_f32.filter(|_| params.cond_len > 0) {
        Some(rows) => Some(req.import(HostTensor::from_f32(rows, vec![params.cond_len, patch_dim])?).await?),
        None => None,
    };
    let cos_dev = req.import(HostTensor::from_f32(&cos_f32, vec![params.total_tokens, half])?).await?;
    let sin_dev = req.import(HostTensor::from_f32(&sin_f32, vec![params.total_tokens, half])?).await?;

    let v_elems = params.target_len * patch_dim;
    let init_latent = match params.mode {
        H3ImageSampleMode::PddSingle { .. } => {
            req.import(HostTensor::from_f32(target_rows_f32, vec![params.target_len, patch_dim])?).await?
        }
        H3ImageSampleMode::CoupledAudio { audio_rows, audio_dim } => {
            let a_elems = audio_rows * audio_dim;
            let audio = dummy_audio_f32.ok_or_else(|| invalid_op("sample_h3_image_dit", "CoupledAudio requires dummy_audio_f32"))?;
            if target_rows_f32.len() != v_elems || audio.len() != a_elems {
                return Err(AuthorError::InvalidShape {
                    op: "sample_h3_image_dit".into(),
                    detail: format!("coupled init len mismatch: video {}!={v_elems}, audio {}!={a_elems}", target_rows_f32.len(), audio.len()),
                });
            }
            let mut flat = Vec::with_capacity(v_elems + a_elems);
            flat.extend_from_slice(target_rows_f32);
            flat.extend_from_slice(audio);
            req.import(HostTensor::from_f32(&flat, vec![v_elems + a_elems])?).await?
        }
    };

    let latent_blend = if matches!(params.mode, H3ImageSampleMode::PddSingle { .. })
        && let Some(spec) = params.latent_outpaint.as_ref()
        && spec.z_orig_rows_f32.len() == v_elems
        && spec.keep_weights_f32.len() == params.target_len
    {
        let steps_vec: Vec<StepInfo> = sampler.steps().collect();
        sampler = strassen_model::diffusion::attach_flow_outpaint_tables(sampler, &steps_vec, true)?;
        let z0_dev = req.import(HostTensor::from_f32(spec.z_orig_rows_f32, vec![params.target_len, patch_dim])?).await?;
        let kw_dev = req.import(HostTensor::from_f32(spec.keep_weights_f32, vec![params.target_len, 1])?).await?;
        Some((z0_dev, init_latent.clone(), kw_dev))
    } else {
        None
    };

    let cond = (&cond_dev, refined_text, &cos_dev, &sin_dev, &latent_blend);
    let final_latent = req
        .sample(init_latent, &sampler, &cond, |ops, cur_x, st, (cond_v, txt_v, cos_v, sin_v, lb)| {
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
                    if let Some((z0, eps0, kw)) = lb {
                        strassen_model::diffusion::blend_flow_outpaint_velocity(
                            ops, v_pred, v_x, z0, eps0, kw, st.tensor("op_w_z0")?,
                            st.tensor("op_w_eps0")?, st.tensor("op_inv_dt")?, st.tensor("op_str")?,
                        )
                    } else {
                        Ok(v_pred)
                    }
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
        })
        .await?;

    let mut denoised_rows = req.readback(&final_latent).await?.to_f32()?;
    if matches!(params.mode, H3ImageSampleMode::CoupledAudio { .. }) {
        denoised_rows.truncate(v_elems);
    }
    req.check_cancelled()?;
    Ok(denoised_rows)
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
    req.stage_phase("decoding", "peak_decode");
    let free_vram = req.free_vram_bytes();
    if spec.pre_relieve_if_tight && free_vram > 0 && free_vram < spec.relieve_bytes {
        req.relieve_vram_for_decode(spec.relieve_bytes, false);
    }
    let cur_free = req.free_vram_bytes();
    let chunk = match decode_h3_vit_image_rgb8(
        req, VAE_DECODER_SLOT, spec.dec_cfg, latent, spec.latent_shape, spec.vae_decoder_dtype, true, cur_free,
    )
    .await
    .map_err(|e| e.into_author_error(spec.decode_op_name))
    {
        Ok(c) => c,
        Err(err) if err.is_oom() && req.check_cancelled().is_ok() => {
            req.relieve_vram_for_decode(spec.relieve_bytes, true);
            let retry_free = req.free_vram_bytes();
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
        let mut ctx = harness.ctx().unwrap();

        let single_out = host
            .run_request(&mut ctx, H3_IMAGE_STEPS, move |req| {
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
            .run_request(&mut ctx, PH3_IMAGE_STEPS - 5, move |req| {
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
}
