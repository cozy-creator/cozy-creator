//! Pure typed `#[entrypoint]` + `req.sample` + `TypedEntrypointPackage` implementation for
//! **MiniMax-H3-Image** (`_/minimax-h3-image`) on ONE unified host & weight store
//! (ZERO raw request JSON, ZERO `PathBuf` smuggling!).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3_image::SPEC as MINIMAX_H3_IMAGE_SPEC;
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{ImageFormat, ModelInputs as _, PromptInput, StagedMedia};
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen::{Error, QuantLane};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, build_latent_keep_weights_f32,
    is_blank_edit_prompt, is_pure_outpaint, outpaint_paste_allowed, prepare_edit_frame,
    resize_unpadded_overlap_rgb8, resolve_inherited_canvas_aspect, settle_pure_outpaint,
};
use strassen_media::kept_size::{Fit, KeptSize};
use strassen_model::diffusion::{build_rgb8_spatial_guides, log_spatial_prune_stats};
use strassen_model::staged_media::probe_staged_image_dims;
use strassen_model::entrypoint_pkg::{
    EntrypointPrepareHints, TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::geometry::{EXTENSION_TRIES, catalog_edit_frame, validated_edit_frame};
use strassen_model::step_checkpoint::resumed_try;
use strassen_model::{
    BoundaryWirePolicy, InPlaceEditSnapback, ModelError, ResolvedImageRef, Result as ModelResult,
    TextEncodeRequest, TypedPrepareCtx, WeightSlots, image_dit_package, resolve_prepared_or,
    stage_image_references,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::mount_h3_vae_on_store;
use crate::image_h3::{
    H3_IMAGE_DEFAULT_MEGAPIXELS, H3_IMAGE_GRID, H3_IMAGE_LATENT_CHANNELS, H3_IMAGE_MAX_PICTURES,
    H3_IMAGE_NOISE_AUG, H3_IMAGE_STEPS, H3_IMAGE_TAG, H3_IMAGE_TEXT_TAG, H3_IMAGE_VAE_SHORT_EDGES,
    H3_IMAGE_VISION_SHORT_EDGES, MinimaxH3ImageConfig, bound_short_edge,
    build_h3_image_packed_layout_with_compressed_refs, draw_h3_image_rng,
    encode_h3_image_reference_rgb8, h3_image_sigmas_f32, h3_image_timesteps,
    pack_h3_image_condition_and_target_latents_with_pruning, reference_latent_grid,
};
use crate::plugin_image_shared::{
    H3AppliedEditFrame, H3ImageCheckpointKind, H3ImageDecodeSpec, H3ImagePreparedRun,
    H3ImageResumeExpect, H3ImageResumeMeta, H3ImageSampleInput, H3ImageSampleMode,
    H3ImageSampleOutcome, H3ImageSampleParams, VAE_DECODER_SLOT, VAE_ENCODER_SLOT,
    apply_h3_edit_frame, build_edit_preserve_source, build_h3_image_prepare_hints,
    decode_and_finish_h3_image, encode_qwen3_vl_prompt, finish_h3_image_paused,
    h3_image_package_with_vae_slots, invalid_op, log_cut_white_margins, mount_h3_image_dit_trunk,
    resized_whole,
    open_staged_references, push_text_tag_segments, resolve_adaln_source,
    resolve_image_attn_and_seed, sample_h3_image_dit, unpack_h3_image_resume_checkpoint,
    unpatchify_h3_target_rows, validate_even_latent_grid,
};
use crate::ref2va::{DeterministicNormalRng, cuts_white_margins};
use crate::runner::{H3AdalnSource, H3PackedSegment, forward_h3_token_refiner};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig, PICTURE_TOKENS_AT_ONCE};
use crate::{MinimaxH3Modulation, patchify_video_latents};

const H3_IMAGE_QWEN3_VL_LAYER_OUT: i32 = 49;
const H3_IMAGE_QWEN3_VL_MAX_LAYER: usize = 50;
const H3_IMAGE_META_RESOURCE_KEY: &str = "minimax_h3_image:session_meta";
const MINIMAX_H3_IMAGE_I2I_NOISE_DOMAIN: &str = "minimax-h3-image.i2i-noise-stream/1:";

/// What the model sees beside the source. It repeats it as stripes in some pictures; with the source alone, as FLUX.3 Klein gets it, a
/// straight line may continue with a step (cr-637).
pub const H3_IMAGE_OUTPAINT_FILL: OutpaintFill = OutpaintFill::EdgeSmear;
pub const H3_IMAGE_OUTPAINT_BLEND: OutpaintBlendMode = OutpaintBlendMode::LatentEarly;

pub const MINIMAX_H3_IMAGE_PARALLEL_DEGREES: &[usize] =
    cozy_model_catalog::models::minimax_h3_image::SPEC.parallel_degrees;

pub const TAP_H3_IMAGE_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_H3_IMAGE_LATENT_FINAL: &str = "latent.final";
pub const TAP_H3_IMAGE_OUTPUT: &str = "image";

pub use cozy_model_catalog::models::minimax_h3_image::GenerateInput as MinimaxH3ImageInputs;

#[derive(Debug, Clone)]
struct ResolvedH3ImageLayout {
    req: NormalizedMinimaxH3ImageRequest,
    references: Vec<ResolvedImageRef>,
}

#[derive(Debug, Clone)]
pub struct NormalizedMinimaxH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub(crate) references: Vec<StagedMedia>,
    pub has_edit_target: bool,
    pub edit_frame: Option<EditFrame>,
    /// The result is as large as the edited picture, to the pixel.
    pub keep_size: bool,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
}

impl NormalizedMinimaxH3ImageRequest {
    /// How `<Picture 1>` keeps its size. A size, a shape or a frame that the caller names goes first.
    fn kept_size(&self, picture: Option<(u32, u32)>) -> Option<KeptSize> {
        let named = self.explicit_dimensions || self.aspect_ratio.is_some() || self.edit_frame.is_some_and(|frame| !frame.is_identity());
        let picture = picture.filter(|_| self.keep_size && self.has_edit_target && !named)?;
        KeptSize::plan(picture, &MinimaxH3ImageConfig::canonical().aspect_grid_spec(), self.megapixels, Fit::Stretch)
    }

    pub fn reference_count(&self) -> usize {
        self.references.len()
    }
}

fn build_normalized_h3_image(
    prompt: PromptInput,
    aspect_ratio_opt: Option<cozy_plugin_spec::AspectRatio>,
    megapixels_opt: Option<f64>,
    seed_opt: Option<u64>,
    edit_frame_opt: Option<CatalogEditFrame>,
    keep_size: bool,
) -> ModelResult<NormalizedMinimaxH3ImageRequest> {
    let canonical = MinimaxH3ImageConfig::canonical();
    let megapixels = megapixels_opt.unwrap_or(H3_IMAGE_DEFAULT_MEGAPIXELS);
    let aspect_ratio = aspect_ratio_opt
        .as_ref()
        .map(|ar| ar.as_str().trim().to_owned())
        .filter(|s| !s.is_empty());
    let (aw, ah) = aspect_ratio_opt
        .as_ref()
        .map_or((1.0, 1.0), |ar| (ar.width_part(), ar.height_part()));
    let (width, height) = canonical
        .snap_canvas(aw, ah, megapixels)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let (prompt_text, references, edit) =
        strassen_model::staged_media::take_edit_references(prompt, "minimax-h3-image", H3_IMAGE_MAX_PICTURES)?;
    Ok(NormalizedMinimaxH3ImageRequest {
        prompt: prompt_text,
        width,
        height,
        explicit_dimensions: false,
        megapixels,
        aspect_ratio,
        references,
        has_edit_target: edit.is_some(),
        edit_frame: validated_edit_frame(edit_frame_opt.as_ref().map(catalog_edit_frame))?,
        keep_size,
        seed: seed_opt.unwrap_or(42),
        num_images: 1,
        output_format: ImageFormat::Webp,
    })
}

pub fn format_minimax_h3_image_preformatted_prompt(prompt: &str, num_pictures: usize) -> String {
    let mut out = String::new();
    for idx in 1..=num_pictures {
        out.push_str(&format!("Picture {idx}: <__media__>"));
    }
    out.push_str(prompt);
    if out.is_empty() {
        out.push(' ');
    }
    out
}

pub fn resolve_minimax_h3_image_target_canvas(
    req: &NormalizedMinimaxH3ImageRequest,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    if vae_grid == H3_IMAGE_GRID
        && let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            req.explicit_dimensions || req.aspect_ratio.is_some(),
            req.has_edit_target,
            req.edit_frame,
            first_ref_wh,
        )
    {
        return MinimaxH3ImageConfig::canonical()
            .fit_canvas(f64::from(fw), f64::from(fh), req.megapixels)
            .map_err(|e| Error::Config(e.to_string()));
    }
    Ok((req.width, req.height))
}

pub fn estimate_h3_image_vae_decode_bytes(
    dec_cfg: &H3ViTDecoderConfig,
    target_width: u32,
    target_height: u32,
) -> u64 {
    let hidden = (dec_cfg.num_attention_heads as u64) * (dec_cfg.attention_head_dim as u64);
    let ffn = hidden * (dec_cfg.ffn_mult.max(1) as u64);
    let vit_act = (PICTURE_TOKENS_AT_ONCE as u64) * (hidden * 6 + ffn * 2) * 2;
    let output_bytes = u64::from(target_width) * u64::from(target_height) * (dec_cfg.out_channels.max(3) as u64) * 8;
    vit_act.saturating_add(output_bytes).saturating_add(64 * 1024 * 1024).saturating_mul(2)
}

pub struct ResolvedH3ImageVae {
    pub encoder: Option<(Arc<Checkpoint>, String)>,
    pub decoder_checkpoint: Arc<Checkpoint>,
    pub decoder_component: String,
}

pub fn resolve_h3_image_vae_components(
    primary_checkpoint: &Arc<Checkpoint>,
    vae_checkpoint: Option<&Arc<Checkpoint>>,
    vae_encoder_checkpoint: Option<&Arc<Checkpoint>>,
) -> strassen::Result<ResolvedH3ImageVae> {
    if !primary_checkpoint.header().is_v2()
        || vae_checkpoint.is_some_and(|ck| !ck.header().is_v2())
        || vae_encoder_checkpoint.is_some_and(|ck| !ck.header().is_v2())
    {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    let find_comp = |cks: &[&Arc<Checkpoint>], names: &[&str]| {
        cks.iter().find_map(|&ck| {
            names.iter().find_map(|&n| ck.header().component(n).map(|_| (Arc::clone(ck), n.to_owned())))
        })
    };
    // `vae` is a decoder-only companion slot (`components: ["vae_decoder"]`) and must NEVER
    // hijack `vae_encoder` when `vae_encoder` is unbound on T2I runs (otherwise cold-cache runs
    // would try to mount unfetched `vae_encoder` chunks from the companion `vae` checkpoint).
    let mut enc_cks: Vec<&Arc<Checkpoint>> = Vec::with_capacity(2);
    enc_cks.extend(vae_encoder_checkpoint);
    enc_cks.push(primary_checkpoint);
    let encoder = find_comp(&enc_cks, &["vae_encoder", "vae", "video_vae"]);

    let mut dec_cks: Vec<&Arc<Checkpoint>> = Vec::with_capacity(2);
    dec_cks.extend(vae_checkpoint);
    dec_cks.push(primary_checkpoint);
    let (decoder_checkpoint, decoder_component) = find_comp(&dec_cks, &["vae_decoder", "vae"]).ok_or_else(|| {
        Error::Config(
            "minimax-h3-image is missing required 2D `vae_decoder`/`vae` component (3D `video_vae` is incompatible with H3DecoderMode::Image2d)".into(),
        )
    })?;
    Ok(ResolvedH3ImageVae { encoder, decoder_checkpoint, decoder_component })
}

struct H3ImageSessionMeta {
    config: MinimaxH3ImageConfig,
    dit_lane: QuantLane,
    static_adaln_source: Option<H3AdalnSource>,
    outlier_key_blocks: Vec<bool>,
    block_norm_weights: Option<Vec<(Vec<f32>, Vec<f32>)>>,
    pdd_heads: Vec<(HostTensor, HostTensor)>,
    vae_decoder_dtype: DType,
    vae_encoder_dtype: Option<DType>,
}

fn resize_identity_if_needed(rgb: &[u8], w: u32, h: u32, vw: u32, vh: u32) -> AuthorResult<Vec<u8>> {
    if vw == w && vh == h {
        return Ok(rgb.to_vec());
    }
    prepare_edit_frame(rgb, w, h, &EditFrame::identity(), vw, vh)
        .map(|p| p.rgb)
        .map_err(|e| invalid_op("prepare_edit_frame", e))
}

/// Whether Workflow (1) pure outpaint on `minimax-h3-image` should capture the prepared source
/// canvas for post-decode `paste_original_rgba8` (`cr-709`): always true whenever either pixel
/// paste-back is allowed (`<= 1.25x` scale) or early latent clamping is active (colour-only match
/// when enlarged `> 1.25x`), regardless of `<= 4 MP` vs `> 4 MP` (`can_latent_blend`).
#[inline]
pub(crate) fn should_capture_h3_outpaint_source(
    interior_preserve: bool,
    paste_allowed: bool,
    can_latent_blend: bool,
) -> bool {
    interior_preserve && (paste_allowed || can_latent_blend)
}

// ============================================================================
// Pure `#[entrypoint]` (`_/minimax-h3-image::generate`)
// ============================================================================

#[entrypoint(package = "_/minimax-h3-image")]
async fn generate(req: &mut Request<'_>, input: MinimaxH3ImageInputs) -> AuthorResult<Image> {
    let layout = resolve_prepared_or(req, "minimax_h3_image::generate", || {
        let f = input.into_fields();
        let mut norm = build_normalized_h3_image(f.prompt, f.aspect_ratio, f.megapixels, f.seed, f.edit_frame, f.keep_size)?;
        let staged = stage_image_references("h3_image_ref", &norm.references, norm.has_edit_target, false)?;
        norm.references.clear();
        Ok(ResolvedH3ImageLayout { req: norm, references: staged.resolved })
    })?;
    let (mut attempt, mut resume) = resumed_try(req)?;
    loop {
        if let Some(image) = paint(req, &layout, attempt, resume.take()).await? {
            return Ok(image);
        }
        attempt += 1;
    }
}

/// The picture, or `None` if it's to be made once more, as an extension's added sides weren't painted (cr-637). Each try has a seed of its own.
async fn paint(req: &mut Request<'_>, layout: &ResolvedH3ImageLayout, attempt: u64, resume: Option<Vec<u8>>) -> AuthorResult<Option<Image>> {
    let meta = req
        .host_resource::<H3ImageSessionMeta>(H3_IMAGE_META_RESOURCE_KEY)
        .ok_or_else(|| invalid_op("minimax_h3_image::generate", "missing mounted H3ImageSessionMeta"))?;
    let cfg = &meta.config;
    let ratio = cfg.vae_decoder.patch_size_s as u32;
    let vae_grid = ratio * 2;
    let norm = &layout.req;
    let kept_size = norm.kept_size(layout.references.first().map(|read| (read.src_width, read.src_height)));
    let (attn_policy, effective_seed) = resolve_image_attn_and_seed(
        req, meta.dit_lane, norm.seed.wrapping_add(attempt), MINIMAX_H3_IMAGE_I2I_NOISE_DOMAIN, &layout.references,
    )?;

    let has_dynamic_heads = meta.pdd_heads.len() == H3_IMAGE_STEPS;
    let interior_preserve =
        is_pure_outpaint(norm.edit_frame, &norm.prompt, layout.references.len());
    let profile = req.inference_profile();
    let prune_cfg = SpatialRefPruneConfig::for_profile(profile);
    let cut_margins = cuts_white_margins(profile);

    // Resume fast path (`cr-497`): skip Qwen3-VL-32B text encoding, token_refiner, and
    // H3VaeEncoder reference encoding completely when `Invoke.resume_checkpoint` is present!
    let H3ImagePreparedRun {
        target_width,
        target_height,
        target_lat_h,
        target_lat_w,
        text_len: text_tokens,
        token_tags,
        ref_grids: ref_even_grids,
        ref_compressed_coords,
        primary_ref_rope_offset,
        cond_len: ref_row_count,
        refined_text,
        outpaint_mask,
        edit_source: raw_edit_source,
        outpaint_paste: prepared_outpaint_paste,
        sample_input,
    } = if let Some(resume_bytes) = resume {
        let can_inherit_canvas = vae_grid == H3_IMAGE_GRID
            && !layout.references.is_empty()
            && !(norm.explicit_dimensions || norm.aspect_ratio.is_some())
            && (norm.has_edit_target || norm.edit_frame.is_some());
        unpack_h3_image_resume_checkpoint(
            req,
            &resume_bytes,
            H3ImageCheckpointKind::MinimaxH3Image,
            &H3ImageResumeExpect {
                op: "minimax_h3_image::resume_checkpoint",
                expected_first_step: 0,
                expected_total_steps: H3_IMAGE_STEPS,
                expected_ref_count: layout.references.len(),
                max_pictures: H3_IMAGE_MAX_PICTURES,
                ratio,
                vae_grid,
                norm_width: norm.width,
                norm_height: norm.height,
                can_inherit_canvas,
                min_side: cfg.min_side,
                max_side: cfg.max_side,
                max_megapixels: cfg.max_megapixels,
                hidden_size: cfg.dit.hidden_size as usize,
                patch_dim: cfg.dit.video_patch_dim() as usize,
                max_token_tag: H3_IMAGE_TEXT_TAG,
                mode: H3ImageSampleMode::PddSingle { has_dynamic_heads },
                allow_latent_blend: interior_preserve,
                allow_outpaint_artifacts: norm.edit_frame.is_some() && interior_preserve,
            },
        )
        .await?
    } else {
        // 1. Open staged reference pictures & apply explicit `edit_frame`.
        let mut ref_decoded = open_staged_references(req, &layout.references).await?;
        let picture1_dims = ref_decoded.first().map(|&(w, h, _)| (w, h));
        let (pre_resolved_edit_canvas, applied_ef) = if norm.edit_frame.is_some() {
            let (tw, th) = resolve_minimax_h3_image_target_canvas(norm, picture1_dims, vae_grid)?;
            let applied = apply_h3_edit_frame(
                norm.edit_frame, &mut ref_decoded, tw, th, vae_grid,
                H3_IMAGE_OUTPAINT_FILL,
                interior_preserve,
            )?;
            (Some((tw, th)), applied)
        } else {
            (None, H3AppliedEditFrame::default())
        };
        let H3AppliedEditFrame {
            outpaint_mask,
            overlap_tok_rect: outpaint_overlap_tok_rect,
            unpadded_placement,
        } = applied_ef;
        let primary_ref_rope_offset = unpadded_placement.map(|p| p.rope_offset_hw());
        let paste_allowed = interior_preserve
            && match (norm.edit_frame, picture1_dims, pre_resolved_edit_canvas) {
                (Some(frame), Some((w, h)), Some((tw, th))) => {
                    outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, tw, th)
                }
                _ => false,
            };

        let mut ref_vae_resized = Vec::with_capacity(ref_decoded.len());
        let mut ref_raw_grids = Vec::with_capacity(ref_decoded.len());
        for (idx, &(w, h, ref rgb)) in ref_decoded.iter().enumerate() {
            let (vw, vh, grid, resized) = if idx == 0 && let Some(place) = unpadded_placement {
                let (dw, dh) = place.dst_dims();
                let resized = resize_unpadded_overlap_rgb8(rgb, w, h, &place)
                    .map_err(|e| invalid_op("resize_unpadded_overlap_rgb8", e))?;
                (dw, dh, (dh / ratio, dw / ratio), resized)
            } else if vae_grid == H3_IMAGE_GRID {
                let (vw, vh) = bound_short_edge(w, h, H3_IMAGE_VAE_SHORT_EDGES).map_err(|e| invalid_op("bound_short_edge", e))?;
                let grid = reference_latent_grid(vw, vh).map_err(|e| invalid_op("reference_latent_grid", e))?;
                let resized = match kept_size.filter(|_| idx == 0) {
                    Some(_) => resized_whole(rgb, (w, h), (vw, vh))?,
                    None => resize_identity_if_needed(rgb, w, h, vw, vh)?,
                };
                (vw, vh, grid, resized)
            } else {
                let (vw, vh) = ((w / vae_grid).max(1) * vae_grid, (h / vae_grid).max(1) * vae_grid);
                (vw, vh, (vh / ratio, vw / ratio), resize_identity_if_needed(rgb, w, h, vw, vh)?)
            };
            ref_raw_grids.push(grid);
            ref_vae_resized.push((vw, vh, resized));
        }
        req.check_cancelled()?;

        let (target_width, target_height) = match kept_size.map(|kept| kept.canvas).or(pre_resolved_edit_canvas) {
            Some(dims) => dims,
            None => resolve_minimax_h3_image_target_canvas(norm, ref_decoded.first().map(|&(w, h, _)| (w, h)), vae_grid)?,
        };
        let can_latent_blend = interior_preserve
            && H3_IMAGE_OUTPAINT_BLEND == OutpaintBlendMode::LatentEarly
            && outpaint_overlap_tok_rect.is_some()
            && ref_vae_resized
                .first()
                .is_some_and(|&(vw, vh, _)| vw == target_width && vh == target_height);
        let raw_edit_source = build_edit_preserve_source(
            should_capture_h3_outpaint_source(interior_preserve, paste_allowed, can_latent_blend),
            &ref_decoded,
        )?;
        let (target_lat_h, target_lat_w) =
            validate_even_latent_grid(target_width, target_height, ratio, "minimax_h3_image::generate")?;

        // 2. Encode Qwen3-VL layer-50 text + vision hidden states -> on-device `token_refiner`.
        let mut media_items = Vec::with_capacity(ref_decoded.len());
        for &(w, h, ref rgb) in &ref_decoded {
            let (vw, vh) = bound_short_edge(w, h, H3_IMAGE_VISION_SHORT_EDGES).map_err(|e| invalid_op("bound_short_edge", e))?;
            let resized = resize_identity_if_needed(rgb, w, h, vw, vh)?;
            media_items.push(Media::Image(req.stage_host_image(HostImage::from_rgb8(vw, vh, resized)?)?));
        }
        let formatted_prompt = format_minimax_h3_image_preformatted_prompt(&norm.prompt, media_items.len());
        let text_dim = cfg.dit.text_dim as usize;
        let (hidden, text_tokens, token_tags) = encode_qwen3_vl_prompt(
            req,
            &formatted_prompt,
            &media_items,
            Taps::single(Tap::BlockOut(H3_IMAGE_QWEN3_VL_LAYER_OUT as u32)),
            text_dim,
            "minimax_h3_image::encode_text",
        )
        .await?;
        if req.tap_enabled() {
            let text_f32 = req.readback(&hidden).await?.to_f32()?;
            req.tap_host_f32(TAP_H3_IMAGE_TEXT_HIDDEN, None, hidden.shape().to_vec(), &text_f32);
        }
        let text_2d = if hidden.shape().len() == 3 {
            req.compute(&hidden, |ops, x| ops.reshape(x, [text_tokens, text_dim])).await?
        } else {
            hidden
        };
        let refined_text = req.compute(&text_2d, |ops, x| forward_h3_token_refiner(ops, &cfg.dit, x)).await?;

        // 3. Deterministic RNG draws & reference VAE encoding via `H3VaeEncoder`.
        req.check_cancelled()?;
        let mut rng = DeterministicNormalRng::new(effective_seed);
        let draws = draw_h3_image_rng(&mut rng, &ref_raw_grids, target_lat_h, target_lat_w)
            .map_err(|e| invalid_op("draw_h3_image_rng", e))?;

        let (mut ref_latents_owned, mut ref_even_grids) = (Vec::with_capacity(ref_vae_resized.len()), Vec::with_capacity(ref_vae_resized.len()));
        if !ref_vae_resized.is_empty() {
            let enc_dt = meta.vae_encoder_dtype.ok_or_else(|| AuthorError::MissingWeight {
                slot: VAE_ENCODER_SLOT.into(),
                key: "vae_encoder".into(),
            })?;
            req.stage("encoding reference images");
            for (idx, (vw, vh, rgb)) in ref_vae_resized.iter().enumerate() {
                let (vals, lh, lw) = encode_h3_image_reference_rgb8(
                    req, VAE_ENCODER_SLOT, &cfg.vae_encoder, rgb, *vw as usize, *vh as usize,
                    &draws.posterior_noise[idx].2, enc_dt, true,
                )
                .await
                .map_err(|e| e.into_author_error("h3_image_ref_encode"))?;
                ref_even_grids.push((lh, lw));
                ref_latents_owned.push((lh, lw, vals));
            }
        }

        let need_rgb_guides = prune_cfg.is_some() || cut_margins;
        let ref_rgb_guides = build_rgb8_spatial_guides(
            need_rgb_guides,
            &ref_vae_resized,
            &ref_even_grids,
            2,
            Some(cfg.vae_encoder.spatial_compression_ratio()),
            "minimax_h3_image::rgb_guide",
        )?;

        let ref_slices: Vec<_> = ref_latents_owned.iter().map(|(h, w, v)| (*h, *w, v.as_slice())).collect();
        let ref_noise_slices: Vec<_> = draws.reference_noise.iter().map(|(h, w, v)| (*h, *w, v.as_slice())).collect();
        let packed_latents = pack_h3_image_condition_and_target_latents_with_pruning(
            &ref_slices,
            &ref_noise_slices,
            &draws.target_noise,
            target_lat_h,
            target_lat_w,
            H3_IMAGE_NOISE_AUG,
            prune_cfg.as_ref(),
            cut_margins,
            need_rgb_guides.then_some(ref_rgb_guides.as_slice()),
            norm.has_edit_target || norm.edit_frame.is_some() || interior_preserve,
        )
        .map_err(|e| invalid_op("pack_h3_image_condition_and_target_latents_with_pruning", e))?;
        packed_latents.margins_cut.iter().for_each(|(ref_idx, kept)| log_cut_white_margins(*ref_idx, kept));
        log_spatial_prune_stats(
            "minimax-h3-image", prune_cfg.is_some(), &packed_latents.spatial_stats, !ref_rgb_guides.is_empty(),
        );
        let (cond_rows_f32, target_rows_f32, ref_row_count, ref_compressed_coords) = (
            packed_latents.cond_rows,
            packed_latents.target_rows,
            packed_latents.cond_row_count,
            packed_latents.ref_compressed_coords,
        );

        let latent_outpaint = if can_latent_blend
            && let Some((ox, oy, ow, oh)) = outpaint_overlap_tok_rect
            && let Some((lh, lw, vals)) = ref_latents_owned.first()
            && (*lh, *lw) == (target_lat_h, target_lat_w)
        {
            let z0_rows = patchify_video_latents(
                vals,
                H3_IMAGE_LATENT_CHANNELS,
                1,
                *lh as usize,
                *lw as usize,
            )
            .map_err(|e| invalid_op("patchify_h3_z0", e))?;
            let keep_w = build_latent_keep_weights_f32(target_lat_h / 2, target_lat_w / 2, (ox, oy, ow, oh), 1);
            Some((z0_rows, keep_w))
        } else {
            None
        };

        H3ImagePreparedRun {
            target_width,
            target_height,
            target_lat_h,
            target_lat_w,
            text_len: text_tokens,
            token_tags,
            ref_grids: ref_even_grids,
            ref_compressed_coords,
            primary_ref_rope_offset,
            cond_len: ref_row_count,
            refined_text,
            outpaint_mask,
            edit_source: raw_edit_source,
            outpaint_paste: paste_allowed,
            sample_input: H3ImageSampleInput::Fresh {
                cond_rows_f32,
                target_rows_f32,
                dummy_audio_f32: None,
                latent_outpaint,
            },
        }
    };
    let outpaint_paste = interior_preserve && prepared_outpaint_paste;

    // 4. Resolve AdaLN tables + rebuild deterministic `[text | refs | target]` packed layout.
    let ts = h3_image_timesteps();
    let req_t: Vec<f32> = ts.iter().copied().chain(std::iter::once(H3_IMAGE_NOISE_AUG)).collect();
    let req_pairs: Vec<(f32, u8)> = ts
        .iter()
        .flat_map(|&t| [(t, H3_IMAGE_TAG), (t, H3_IMAGE_TEXT_TAG), (H3_IMAGE_NOISE_AUG, H3_IMAGE_TAG)])
        .collect();
    let adaln_source = resolve_adaln_source(req, &cfg.dit, meta.static_adaln_source.as_ref(), &req_t, &req_pairs).await?;

    let ref_specs: Vec<(u32, u32, Option<(u32, u32)>)> = ref_even_grids
        .iter()
        .enumerate()
        .map(|(idx, &(h, w))| (h, w, if idx == 0 { primary_ref_rope_offset } else { None }))
        .collect();
    let packed_layout = build_h3_image_packed_layout_with_compressed_refs(
        &token_tags,
        &ref_specs,
        ref_compressed_coords.as_deref(),
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| invalid_op("build_h3_image_packed_layout_with_compressed_refs", e))?;
    if packed_layout.reference_rows != ref_row_count {
        return Err(AuthorError::InvalidShape {
            op: "minimax_h3_image::resume_checkpoint".into(),
            detail: format!(
                "checkpoint cond_len {ref_row_count} != packed layout reference_rows {}",
                packed_layout.reference_rows
            ),
        });
    }

    let mut segments = Vec::new();
    push_text_tag_segments(&mut segments, &packed_layout.token_tags, text_tokens, H3_IMAGE_TEXT_TAG)?;
    if ref_row_count > 0 {
        segments.push(H3PackedSegment { start: text_tokens, len: ref_row_count, t_slot: 1, tag: H3_IMAGE_TAG });
    }
    segments.push(H3PackedSegment {
        start: text_tokens + ref_row_count,
        len: packed_layout.target_rows,
        t_slot: 0,
        tag: H3_IMAGE_TAG,
    });

    // 5. Run 6-step on-device resumable `req.sample_resumable(...)`!
    let step_slot_timesteps: Vec<Vec<f32>> = ts.iter().map(|&t| vec![t, H3_IMAGE_NOISE_AUG]).collect();
    let step_norm_timesteps: Vec<Vec<f32>> = ts.iter().map(|&t| vec![t]).collect();
    let sigmas = h3_image_sigmas_f32();
    let sample_outcome = sample_h3_image_dit(
        req,
        &refined_text,
        sample_input,
        &H3ImageSampleParams {
            dit_cfg: &cfg.dit,
            adaln_source: &adaln_source,
            segments: &segments,
            step_slot_timesteps: &step_slot_timesteps,
            step_norm_timesteps: &step_norm_timesteps,
            sigmas: &sigmas,
            pdd_heads: has_dynamic_heads.then_some(meta.pdd_heads.as_slice()),
            position_ids: &packed_layout.position_ids,
            text_len: text_tokens,
            cond_len: ref_row_count,
            target_len: packed_layout.target_rows,
            total_tokens: packed_layout.total_tokens,
            attn_policy: &attn_policy,
            outlier_key_blocks: &meta.outlier_key_blocks,
            block_norm_weights: meta.block_norm_weights.as_deref(),
            mode: H3ImageSampleMode::PddSingle { has_dynamic_heads },
        },
    )
    .await?;
    let denoised_rows = match sample_outcome {
        H3ImageSampleOutcome::Completed(rows) => rows,
        H3ImageSampleOutcome::Paused(paused) => match finish_h3_image_paused(
            req,
            H3ImageCheckpointKind::MinimaxH3Image,
            attempt,
            paused,
            H3ImageResumeMeta {
                first_step: 0,
                target_width,
                target_height,
                target_lat_h,
                target_lat_w,
                text_len: text_tokens,
                cond_len: ref_row_count,
                token_tags,
                ref_grids: ref_even_grids,
                ref_compressed_coords,
                primary_ref_rope_offset,
                outpaint_paste,
            },
            outpaint_mask.as_deref(),
            raw_edit_source.as_ref(),
        )? {},
    };

    // 6. Unpatchify -> 256×256 tiled 2D `H3ViTDecoder(Image2d)` decode with 1× typed OOM retry.
    let latent_4d = unpatchify_h3_target_rows(&denoised_rows, target_lat_h, target_lat_w)?;
    let latent_shape = [1usize, cfg.dit.in_channels as usize, target_lat_h as usize, target_lat_w as usize];
    if req.tap_enabled() {
        req.tap_host_f32(TAP_H3_IMAGE_LATENT_FINAL, Some(H3_IMAGE_STEPS), latent_shape.to_vec(), &latent_4d);
    }
    decode_and_finish_h3_image(
        req,
        &latent_4d,
        raw_edit_source.as_ref(),
        outpaint_mask.as_deref(),
        &H3ImageDecodeSpec {
            dec_cfg: &cfg.vae_decoder,
            vae_decoder_dtype: meta.vae_decoder_dtype,
            latent_shape: latent_shape.as_slice(),
            relieve_bytes: estimate_h3_image_vae_decode_bytes(&cfg.vae_decoder, target_width, target_height),
            pre_relieve_if_tight: false,
            decode_op_name: "h3_image_vae_decode",
            output_tap_name: TAP_H3_IMAGE_OUTPUT,
            output_format: norm.output_format,
            outpaint_paste,
            last_try: attempt + 1 >= EXTENSION_TRIES,
            kept_size,
            snapback: InPlaceEditSnapback {
                has_edit_target: norm.has_edit_target,
                upscale: false,
                interior_preserve,
                edit_frame: norm.edit_frame,
                primary_ref_artifact_id: layout.references.first().map(|r| r.artifact_id.as_str()),
                model_label: "minimax-h3-image",
            },
        },
    )
    .await
}

// ============================================================================
// Declarative `TypedEntrypointPackage` (`image_package()`)
// ============================================================================

fn prepare_h3_image_generate(
    input: &MinimaxH3ImageInputs,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let mut req = build_normalized_h3_image(
        input.prompt.clone(), input.aspect_ratio.clone(), input.megapixels, input.seed, input.edit_frame.clone(), input.keep_size,
    )?;
    let refs = std::mem::take(&mut req.references);
    let kept = req.kept_size(refs.first().and_then(probe_staged_image_dims));
    if let Some(kept) = kept {
        (req.width, req.height) = kept.canvas;
    }
    let edit_preserve = settle_pure_outpaint(&mut req.edit_frame, &mut req.prompt, refs.len(), "<Picture 1>")
        || (refs.is_empty()
            && req.edit_frame.is_some_and(|ef| {
                ef.has_outpaint() && (ef.preserve_interior || is_blank_edit_prompt(&req.prompt))
            }));
    build_h3_image_prepare_hints(
        ctx, req.prompt.clone(), req.width, req.height, H3_IMAGE_STEPS, req.seed, req.megapixels,
        req.aspect_ratio.clone(), None, edit_preserve, "h3_image_ref", &refs, req.has_edit_target,
        |references| ResolvedH3ImageLayout { req, references },
    )
    .map(|hints| hints.at_kept_size(kept))
}

fn mount_h3_image_vae_and_meta(
    _engine: &Arc<strassen::Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let primary_ck = weights.require_checkpoint("transformer")?;
    let ResolvedH3ImageVae { encoder, decoder_checkpoint: dec_ck, decoder_component: dec_comp_name } =
        resolve_h3_image_vae_components(
            primary_ck,
            weights.checkpoint("vae").or_else(|| weights.checkpoint_by_leaf("vae")),
            weights.checkpoint_by_leaf("vae_encoder"),
        )?;

    let dit_comp = primary_ck.component("transformer").map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut cfg = MinimaxH3ImageConfig::from_config(dit_comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let pruned_layout = (cfg.dit.modulation == MinimaxH3Modulation::AdalnPruned)
        .then(|| cfg.effective_adaln_table_layout().map_err(|e| ModelError::InvalidInput(e.to_string())))
        .transpose()?;
    let dec_comp = dec_ck.component(&dec_comp_name).map_err(|e| ModelError::Weights(e.to_string()))?;
    cfg.vae_decoder = H3ViTDecoderConfig::from_config(dec_comp, H3DecoderMode::Image2d)
        .map_err(|e| ModelError::InvalidInput(format!("minimax-h3-image VAE 2D decoder config: {e}")))?;

    let (dit_lane, static_adaln_source, outlier_key_blocks, block_norm_weights) =
        mount_h3_image_dit_trunk(store, primary_ck, &mut cfg.dit, pruned_layout.as_ref())?;
    let vae_decoder_dtype = mount_h3_vae_on_store(store, VAE_DECODER_SLOT, dec_ck, &dec_comp_name, H3DecoderMode::Image2d)
        .map_err(|e| ModelError::Weights(format!("mount 2D vae_decoder: {e}")))?;
    let vae_encoder_dtype = match encoder {
        Some((enc_ck, enc_comp)) => Some(
            mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, enc_ck, &enc_comp, H3DecoderMode::Image2d)
                .map_err(|e| ModelError::Weights(format!("mount vae_encoder: {e}")))?,
        ),
        None => None,
    };

    let (patch_dim, h_dim) = (cfg.dit.video_patch_dim() as usize, cfg.dit.hidden_size as usize);
    let mut pdd_heads = Vec::with_capacity(cfg.num_pdd_heads);
    for step_idx in 0..cfg.num_pdd_heads {
        let w = store.read_f32("model", &format!("pdd_proj_out.{step_idx}.weight"))
            .map_err(|e| ModelError::Weights(format!("read pdd_proj_out.{step_idx}.weight: {e}")))?;
        let b = store.read_f32("model", &format!("pdd_proj_out.{step_idx}.bias"))
            .map_err(|e| ModelError::Weights(format!("read pdd_proj_out.{step_idx}.bias: {e}")))?;
        pdd_heads.push((
            HostTensor::from_f32(&w, vec![patch_dim, h_dim]).map_err(|e| ModelError::Weights(e.to_string()))?,
            HostTensor::from_f32(&b, vec![patch_dim]).map_err(|e| ModelError::Weights(e.to_string()))?,
        ));
    }

    resources.insert(
        H3_IMAGE_META_RESOURCE_KEY.to_owned(),
        Arc::new(H3ImageSessionMeta {
            config: cfg,
            dit_lane,
            static_adaln_source,
            outlier_key_blocks,
            block_norm_weights,
            pdd_heads,
            vae_decoder_dtype,
            vae_encoder_dtype,
        }),
    );
    Ok(())
}

fn h3_image_text_encode_template() -> TextEncodeRequest {
    TextEncodeRequest::new("", 0)
        .with_layer_indices(vec![H3_IMAGE_QWEN3_VL_LAYER_OUT])
        .with_max_layer(H3_IMAGE_QWEN3_VL_MAX_LAYER)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
}

fn h3_image_warm_key(weights: &WeightSlots) -> Option<WarmSessionKeySpec> {
    weights.checkpoint("transformer").map(|primary_ck| {
        match resolve_h3_image_vae_components(
            primary_ck,
            weights.checkpoint("vae").or_else(|| weights.checkpoint_by_leaf("vae")),
            weights.checkpoint_by_leaf("vae_encoder"),
        ) {
            Ok(ResolvedH3ImageVae { encoder, decoder_checkpoint, decoder_component }) => {
                WarmSessionKeySpec::new()
                    .with_primary_sha(primary_ck.base_sha256())
                    .with_vae_tag(decoder_checkpoint.base_sha256())
                    .with_flag("vae_encoder", encoder.as_ref().map_or("none", |(ck, _)| ck.base_sha256()))
                    .with_flag("vae_encoder_comp", encoder.as_ref().map_or("none", |(_, n)| n.as_str()))
                    .with_flag("vae_decoder_comp", decoder_component)
            }
            Err(_) => WarmSessionKeySpec::new()
                .with_primary_sha(primary_ck.base_sha256())
                .with_vae_tag(primary_ck.base_sha256())
                .with_flag("vae_decoder_comp", "missing"),
        }
    })
}

/// Declarative pure typed `#[entrypoint]` package for **MiniMax-H3-Image** (`_/minimax-h3-image`).
pub fn image_package() -> TypedEntrypointPackage {
    h3_image_package_with_vae_slots(
        image_dit_package(
            &MINIMAX_H3_IMAGE_SPEC,
            BoundaryWirePolicy::strict(),
            Arc::new(|engine, store, w, _slot_cfgs, resources| {
                mount_h3_image_vae_and_meta(engine, store, w, resources)
            }),
            MinimaxH3ImageConfig::from_config,
            None,
            None,
            false,
        )
        .with_entrypoint(&GENERATE_REGISTRATION, prepare_h3_image_generate),
        h3_image_text_encode_template(),
        &[VAE_DECODER_SLOT, VAE_ENCODER_SLOT],
        h3_image_warm_key,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_ckpt(
        store: &tensorfs::store::Store,
        tag: &[u8],
        comp_names: &[&str],
    ) -> Arc<Checkpoint> {
        use tensorfs::format::{
            Body, COZY_ARCH_MINIMAX_H3_IMAGE_DIT, COZY_ARCH_MINIMAX_H3_VAE_ENCODER,
            COZY_ARCH_MINIMAX_H3_VIDEO_VAE, ClassRef, Component, ComponentV2, Config, Dtype,
            GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, SLAB_ALIGN,
            Tensor as TfsTensor,
        };

        let mut chunks = Vec::with_capacity(comp_names.len());
        let mut comps = Vec::with_capacity(comp_names.len());
        for (idx, &name) in comp_names.iter().enumerate() {
            let mut blob = vec![0u8; SLAB_ALIGN as usize];
            let copy_len = tag.len().min(blob.len().saturating_sub(8));
            blob[..copy_len].copy_from_slice(&tag[..copy_len]);
            blob[copy_len..copy_len + 8].copy_from_slice(&(idx as u64).to_le_bytes());
            let obj = store.put_bytes(&blob).unwrap();
            let aligned_bytes = obj.length;
            chunks.push(obj);
            let arch = match name {
                "transformer" => COZY_ARCH_MINIMAX_H3_IMAGE_DIT,
                "vae_encoder" => COZY_ARCH_MINIMAX_H3_VAE_ENCODER,
                _ => COZY_ARCH_MINIMAX_H3_VIDEO_VAE,
            };
            comps.push(ComponentV2 {
                component: Component {
                    name: name.into(),
                    class: ClassRef::new("test", "1", name),
                    config: Config::default(),
                    tensors: vec![TfsTensor {
                        key: "w".into(),
                        dtype: Dtype::BF16,
                        shape: vec![1],
                        body: Body::Data(Location {
                            chunk: idx as u64,
                            offset: 0,
                            length: 2,
                        }),
                    }],
                    assets: std::collections::BTreeMap::new(),
                    ..Default::default()
                },
                arch: arch.into(),
                groups: BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes,
                    },
                )]),
                tensor_groups: vec![GROUP_PINNED_SHARED],
            });
        }
        let header = Header::new_v2(chunks, None, comps, Metadata::new()).unwrap();
        let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
    }

    /// What the catalogue says of the canvas is what both image models do.
    /// Made on a canvas of its model's own, an edit that keeps its size is said to be as large as its picture.
    #[test]
    fn an_edit_that_keeps_its_size_says_its_pictures() {
        let mut item = cozy_plugin_spec::ResolvedStagedMedia::from_path("photo", cozy_plugin_spec::MediaKind::Image, std::path::PathBuf::from("/virtual/photo.png"));
        (item.width, item.height, item.sha256) = (Some(1920), Some(1080), Some("a".repeat(64)));
        let mut staged = cozy_plugin_spec::StagedInputs::default();
        staged.insert(item);
        let sizes = |keep: bool| {
            let prompt = serde_json::json!({"text": "Make it snow", "references": [{"key": "photo", "type": "image", "file": "photo", "role": "edit"}]});
            let hints = image_package().prepare_invocation("generate", serde_json::json!({"prompt": prompt, "keep_size": keep}), &strassen_model::PrepareMeta::default(), Some(&staged)).unwrap();
            let made = hints.geometry.unwrap();
            ((made.width, made.height), (hints.output_meta.width, hints.output_meta.height))
        };
        assert_eq!(sizes(true), ((2720, 1536), (1920, 1080)));
        assert_ne!(sizes(false).1, (1920, 1080));
    }

    #[test]
    fn the_catalogue_has_the_models_canvas() {
        let h3 = MinimaxH3ImageConfig::canonical();
        let ph3 = crate::p_h3_image::PH3ImageConfig::canonical();
        for (spec, own) in [
            (&MINIMAX_H3_IMAGE_SPEC, (h3.grid, h3.min_side, h3.max_side, h3.max_megapixels)),
            (&cozy_model_catalog::models::p_h3_image::SPEC, (ph3.grid, ph3.min_side, ph3.max_side, ph3.max_megapixels)),
        ] {
            let said = spec.canvas.unwrap();
            assert_eq!((said.grid, said.min_side, said.max_side, said.max_mp), own, "{}", spec.id);
        }
    }

    /// The box promises "same size as the original" by what the field says.
    #[test]
    fn the_catalogue_says_whose_size_is_kept() {
        for (spec, own) in [
            (&MINIMAX_H3_IMAGE_SPEC, MinimaxH3ImageConfig::canonical().aspect_grid_spec()),
            (&cozy_model_catalog::models::p_h3_image::SPEC, crate::p_h3_image::PH3ImageConfig::canonical().aspect_grid_spec()),
        ] {
            assert_eq!(own.min_aspect.recip(), own.max_aspect);
            for field in spec.entrypoints.iter().flat_map(|function| function.fields).filter(|field| field.name == "keep_size") {
                let said: serde_json::Value = serde_json::from_str(field.extra_json.unwrap()).unwrap();
                let said = &said["keeps"];
                assert_eq!((said["megapixels"].as_f64(), said["side"].as_f64(), said["ratio"].as_f64()), (Some(own.max_megapixels), Some(own.max_side.into()), Some(own.max_aspect)));
            }
        }
    }

    #[test]
    fn resolve_h3_image_vae_components_prefers_companion_slots_and_separates_warm_keys() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path().join("store")).unwrap();

        let primary_ck = make_test_ckpt(
            &store,
            b"h3-image-primary-int8-bundled",
            &["transformer", "vae_decoder", "vae_encoder"],
        );
        let companion_dec_ck =
            make_test_ckpt(&store, b"h3-image-companion-bf16-decoder", &["vae_decoder"]);
        let companion_full_bf16_ck = make_test_ckpt(
            &store,
            b"h3-image-companion-bf16-full-checkpoint",
            &["transformer", "vae_decoder", "vae_encoder"],
        );
        let companion_vae_ck =
            make_test_ckpt(&store, b"h3-image-companion-bf16-unified-vae", &["vae"]);
        let companion_enc_ck =
            make_test_ckpt(&store, b"h3-image-companion-bf16-encoder", &["vae_encoder"]);

        let hints = EntrypointPrepareHints::typed("generate");

        // 1. Primary-only (no companion slots) resolves both decoder and encoder to primary_ck.
        let primary_only = resolve_h3_image_vae_components(&primary_ck, None, None).unwrap();
        assert_eq!(primary_only.decoder_checkpoint.id().sha256, primary_ck.id().sha256);
        assert_eq!(primary_only.decoder_component, "vae_decoder");
        let (enc_ck, enc_comp) = primary_only.encoder.as_ref().unwrap();
        assert_eq!(enc_ck.id().sha256, primary_ck.id().sha256);
        assert_eq!(enc_comp, "vae_encoder");

        let pkg = image_package();
        let build_plan = |w: &WeightSlots| pkg.build_mount_plan(w, &hints).unwrap().unwrap();

        let mut primary_weights = WeightSlots::new();
        primary_weights.insert_checkpoint("transformer", Arc::clone(&primary_ck), None);
        let primary_plan = build_plan(&primary_weights);
        let primary_key = primary_plan.warm_key.unwrap();
        assert_eq!(primary_key.primary_sha.as_deref(), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(primary_key.vae_tag.as_deref(), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(primary_key.extra_flags.get("vae_encoder").map(String::as_str), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(primary_key.extra_flags.get("vae_encoder_comp").map(String::as_str), Some("vae_encoder"));
        assert_eq!(primary_key.extra_flags.get("vae_decoder_comp").map(String::as_str), Some("vae_decoder"));

        // 2a. Explicit companion `vae` carrying `vae_decoder` overrides primary's bundled `vae_decoder`
        //     and produces a distinct WarmSessionKeySpec (encoder falls back to primary_ck).
        let with_comp_dec =
            resolve_h3_image_vae_components(&primary_ck, Some(&companion_dec_ck), None).unwrap();
        assert_eq!(with_comp_dec.decoder_checkpoint.id().sha256, companion_dec_ck.id().sha256);
        assert_eq!(with_comp_dec.decoder_component, "vae_decoder");
        let (enc_ck, enc_comp) = with_comp_dec.encoder.as_ref().unwrap();
        assert_eq!(enc_ck.id().sha256, primary_ck.id().sha256);
        assert_eq!(enc_comp, "vae_encoder");

        let mut comp_dec_weights = WeightSlots::new();
        comp_dec_weights.insert_checkpoint("transformer", Arc::clone(&primary_ck), None);
        comp_dec_weights.insert_checkpoint("vae", Arc::clone(&companion_dec_ck), None);
        let comp_dec_key = build_plan(&comp_dec_weights).warm_key.unwrap();
        assert_ne!(comp_dec_key, primary_key);
        assert_eq!(comp_dec_key.vae_tag.as_deref(), Some(companion_dec_ck.id().sha256.as_str()));
        assert_eq!(comp_dec_key.extra_flags.get("vae_decoder_comp").map(String::as_str), Some("vae_decoder"));
        assert_eq!(comp_dec_key.extra_flags.get("vae_encoder").map(String::as_str), Some(primary_ck.id().sha256.as_str()));

        // 2b. Full companion checkpoint passed on leaf-qualified `generate.models.vae` (e.g.,
        //     `--model vae=minimaxai/minimax-h3-image@0.1.1:bf16` on T2I where `vae_encoder` slot
        //     is unbound and only `vae_decoder` was fetched) overrides decoder ONLY and MUST NOT
        //     hijack `vae_encoder` (encoder remains on `primary_ck`).
        let with_full_bf16_vae =
            resolve_h3_image_vae_components(&primary_ck, Some(&companion_full_bf16_ck), None).unwrap();
        assert_eq!(with_full_bf16_vae.decoder_checkpoint.id().sha256, companion_full_bf16_ck.id().sha256);
        assert_eq!(with_full_bf16_vae.decoder_component, "vae_decoder");
        let (enc_ck, enc_comp) = with_full_bf16_vae.encoder.as_ref().unwrap();
        assert_eq!(enc_ck.id().sha256, primary_ck.id().sha256);
        assert_eq!(enc_comp, "vae_encoder");

        let mut leaf_vae_weights = WeightSlots::new();
        leaf_vae_weights.insert_checkpoint("transformer", Arc::clone(&primary_ck), None);
        leaf_vae_weights.insert_checkpoint("generate.models.vae", Arc::clone(&companion_full_bf16_ck), None);
        let leaf_vae_key = build_plan(&leaf_vae_weights).warm_key.unwrap();
        assert_ne!(leaf_vae_key, primary_key);
        assert_eq!(leaf_vae_key.vae_tag.as_deref(), Some(companion_full_bf16_ck.id().sha256.as_str()));
        assert_eq!(leaf_vae_key.extra_flags.get("vae_decoder_comp").map(String::as_str), Some("vae_decoder"));
        assert_eq!(leaf_vae_key.extra_flags.get("vae_encoder").map(String::as_str), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(leaf_vae_key.extra_flags.get("vae_encoder_comp").map(String::as_str), Some("vae_encoder"));

        // 2c. Explicit companion `vae` carrying unified `vae` overrides primary's bundled decoder
        //     only (encoder stays on `primary_ck` unless explicitly bound via `vae_encoder`).
        let with_comp_vae =
            resolve_h3_image_vae_components(&primary_ck, Some(&companion_vae_ck), None).unwrap();
        assert_eq!(with_comp_vae.decoder_checkpoint.id().sha256, companion_vae_ck.id().sha256);
        assert_eq!(with_comp_vae.decoder_component, "vae");
        let (enc_ck, enc_comp) = with_comp_vae.encoder.as_ref().unwrap();
        assert_eq!(enc_ck.id().sha256, primary_ck.id().sha256);
        assert_eq!(enc_comp, "vae_encoder");

        let mut comp_vae_weights = WeightSlots::new();
        comp_vae_weights.insert_checkpoint("transformer", Arc::clone(&primary_ck), None);
        comp_vae_weights.insert_checkpoint("vae", Arc::clone(&companion_vae_ck), None);
        let comp_vae_key = build_plan(&comp_vae_weights).warm_key.unwrap();
        assert_ne!(comp_vae_key, primary_key);
        assert_eq!(comp_vae_key.vae_tag.as_deref(), Some(companion_vae_ck.id().sha256.as_str()));
        assert_eq!(comp_vae_key.extra_flags.get("vae_decoder_comp").map(String::as_str), Some("vae"));
        assert_eq!(comp_vae_key.extra_flags.get("vae_encoder").map(String::as_str), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(comp_vae_key.extra_flags.get("vae_encoder_comp").map(String::as_str), Some("vae_encoder"));

        // 3a. Explicit companion `vae_encoder` with `vae` omitted overrides encoder while decoder stays primary_ck.
        let enc_only =
            resolve_h3_image_vae_components(&primary_ck, None, Some(&companion_enc_ck)).unwrap();
        assert_eq!(enc_only.decoder_checkpoint.id().sha256, primary_ck.id().sha256);
        assert_eq!(enc_only.decoder_component, "vae_decoder");
        let (enc_ck, enc_comp) = enc_only.encoder.as_ref().unwrap();
        assert_eq!(enc_ck.id().sha256, companion_enc_ck.id().sha256);
        assert_eq!(enc_comp, "vae_encoder");

        let mut enc_only_weights = WeightSlots::new();
        enc_only_weights.insert_checkpoint("transformer", Arc::clone(&primary_ck), None);
        enc_only_weights.insert_checkpoint("generate.models.vae_encoder", Arc::clone(&companion_enc_ck), None);
        let enc_only_key = build_plan(&enc_only_weights).warm_key.unwrap();
        assert_ne!(enc_only_key, primary_key);
        assert_eq!(enc_only_key.vae_tag.as_deref(), Some(primary_ck.id().sha256.as_str()));
        assert_eq!(enc_only_key.extra_flags.get("vae_encoder").map(String::as_str), Some(companion_enc_ck.id().sha256.as_str()));
        assert_eq!(enc_only_key.extra_flags.get("vae_encoder_comp").map(String::as_str), Some("vae_encoder"));

        // 3b. Distinct companion `vae_encoder` + companion `vae`: `vae_encoder` beats `vae` for encoder,
        //     `vae` beats `primary_ck` for decoder.
        let both_comp = resolve_h3_image_vae_components(
            &primary_ck,
            Some(&companion_vae_ck),
            Some(&companion_enc_ck),
        )
        .unwrap();
        assert_eq!(both_comp.decoder_checkpoint.id().sha256, companion_vae_ck.id().sha256);
        assert_eq!(both_comp.decoder_component, "vae");
        let (enc_ck, enc_comp) = both_comp.encoder.as_ref().unwrap();
        assert_eq!(enc_ck.id().sha256, companion_enc_ck.id().sha256);
        assert_eq!(enc_comp, "vae_encoder");

        let mut both_weights = WeightSlots::new();
        both_weights.insert_checkpoint("transformer", Arc::clone(&primary_ck), None);
        both_weights.insert_checkpoint("vae", Arc::clone(&companion_vae_ck), None);
        both_weights.insert_checkpoint("generate.models.vae_encoder", Arc::clone(&companion_enc_ck), None);
        let both_key = build_plan(&both_weights).warm_key.unwrap();
        assert_ne!(both_key, comp_vae_key);
        assert_eq!(both_key.vae_tag.as_deref(), Some(companion_vae_ck.id().sha256.as_str()));
        assert_eq!(both_key.extra_flags.get("vae_encoder").map(String::as_str), Some(companion_enc_ck.id().sha256.as_str()));
        assert_eq!(both_key.extra_flags.get("vae_encoder_comp").map(String::as_str), Some("vae_encoder"));
        assert_eq!(both_key.extra_flags.get("vae_decoder_comp").map(String::as_str), Some("vae"));
    }

    #[test]
    fn headlock_multi_ref_and_interior_edit_disable_outpaint_locking_while_pure_outpaint_keeps_it() {
        use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
        use serde_json::json;
        use strassen_model::PrepareMeta;

        let pkg = image_package();
        let meta = PrepareMeta::default();
        let headlock_frame = EditFrame::rect(-0.0954, 0.0, 1.5155, 0.9354);
        let pure_outpaint_frame = headlock_frame.with_preserve_interior(true);
        let frame_json = json!({
            "x": headlock_frame.x,
            "y": headlock_frame.y,
            "w": headlock_frame.w,
            "h": headlock_frame.h,
        });
        let pure_frame_json = json!({
            "x": pure_outpaint_frame.x,
            "y": pure_outpaint_frame.y,
            "w": pure_outpaint_frame.w,
            "h": pure_outpaint_frame.h,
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

        // Workflow (2) Edit-with-outpainting: exact `headlock` 4-ref Character swap (`<edit:hold>`
        // + 2-sheet Character + extra ref) disables `edit_preserve`, disables `LatentEarly`,
        // disables `PixelPaste`, and crops `<Picture 1>` cleanly to the unpadded `(100, 150)`
        // overlap without grey edge smear.
        let staged_4 = make_staged(&[
            ("hold", 1001, 1600),
            ("char_face", 1024, 1024),
            ("char_body", 1024, 1536),
            ("sophia", 1024, 1024),
        ]);
        let headlock_prompt = "<Picture 1> is <Subject 1>. The woman in <Picture 2> and <Picture 3> is <Subject 2>. <Picture 4> is <Subject 3>. Replace both women inside a dark stone dungeon and remove watermarks.";
        let hints_4 = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": {
                        "text": headlock_prompt,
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
        assert!(
            hints_4.features.get("edit_preserve").is_none(),
            "4-ref headlock edit must not enable edit_preserve"
        );
        assert!(!is_pure_outpaint(Some(headlock_frame), headlock_prompt, 4));
        assert!(!is_pure_outpaint(Some(pure_outpaint_frame), headlock_prompt, 4));

        let src_rgb = vec![42u8; 100 * 160 * 3];
        let mut refs_4 = vec![(100u32, 160u32, src_rgb.clone())];
        let applied_4 = apply_h3_edit_frame(
            Some(headlock_frame),
            &mut refs_4,
            256,
            256,
            H3_IMAGE_GRID,
            H3_IMAGE_OUTPAINT_FILL,
            false,
        )
        .unwrap();
        assert!(applied_4.outpaint_mask.is_none(), "4-ref edit must produce no outpaint_mask");
        assert!(applied_4.overlap_tok_rect.is_none(), "4-ref edit must produce no LatentEarly overlap_tok_rect");
        assert_eq!((refs_4[0].0, refs_4[0].1), (100, 150), "reference 0 stays cleanly cropped unpadded overlap");
        let place_4 = applied_4.unpadded_placement.expect("Workflow (2) must compute exact unpadded overlap placement");
        assert_eq!(place_4.src_crop_rect, (0, 0, 100, 150));
        assert_eq!(place_4.dst_rect, (32, 0, 160, 256));
        assert_eq!(place_4.tok_rect, (1, 0, 5, 8));
        assert_eq!(place_4.rope_offset_hw(), (0, 1));

        // Workflow (2) single-ref edit with non-empty prompt and default `preserve_interior: false`
        // also disables interior locking.
        let interior_prompt = "Replace the grey studio background in <Picture 1> with a dark stone dungeon and remove all Shutterstock watermarks.";
        assert!(!is_pure_outpaint(Some(headlock_frame), interior_prompt, 1));

        // Workflow (1) Pure Outpainting: explicit `preserve_interior: true` OR blank single-ref
        // prompt keeps `edit_preserve = true`, `EdgeSmear` padded canvas, and `LatentEarly`
        // `overlap_tok_rect` (`cl-1463` intact!).
        let staged_1 = make_staged(&[("hold", 1001, 1600)]);
        let pure_outpaint_prompt = "Extend <Picture 1> seamlessly beyond the right border, continuing the grey studio background naturally.";
        let hints_1 = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": {
                        "text": pure_outpaint_prompt,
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
        assert!(is_pure_outpaint(Some(pure_outpaint_frame), pure_outpaint_prompt, 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "", 1));

        let mut refs_1 = vec![(100u32, 160u32, src_rgb)];
        let applied_1 = apply_h3_edit_frame(
            Some(pure_outpaint_frame),
            &mut refs_1,
            256,
            256,
            H3_IMAGE_GRID,
            H3_IMAGE_OUTPAINT_FILL,
            true,
        )
        .unwrap();
        assert!(applied_1.outpaint_mask.is_some(), "pure single-image outpaint must keep outpaint_mask");
        assert!(applied_1.overlap_tok_rect.is_some(), "pure single-image outpaint must keep LatentEarly overlap_tok_rect");
        assert!(applied_1.unpadded_placement.is_none());
        assert_eq!((refs_1[0].0, refs_1[0].1), (256, 256));
    }

    #[test]
    fn h3_image_workflow2_unpadded_placement_aligns_rope_and_pure_crop_inherits_aspect() {
        let ratio = 16u32;
        let vae_grid = 32u32;
        let text_tags = vec![H3_IMAGE_TEXT_TAG; 4];

        // 1. Workflow (2) Edit + Canvas Expansion across all 5 outpaint geometries:
        //    ZERO padding, ZERO outpaint_mask, ZERO LatentEarly overlap_tok_rect, AND ref 0
        //    spatial `(h, w)` RoPE coordinates match its exact target sub-rectangle bit-for-bit!
        let cases = [
            ("symmetric", EditFrame::rect(-0.25, 0.0, 1.50, 1.0), 128u32, 128u32, 192u32, 128u32),
            ("right_only", EditFrame::rect(0.0, 0.0, 1.50, 1.0), 128, 128, 192, 128),
            ("left_only", EditFrame::rect(-0.50, 0.0, 1.50, 1.0), 128, 128, 192, 128),
            ("zoom_4side", EditFrame::rect(-0.25, -0.25, 1.50, 1.50), 128, 128, 192, 192),
            ("crop_plus_outpaint", EditFrame::rect(0.20, 0.0, 1.20, 1.0), 100, 100, 192, 160),
        ];
        for (name, ef, sw, sh, tw, th) in cases {
            let mut refs = vec![
                (sw, sh, vec![90u8; (sw * sh * 3) as usize]),
                (64, 64, vec![200u8; 64 * 64 * 3]),
            ];
            let applied = apply_h3_edit_frame(
                Some(ef),
                &mut refs,
                tw,
                th,
                vae_grid,
                OutpaintFill::EdgeSmear,
                false,
            )
            .unwrap();
            assert!(applied.outpaint_mask.is_none(), "{name}: Workflow (2) must have no mask");
            assert!(applied.overlap_tok_rect.is_none(), "{name}: Workflow (2) must have no latent lock");
            let place = applied.unpadded_placement.expect("unpadded placement");
            let resized = resize_unpadded_overlap_rgb8(&refs[0].2, refs[0].0, refs[0].1, &place).unwrap();
            let (dw, dh) = place.dst_dims();
            assert_eq!(resized.len(), (dw * dh * 3) as usize, "{name}");
            let (ref0_lh, ref0_lw) = (dh / ratio, dw / ratio);
            let (tgt_lh, tgt_lw) = (th / ratio, tw / ratio);
            let (ro, co) = place.rope_offset_hw();
            let ref_specs = vec![(ref0_lh, ref0_lw, Some((ro, co))), (4, 4, None)];
            let layout = build_h3_image_packed_layout_with_compressed_refs(
                &text_tags, &ref_specs, None, tgt_lh, tgt_lw,
            )
            .unwrap();
            let (tok_h, tok_w) = ((ref0_lh / 2) as usize, (ref0_lw / 2) as usize);
            let tgt_cols = (tgt_lw / 2) as usize;
            for r in 0..tok_h {
                for c in 0..tok_w {
                    let ref_pos = layout.position_ids[text_tags.len() + r * tok_w + c];
                    let tgt_pos = layout.position_ids
                        [layout.output_indices.start + (ro as usize + r) * tgt_cols + (co as usize + c)];
                    assert_eq!(
                        (ref_pos[1].to_bits(), ref_pos[2].to_bits()),
                        (tgt_pos[1].to_bits(), tgt_pos[2].to_bits()),
                        "{name}: ref0 patch ({r},{c}) RoPE must match target ({},{}) bit-for-bit",
                        ro as usize + r,
                        co as usize + c
                    );
                }
            }
        }

        // 2. Pure crop (`{x: 0.20, y: 0.05, w: 0.55, h: 0.65}`): inherits cropped aspect ratio when
        //    `aspect_ratio` is unset, honors explicit `aspect_ratio` with zero stretch, and never
        //    emits an outpaint mask or unpadded placement.
        let pure_crop = EditFrame::rect(0.20, 0.05, 0.55, 0.65);
        let req_auto = NormalizedMinimaxH3ImageRequest {
            prompt: "portrait crop".into(),
            width: 2048,
            height: 2048,
            explicit_dimensions: false,
            megapixels: 4.0,
            aspect_ratio: None,
            references: vec![],
            has_edit_target: true,
            edit_frame: Some(pure_crop),
            keep_size: false,
            seed: 42,
            num_images: 1,
            output_format: ImageFormat::Webp,
        };
        let (cw, ch) = resolve_minimax_h3_image_target_canvas(&req_auto, Some((1000, 1600)), vae_grid).unwrap();
        let expected_ar = pure_crop.output_aspect_ratio(1000, 1600);
        assert!(
            ((f64::from(cw) / f64::from(ch)) / expected_ar - 1.0).abs() < 0.03,
            "pure crop must inherit cropped aspect {expected_ar:.4}, got {cw}x{ch}"
        );
        let mut req_explicit = req_auto;
        req_explicit.aspect_ratio = Some("1:1".into());
        assert_eq!(
            resolve_minimax_h3_image_target_canvas(&req_explicit, Some((1000, 1600)), vae_grid).unwrap(),
            (2048, 2048)
        );
        let mut crop_refs = vec![(100u32, 160u32, vec![55u8; 100 * 160 * 3])];
        let applied_crop = apply_h3_edit_frame(
            Some(pure_crop), &mut crop_refs, 128, 128, vae_grid, OutpaintFill::EdgeSmear, false,
        )
        .unwrap();
        assert!(applied_crop.outpaint_mask.is_none());
        assert!(applied_crop.overlap_tok_rect.is_none());
        assert!(applied_crop.unpadded_placement.is_none());
        assert_eq!((crop_refs[0].0, crop_refs[0].1), (128, 128));
    }

    #[test]
    fn pure_outpaint_captures_source_for_paste_on_both_4mp_and_above_4mp() {
        // <= 4 MP pure outpaint (`can_latent_blend == true`, `paste_allowed == true`) MUST capture
        // `raw_edit_source` for `paste_original_rgba8` identically to > 4 MP (`can_latent_blend == false`)!
        assert!(should_capture_h3_outpaint_source(true, true, true));
        assert!(should_capture_h3_outpaint_source(true, true, false));
        // <= 4 MP enlarged > 1.25x (`paste_allowed == false`, `can_latent_blend == true`) still
        // captures `raw_edit_source` for colour-only matching (`outpaint_paste = false`).
        assert!(should_capture_h3_outpaint_source(true, false, true));
        assert!(!should_capture_h3_outpaint_source(true, false, false));
        // Workflow (2) edit + expand (`interior_preserve == false`) never captures paste source.
        assert!(!should_capture_h3_outpaint_source(false, true, true));
        assert!(!should_capture_h3_outpaint_source(false, true, false));
    }
}
