//! Pure typed `#[entrypoint]` + `req.sample` + `TypedEntrypointPackage` implementation for
//! **P-H3-Image** (`_/p-h3-image`: `generate` + `upscale`) on ONE unified host & weight store
//! (ZERO raw request JSON, ZERO `PathBuf` smuggling!).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::p_h3_image::{SPEC as PH3_IMAGE_SPEC, UpscaleInput};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{AspectRatio, ImageFormat, ModelInputs as _, PromptInput, StagedMedia};
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen::{Error, QuantLane};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, is_blank_edit_prompt, is_pure_outpaint,
    outpaint_paste_allowed, resize_unpadded_overlap_rgb8, resolve_inherited_canvas_aspect,
};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::diffusion::{build_rgb8_spatial_guides, log_spatial_prune_stats};
use strassen_model::entrypoint_pkg::{
    EntrypointPrepareHints, TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::geometry::validated_edit_frame;
use strassen_model::{
    BoundaryWirePolicy, ModelError, ResolvedImageRef, Result as ModelResult, TextEncodeRequest,
    TypedPrepareCtx, WeightSlots, image_dit_package, readback_tensor_bf16_bytes,
    resolve_prepared_or, should_apply_in_place_edit_snapback, stage_image_references,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::mount_h3_vae_on_store;
use crate::image_h3::pack_h3_image_condition_and_target_latents_with_pruning;
use crate::p_h3_image::{
    PH3_IMAGE_AUDIO_DIM, PH3_IMAGE_DEFAULT_MEGAPIXELS, PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
    PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_GRID, PH3_IMAGE_MAX_PICTURES, PH3_IMAGE_NOISE_AUG,
    PH3_IMAGE_PICTURE_MAX_PIXELS, PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_STEPS,
    PH3_IMAGE_TEXT_LAYERS, PH3_IMAGE_UPSCALE_PROMPT, PH3_IMAGE_VISION_PIXELS,
    PH3_TEXT_CONNECTOR_SLOT, PH3ImageConfig, TextConnector, TextConnectorConfig,
    build_ph3_image_packed_layout_with_compressed_refs, draw_ph3_image_rng, encode_ph3_picture_rgb8,
    ph3_image_sigmas_f32, ph3_image_timesteps, ph3_upscale_first_step, ph3_upscale_noise_start,
    size_at_area, size_in_range,
};
use crate::plugin_image_shared::{
    H3AppliedEditFrame, H3ImageCheckpointKind, H3ImageDecodeSpec, H3ImageKvPolicy,
    H3ImageResumeExpect, H3ImageResumeMeta, H3ImageSampleInput, H3ImageSampleMode,
    H3ImageSampleOutcome, H3ImageSampleParams, VAE_DECODER_SLOT, VAE_ENCODER_SLOT,
    apply_h3_edit_frame, build_edit_preserve_source, build_h3_image_prepare_hints,
    decode_and_finish_h3_image, decode_h3_image_resume_checkpoint, encode_qwen3_vl_prompt,
    finish_h3_image_paused, h3_image_package_with_vae_slots, invalid_op, mount_h3_image_dit_trunk,
    open_staged_references, push_text_tag_segments, resolve_adaln_source,
    resolve_image_attn_and_seed, sample_h3_image_dit, unpatchify_h3_target_rows,
    validate_even_latent_grid,
};
use crate::ref2va::DeterministicNormalRng;
use crate::runner::{H3AdalnSource, H3PackedSegment, forward_h3_token_refiner};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig};
use crate::video_vae::encoder::H3VaeEncoderConfig;
use crate::{H3_AUDIO_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, MinimaxH3Config};

const PH3_META_RESOURCE_KEY: &str = "p_h3_image:session_meta";
const PH3_IMAGE_I2I_NOISE_DOMAIN: &str = "p-h3-image.i2i-noise-stream/1:";

pub const PH3_IMAGE_OUTPAINT_FILL: OutpaintFill = OutpaintFill::EdgeSmear;
pub const PH3_IMAGE_OUTPAINT_BLEND: OutpaintBlendMode = OutpaintBlendMode::PixelPaste;

pub const TAP_PH3_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_PH3_LATENT_FINAL: &str = "latent.final";
pub const TAP_PH3_OUTPUT: &str = "image";

pub use cozy_model_catalog::models::p_h3_image::GenerateInput as PH3ImageGenerateInputs;

#[derive(Debug, Clone)]
struct ResolvedPH3ImageLayout {
    req: NormalizedPH3ImageRequest,
    references: Vec<ResolvedImageRef>,
}

#[derive(Debug, Clone)]
pub struct NormalizedPH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub explicit_megapixels: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub(crate) references: Vec<StagedMedia>,
    pub has_edit_target: bool,
    pub edit_frame: Option<EditFrame>,
    pub upscale: bool,
    pub denoise: f64,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
}

impl NormalizedPH3ImageRequest {
    pub fn planned_steps(&self) -> usize {
        if self.upscale {
            ph3_upscale_first_step(self.denoise)
                .map(|first| PH3_IMAGE_STEPS.saturating_sub(first).max(1))
                .unwrap_or(PH3_IMAGE_STEPS)
        } else {
            PH3_IMAGE_STEPS
        }
    }

    pub fn reference_count(&self) -> usize {
        self.references.len()
    }
}

pub fn ph3_encoded_prompt(prompt: &str, edit: bool) -> String {
    let lead = prompt.trim_start();
    if edit && !lead.starts_with("Edit <Picture 1>.") && !lead.starts_with("subject_definitions:") {
        format!("Edit <Picture 1>. {prompt}")
    } else {
        prompt.to_owned()
    }
}

pub fn format_ph3_preformatted_prompt(prompt: &str, num_pictures: usize, edit: bool) -> String {
    let mut out = String::new();
    for idx in 1..=num_pictures {
        out.push_str(&format!("<Picture {idx}>: <__media__>"));
    }
    out.push_str(&ph3_encoded_prompt(prompt, edit && num_pictures > 0));
    if out.is_empty() {
        out.push(' ');
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_normalized_ph3(
    upscale: bool,
    active_prompt: PromptInput,
    required_upscale_image: Option<StagedMedia>,
    aspect_ratio_opt: Option<AspectRatio>,
    megapixels_opt: Option<f64>,
    denoise_opt: Option<f64>,
    seed_opt: Option<u64>,
    edit_frame_opt: Option<CatalogEditFrame>,
) -> ModelResult<NormalizedPH3ImageRequest> {
    let canonical = PH3ImageConfig::canonical();
    let denoise = match denoise_opt {
        None => PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
        Some(d) if d.is_finite() && d > 0.0 && d <= 1.0 => d,
        Some(d) => return Err(ModelError::InvalidInput(format!("`denoise` ({d}) must be in (0.0, 1.0]"))),
    };
    let explicit_megapixels = megapixels_opt.is_some();
    let megapixels = megapixels_opt.unwrap_or(PH3_IMAGE_DEFAULT_MEGAPIXELS);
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
    let (raw_prompt, prompt_refs, prompt_edit) =
        strassen_model::staged_media::take_edit_references(active_prompt, "p-h3-image", PH3_IMAGE_MAX_PICTURES)?;
    let prompt_text = if upscale && raw_prompt.trim().is_empty() {
        PH3_IMAGE_UPSCALE_PROMPT.trim().to_owned()
    } else {
        raw_prompt
    };
    let (references, found_edit) = match required_upscale_image {
        Some(media) => (vec![media], false),
        None => (prompt_refs, prompt_edit.is_some()),
    };
    Ok(NormalizedPH3ImageRequest {
        prompt: prompt_text,
        width,
        height,
        explicit_dimensions: false,
        explicit_megapixels,
        megapixels,
        aspect_ratio,
        references,
        has_edit_target: !upscale && found_edit,
        edit_frame: validated_edit_frame(edit_frame_opt.map(|f| {
            EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior)
        }))?,
        upscale,
        denoise,
        seed: seed_opt.unwrap_or(42),
        num_images: 1,
        output_format: ImageFormat::Webp,
    })
}

pub fn resolve_ph3_target_canvas(
    req: &NormalizedPH3ImageRequest,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    if vae_grid == PH3_IMAGE_GRID
        && let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            req.explicit_dimensions || req.aspect_ratio.is_some(),
            req.upscale || req.has_edit_target || first_ref_wh.is_some(),
            req.edit_frame,
            first_ref_wh,
        )
    {
        return PH3ImageConfig::canonical()
            .snap_canvas(f64::from(fw), f64::from(fh), req.megapixels)
            .map_err(|e| Error::Config(e.to_string()));
    }
    Ok((req.width, req.height))
}

/// Protect `<Picture 1>` from spatial token pruning on every P-H3-Image edit (whether via
/// `<edit:...>` or plain `<ref>`), matching `p-h3-image/model.py` where Picture 1 is always
/// the edited picture whenever pictures are non-empty.
#[inline]
pub const fn ph3_protect_first_ref(num_pictures: usize) -> bool {
    num_pictures > 0
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_ph3_reference_vae_size(
    upscale: bool,
    explicit_canvas_asked: bool,
    has_non_identity_edit_frame: bool,
    ref_idx: usize,
    src_w: u32,
    src_h: u32,
    target_width: u32,
    target_height: u32,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    // Match `p-h3-image/__init__.py:72-77`: Picture 1 is encoded at the target canvas resolution
    // on upscales, and on edits whenever neither `aspect_ratio` nor `megapixels` (nor explicit
    // dimensions) was asked for, while preserving non-identity `edit_frame` crop/outpaint geometry.
    if ref_idx == 0 && (upscale || (!explicit_canvas_asked && !has_non_identity_edit_frame)) {
        return Ok((target_width, target_height));
    }
    if vae_grid == PH3_IMAGE_GRID {
        size_in_range(src_w, src_h, PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_PICTURE_MAX_PIXELS)
            .map_err(|e| Error::Config(e.to_string()))
    } else {
        Ok(((src_w / vae_grid).max(1) * vae_grid, (src_h / vae_grid).max(1) * vae_grid))
    }
}

pub fn ph3_vae_decode_headroom_bytes(width: u32, height: u32) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let pixels = u64::from(width) * u64::from(height);
    let (mp1, mp2, mp8) = (MIB, 2 * MIB, 8 * MIB);
    if pixels <= mp1 {
        1024 * MIB
    } else if pixels <= mp2 {
        1024 * MIB + (512 * MIB) * (pixels - mp1) / (mp2 - mp1)
    } else if pixels < mp8 {
        1536 * MIB + (2560 * MIB) * (pixels - mp2) / (mp8 - mp2)
    } else {
        4096 * MIB
    }
}

pub fn resolve_p_h3_image_components_from_weights(
    weights: &WeightSlots,
) -> strassen::Result<(Arc<Checkpoint>, String, Arc<Checkpoint>, &'static str)> {
    let primary_ck = weights
        .checkpoint("transformer")
        .ok_or_else(|| Error::Weights("p-h3-image missing primary `transformer` checkpoint".into()))?;
    if !primary_ck.header().is_v2() {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    let find_tc = |ck: &Arc<Checkpoint>| -> strassen::Result<Option<String>> {
        if !ck.header().is_v2() {
            return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
        }
        Ok(ck
            .header()
            .components()
            .iter()
            .find(|c| {
                ck.header().component_arch(&c.name)
                    == Some(tensorfs::format::COZY_ARCH_P_H3_TEXT_CONNECTOR)
            })
            .map(|c| c.name.clone()))
    };
    let (conn_ck, conn_name) = if let Some(tck) = weights.checkpoint("text_connector") {
        (Arc::clone(tck), find_tc(tck)?.ok_or_else(|| Error::Config("invalid text_connector component".into()))?)
    } else if let Some(name) = find_tc(primary_ck)? {
        (Arc::clone(primary_ck), name)
    } else {
        return Err(Error::Config("p-h3-image missing required `text_connector` component".into()));
    };
    let (vae_ck, vae_comp) = if let Some(vck) = weights.checkpoint("vae") {
        if !vck.header().is_v2() {
            return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
        }
        (Arc::clone(vck), if vck.header().component("vae").is_some() { "vae" } else { "video_vae" })
    } else if primary_ck.header().component("vae").is_some() {
        (Arc::clone(primary_ck), "vae")
    } else if primary_ck.header().component("video_vae").is_some() {
        (Arc::clone(primary_ck), "video_vae")
    } else {
        return Err(Error::Config("p-h3-image missing required `vae`/`video_vae` component".into()));
    };
    Ok((conn_ck, conn_name, vae_ck, vae_comp))
}

struct PH3ImageSessionMeta {
    dit_cfg: MinimaxH3Config,
    enc_cfg: H3VaeEncoderConfig,
    dec_cfg: H3ViTDecoderConfig,
    connector: TextConnector,
    dit_lane: QuantLane,
    static_adaln_source: Option<H3AdalnSource>,
    outlier_key_blocks: Vec<bool>,
    block_norm_weights: Option<Vec<(Vec<f32>, Vec<f32>)>>,
    vae_encoder_dtype: DType,
    vae_decoder_dtype: DType,
}

fn cover_crop_if_needed(rgb: &[u8], w: u32, h: u32, vw: u32, vh: u32) -> AuthorResult<Vec<u8>> {
    if vw == w && vh == h {
        return Ok(rgb.to_vec());
    }
    resize_cover_crop_rgb8(rgb, w as usize, h as usize, vw as usize, vh as usize, RoundingMode::HalfAwayFromZero)
        .map_err(|e| invalid_op("resize_cover_crop_rgb8", e))
}

// ============================================================================
// Pure `#[entrypoint]`s (`_/p-h3-image::generate`, `_/p-h3-image::upscale`)
// ============================================================================

#[entrypoint(package = "_/p-h3-image")]
async fn generate(req: &mut Request<'_>, input: PH3ImageGenerateInputs) -> AuthorResult<Image> {
    let layout = resolve_prepared_or(req, "p_h3_image::generate", || {
        let f = input.into_fields();
        let mut norm = build_normalized_ph3(
            false, f.prompt, None, f.aspect_ratio, f.megapixels, None, f.seed, f.edit_frame,
        )?;
        let staged = stage_image_references("ph3_ref", &norm.references, norm.has_edit_target, false)?;
        norm.references.clear();
        Ok(ResolvedPH3ImageLayout { req: norm, references: staged.resolved })
    })?;
    run_ph3_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/p-h3-image")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> AuthorResult<Image> {
    let layout = resolve_prepared_or(req, "p_h3_image::upscale", || {
        let f = input.into_fields();
        let mut norm = build_normalized_ph3(
            true, PromptInput::default(), Some(f.image), None, Some(f.megapixels), Some(f.denoise), f.seed, None,
        )?;
        let staged = stage_image_references("ph3_ref", &norm.references, false, false)?;
        norm.references.clear();
        Ok(ResolvedPH3ImageLayout { req: norm, references: staged.resolved })
    })?;
    run_ph3_entrypoint(req, &layout).await
}

async fn run_ph3_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &ResolvedPH3ImageLayout,
) -> AuthorResult<Image> {
    let norm = &layout.req;
    if norm.upscale && layout.references.is_empty() {
        return Err(invalid_op("p_h3_image::upscale", "p-h3-image `upscale` requires Picture 1"));
    }
    let meta = req
        .host_resource::<PH3ImageSessionMeta>(PH3_META_RESOURCE_KEY)
        .ok_or_else(|| invalid_op("p_h3_image", "missing mounted PH3ImageSessionMeta"))?;
    let dit_cfg = &meta.dit_cfg;
    if meta.connector.config.out_channels != dit_cfg.text_dim as usize {
        return Err(AuthorError::InvalidShape {
            op: "p_h3_image".into(),
            detail: "TextConnector out_channels != H3 DiT text_dim".into(),
        });
    }
    let ratio = meta.dec_cfg.patch_size_s as u32;
    let vae_grid = ratio * 2;
    let first_step = if norm.upscale {
        ph3_upscale_first_step(norm.denoise).map_err(|e| invalid_op("ph3_upscale_first_step", e))?
    } else {
        0
    };
    let all_timesteps = ph3_image_timesteps();
    let steps_per_img = (PH3_IMAGE_STEPS - first_step).max(1);
    let (attn_policy, effective_seed) = resolve_image_attn_and_seed(
        req, meta.dit_lane, norm.seed, PH3_IMAGE_I2I_NOISE_DOMAIN, &layout.references,
    )?;
    let interior_preserve =
        !norm.upscale && is_pure_outpaint(norm.edit_frame, &norm.prompt, layout.references.len());
    let profile = req.inference_profile();
    let prune_cfg = SpatialRefPruneConfig::for_profile(profile);
    let white_margin_cfg = WhiteMarginPruneConfig::for_profile(profile);
    let kv_policy = H3ImageKvPolicy::for_profile(profile, steps_per_img);

    // Resume fast path (`cr-497`): skip Qwen3-VL-4B text encoding, TextConnector, token_refiner,
    // and H3VaeEncoder reference encoding completely when `Invoke.resume_checkpoint` is present!
    let (
        target_width,
        target_height,
        target_lat_h,
        target_lat_w,
        seq_len,
        text_tags,
        ref_grids,
        ref_compressed_coords,
        primary_ref_rope_offset,
        cond_rows,
        refined_text,
        outpaint_mask,
        raw_edit_source,
        sample_input,
    ) = if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let canonical_ph3 = PH3ImageConfig::canonical();
        let can_inherit_canvas = vae_grid == PH3_IMAGE_GRID
            && !layout.references.is_empty()
            && !(norm.explicit_dimensions || norm.aspect_ratio.is_some());
        let (ckpt, lat_h, lat_w) = decode_h3_image_resume_checkpoint(
            &resume_bytes,
            H3ImageCheckpointKind::PH3Image,
            &H3ImageResumeExpect {
                op: "p_h3_image::resume_checkpoint",
                expected_first_step: first_step,
                expected_total_steps: steps_per_img,
                expected_ref_count: layout.references.len(),
                max_pictures: PH3_IMAGE_MAX_PICTURES,
                ratio,
                vae_grid,
                norm_width: norm.width,
                norm_height: norm.height,
                can_inherit_canvas,
                min_side: canonical_ph3.min_side,
                max_side: canonical_ph3.max_side,
                max_megapixels: canonical_ph3.max_megapixels,
                hidden_size: dit_cfg.hidden_size as usize,
                patch_dim: dit_cfg.video_patch_dim() as usize,
                max_token_tag: H3_AUDIO_TAG,
                mode: H3ImageSampleMode::CoupledAudio {
                    audio_rows: PH3_IMAGE_DUMMY_AUDIO_ROWS,
                    audio_dim: PH3_IMAGE_AUDIO_DIM,
                },
                allow_latent_blend: false,
                allow_outpaint_artifacts: interior_preserve,
            },
        )?;
        let refined_text = req.import(ckpt.refined_text).await?;
        (
            ckpt.meta.target_width,
            ckpt.meta.target_height,
            lat_h,
            lat_w,
            ckpt.meta.text_len,
            ckpt.meta.token_tags,
            ckpt.meta.ref_grids,
            ckpt.meta.ref_compressed_coords,
            ckpt.meta.primary_ref_rope_offset,
            ckpt.meta.cond_len,
            refined_text,
            ckpt.outpaint_mask,
            ckpt.edit_source,
            H3ImageSampleInput::Resumed {
                start_step: ckpt.next_step,
                state: ckpt.state,
                audio_state: ckpt.audio_state,
                cond_rows: ckpt.cond_rows,
                latent_blend: None,
            },
        )
    } else {
        // 1. Open staged reference pictures & resolve canvas / edit_frame.
        let mut ref_decoded = open_staged_references(req, &layout.references).await?;
        let (target_width, target_height) =
            resolve_ph3_target_canvas(norm, ref_decoded.first().map(|&(w, h, _)| (w, h)), vae_grid)?;
        let picture1_dims = ref_decoded.first().map(|&(w, h, _)| (w, h));
        let H3AppliedEditFrame {
            outpaint_mask,
            overlap_tok_rect: _,
            unpadded_placement,
        } = if norm.upscale {
            H3AppliedEditFrame::default()
        } else {
            apply_h3_edit_frame(
                norm.edit_frame, &mut ref_decoded, target_width, target_height, vae_grid,
                PH3_IMAGE_OUTPAINT_FILL,
                interior_preserve,
            )?
        };
        let primary_ref_rope_offset = unpadded_placement.map(|p| p.rope_offset_hw());
        let paste_allowed = interior_preserve
            && match (norm.edit_frame, picture1_dims) {
                (Some(frame), Some((w, h))) if !norm.upscale => {
                    outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, target_width, target_height)
                }
                _ => false,
            };
        let raw_edit_source = build_edit_preserve_source(paste_allowed, &ref_decoded)?;
        req.check_cancelled()?;

        let (target_lat_h, target_lat_w) = validate_even_latent_grid(target_width, target_height, ratio, "p_h3_image")?;
        let explicit_canvas_asked =
            norm.explicit_dimensions || norm.aspect_ratio.is_some() || norm.explicit_megapixels;
        let has_non_identity_edit_frame = norm.edit_frame.is_some_and(|f| !f.is_identity());
        let mut ref_vae_resized = Vec::with_capacity(ref_decoded.len());
        for (idx, &(w, h, ref rgb)) in ref_decoded.iter().enumerate() {
            let (vw, vh, resized) = if idx == 0 && let Some(place) = unpadded_placement {
                let (dw, dh) = place.dst_dims();
                let resized = resize_unpadded_overlap_rgb8(rgb, w, h, &place)
                    .map_err(|e| invalid_op("resize_unpadded_overlap_rgb8", e))?;
                (dw, dh, resized)
            } else {
                let (vw, vh) = resolve_ph3_reference_vae_size(
                    norm.upscale,
                    explicit_canvas_asked,
                    has_non_identity_edit_frame,
                    idx,
                    w,
                    h,
                    target_width,
                    target_height,
                    vae_grid,
                )?;
                (vw, vh, cover_crop_if_needed(rgb, w, h, vw, vh)?)
            };
            ref_vae_resized.push((vw, vh, resized));
        }

        // 2. Encode Qwen3-VL-4B [12, 18, 24, 30] + FinalNorm -> GPU FP32 `TextConnector` -> `token_refiner`.
        let mut media_items = Vec::with_capacity(ref_decoded.len());
        for &(w, h, ref rgb) in &ref_decoded {
            let (vw, vh) = if w >= PH3_IMAGE_GRID && h >= PH3_IMAGE_GRID {
                size_at_area(w, h, PH3_IMAGE_VISION_PIXELS).map_err(|e| invalid_op("size_at_area", e))?
            } else {
                (w, h)
            };
            let resized = cover_crop_if_needed(rgb, w, h, vw, vh)?;
            media_items.push(Media::Image(req.stage_host_image(HostImage::from_rgb8(vw, vh, resized)?)?));
        }
        let formatted_prompt =
            format_ph3_preformatted_prompt(&norm.prompt, media_items.len(), !media_items.is_empty());
        let (hidden, seq_len, text_tags) = encode_qwen3_vl_prompt(
            req, &formatted_prompt, &media_items, p_h3_image_taps(), meta.connector.config.input_dim(), "p_h3_image::encode_text",
        )
        .await?;
        let raw_bf16 = readback_tensor_bf16_bytes(req, &hidden).await?;
        let projected_f32 = meta
            .connector
            .forward_concat_bf16(req, PH3_TEXT_CONNECTOR_SLOT, &raw_bf16, seq_len)
            .await
            .map_err(|e| e.into_author_error("text_connector"))?;
        if req.tap_enabled() {
            req.tap_host_f32(TAP_PH3_TEXT_HIDDEN, None, vec![seq_len, dit_cfg.text_dim as usize], &projected_f32);
        }
        let text_in = req
            .import(HostTensor::from_f32_as(&projected_f32, vec![seq_len, dit_cfg.text_dim as usize], DType::Bf16)?)
            .await?;
        let refined_text = req.compute(&text_in, |ops, x| forward_h3_token_refiner(ops, dit_cfg, x)).await?;

        // 3. Encode reference / upscale picture(s) via `H3VaeEncoder`.
        let (mut ref_latents_owned, mut ref_grids) = (Vec::with_capacity(ref_vae_resized.len()), Vec::with_capacity(ref_vae_resized.len()));
        if !ref_vae_resized.is_empty() {
            req.stage("encoding reference images");
            for (vw, vh, rgb) in &ref_vae_resized {
                let (vals, sh) = encode_ph3_picture_rgb8(
                    req, VAE_ENCODER_SLOT, &meta.enc_cfg, rgb, *vw as usize, *vh as usize, meta.vae_encoder_dtype, true,
                )
                .await
                .map_err(|e| e.into_author_error("ph3_ref_encode"))?;
                ref_grids.push((sh[3] as u32, sh[4] as u32));
                ref_latents_owned.push((sh[3] as u32, sh[4] as u32, vals));
            }
        }

        let upscale_start = (norm.upscale && first_step > 0).then(|| ref_latents_owned[0].2.as_slice());
        req.check_cancelled()?;
        let mut rng = DeterministicNormalRng::new(effective_seed);
        let draws = draw_ph3_image_rng(&mut rng, &ref_grids, target_lat_h, target_lat_w)
            .map_err(|e| invalid_op("draw_ph3_image_rng", e))?;
        let ref_slices: Vec<_> = ref_latents_owned.iter().map(|(h, w, v)| (*h, *w, v.as_slice())).collect();
        let ref_noise_slices: Vec<_> = draws.reference_noise.iter().map(|(h, w, v)| (*h, *w, v.as_slice())).collect();
        let upscale_init = match upscale_start {
            Some(start) => Some(
                ph3_upscale_noise_start(start, &draws.target_noise, first_step)
                    .map_err(|e| invalid_op("ph3_upscale_noise_start", e))?,
            ),
            None => None,
        };
        let target_init = upscale_init.as_deref().unwrap_or(&draws.target_noise);
        let need_rgb_guides = prune_cfg.is_some() || white_margin_cfg.is_some();
        let ref_rgb_guides = build_rgb8_spatial_guides(
            need_rgb_guides, &ref_vae_resized, &ref_grids, 2, None, "p_h3_image::rgb_guide",
        )?;
        let packed_latents = pack_h3_image_condition_and_target_latents_with_pruning(
            &ref_slices,
            &ref_noise_slices,
            target_init,
            target_lat_h,
            target_lat_w,
            PH3_IMAGE_NOISE_AUG,
            prune_cfg.as_ref(),
            white_margin_cfg.as_ref(),
            need_rgb_guides.then_some(ref_rgb_guides.as_slice()),
            ph3_protect_first_ref(ref_slices.len()),
        )
        .map_err(|e| invalid_op("pack_h3_image_condition_and_target_latents_with_pruning", e))?;
        for log in &packed_latents.white_margin_pruned {
            tracing::info!(
                ref_idx = log.ref_idx,
                kept = log.kept_tokens,
                total = log.total_tokens,
                dropped = log.dropped_tokens,
                dropped_pct = format_args!("{:.1}", log.dropped_pct()),
                "white-margin prune: ref #{} kept {}/{} tokens ({:.1}% dropped)",
                log.ref_idx,
                log.kept_tokens,
                log.total_tokens,
                log.dropped_pct()
            );
        }
        log_spatial_prune_stats(
            "p-h3-image", prune_cfg.is_some(), &packed_latents.spatial_stats, !ref_rgb_guides.is_empty(),
        );
        let (cond_rows_f32, target_rows_f32, cond_rows, ref_compressed_coords) = (
            packed_latents.cond_rows,
            packed_latents.target_rows,
            packed_latents.cond_row_count,
            packed_latents.ref_compressed_coords,
        );

        (
            target_width,
            target_height,
            target_lat_h,
            target_lat_w,
            seq_len,
            text_tags,
            ref_grids,
            ref_compressed_coords,
            primary_ref_rope_offset,
            cond_rows,
            refined_text,
            outpaint_mask,
            raw_edit_source,
            H3ImageSampleInput::Fresh {
                cond_rows_f32,
                target_rows_f32,
                dummy_audio_f32: Some(draws.dummy_audio_noise),
                latent_outpaint: None,
            },
        )
    };

    // 4. Resolve hoisted AdaLN tables + rebuild deterministic packed layout & segments.
    let (mut req_t, mut req_pairs) = (Vec::new(), Vec::new());
    for &t in &all_timesteps {
        let ref_t = t.max(PH3_IMAGE_NOISE_AUG);
        req_t.extend([t, ref_t]);
        req_pairs.extend([(t, H3_VIDEO_TAG), (t, H3_TEXT_TAG), (t, H3_AUDIO_TAG), (ref_t, H3_VIDEO_TAG)]);
    }
    let adaln_source = resolve_adaln_source(req, dit_cfg, meta.static_adaln_source.as_ref(), &req_t, &req_pairs).await?;
    let ref_specs: Vec<(u32, u32, Option<(u32, u32)>)> = ref_grids
        .iter()
        .enumerate()
        .map(|(idx, &(h, w))| (h, w, if idx == 0 { primary_ref_rope_offset } else { None }))
        .collect();
    let packed_layout = build_ph3_image_packed_layout_with_compressed_refs(
        &text_tags,
        &ref_specs,
        ref_compressed_coords.as_deref(),
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| invalid_op("build_ph3_image_packed_layout_with_compressed_refs", e))?;
    if packed_layout.condition_rows != cond_rows {
        return Err(AuthorError::InvalidShape {
            op: "p_h3_image::resume_checkpoint".into(),
            detail: format!(
                "checkpoint cond_len {cond_rows} != packed layout condition_rows {}",
                packed_layout.condition_rows
            ),
        });
    }

    let mut segments = Vec::new();
    push_text_tag_segments(&mut segments, &packed_layout.token_tags, seq_len, H3_AUDIO_TAG)?;
    if cond_rows > 0 {
        segments.push(H3PackedSegment { start: seq_len, len: cond_rows, t_slot: 2, tag: H3_VIDEO_TAG });
    }
    segments.push(H3PackedSegment {
        start: seq_len + cond_rows,
        len: PH3_IMAGE_DUMMY_AUDIO_ROWS,
        t_slot: 1,
        tag: H3_AUDIO_TAG,
    });
    segments.push(H3PackedSegment {
        start: seq_len + cond_rows + PH3_IMAGE_DUMMY_AUDIO_ROWS,
        len: packed_layout.target_rows,
        t_slot: 0,
        tag: H3_VIDEO_TAG,
    });

    // 5. Run coupled `(target_video, dummy_audio)` denoising strictly through `req.sample_streams_resumable(...)`!
    let active_ts = &all_timesteps[first_step..PH3_IMAGE_STEPS];
    let step_slot_timesteps: Vec<Vec<f32>> = active_ts.iter().map(|&t| vec![t, t, t.max(PH3_IMAGE_NOISE_AUG)]).collect();
    let step_norm_timesteps: Vec<Vec<f32>> = active_ts.iter().map(|&t| vec![t, t]).collect();
    let sigs = ph3_image_sigmas_f32();
    let sample_outcome = sample_h3_image_dit(
        req,
        &refined_text,
        sample_input,
        &H3ImageSampleParams {
            dit_cfg,
            adaln_source: &adaln_source,
            segments: &segments,
            step_slot_timesteps: &step_slot_timesteps,
            step_norm_timesteps: &step_norm_timesteps,
            sigmas: &sigs[first_step..],
            pdd_heads: None,
            position_ids: &packed_layout.position_ids,
            text_len: seq_len,
            cond_len: cond_rows,
            target_len: packed_layout.target_rows,
            total_tokens: packed_layout.total_tokens,
            attn_policy: &attn_policy,
            outlier_key_blocks: &meta.outlier_key_blocks,
            block_norm_weights: meta.block_norm_weights.as_deref(),
            mode: H3ImageSampleMode::CoupledAudio {
                audio_rows: PH3_IMAGE_DUMMY_AUDIO_ROWS,
                audio_dim: PH3_IMAGE_AUDIO_DIM,
            },
            kv_policy,
        },
    )
    .await?;
    let denoised_rows = match sample_outcome {
        H3ImageSampleOutcome::Completed(rows) => rows,
        H3ImageSampleOutcome::Paused(paused) => match finish_h3_image_paused(
            req,
            H3ImageCheckpointKind::PH3Image,
            paused,
            H3ImageResumeMeta {
                first_step,
                target_width,
                target_height,
                target_lat_h,
                target_lat_w,
                text_len: seq_len,
                cond_len: cond_rows,
                token_tags: text_tags,
                ref_grids,
                ref_compressed_coords,
                primary_ref_rope_offset,
            },
            outpaint_mask.as_deref(),
            raw_edit_source.as_ref(),
        )? {},
    };

    let latent_5d = unpatchify_h3_target_rows(&denoised_rows, target_lat_h, target_lat_w)?;
    if req.tap_enabled() {
        let sample: Vec<f32> = denoised_rows.iter().copied().take(4096).collect();
        req.tap_host_f32(TAP_PH3_LATENT_FINAL, Some(steps_per_img), vec![denoised_rows.len()], &sample);
    }

    // 6. Post-denoise `H3ViTDecoder(PH3Image3d)` 256×256 tiled decode with headroom relief + typed OOM retry.
    let shape_5d = [1usize, dit_cfg.in_channels as usize, 1, target_lat_h as usize, target_lat_w as usize];
    let in_place_snapback = should_apply_in_place_edit_snapback(
        norm.has_edit_target,
        norm.upscale,
        interior_preserve,
        norm.edit_frame,
        !layout.references.is_empty(),
    )
    .then(|| {
        (
            layout.references[0].artifact_id.as_str(),
            norm.edit_frame,
            "p-h3-image",
        )
    });
    decode_and_finish_h3_image(
        req,
        &latent_5d,
        raw_edit_source.as_ref(),
        outpaint_mask.as_deref(),
        &H3ImageDecodeSpec {
            dec_cfg: &meta.dec_cfg,
            vae_decoder_dtype: meta.vae_decoder_dtype,
            latent_shape: shape_5d.as_slice(),
            relieve_bytes: ph3_vae_decode_headroom_bytes(target_width, target_height),
            pre_relieve_if_tight: true,
            decode_op_name: "ph3_vae_decode",
            output_tap_name: TAP_PH3_OUTPUT,
            output_format: norm.output_format,
            in_place_snapback,
        },
    )
    .await
}

// ============================================================================
// Declarative `TypedEntrypointPackage` (`p_h3_image_package()`)
// ============================================================================

fn finalize_ph3_hints(
    mut req: NormalizedPH3ImageRequest,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let (planned_steps, is_upscale) = (req.planned_steps(), req.upscale);
    let refs = std::mem::take(&mut req.references);
    let encoded_prompt = ph3_encoded_prompt(&req.prompt, !refs.is_empty());
    if !is_upscale && is_pure_outpaint(req.edit_frame, &req.prompt, refs.len()) {
        // It repeats what fills the added sides, and with the source alone it enlarges the picture, as nothing holds the inside (cr-635).
        return Err(ModelError::InvalidInput(
            "P-H3-Image can't extend a picture and leave its interior as it is yet. FLUX.3 Klein and Qwen-Image 2 can.".into(),
        ));
    }
    let edit_preserve = !is_upscale
        && refs.is_empty()
        && req.edit_frame.is_some_and(|ef| ef.has_outpaint() && (ef.preserve_interior || is_blank_edit_prompt(&req.prompt)));
    let mut hints = build_h3_image_prepare_hints(
        ctx, encoded_prompt, req.width, req.height, planned_steps, req.seed, req.megapixels,
        req.aspect_ratio.clone(), is_upscale.then_some(req.denoise), edit_preserve, "ph3_ref",
        &refs, req.has_edit_target, |references| ResolvedPH3ImageLayout { req, references },
    )?;
    if !is_upscale {
        hints.set_feature("upscale", false);
    }
    Ok(hints)
}

fn prepare_ph3_generate(
    input: &PH3ImageGenerateInputs,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    finalize_ph3_hints(
        build_normalized_ph3(
            false, input.prompt.clone(), None, input.aspect_ratio.clone(),
            input.megapixels, None, input.seed, input.edit_frame.clone(),
        )?,
        ctx,
    )
}

fn prepare_ph3_upscale(
    input: &UpscaleInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    finalize_ph3_hints(
        build_normalized_ph3(
            true, PromptInput::default(), Some(input.image.clone()), None,
            Some(input.megapixels), Some(input.denoise), input.seed, None,
        )?,
        ctx,
    )
}

fn mount_ph3_vae_and_meta(
    _engine: &Arc<strassen::Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let primary_ck = weights.require_checkpoint("transformer")?;
    let (conn_ck, conn_name, vae_ck, vae_comp_name) = resolve_p_h3_image_components_from_weights(weights)?;
    let dit_comp = primary_ck.component("transformer").map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut dit_cfg = MinimaxH3Config::from_config(dit_comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let vae_comp = vae_ck.component(vae_comp_name).map_err(|e| ModelError::Weights(e.to_string()))?;
    let dec_cfg = H3ViTDecoderConfig::from_config(vae_comp, H3DecoderMode::PH3Image3d)
        .map_err(|e| ModelError::InvalidInput(format!("p-h3-image VAE config: {e}")))?;
    let conn_comp = conn_ck.component(&conn_name).map_err(|e| ModelError::Weights(e.to_string()))?;
    let _ = TextConnectorConfig::from_config(conn_comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    let (dit_lane, static_adaln_source, outlier_key_blocks, block_norm_weights) =
        mount_h3_image_dit_trunk(store, primary_ck, &mut dit_cfg, None)?;
    let connector = TextConnector::mount_on_store(store, PH3_TEXT_CONNECTOR_SLOT, conn_ck, &conn_name)
        .map_err(|e| ModelError::Weights(format!("p-h3-image TextConnector mount: {e}")))?;
    let vae_encoder_dtype = mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, Arc::clone(&vae_ck), vae_comp_name, false)
        .map_err(|e| ModelError::Weights(format!("mount p-h3 vae_encoder: {e}")))?;
    let vae_decoder_dtype = mount_h3_vae_on_store(store, VAE_DECODER_SLOT, vae_ck, vae_comp_name, false)
        .map_err(|e| ModelError::Weights(format!("mount p-h3 vae_decoder: {e}")))?;

    resources.insert(
        PH3_META_RESOURCE_KEY.to_owned(),
        Arc::new(PH3ImageSessionMeta {
            dit_cfg,
            enc_cfg: H3VaeEncoderConfig::canonical(),
            dec_cfg,
            connector,
            dit_lane,
            static_adaln_source,
            outlier_key_blocks,
            block_norm_weights,
            vae_encoder_dtype,
            vae_decoder_dtype,
        }),
    );
    Ok(())
}

fn ph3_image_text_encode_template() -> TextEncodeRequest {
    let layers: Vec<i32> = PH3_IMAGE_TEXT_LAYERS[..4].iter().map(|&l| l as i32).collect();
    TextEncodeRequest::new("", 0)
        .with_layer_indices(layers)
        .with_hf_hidden_state_index(false)
        .with_include_final_norm(true)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
}

fn ph3_image_warm_key(weights: &WeightSlots) -> Option<WarmSessionKeySpec> {
    weights.checkpoint("transformer").map(|primary_ck| {
        match resolve_p_h3_image_components_from_weights(weights) {
            Ok((conn_ck, conn_name, vae_ck, vae_comp_name)) => WarmSessionKeySpec::new()
                .with_primary_sha(primary_ck.id().sha256.clone())
                .with_vae_tag(vae_ck.id().sha256.clone())
                .with_flag("vae_comp", vae_comp_name)
                .with_flag("text_connector", conn_ck.id().sha256.clone())
                .with_flag("text_connector_comp", conn_name),
            Err(_) => WarmSessionKeySpec::new()
                .with_primary_sha(primary_ck.id().sha256.clone())
                .with_flag("vae_comp", "missing"),
        }
    })
}

/// Canonical P-H3-Image Qwen3-VL-4B mixed tap selection: intermediate `l_out` layers
/// `[12, 18, 24, 30]` PLUS post-`FinalNorm`, concatenated in exact order.
pub fn p_h3_image_taps() -> Taps {
    Taps::new(
        vec![
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[0] as u32),
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[1] as u32),
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[2] as u32),
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[3] as u32),
            Tap::FinalNorm,
        ],
        LayerPack::Concat,
    )
}

/// Declarative pure typed `#[entrypoint]` package for **P-H3-Image** (`_/p-h3-image`).
pub fn p_h3_image_package() -> TypedEntrypointPackage {
    h3_image_package_with_vae_slots(
        image_dit_package(
            &PH3_IMAGE_SPEC,
            BoundaryWirePolicy::strict(),
            Arc::new(|engine, store, w, _slot_cfgs, resources| {
                mount_ph3_vae_and_meta(engine, store, w, resources)
            }),
            MinimaxH3Config::from_config,
            None,
            None,
            false,
        )
        .with_entrypoint(&GENERATE_REGISTRATION, prepare_ph3_generate)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_ph3_upscale),
        ph3_image_text_encode_template(),
        &[PH3_TEXT_CONNECTOR_SLOT, VAE_ENCODER_SLOT, VAE_DECODER_SLOT],
        ph3_image_warm_key,
    )
}

#[cfg(test)]
mod ph3_tap_tests {
    use serde_json::json;
    use strassen_model::PrepareMeta;

    use super::*;

    #[test]
    fn p_h3_image_taps_match_mixed_block_and_final_norm_order() {
        let ph3 = p_h3_image_taps();
        assert_eq!(ph3.pack, LayerPack::Concat);
        assert_eq!(
            ph3.ordered,
            vec![
                Tap::BlockOut(12),
                Tap::BlockOut(18),
                Tap::BlockOut(24),
                Tap::BlockOut(30),
                Tap::FinalNorm,
            ]
        );
    }

    #[test]
    fn p_h3_workflow2_unpadded_placement_aligns_rope_and_pure_crop_inherits_aspect() {
        let ratio = 16u32;
        let vae_grid = PH3_IMAGE_GRID;
        let text_tags = vec![H3_TEXT_TAG; 4];

        // 1. Workflow (2) Edit + Canvas Expansion across symmetric, 4-sided zoom-out, and
        //    combined crop + outpaint: ref 0 RoPE aligns 1:1 with target sub-rectangle and
        //    audio/ref2 positions stay intact with ZERO padding or interior lock.
        for (name, ef, sw, sh, tw, th) in [
            ("symmetric", EditFrame::rect(-0.25, 0.0, 1.50, 1.0), 128u32, 128u32, 192u32, 128u32),
            ("zoom_4side", EditFrame::rect(-0.25, -0.10, 1.50, 1.20), 128, 128, 192, 160),
            ("crop_plus_outpaint", EditFrame::rect(0.20, 0.0, 1.20, 1.0), 100, 100, 192, 160),
        ] {
            let mut refs = vec![
                (sw, sh, vec![75u8; (sw * sh * 3) as usize]),
                (64, 64, vec![180u8; 64 * 64 * 3]),
            ];
            let applied = apply_h3_edit_frame(
                Some(ef), &mut refs, tw, th, vae_grid, OutpaintFill::EdgeSmear, false,
            )
            .unwrap();
            assert!(applied.outpaint_mask.is_none(), "{name}");
            assert!(applied.overlap_tok_rect.is_none(), "{name}");
            let place = applied.unpadded_placement.expect("unpadded placement");
            let (dw, dh) = place.dst_dims();
            let resized = resize_unpadded_overlap_rgb8(&refs[0].2, refs[0].0, refs[0].1, &place).unwrap();
            assert_eq!(resized.len(), (dw * dh * 3) as usize, "{name}");

            let (ref0_lh, ref0_lw) = (dh / ratio, dw / ratio);
            let (tgt_lh, tgt_lw) = (th / ratio, tw / ratio);
            let (ro, co) = place.rope_offset_hw();
            let ref_specs = vec![(ref0_lh, ref0_lw, Some((ro, co))), (4, 4, None)];
            let layout = build_ph3_image_packed_layout_with_compressed_refs(
                &text_tags, &ref_specs, None, tgt_lh, tgt_lw,
            )
            .unwrap();
            let (tok_h, tok_w) = ((ref0_lh / 2) as usize, (ref0_lw / 2) as usize);
            let tgt_cols = (tgt_lw / 2) as usize;
            for r in 0..tok_h {
                for c in 0..tok_w {
                    let ref_pos = layout.position_ids[layout.condition_indices.start + r * tok_w + c];
                    let tgt_pos = layout.position_ids
                        [layout.target_video_indices.start + (ro as usize + r) * tgt_cols + (co as usize + c)];
                    assert_eq!(
                        (ref_pos[1].to_bits(), ref_pos[2].to_bits()),
                        (tgt_pos[1].to_bits(), tgt_pos[2].to_bits()),
                        "{name}: P-H3 ref0 patch ({r},{c}) RoPE must match target bit-for-bit"
                    );
                }
            }
        }

        // 2. Pure crop inherits cropped aspect ratio when `aspect_ratio` is unset and honors
        //    explicit `aspect_ratio` when provided.
        let pure_crop = EditFrame::rect(0.20, 0.05, 0.55, 0.65);
        let req_auto = NormalizedPH3ImageRequest {
            prompt: "close-up crop".into(),
            width: 2048,
            height: 2048,
            explicit_dimensions: false,
            explicit_megapixels: false,
            megapixels: 4.0,
            aspect_ratio: None,
            references: vec![],
            has_edit_target: true,
            edit_frame: Some(pure_crop),
            upscale: false,
            denoise: 0.85,
            seed: 42,
            num_images: 1,
            output_format: ImageFormat::Webp,
        };
        let (cw, ch) = resolve_ph3_target_canvas(&req_auto, Some((1000, 1600)), vae_grid).unwrap();
        let expected_ar = pure_crop.output_aspect_ratio(1000, 1600);
        assert!(
            ((f64::from(cw) / f64::from(ch)) / expected_ar - 1.0).abs() < 0.03,
            "P-H3 pure crop must inherit cropped aspect {expected_ar:.4}, got {cw}x{ch}"
        );
    }

    #[test]
    fn ph3_plain_ref_prepends_edit_picture_1_and_inherits_canvas_and_vae_resolution() {
        let pkg = p_h3_image_package();
        let meta = PrepareMeta::default();

        // Item 4: Plain `<ref>` mention (NOT `<edit:ref>`) must prepend "Edit <Picture 1>. ".
        let hints = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": {
                        "text": "Change the hat on <Picture 1> to crimson wool",
                        "references": [{ "key": "Picture 1", "type": "image", "file": "sha256:aaaa" }]
                    }
                }),
                &meta,
                None,
            )
            .expect("prepare plain ref generate");
        assert_eq!(
            hints.output_meta.prompt,
            "Edit <Picture 1>. Change the hat on <Picture 1> to crimson wool"
        );
        assert_eq!(
            format_ph3_preformatted_prompt("Change the hat on <Picture 1>", 1, true),
            "<Picture 1>: <__media__>Edit <Picture 1>. Change the hat on <Picture 1>"
        );
        assert_eq!(
            format_ph3_preformatted_prompt("Edit <Picture 1>. Already prefixed", 1, true),
            "<Picture 1>: <__media__>Edit <Picture 1>. Already prefixed"
        );
        assert_eq!(
            format_ph3_preformatted_prompt("subject_definitions:\n<Picture 1> ...", 1, true),
            "<Picture 1>: <__media__>subject_definitions:\n<Picture 1> ..."
        );
        // T2I (0 pictures) must NOT prepend "Edit <Picture 1>. ".
        let t2i_hints = pkg
            .prepare_invocation("generate", json!({ "prompt": "a glass teapot on slate" }), &meta, None)
            .expect("prepare t2i");
        assert_eq!(t2i_hints.output_meta.prompt, "a glass teapot on slate");

        // Item 6: Picture 1 edit VAE resolution matches target canvas when neither aspect_ratio
        // nor megapixels was explicitly asked for, and respects explicit asks / edit_frame.
        let layout = hints.prepared_state::<ResolvedPH3ImageLayout>().unwrap();
        assert!(!layout.req.explicit_megapixels);
        assert!(layout.req.aspect_ratio.is_none());
        let (tw, th) = resolve_ph3_target_canvas(&layout.req, Some((1024, 1024)), PH3_IMAGE_GRID).unwrap();
        assert_eq!((tw, th), (2048, 2048));
        // 1 MP Picture 1 -> resized to 4 MP target canvas (2048x2048) when neither AR nor MP specified.
        assert_eq!(
            resolve_ph3_reference_vae_size(false, false, false, 0, 1024, 1024, tw, th, PH3_IMAGE_GRID).unwrap(),
            (2048, 2048)
        );
        // Portrait 1 MP plain `<ref>` inherits portrait target aspect -> Picture 1 matches target with no crop!
        let (pw, ph) = resolve_ph3_target_canvas(&layout.req, Some((768, 1344)), PH3_IMAGE_GRID).unwrap();
        assert!(ph > pw, "portrait Picture 1 must inherit portrait canvas: {pw}x{ph}");
        assert_eq!(
            resolve_ph3_reference_vae_size(false, false, false, 0, 768, 1344, pw, ph, PH3_IMAGE_GRID).unwrap(),
            (pw, ph)
        );
        // Explicit `aspect_ratio` or `megapixels` keeps Picture 1 in native 1..8 MP range.
        assert_eq!(
            resolve_ph3_reference_vae_size(false, true, false, 0, 1024, 1024, 2560, 1440, PH3_IMAGE_GRID).unwrap(),
            (1024, 1024)
        );
        // Non-identity `edit_frame` preserves overlap/crop geometry via `size_in_range` rather than cover-cropping.
        assert_eq!(
            resolve_ph3_reference_vae_size(false, false, true, 0, 1024, 1536, 2048, 2048, PH3_IMAGE_GRID).unwrap(),
            (1024, 1536)
        );
        // Picture 2 (`ref_idx = 1`) always uses `size_in_range` (never resized to target canvas).
        assert_eq!(
            resolve_ph3_reference_vae_size(false, false, false, 1, 1024, 1024, 2048, 2048, PH3_IMAGE_GRID).unwrap(),
            (1024, 1024)
        );
    }

    #[test]
    fn ph3_protects_picture_1_from_spatial_pruning_on_multi_ref_plain_ref_edits() {
        use strassen::adapter::InferenceProfile;

        assert!(!ph3_protect_first_ref(0));
        assert!(ph3_protect_first_ref(1));
        assert!(ph3_protect_first_ref(2));

        // 2-picture plain `<ref>` edit with uniform flat latents & aggressive pruning:
        // Picture 1 (index 0) MUST remain 100% uncompressed while Picture 2 (index 1) compresses.
        let (rh, rw) = (16u32, 16u32); // 8x8 = 64 patch tokens per picture
        let lat_len = 24 * (rh as usize) * (rw as usize);
        let flat_ref = vec![0.25f32; lat_len];
        let noise = vec![0.01f32; lat_len];
        let target = vec![0.1f32; lat_len];
        let refs = vec![(rh, rw, flat_ref.as_slice()), (rh, rw, flat_ref.as_slice())];
        let noises = vec![(rh, rw, noise.as_slice()), (rh, rw, noise.as_slice())];
        let prune_cfg = SpatialRefPruneConfig::for_profile(InferenceProfile::Aggressive)
            .expect("aggressive profile enables spatial ref pruning");
        let packed = pack_h3_image_condition_and_target_latents_with_pruning(
            &refs,
            &noises,
            &target,
            rh,
            rw,
            PH3_IMAGE_NOISE_AUG,
            Some(&prune_cfg),
            None,
            None,
            ph3_protect_first_ref(refs.len()),
        )
        .expect("pack with protected Picture 1");
        let coords = packed
            .ref_compressed_coords
            .expect("Picture 2 should be compressed under aggressive pruning");
        assert_eq!(coords.len(), 2);
        assert!(
            coords[0].is_none(),
            "Picture 1 must remain completely uncompressed (got {:?})",
            coords[0].as_ref().map(Vec::len)
        );
        let pic2_coords = coords[1]
            .as_ref()
            .expect("Picture 2 should be spatially compressed");
        assert!(
            pic2_coords.len() < 64,
            "Picture 2 should be spatially compressed (got {} tokens)",
            pic2_coords.len()
        );
        assert_eq!(
            packed.cond_row_count,
            64 + pic2_coords.len(),
            "condition rows must keep all 64 Picture 1 tokens plus compressed Picture 2 tokens"
        );
    }
}
