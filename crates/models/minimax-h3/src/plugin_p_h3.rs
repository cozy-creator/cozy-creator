//! Pure typed `#[entrypoint]` + `req.sample` + `TypedEntrypointPackage` implementation for
//! **P-H3-Image** (`_/p-h3-image`: `generate` + `upscale`) on ONE unified host & weight store
//! (ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO raw request JSON, ZERO `PathBuf` smuggling!).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::p_h3_image::{SPEC as PH3_IMAGE_SPEC, UpscaleInput};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{AspectRatio, ImageFormat, ModelInputs as _, PromptInput, StagedMedia};
use strassen::adapter::ModelWorkload;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen::{Error, QuantLane};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, OutpaintStrategy, outpaint_paste_allowed,
    resolve_inherited_canvas_aspect,
};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::geometry::validated_edit_frame;
use strassen_model::{
    BoundaryWirePolicy, ModelError, Result as ModelResult, TextEncodeRequest, TypedPrepareCtx,
    WeightSlots, detect_component_quant_lane, prefetch_checkpoint_needs, resolve_prepared_or,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    h3_trunk_need_set, load_base_adaln_tables_from_checkpoint, mount_h3_dit_on_store,
    mount_h3_vae_on_store,
};
use crate::p_h3_image::{
    PH3_IMAGE_AUDIO_DIM, PH3_IMAGE_DEFAULT_MEGAPIXELS, PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
    PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_GRID, PH3_IMAGE_MAX_PICTURES, PH3_IMAGE_NOISE_AUG,
    PH3_IMAGE_PICTURE_MAX_PIXELS, PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_STEPS,
    PH3_IMAGE_TEXT_LAYERS, PH3_IMAGE_UPSCALE_PROMPT, PH3_IMAGE_VISION_PIXELS,
    PH3_TEXT_CONNECTOR_SLOT, PH3ImageConfig, TextConnector, TextConnectorConfig,
    build_ph3_image_packed_layout, draw_ph3_image_rng, encode_ph3_picture_rgb8,
    looks_like_ph3_text_connector_component, pack_ph3_image_latents, ph3_image_sigmas_f32,
    ph3_image_timesteps, ph3_upscale_first_step, size_at_area, size_in_range,
};
use crate::plugin_image_shared::{
    H3ImageCheckpointKind, H3ImageDecodeSpec, H3ImageHintSpec, H3ImageSampleInput,
    H3ImageSampleMode, H3ImageSampleOutcome, H3ImageSampleParams, PreparedImageReference,
    ResolvedStagedImageRef, TE_SLOT, VAE_DECODER_SLOT, VAE_ENCODER_SLOT, apply_h3_edit_frame,
    build_edit_preserve_source, build_h3_image_hints, build_h3_image_mount_plan,
    decode_and_finish_h3_image, encode_qwen3_vl_prompt, invalid_op, open_staged_references,
    pack_h3_image_step_checkpoint, parse_megapixels_and_aspect, parse_prompt_references,
    push_text_tag_segments, resolve_adaln_source, resolve_image_attn_and_seed, sample_h3_image_dit,
    stage_prepared_image_refs, unpack_h3_image_step_checkpoint, unpatchify_h3_target_rows,
    validate_even_latent_grid,
};
use crate::ref2va::DeterministicNormalRng;
use crate::runner::{
    H3AdalnSource, H3PackedSegment, detect_outlier_key_blocks, forward_h3_token_refiner,
};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig};
use crate::video_vae::encoder::H3VaeEncoderConfig;
use crate::{H3_AUDIO_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Modulation};

const PH3_META_RESOURCE_KEY: &str = "p_h3_image:session_meta";
const PH3_IMAGE_I2I_NOISE_DOMAIN: &str = "p-h3-image.i2i-noise-stream/1:";

/// Empirically proven P-H3-Image outpaint strategy (`cl-1463`, 2026-12-23 GPU A/B):
/// `EdgeSmear` avoids the literal white/gray bars that `White` (`seam=43.5`) and `NeutralGray`
/// (`seam=7.5`) echo, while `PixelPaste`'s alignment guard preserves `G1`/`G2`/`G4`
/// (`SSIM=0.90–0.99`) and safely refuses to paste on 4-sided zoom-out drift (preventing the
/// double-head picture-in-picture artifact triggered by blind `LatentEarly` clamping).
pub const PH3_IMAGE_OUTPAINT_STRATEGY: OutpaintStrategy = OutpaintStrategy::PaddedCanvas {
    fill: OutpaintFill::EdgeSmear,
};
pub const PH3_IMAGE_OUTPAINT_BLEND: OutpaintBlendMode = OutpaintBlendMode::PixelPaste;

pub const TAP_PH3_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_PH3_LATENT_FINAL: &str = "latent.final";
pub const TAP_PH3_OUTPUT: &str = "image";

pub use cozy_model_catalog::models::p_h3_image::GenerateInput as PH3ImageGenerateInputs;

#[derive(Debug, Clone)]
struct ResolvedPH3ImageLayout {
    req: NormalizedPH3ImageRequest,
    references: Vec<ResolvedStagedImageRef>,
}

#[derive(Debug, Clone)]
pub struct NormalizedPH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub(crate) references: Vec<PreparedImageReference>,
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
    let (megapixels, aspect_ratio, (aw, ah)) = parse_megapixels_and_aspect(
        megapixels_opt, PH3_IMAGE_DEFAULT_MEGAPIXELS, canonical.min_megapixels,
        canonical.max_megapixels, "p-h3-image", aspect_ratio_opt,
    )?;
    let (width, height) = canonical.snap_canvas(aw, ah, megapixels).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let (raw_prompt, prompt_refs, prompt_edit) =
        parse_prompt_references(active_prompt, PH3_IMAGE_MAX_PICTURES, "p-h3-image")?;
    let prompt_text = if upscale && raw_prompt.trim().is_empty() {
        PH3_IMAGE_UPSCALE_PROMPT.trim().to_owned()
    } else {
        raw_prompt
    };
    let (references, found_edit) = match required_upscale_image {
        Some(media) => (vec![PreparedImageReference { media, is_edit: false }], false),
        None => (prompt_refs, prompt_edit),
    };
    Ok(NormalizedPH3ImageRequest {
        prompt: prompt_text,
        width,
        height,
        explicit_dimensions: false,
        megapixels,
        aspect_ratio,
        references,
        has_edit_target: !upscale && found_edit,
        edit_frame: validated_edit_frame(edit_frame_opt.map(|f| f.to_rect()))?,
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
            req.upscale || req.has_edit_target,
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

pub fn resolve_ph3_reference_vae_size(
    upscale: bool,
    ref_idx: usize,
    src_w: u32,
    src_h: u32,
    target_width: u32,
    target_height: u32,
    vae_grid: u32,
) -> strassen::Result<(u32, u32)> {
    if upscale && ref_idx == 0 {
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
    let find_tc = |ck: &Arc<Checkpoint>| {
        ck.header()
            .component("text_connector")
            .filter(|c| looks_like_ph3_text_connector_component(c))
            .or_else(|| ck.header().components().iter().find(|c| looks_like_ph3_text_connector_component(c)))
            .map(|c| c.name.clone())
    };
    let (conn_ck, conn_name) = if let Some(tck) = weights.checkpoint("text_connector") {
        (Arc::clone(tck), find_tc(tck).ok_or_else(|| Error::Config("invalid text_connector component".into()))?)
    } else if let Some(name) = find_tc(primary_ck) {
        (Arc::clone(primary_ck), name)
    } else {
        return Err(Error::Config("p-h3-image missing required `text_connector` component".into()));
    };
    let (vae_ck, vae_comp) = if let Some(vck) = weights.checkpoint("vae") {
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
        let staged = stage_prepared_image_refs("ph3_ref", &norm.references, false)?;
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
        let staged = stage_prepared_image_refs("ph3_ref", &norm.references, false)?;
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
        cond_rows,
        refined_text,
        outpaint_mask,
        raw_edit_source,
        sample_input,
    ) = if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let ckpt = unpack_h3_image_step_checkpoint(&resume_bytes, H3ImageCheckpointKind::PH3Image)?;
        if ckpt.meta.first_step != first_step
            || ckpt.meta.total_steps != steps_per_img
            || ckpt.meta.next_step > steps_per_img
        {
            return Err(invalid_op(
                "p_h3_image::resume_checkpoint",
                format!(
                    "checkpoint step {}/{} (first_step={}) incompatible with active steps {steps_per_img} (first_step={first_step})",
                    ckpt.meta.next_step, ckpt.meta.total_steps, ckpt.meta.first_step
                ),
            ));
        }
        if ckpt.meta.ref_grids.len() != layout.references.len() {
            return Err(invalid_op(
                "p_h3_image::resume_checkpoint",
                format!(
                    "checkpoint ref count {} != request ref count {}",
                    ckpt.meta.ref_grids.len(),
                    layout.references.len()
                ),
            ));
        }
        if ckpt.latent_blend.is_some() {
            return Err(invalid_op(
                "p_h3_image::resume_checkpoint",
                "unexpected latent_blend in p-h3-image checkpoint",
            ));
        }
        if !ckpt.meta.target_width.is_multiple_of(ratio)
            || !ckpt.meta.target_height.is_multiple_of(ratio)
        {
            return Err(AuthorError::InvalidShape {
                op: "p_h3_image::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint canvas {}x{} not divisible by VAE ratio {ratio}",
                    ckpt.meta.target_width, ckpt.meta.target_height
                ),
            });
        }
        let (lat_h, lat_w) = validate_even_latent_grid(
            ckpt.meta.target_width,
            ckpt.meta.target_height,
            ratio,
            "p_h3_image::resume_checkpoint",
        )?;
        if (lat_h, lat_w) != (ckpt.meta.target_lat_h, ckpt.meta.target_lat_w) {
            return Err(AuthorError::InvalidShape {
                op: "p_h3_image::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint latent grid {}x{} != derived {}x{}",
                    ckpt.meta.target_lat_h, ckpt.meta.target_lat_w, lat_h, lat_w
                ),
            });
        }
        if ckpt.meta.token_tags.len() != ckpt.meta.text_len {
            return Err(AuthorError::InvalidShape {
                op: "p_h3_image::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint token_tags len {} != text_len {}",
                    ckpt.meta.token_tags.len(),
                    ckpt.meta.text_len
                ),
            });
        }
        if ckpt.refined_text.shape() != [ckpt.meta.text_len, dit_cfg.hidden_size as usize] {
            return Err(AuthorError::InvalidShape {
                op: "p_h3_image::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint refined_text shape {:?} != [{}, {}]",
                    ckpt.refined_text.shape(),
                    ckpt.meta.text_len,
                    dit_cfg.hidden_size
                ),
            });
        }
        if let Some(ref mask) = ckpt.outpaint_mask
            && mask.len() != (ckpt.meta.target_width as usize).saturating_mul(ckpt.meta.target_height as usize)
        {
            return Err(AuthorError::InvalidShape {
                op: "p_h3_image::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint outpaint_mask len {} != canvas pixels {}",
                    mask.len(),
                    (ckpt.meta.target_width as usize).saturating_mul(ckpt.meta.target_height as usize)
                ),
            });
        }
        let refined_text = req.import(ckpt.refined_text).await?;
        (
            ckpt.meta.target_width,
            ckpt.meta.target_height,
            lat_h,
            lat_w,
            ckpt.meta.text_len,
            ckpt.meta.token_tags,
            ckpt.meta.ref_grids,
            ckpt.meta.cond_len,
            refined_text,
            ckpt.outpaint_mask,
            ckpt.edit_source,
            H3ImageSampleInput::Resumed {
                start_step: ckpt.meta.next_step,
                state: ckpt.state,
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
        let (outpaint_mask, _) = if norm.upscale {
            (None, None)
        } else {
            apply_h3_edit_frame(
                norm.edit_frame, &mut ref_decoded, target_width, target_height, vae_grid,
                PH3_IMAGE_OUTPAINT_STRATEGY.fill_or(OutpaintFill::EdgeSmear),
            )?
        };
        let paste_allowed = match (norm.edit_frame, picture1_dims) {
            (Some(frame), Some((w, h))) if !norm.upscale => {
                outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, target_width, target_height)
            }
            _ => false,
        };
        let raw_edit_source = build_edit_preserve_source(paste_allowed, &ref_decoded)?;
        req.check_cancelled()?;

        let (target_lat_h, target_lat_w) = validate_even_latent_grid(target_width, target_height, ratio, "p_h3_image")?;
        let mut ref_vae_resized = Vec::with_capacity(ref_decoded.len());
        for (idx, &(w, h, ref rgb)) in ref_decoded.iter().enumerate() {
            let (vw, vh) = resolve_ph3_reference_vae_size(
                norm.upscale, idx, w, h, target_width, target_height, vae_grid,
            )?;
            ref_vae_resized.push((vw, vh, cover_crop_if_needed(rgb, w, h, vw, vh)?));
        }

        // 2. Encode Qwen3-VL-4B [12, 18, 24, 30] + FinalNorm -> GPU FP32 `TextConnector` -> `token_refiner`.
        let mut media_items = Vec::with_capacity(ref_decoded.len());
        for &(w, h, ref rgb) in &ref_decoded {
            let (vw, vh) = if w >= PH3_IMAGE_GRID && h >= PH3_IMAGE_GRID {
                size_at_area(w, h, PH3_IMAGE_VISION_PIXELS).map_err(|e| invalid_op("size_at_area", e))?
            } else {
                (w, h)
            };
            media_items.push(Media::Image(req.register_image_rgb8(vw, vh, cover_crop_if_needed(rgb, w, h, vw, vh)?)?));
        }
        let formatted_prompt =
            format_ph3_preformatted_prompt(&norm.prompt, media_items.len(), norm.has_edit_target || norm.upscale);
        let (hidden, seq_len, text_tags) = encode_qwen3_vl_prompt(
            req, &formatted_prompt, &media_items, p_h3_image_taps(), meta.connector.config.input_dim(), "p_h3_image::encode_text",
        )
        .await?;
        let raw_host = req.readback(&hidden).await?;
        let raw_bf16 = if raw_host.dtype() == DType::Bf16 {
            raw_host.bytes().to_vec()
        } else {
            HostTensor::from_f32_as(&raw_host.to_f32()?, raw_host.shape().to_vec(), DType::Bf16)?.bytes().to_vec()
        };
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
        let (mut packed_video, cond_rows) = pack_ph3_image_latents(
            &ref_slices, &ref_noise_slices, &draws.target_noise, upscale_start, first_step, target_lat_h, target_lat_w,
        )
        .map_err(|e| invalid_op("pack_ph3_image_latents", e))?;
        let split_at = cond_rows * dit_cfg.video_patch_dim() as usize;
        let target_rows_f32 = packed_video.split_off(split_at);
        let cond_rows_f32 = (cond_rows > 0).then_some(packed_video);

        (
            target_width,
            target_height,
            target_lat_h,
            target_lat_w,
            seq_len,
            text_tags,
            ref_grids,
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
    let packed_layout = build_ph3_image_packed_layout(&text_tags, &ref_grids, target_lat_h, target_lat_w)
        .map_err(|e| invalid_op("build_ph3_image_packed_layout", e))?;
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

    // 5. Run coupled `(target_video, dummy_audio)` denoising strictly through `req.sample_resumable(...)`!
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
            mode: H3ImageSampleMode::CoupledAudio {
                audio_rows: PH3_IMAGE_DUMMY_AUDIO_ROWS,
                audio_dim: PH3_IMAGE_AUDIO_DIM,
            },
        },
    )
    .await?;
    let denoised_rows = match sample_outcome {
        H3ImageSampleOutcome::Completed(rows) => rows,
        H3ImageSampleOutcome::Paused {
            next_step,
            total_steps,
            state,
            refined_text,
            cond_rows: paused_cond_rows,
            latent_blend,
        } => {
            let bytes = pack_h3_image_step_checkpoint(
                H3ImageCheckpointKind::PH3Image,
                next_step,
                total_steps,
                first_step,
                target_width,
                target_height,
                target_lat_h,
                target_lat_w,
                seq_len,
                cond_rows,
                &text_tags,
                &ref_grids,
                &state,
                &refined_text,
                paused_cond_rows.as_ref(),
                latent_blend.as_ref(),
                outpaint_mask.as_deref(),
                raw_edit_source.as_ref(),
            )?;
            req.finish_paused(&bytes, next_step, total_steps)?;
            return Err(invalid_op(
                "p_h3_image::pause",
                "finish_paused unexpectedly returned Ok",
            ));
        }
    };

    let latent_5d = unpatchify_h3_target_rows(&denoised_rows, target_lat_h, target_lat_w)?;
    if req.tap_enabled() {
        let sample: Vec<f32> = denoised_rows.iter().copied().take(4096).collect();
        req.tap_host_f32(TAP_PH3_LATENT_FINAL, Some(steps_per_img), vec![denoised_rows.len()], &sample);
    }

    // 6. Post-denoise `H3ViTDecoder(PH3Image3d)` 256×256 tiled decode with headroom relief + typed OOM retry.
    let shape_5d = [1usize, dit_cfg.in_channels as usize, 1, target_lat_h as usize, target_lat_w as usize];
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
    let staged = stage_prepared_image_refs("ph3_ref", &req.references, ctx.is_staged)?;
    let planned_steps = req.planned_steps();
    let ref_count = req.references.len();
    let aspect_ratio = req.aspect_ratio.clone();
    let encoded_prompt = ph3_encoded_prompt(
        &req.prompt, (req.has_edit_target || req.upscale) && !req.references.is_empty(),
    );
    let spec = H3ImageHintSpec {
        prompt: encoded_prompt,
        width: req.width,
        height: req.height,
        steps: planned_steps,
        megapixels: req.megapixels,
        upscale: Some(req.upscale),
        denoise: Some(req.denoise),
        seed: req.seed,
        num_images: req.num_images,
        reference_count: ref_count,
        edit_preserve: !req.upscale && req.edit_frame.as_ref().is_some_and(EditFrame::has_outpaint),
        output_format: req.output_format,
        aspect_ratio: aspect_ratio.as_deref(),
    };
    let resolved = staged.resolved.clone();
    req.references.clear();
    Ok(build_h3_image_hints(ctx, ResolvedPH3ImageLayout { req, references: resolved }, staged, spec))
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

fn mount_ph3_slots(
    _engine: &Arc<strassen::Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let primary_ck = weights.require_checkpoint("transformer")?;
    let (conn_ck, conn_name, vae_ck, vae_comp_name) = resolve_p_h3_image_components_from_weights(weights)?;
    let dit_comp = primary_ck.component("transformer").map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut dit_cfg = MinimaxH3Config::from_component(dit_comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let dit_lane = detect_component_quant_lane(dit_comp);
    if let Some(needs) = h3_trunk_need_set(primary_ck, "transformer")? {
        prefetch_checkpoint_needs(primary_ck, &needs)?;
        dit_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
    }
    let adaln_tables = load_base_adaln_tables_from_checkpoint(primary_ck, "transformer", &dit_cfg)?;
    if dit_cfg.modulation == MinimaxH3Modulation::AdalnPruned && adaln_tables.is_none() {
        return Err(ModelError::Weights("p-h3-image AdaLN-pruned checkpoint missing baked AdaLN tables".into()));
    }
    let vae_comp = vae_ck.component(vae_comp_name).map_err(|e| ModelError::Weights(e.to_string()))?;
    let dec_cfg = H3ViTDecoderConfig::from_component(vae_comp, H3DecoderMode::PH3Image3d)
        .map_err(|e| ModelError::InvalidInput(format!("p-h3-image VAE config: {e}")))?;
    let conn_comp = conn_ck.component(&conn_name).map_err(|e| ModelError::Weights(e.to_string()))?;
    let _ = TextConnectorConfig::from_component(conn_comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    mount_h3_dit_on_store(store, "model", Arc::clone(primary_ck), "transformer")?;
    let connector = TextConnector::mount_on_store(store, PH3_TEXT_CONNECTOR_SLOT, conn_ck, &conn_name)
        .map_err(|e| ModelError::Weights(format!("p-h3-image TextConnector mount: {e}")))?;
    let vae_encoder_dtype = mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, Arc::clone(&vae_ck), vae_comp_name)
        .map_err(|e| ModelError::Weights(format!("mount p-h3 vae_encoder: {e}")))?;
    let vae_decoder_dtype = mount_h3_vae_on_store(store, VAE_DECODER_SLOT, vae_ck, vae_comp_name)
        .map_err(|e| ModelError::Weights(format!("mount p-h3 vae_decoder: {e}")))?;
    let outlier_key_blocks = detect_outlier_key_blocks(store, "model", dit_cfg.num_layers);

    resources.insert(
        PH3_META_RESOURCE_KEY.to_owned(),
        Arc::new(PH3ImageSessionMeta {
            dit_cfg,
            enc_cfg: H3VaeEncoderConfig::canonical(),
            dec_cfg,
            connector,
            dit_lane,
            static_adaln_source: adaln_tables.map(H3AdalnSource::Tables),
            outlier_key_blocks,
            vae_encoder_dtype,
            vae_decoder_dtype,
        }),
    );
    Ok(())
}

fn ph3_mount_plan(
    weights: &WeightSlots,
    _hints: &EntrypointPrepareHints,
) -> ModelResult<EntrypointMountPlan> {
    let warm_key = weights.checkpoint("transformer").map(|primary_ck| {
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
    });
    let layers: Vec<i32> = PH3_IMAGE_TEXT_LAYERS[..4].iter().map(|&l| l as i32).collect();
    Ok(build_h3_image_mount_plan(
        Arc::new(|engine, store, w, _slot_cfgs, resources| mount_ph3_slots(engine, store, w, resources)),
        vec![
            "model".into(),
            PH3_TEXT_CONNECTOR_SLOT.into(),
            VAE_ENCODER_SLOT.into(),
            VAE_DECODER_SLOT.into(),
            TE_SLOT.into(),
        ],
        warm_key,
        TextEncodeRequest::new("", 0)
            .with_qwen3vl_mode("preformatted")
            .with_layer_indices(layers)
            .with_hf_hidden_state_index(false)
            .with_include_final_norm(true)
            .with_concat_layers(true)
            .with_chat_template_tokens(false, true),
    ))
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
    TypedEntrypointPackage::new(&PH3_IMAGE_SPEC)
        .with_entrypoint(&GENERATE_REGISTRATION, prepare_ph3_generate)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_ph3_upscale)
        .with_workload(ModelWorkload::ImageDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| ep.trim().eq_ignore_ascii_case("image").then_some("generate"))
        .with_mount_plan(ph3_mount_plan)
}

#[cfg(test)]
mod ph3_tap_tests {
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
}
