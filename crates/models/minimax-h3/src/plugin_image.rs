//! Pure typed `#[entrypoint]` + `req.advance` + `TypedEntrypointPackage` implementation for
//! **MiniMax-H3-Image** (`_/minimax-h3-image`) on ONE unified host & weight store
//! (ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO raw request JSON, ZERO `PathBuf` smuggling!).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3_image::SPEC as MINIMAX_H3_IMAGE_SPEC;
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{ImageFormat, ModelInputs as _, PromptInput, StagedMedia};
use strassen::adapter::{AttentionPolicy, ModelWorkload};
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen::{DenoiseGeometry, Error, QuantLane};
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8_masked,
};
use strassen_media::image::composite_rgba8_over_white;
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, SlotMountKind,
    StagedMediaRegistration, TypedEntrypointPackage, WarmSessionKeySpec,
};
use strassen_model::{
    BoundReferenceRecord, BoundaryWirePolicy, ModelError, Result as ModelResult,
    TextEncodeRefMedia, TextEncodeRequest, TypedPrepareCtx, WeightSlots,
    reference_conditioned_seed,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    dominant_quant_lane_of_component, estimate_reference_tokens, h3_trunk_need_set,
    load_side_file_adaln_tables, mount_h3_dit_on_store, mount_h3_vae_on_store,
    prefetch_checkpoint_needs, resolve_h3_image_attention_policy_for_lane,
};
use crate::image_h3::{
    H3_IMAGE_DEFAULT_MEGAPIXELS, H3_IMAGE_GRID, H3_IMAGE_MAX_PICTURES, H3_IMAGE_NOISE_AUG,
    H3_IMAGE_STEPS, H3_IMAGE_TAG, H3_IMAGE_TEXT_TAG, H3_IMAGE_VAE_SHORT_EDGES,
    H3_IMAGE_VISION_SHORT_EDGES, MinimaxH3ImageConfig, bound_short_edge,
    build_h3_image_packed_layout, draw_h3_image_rng, encode_h3_image_reference_rgb8,
    forward_h3_image_dit_step, h3_image_sigmas_f32, h3_image_text_tag_runs, h3_image_timesteps,
    pack_h3_image_latents, reference_latent_grid, unpatchify_h3_image_rows,
};
use crate::ref2va::DeterministicNormalRng;
use crate::runner::{
    H3AdalnSource, H3DitBlockSpec, H3PackedSegment, PrecomputedAdalnTables,
    detect_outlier_key_blocks, forward_h3_token_refiner,
};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig, decode_h3_vit_image_rgb8};
use crate::{MinimaxH3Modulation, build_h3_rope_tables};

const H3_IMAGE_QWEN3_VL_LAYER_OUT: i32 = 49;
const H3_IMAGE_QWEN3_VL_MAX_LAYER: usize = 50;
const VAE_ENCODER_SLOT: &str = "vae_encoder";
const VAE_DECODER_SLOT: &str = "vae_decoder";
const TE_SLOT: &str = "text_encoder";
const H3_IMAGE_META_RESOURCE_KEY: &str = "minimax_h3_image:session_meta";
const MINIMAX_H3_IMAGE_I2I_NOISE_DOMAIN: &str = "minimax-h3-image.i2i-noise-stream/1:";

pub const MINIMAX_H3_IMAGE_PARALLEL_DEGREES: &[usize] =
    cozy_model_catalog::models::minimax_h3_image::SPEC.parallel_degrees;

pub const TAP_H3_IMAGE_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_H3_IMAGE_LATENT_FINAL: &str = "latent.final";
pub const TAP_H3_IMAGE_OUTPUT: &str = "image";

pub use cozy_model_catalog::models::minimax_h3_image::GenerateInput as MinimaxH3ImageInputs;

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

#[derive(Debug, Clone)]
struct ResolvedH3ImageLayout {
    prompt: String,
    width: u32,
    height: u32,
    explicit_dimensions: bool,
    megapixels: f64,
    aspect_ratio: Option<String>,
    references: Vec<ResolvedStagedImageRef>,
    has_edit_target: bool,
    edit_frame: Option<EditFrame>,
    seed: u64,
    output_format: ImageFormat,
}

impl ResolvedH3ImageLayout {
    fn from_normalized(
        req: &NormalizedMinimaxH3ImageRequest,
        references: Vec<ResolvedStagedImageRef>,
    ) -> Self {
        Self {
            prompt: req.prompt.clone(),
            width: req.width,
            height: req.height,
            explicit_dimensions: req.explicit_dimensions,
            megapixels: req.megapixels,
            aspect_ratio: req.aspect_ratio.clone(),
            references,
            has_edit_target: req.has_edit_target,
            edit_frame: req.edit_frame,
            seed: req.seed,
            output_format: req.output_format,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NormalizedMinimaxH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub(crate) references: Vec<PreparedImageReference>,
    pub has_edit_target: bool,
    pub edit_frame: Option<EditFrame>,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
}

impl NormalizedMinimaxH3ImageRequest {
    pub fn reference_count(&self) -> usize {
        self.references.len()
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
        .map(|(index, r)| PreparedImageReference {
            media: r.media,
            is_edit: edit && index == 0,
        })
        .collect();
    Ok((prompt.text, pictures, edit))
}

pub(crate) struct StagedImageRefs {
    pub(crate) resolved: Vec<ResolvedStagedImageRef>,
    pub(crate) staged_media: Vec<StagedMediaRegistration>,
    pub(crate) staged_digests: BTreeMap<String, String>,
    pub(crate) bound: Vec<BoundReferenceRecord>,
}

pub(crate) fn stage_prepared_image_refs(
    prefix: &str,
    references: &[PreparedImageReference],
    is_staged: bool,
) -> ModelResult<StagedImageRefs> {
    let mut resolved = Vec::with_capacity(references.len());
    let mut staged_media = Vec::new();
    let mut staged_digests = BTreeMap::new();
    let mut bound = Vec::new();
    for (idx, r) in references.iter().enumerate() {
        let artifact_id = format!("{prefix}_{idx}");
        let mut digest = String::new();
        if is_staged {
            let (reg, dig) =
                StagedMediaRegistration::from_staged_image(artifact_id.clone(), &r.media)?;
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
        resolved.push(ResolvedStagedImageRef {
            artifact_id,
            digest,
            is_edit: r.is_edit,
        });
    }
    Ok(StagedImageRefs {
        resolved,
        staged_media,
        staged_digests,
        bound,
    })
}

pub(crate) async fn open_staged_references(
    req: &mut Request<'_>,
    references: &[ResolvedStagedImageRef],
) -> AuthorResult<Vec<(u32, u32, Vec<u8>)>> {
    let mut images = Vec::with_capacity(references.len());
    for r in references {
        let handle = req.staged_image(&r.artifact_id)?;
        let host_img = req.open_image(&handle).await?;
        let rgba = host_img.to_rgba8()?;
        let rgb = composite_rgba8_over_white(&rgba);
        images.push((host_img.width(), host_img.height(), rgb));
    }
    Ok(images)
}

pub(crate) fn convert_edit_frame(raw: Option<CatalogEditFrame>) -> ModelResult<Option<EditFrame>> {
    let Some(f) = raw else {
        return Ok(None);
    };
    let frame = EditFrame {
        x: f.x,
        y: f.y,
        w: f.w,
        h: f.h,
    };
    frame.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(frame))
}

fn build_normalized_h3_image(
    prompt: PromptInput,
    aspect_ratio_opt: Option<cozy_plugin_spec::AspectRatio>,
    megapixels_opt: Option<f64>,
    seed_opt: Option<u64>,
    edit_frame_opt: Option<CatalogEditFrame>,
) -> ModelResult<NormalizedMinimaxH3ImageRequest> {
    let canonical = MinimaxH3ImageConfig::canonical();
    let megapixels = match megapixels_opt {
        None => H3_IMAGE_DEFAULT_MEGAPIXELS,
        Some(mp) => {
            if !mp.is_finite() || mp < canonical.min_megapixels || mp > canonical.max_megapixels {
                return Err(ModelError::InvalidInput(format!(
                    "minimax-h3-image `megapixels` ({mp}) must be in [{}..={}]",
                    canonical.min_megapixels, canonical.max_megapixels
                )));
            }
            mp
        }
    };
    let aspect_ratio = aspect_ratio_opt
        .map(|ar| ar.as_str().trim().to_owned())
        .filter(|s| !s.is_empty());
    let (aw, ah) = match aspect_ratio.as_deref() {
        Some(ar) => strassen_media::aspect::parse_aspect_pair(ar)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
        None => (1.0, 1.0),
    };
    let (width, height) = canonical
        .snap_canvas(aw, ah, megapixels)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let (prompt_text, references, has_edit_target) =
        parse_prompt_references(prompt, H3_IMAGE_MAX_PICTURES, "minimax-h3-image")?;
    let edit_frame = convert_edit_frame(edit_frame_opt)?;

    Ok(NormalizedMinimaxH3ImageRequest {
        prompt: prompt_text,
        width,
        height,
        explicit_dimensions: false,
        megapixels,
        aspect_ratio,
        references,
        has_edit_target,
        edit_frame,
        seed: seed_opt.unwrap_or(42),
        num_images: 1,
        output_format: ImageFormat::Webp,
    })
}

fn normalize_inputs(inputs: MinimaxH3ImageInputs) -> ModelResult<NormalizedMinimaxH3ImageRequest> {
    let cozy_model_catalog::models::minimax_h3_image::GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
    } = inputs.into_fields();
    build_normalized_h3_image(prompt, aspect_ratio, megapixels, seed, edit_frame)
}

fn normalize_inputs_ref(
    inputs: &MinimaxH3ImageInputs,
) -> ModelResult<NormalizedMinimaxH3ImageRequest> {
    build_normalized_h3_image(
        inputs.prompt.clone(),
        inputs.aspect_ratio.clone(),
        inputs.megapixels,
        inputs.seed,
        inputs.edit_frame.clone(),
    )
}

pub fn minimax_h3_image_text_encode_request(
    prompt: &str,
    references: Vec<TextEncodeRefMedia>,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mode = if references.is_empty() {
        "t2va"
    } else {
        "minimax_h3_image"
    };
    let mut text = prompt.to_owned();
    if text.is_empty() && references.is_empty() {
        text.push(' ');
    }
    let mut req = TextEncodeRequest::new(text, 0)
        .with_layer_indices(vec![H3_IMAGE_QWEN3_VL_LAYER_OUT])
        .with_max_layer(H3_IMAGE_QWEN3_VL_MAX_LAYER)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode(mode)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Format preformatted Qwen3-VL prompt string matching `StrassenNativeTeService`'s
/// `"minimax_h3_image"` presentation byte-for-byte.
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

pub type EditFrameResult = (Option<(u32, u32)>, Option<Vec<u8>>);

pub fn apply_explicit_h3_image_edit_frame(
    req: &NormalizedMinimaxH3ImageRequest,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    vae_grid: u32,
) -> strassen::Result<EditFrameResult> {
    let Some(frame) = req.edit_frame else {
        return Ok((None, None));
    };
    let (tw, th) = resolve_minimax_h3_image_target_canvas(
        req,
        ref_decoded.first().map(|(w, h, _)| (*w, *h)),
        vae_grid,
    )?;
    let mut outpaint_mask = None;
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, tw, th))
    {
        let prepared =
            prepare_edit_frame(rgb0, *w0, *h0, &frame, tw, th).map_err(Error::Config)?;
        outpaint_mask = prepared.mask_gray;
        *w0 = prepared.width;
        *h0 = prepared.height;
        *rgb0 = prepared.rgb;
    }
    Ok((Some((tw, th)), outpaint_mask))
}

pub fn estimate_h3_image_vae_decode_bytes(
    dec_cfg: &H3ViTDecoderConfig,
    target_width: u32,
    target_height: u32,
) -> u64 {
    let ratio = (dec_cfg.patch_size_s as u64).max(1);
    let max_side = u64::from(target_width.max(target_height).max(1));
    let tile_px = (dec_cfg.tile_size.max(dec_cfg.patch_size_s.max(1)) as u64).min(max_side);
    let tile_lat = tile_px.div_ceil(ratio).max(1);
    let tokens_per_tile = tile_lat * tile_lat + dec_cfg.num_register_tokens as u64;
    let hidden = (dec_cfg.num_attention_heads as u64) * (dec_cfg.attention_head_dim as u64);
    let ffn = hidden * (dec_cfg.ffn_mult.max(1) as u64);
    let vit_act =
        (dec_cfg.tile_batch_size.max(1) as u64) * tokens_per_tile * (hidden * 6 + ffn * 2) * 2;
    let output_bytes = u64::from(target_width)
        * u64::from(target_height)
        * (dec_cfg.out_channels.max(3) as u64)
        * 8;
    vit_act
        .saturating_add(output_bytes)
        .saturating_add(64 * 1024 * 1024)
        .saturating_mul(2)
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
    let find_comp = |cks: &[&Arc<Checkpoint>], names: &[&str]| -> Option<(Arc<Checkpoint>, String)> {
        for &ck in cks {
            for &name in names {
                if ck.header().component(name).is_some() {
                    return Some((Arc::clone(ck), name.to_owned()));
                }
            }
        }
        None
    };
    let mut enc_cks: Vec<&Arc<Checkpoint>> = vec![primary_checkpoint];
    if let Some(enc) = vae_encoder_checkpoint {
        enc_cks.push(enc);
    }
    if let Some(vae) = vae_checkpoint {
        enc_cks.push(vae);
    }
    let encoder = find_comp(&enc_cks, &["vae_encoder", "vae", "video_vae"]);

    let mut dec_cks: Vec<&Arc<Checkpoint>> = vec![primary_checkpoint];
    if let Some(vae) = vae_checkpoint {
        dec_cks.push(vae);
    }
    let (decoder_checkpoint, decoder_component) =
        find_comp(&dec_cks, &["vae_decoder", "vae"]).ok_or_else(|| {
            Error::Config(
                "minimax-h3-image is missing required 2D `vae_decoder`/`vae` component (3D `video_vae` is incompatible with H3DecoderMode::Image2d)"
                    .into(),
            )
        })?;
    Ok(ResolvedH3ImageVae {
        encoder,
        decoder_checkpoint,
        decoder_component,
    })
}

/// Immutable per-session metadata populated once by `mount_h3_image_slots` on ONE unified
/// `CheckpointWeightStore` (0 bytes GPU VRAM at mount).
struct H3ImageSessionMeta {
    config: MinimaxH3ImageConfig,
    dit_lane: QuantLane,
    static_adaln_source: Option<H3AdalnSource>,
    outlier_key_blocks: Vec<bool>,
    pdd_heads: Vec<(HostTensor, HostTensor)>,
    vae_decoder_dtype: DType,
    vae_encoder_dtype: Option<DType>,
}

// ============================================================================
// Pure `#[entrypoint]` (`_/minimax-h3-image::generate`)
// ============================================================================

#[entrypoint(package = "_/minimax-h3-image")]
async fn generate(req: &mut Request<'_>, input: MinimaxH3ImageInputs) -> AuthorResult<Image> {
    let layout = match req.prepared::<ResolvedH3ImageLayout>() {
        Some(l) => l,
        None => {
            let norm = normalize_inputs(input).map_err(|e| AuthorError::InvalidOp {
                op: "minimax_h3_image::generate".into(),
                detail: e.to_string(),
            })?;
            let staged =
                stage_prepared_image_refs("h3_image_ref", &norm.references, false).map_err(|e| {
                    AuthorError::InvalidOp {
                        op: "minimax_h3_image::generate".into(),
                        detail: e.to_string(),
                    }
                })?;
            Arc::new(ResolvedH3ImageLayout::from_normalized(
                &norm,
                staged.resolved,
            ))
        }
    };

    let meta = req
        .host_resource::<H3ImageSessionMeta>(H3_IMAGE_META_RESOURCE_KEY)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "minimax_h3_image::generate".into(),
            detail: "missing mounted H3ImageSessionMeta host resource".into(),
        })?;
    let cfg = &meta.config;
    let ratio = cfg.vae_decoder.patch_size_s as u32;
    let vae_grid = ratio * 2;

    let norm_view = NormalizedMinimaxH3ImageRequest {
        prompt: layout.prompt.clone(),
        width: layout.width,
        height: layout.height,
        explicit_dimensions: layout.explicit_dimensions,
        megapixels: layout.megapixels,
        aspect_ratio: layout.aspect_ratio.clone(),
        references: Vec::new(),
        has_edit_target: layout.has_edit_target,
        edit_frame: layout.edit_frame,
        seed: layout.seed,
        num_images: 1,
        output_format: layout.output_format,
    };

    // 1. Open staged reference pictures from ArtifactStore and apply explicit `edit_frame`.
    let mut ref_decoded = open_staged_references(req, &layout.references).await?;
    let picture1_dims = ref_decoded.first().map(|(w, h, _)| (*w, *h));
    let (pre_resolved_edit_canvas, outpaint_mask) =
        apply_explicit_h3_image_edit_frame(&norm_view, &mut ref_decoded, vae_grid)?;
    let paste_allowed = match (norm_view.edit_frame, picture1_dims, pre_resolved_edit_canvas) {
        (Some(frame), Some((w, h)), Some((tw, th))) => {
            outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, tw, th)
        }
        _ => false,
    };

    let mut ref_vae_resized = Vec::with_capacity(ref_decoded.len());
    let mut ref_raw_grids = Vec::with_capacity(ref_decoded.len());
    for (w, h, rgb) in &ref_decoded {
        let (w, h) = (*w, *h);
        let (vw, vh, grid) = if vae_grid == H3_IMAGE_GRID {
            let (vw, vh) = bound_short_edge(w, h, H3_IMAGE_VAE_SHORT_EDGES).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "bound_short_edge".into(),
                    detail: e.to_string(),
                }
            })?;
            let grid = reference_latent_grid(vw, vh).map_err(|e| AuthorError::InvalidOp {
                op: "reference_latent_grid".into(),
                detail: e.to_string(),
            })?;
            (vw, vh, grid)
        } else {
            let (vw, vh) = (
                (w / vae_grid).max(1) * vae_grid,
                (h / vae_grid).max(1) * vae_grid,
            );
            (vw, vh, (vh / ratio, vw / ratio))
        };
        let vae_rgb = if vw == w && vh == h {
            rgb.clone()
        } else {
            prepare_edit_frame(rgb, w, h, &EditFrame::identity(), vw, vh)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "prepare_edit_frame".into(),
                    detail: e,
                })?
                .rgb
        };
        ref_raw_grids.push(grid);
        ref_vae_resized.push((vw, vh, vae_rgb));
    }
    req.check_cancelled()?;
    let raw_edit_source = if paste_allowed {
        ref_decoded
            .first()
            .map(|(w, h, rgb)| SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone()))
            .transpose()
            .map_err(|e| AuthorError::InvalidOp {
                op: "SourceImage::from_rgb8".into(),
                detail: e.to_string(),
            })?
    } else {
        None
    };

    let (target_width, target_height) = match pre_resolved_edit_canvas {
        Some(dims) => dims,
        None => resolve_minimax_h3_image_target_canvas(
            &norm_view,
            ref_decoded.first().map(|&(w, h, _)| (w, h)),
            vae_grid,
        )?,
    };
    let (target_lat_h, target_lat_w) = (target_height / ratio, target_width / ratio);
    if target_lat_h == 0
        || target_lat_w == 0
        || !target_lat_h.is_multiple_of(2)
        || !target_lat_w.is_multiple_of(2)
    {
        return Err(AuthorError::InvalidShape {
            op: "minimax_h3_image::generate".into(),
            detail: format!("target latent grid ({target_lat_h}x{target_lat_w}) must be positive even"),
        });
    }

    // 2. Encode Qwen3-VL layer-50 text + vision hidden states through `req.encode_text`.
    let mut media_items = Vec::with_capacity(ref_decoded.len());
    for (w, h, rgb) in &ref_decoded {
        let (vw, vh) = bound_short_edge(*w, *h, H3_IMAGE_VISION_SHORT_EDGES).map_err(|e| {
            AuthorError::InvalidOp {
                op: "bound_short_edge".into(),
                detail: e.to_string(),
            }
        })?;
        let resized = if vw == *w && vh == *h {
            rgb.clone()
        } else {
            prepare_edit_frame(rgb, *w, *h, &EditFrame::identity(), vw, vh)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "prepare_edit_frame".into(),
                    detail: e,
                })?
                .rgb
        };
        let img_handle = req.register_image_rgb8(vw, vh, resized)?;
        media_items.push(Media::Image(img_handle));
    }
    let formatted_prompt =
        format_minimax_h3_image_preformatted_prompt(&layout.prompt, media_items.len());
    let te_spec = TextEncode::raw(&strassen_llm::qwen3_vl::MODEL, &formatted_prompt)
        .with_media(&media_items)
        .with_taps(Taps::single(Tap::BlockOut(
            H3_IMAGE_QWEN3_VL_LAYER_OUT as u32,
        )))
        .with_special(false, true);
    let encoded_text = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
    let text_tokens = encoded_text.meta.token_count;
    let text_dim = cfg.dit.text_dim as usize;
    let hidden_last = encoded_text.hidden.shape().last().copied().unwrap_or(0);
    if hidden_last != text_dim {
        return Err(AuthorError::InvalidShape {
            op: "minimax_h3_image::encode_text".into(),
            detail: format!("Qwen3-VL hidden_dim {hidden_last} != expected {text_dim}"),
        });
    }
    let token_tags: Vec<u8> = encoded_text
        .meta
        .kinds
        .iter()
        .map(|k| if matches!(k, TokenKind::Vision) { 0u8 } else { 1u8 })
        .collect();
    if req.tap_enabled() {
        let text_f32 = req.readback(&encoded_text.hidden).await?.to_f32()?;
        req.tap_host_f32(
            TAP_H3_IMAGE_TEXT_HIDDEN,
            None,
            encoded_text.hidden.shape().to_vec(),
            &text_f32,
        );
    }

    // Keep text hidden states 100% ON-DEVICE into `forward_h3_token_refiner` (0 D2H/H2D copy!).
    let text_2d = if encoded_text.hidden.shape().len() == 3 {
        req.compute(&encoded_text.hidden, |ops, x| {
            ops.reshape(x, &[text_tokens, text_dim])
        })
        .await?
    } else {
        encoded_text.hidden
    };
    let refined_text = req
        .compute(&text_2d, |ops, x| forward_h3_token_refiner(ops, &cfg.dit, x))
        .await?;

    // 3. Resolve AdaLN tables: static pruned tables OR `.reusable()` hoisted PrecomputedAdalnTables!
    let adaln_source = match meta.static_adaln_source.as_ref() {
        Some(src) => src.clone(),
        None => {
            let ts = h3_image_timesteps();
            let mut req_t: Vec<f32> = ts.to_vec();
            req_t.push(H3_IMAGE_NOISE_AUG);
            let mut req_pairs = Vec::new();
            for &t in &ts {
                req_pairs.push((t, H3_IMAGE_TAG));
                req_pairs.push((t, H3_IMAGE_TEXT_TAG));
                req_pairs.push((H3_IMAGE_NOISE_AUG, H3_IMAGE_TAG));
            }
            let pre = PrecomputedAdalnTables::compute_on_request(
                req,
                "model",
                &cfg.dit,
                &req_t,
                &req_pairs,
                DType::Bf16,
            )
            .await?;
            H3AdalnSource::Precomputed(pre)
        }
    };

    let attn_policy: AttentionPolicy = resolve_h3_image_attention_policy_for_lane(
        req.sm_arch(),
        req.inference_profile(),
        req.attention_backend(),
        meta.dit_lane,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "resolve_h3_image_attention_policy".into(),
        detail: e.to_string(),
    })?;

    req.check_cancelled()?;
    let ref_digests: Vec<String> = layout.references.iter().map(|r| r.digest.clone()).collect();
    let effective_seed = reference_conditioned_seed(
        layout.seed,
        MINIMAX_H3_IMAGE_I2I_NOISE_DOMAIN,
        &ref_digests,
    );
    let mut rng = DeterministicNormalRng::new(effective_seed);
    let draws = draw_h3_image_rng(&mut rng, &ref_raw_grids, target_lat_h, target_lat_w).map_err(
        |e| AuthorError::InvalidOp {
            op: "draw_h3_image_rng".into(),
            detail: e.to_string(),
        },
    )?;

    // 4. Encode reference images via `H3VaeEncoder` on the SAME unified Request!
    let (ref_latents_owned, ref_even_grids) = if ref_vae_resized.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let enc_dt = meta.vae_encoder_dtype.ok_or_else(|| AuthorError::MissingWeight {
            slot: VAE_ENCODER_SLOT.into(),
            key: "vae_encoder".into(),
        })?;
        req.stage("encoding reference images");
        let mut lats = Vec::with_capacity(ref_vae_resized.len());
        let mut grids = Vec::with_capacity(ref_vae_resized.len());
        for (idx, (vw, vh, rgb)) in ref_vae_resized.iter().enumerate() {
            let (vals, lh, lw) = encode_h3_image_reference_rgb8(
                req,
                VAE_ENCODER_SLOT,
                &cfg.vae_encoder,
                rgb,
                *vw as usize,
                *vh as usize,
                &draws.posterior_noise[idx].2,
                enc_dt,
                true,
            )
            .await
            .map_err(|e| e.into_author_error("h3_image_ref_encode"))?;
            grids.push((lh, lw));
            lats.push((lh, lw, vals));
        }
        (lats, grids)
    };

    // 5. Pack `[text | refs | target]` layout & initial latents.
    let packed_layout =
        build_h3_image_packed_layout(&token_tags, &ref_even_grids, target_lat_h, target_lat_w)
            .map_err(|e| AuthorError::InvalidOp {
                op: "build_h3_image_packed_layout".into(),
                detail: e.to_string(),
            })?;
    let ref_slices: Vec<(u32, u32, &[f32])> = ref_latents_owned
        .iter()
        .map(|(h, w, v)| (*h, *w, v.as_slice()))
        .collect();
    let ref_noise_slices: Vec<(u32, u32, &[f32])> = draws
        .reference_noise
        .iter()
        .map(|(h, w, v)| (*h, *w, v.as_slice()))
        .collect();
    let (packed_rows, ref_row_count) = pack_h3_image_latents(
        &ref_slices,
        &ref_noise_slices,
        &draws.target_noise,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "pack_h3_image_latents".into(),
        detail: e.to_string(),
    })?;
    let patch_dim = cfg.dit.video_patch_dim() as usize;
    let (ref_rows_f32, target_rows_f32) = packed_rows.split_at(ref_row_count * patch_dim);

    let text_runs = h3_image_text_tag_runs(&packed_layout.token_tags, text_tokens).map_err(|e| {
        AuthorError::InvalidOp {
            op: "h3_image_text_tag_runs".into(),
            detail: e.to_string(),
        }
    })?;
    let mut segments = Vec::with_capacity(text_runs.len() + 2);
    for (r, tag) in &text_runs {
        segments.push(H3PackedSegment {
            start: r.start,
            len: r.len(),
            t_slot: 0,
            tag: *tag,
        });
    }
    if ref_row_count > 0 {
        segments.push(H3PackedSegment {
            start: text_tokens,
            len: ref_row_count,
            t_slot: 1,
            tag: H3_IMAGE_TAG,
        });
    }
    segments.push(H3PackedSegment {
        start: text_tokens + ref_row_count,
        len: packed_layout.target_rows,
        t_slot: 0,
        tag: H3_IMAGE_TAG,
    });
    let (cos_f32, sin_f32) = build_h3_rope_tables(
        &packed_layout.position_ids,
        cfg.dit.rope_freq_dim,
        cfg.dit.rope_theta,
    );
    let half = cfg.dit.rotary_dim() as usize / 2;
    let h_dim = cfg.dit.hidden_size as usize;

    // 6. Run 6-step on-device `State<'r>` denoising loop on ONE unified Request!
    req.stage("denoising");
    let ts = h3_image_timesteps();
    let mut step_adalns = Vec::with_capacity(H3_IMAGE_STEPS);
    for &t_step in &ts {
        let slot_ts = [t_step, H3_IMAGE_NOISE_AUG];
        step_adalns.push(
            adaln_source
                .pack_step_tensors(
                    cfg.dit.num_layers,
                    h_dim,
                    &segments,
                    &slot_ts,
                    &[t_step],
                    DType::Bf16,
                )
                .map_err(|e| AuthorError::InvalidOp {
                    op: "pack_step_tensors".into(),
                    detail: e.to_string(),
                })?,
        );
    }

    let ref_dev = if ref_row_count > 0 {
        Some(
            req.import(HostTensor::from_f32(
                ref_rows_f32,
                vec![ref_row_count, patch_dim],
            )?)
            .await?,
        )
    } else {
        None
    };
    let cos_dev = req
        .import(HostTensor::from_f32(
            &cos_f32,
            vec![packed_layout.total_tokens, half],
        )?)
        .await?;
    let sin_dev = req
        .import(HostTensor::from_f32(
            &sin_f32,
            vec![packed_layout.total_tokens, half],
        )?)
        .await?;
    let mut head_devs = Vec::with_capacity(meta.pdd_heads.len());
    for (hw, hb) in &meta.pdd_heads {
        head_devs.push((req.import(hw.clone()).await?, req.import(hb.clone()).await?));
    }
    let init_tgt = req
        .import(HostTensor::from_f32(
            target_rows_f32,
            vec![packed_layout.target_rows, patch_dim],
        )?)
        .await?;
    let mut state = req.state(init_tgt).await?;
    let sigmas = h3_image_sigmas_f32();

    for (step_idx, (blk_adaln, norm_adaln)) in step_adalns.into_iter().enumerate() {
        req.check_cancelled()?;
        let dt = sigmas[step_idx] - sigmas[step_idx + 1];
        let adaln_dev = req.import(blk_adaln).await?;
        let norm_dev = req.import(norm_adaln).await?;
        let spec = H3DitBlockSpec {
            segments: segments.clone(),
            step_idx,
            total_steps: H3_IMAGE_STEPS,
            global_seq_len: packed_layout.total_tokens,
            protected_prefix: text_tokens + ref_row_count,
            attn_policy: attn_policy.clone(),
            outlier_key_blocks: meta.outlier_key_blocks.clone(),
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: false,
        };
        let hd_ref = head_devs.get(step_idx).map(|(w, b)| (w, b));
        let step_inputs = (
            (ref_dev.as_ref(), &refined_text, &adaln_dev, &norm_dev),
            (&cos_dev, &sin_dev, dt),
            hd_ref,
        );
        req.advance(
            &mut state,
            &step_inputs,
            |ops, tgt_x, ((rf, txt, ad, nm), (c, s_t, dt_v), hd)| {
                forward_h3_image_dit_step(
                    ops,
                    cfg,
                    &spec,
                    step_idx,
                    text_tokens,
                    ref_row_count,
                    packed_layout.target_rows,
                    tgt_x,
                    rf,
                    Some(txt),
                    ad,
                    nm,
                    c,
                    s_t,
                    dt_v,
                    hd,
                )
            },
        )
        .await?;
        req.progress(step_idx + 1, H3_IMAGE_STEPS, "denoising");
        req.maybe_yield(step_idx, H3_IMAGE_STEPS)?;
    }

    let final_tgt = state.finish();
    let denoised_rows = req.readback(&final_tgt).await?.to_f32()?;
    req.check_cancelled()?;

    // 7. Unpatchify -> 256×256 tiled 2D `H3ViTDecoder(Image2d)` decode with 1× typed OOM retry.
    let latent_4d = unpatchify_h3_image_rows(&denoised_rows, target_lat_h, target_lat_w).map_err(
        |e| AuthorError::InvalidOp {
            op: "unpatchify_h3_image_rows".into(),
            detail: e.to_string(),
        },
    )?;
    let lc = cfg.dit.in_channels as usize;
    if req.tap_enabled() {
        req.tap_host_f32(
            TAP_H3_IMAGE_LATENT_FINAL,
            Some(H3_IMAGE_STEPS),
            vec![1, lc, target_lat_h as usize, target_lat_w as usize],
            &latent_4d,
        );
    }
    req.stage_phase("decoding", "peak_decode");
    let est_decode = estimate_h3_image_vae_decode_bytes(&cfg.vae_decoder, target_width, target_height);
    let latent_shape = [1usize, lc, target_lat_h as usize, target_lat_w as usize];
    let free_vram = req.free_vram_bytes();
    let chunk = match decode_h3_vit_image_rgb8(
        req,
        VAE_DECODER_SLOT,
        &cfg.vae_decoder,
        &latent_4d,
        latent_shape.as_slice(),
        meta.vae_decoder_dtype,
        true,
        free_vram,
    )
    .await
    .map_err(|e| e.into_author_error("h3_image_vae_decode"))
    {
        Ok(c) => c,
        Err(err) if err.is_oom() && req.check_cancelled().is_ok() => {
            req.relieve_vram_for_decode(est_decode, true);
            let retry_free = req.free_vram_bytes();
            decode_h3_vit_image_rgb8(
                req,
                VAE_DECODER_SLOT,
                &cfg.vae_decoder,
                &latent_4d,
                latent_shape.as_slice(),
                meta.vae_decoder_dtype,
                true,
                retry_free,
            )
            .await
            .map_err(|e| e.into_author_error("h3_image_vae_decode"))?
        }
        Err(other) => return Err(other),
    };

    let (out_w, out_h) = (chunk.width as u32, chunk.height as u32);
    let rgb = if let (Some(src), Some(mask)) = (raw_edit_source.as_ref(), outpaint_mask.as_deref()) {
        preserve_unchanged_rgb8_masked(
            src,
            Some(mask),
            &chunk.data,
            out_w as usize,
            out_h as usize,
            &KeepUnchangedConfig::default(),
        )
        .map_err(|e| AuthorError::InvalidOp {
            op: "preserve_unchanged_rgb8_masked".into(),
            detail: e.to_string(),
        })?
        .0
    } else {
        chunk.data
    };
    if req.tap_enabled() {
        let sample: Vec<f32> = rgb.iter().take(4096).map(|&b| f32::from(b) / 255.0).collect();
        req.tap_host_f32(
            TAP_H3_IMAGE_OUTPUT,
            None,
            vec![out_h as usize, out_w as usize, 3],
            &sample,
        );
    }

    let encode_cfg = match norm_view.output_format {
        ImageFormat::Png => ImageEncode::png(),
        ImageFormat::Webp | ImageFormat::Jpeg => ImageEncode::webp(),
    };
    req.image_from_host(HostImage::from_rgb8(out_w, out_h, rgb)?, &encode_cfg)
        .await
}

// ============================================================================
// Declarative `TypedEntrypointPackage` (`image_package()`)
// ============================================================================

fn prepare_h3_image_generate(
    input: &MinimaxH3ImageInputs,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let req = normalize_inputs_ref(input)?;
    let staged = stage_prepared_image_refs("h3_image_ref", &req.references, ctx.is_staged)?;
    let layout = ResolvedH3ImageLayout::from_normalized(&req, staged.resolved);

    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint).with_prepared_state(layout);
    hints.set_feature("width", req.width);
    hints.set_feature("height", req.height);
    hints.set_feature("steps", H3_IMAGE_STEPS);
    hints.set_feature("megapixels", req.megapixels);
    hints.set_feature("seed", req.seed);
    hints.set_feature("num_images", req.num_images);
    hints.set_feature("reference_count", req.references.len());
    if req.edit_frame.as_ref().is_some_and(EditFrame::has_outpaint) {
        hints.set_feature("edit_preserve", true);
    }
    hints.set_feature("output_format", req.output_format.as_str());
    if let Some(ref ar) = req.aspect_ratio {
        hints.set_feature("aspect_ratio", ar.as_str());
    }
    hints.set_feature("block_count", ctx.meta.block_count);
    if let Some(ref mode) = ctx.meta.residency_mode {
        hints.set_feature("residency_mode", mode.clone());
    }
    hints.geometry = Some(
        DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(128)
            .with_reference_tokens(estimate_reference_tokens(
                req.width,
                req.height,
                req.references.len() as u32,
            )),
    );
    hints.steps_hint = H3_IMAGE_STEPS;
    hints.staged_media = staged.staged_media;
    hints.staged_media_digests = staged.staged_digests;
    hints.output_meta.prompt = req.prompt;
    hints.output_meta.width = req.width;
    hints.output_meta.height = req.height;
    hints.output_meta.seed = req.seed;
    hints.output_meta.format = req.output_format;
    hints.output_meta.single_image_result = true;
    hints.output_meta.references = staged.bound;
    hints.output_meta.echo_input("steps", H3_IMAGE_STEPS);
    Ok(hints)
}

fn mount_h3_image_slots(
    _engine: &Arc<strassen::Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let primary_ck = weights.require_checkpoint("transformer")?;
    let ResolvedH3ImageVae {
        encoder,
        decoder_checkpoint: dec_ck,
        decoder_component: dec_comp_name,
    } = resolve_h3_image_vae_components(
        primary_ck,
        weights.checkpoint("vae"),
        weights.checkpoint_by_leaf("vae_encoder"),
    )?;

    let dit_comp = primary_ck
        .component("transformer")
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut cfg = MinimaxH3ImageConfig::from_component(dit_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let dit_lane = dominant_quant_lane_of_component(dit_comp);
    let side_file_tables = if let Some(needs) = h3_trunk_need_set(primary_ck, "transformer")? {
        prefetch_checkpoint_needs(primary_ck, &needs)?;
        load_side_file_adaln_tables(primary_ck, "transformer", "default", &cfg.dit)?
    } else {
        None
    };
    let dec_comp = dec_ck
        .component(&dec_comp_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    cfg.vae_decoder = H3ViTDecoderConfig::from_component(dec_comp, H3DecoderMode::Image2d)
        .map_err(|e| ModelError::InvalidInput(format!("minimax-h3-image VAE 2D decoder config: {e}")))?;

    mount_h3_dit_on_store(store, "model", Arc::clone(primary_ck), "transformer")?;
    let vae_decoder_dtype = mount_h3_vae_on_store(store, VAE_DECODER_SLOT, dec_ck, &dec_comp_name)
        .map_err(|e| ModelError::Weights(format!("mount 2D vae_decoder: {e}")))?;
    let vae_encoder_dtype = match encoder {
        Some((enc_ck, enc_comp)) => Some(
            mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, enc_ck, &enc_comp)
                .map_err(|e| ModelError::Weights(format!("mount vae_encoder: {e}")))?,
        ),
        None => None,
    };

    let outlier_key_blocks = detect_outlier_key_blocks(store, "model", cfg.dit.num_layers);
    let static_adaln_source = if let Some(tbls) = side_file_tables {
        Some(H3AdalnSource::Tables(tbls))
    } else if cfg.dit.modulation == MinimaxH3Modulation::AdalnPruned {
        let layout = cfg
            .effective_adaln_table_layout()
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        Some(
            H3AdalnSource::from_store_tables(
                store,
                "model",
                layout,
                cfg.dit.num_layers,
                cfg.dit.hidden_size as usize,
            )
            .map_err(|e| ModelError::Weights(e.to_string()))?,
        )
    } else {
        None
    };

    let mut pdd_heads = Vec::with_capacity(cfg.num_pdd_heads);
    let patch_dim = cfg.dit.video_patch_dim() as usize;
    let h_dim = cfg.dit.hidden_size as usize;
    for step_idx in 0..cfg.num_pdd_heads {
        let w_vals = store
            .read_f32("model", &format!("pdd_proj_out.{step_idx}.weight"))
            .map_err(|e| ModelError::Weights(format!("read pdd_proj_out.{step_idx}.weight: {e}")))?;
        let b_vals = store
            .read_f32("model", &format!("pdd_proj_out.{step_idx}.bias"))
            .map_err(|e| ModelError::Weights(format!("read pdd_proj_out.{step_idx}.bias: {e}")))?;
        pdd_heads.push((
            HostTensor::from_f32(&w_vals, vec![patch_dim, h_dim])
                .map_err(|e| ModelError::Weights(e.to_string()))?,
            HostTensor::from_f32(&b_vals, vec![patch_dim])
                .map_err(|e| ModelError::Weights(e.to_string()))?,
        ));
    }

    resources.insert(
        H3_IMAGE_META_RESOURCE_KEY.to_owned(),
        Arc::new(H3ImageSessionMeta {
            config: cfg,
            dit_lane,
            static_adaln_source,
            outlier_key_blocks,
            pdd_heads,
            vae_decoder_dtype,
            vae_encoder_dtype,
        }),
    );
    Ok(())
}

fn h3_image_mount_plan(
    weights: &WeightSlots,
    _hints: &EntrypointPrepareHints,
) -> ModelResult<EntrypointMountPlan> {
    let warm_key = weights.checkpoint("transformer").map(|primary_ck| {
        let (vae_ck, vae_enc_ck) = (
            weights.checkpoint("vae"),
            weights.checkpoint_by_leaf("vae_encoder"),
        );
        match resolve_h3_image_vae_components(primary_ck, vae_ck, vae_enc_ck) {
            Ok(ResolvedH3ImageVae {
                encoder,
                decoder_checkpoint,
                decoder_component,
            }) => WarmSessionKeySpec::new()
                .with_primary_sha(primary_ck.id().sha256.clone())
                .with_vae_tag(decoder_checkpoint.id().sha256.clone())
                .with_flag(
                    "vae_encoder",
                    encoder
                        .as_ref()
                        .map_or("none", |(ck, _)| ck.id().sha256.as_str()),
                )
                .with_flag(
                    "vae_encoder_comp",
                    encoder.as_ref().map_or("none", |(_, n)| n.as_str()),
                )
                .with_flag("vae_decoder_comp", decoder_component),
            Err(_) => WarmSessionKeySpec::new()
                .with_primary_sha(primary_ck.id().sha256.clone())
                .with_vae_tag(primary_ck.id().sha256.clone())
                .with_flag("vae_decoder_comp", "missing"),
        }
    });

    Ok(EntrypointMountPlan {
        default_slot: "model".into(),
        slots: vec![EntrypointSlotMount {
            slot_name: "model".into(),
            weight_slot: "transformer".into(),
            fallback_weight_slots: vec!["model".into()],
            required: true,
            kind: SlotMountKind::Custom {
                mount: Arc::new(|engine, store, w, _slot_cfgs, resources| {
                    mount_h3_image_slots(engine, store, w, resources)
                }),
            },
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![
            "model".into(),
            VAE_DECODER_SLOT.into(),
            VAE_ENCODER_SLOT.into(),
            TE_SLOT.into(),
        ],
        warm_key,
        primary_quant_slot: Some(("transformer".into(), Some("transformer".into()))),
        text_encode_template: Some(
            TextEncodeRequest::new("", 0)
                .with_qwen3vl_mode("preformatted")
                .with_layer_indices(vec![H3_IMAGE_QWEN3_VL_LAYER_OUT])
                .with_max_layer(H3_IMAGE_QWEN3_VL_MAX_LAYER)
                .with_hf_hidden_state_index(false)
                .with_concat_layers(true)
                .with_chat_template_tokens(false, true),
        ),
        concurrent_llm_worker: false,
    })
}

/// Declarative pure typed `#[entrypoint]` package for **MiniMax-H3-Image** (`_/minimax-h3-image`).
pub fn image_package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&MINIMAX_H3_IMAGE_SPEC)
        .with_entrypoint(&GENERATE_REGISTRATION, prepare_h3_image_generate)
        .with_workload(ModelWorkload::ImageDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| ep.trim().eq_ignore_ascii_case("image").then_some("generate"))
        .with_mount_plan(h3_image_mount_plan)
}
