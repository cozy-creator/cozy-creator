//! Pure `#[entrypoint]` + `req.advance` + `EntrypointPackage` implementation for
//! **P-H3-Image** (`_/p-h3-image`: `generate` + `upscale`) on ONE unified host & weight store
//! (ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO dual-host split!).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::p_h3_image::{SPEC as PH3_IMAGE_SPEC, UpscaleInput};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, InputFieldSpec, MediaKind, ModelInputs as _, PromptInput,
    StagedInputs, StagedMedia,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::adapter::ModelWorkload;
use strassen::author::CheckpointWeightStore;
use strassen::graph_cache::{ExecutionRegime, GraphKey};
use strassen::prelude::*;
use strassen::{DenoiseGeometry, Error, QuantLane};
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, preserve_unchanged_rgb8_masked,
};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPackage, EntrypointPrepareHints, EntrypointSlotMount,
    PrepareMeta, SlotMountKind, WarmSessionKeySpec,
};
use strassen_model::prepare::normalize_request_for_spec;
use strassen_model::{
    ModelError, Result as ModelResult, TextEncodeRefMedia, TextEncodeRequest, WeightSlots,
    reference_conditioned_seed,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    dominant_quant_lane_of_component, estimate_reference_tokens, h3_trunk_need_set,
    load_base_adaln_tables_from_checkpoint, mount_h3_dit_on_store, mount_h3_vae_on_store,
    prefetch_checkpoint_needs, resolve_h3_image_attention_policy_for_lane,
};
use crate::image_h3::unpatchify_h3_image_rows;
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
use crate::plugin_image::{
    PreparedImageReference, ResolvedStagedImageRef, convert_edit_frame, decode_resolved_references,
    parse_prompt_references, resolve_prepared_image_refs,
};
use crate::ref2va::DeterministicNormalRng;
use crate::runner::{
    H3AdalnSource, H3DitBlockSpec, H3PackedSegment, H3VideoDitStepSpec, PrecomputedAdalnTables,
    detect_outlier_key_blocks, forward_h3_token_refiner, forward_h3_video_dit_step,
};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig, decode_h3_vit_image_rgb8};
use crate::video_vae::encoder::H3VaeEncoderConfig;
use crate::{
    H3_AUDIO_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Modulation,
    build_h3_rope_tables,
};

const VAE_ENCODER_SLOT: &str = "vae_encoder";
const VAE_DECODER_SLOT: &str = "vae_decoder";
const TE_SLOT: &str = "text_encoder";
const PH3_LAYOUT_SLOT: &str = "ph3_image_layout";
const PH3_META_RESOURCE_KEY: &str = "p_h3_image:session_meta";
const PH3_IMAGE_I2I_NOISE_DOMAIN: &str = "p-h3-image.i2i-noise-stream/1:";

pub const TAP_PH3_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_PH3_LATENT_FINAL: &str = "latent.final";
pub const TAP_PH3_OUTPUT: &str = "image";

pub use cozy_model_catalog::models::p_h3_image::GenerateInput as PH3ImageGenerateInputs;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializablePH3EditFrame {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl From<EditFrame> for SerializablePH3EditFrame {
    fn from(f: EditFrame) -> Self {
        Self {
            x: f.x,
            y: f.y,
            w: f.w,
            h: f.h,
        }
    }
}

impl From<SerializablePH3EditFrame> for EditFrame {
    fn from(f: SerializablePH3EditFrame) -> Self {
        Self {
            x: f.x,
            y: f.y,
            w: f.w,
            h: f.h,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResolvedPH3ImageLayout {
    prompt: String,
    width: u32,
    height: u32,
    explicit_dimensions: bool,
    megapixels: f64,
    aspect_ratio: Option<String>,
    references: Vec<ResolvedStagedImageRef>,
    has_edit_target: bool,
    edit_frame: Option<SerializablePH3EditFrame>,
    upscale: bool,
    denoise: f64,
    seed: u64,
    output_format: String,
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

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("steps".into(), Value::from(self.planned_steps()));
        f.insert("megapixels".into(), Value::from(self.megapixels));
        f.insert("upscale".into(), Value::from(self.upscale));
        if self.upscale {
            f.insert("denoise".into(), Value::from(self.denoise));
        }
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("num_images".into(), Value::from(self.num_images));
        f.insert("reference_count".into(), Value::from(self.references.len()));
        if !self.upscale && self.edit_frame.as_ref().is_some_and(EditFrame::has_outpaint) {
            f.insert("edit_preserve".into(), Value::from(true));
        }
        let fmt_str = match self.output_format {
            ImageFormat::Png => "png",
            ImageFormat::Webp => "webp",
            ImageFormat::Jpeg => "jpeg",
        };
        f.insert("output_format".into(), Value::from(fmt_str));
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        f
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
    let body = ph3_encoded_prompt(prompt, edit && num_pictures > 0);
    out.push_str(&body);
    if out.is_empty() {
        out.push(' ');
    }
    out
}

pub fn p_h3_image_text_encode_request(
    prompt: &str,
    references: Vec<TextEncodeRefMedia>,
    is_edit_target: bool,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mode = if references.is_empty() { "t2va" } else { "ref2va" };
    let mut formatted = ph3_encoded_prompt(prompt, is_edit_target && !references.is_empty());
    if formatted.is_empty() && references.is_empty() {
        formatted.push(' ');
    }
    let layers: Vec<i32> = PH3_IMAGE_TEXT_LAYERS[..4].iter().map(|&l| l as i32).collect();
    let mut req = TextEncodeRequest::new(formatted, 0)
        .with_layer_indices(layers)
        .with_hf_hidden_state_index(false)
        .with_include_final_norm(true)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode(mode)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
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
        Some(d) => {
            if !d.is_finite() || d <= 0.0 || d > 1.0 {
                return Err(ModelError::InvalidInput(format!(
                    "`denoise` ({d}) must be in (0.0, 1.0]"
                )));
            }
            d
        }
    };
    let megapixels = match megapixels_opt {
        None => PH3_IMAGE_DEFAULT_MEGAPIXELS,
        Some(mp) => {
            if !mp.is_finite() || mp < canonical.min_megapixels || mp > canonical.max_megapixels {
                return Err(ModelError::InvalidInput(format!(
                    "`megapixels` ({mp}) must be in [{}..={}]",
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
    let (raw_prompt, prompt_refs, prompt_edit) =
        parse_prompt_references(active_prompt, PH3_IMAGE_MAX_PICTURES, "p-h3-image")?;
    let prompt_text = if upscale && raw_prompt.trim().is_empty() {
        PH3_IMAGE_UPSCALE_PROMPT.trim().to_owned()
    } else {
        raw_prompt
    };
    let (references, found_edit) = if let Some(img) = required_upscale_image {
        (
            vec![PreparedImageReference {
                media: img,
                is_edit: false,
            }],
            false,
        )
    } else {
        (prompt_refs, prompt_edit)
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
        edit_frame: convert_edit_frame(edit_frame_opt)?,
        upscale,
        denoise,
        seed: seed_opt.unwrap_or(42),
        num_images: 1,
        output_format: ImageFormat::Webp,
    })
}

fn normalize_generate_inputs(
    inputs: PH3ImageGenerateInputs,
) -> ModelResult<NormalizedPH3ImageRequest> {
    let f = inputs.into_fields();
    build_normalized_ph3(
        false,
        f.prompt,
        None,
        f.aspect_ratio,
        f.megapixels,
        None,
        f.seed,
        f.edit_frame,
    )
}

fn normalize_upscale_inputs(inputs: UpscaleInput) -> ModelResult<NormalizedPH3ImageRequest> {
    let f = inputs.into_fields();
    build_normalized_ph3(
        true,
        PromptInput::default(),
        Some(f.image),
        None,
        Some(f.megapixels),
        Some(f.denoise),
        f.seed,
        None,
    )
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
        size_in_range(
            src_w,
            src_h,
            PH3_IMAGE_PICTURE_MIN_PIXELS,
            PH3_IMAGE_PICTURE_MAX_PIXELS,
        )
        .map_err(|e| Error::Config(e.to_string()))
    } else {
        Ok((
            (src_w / vae_grid).max(1) * vae_grid,
            (src_h / vae_grid).max(1) * vae_grid,
        ))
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

pub fn apply_explicit_ph3_image_edit_frame(
    req: &NormalizedPH3ImageRequest,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    target_width: u32,
    target_height: u32,
) -> strassen::Result<Option<Vec<u8>>> {
    if req.upscale {
        return Ok(None);
    }
    let Some(frame) = req.edit_frame else {
        return Ok(None);
    };
    let mut mask = None;
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, target_width, target_height))
    {
        let p = prepare_edit_frame(rgb0, *w0, *h0, &frame, target_width, target_height)
            .map_err(Error::Config)?;
        mask = p.mask_gray;
        *w0 = p.width;
        *h0 = p.height;
        *rgb0 = p.rgb;
    }
    Ok(mask)
}

pub fn resolve_p_h3_image_components_from_weights(
    weights: &WeightSlots,
) -> strassen::Result<(Arc<Checkpoint>, String, Arc<Checkpoint>, &'static str)> {
    let primary_ck = weights
        .checkpoint("transformer")
        .ok_or_else(|| Error::Weights("p-h3-image missing primary `transformer` checkpoint".into()))?;
    let find_tc = |ck: &Arc<Checkpoint>| {
        if let Some(c) = ck.header().component("text_connector")
            && looks_like_ph3_text_connector_component(c)
        {
            return Some(c.name.clone());
        }
        ck.header()
            .components()
            .iter()
            .find(|c| looks_like_ph3_text_connector_component(c))
            .map(|c| c.name.clone())
    };
    let (conn_ck, conn_name) = if let Some(tck) = weights.checkpoint("text_connector") {
        let name = find_tc(tck).ok_or_else(|| Error::Config("invalid text_connector component".into()))?;
        (Arc::clone(tck), name)
    } else if let Some(name) = find_tc(primary_ck) {
        (Arc::clone(primary_ck), name)
    } else {
        return Err(Error::Config(
            "p-h3-image missing required `text_connector` component".into(),
        ));
    };
    let (vae_ck, vae_comp) = if let Some(vck) = weights.checkpoint("vae") {
        (
            Arc::clone(vck),
            if vck.header().component("vae").is_some() {
                "vae"
            } else {
                "video_vae"
            },
        )
    } else if primary_ck.header().component("vae").is_some() {
        (Arc::clone(primary_ck), "vae")
    } else if primary_ck.header().component("video_vae").is_some() {
        (Arc::clone(primary_ck), "video_vae")
    } else {
        return Err(Error::Config(
            "p-h3-image missing required `vae`/`video_vae` component".into(),
        ));
    };
    Ok((conn_ck, conn_name, vae_ck, vae_comp))
}

pub fn build_ph3_image_graph_key(
    width: u32,
    height: u32,
    text_tokens: usize,
    ref_tokens: usize,
    upscale: bool,
    lora_epoch: u64,
    scratch_gen: u64,
) -> GraphKey {
    let target_tokens = ((width / 32).max(1) * (height / 32).max(1)) as usize;
    let total_tokens = text_tokens + ref_tokens + 4 + target_tokens;
    GraphKey::builder(total_tokens, text_tokens.min(u16::MAX as usize) as u16)
        .regime(&ExecutionRegime::new(if upscale {
            "ph3_upscale"
        } else {
            "ph3_gen"
        }))
        .lora_epoch(lora_epoch)
        .scratch_gen(scratch_gen)
        .build()
}

/// Immutable per-session metadata populated once by `mount_ph3_slots` onto ONE unified
/// `CheckpointWeightStore` (0 bytes GPU VRAM at mount).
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

// ============================================================================
// Pure `#[entrypoint]`s (`_/p-h3-image::generate`, `_/p-h3-image::upscale`)
// ============================================================================

#[entrypoint(package = "_/p-h3-image")]
async fn generate(req: &mut Request<'_>, input: PH3ImageGenerateInputs) -> AuthorResult<Image> {
    let layout = match req.config::<ResolvedPH3ImageLayout>(PH3_LAYOUT_SLOT) {
        Ok(l) => l,
        Err(_) => {
            let norm = normalize_generate_inputs(input).map_err(|e| AuthorError::InvalidOp {
                op: "p_h3_image::generate".into(),
                detail: e.to_string(),
            })?;
            layout_from_normalized(&norm).map_err(|e| AuthorError::InvalidOp {
                op: "p_h3_image::generate".into(),
                detail: e.to_string(),
            })?
        }
    };
    run_ph3_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/p-h3-image")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> AuthorResult<Image> {
    let layout = match req.config::<ResolvedPH3ImageLayout>(PH3_LAYOUT_SLOT) {
        Ok(l) => l,
        Err(_) => {
            let norm = normalize_upscale_inputs(input).map_err(|e| AuthorError::InvalidOp {
                op: "p_h3_image::upscale".into(),
                detail: e.to_string(),
            })?;
            layout_from_normalized(&norm).map_err(|e| AuthorError::InvalidOp {
                op: "p_h3_image::upscale".into(),
                detail: e.to_string(),
            })?
        }
    };
    run_ph3_entrypoint(req, &layout).await
}

fn layout_from_normalized(norm: &NormalizedPH3ImageRequest) -> ModelResult<ResolvedPH3ImageLayout> {
    let (refs, _) = resolve_prepared_image_refs(&norm.references)?;
    Ok(ResolvedPH3ImageLayout {
        prompt: norm.prompt.clone(),
        width: norm.width,
        height: norm.height,
        explicit_dimensions: norm.explicit_dimensions,
        megapixels: norm.megapixels,
        aspect_ratio: norm.aspect_ratio.clone(),
        references: refs,
        has_edit_target: norm.has_edit_target,
        edit_frame: norm.edit_frame.map(Into::into),
        upscale: norm.upscale,
        denoise: norm.denoise,
        seed: norm.seed,
        output_format: match norm.output_format {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::Webp => "webp",
        }
        .to_owned(),
    })
}

async fn run_ph3_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &ResolvedPH3ImageLayout,
) -> AuthorResult<Image> {
    if layout.upscale && layout.references.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "p_h3_image::upscale".into(),
            detail: "p-h3-image `upscale` requires Picture 1".into(),
        });
    }
    let meta = req
        .host_resource::<PH3ImageSessionMeta>(PH3_META_RESOURCE_KEY)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "p_h3_image".into(),
            detail: "missing mounted PH3ImageSessionMeta host resource".into(),
        })?;
    let dit_cfg = &meta.dit_cfg;
    if meta.connector.config.out_channels != dit_cfg.text_dim as usize {
        return Err(AuthorError::InvalidShape {
            op: "p_h3_image".into(),
            detail: "TextConnector out_channels != H3 DiT text_dim".into(),
        });
    }
    let ratio = meta.dec_cfg.patch_size_s as u32;
    let vae_grid = ratio * 2;
    let expected_conn_in = meta.connector.config.input_dim();

    let norm_view = NormalizedPH3ImageRequest {
        prompt: layout.prompt.clone(),
        width: layout.width,
        height: layout.height,
        explicit_dimensions: layout.explicit_dimensions,
        megapixels: layout.megapixels,
        aspect_ratio: layout.aspect_ratio.clone(),
        references: Vec::new(),
        has_edit_target: layout.has_edit_target,
        edit_frame: layout.edit_frame.clone().map(Into::into),
        upscale: layout.upscale,
        denoise: layout.denoise,
        seed: layout.seed,
        num_images: 1,
        output_format: match layout.output_format.as_str() {
            "png" => ImageFormat::Png,
            "jpeg" => ImageFormat::Jpeg,
            _ => ImageFormat::Webp,
        },
    };

    // 1. Decode staged reference pictures & resolve canvas / edit_frame.
    let mut ref_decoded = decode_resolved_references(&layout.references)?;
    let (target_width, target_height) = resolve_ph3_target_canvas(
        &norm_view,
        ref_decoded.first().map(|&(w, h, _)| (w, h)),
        vae_grid,
    )?;
    let picture1_dims = ref_decoded.first().map(|(w, h, _)| (*w, *h));
    let outpaint_mask =
        apply_explicit_ph3_image_edit_frame(&norm_view, &mut ref_decoded, target_width, target_height)?;
    let paste_allowed = match (norm_view.edit_frame, picture1_dims) {
        (Some(frame), Some((w, h))) if !layout.upscale => {
            outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, target_width, target_height)
        }
        _ => false,
    };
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
    req.check_cancelled()?;

    let is_edit_target = layout.has_edit_target || layout.upscale;
    let (target_lat_h, target_lat_w) = (target_height / ratio, target_width / ratio);
    if target_lat_h == 0
        || target_lat_w == 0
        || !target_lat_h.is_multiple_of(2)
        || !target_lat_w.is_multiple_of(2)
    {
        return Err(AuthorError::InvalidShape {
            op: "p_h3_image".into(),
            detail: "target latent grid must be positive even".into(),
        });
    }

    let mut ref_vae_resized = Vec::with_capacity(ref_decoded.len());
    for (idx, (w, h, rgb)) in ref_decoded.iter().enumerate() {
        let (vw, vh) = resolve_ph3_reference_vae_size(
            layout.upscale,
            idx,
            *w,
            *h,
            target_width,
            target_height,
            vae_grid,
        )?;
        let vae_rgb = if vw == *w && vh == *h {
            rgb.clone()
        } else {
            resize_cover_crop_rgb8(
                rgb,
                *w as usize,
                *h as usize,
                vw as usize,
                vh as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| AuthorError::InvalidOp {
                op: "resize_cover_crop_rgb8".into(),
                detail: e.to_string(),
            })?
        };
        ref_vae_resized.push((vw, vh, vae_rgb));
    }

    // 2. Encode Qwen3-VL-4B [12, 18, 24, 30] + FinalNorm -> GPU FP32 `TextConnector` -> on-device `token_refiner`!
    let mut media_items = Vec::with_capacity(ref_decoded.len());
    for (w, h, rgb) in &ref_decoded {
        let (vw, vh) = if *w >= PH3_IMAGE_GRID && *h >= PH3_IMAGE_GRID {
            size_at_area(*w, *h, PH3_IMAGE_VISION_PIXELS).map_err(|e| AuthorError::InvalidOp {
                op: "size_at_area".into(),
                detail: e.to_string(),
            })?
        } else {
            (*w, *h)
        };
        let resized = if vw == *w && vh == *h {
            rgb.clone()
        } else {
            resize_cover_crop_rgb8(
                rgb,
                *w as usize,
                *h as usize,
                vw as usize,
                vh as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| AuthorError::InvalidOp {
                op: "resize_cover_crop_rgb8".into(),
                detail: e.to_string(),
            })?
        };
        let handle = req.register_image_rgb8(vw, vh, resized)?;
        media_items.push(Media::Image(handle));
    }
    let formatted_prompt =
        format_ph3_preformatted_prompt(&layout.prompt, media_items.len(), is_edit_target);
    let taps = Taps::new(
        vec![
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[0] as u32),
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[1] as u32),
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[2] as u32),
            Tap::BlockOut(PH3_IMAGE_TEXT_LAYERS[3] as u32),
            Tap::FinalNorm,
        ],
        LayerPack::Concat,
    );
    let te_spec = TextEncode::raw(&strassen_llm::qwen3_vl::MODEL, &formatted_prompt)
        .with_media(&media_items)
        .with_taps(taps)
        .with_special(false, true);
    let encoded_text = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
    let seq_len = encoded_text.meta.token_count;
    let hidden_last = encoded_text.hidden.shape().last().copied().unwrap_or(0);
    if hidden_last != expected_conn_in {
        return Err(AuthorError::InvalidShape {
            op: "p_h3_image::encode_text".into(),
            detail: format!("Qwen3-VL hidden_dim {hidden_last} != TextConnector input_dim {expected_conn_in}"),
        });
    }
    let text_tags: Vec<u8> = encoded_text
        .meta
        .kinds
        .iter()
        .map(|k| if matches!(k, TokenKind::Vision) { 0u8 } else { 1u8 })
        .collect();
    let raw_host = req.readback(&encoded_text.hidden).await?;
    let raw_bf16 = if raw_host.dtype() == DType::Bf16 {
        raw_host.bytes().to_vec()
    } else {
        let f32s = raw_host.to_f32()?;
        HostTensor::from_f32_as(&f32s, raw_host.shape().to_vec(), DType::Bf16)?
            .bytes()
            .to_vec()
    };
    let projected_f32 = meta
        .connector
        .forward_concat_bf16(req, PH3_TEXT_CONNECTOR_SLOT, &raw_bf16, seq_len)
        .await
        .map_err(|e| e.into_author_error("text_connector"))?;
    if req.tap_enabled() {
        req.tap_host_f32(
            TAP_PH3_TEXT_HIDDEN,
            None,
            vec![seq_len, dit_cfg.text_dim as usize],
            &projected_f32,
        );
    }

    let text_in = req
        .import(HostTensor::from_f32_as(
            &projected_f32,
            vec![seq_len, dit_cfg.text_dim as usize],
            DType::Bf16,
        )?)
        .await?;
    let refined_text = req
        .compute(&text_in, |ops, x| forward_h3_token_refiner(ops, dit_cfg, x))
        .await?;

    // 3. Encode reference / upscale picture(s) via `H3VaeEncoder` on the SAME unified Request!
    let (ref_latents_owned, ref_grids) = if ref_vae_resized.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        req.stage("encoding reference images");
        let mut lats = Vec::with_capacity(ref_vae_resized.len());
        let mut grids = Vec::with_capacity(ref_vae_resized.len());
        for (vw, vh, rgb) in &ref_vae_resized {
            let (vals, sh) = encode_ph3_picture_rgb8(
                req,
                VAE_ENCODER_SLOT,
                &meta.enc_cfg,
                rgb,
                *vw as usize,
                *vh as usize,
                meta.vae_encoder_dtype,
                true,
            )
            .await
            .map_err(|e| e.into_author_error("ph3_ref_encode"))?;
            grids.push((sh[3] as u32, sh[4] as u32));
            lats.push((sh[3] as u32, sh[4] as u32, vals));
        }
        (lats, grids)
    };

    // 4. Resolve upscale `first_step` + hoisted AdaLN tables (`Full` via `.reusable()` over ALL
    //    `all_timesteps` 0..PH3_IMAGE_STEPS so warm upscale -> generate never misses step 0!).
    let first_step = if layout.upscale {
        ph3_upscale_first_step(layout.denoise).map_err(|e| AuthorError::InvalidOp {
            op: "ph3_upscale_first_step".into(),
            detail: e.to_string(),
        })?
    } else {
        0
    };
    let upscale_start = (layout.upscale && first_step > 0).then(|| ref_latents_owned[0].2.as_slice());
    let all_timesteps = ph3_image_timesteps();
    let steps_per_img = (PH3_IMAGE_STEPS - first_step).max(1);

    let adaln_source = match meta.static_adaln_source.as_ref() {
        Some(src) => src.clone(),
        None => {
            let mut req_t = Vec::new();
            let mut req_pairs = Vec::new();
            for &t in &all_timesteps {
                let ref_t = t.max(PH3_IMAGE_NOISE_AUG);
                req_t.push(t);
                req_t.push(ref_t);
                req_pairs.push((t, H3_VIDEO_TAG));
                req_pairs.push((t, H3_TEXT_TAG));
                req_pairs.push((t, H3_AUDIO_TAG));
                req_pairs.push((ref_t, H3_VIDEO_TAG));
            }
            let pre = PrecomputedAdalnTables::compute_on_request(
                req,
                "model",
                dit_cfg,
                &req_t,
                &req_pairs,
                DType::Bf16,
            )
            .await?;
            H3AdalnSource::Precomputed(pre)
        }
    };

    let packed_layout =
        build_ph3_image_packed_layout(&text_tags, &ref_grids, target_lat_h, target_lat_w).map_err(
            |e| AuthorError::InvalidOp {
                op: "build_ph3_image_packed_layout".into(),
                detail: e.to_string(),
            },
        )?;
    let (cos_f32, sin_f32) = build_h3_rope_tables(
        &packed_layout.position_ids,
        dit_cfg.rope_freq_dim,
        dit_cfg.rope_theta,
    );
    let half = dit_cfg.rotary_dim() as usize / 2;
    let h_dim = dit_cfg.hidden_size as usize;
    let attn_policy = resolve_h3_image_attention_policy_for_lane(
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
        PH3_IMAGE_I2I_NOISE_DOMAIN,
        &ref_digests,
    );
    let mut rng = DeterministicNormalRng::new(effective_seed);
    let draws = draw_ph3_image_rng(&mut rng, &ref_grids, target_lat_h, target_lat_w).map_err(
        |e| AuthorError::InvalidOp {
            op: "draw_ph3_image_rng".into(),
            detail: e.to_string(),
        },
    )?;
    let ref_slices: Vec<(u32, u32, &[f32])> = ref_latents_owned
        .iter()
        .map(|(h, w, v)| (*h, *w, v.as_slice()))
        .collect();
    let ref_noise_slices: Vec<(u32, u32, &[f32])> = draws
        .reference_noise
        .iter()
        .map(|(h, w, v)| (*h, *w, v.as_slice()))
        .collect();
    let (packed_video, cond_rows) = pack_ph3_image_latents(
        &ref_slices,
        &ref_noise_slices,
        &draws.target_noise,
        upscale_start,
        first_step,
        target_lat_h,
        target_lat_w,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "pack_ph3_image_latents".into(),
        detail: e.to_string(),
    })?;
    let patch_dim = dit_cfg.video_patch_dim() as usize;
    let (cond_rows_f32, tgt_rows_f32) = packed_video.split_at(cond_rows * patch_dim);

    // Build packed segments matching `[text (tag runs) | cond? | audio(4) | target_image]`.
    let mut segments = Vec::new();
    for (idx, &tag) in packed_layout.token_tags[..seq_len].iter().enumerate() {
        if let Some(last) = segments
            .last_mut()
            .filter(|s: &&mut H3PackedSegment| s.tag == tag && s.start + s.len == idx)
        {
            last.len += 1;
        } else {
            segments.push(H3PackedSegment {
                start: idx,
                len: 1,
                t_slot: 0,
                tag,
            });
        }
    }
    if cond_rows > 0 {
        segments.push(H3PackedSegment {
            start: seq_len,
            len: cond_rows,
            t_slot: 2,
            tag: H3_VIDEO_TAG,
        });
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

    let mut step_adalns = Vec::with_capacity(steps_per_img);
    for &t in &all_timesteps[first_step..PH3_IMAGE_STEPS] {
        let slot_ts = [t, t, t.max(PH3_IMAGE_NOISE_AUG)];
        step_adalns.push(
            adaln_source
                .pack_step_tensors(
                    dit_cfg.num_layers,
                    h_dim,
                    &segments,
                    &slot_ts,
                    &[t, t],
                    DType::Bf16,
                )
                .map_err(|e| AuthorError::InvalidOp {
                    op: "pack_step_tensors".into(),
                    detail: e.to_string(),
                })?,
        );
    }

    // 5. Run on-device coupled `(target_video, dummy_audio)` denoising loop!
    req.stage("denoising");
    let cond_dev = if cond_rows > 0 {
        Some(
            req.import(HostTensor::from_f32(
                cond_rows_f32,
                vec![cond_rows, patch_dim],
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
    let init_v = req
        .import(HostTensor::from_f32(
            tgt_rows_f32,
            vec![packed_layout.target_rows, patch_dim],
        )?)
        .await?;
    let init_a = req
        .import(HostTensor::from_f32(
            &draws.dummy_audio_noise,
            vec![PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_AUDIO_DIM],
        )?)
        .await?;
    let mut state = req.state((init_v, init_a)).await?;

    let sigs = ph3_image_sigmas_f32();
    let total_steps = step_adalns.len();
    for (rel_idx, (blk_ad, nm_ad)) in step_adalns.into_iter().enumerate() {
        req.check_cancelled()?;
        let abs_idx = first_step + rel_idx;
        let dt = sigs[abs_idx] - sigs[abs_idx + 1];
        let ad_dev = req.import(blk_ad).await?;
        let nm_dev = req.import(nm_ad).await?;
        let spec = H3VideoDitStepSpec {
            blocks: H3DitBlockSpec {
                segments: segments.clone(),
                step_idx: rel_idx,
                total_steps,
                global_seq_len: packed_layout.total_tokens,
                protected_prefix: seq_len + cond_rows,
                attn_policy: attn_policy.clone(),
                outlier_key_blocks: meta.outlier_key_blocks.clone(),
                sequence_parallel: false,
                ff_stripes: 1,
                fold_norm_weights: false,
            },
            text_len: seq_len,
            cond_video_len: cond_rows,
            audio_len: PH3_IMAGE_DUMMY_AUDIO_ROWS,
            target_video_len: packed_layout.target_rows,
        };
        let step_in = (
            (cond_dev.as_ref(), &refined_text, &ad_dev, &nm_dev),
            (&cos_dev, &sin_dev, dt, dt),
        );
        req.advance(
            &mut state,
            &step_in,
            |ops, (v_x, a_x), ((cd, txt, ad, nm), (c, s_t, dtv, dta))| {
                forward_h3_video_dit_step(
                    ops, dit_cfg, &spec, v_x, a_x, cd, Some(txt), ad, nm, c, s_t, dtv, dta, None,
                )
            },
        )
        .await?;
        req.progress(rel_idx + 1, total_steps, "denoising");
        req.maybe_yield(rel_idx, total_steps)?;
    }

    let (final_v, _discarded_audio) = state.finish();
    let denoised_rows = req.readback(&final_v).await?.to_f32()?;
    req.check_cancelled()?;

    let latent_5d = unpatchify_h3_image_rows(&denoised_rows, target_lat_h, target_lat_w).map_err(
        |e| AuthorError::InvalidOp {
            op: "unpatchify_h3_image_rows".into(),
            detail: e.to_string(),
        },
    )?;
    if req.tap_enabled() {
        let sample: Vec<f32> = denoised_rows.iter().copied().take(4096).collect();
        req.tap_host_f32(
            TAP_PH3_LATENT_FINAL,
            Some(steps_per_img),
            vec![denoised_rows.len()],
            &sample,
        );
    }

    // 6. Post-denoise `H3ViTDecoder(PH3Image3d)` 256×256 tiled decode with headroom relief + typed OOM retry.
    req.stage_phase("decoding", "peak_decode");
    let vae_headroom = ph3_vae_decode_headroom_bytes(target_width, target_height);
    let free_vram = req.free_vram_bytes();
    if free_vram > 0 && free_vram < vae_headroom {
        req.relieve_vram_for_decode(vae_headroom, false);
    }
    let shape_5d = [
        1usize,
        dit_cfg.in_channels as usize,
        1,
        target_lat_h as usize,
        target_lat_w as usize,
    ];
    let cur_free = req.free_vram_bytes();
    let chunk = match decode_h3_vit_image_rgb8(
        req,
        VAE_DECODER_SLOT,
        &meta.dec_cfg,
        &latent_5d,
        shape_5d.as_slice(),
        meta.vae_decoder_dtype,
        true,
        cur_free,
    )
    .await
    .map_err(|e| e.into_author_error("ph3_vae_decode"))
    {
        Ok(c) => c,
        Err(err) if err.is_oom() && req.check_cancelled().is_ok() => {
            req.relieve_vram_for_decode(vae_headroom, true);
            let retry_free = req.free_vram_bytes();
            decode_h3_vit_image_rgb8(
                req,
                VAE_DECODER_SLOT,
                &meta.dec_cfg,
                &latent_5d,
                shape_5d.as_slice(),
                meta.vae_decoder_dtype,
                true,
                retry_free,
            )
            .await
            .map_err(|e| e.into_author_error("ph3_vae_decode"))?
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
            TAP_PH3_OUTPUT,
            None,
            vec![out_h as usize, out_w as usize, 3],
            &sample,
        );
    }

    req.set_output_meta("steps", json!(steps_per_img));
    let encode_cfg = match norm_view.output_format {
        ImageFormat::Png => ImageEncode::png(),
        ImageFormat::Webp | ImageFormat::Jpeg => ImageEncode::webp(),
    };
    req.image_from_host(HostImage::from_rgb8(out_w, out_h, rgb)?, &encode_cfg)
        .await
}

// ============================================================================
// Declarative `EntrypointPackage` (`p_h3_image_package()`)
// ============================================================================

fn wire_fields_ph3(entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
    match entrypoint {
        "" | "generate" | "image" => Some(PH3ImageGenerateInputs::FIELDS),
        "upscale" => Some(UpscaleInput::FIELDS),
        _ => None,
    }
}

fn prepare_ph3(
    entrypoint: &str,
    payload: Value,
    meta: &PrepareMeta,
    staged: Option<&StagedInputs>,
) -> ModelResult<EntrypointPrepareHints> {
    let ep_lower = entrypoint.trim().to_ascii_lowercase();
    let canonical_ep = match ep_lower.as_str() {
        "" | "generate" | "image" => "generate",
        "upscale" => "upscale",
        _ => {
            return Err(ModelError::InvalidInput(format!(
                "unsupported entrypoint `{entrypoint}`"
            )));
        }
    };
    let norm_payload = normalize_request_for_spec(&PH3_IMAGE_SPEC, canonical_ep, payload)?;
    let mut req = match canonical_ep {
        "upscale" => normalize_upscale_inputs(UpscaleInput::from_wire_value(norm_payload.clone())?)?,
        _ => normalize_generate_inputs(PH3ImageGenerateInputs::from_wire_value(
            norm_payload.clone(),
        )?)?,
    };
    let mut resolved_refs = Vec::new();
    let mut bound_refs = Vec::new();
    if let Some(staged_in) = staged {
        for r in &mut req.references {
            r.media.resolve("references", MediaKind::Image, staged_in)?;
        }
        let (rr, br) = resolve_prepared_image_refs(&req.references)?;
        resolved_refs = rr;
        bound_refs = br;
    }

    let mut features = req.summary_features();
    features.insert("block_count".into(), Value::from(meta.block_count));
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    // Preserves `#5293` `/32` reference-token estimate fix!
    let geometry = Some(
        DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(128)
            .with_reference_tokens(estimate_reference_tokens(
                req.width,
                req.height,
                req.references.len() as u32,
            )),
    );

    let layout = ResolvedPH3ImageLayout {
        prompt: req.prompt.clone(),
        width: req.width,
        height: req.height,
        explicit_dimensions: req.explicit_dimensions,
        megapixels: req.megapixels,
        aspect_ratio: req.aspect_ratio.clone(),
        references: resolved_refs,
        has_edit_target: req.has_edit_target,
        edit_frame: req.edit_frame.map(Into::into),
        upscale: req.upscale,
        denoise: req.denoise,
        seed: req.seed,
        output_format: match req.output_format {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::Webp => "webp",
        }
        .to_owned(),
    };
    let encoded_prompt = ph3_encoded_prompt(
        &req.prompt,
        (req.has_edit_target || req.upscale) && !req.references.is_empty(),
    );

    let mut hints = EntrypointPrepareHints::new(canonical_ep, norm_payload);
    hints.features = features;
    hints.geometry = geometry;
    hints.steps_hint = req.planned_steps();
    hints.resolved_slot_configs.insert(
        PH3_LAYOUT_SLOT.into(),
        serde_json::to_value(&layout).map_err(|e| ModelError::Execution(e.to_string()))?,
    );
    hints.output_meta.prompt = encoded_prompt;
    hints.output_meta.width = req.width;
    hints.output_meta.height = req.height;
    hints.output_meta.seed = req.seed;
    hints.output_meta.format = req.output_format;
    hints.output_meta.single_image_result = true;
    hints.output_meta.references = bound_refs;
    Ok(hints)
}

fn mount_ph3_slots(
    _engine: &Arc<strassen::Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    _slot_configs: &mut BTreeMap<String, Value>,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let primary_ck = weights.require_checkpoint("transformer")?;
    let (conn_ck, conn_name, vae_ck, vae_comp_name) =
        resolve_p_h3_image_components_from_weights(weights)?;
    let dit_comp = primary_ck
        .component("transformer")
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut dit_cfg = MinimaxH3Config::from_component(dit_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let dit_lane = dominant_quant_lane_of_component(dit_comp);
    if let Some(needs) = h3_trunk_need_set(primary_ck, "transformer")? {
        prefetch_checkpoint_needs(primary_ck, &needs)?;
        dit_cfg.modulation = MinimaxH3Modulation::AdalnPruned;
    }
    let adaln_tables = load_base_adaln_tables_from_checkpoint(primary_ck, "transformer", &dit_cfg)?;
    if dit_cfg.modulation == MinimaxH3Modulation::AdalnPruned && adaln_tables.is_none() {
        return Err(ModelError::Weights(
            "p-h3-image AdaLN-pruned checkpoint missing baked AdaLN tables".into(),
        ));
    }
    let vae_comp = vae_ck
        .component(vae_comp_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let dec_cfg = H3ViTDecoderConfig::from_component(vae_comp, H3DecoderMode::PH3Image3d)
        .map_err(|e| ModelError::InvalidInput(format!("p-h3-image VAE config: {e}")))?;
    let conn_comp = conn_ck
        .component(&conn_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let _ = TextConnectorConfig::from_component(conn_comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    // Mount ALL 4 slots onto ONE unified `CheckpointWeightStore` (0 bytes GPU VRAM at mount!).
    mount_h3_dit_on_store(store, "model", Arc::clone(primary_ck), "transformer")?;
    let connector = TextConnector::mount_on_store(store, PH3_TEXT_CONNECTOR_SLOT, conn_ck, &conn_name)
        .map_err(|e| ModelError::Weights(format!("p-h3-image TextConnector mount: {e}")))?;
    let vae_encoder_dtype =
        mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, Arc::clone(&vae_ck), vae_comp_name)
            .map_err(|e| ModelError::Weights(format!("mount p-h3 vae_encoder: {e}")))?;
    let vae_decoder_dtype =
        mount_h3_vae_on_store(store, VAE_DECODER_SLOT, vae_ck, vae_comp_name)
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

    Ok(EntrypointMountPlan {
        default_slot: "model".into(),
        slots: vec![EntrypointSlotMount {
            slot_name: "model".into(),
            weight_slot: "transformer".into(),
            fallback_weight_slots: vec!["model".into()],
            required: true,
            kind: SlotMountKind::Custom {
                mount: Arc::new(mount_ph3_slots),
            },
        }],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![
            "model".into(),
            PH3_TEXT_CONNECTOR_SLOT.into(),
            VAE_ENCODER_SLOT.into(),
            VAE_DECODER_SLOT.into(),
            TE_SLOT.into(),
        ],
        warm_key,
        primary_quant_slot: Some(("transformer".into(), Some("transformer".into()))),
        text_encode_template: Some(
            TextEncodeRequest::new("", 0)
                .with_qwen3vl_mode("preformatted")
                .with_layer_indices(layers)
                .with_hf_hidden_state_index(false)
                .with_include_final_norm(true)
                .with_concat_layers(true)
                .with_chat_template_tokens(false, true),
        ),
        concurrent_llm_worker: false,
    })
}

/// Declarative pure `#[entrypoint]` package for **P-H3-Image** (`_/p-h3-image`).
pub fn p_h3_image_package() -> EntrypointPackage {
    EntrypointPackage {
        spec: &PH3_IMAGE_SPEC,
        companion_specs: &[],
        companion_slots: &[],
        entrypoints: &[&GENERATE_REGISTRATION, &UPSCALE_REGISTRATION],
        workload: Some(ModelWorkload::ImageDit),
        resolve_alias: None,
        wire_fields: Some(wire_fields_ph3),
        prepare: prepare_ph3,
        mount_plan: Some(ph3_mount_plan),
        validate_before_load: None,
        is_excluded_adapter_slot: None,
        resolve_request_adapters: None,
    }
}
