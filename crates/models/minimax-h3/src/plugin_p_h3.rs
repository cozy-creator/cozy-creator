//! [`ModelPlugin`] implementation for **P-H3-Image** (`_/p-h3-image`) on the unified
//! Strassen Developer API (`HostAuthorSession` + `Ops<'g>` + `Request<'r>`).
//!
//! Preserves BOTH lazy `H3VaeEncoder` (refs/upscale only) AND lazy post-denoise
//! `H3ViTDecoder(PH3Image3d)`, plus the `/32` reference-token estimate fix (`#5293`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use cozy_model_catalog::models::p_h3_image::{SPEC as PH3_IMAGE_SPEC, UpscaleInput};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, InputFieldSpec, MediaKind, ModelInputs, ModelOutput, ModelSpec,
    OutputArtifact, PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::adapter::{InferenceProfile, LoraSet};
use strassen::author::CheckpointWeightStore;
use strassen::engine::Engine;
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
use strassen_model::{
    HostAuthorSession, ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta,
    PreparedInvocation, Result as ModelResult, RunCtx, TextEncodeRefMedia, TextEncodeRequest,
    TextEncodeRgbImage, WarmSessionKeySpec, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::checkpoints::{
    dominant_quant_lane_of_component, encode_rgb8_image, estimate_reference_tokens,
    h3_trunk_need_set, is_vram_oom_error, load_base_adaln_tables_from_checkpoint,
    mount_h3_dit_on_store, mount_h3_vae_on_store, prefetch_checkpoint_needs,
    resolve_h3_image_attention_policy_for_lane,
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
    PreparedImageReference, convert_edit_frame, decode_references, parse_prompt_references,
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

pub const TAP_PH3_TEXT_HIDDEN: &str = "text.hidden";
pub const TAP_PH3_LATENT_FINAL: &str = "latent.final";
pub const TAP_PH3_OUTPUT: &str = "image";

pub use cozy_model_catalog::models::p_h3_image::GenerateInput as PH3ImageGenerateInputs;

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
                return Err(ModelError::InvalidInput(format!("`denoise` ({d}) must be in (0.0, 1.0]")));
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
    let aspect_ratio = aspect_ratio_opt.map(|ar| ar.as_str().trim().to_owned()).filter(|s| !s.is_empty());
    let (aw, ah) = match aspect_ratio.as_deref() {
        Some(ar) => strassen_media::aspect::parse_aspect_pair(ar).map_err(|e| ModelError::InvalidInput(e.to_string()))?,
        None => (1.0, 1.0),
    };
    let (width, height) = canonical.snap_canvas(aw, ah, megapixels).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let (raw_prompt, prompt_refs, prompt_edit) = parse_prompt_references(active_prompt, PH3_IMAGE_MAX_PICTURES, "p-h3-image")?;
    let prompt_text = if upscale && raw_prompt.trim().is_empty() {
        PH3_IMAGE_UPSCALE_PROMPT.trim().to_owned()
    } else {
        raw_prompt
    };
    let (references, found_edit) = if let Some(img) = required_upscale_image {
        (vec![PreparedImageReference { media: img, is_edit: false }], false)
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

fn normalize_generate_inputs(inputs: PH3ImageGenerateInputs) -> ModelResult<NormalizedPH3ImageRequest> {
    let f = inputs.into_fields();
    build_normalized_ph3(false, f.prompt, None, f.aspect_ratio, f.megapixels, None, f.seed, f.edit_frame)
}

fn normalize_upscale_inputs(inputs: UpscaleInput) -> ModelResult<NormalizedPH3ImageRequest> {
    let f = inputs.into_fields();
    build_normalized_ph3(true, PromptInput::default(), Some(f.image), None, Some(f.megapixels), Some(f.denoise), f.seed, None)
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
    if pixels <= mp1 { 1024 * MIB }
    else if pixels <= mp2 { 1024 * MIB + (512 * MIB) * (pixels - mp1) / (mp2 - mp1) }
    else if pixels < mp8 { 1536 * MIB + (2560 * MIB) * (pixels - mp2) / (mp8 - mp2) }
    else { 4096 * MIB }
}

pub fn apply_explicit_ph3_image_edit_frame(
    req: &NormalizedPH3ImageRequest,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    target_width: u32,
    target_height: u32,
) -> strassen::Result<Option<Vec<u8>>> {
    if req.upscale { return Ok(None); }
    let Some(frame) = req.edit_frame else { return Ok(None); };
    let mut mask = None;
    if let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
        && (!frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, target_width, target_height))
    {
        let p = prepare_edit_frame(rgb0, *w0, *h0, &frame, target_width, target_height).map_err(Error::Config)?;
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
    let primary_ck = weights.checkpoint("transformer")
        .ok_or_else(|| Error::Weights("p-h3-image missing primary `transformer` checkpoint".into()))?;
    let find_tc = |ck: &Arc<Checkpoint>| {
        if let Some(c) = ck.header().component("text_connector") && looks_like_ph3_text_connector_component(c) {
            return Some(c.name.clone());
        }
        ck.header().components().iter().find(|c| looks_like_ph3_text_connector_component(c)).map(|c| c.name.clone())
    };
    let (conn_ck, conn_name) = if let Some(tck) = weights.checkpoint("text_connector") {
        let name = find_tc(tck).ok_or_else(|| Error::Config("invalid text_connector component".into()))?;
        (Arc::clone(tck), name)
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
        .regime(&ExecutionRegime::new(if upscale { "ph3_upscale" } else { "ph3_gen" }))
        .lora_epoch(lora_epoch)
        .scratch_gen(scratch_gen)
        .build()
}

/// Resident warm [`ModelSession`] for `p-h3-image` backed by dual [`HostAuthorSession`]s:
/// `host` keeps pinned 50-block DiT weights warm across requests, while `aux_host` runs
/// `TextConnector`, `token_refiner`, `H3VaeEncoder`, and `H3ViTDecoder(PH3Image3d)`.
pub struct PH3ImageSession {
    pub host: HostAuthorSession,
    pub aux_host: HostAuthorSession,
    pub dit_cfg: MinimaxH3Config,
    pub enc_cfg: H3VaeEncoderConfig,
    pub dec_cfg: H3ViTDecoderConfig,
    pub connector: TextConnector,
    pub dit_lane: QuantLane,
    pub adaln_source: Option<H3AdalnSource>,
    pub outlier_key_blocks: Vec<bool>,
    pub vae_encoder_dtype: Option<DType>,
    pub vae_decoder_dtype: Option<DType>,
}

impl ModelSession for PH3ImageSession {
    fn engines(&self) -> Vec<Arc<Engine>> { vec![Arc::clone(self.host.engine())] }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> ModelResult<()> {
        // Use host `sync_loras` so `run_request_with` never applies a duplicate LoRA overlay on
        // warm sessions (`#5415` review #1), and clear cached Precomputed AdaLN tables (`#5415` #4).
        let changed = self.host.sync_loras(&loras)?;
        if changed {
            if matches!(self.adaln_source, Some(H3AdalnSource::Precomputed(_))) {
                self.adaln_source = None;
            }
            self.aux_host.rebind_weights();
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.host.drain_for_yield();
        self.aux_host.drain_all_for_release();
    }

    fn demote(&mut self) {
        self.host.drain_all_for_release();
        self.aux_host.drain_all_for_release();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any { self }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PH3ImagePlugin;

impl PH3ImagePlugin {
    pub const fn new() -> Self { Self }

    fn run_normalized(&self, ctx: &mut RunCtx<'_>, req: NormalizedPH3ImageRequest) -> ModelResult<ModelOutput> {
        if req.upscale && req.references.is_empty() {
            return Err(ModelError::InvalidInput("p-h3-image `upscale` requires Picture 1".into()));
        }
        let (dit_cfg, enc_cfg, dec_cfg, dit_lane, ratio, engine, expected_conn_in, outliers) = {
            let s = ctx.session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<PH3ImageSession>())
                .ok_or_else(|| ModelError::Execution("expected PH3ImageSession".into()))?;
            if s.connector.config.out_channels != s.dit_cfg.text_dim as usize {
                return Err(ModelError::InvalidInput("TextConnector out_channels != H3 DiT text_dim".into()));
            }
            (
                s.dit_cfg.clone(), s.enc_cfg.clone(), s.dec_cfg.clone(), s.dit_lane,
                s.dec_cfg.patch_size_s as u32, Arc::clone(s.host.engine()),
                s.connector.config.input_dim(), s.outlier_key_blocks.clone(),
            )
        };
        let vae_grid = ratio * 2;

        // 1. Decode staged reference pictures & resolve canvas / edit_frame.
        let (mut ref_decoded, bound_refs) = decode_references(&req.references)?;
        let (target_width, target_height) = resolve_ph3_target_canvas(&req, ref_decoded.first().map(|&(w, h, _)| (w, h)), vae_grid)?;
        let picture1_dims = ref_decoded.first().map(|(w, h, _)| (*w, *h));
        let outpaint_mask = apply_explicit_ph3_image_edit_frame(&req, &mut ref_decoded, target_width, target_height)?;
        let paste_allowed = match (req.edit_frame, picture1_dims) {
            (Some(frame), Some((w, h))) if !req.upscale => {
                outpaint_paste_allowed(outpaint_mask.as_deref(), &frame, w, h, target_width, target_height)
            }
            _ => false,
        };
        let raw_edit_source = if paste_allowed {
            ref_decoded.first().map(|(w, h, rgb)| SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone())).transpose().map_err(ModelError::Media)?
        } else {
            None
        };
        if ctx.is_cancelled() { return Err(ModelError::Cancelled); }

        let is_edit_target = req.has_edit_target || req.upscale;
        let encoded_prompt = ph3_encoded_prompt(&req.prompt, is_edit_target && !ref_decoded.is_empty());
        let (target_lat_h, target_lat_w) = (target_height / ratio, target_width / ratio);
        if target_lat_h == 0 || target_lat_w == 0 || !target_lat_h.is_multiple_of(2) || !target_lat_w.is_multiple_of(2) {
            return Err(ModelError::InvalidInput("target latent grid must be positive even".into()));
        }

        let mut ref_vae_resized = Vec::with_capacity(ref_decoded.len());
        for (idx, (w, h, rgb)) in ref_decoded.iter().enumerate() {
            let (vw, vh) = resolve_ph3_reference_vae_size(req.upscale, idx, *w, *h, target_width, target_height, vae_grid)?;
            let vae_rgb = if vw == *w && vh == *h {
                rgb.clone()
            } else {
                resize_cover_crop_rgb8(rgb, *w as usize, *h as usize, vw as usize, vh as usize, RoundingMode::HalfAwayFromZero)
                    .map_err(ModelError::Media)?
            };
            ref_vae_resized.push((vw, vh, vae_rgb));
        }

        // 2. Encode Qwen3-VL-4B [12, 18, 24, 30] + FinalNorm -> GPU FP32 `TextConnector`.
        let mut te_refs = Vec::with_capacity(ref_decoded.len());
        for (w, h, rgb) in &ref_decoded {
            let (vw, vh) = if *w >= PH3_IMAGE_GRID && *h >= PH3_IMAGE_GRID {
                size_at_area(*w, *h, PH3_IMAGE_VISION_PIXELS).map_err(|e| ModelError::InvalidInput(e.to_string()))?
            } else { (*w, *h) };
            let resized = if vw == *w && vh == *h { rgb.clone() } else {
                resize_cover_crop_rgb8(rgb, *w as usize, *h as usize, vw as usize, vh as usize, RoundingMode::HalfAwayFromZero)
                    .map_err(ModelError::Media)?
            };
            te_refs.push(TextEncodeRefMedia::Image(TextEncodeRgbImage::new(vw, vh, resized, None)));
        }
        let te_req = p_h3_image_text_encode_request(&req.prompt, te_refs, is_edit_target, Some(expected_conn_in));
        let (raw_text_out, text_tags) = ctx.encode_text_with_tags_staged(&te_req)?;
        let raw_bf16 = raw_text_out.to_bf16_bytes();
        let seq_len = raw_text_out.token_count;
        if raw_text_out.shape.last().copied().unwrap_or(0) != expected_conn_in {
            return Err(ModelError::TextEncoder("Qwen3-VL hidden_dim != TextConnector input_dim".into()));
        }

        let projected_f32: Vec<f32> = ctx.with_session_split(|sess, split_ctx| {
            let s = sess.as_any_mut().downcast_mut::<PH3ImageSession>().expect("session");
            let conn = s.connector.clone();
            let env = (&conn, &raw_bf16, seq_len);
            let out = s.aux_host.run_request_with(split_ctx, 1, &env, |r, (c, buf, sl)| {
                Box::pin(async move {
                    c.forward_concat_bf16(r, PH3_TEXT_CONNECTOR_SLOT, buf, *sl)
                        .await
                        .map_err(|e| e.into_author_error("text_connector"))
                })
            });
            s.aux_host.drain_all_for_release();
            out
        }).expect("session")?;
        if ctx.tap_enabled() {
            ctx.tap_f32(TAP_PH3_TEXT_HIDDEN, None, vec![seq_len, dit_cfg.text_dim as usize], &projected_f32);
        }

        // 3. Lazy-mount `H3VaeEncoder` ONLY when references/upscale are supplied.
        let vae_for_lazy = resolve_p_h3_image_components_from_weights(ctx.weights())
            .ok()
            .map(|(_, _, vck, vcomp)| (vck, vcomp));
        let (ref_latents_owned, ref_grids) = if ref_vae_resized.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            ctx.set_stage("encoding reference images");
            let vae_info = vae_for_lazy.clone();
            ctx.with_session_split(|sess, split_ctx| {
                let s = sess.as_any_mut().downcast_mut::<PH3ImageSession>().expect("session");
                if s.vae_encoder_dtype.is_none() {
                    let (vck, vcomp) = vae_info.ok_or_else(|| ModelError::Weights("missing `vae` for ref encode".into()))?;
                    let t0 = Instant::now();
                    let enc_dt = mount_h3_vae_on_store(s.host.store(), VAE_ENCODER_SLOT, vck, &vcomp)
                        .map_err(|e| ModelError::Execution(format!("mount vae_encoder: {e}")))?;
                    s.vae_encoder_dtype = Some(enc_dt);
                    s.aux_host.rebind_weights();
                    tracing::info!(load_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0), "p-h3-image lazily mounted H3VaeEncoder");
                }
                let enc_dt = s.vae_encoder_dtype.unwrap_or(DType::Bf16);
                let env = (&ref_vae_resized, &enc_cfg, enc_dt);
                let out = s.aux_host.run_request_with(split_ctx, 1, &env, |r, (refs, ecfg, dt)| {
                    Box::pin(async move {
                        let (mut lats, mut grids) = (Vec::with_capacity(refs.len()), Vec::with_capacity(refs.len()));
                        for (vw, vh, rgb) in *refs {
                            let (vals, sh) = encode_ph3_picture_rgb8(r, VAE_ENCODER_SLOT, ecfg, rgb, *vw as usize, *vh as usize, *dt, true)
                                .await
                                .map_err(|e| e.into_author_error("ph3_ref_encode"))?;
                            grids.push((sh[3] as u32, sh[4] as u32));
                            lats.push((sh[3] as u32, sh[4] as u32, vals));
                        }
                        Ok((lats, grids))
                    })
                });
                s.aux_host.drain_all_for_release();
                out
            }).expect("session")?
        };

        // 4. Resolve upscale `first_step` + hoisted AdaLN tables (`Full` vs `AdalnPruned`).
        let first_step = if req.upscale { ph3_upscale_first_step(req.denoise).map_err(|e| ModelError::InvalidInput(e.to_string()))? } else { 0 };
        let upscale_start = (req.upscale && first_step > 0).then(|| ref_latents_owned[0].2.as_slice());
        let all_timesteps = ph3_image_timesteps();
        let steps_per_img = (PH3_IMAGE_STEPS - first_step).max(1);

        let adaln_source = ctx.with_session_split(|sess, split_ctx| -> ModelResult<H3AdalnSource> {
            let s = sess.as_any_mut().downcast_mut::<PH3ImageSession>().expect("session");
            if let Some(ref src) = s.adaln_source { return Ok(src.clone()); }
            // Always precompute over ALL `all_timesteps` (0..PH3_IMAGE_STEPS) so an `upscale`
            // (with `first_step > 0`) followed by a full `generate` on a warm session never fails
            // with missing precomputed AdaLN entries (`#5415` review #3).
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
            let pre = PrecomputedAdalnTables::compute_on_session(&mut s.aux_host, split_ctx, "model", &s.dit_cfg, &req_t, &req_pairs, DType::Bf16)
                .map_err(|e| e.into_model_error())?;
            let src = H3AdalnSource::Precomputed(pre);
            s.adaln_source = Some(src.clone());
            Ok(src)
        }).expect("session")?;

        let layout = build_ph3_image_packed_layout(&text_tags, &ref_grids, target_lat_h, target_lat_w)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let (cos_f32, sin_f32) = build_h3_rope_tables(&layout.position_ids, dit_cfg.rope_freq_dim, dit_cfg.rope_theta);
        let half = dit_cfg.rotary_dim() as usize / 2;
        let h_dim = dit_cfg.hidden_size as usize;
        let attn_policy = resolve_h3_image_attention_policy_for_lane(engine.arch(), ctx.profile(), ctx.attention_backend(), dit_lane)?;

        let num_images = req.num_images.max(1);
        let mut peak_vram_bytes = 0u64;
        let mut artifacts = Vec::with_capacity(num_images as usize);

        for img_idx in 0..num_images {
            if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let mut rng = DeterministicNormalRng::new(img_seed);
            let draws = draw_ph3_image_rng(&mut rng, &ref_grids, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let ref_slices: Vec<(u32, u32, &[f32])> = ref_latents_owned.iter().map(|(h, w, v)| (*h, *w, v.as_slice())).collect();
            let ref_noise_slices: Vec<(u32, u32, &[f32])> = draws.reference_noise.iter().map(|(h, w, v)| (*h, *w, v.as_slice())).collect();
            let (packed_video, cond_rows) = pack_ph3_image_latents(&ref_slices, &ref_noise_slices, &draws.target_noise, upscale_start, first_step, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
            let patch_dim = dit_cfg.video_patch_dim() as usize;
            let (cond_rows_f32, tgt_rows_f32) = packed_video.split_at(cond_rows * patch_dim);

            // Build packed segments matching `[text (tag runs) | cond? | audio(4) | target_image]`.
            let mut segments = Vec::new();
            for (idx, &tag) in layout.token_tags[..seq_len].iter().enumerate() {
                if let Some(last) = segments.last_mut().filter(|s: &&mut H3PackedSegment| s.tag == tag && s.start + s.len == idx) {
                    last.len += 1;
                } else {
                    segments.push(H3PackedSegment { start: idx, len: 1, t_slot: 0, tag });
                }
            }
            if cond_rows > 0 {
                segments.push(H3PackedSegment { start: seq_len, len: cond_rows, t_slot: 2, tag: H3_VIDEO_TAG });
            }
            segments.push(H3PackedSegment { start: seq_len + cond_rows, len: PH3_IMAGE_DUMMY_AUDIO_ROWS, t_slot: 1, tag: H3_AUDIO_TAG });
            segments.push(H3PackedSegment { start: seq_len + cond_rows + PH3_IMAGE_DUMMY_AUDIO_ROWS, len: layout.target_rows, t_slot: 0, tag: H3_VIDEO_TAG });

            let mut step_adalns = Vec::with_capacity(steps_per_img);
            for s_idx in first_step..PH3_IMAGE_STEPS {
                let t = all_timesteps[s_idx];
                let slot_ts = [t, t, t.max(PH3_IMAGE_NOISE_AUG)];
                step_adalns.push(
                    adaln_source
                        .pack_step_tensors(dit_cfg.num_layers, h_dim, &segments, &slot_ts, &[t, t], DType::Bf16)
                        .map_err(|e| ModelError::Execution(e.to_string()))?,
                );
            }

            let text_host = HostTensor::from_f32_as(&projected_f32, vec![seq_len, dit_cfg.text_dim as usize], DType::Bf16).map_err(|e| ModelError::Execution(e.to_string()))?;
            let cond_host = (cond_rows > 0).then(|| HostTensor::from_f32(cond_rows_f32, vec![cond_rows, patch_dim])).transpose().map_err(|e| ModelError::Execution(e.to_string()))?;
            let tgt_host = HostTensor::from_f32(tgt_rows_f32, vec![layout.target_rows, patch_dim]).map_err(|e| ModelError::Execution(e.to_string()))?;
            let aud_host = HostTensor::from_f32(&draws.dummy_audio_noise, vec![PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_AUDIO_DIM]).map_err(|e| ModelError::Execution(e.to_string()))?;
            let cos_host = HostTensor::from_f32(&cos_f32, vec![layout.total_tokens, half]).map_err(|e| ModelError::Execution(e.to_string()))?;
            let sin_host = HostTensor::from_f32(&sin_f32, vec![layout.total_tokens, half]).map_err(|e| ModelError::Execution(e.to_string()))?;

            let refined_text_host: HostTensor = ctx.with_session_split(|sess, split_ctx| {
                let s = sess.as_any_mut().downcast_mut::<PH3ImageSession>().expect("session");
                let env = (&dit_cfg, &text_host);
                let out = s.aux_host.run_request_with(split_ctx, 1, &env, |r, (dcfg, th)| {
                    Box::pin(async move {
                        let text_in = r.import((*th).clone()).await?;
                        let refined = r.compute(&text_in, |ops, x| forward_h3_token_refiner(ops, dcfg, x)).await?;
                        r.readback(&refined).await
                    })
                });
                s.aux_host.drain_all_for_release();
                out
            }).expect("session")?;

            // 5. Run on-device coupled `(target_video, dummy_audio)` denoising loop!
            ctx.set_stage("denoising");
            let denoise_env = (
                &dit_cfg, &segments, &attn_policy, &outliers, &refined_text_host, &cond_host, &tgt_host,
                &aud_host, &cos_host, &sin_host, &step_adalns, first_step, seq_len, cond_rows,
                layout.target_rows, layout.total_tokens,
            );
            let denoised_rows: Vec<f32> = ctx.with_session_split(|sess, split_ctx| {
                let s = sess.as_any_mut().downcast_mut::<PH3ImageSession>().expect("session");
                let _yield_guard = strassen_model::enter_sampler_yield_scope(split_ctx);
                s.host.run_request_with(split_ctx, steps_per_img, &denoise_env, |r, env| {
                    Box::pin(async move {
                        let (dcfg, segs, apol, outs, th, ch, tgh, ah, cosh, sinh, adalns, fstep, t_len, c_len, tgt_len, total_tok) = *env;
                        let refined_text = r.import(th.clone()).await?;
                        let cond_dev = match ch { Some(c) => Some(r.import(c.clone()).await?), None => None };
                        let cos_dev = r.import(cosh.clone()).await?;
                        let sin_dev = r.import(sinh.clone()).await?;
                        let init_v = r.import(tgh.clone()).await?;
                        let init_a = r.import(ah.clone()).await?;
                        let mut state = r.state((init_v, init_a)).await?;

                        let sigs = ph3_image_sigmas_f32();
                        for (rel_idx, (blk_ad, nm_ad)) in adalns.iter().enumerate() {
                            r.check_cancelled()?;
                            let abs_idx = fstep + rel_idx;
                            let dt = sigs[abs_idx] - sigs[abs_idx + 1];
                            let ad_dev = r.import(blk_ad.clone()).await?;
                            let nm_dev = r.import(nm_ad.clone()).await?;
                            let spec = H3VideoDitStepSpec {
                                blocks: H3DitBlockSpec {
                                    segments: segs.clone(),
                                    step_idx: rel_idx,
                                    total_steps: adalns.len(),
                                    global_seq_len: total_tok,
                                    protected_prefix: t_len + c_len,
                                    attn_policy: apol.clone(),
                                    outlier_key_blocks: outs.clone(),
                                    sequence_parallel: false,
                                    ff_stripes: 1,
                                    fold_norm_weights: false,
                                },
                                text_len: t_len,
                                cond_video_len: c_len,
                                audio_len: PH3_IMAGE_DUMMY_AUDIO_ROWS,
                                target_video_len: tgt_len,
                            };
                            let step_in = (
                                (cond_dev.as_ref(), &refined_text, &ad_dev, &nm_dev),
                                (&cos_dev, &sin_dev, dt, dt),
                            );
                            r.advance(&mut state, &step_in, |ops, (v_x, a_x), ((cd, txt, ad, nm), (c, s_t, dtv, dta))| {
                                forward_h3_video_dit_step(ops, dcfg, &spec, v_x, a_x, cd, Some(txt), ad, nm, c, s_t, dtv, dta, None)
                            }).await?;
                            r.progress(rel_idx + 1, adalns.len(), "denoising");
                            r.maybe_yield(rel_idx, adalns.len())?;
                        }
                        let (final_v, _discarded_audio) = state.finish();
                        r.readback(&final_v).await?.to_f32()
                    })
                })
            }).expect("session")?;
            if let Some((used, _)) = engine.mem_info() { peak_vram_bytes = peak_vram_bytes.max(used); }
            if ctx.is_cancelled() { return Err(ModelError::Cancelled); }

            let latent_5d = unpatchify_h3_image_rows(&denoised_rows, target_lat_h, target_lat_w)
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            if ctx.tap_enabled() && img_idx == 0 {
                let sample: Vec<f32> = denoised_rows.iter().copied().take(4096).collect();
                ctx.tap_f32(TAP_PH3_LATENT_FINAL, Some(steps_per_img), vec![denoised_rows.len()], &sample);
            }

            // 6. Lazy post-denoise `H3ViTDecoder(PH3Image3d)` mount + canonical 256×256 tiled decode + OOM retry.
            ctx.set_stage_phase("decoding", "peak_decode");
            let vae_headroom = ph3_vae_decode_headroom_bytes(target_width, target_height);
            let reliever = ctx.vram_reliever();
            let vae_info_dec = vae_for_lazy.clone();
            let free_vram = engine.mem_info().map_or(engine.vram_budget_bytes(), |(u, t)| t.saturating_sub(u));
            let shape_5d = [1usize, dit_cfg.in_channels as usize, 1, target_lat_h as usize, target_lat_w as usize];
            let dec_env = (&latent_5d, &shape_5d, &dec_cfg, free_vram);

            let chunk = ctx.with_session_split(|sess, split_ctx| {
                let s = sess.as_any_mut().downcast_mut::<PH3ImageSession>().expect("session");
                if engine.mem_info().is_some_and(|(u, t)| t.saturating_sub(u) < vae_headroom) {
                    s.host.drain_for_yield();
                    if let Some(rel) = reliever { rel.relieve_for_decode(&engine, vae_headroom, false); }
                }
                if s.vae_decoder_dtype.is_none() {
                    let (vck, vcomp) = vae_info_dec.ok_or_else(|| ModelError::Weights("missing `vae` for decode".into()))?;
                    let t0 = Instant::now();
                    let dec_dt = mount_h3_vae_on_store(s.host.store(), VAE_DECODER_SLOT, vck, &vcomp)
                        .map_err(|e| ModelError::Execution(format!("mount ph3 vae_decoder: {e}")))?;
                    s.vae_decoder_dtype = Some(dec_dt);
                    s.aux_host.rebind_weights();
                    tracing::info!(load_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0), "p-h3-image lazily mounted H3ViTDecoder(PH3Image3d) post-denoise");
                }
                let dec_dt = s.vae_decoder_dtype.unwrap_or(DType::Bf16);
                let run_dec = |h: &mut HostAuthorSession, sc: &mut RunCtx<'_>| {
                    let full_env = (dec_env, dec_dt);
                    let res = h.run_request_with(sc, 1, &full_env, |r, ((lat, sh, dcfg, free), dt)| {
                        Box::pin(async move {
                            decode_h3_vit_image_rgb8(r, VAE_DECODER_SLOT, dcfg, lat, sh.as_slice(), *dt, true, *free)
                                .await
                                .map_err(|e| e.into_author_error("ph3_vae_decode"))
                        })
                    });
                    h.drain_all_for_release();
                    res
                };
                match run_dec(&mut s.aux_host, split_ctx) {
                    Ok(c) => Ok(c),
                    Err(ModelError::Cancelled) => Err(ModelError::Cancelled),
                    Err(ModelError::Strassen(ref err))
                        if is_vram_oom_error(err) && !split_ctx.is_cancelled() =>
                    {
                        s.host.drain_all_for_release();
                        s.aux_host.drain_all_for_release();
                        if let Some(rel) = reliever { rel.relieve_for_decode(&engine, vae_headroom, true); }
                        run_dec(&mut s.aux_host, split_ctx)
                    }
                    Err(other) => Err(other),
                }
            }).expect("session")?;
            if let Some((used, _)) = engine.mem_info() { peak_vram_bytes = peak_vram_bytes.max(used); }

            let (out_w, out_h) = (chunk.width as u32, chunk.height as u32);
            let rgb = if let (Some(src), Some(mask)) = (raw_edit_source.as_ref(), outpaint_mask.as_deref()) {
                preserve_unchanged_rgb8_masked(src, Some(mask), &chunk.data, out_w as usize, out_h as usize, &KeepUnchangedConfig::default())
                    .map_err(ModelError::Media)?.0
            } else { chunk.data };
            if ctx.tap_enabled() && img_idx == 0 {
                let sample: Vec<f32> = rgb.iter().take(4096).map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32(TAP_PH3_OUTPUT, None, vec![out_h as usize, out_w as usize, 3], &sample);
            }
            let encoded = encode_rgb8_image(&rgb, out_w, out_h, req.output_format)?;
            ctx.progress(img_idx as usize + 1, num_images as usize);
            artifacts.push(ctx.emit_image(encoded, req.output_format, out_w, out_h, Some(img_seed), Some(encoded_prompt.clone()))?);
        }

        let (out_w, out_h) = artifacts.first().map_or((target_width, target_height), |a| (a.width, a.height));
        {
            let meta = ctx.run_meta_mut();
            meta.prompt = encoded_prompt;
            meta.width = out_w;
            meta.height = out_h;
            meta.seed = req.seed;
            meta.format = req.output_format;
            meta.references = bound_refs;
            meta.peak_vram_bytes = peak_vram_bytes;
        }
        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi { artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect() })
        }
    }
}

impl ModelPlugin for PH3ImagePlugin {
    type Inputs = PH3ImageGenerateInputs;
    fn spec(&self) -> &'static ModelSpec { &PH3_IMAGE_SPEC }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match entrypoint {
            "" | "generate" | "image" => Some(PH3ImageGenerateInputs::FIELDS),
            "upscale" => Some(UpscaleInput::FIELDS),
            _ => None,
        }
    }

    fn warm_session_key(&self, _prepared: &PreparedInvocation, weights: &WeightSlots, _profile: InferenceProfile) -> Option<WarmSessionKeySpec> {
        let primary_ck = weights.checkpoint("transformer")?;
        match resolve_p_h3_image_components_from_weights(weights) {
            Ok((conn_ck, conn_name, vae_ck, vae_comp_name)) => Some(
                WarmSessionKeySpec::new()
                    .with_primary_sha(primary_ck.id().sha256.clone())
                    .with_vae_tag(vae_ck.id().sha256.clone())
                    .with_flag("vae_comp", vae_comp_name)
                    .with_flag("text_connector", conn_ck.id().sha256.clone())
                    .with_flag("text_connector_comp", conn_name),
            ),
            Err(_) => Some(WarmSessionKeySpec::new().with_primary_sha(primary_ck.id().sha256.clone()).with_flag("vae_comp", "missing")),
        }
    }

    fn load_session(&self, engine: Arc<Engine>, weights: &WeightSlots) -> ModelResult<Box<dyn ModelSession>> {
        let primary_ck = weights.require_checkpoint("transformer")?;
        let (conn_ck, conn_name, vae_ck, vae_comp_name) = resolve_p_h3_image_components_from_weights(weights)?;
        let dit_comp = primary_ck.component("transformer").map_err(|e| ModelError::Weights(e.to_string()))?;
        let mut dit_cfg = MinimaxH3Config::from_component(dit_comp).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let dit_lane = dominant_quant_lane_of_component(dit_comp);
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

        let store = Arc::new(CheckpointWeightStore::new());
        mount_h3_dit_on_store(&store, "model", Arc::clone(primary_ck), "transformer")?;
        let connector = TextConnector::mount_on_store(&store, PH3_TEXT_CONNECTOR_SLOT, conn_ck, &conn_name)
            .map_err(|e| ModelError::Weights(format!("p-h3-image TextConnector mount: {e}")))?;
        let outlier_key_blocks = detect_outlier_key_blocks(&store, "model", dit_cfg.num_layers);

        // Keep BOTH `H3ViTDecoder(PH3Image3d)` (`4.83 GiB`) and `H3VaeEncoder` strictly lazy!
        let vram_cap = engine.vram_budget_bytes();
        let cap_opt = (vram_cap > 0).then_some(vram_cap);
        let host = HostAuthorSession::open_on_engine(engine, store, cap_opt)?;
        let aux_host = host.open_auxiliary(cap_opt)?;
        Ok(Box::new(PH3ImageSession {
            host,
            aux_host,
            dit_cfg,
            enc_cfg: H3VaeEncoderConfig::canonical(),
            dec_cfg,
            connector,
            dit_lane,
            adaln_source: adaln_tables.map(H3AdalnSource::Tables),
            outlier_key_blocks,
            vae_encoder_dtype: None,
            vae_decoder_dtype: None,
        }))
    }

    fn prepare(&self, entrypoint: &str, payload: Value, meta: &PrepareMeta) -> ModelResult<PreparedInvocation> {
        let ep_lower = entrypoint.trim().to_ascii_lowercase();
        let canonical_ep = match ep_lower.as_str() {
            "" | "generate" | "image" => "generate",
            "upscale" => "upscale",
            _ => return Err(ModelError::InvalidInput(format!("unsupported entrypoint `{entrypoint}`"))),
        };
        let payload = self.normalize_request(canonical_ep, payload)?;
        let req = match canonical_ep {
            "upscale" => normalize_upscale_inputs(UpscaleInput::from_wire_value(payload)?)?,
            _ => normalize_generate_inputs(PH3ImageGenerateInputs::from_wire_value(payload)?)?,
        };
        let mut features = req.summary_features();
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode { features.insert("residency_mode".into(), mode.clone()); }
        // Preserves `#5293` `/32` reference-token estimate fix!
        let geometry = Some(
            DenoiseGeometry::image(req.width, req.height)
                .with_text_tokens(128)
                .with_reference_tokens(estimate_reference_tokens(req.width, req.height, req.references.len() as u32)),
        );
        let text_pre_encode = req.references.is_empty().then(|| p_h3_image_text_encode_request(&req.prompt, Vec::new(), false, None));
        Ok(PreparedInvocation { features, geometry, text_pre_encode, ..PreparedInvocation::new(canonical_ep, req) })
    }

    fn resolve_staged_prepared(&self, prepared: &mut PreparedInvocation, staged: &StagedInputs) -> ModelResult<()> {
        let req = prepared.request_mut::<NormalizedPH3ImageRequest>()?;
        for r in &mut req.references { r.media.resolve("references", MediaKind::Image, staged)?; }
        Ok(())
    }

    fn run_prepared(&self, ctx: &mut RunCtx<'_>, prepared: PreparedInvocation) -> ModelResult<ModelOutput> {
        self.run_normalized(ctx, prepared.into_request()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> ModelResult<ModelOutput> {
        let mut req = normalize_generate_inputs(inputs)?;
        for r in &mut req.references { r.media.resolve("references", MediaKind::Image, ctx.staged_inputs())?; }
        self.run_normalized(ctx, req)
    }
}
