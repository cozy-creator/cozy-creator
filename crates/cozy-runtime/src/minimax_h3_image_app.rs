//! Real prompt-conditioned `minimax-h3-image` handler (`xs-238` Tier 1).
//!
//! Wires `cozy-runtime`'s `ModelFamily::MinimaxH3Image` execution to:
//! - Live `cozy-llama` IPC Qwen3-VL layer-50 (`l_out-49`) multimodal hidden-state extraction via
//!   [`crate::llm_client`] (supporting up to 16 reference pictures) or precomputed `.safetensors`
//!   override (refusing silent fallback!).
//! - [`minimax_h3::MinimaxH3ImagePipeline`] (6-step PDD flow-matching DiT with 6 FP32 output heads
//!   `pdd_proj_out.{0..5}`, no CFG, exact FP64 `[text | ref_pic_0..k | target_image]` packing,
//!   exact Diffusers single-stream RNG draw order).
//! - Shared 4-for-1 [`minimax_h3::H3ImageVaeBridge`] (`H3VaeEncoder` + `H3ViTDecoder(Image2d)`) +
//!   PNG / lossless WebP output encoding.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use minimax_h3::image_h3::{
    H3_IMAGE_DEFAULT_MEGAPIXELS, H3_IMAGE_GRID, H3_IMAGE_MAX_PICTURES, H3_IMAGE_MAX_SIDE,
    H3_IMAGE_MIN_SIDE, H3_IMAGE_PE_EDIT_TASK_ASSET, H3_IMAGE_PE_T2I_SYSTEM_ASSET,
    H3_IMAGE_PE_T2I_TASK_ASSET, H3_IMAGE_STEPS, H3_IMAGE_VAE_SHORT_EDGES,
    H3_IMAGE_VISION_SHORT_EDGES, H3ImageExpansion, H3ImageVaeBridge, MinimaxH3ImageConfig,
    MinimaxH3ImagePipeline, bound_pe_vision_size, bound_short_edge, build_h3_image_packed_layout,
    draw_h3_image_rng, format_h3_image_pe_prompt, pack_h3_image_latents, reference_latent_grid,
    unpatchify_h3_image_rows,
};
use minimax_h3::ref2va::DeterministicNormalRng;
use serde_json::Value;
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use crate::dispatch::ModelFamily;
use strassen::{Error, Result};

use crate::edit_frame::{EditFrame, aspect_ratio_mismatches, prepare_edit_frame};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRefMedia, LlmRgbImage,
    SharedLlmClientCache, resolve_minimax_h3_image_expander_caption,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, IpcStepCallbacks, ReferenceRole, decode_with_vram_guard_and_retry,
    encode_rgb_with_format, maybe_preserve_edit_rgb8_masked, parse_reference_role_field,
    query_engine_free_vram, reclaim_vram_for_vae_decode, record_edit_reference_index,
};
#[cfg(test)]
use crate::media_io::is_vram_oom_error;
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame, send_stage_frame};
#[cfg(feature = "cuda")]
use crate::ulysses_runtime::{FollowerDitRunner, UlyssesRuntime};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmAdapterKey, WarmRunner};

#[cfg(feature = "cuda")]
use minimax_h3::image_h3::MinimaxH3ImageWeights;
#[cfg(feature = "cuda")]
use minimax_h3::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig};
#[cfg(feature = "cuda")]
use minimax_h3::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use tensorfs::store::Checkpoint;

/// Estimate the GPU working-set bytes required by `H3ViTDecoder(Image2d)` for a `(width, height)`
/// canvas directly from its actual tile geometry, hidden dimension, and FFN expansion (zero
/// hardcoded magic thresholds):
/// - ViT tile batch activations in BF16: `tile_batch * tokens_per_tile * (6 * hidden + 2 * ffn) * 2`
/// - Decoded tiles + stitched RGB output + FP32 host-download buffer: `pixels * out_channels * 8`
/// - `StepCtx` initial scratch arena (`64 MiB`), scaled 2x for allocator/tiling peak headroom.
#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
fn estimate_h3_image_vae_decode_bytes(
    dec_cfg: &minimax_h3::video_vae::decoder::H3ViTDecoderConfig,
    target_width: u32,
    target_height: u32,
) -> u64 {
    let ratio = (dec_cfg.patch_size_s as u64).max(1);
    let max_side = u64::from(target_width.max(target_height).max(1));
    let tile_px = (dec_cfg.tile_size.max(dec_cfg.patch_size_s.max(1)) as u64).min(max_side);
    let tile_lat = tile_px.div_ceil(ratio).max(1);
    let tokens_per_tile = tile_lat
        .saturating_mul(tile_lat)
        .saturating_add(dec_cfg.num_register_tokens as u64);
    let hidden = (dec_cfg.num_attention_heads as u64)
        .saturating_mul(dec_cfg.attention_head_dim as u64);
    let ffn = hidden.saturating_mul(dec_cfg.ffn_mult.max(1) as u64);
    let tile_batch = dec_cfg.tile_batch_size.max(1) as u64;
    let vit_act_bytes = tile_batch
        .saturating_mul(tokens_per_tile)
        .saturating_mul(hidden.saturating_mul(6).saturating_add(ffn.saturating_mul(2)))
        .saturating_mul(2);
    let pixels = u64::from(target_width).saturating_mul(u64::from(target_height));
    let output_bytes = pixels
        .saturating_mul(dec_cfg.out_channels.max(3) as u64)
        .saturating_mul(8);
    vit_act_bytes
        .saturating_add(output_bytes)
        .saturating_add(64 * 1024 * 1024)
        .saturating_mul(2)
}

#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
fn map_h3_image_vae_decode_err(err: minimax_h3::MinimaxH3Error) -> Error {
    match err {
        minimax_h3::MinimaxH3Error::Strassen(Error::OutOfMemory(msg)) => {
            Error::OutOfMemory(format!("minimax-h3-image VAE decode: {msg}"))
        }
        other => Error::Kernel(format!("minimax-h3-image VAE decode: {other}")),
    }
}

/// Validated `minimax-h3-image` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct MinimaxH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub references: Vec<ImageInputSource>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present.
    pub has_edit_target: bool,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    pub prompt_upsampling: bool,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
}

/// Optional lazy `MiniMax-H3-Image-PE` (`generate.models.expander`) binding plus its
/// checkpoint-embedded prompt templates (`prompt/t2i/{system,task}_prompt.txt`,
/// `prompt/edit/task_prompt.txt`).
#[derive(Debug, Clone)]
pub struct H3ImageExpanderSlot {
    pub snapshot: PathBuf,
    pub store: Option<PathBuf>,
    pub component: String,
    pub estimated_weight_bytes: u64,
    pub t2i_system: String,
    pub t2i_task: String,
    pub edit_task: String,
}

impl H3ImageExpanderSlot {
    /// Load MiniMax's official PE prompt assets from an opened expander [`Checkpoint`].
    pub fn from_checkpoint(
        snapshot: PathBuf,
        store: Option<PathBuf>,
        component: String,
        checkpoint: &Checkpoint,
    ) -> Result<Self> {
        let read_asset = |wanted: &str| -> Result<String> {
            // Try the bound component first, then scan all components in the header.
            if let Ok(bytes) = checkpoint.asset(&component, wanted) {
                return String::from_utf8(bytes).map_err(|e| {
                    Error::Config(format!("expander asset `{wanted}` invalid UTF-8: {e}"))
                });
            }
            for (comp_name, asset_name, _) in checkpoint.header().assets() {
                if asset_name == wanted || asset_name.ends_with(wanted) {
                    let bytes = checkpoint.asset(comp_name, asset_name).map_err(|e| {
                        Error::Weights(format!("read expander asset `{asset_name}`: {e}"))
                    })?;
                    return String::from_utf8(bytes).map_err(|e| {
                        Error::Config(format!("expander asset `{asset_name}` invalid UTF-8: {e}"))
                    });
                }
            }
            Err(Error::Config(format!(
                "minimax-h3-image expander checkpoint is missing required asset `{wanted}`"
            )))
        };
        let t2i_system = read_asset(H3_IMAGE_PE_T2I_SYSTEM_ASSET)?.trim().to_owned();
        let t2i_task = read_asset(H3_IMAGE_PE_T2I_TASK_ASSET)?;
        let edit_task = read_asset(H3_IMAGE_PE_EDIT_TASK_ASSET)?;
        let estimated_weight_bytes =
            crate::llm_client::estimate_llm_component_stored_bytes(checkpoint, Some(&component));
        Ok(Self {
            snapshot,
            store,
            component,
            estimated_weight_bytes,
            t2i_system,
            t2i_task,
            edit_task,
        })
    }
}

fn expander_llm_config(base: &LlmClientConfig, slot: &H3ImageExpanderSlot) -> LlmClientConfig {
    let mut cfg = base.clone();
    cfg.model_snapshot = Some(slot.snapshot.clone());
    cfg.model_store = slot.store.clone();
    cfg.model_component = Some(slot.component.clone());
    // Clear inherited text-encoder `weights_fingerprint` and `estimated_weight_bytes` so
    // switching between the 27B expander and 32B Qwen3-VL text encoder always releases the prior
    // model cleanly and sizes pre-LLM VRAM relief from the expander's own checkpoint!
    cfg.weights_fingerprint = None;
    cfg.estimated_weight_bytes = (slot.estimated_weight_bytes > 0).then_some(slot.estimated_weight_bytes);
    cfg.construction = "minimax-h3-image-expander".to_owned();
    cfg
}

/// Resolve the effective output canvas `(width, height)` for `minimax-h3-image`:
/// when `aspect_ratio` is `None` and explicit `width`/`height` were not specified, use the
/// expander's recommended `expanded_aspect_ratio` if present (clamped via `fit_canvas`), else
/// inherit Picture 1's aspect ratio snapped to `H3_IMAGE_GRID` at `req.megapixels`.
pub fn resolve_minimax_h3_image_target_canvas_with_override(
    req: &MinimaxH3ImageRequest,
    expanded_aspect_ratio: Option<&str>,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> Result<(u32, u32)> {
    if req.aspect_ratio.is_none() && !req.explicit_dimensions && vae_grid == H3_IMAGE_GRID {
        let canonical = MinimaxH3ImageConfig::canonical();
        if let Some(frame) = req.edit_frame
            && let Some((rw, rh)) = first_ref_wh
            && rw > 0
            && rh > 0
        {
            let (fw, fh) = frame.framed_dimensions(rw, rh);
            return canonical
                .fit_canvas(f64::from(fw), f64::from(fh), req.megapixels)
                .map_err(|e| Error::Config(e.to_string()));
        }
        if let Some(ar) = expanded_aspect_ratio
            && let Ok((aw, ah)) = strassen_media::aspect::parse_aspect_pair(ar)
        {
            return canonical
                .fit_canvas(aw, ah, req.megapixels)
                .map_err(|e| Error::Config(e.to_string()));
        }
        if let Some((rw, rh)) = first_ref_wh
            && rw > 0
            && rh > 0
        {
            return canonical
                .fit_canvas(f64::from(rw), f64::from(rh), req.megapixels)
                .map_err(|e| Error::Config(e.to_string()));
        }
    }
    Ok((req.width, req.height))
}

/// Resolve the effective output canvas `(width, height)` for `minimax-h3-image`:
/// when `aspect_ratio` is `None` and explicit `width`/`height` were not specified, inherit
/// Picture 1's aspect ratio snapped to `H3_IMAGE_GRID` at `req.megapixels`.
pub fn resolve_minimax_h3_image_target_canvas(
    req: &MinimaxH3ImageRequest,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> Result<(u32, u32)> {
    resolve_minimax_h3_image_target_canvas_with_override(req, None, first_ref_wh, vae_grid)
}

impl MinimaxH3ImageRequest {
    /// Parse and validate a `minimax-h3-image` request payload.
    pub fn from_payload(
        payload: &Value,
        _entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("minimax-h3-image request payload must be a JSON object".into()),
        };
        let canonical = MinimaxH3ImageConfig::canonical();

        let mut extracted_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        let raw_prompt = extracted_prompt.text.clone();

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => H3_IMAGE_DEFAULT_MEGAPIXELS,
            Some(v) => {
                let mp = v
                    .as_f64()
                    .ok_or_else(|| "`megapixels` must be a number in [4.0, 20.0]".to_owned())?;
                if !mp.is_finite()
                    || mp < canonical.min_megapixels
                    || mp > canonical.max_megapixels
                {
                    return Err(format!(
                        "minimax-h3-image `megapixels` ({mp}) must be in [{}..={}]",
                        canonical.min_megapixels, canonical.max_megapixels
                    ));
                }
                mp
            }
        };

        let aspect_ratio = match obj.get("aspect_ratio") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(Value::String(_)) => None,
            Some(_) => return Err("`aspect_ratio` must be a string like \"16:9\"".into()),
        };

        let (width, height, explicit_dimensions) = match (
            obj.get("width").filter(|v| !v.is_null()),
            obj.get("height").filter(|v| !v.is_null()),
        ) {
            (Some(wv), Some(hv)) => {
                let w = wv
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| "`width` must be a positive integer".to_owned())?;
                let h = hv
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| "`height` must be a positive integer".to_owned())?;
                if !(H3_IMAGE_MIN_SIDE..=H3_IMAGE_MAX_SIDE).contains(&w)
                    || !(H3_IMAGE_MIN_SIDE..=H3_IMAGE_MAX_SIDE).contains(&h)
                {
                    return Err(format!(
                        "minimax-h3-image dimensions ({w}x{h}) must be within {H3_IMAGE_MIN_SIDE}..={H3_IMAGE_MAX_SIDE}"
                    ));
                }
                if !w.is_multiple_of(H3_IMAGE_GRID) || !h.is_multiple_of(H3_IMAGE_GRID) {
                    return Err(format!(
                        "minimax-h3-image dimensions ({w}x{h}) must be multiples of {H3_IMAGE_GRID}"
                    ));
                }
                (w, h, true)
            }
            (None, None) => {
                let (aw, ah) = match aspect_ratio.as_deref() {
                    Some(ar) => strassen_media::aspect::parse_aspect_pair(ar)
                        .map_err(|e| e.to_string())?,
                    None => (1.0, 1.0),
                };
                let (w, h) = canonical
                    .snap_canvas(aw, ah, megapixels)
                    .map_err(|e| e.to_string())?;
                (w, h, false)
            }
            _ => {
                return Err(
                    "minimax-h3-image requires either both `width` and `height`, or neither (`aspect_ratio`/`megapixels`)"
                        .into(),
                );
            }
        };

        let mut references = Vec::new();
        let mut reference_keys = Vec::new();
        let mut has_edit_target = false;
        if let Some(arr_val) = obj
            .get("pictures")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("reference_images"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`pictures`/`references` must be a JSON array".to_owned())?;
            if arr.len() > H3_IMAGE_MAX_PICTURES {
                return Err(format!(
                    "minimax-h3-image accepts at most {H3_IMAGE_MAX_PICTURES} reference pictures (got {})",
                    arr.len()
                ));
            }
            let mut edit_idx: Option<usize> = None;
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                let key = item
                    .as_object()
                    .and_then(|m| {
                        m.get("key")
                            .or_else(|| m.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_owned();
                let idx = references.len();
                record_edit_reference_index(&mut edit_idx, idx, role)?;
                references.push(ImageInputSource::from_json(
                    item,
                    inputs_map,
                    &format!("pictures[{i}]"),
                )?);
                reference_keys.push(key);
            }
            if let Some(idx) = edit_idx {
                if idx > 0 {
                    let img = references.remove(idx);
                    let key = reference_keys.remove(idx);
                    references.insert(0, img);
                    reference_keys.insert(0, key);
                }
                has_edit_target = true;
            }
        } else if let Some(single) = obj.get("image").filter(|v| !v.is_null()) {
            let role = parse_reference_role_field(single)?;
            has_edit_target = role == ReferenceRole::Edit;
            references.push(ImageInputSource::from_json(single, inputs_map, "image")?);
        } else if !extracted_prompt.image_references.is_empty() {
            if extracted_prompt.image_references.len() > H3_IMAGE_MAX_PICTURES {
                return Err(format!(
                    "minimax-h3-image accepts at most {H3_IMAGE_MAX_PICTURES} reference pictures (got {})",
                    extracted_prompt.image_references.len()
                ));
            }
            has_edit_target = extracted_prompt.promote_edit_to_front();
            for (key, src) in extracted_prompt.image_references {
                reference_keys.push(key);
                references.push(src);
            }
        }

        let prompt =
            crate::p_h3_image_app::rewrite_picture_mentions(&raw_prompt, &reference_keys);

        let prompt_upsampling = match obj.get("prompt_upsampling").filter(|v| !v.is_null()) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "`prompt_upsampling` must be a boolean".to_owned())?,
        };

        let seed = match obj.get("seed").filter(|v| !v.is_null()) {
            None => 42u64,
            Some(v) => v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&n| n >= 0).map(|n| n as u64))
                .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?,
        };

        let num_images = match obj
            .get("num_images")
            .or_else(|| obj.get("batch_size"))
            .filter(|v| !v.is_null())
        {
            None => 1u32,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| (1..=16).contains(&n))
                .ok_or_else(|| "`num_images` must be in 1..=16".to_owned())?,
        };

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let edit_frame = EditFrame::parse_field(obj)?;

        Ok(Self {
            prompt,
            width,
            height,
            explicit_dimensions,
            megapixels,
            aspect_ratio,
            references,
            has_edit_target,
            edit_frame,
            prompt_upsampling,
            seed,
            num_images,
            output_format,
            hidden_states_path,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for r in &mut self.references {
            r.resolve_inputs(inputs_map);
        }
    }

    pub(crate) fn to_generation_params(&self) -> GenerationParams {
        GenerationParams {
            prompt: self.prompt.clone(),
            negative_prompt: String::new(),
            width: self.width,
            height: self.height,
            steps: H3_IMAGE_STEPS,
            guidance_scale: 1.0,
            seed: self.seed,
            num_images: self.num_images,
            turbo: true,
            aspect_ratio: self.aspect_ratio.clone(),
        }
    }

    pub fn summary_features(&self) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("width".into(), Value::from(self.width));
        f.insert("height".into(), Value::from(self.height));
        f.insert("steps".into(), Value::from(H3_IMAGE_STEPS));
        f.insert("megapixels".into(), Value::from(self.megapixels));
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("num_images".into(), Value::from(self.num_images));
        f.insert("reference_count".into(), Value::from(self.references.len()));
        if self.edit_frame.as_ref().is_some_and(EditFrame::has_outpaint) {
            f.insert("edit_preserve".into(), Value::from(true));
        }
        f.insert(
            "prompt_upsampling".into(),
            Value::from(self.prompt_upsampling),
        );
        f.insert("output_format".into(), Value::from(self.output_format.as_str()));
        if let Some(ref ar) = self.aspect_ratio {
            f.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        f
    }
}

/// Fetch and validate real `minimax-h3-image` Qwen3-VL layer-50 (`l_out-49`) embeddings via
/// `cozy-llama` IPC or precomputed `.safetensors` override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn prepare_minimax_h3_image_conditioning_cached(
    prompt: &str,
    ref_images_rgb: &[(u32, u32, Vec<u8>)],
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    prepare_minimax_h3_image_conditioning_cached_with_stage(
        prompt,
        ref_images_rgb,
        expected_hidden_dim,
        llm_cfg,
        llm_cache,
        precomputed_override,
        |_| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_minimax_h3_image_conditioning_cached_with_stage(
    prompt: &str,
    ref_images_rgb: &[(u32, u32, Vec<u8>)],
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    emit: impl FnMut(&str),
) -> Result<ExtractedHiddenStates> {
    let mut llm_refs = Vec::with_capacity(ref_images_rgb.len());
    for (w, h, rgb) in ref_images_rgb {
        let (vw, vh) = bound_short_edge(*w, *h, H3_IMAGE_VISION_SHORT_EDGES)
            .map_err(|e| Error::Config(e.to_string()))?;
        let resized = if vw == *w && vh == *h {
            rgb.clone()
        } else {
            prepare_edit_frame(rgb, *w, *h, &EditFrame::identity(), vw, vh)
                .map_err(Error::Config)?
                .rgb
        };
        llm_refs.push(LlmRefMedia::Image(LlmRgbImage::new(vw, vh, resized)?));
    }
    let hs = crate::llm_client::resolve_hidden_states_cached_with_stage(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::minimax_h3_image_qwen3_vl(
            prompt,
            llm_refs,
            Some(expected_hidden_dim),
        ),
        "MiniMax-H3-Image Qwen3-VL hidden states",
        emit,
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "minimax-h3-image Qwen3-VL hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Optionally expand `req.prompt` through `MiniMax-H3-Image-PE` (`generate.models.expander`),
/// turning terse user instructions into MiniMax's three-part `<Subject N>` edit / T2I caption.
/// Propagates `Err(Error::Cancelled)` immediately while gracefully falling back to `Ok(None)` on
/// non-cancellation expander failures.
fn maybe_expand_minimax_h3_image_prompt(
    req: &MinimaxH3ImageRequest,
    ref_decoded: &[(u32, u32, Vec<u8>)],
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&H3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
) -> Result<Option<H3ImageExpansion>> {
    if !req.prompt_upsampling || req.prompt.trim().is_empty() || req.hidden_states_path.is_some() {
        return Ok(None);
    }
    let Some(slot) = expander_slot else {
        return Ok(None);
    };
    let picture_sizes: Vec<(u32, u32)> = ref_decoded.iter().map(|&(w, h, _)| (w, h)).collect();
    let (chat_prompt, ratio_key) = format_h3_image_pe_prompt(
        &req.prompt,
        &picture_sizes,
        req.aspect_ratio.as_deref(),
        &slot.t2i_system,
        &slot.t2i_task,
        &slot.edit_task,
    );
    let mut pe_images = Vec::with_capacity(ref_decoded.len());
    for (w, h, rgb) in ref_decoded {
        let (pw, ph) = bound_pe_vision_size(*w, *h);
        let resized = if pw == *w && ph == *h {
            rgb.clone()
        } else {
            match prepare_edit_frame(rgb, *w, *h, &EditFrame::identity(), pw, ph) {
                Ok(prepared) => prepared.rgb,
                Err(err) => {
                    tracing::warn!(
                        "minimax-h3-image expander image prep failed ({err}); rendering prompt as written"
                    );
                    return Ok(None);
                }
            }
        };
        match LlmRgbImage::new(pw, ph, resized) {
            Ok(img) => pe_images.push(img),
            Err(err) => {
                tracing::warn!(
                    "minimax-h3-image expander image prep failed ({err}); rendering prompt as written"
                );
                return Ok(None);
            }
        }
    }
    let exp_cfg = expander_llm_config(llm_cfg, slot);
    match resolve_minimax_h3_image_expander_caption(
        &exp_cfg,
        llm_cache,
        &chat_prompt,
        ratio_key,
        &pe_images,
        req.seed,
    ) {
        Ok(Some(found)) => Ok(Some(found)),
        Ok(None) => {
            tracing::warn!(
                "minimax-h3-image prompt expander gave no caption twice; rendering prompt as written"
            );
            Ok(None)
        }
        Err(Error::Cancelled) => Err(Error::Cancelled),
        Err(err) => {
            tracing::warn!(
                "minimax-h3-image prompt expander failed ({err}); rendering prompt as written"
            );
            Ok(None)
        }
    }
}

/// Execute `minimax-h3-image` end-to-end against pre-built [`MinimaxH3ImagePipeline`] and
/// [`H3ImageVaeBridge`] (works identically on both CPU and CUDA engines!).
///
/// Returns `(images, rewritten_prompt, cancelled, peak_vram_bytes)`.
#[cfg(feature = "cuda")]
struct H3ImageFollowerCallbacks {
    cancel: Arc<AtomicBool>,
}

#[cfg(feature = "cuda")]
impl strassen::model::RunCallbacks for H3ImageFollowerCallbacks {
    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}
}

#[cfg(feature = "cuda")]
struct H3ImageMultiGpuConfig<'a> {
    target_devices: &'a [i32],
    ulysses_runtime: Arc<UlyssesRuntime>,
    primary_checkpoint: Arc<Checkpoint>,
    lora_slots: Vec<(String, Arc<Checkpoint>, f32)>,
    requested_adapters: Vec<WarmAdapterKey>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &'a Path,
    quant_policy: QuantPolicy,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_minimax_h3_image_with_components<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3ImageRequest,
    pipeline: &mut MinimaxH3ImagePipeline,
    vae_bridge: &mut H3ImageVaeBridge,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&H3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    execute_minimax_h3_image_with_components_inner(
        request_id,
        req,
        pipeline,
        vae_bridge,
        llm_cfg,
        expander_slot,
        llm_cache,
        #[cfg(feature = "cuda")]
        None,
        cancel_flag,
        writer,
    )
}

/// Apply explicit Dual-Box Crop/Outpaint framing (`req.edit_frame`) to Picture 1.
///
/// Upstream Diffusers (`modular_pipelines/minimax_h3_image/before_encoder.py`) never resizes
/// reference pictures to the target generation canvas; `bound_short_edge` preserves each
/// reference's native aspect ratio for Qwen3-VL vision and VAE encoding. Plain `<edit:name>`
/// (`has_edit_target == true`, `edit_frame == None`) therefore leaves Picture 1 at its native
/// aspect ratio and produces no `outpaint_mask` or pixel paste-over.
fn apply_explicit_h3_image_edit_frame(
    req: &MinimaxH3ImageRequest,
    ref_decoded: &mut [(u32, u32, Vec<u8>)],
    vae_grid: u32,
) -> Result<(Option<(u32, u32)>, Option<Vec<u8>>)> {
    let Some(frame) = req.edit_frame else {
        return Ok((None, None));
    };
    let (tw, th) = resolve_minimax_h3_image_target_canvas_with_override(
        req,
        None,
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

#[allow(clippy::too_many_arguments)]
fn execute_minimax_h3_image_with_components_inner<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3ImageRequest,
    pipeline: &mut MinimaxH3ImagePipeline,
    vae_bridge: &mut H3ImageVaeBridge,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&H3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    #[cfg(feature = "cuda")] multi_gpu: Option<&H3ImageMultiGpuConfig<'_>>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let cfg = pipeline.config().clone();
    let ratio = vae_bridge.spatial_compression_ratio() as u32;
    let vae_grid = ratio * 2;

    // 1. Decode reference pictures upfront and apply explicit Dual-Box Crop/Outpaint framing
    //    (`req.edit_frame`) only when requested. Plain `<edit:name>` keeps Picture 1 at its
    //    native aspect ratio (sized via `bound_short_edge` for vision and VAE encoding).
    let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
    for src in &req.references {
        ref_decoded.push(src.decode_rgb()?);
    }

    let (pre_resolved_edit_canvas, outpaint_mask) =
        apply_explicit_h3_image_edit_frame(req, &mut ref_decoded, vae_grid)?;

    let mut ref_vae_resized: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ref_decoded.len());
    let mut ref_raw_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_decoded.len());
    for (w, h, rgb) in &ref_decoded {
        let (w, h) = (*w, *h);
        let (vw, vh, grid) = if vae_grid == H3_IMAGE_GRID {
            let (vw, vh) = bound_short_edge(w, h, H3_IMAGE_VAE_SHORT_EDGES)
                .map_err(|e| Error::Config(e.to_string()))?;
            let grid = reference_latent_grid(vw, vh).map_err(|e| Error::Config(e.to_string()))?;
            (vw, vh, grid)
        } else {
            let vw = (w / vae_grid).max(1) * vae_grid;
            let vh = (h / vae_grid).max(1) * vae_grid;
            (vw, vh, (vh / ratio, vw / ratio))
        };
        let vae_rgb = if vw == w && vh == h {
            rgb.clone()
        } else {
            prepare_edit_frame(rgb, w, h, &EditFrame::identity(), vw, vh)
                .map_err(Error::Config)?
                .rgb
        };
        ref_raw_grids.push(grid);
        ref_vae_resized.push((vw, vh, vae_rgb));
    }

    // 1b. Optionally expand the prompt via MiniMax-H3-Image-PE (`prompt_upsampling: true`).
    if req.prompt_upsampling
        && !req.prompt.trim().is_empty()
        && req.hidden_states_path.is_none()
        && expander_slot.is_some()
    {
        let _ = send_stage_frame(writer, request_id, "expanding prompt");
    }
    let expansion =
        maybe_expand_minimax_h3_image_prompt(req, &ref_decoded, llm_cfg, expander_slot, llm_cache)?;
    let effective_prompt = expansion
        .as_ref()
        .map_or(req.prompt.as_str(), |e| e.caption.as_str());
    let rewritten_prompt = expansion.as_ref().map(|e| e.caption.clone());
    let expanded_ratio = expansion.as_ref().and_then(|e| e.ratio.as_deref());

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), rewritten_prompt, true, 0));
    }

    let raw_edit_source = if req.edit_frame.is_some() && outpaint_mask.is_some() {
        ref_decoded
            .first()
            .map(|(w, h, rgb)| {
                qwen_image_2::SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone())
            })
            .transpose()
            .map_err(|e| Error::Config(e.to_string()))?
    } else {
        None
    };

    let (target_width, target_height) = match pre_resolved_edit_canvas {
        Some(dims) => dims,
        None => resolve_minimax_h3_image_target_canvas_with_override(
            req,
            expanded_ratio,
            ref_decoded.first().map(|&(w, h, _)| (w, h)),
            vae_grid,
        )?,
    };
    let target_lat_h = target_height / ratio;
    let target_lat_w = target_width / ratio;
    if target_lat_h == 0 || target_lat_w == 0 || !target_lat_h.is_multiple_of(2) || !target_lat_w.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "minimax-h3-image target latent grid ({target_lat_h}x{target_lat_w}) must be positive and even"
        )));
    }

    // 2. Extract real Qwen3-VL layer-50 conditioning via `cozy-llama` or precomputed override.
    let text_hs = prepare_minimax_h3_image_conditioning_cached_with_stage(
        effective_prompt,
        &ref_decoded,
        cfg.dit.text_dim as usize,
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
        |stage| {
            let _ = send_stage_frame(writer, request_id, stage);
        },
    )?;

    let engine = Arc::clone(pipeline.engine());

    let num_images = req.num_images.max(1);
    let total_steps_all = (H3_IMAGE_STEPS as u64) * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
        }
        let img_seed = req.seed.wrapping_add(u64::from(img_idx));
        let mut rng = DeterministicNormalRng::new(img_seed);
        let draws = draw_h3_image_rng(&mut rng, &ref_raw_grids, target_lat_h, target_lat_w)
            .map_err(|e| Error::Config(e.to_string()))?;

        // 3. Encode each reference picture with exact Diffusers posterior noise inside a scoped
        //    StepCtx that drops BEFORE `denoise_6step` so VAE scratch never overlaps DiT VRAM.
        let mut ref_latents_owned: Vec<(u32, u32, Vec<f32>)> =
            Vec::with_capacity(ref_vae_resized.len());
        let mut ref_even_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_vae_resized.len());
        if !ref_vae_resized.is_empty() {
            let _ = send_stage_frame(writer, request_id, "encoding reference images");
            let enc_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            for (idx, (vw, vh, vae_rgb)) in ref_vae_resized.iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
                }
                let (lh, lw, vals) = enc_ctx.scope(|s| {
                    let lat_t = vae_bridge
                        .encode_reference_rgb8(
                            s,
                            vae_rgb,
                            *vw as usize,
                            *vh as usize,
                            &draws.posterior_noise[idx].2,
                            true,
                        )
                        .map_err(|e| {
                            Error::Kernel(format!("minimax-h3-image ref VAE encode: {e}"))
                        })?;
                    let lh = lat_t.dim(2)? as u32;
                    let lw = lat_t.dim(3)? as u32;
                    let vals = s.to_host_f32(&lat_t.contiguous(s)?)?;
                    Ok((lh, lw, vals))
                })?;
                ref_even_grids.push((lh, lw));
                ref_latents_owned.push((lh, lw, vals));
            }
        }

        // 4. Build exact FP64 packed layout + pack `[ref_pic_0..k | target_image]` latents.
        let layout = build_h3_image_packed_layout(
            &text_hs.token_tags,
            &ref_even_grids,
            target_lat_h,
            target_lat_w,
        )
        .map_err(|e| Error::Config(e.to_string()))?;

        let ref_slices: Vec<(u32, u32, &[f32])> = ref_latents_owned
            .iter()
            .map(|(h, w, v)| (*h, *w, v.as_slice()))
            .collect();
        let ref_noise_slices: Vec<(u32, u32, &[f32])> = draws
            .reference_noise
            .iter()
            .map(|(h, w, v)| (*h, *w, v.as_slice()))
            .collect();
        let (packed_image_rows, ref_row_count) = pack_h3_image_latents(
            &ref_slices,
            &ref_noise_slices,
            &draws.target_noise,
            target_lat_h,
            target_lat_w,
        )
        .map_err(|e| Error::Config(e.to_string()))?;

        let patch_dim = cfg.dit.video_patch_dim() as usize;
        let (ref_rows_f32, target_rows_f32) = packed_image_rows.split_at(ref_row_count * patch_dim);

        // 5. Execute 6-step PDD denoising (single-GPU or multi-GPU Ulysses SP).
        if img_idx == 0 && !cancel_flag.load(Ordering::Acquire) {
            let _ = send_progress_frame(writer, request_id, "denoising", 0, total_steps_all, 0.0, 0);
        }
        let denoised_rows = {
            #[cfg(feature = "cuda")]
            let mg_active = multi_gpu.filter(|mg| mg.target_devices.len() > 1);
            #[cfg(not(feature = "cuda"))]
            let mg_active: Option<()> = None;

            #[cfg(feature = "cuda")]
            if let Some(mg) = mg_active {
                let shared_layout = Arc::new(layout.clone());
                let shared_text_bf16 = Arc::new(text_hs.hidden_states_bf16.clone());
                let shared_ref_f32 = Arc::new(ref_rows_f32.to_vec());
                let shared_tgt_f32 = Arc::new(target_rows_f32.to_vec());
                let follower_rt = Arc::clone(&mg.ulysses_runtime);
                let follower_ck = Arc::clone(&mg.primary_checkpoint);
                let follower_loras = mg.lora_slots.clone();
                let follower_adapters = mg.requested_adapters.clone();
                let follower_vram_budget = mg.vram_budget_bytes;
                let follower_vram_cap = mg.vram_cap_bytes;
                let follower_sidecar = mg.sidecar_path.to_path_buf();
                let follower_quant = mg.quant_policy.clone();
                let follower_cancel = Arc::clone(&cancel_flag);

                let rows_res = mg.ulysses_runtime.run_rank0_and_followers(
                    mg.target_devices,
                    Arc::clone(&cancel_flag),
                    |_dev0, pg0| {
                        pipeline.engine().make_current()?;
                        pipeline.set_dist(Some(pg0));
                        let mut cbs = IpcStepCallbacks::new(
                            request_id,
                            "denoising",
                            u64::from(img_idx) * (H3_IMAGE_STEPS as u64),
                            Some(total_steps_all),
                            Arc::clone(&cancel_flag),
                            writer,
                        );
                        let res = pipeline.denoise_6step(
                            &layout,
                            &text_hs.hidden_states_bf16,
                            ref_rows_f32,
                            target_rows_f32,
                            QuantPolicy::auto(),
                            AttentionPolicy::auto(),
                            &mut cbs,
                        );
                        if let Some(io_err) = cbs.take_io_error() {
                            return Err(Error::Io(io_err));
                        }
                        let (r, _step_ms) = res?;
                        Ok(r)
                    },
                    move |_rank, dev, pg| {
                        let slot =
                            follower_rt.follower_warm_cache(dev, ModelFamily::MinimaxH3Image);
                        let follower_key = WarmRunnerKey::new(
                            ModelFamily::MinimaxH3Image,
                            dev,
                            follower_vram_budget,
                            &follower_ck.id().sha256,
                            "dit-only-follower",
                            follower_quant.clone(),
                        );
                        let (cached, evicted_dev) = slot.take_matching_or_evict(&follower_key);
                        if let Some(ev) = evicted_dev {
                            let _ = strassen::internal::alloc::reclaim_idle(ev, true);
                        }
                        let (mut f_pipeline, f_active_adapters) = match cached {
                            Some(FollowerDitRunner::MinimaxH3Image {
                                mut pipeline,
                                active_adapters,
                            }) => {
                                if active_adapters != follower_adapters {
                                    let lora_set = crate::lora_slots::load_transformer_lora_set(
                                        "minimax-h3-image",
                                        &follower_loras,
                                    )?;
                                    pipeline.set_loras(lora_set);
                                }
                                (*pipeline, follower_adapters.clone())
                            }
                            _ => {
                                let f_eng = Engine::cuda(
                                    EngineConfig::new()
                                        .with_device(dev)
                                        .with_sidecar_path(&follower_sidecar)
                                        .with_optional_vram_budget_bytes(follower_vram_cap),
                                )?;
                                let dit_comp = follower_ck
                                    .component("transformer")
                                    .map_err(|e| Error::Weights(e.to_string()))?;
                                let f_cfg = MinimaxH3ImageConfig::from_component(dit_comp)
                                    .map_err(|e| Error::Config(e.to_string()))?;
                                let dit_loader = WeightLoader::from_checkpoint_live(
                                    Arc::clone(&f_eng),
                                    Arc::clone(&follower_ck),
                                    "transformer",
                                    follower_quant.clone(),
                                )?
                                .with_vram_budget(f_eng.vram_budget_bytes(), 512 * 1024 * 1024);
                                let weights = MinimaxH3ImageWeights::load(&f_cfg, &dit_loader)?;
                                let lora_set = crate::lora_slots::load_transformer_lora_set(
                                    "minimax-h3-image",
                                    &follower_loras,
                                )?;
                                let pipe = MinimaxH3ImagePipeline::new(Arc::clone(&f_eng), weights)
                                    .with_loras(lora_set);
                                (pipe, follower_adapters.clone())
                            }
                        };
                        f_pipeline.engine().make_current()?;
                        f_pipeline.set_dist(Some(pg));
                        let mut cb = H3ImageFollowerCallbacks {
                            cancel: Arc::clone(&follower_cancel),
                        };
                        let res = f_pipeline
                            .denoise_6step(
                                &shared_layout,
                                &shared_text_bf16,
                                &shared_ref_f32,
                                &shared_tgt_f32,
                                QuantPolicy::auto(),
                                AttentionPolicy::auto(),
                                &mut cb,
                            )
                            .map(|_| ());
                        f_pipeline.set_dist(None);
                        f_pipeline.engine().release_ephemeral_buffers();
                        if res.is_ok() {
                            slot.insert(
                                follower_key,
                                FollowerDitRunner::MinimaxH3Image {
                                    pipeline: Box::new(f_pipeline),
                                    active_adapters: f_active_adapters,
                                },
                            );
                        }
                        res
                    },
                );
                pipeline.set_dist(None);
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
                }
                rows_res?
            } else {
                let _ = mg_active;
                pipeline.set_dist(None);
                let mut cbs = IpcStepCallbacks::new(
                    request_id,
                    "denoising",
                    u64::from(img_idx) * (H3_IMAGE_STEPS as u64),
                    Some(total_steps_all),
                    Arc::clone(&cancel_flag),
                    writer,
                );
                let denoise_res = pipeline.denoise_6step(
                    &layout,
                    &text_hs.hidden_states_bf16,
                    ref_rows_f32,
                    target_rows_f32,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cbs,
                );
                if let Some(io_err) = cbs.take_io_error() {
                    return Err(Error::Io(io_err));
                }
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
                }
                let (rows, _step_ms) = denoise_res?;
                rows
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = mg_active;
                let mut cbs = IpcStepCallbacks::new(
                    request_id,
                    "denoising",
                    u64::from(img_idx) * (H3_IMAGE_STEPS as u64),
                    Some(total_steps_all),
                    Arc::clone(&cancel_flag),
                    writer,
                );
                let denoise_res = pipeline.denoise_6step(
                    &layout,
                    &text_hs.hidden_states_bf16,
                    ref_rows_f32,
                    target_rows_f32,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cbs,
                );
                if let Some(io_err) = cbs.take_io_error() {
                    return Err(Error::Io(io_err));
                }
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
                }
                let (rows, _step_ms) = denoise_res?;
                rows
            }
        };
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
        }

        // 6. Unpatchify -> shared `H3ViTDecoder(Image2d)` decode -> PNG/WebP encode inside a
        //    per-image StepCtx so multi-image batches never accumulate VAE scratch.
        //    Staged reclaim checks DiT ephemera first and avoids unloading reusable `cozy-llama`
        //    TE weights unless free VRAM remains below `needed_decode_bytes` (or retry on OOM).
        let decode_t0 = Instant::now();
        let latent_4d = unpatchify_h3_image_rows(&denoised_rows, target_lat_h, target_lat_w)
            .map_err(|e| Error::Kernel(e.to_string()))?;
        let lc = cfg.dit.in_channels as usize;
        let needed_decode_bytes =
            estimate_h3_image_vae_decode_bytes(&cfg.vae_decoder, target_width, target_height);
        let chunk = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            needed_decode_bytes,
            || query_engine_free_vram(&engine),
            |force_llm| {
                reclaim_vram_for_vae_decode(&engine, needed_decode_bytes, llm_cache, force_llm);
            },
            |_is_retry| {
                // `H3ViTDecoder(Image2d)` was trained strictly with canonical 256×256 spatial
                // tiling; untiled or larger-tile decode produces severe 16×16 checkerboard grids.
                let mut dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
                let z_t = dec_ctx.from_host_f32(
                    &latent_4d,
                    [1, lc, target_lat_h as usize, target_lat_w as usize],
                )?;
                vae_bridge
                    .decode_image_rgb8(&mut dec_ctx, &z_t, true)
                    .map_err(map_h3_image_vae_decode_err)
            },
        )?;
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }
        let rgb = if raw_edit_source.is_some() && outpaint_mask.is_some() {
            maybe_preserve_edit_rgb8_masked(
                raw_edit_source.as_ref(),
                outpaint_mask.as_deref(),
                chunk.data,
                chunk.width as u32,
                chunk.height as u32,
                "minimax-h3-image",
            )?
        } else {
            chunk.data
        };
        let encoded = encode_rgb_with_format(
            &rgb,
            chunk.width as u32,
            chunk.height as u32,
            req.output_format,
        )?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            u64::from(img_idx) + 1,
            u64::from(num_images),
            decode_ms,
            total_steps_all + u64::from(img_idx) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: chunk.width as u32,
            height: chunk.height as u32,
            seed: img_seed,
        });
    }

    Ok((images, rewritten_prompt, false, peak_vram_bytes))
}

/// Resolved encoder (optional for pure T2I) + decoder checkpoints and component names for
/// `minimax-h3-image`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct ResolvedH3ImageVae {
    encoder: Option<(Arc<Checkpoint>, String)>,
    decoder_checkpoint: Arc<Checkpoint>,
    decoder_component: String,
}

/// Resolve the `(optional encoder, required decoder)` VAE checkpoints and component names for
/// `minimax-h3-image`.
///
/// Always prefers `primary_checkpoint` over an optional companion `vae_checkpoint`, and explicitly
/// excludes 3D `"video_vae"` (`patch_size_t = 4`, `Conv3d`) from `dec_ck` because it is never
/// valid for [`minimax_h3::video_vae::decoder::H3DecoderMode::Image2d`].
///
/// `encoder` is optional because pure T2I (`references == []`) skips downloading the on-demand
/// `vae_encoder` component in Calcifer; `H3VaeEncoder` is lazily loaded only when a request
/// supplies reference images.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn resolve_h3_image_vae_components(
    primary_checkpoint: &Arc<Checkpoint>,
    vae_checkpoint: Option<&Arc<Checkpoint>>,
) -> Result<ResolvedH3ImageVae> {
    let find_comp = |names: &[&str]| -> Option<(Arc<Checkpoint>, String)> {
        for ck in std::iter::once(primary_checkpoint).chain(vae_checkpoint) {
            for &name in names {
                if ck.header().component(name).is_some() {
                    return Some((Arc::clone(ck), name.to_owned()));
                }
            }
        }
        None
    };

    let encoder = find_comp(&["vae_encoder", "vae", "video_vae"]);
    let (decoder_checkpoint, decoder_component) =
        find_comp(&["vae_decoder", "vae"]).ok_or_else(|| {
            Error::Config(
                "minimax-h3-image is missing required 2D `vae_decoder`/`vae` component in Load.models (3D `video_vae` is incompatible with H3DecoderMode::Image2d)"
                    .into(),
            )
        })?;
    Ok(ResolvedH3ImageVae {
        encoder,
        decoder_checkpoint,
        decoder_component,
    })
}

/// Build the exact [`WarmRunnerKey`] for `minimax-h3-image` (`MinimaxH3ImagePipeline` +
/// `H3ImageVaeBridge`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_minimax_h3_image_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    encoder_sha256: Option<&str>,
    encoder_comp_name: Option<&str>,
    decoder_sha256: &str,
    decoder_comp_name: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::MinimaxH3Image,
        device,
        vram_budget_bytes,
        primary_sha256,
        decoder_sha256,
        quant_policy,
    )
    .with_companion("vae_encoder", encoder_sha256.unwrap_or("none"))
    .with_companion("vae_encoder_comp", encoder_comp_name.unwrap_or("none"))
    .with_companion("vae_decoder_comp", decoder_comp_name)
}

/// Resident GPU runner for `ModelFamily::MinimaxH3Image` cached across warm invokes.
#[cfg(feature = "cuda")]
pub(crate) struct WarmMinimaxH3ImageRunner {
    pipeline: MinimaxH3ImagePipeline,
    vae_bridge: H3ImageVaeBridge,
    active_adapters: Vec<WarmAdapterKey>,
}

#[cfg(feature = "cuda")]
impl WarmMinimaxH3ImageRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.vae_bridge.clear_graph_state();
        self.pipeline.engine().release_ephemeral_buffers();
        self.pipeline.engine().reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }
}

/// Live CUDA GPU execution for `ModelFamily::MinimaxH3Image`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_minimax_h3_image_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &MinimaxH3ImageRequest,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    warm_cache: &ConstructionWarmCache,
    device: i32,
    target_devices: &[i32],
    ulysses_runtime: Option<Arc<UlyssesRuntime>>,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&H3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let ResolvedH3ImageVae {
        encoder: enc_source,
        decoder_checkpoint: dec_ck,
        decoder_component: dec_comp_name,
    } = resolve_h3_image_vae_components(&primary_checkpoint, vae_checkpoint.as_ref())?;

    let quant_policy = QuantPolicy::auto();
    let requested_adapters = crate::lora_slots::transformer_adapter_keys(lora_slots);
    let warm_key = build_minimax_h3_image_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        enc_source.as_ref().map(|(ck, _)| ck.id().sha256.as_str()),
        enc_source.as_ref().map(|(_, name)| name.as_str()),
        &dec_ck.id().sha256,
        &dec_comp_name,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::MinimaxH3Image(mut runner)) => {
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set = crate::lora_slots::load_transformer_lora_set(
                    "minimax-h3-image",
                    lora_slots,
                )?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "minimax-h3-image hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }
            *runner
        }
        _ => {
            let _ = send_stage_frame(writer, request_id, &format!("loading transformer on GPU {device}"));
            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;

            let dit_comp = primary_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let cfg = MinimaxH3ImageConfig::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                "transformer",
                quant_policy.clone(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let weights = MinimaxH3ImageWeights::load(&cfg, &dit_loader)?;
            let lora_set =
                crate::lora_slots::load_transformer_lora_set("minimax-h3-image", lora_slots)?;
            let pipeline =
                MinimaxH3ImagePipeline::new(Arc::clone(&engine), weights).with_loras(lora_set);

            let _ = send_stage_frame(writer, request_id, &format!("loading decoder on GPU {device}"));
            let dec_comp = dec_ck
                .component(&dec_comp_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dec_cfg = H3ViTDecoderConfig::from_component(dec_comp, H3DecoderMode::Image2d)
                .map_err(|e| {
                    Error::Config(format!("minimax-h3-image VAE 2D decoder config: {e}"))
                })?;
            let dec_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                dec_ck,
                &dec_comp_name,
                quant_policy,
            )?;
            let decoder = H3ViTDecoder::load(dec_cfg, &dec_loader).map_err(|e| {
                Error::Config(format!("minimax-h3-image VAE 2D decoder init: {e}"))
            })?;
            let vae_bridge =
                H3ImageVaeBridge::decoder_only(decoder).map_err(|e| Error::Config(e.to_string()))?;

            WarmMinimaxH3ImageRunner {
                pipeline,
                vae_bridge,
                active_adapters: requested_adapters,
            }
        }
    };

    // Lazily load `H3VaeEncoder` ONLY when reference images are supplied (pure T2I skips
    // downloading `vae_encoder` weights in Calcifer).
    if !req.references.is_empty() && !warm.vae_bridge.has_encoder() {
        let (enc_ck, enc_comp_name) = enc_source.ok_or_else(|| {
            Error::Config(
                "minimax-h3-image reference request requires `vae_encoder` weights, but no `vae_encoder`/`vae` component was bound in Load.models"
                    .into(),
            )
        })?;
        let enc_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(warm.pipeline.engine()),
            enc_ck,
            &enc_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let encoder = H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &enc_loader).map_err(
            |e| {
                Error::Config(format!(
                    "minimax-h3-image VAE encoder init for reference request (component `{enc_comp_name}`): {e}"
                ))
            },
        )?;
        warm.vae_bridge.set_encoder(encoder);
    }

    // Register the active engine (including freshly built cold runners) while held out of
    // `warm_cache` so `ensure_vram_for_llm_load` and `LlmClientCheckout::drop` account for its
    // live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard = llm_cache
        .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(warm.pipeline.engine())));

    let multi_gpu_cfg = if target_devices.len() > 1 {
        ulysses_runtime.map(|rt| H3ImageMultiGpuConfig {
            target_devices,
            ulysses_runtime: rt,
            primary_checkpoint: Arc::clone(&primary_checkpoint),
            lora_slots: lora_slots.to_vec(),
            requested_adapters: warm.active_adapters.clone(),
            vram_budget_bytes,
            vram_cap_bytes,
            sidecar_path,
            quant_policy: QuantPolicy::auto(),
        })
    } else {
        warm.pipeline.set_dist(None);
        None
    };

    let res = execute_minimax_h3_image_with_components_inner(
        request_id,
        req,
        &mut warm.pipeline,
        &mut warm.vae_bridge,
        llm_cfg,
        expander_slot,
        llm_cache,
        multi_gpu_cfg.as_ref(),
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::MinimaxH3Image(Box::new(warm)));
    }
    res
}

#[cfg(test)]
mod tests {
    use minimax_h3::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig};
    use minimax_h3::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
    use minimax_h3::{MinimaxH3Config, MinimaxH3Modulation, MinimaxH3Variant};
    use platform::ipc::LocalListener;
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::weights::WeightLoader;

    use super::*;

    #[test]
    fn minimax_h3_image_request_validation_cozy_llama_and_real_6step_cpu_pipeline() {
        // 1. Validate default 4 MP canvas, explicit 16 MP aspect snapping, & refusal of out-of-range megapixels.
        let req_default = MinimaxH3ImageRequest::from_payload(
            &json!({"prompt": "emerald teapot"}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req_default.megapixels, 4.0);
        assert_eq!((req_default.width, req_default.height), (2048, 2048));

        let req_default_16_9 = MinimaxH3ImageRequest::from_payload(
            &json!({"prompt": "emerald teapot", "aspect_ratio": "16:9"}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req_default_16_9.megapixels, 4.0);
        assert_eq!((req_default_16_9.width, req_default_16_9.height), (2720, 1536));

        let req_16mp = MinimaxH3ImageRequest::from_payload(
            &json!({"prompt": "emerald teapot", "aspect_ratio": "16:9", "megapixels": 16.0}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req_16mp.megapixels, 16.0);
        assert_eq!((req_16mp.width, req_16mp.height), (5472, 3072));
        assert!(
            MinimaxH3ImageRequest::from_payload(
                &json!({"megapixels": 2.0}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );

        // 2. End-to-end 6-step PDD CPU pipeline + mock `cozy-llama` Qwen3-VL server + H3ImageVaeBridge!
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("h3-img-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            32,
            4,
            vec![1; 4],
            vec![49],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let engine = Engine::cpu(SmArch::Sm120);
        let mut dit = MinimaxH3Config::fl2va();
        dit.variant = MinimaxH3Variant::Custom;
        dit.modulation = MinimaxH3Modulation::Full;
        dit.hidden_size = 32;
        dit.num_attention_heads = 2;
        dit.attention_head_dim = 16;
        dit.ffn_dim = 64;
        dit.num_layers = 1;
        dit.num_refiner_layers = 1;
        dit.in_channels = 24;
        dit.audio_in_channels = 0;
        dit.text_dim = 32;
        dit.freq_dim = 16;
        dit.time_embed_hidden_dim = 32;
        dit.time_embed_dim = 32;
        dit.rope_freq_dim = 2; // rotary_dim = 2 * 3 * 2 = 12 <= 16

        let enc_cfg = H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 24,
            block_out_channels: vec![8, 8],
            layers_per_block: 1,
            spatial_downsample_factors: vec![2, 2],
            temporal_downsample_factors: vec![2, 2],
            norm_num_groups: 4,
            norm_eps: 1e-6,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        };
        let dec_cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Image2d,
            latent_channels: 24,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_dim_ratio: 0.5,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            patch_size_t: 1,
            patch_size_s: 4,
            clip_length: 1,
            token_drop: 0,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        };
        let mut h3_img_cfg = MinimaxH3ImageConfig::canonical();
        h3_img_cfg.dit = dit;
        h3_img_cfg.vae_encoder = enc_cfg.clone();
        h3_img_cfg.vae_decoder = dec_cfg.clone();

        let mut pipeline = MinimaxH3ImagePipeline::synthetic(
            Arc::clone(&engine),
            h3_img_cfg,
            QuantLane::Bf16,
            19,
        )
        .unwrap();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 23);
        let encoder = H3VaeEncoder::load(enc_cfg, &vae_loader).unwrap();
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).unwrap();
        let mut bridge = H3ImageVaeBridge::new(encoder, decoder).unwrap();

        let req = MinimaxH3ImageRequest {
            prompt: "hand-blown glass lantern".into(),
            width: 8,
            height: 8,
            explicit_dimensions: true,
            megapixels: 16.0,
            aspect_ratio: Some("1:1".into()),
            references: Vec::new(),
            has_edit_target: false,
            edit_frame: None,
            prompt_upsampling: false,
            seed: 9,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
        };
        let mut sink = Vec::new();
        let (images, rewritten, cancelled, _peak) = execute_minimax_h3_image_with_components(
            "req-h3-img-1",
            &req,
            &mut pipeline,
            &mut bridge,
            &llm_cfg,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        srv.join().unwrap();

        assert!(!cancelled);
        assert!(rewritten.is_none());
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].width, images[0].height), (8, 8));
        assert_eq!(&images[0].png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_minimax_h3_image_conditioning_cached(
                "missing llm",
                &[],
                32,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn resolve_h3_image_vae_prefers_primary_checkpoint_and_refuses_3d_video_vae_decoder() {
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let mk_ck = |comp_names: &[&str]| -> Arc<Checkpoint> {
            let comps = comp_names
                .iter()
                .map(|&name| Component {
                    name: name.to_owned(),
                    class: ClassRef::new("diffusers", "0.36.0", "Dummy"),
                    config: Config::new(),
                    tensors: Vec::new(),
                    assets: BTreeMap::new(),
                    config_file: None,
                })
                .collect();
            let header = Header::new(Vec::new(), None, comps, Metadata::new()).unwrap();
            let obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint(&obj).unwrap())
        };

        // 1. Primary has split `vae_encoder` + `vae_decoder`, companion has 3D `video_vae` (e.g. minimax-h3).
        //    Must choose primary's `vae_encoder` and `vae_decoder` (NOT companion's `video_vae`).
        let primary_split = mk_ck(&["transformer", "vae_encoder", "vae_decoder"]);
        let companion_3d = mk_ck(&["video_vae"]);
        let resolved = resolve_h3_image_vae_components(&primary_split, Some(&companion_3d)).unwrap();
        let (enc_ck, enc_comp) = resolved.encoder.as_ref().expect("encoder resolved");
        assert!(Arc::ptr_eq(enc_ck, &primary_split));
        assert_eq!(enc_comp, "vae_encoder");
        assert!(Arc::ptr_eq(&resolved.decoder_checkpoint, &primary_split));
        assert_eq!(resolved.decoder_component, "vae_decoder");

        // 2. Primary has only `transformer`, companion has only 3D `video_vae`:
        //    encoder can fall back to `video_vae`, but decoder MUST refuse `video_vae` loudly!
        let primary_dit_only = mk_ck(&["transformer"]);
        let Err(err) = resolve_h3_image_vae_components(&primary_dit_only, Some(&companion_3d)) else {
            panic!("3D video_vae must never be selected for Image2d decoder");
        };
        let msg = err.to_string();
        assert!(
            msg.contains("video_vae") && msg.contains("Image2d"),
            "unexpected error message: {msg}"
        );

        // 3. Companion with 2D `vae_decoder` + `vae_encoder` works when primary has only `transformer`.
        let companion_2d = mk_ck(&["vae_encoder", "vae_decoder"]);
        let resolved2 =
            resolve_h3_image_vae_components(&primary_dit_only, Some(&companion_2d)).unwrap();
        let (enc_ck2, enc_comp2) = resolved2.encoder.as_ref().expect("companion encoder resolved");
        assert!(Arc::ptr_eq(enc_ck2, &companion_2d));
        assert_eq!(enc_comp2, "vae_encoder");
        assert!(Arc::ptr_eq(&resolved2.decoder_checkpoint, &companion_2d));
        assert_eq!(resolved2.decoder_component, "vae_decoder");

        // 4. Pure T2I: primary has ONLY `transformer` + `vae_decoder` (no `vae_encoder` bound at all).
        //    Must succeed with `encoder == None` so pure T2I never requires `vae_encoder` weights!
        let primary_t2i = mk_ck(&["transformer", "vae_decoder"]);
        let resolved3 = resolve_h3_image_vae_components(&primary_t2i, None).unwrap();
        assert!(resolved3.encoder.is_none());
        assert!(Arc::ptr_eq(&resolved3.decoder_checkpoint, &primary_t2i));
        assert_eq!(resolved3.decoder_component, "vae_decoder");
    }

    #[test]
    fn minimax_h3_image_pure_t2i_runs_decoder_only_and_lazy_encoder_enables_references() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("h3-img-lazy-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            32,
            4,
            vec![1; 4],
            vec![49],
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let engine = Engine::cpu(SmArch::Sm120);
        let mut dit = MinimaxH3Config::fl2va();
        dit.variant = MinimaxH3Variant::Custom;
        dit.modulation = MinimaxH3Modulation::Full;
        dit.hidden_size = 32;
        dit.num_attention_heads = 2;
        dit.attention_head_dim = 16;
        dit.ffn_dim = 64;
        dit.num_layers = 1;
        dit.num_refiner_layers = 1;
        dit.in_channels = 24;
        dit.audio_in_channels = 0;
        dit.text_dim = 32;
        dit.freq_dim = 16;
        dit.time_embed_hidden_dim = 32;
        dit.time_embed_dim = 32;
        dit.rope_freq_dim = 2;

        let enc_cfg = H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 24,
            block_out_channels: vec![8, 8],
            layers_per_block: 1,
            spatial_downsample_factors: vec![2, 2],
            temporal_downsample_factors: vec![2, 2],
            norm_num_groups: 4,
            norm_eps: 1e-6,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        };
        let dec_cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Image2d,
            latent_channels: 24,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_dim_ratio: 0.5,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            patch_size_t: 1,
            patch_size_s: 4,
            clip_length: 1,
            token_drop: 0,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        };
        let mut h3_img_cfg = MinimaxH3ImageConfig::canonical();
        h3_img_cfg.dit = dit;
        h3_img_cfg.vae_encoder = enc_cfg.clone();
        h3_img_cfg.vae_decoder = dec_cfg.clone();

        let mut pipeline =
            MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), h3_img_cfg, QuantLane::Bf16, 17)
                .unwrap();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 19);
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).unwrap();
        // Pure T2I initializes bridge decoder-only (NO `H3VaeEncoder` loaded!).
        let mut bridge = H3ImageVaeBridge::decoder_only(decoder).unwrap();
        assert!(!bridge.has_encoder());

        let t2i_req = MinimaxH3ImageRequest {
            prompt: "minimal ceramic bowl on linen".into(),
            width: 8,
            height: 8,
            explicit_dimensions: true,
            megapixels: 2.0,
            aspect_ratio: Some("1:1".into()),
            references: Vec::new(),
            has_edit_target: false,
            edit_frame: None,
            prompt_upsampling: false,
            seed: 5,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
        };
        let mut sink = Vec::new();
        let (images, _rewritten, cancelled, _peak) = execute_minimax_h3_image_with_components(
            "req-h3-img-t2i-decoder-only",
            &t2i_req,
            &mut pipeline,
            &mut bridge,
            &llm_cfg,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert!(images[0].png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Reference encoding on a decoder-only bridge fails with a clear contextual error.
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let ref_rgb = vec![128_u8; 8 * 8 * 3];
        let noise = vec![0.0_f32; 24 * 2 * 2];
        let err = bridge
            .encode_reference_rgb8(&ctx, &ref_rgb, 8, 8, &noise, false)
            .expect_err("decoder-only bridge must refuse reference encoding without encoder");
        assert!(
            err.to_string().contains("H3VaeEncoder"),
            "unexpected error: {err}"
        );

        // Once lazily attached via `set_encoder`, reference encoding works cleanly.
        let encoder = H3VaeEncoder::load(enc_cfg, &vae_loader).unwrap();
        bridge.set_encoder(encoder);
        assert!(bridge.has_encoder());
        let lat = bridge
            .encode_reference_rgb8(&ctx, &ref_rgb, 8, 8, &noise, false)
            .unwrap();
        assert_eq!(lat.shape(), &[1, 24, 2, 2]);
        srv.join().unwrap();
    }

    #[test]
    fn minimax_h3_image_rewrites_mentions_and_inherits_picture_1_aspect_ratio() {
        let mut inputs = BTreeMap::new();
        inputs.insert("in0".into(), PathBuf::from("/tmp/portrait.png"));
        inputs.insert("in1".into(), PathBuf::from("/tmp/jacket.png"));

        let req = MinimaxH3ImageRequest::from_payload(
            &json!({
                "instructions": {
                    "text": "dress <model.1> in <jacket> on a rooftop",
                    "references": [
                        {"key": "model.1", "type": "image", "input": "in0"},
                        {"key": "jacket", "type": "image", "input": "in1"}
                    ]
                },
                "megapixels": 16.0
            }),
            "image",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            req.prompt,
            "dress <Picture 1> in <Picture 2> on a rooftop"
        );
        assert!(req.aspect_ratio.is_none());
        assert!(!req.explicit_dimensions);

        // Portrait 9:16 Picture 1 -> inherits portrait aspect ratio (height > width).
        let (tw, th) =
            resolve_minimax_h3_image_target_canvas(&req, Some((1080, 1920)), H3_IMAGE_GRID).unwrap();
        assert!(th > tw, "expected portrait canvas, got {tw}x{th}");
        assert_eq!((tw, th), (3072, 5472));

        // Explicit `aspect_ratio` overrides Picture 1's aspect ratio.
        let req_square = MinimaxH3ImageRequest::from_payload(
            &json!({
                "prompt": "editorial portrait",
                "aspect_ratio": "1:1",
                "megapixels": 16.0
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        let (sw, sh) =
            resolve_minimax_h3_image_target_canvas(&req_square, Some((1080, 1920)), H3_IMAGE_GRID)
                .unwrap();
        assert_eq!(sw, sh);
        assert!(!req.prompt_upsampling);
        assert!(!req_square.prompt_upsampling);

        // Expander-recommended aspect ratio overrides Picture 1's aspect ratio when user left
        // `aspect_ratio` unset, while explicit user `aspect_ratio` still wins.
        let (ew, eh) = resolve_minimax_h3_image_target_canvas_with_override(
            &req,
            Some("16:9"),
            Some((1080, 1920)),
            H3_IMAGE_GRID,
        )
        .unwrap();
        assert_eq!((ew, eh), (5472, 3072));
        let (uw, uh) = resolve_minimax_h3_image_target_canvas_with_override(
            &req_square,
            Some("16:9"),
            Some((1080, 1920)),
            H3_IMAGE_GRID,
        )
        .unwrap();
        assert_eq!(uw, uh);

        let req_no_up = MinimaxH3ImageRequest::from_payload(
            &json!({"prompt": "raw edit", "prompt_upsampling": false}),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(!req_no_up.prompt_upsampling);
        assert_eq!(req_no_up.megapixels, 4.0);
        assert_eq!((req_no_up.width, req_no_up.height), (2048, 2048));

        // `edit_frame` parses cleanly, rejects invalid frames, and drives framed target canvas.
        let req_framed = MinimaxH3ImageRequest::from_payload(
            &json!({
                "prompt": {
                    "text": "extend <portrait> into cinema wide shot",
                    "references": [{"key": "portrait", "type": "image", "file": "p1", "role": "edit"}]
                },
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(req_framed.has_edit_target);
        assert_eq!(
            req_framed.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (fw, fh) = resolve_minimax_h3_image_target_canvas_with_override(
            &req_framed,
            Some("9:16"),
            Some((768, 1024)),
            H3_IMAGE_GRID,
        )
        .unwrap();
        assert!(fw > fh, "2x horizontal outpaint of 3:4 must stay landscape, got {fw}x{fh}");
        assert!(
            MinimaxH3ImageRequest::from_payload(
                &json!({"prompt": "bad", "edit_frame": {"x": 2.0, "y": 0.0, "w": 0.5, "h": 1.0}}),
                "generate",
                &inputs,
            )
            .is_err()
        );

        let req_up = MinimaxH3ImageRequest::from_payload(
            &json!({"prompt": "opt-in edit", "prompt_upsampling": true}),
            "generate",
            &inputs,
        )
        .unwrap();
        assert!(req_up.prompt_upsampling);
    }

    #[test]
    fn minimax_h3_image_expander_flow_releases_expander_and_encodes_minimax_h3_image_mode() {
        use executor_api::{Command, RESULT_DOCUMENT, read_frame, write_frame};
        use std::sync::Mutex;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("h3-img-exp-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();

        let captured_prompts = Arc::new(Mutex::new(Vec::<(String, String, Option<String>)>::new()));
        let released = Arc::new(Mutex::new(Vec::<String>::new()));
        let cap_srv = Arc::clone(&captured_prompts);
        let rel_srv = Arc::clone(&released);

        let srv = std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .expect("open own process handle")
                .expect("own process handle");
            let Ok(Some(mut stream)) = listener.accept_unless(&own) else {
                return;
            };
            let mut prepared: BTreeMap<String, (String, Value)> = BTreeMap::new();
            while let Ok(Some(raw)) = read_frame(&mut stream) {
                let Ok(cmd) = Command::decode(&raw) else {
                    break;
                };
                match cmd {
                    Command::Hello => {
                        let _ = write_frame(
                            &mut stream,
                            &json!({"reply": "hello", "ok": true, "runtime_version": "mock"}),
                        );
                    }
                    Command::Start(_) => {
                        let _ = write_frame(&mut stream, &json!({"reply": "start", "ok": true}));
                    }
                    Command::Load(_) => {
                        let _ = write_frame(&mut stream, &json!({"reply": "load", "ok": true}));
                    }
                    Command::Release(rel) => {
                        rel_srv.lock().unwrap().extend(rel.constructions);
                    }
                    Command::Map(map) => {
                        if map.level == executor_api::Level::Ram {
                            rel_srv.lock().unwrap().push(map.construction);
                        }
                        let _ = write_frame(&mut stream, &json!({"reply": "map", "ok": true}));
                    }
                    Command::PrepareRequest(req) => {
                        let mode = req
                            .payload
                            .0
                            .get("mode")
                            .and_then(Value::as_str)
                            .unwrap_or("encode_hidden_states")
                            .to_owned();
                        prepared.insert(req.request_id.clone(), (mode, req.payload.0.clone()));
                        let _ = write_frame(
                            &mut stream,
                            &json!({"reply": "prepare_request", "ok": true, "request_id": req.request_id}),
                        );
                    }
                    Command::Invoke(inv) => {
                        let (mode, payload) = prepared.remove(&inv.request_id).unwrap();
                        let prompt = payload
                            .get("prompt")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let qmode = payload
                            .get("qwen3vl_mode")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        cap_srv
                            .lock()
                            .unwrap()
                            .push((mode.clone(), prompt.clone(), qmode));

                        std::fs::create_dir_all(&inv.spool).unwrap();
                        if mode == "generate" {
                            let doc = json!({
                                "text": "planning subjects</think>{\"expanded_caption\":\"The woman in <Picture 1> is <Subject 1>. The target image shows <Subject 1> standing in a sunlit desert holding a sword.\",\"target_aspect_ratio\":\"3:4\"}",
                                "finish_reason": "stop",
                            });
                            std::fs::write(
                                inv.spool.join(RESULT_DOCUMENT),
                                serde_json::to_vec(&doc).unwrap(),
                            )
                            .unwrap();
                        } else {
                            let fname = "tensor-hidden_states.safetensors";
                            let data_bytes = vec![0x3c, 0x00].repeat(4 * 32);
                            let header = json!({
                                "hidden_states": {
                                    "dtype": "BF16",
                                    "shape": [4, 32],
                                    "data_offsets": [0, data_bytes.len()]
                                }
                            })
                            .to_string();
                            let hbytes = header.as_bytes();
                            let mut buf = Vec::new();
                            buf.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
                            buf.extend_from_slice(hbytes);
                            buf.extend_from_slice(&data_bytes);
                            std::fs::write(inv.spool.join(fname), &buf).unwrap();

                            let doc = json!({
                                "artifact": {"filename": fname},
                                "seq_len": 4,
                                "hidden_dim": 32,
                                "token_tags": [1, 0, 0, 1],
                                "captured_layers": ["l_out-49"]
                            });
                            std::fs::write(
                                inv.spool.join(RESULT_DOCUMENT),
                                serde_json::to_vec(&doc).unwrap(),
                            )
                            .unwrap();
                        }
                        let _ = write_frame(
                            &mut stream,
                            &json!({
                                "reply": "invoke",
                                "ok": true,
                                "request_id": inv.request_id,
                                "outcome": {"terminal": "succeeded"},
                            }),
                        );
                    }
                    _ => {
                        let _ = write_frame(&mut stream, &json!({"reply": "ok", "ok": true}));
                    }
                }
            }
        });

        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            weights_fingerprint: Some("te-fp".into()),
            ..LlmClientConfig::default()
        };
        let expander = H3ImageExpanderSlot {
            snapshot: PathBuf::from("sha256:expander"),
            store: None,
            component: "model".into(),
            estimated_weight_bytes: 29 * 1024 * 1024 * 1024,
            t2i_system: "T2I sys".into(),
            t2i_task: "T2I: {}".into(),
            edit_task: "Edit task.\n".into(),
        };
        let exp_cfg = expander_llm_config(&llm_cfg, &expander);
        assert!(exp_cfg.weights_fingerprint.is_none());
        assert_eq!(exp_cfg.estimated_weight_bytes, Some(29 * 1024 * 1024 * 1024));
        assert_eq!(exp_cfg.construction, "minimax-h3-image-expander");

        let engine = Engine::cpu(SmArch::Sm120);
        let mut dit = MinimaxH3Config::fl2va();
        dit.variant = MinimaxH3Variant::Custom;
        dit.modulation = MinimaxH3Modulation::Full;
        dit.hidden_size = 32;
        dit.num_attention_heads = 2;
        dit.attention_head_dim = 16;
        dit.ffn_dim = 64;
        dit.num_layers = 1;
        dit.num_refiner_layers = 1;
        dit.in_channels = 24;
        dit.audio_in_channels = 0;
        dit.text_dim = 32;
        dit.freq_dim = 16;
        dit.time_embed_hidden_dim = 32;
        dit.time_embed_dim = 32;
        dit.rope_freq_dim = 2;

        let enc_cfg = H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 24,
            block_out_channels: vec![8, 8],
            layers_per_block: 1,
            spatial_downsample_factors: vec![2, 2],
            temporal_downsample_factors: vec![2, 2],
            norm_num_groups: 4,
            norm_eps: 1e-6,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        };
        let dec_cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Image2d,
            latent_channels: 24,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_dim_ratio: 0.5,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            patch_size_t: 1,
            patch_size_s: 4,
            clip_length: 1,
            token_drop: 0,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 24],
            latents_std: vec![1.0; 24],
        };
        let mut h3_img_cfg = MinimaxH3ImageConfig::canonical();
        h3_img_cfg.dit = dit;
        h3_img_cfg.vae_encoder = enc_cfg.clone();
        h3_img_cfg.vae_decoder = dec_cfg.clone();

        let mut pipeline = MinimaxH3ImagePipeline::synthetic(
            Arc::clone(&engine),
            h3_img_cfg,
            QuantLane::Bf16,
            31,
        )
        .unwrap();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 37);
        let encoder = H3VaeEncoder::load(enc_cfg, &vae_loader).unwrap();
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).unwrap();
        let mut bridge = H3ImageVaeBridge::new(encoder, decoder).unwrap();

        let req = MinimaxH3ImageRequest {
            prompt: "<Picture 1> standing in a desert holding a sword".into(),
            width: 8,
            height: 8,
            explicit_dimensions: true,
            megapixels: 16.0,
            aspect_ratio: None,
            references: vec![ImageInputSource::InlineRgb {
                width: 8,
                height: 8,
                rgb: vec![128u8; 8 * 8 * 3],
            }],
            has_edit_target: false,
            edit_frame: None,
            prompt_upsampling: true,
            seed: 42,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
        };
        let cache = SharedLlmClientCache::new();
        let mut sink = Vec::new();
        let (images, rewritten, cancelled, _peak) = execute_minimax_h3_image_with_components(
            "req-h3-img-exp-1",
            &req,
            &mut pipeline,
            &mut bridge,
            &llm_cfg,
            Some(&expander),
            Some(&cache),
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        drop(cache);
        let _ = srv.join();

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!(
            rewritten.as_deref(),
            Some(
                "The woman in <Picture 1> is <Subject 1>. The target image shows <Subject 1> standing in a sunlit desert holding a sword."
            )
        );
        assert!(
            released
                .lock()
                .unwrap()
                .contains(&"minimax-h3-image-expander".to_owned()),
            "expected expander construction release before loading text_encoder: {:?}",
            released.lock().unwrap()
        );
        let calls = captured_prompts.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "generate");
        assert!(calls[0].1.contains("Edit task."));
        assert!(calls[0].1.contains("<Picture 1> [aspect_ratio 1:1]<__media__>"));
        assert_eq!(calls[1].0, "encode_hidden_states");
        assert_eq!(calls[1].1, rewritten.unwrap());
        assert_eq!(calls[1].2.as_deref(), Some("minimax_h3_image"));
    }

    #[test]
    fn pre_vae_decode_vram_guard_uses_actual_decode_working_set_and_retries_once_on_oom() {
        let gib = 1024u64 * 1024 * 1024;
        let dec_cfg = MinimaxH3ImageConfig::canonical().vae_decoder;
        let need_4mp = estimate_h3_image_vae_decode_bytes(&dec_cfg, 2048, 2048);
        let need_16mp = estimate_h3_image_vae_decode_bytes(&dec_cfg, 4096, 4096);
        assert!(need_4mp > 128 * 1024 * 1024, "expected non-trivial 4 MP decode estimate, got {need_4mp}");
        assert!(
            need_16mp > need_4mp,
            "16 MP decode working set ({need_16mp}) must exceed 4 MP ({need_4mp})"
        );

        // 1. Free VRAM above estimated decode working set and decode succeeds -> zero reclaims, 1 attempt.
        let mut reclaims = Vec::new();
        let mut attempts = 0usize;
        let out = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp + 2 * gib),
            |force| reclaims.push(force),
            |_| {
                attempts += 1;
                Ok::<_, Error>("decoded-ok")
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-ok");
        assert!(reclaims.is_empty());
        assert_eq!(attempts, 1);

        // 2. Free VRAM below estimated decode working set -> pre-decode soft reclaim (`force = false`).
        let mut reclaims = Vec::new();
        let mut attempts = 0usize;
        let out = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp / 2),
            |force| reclaims.push(force),
            |_| {
                attempts += 1;
                Ok::<_, Error>("decoded-after-soft-reclaim")
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-after-soft-reclaim");
        assert_eq!(reclaims, vec![false]);
        assert_eq!(attempts, 1);

        // 3. First decode returns `Error::OutOfMemory` -> aggressive reclaim (`force = true`) + single retry succeeds.
        let mut reclaims = Vec::new();
        let mut attempts = 0usize;
        let out = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp + 2 * gib),
            |force| reclaims.push(force),
            |_| {
                attempts += 1;
                if attempts == 1 {
                    Err(map_h3_image_vae_decode_err(
                        minimax_h3::MinimaxH3Error::Strassen(Error::OutOfMemory(
                            "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY".into(),
                        )),
                    ))
                } else {
                    Ok("decoded-on-retry")
                }
            },
        )
        .unwrap();
        assert_eq!(out, "decoded-on-retry");
        assert_eq!(reclaims, vec![true]);
        assert_eq!(attempts, 2);

        // 4. Non-OOM error is NOT retried.
        let mut reclaims = Vec::new();
        let mut attempts = 0usize;
        let err = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp + 2 * gib),
            |force| reclaims.push(force),
            |_| {
                attempts += 1;
                Err::<(), _>(Error::Kernel("bad tensor shape".into()))
            },
        )
        .unwrap_err();
        assert!(!is_vram_oom_error(&err));
        assert!(reclaims.is_empty());
        assert_eq!(attempts, 1);

        // 5. Persistent OOM stops cleanly after 1 retry (returns Error::OutOfMemory).
        let mut reclaims = Vec::new();
        let mut attempts = 0usize;
        let err = decode_with_vram_guard_and_retry(
            "minimax-h3-image",
            need_4mp,
            || Some(need_4mp / 2),
            |force| reclaims.push(force),
            |_| {
                attempts += 1;
                Err::<(), _>(Error::OutOfMemory("still oom".into()))
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::OutOfMemory(_)));
        assert_eq!(reclaims, vec![false, true]);
        assert_eq!(attempts, 2);
    }

    #[test]
    fn plain_edit_target_preserves_native_reference_aspect_and_skips_pixel_paste_over() {
        let portrait_rgb = vec![42u8; 8 * 16 * 3];
        let mut plain_edit_refs = vec![(8u32, 16u32, portrait_rgb.clone())];
        let plain_edit_req = MinimaxH3ImageRequest {
            prompt: "place <Picture 1> on a wide sunlit terrace".into(),
            width: 2720,
            height: 1536,
            explicit_dimensions: false,
            megapixels: 4.0,
            aspect_ratio: Some("16:9".into()),
            references: Vec::new(),
            has_edit_target: true,
            edit_frame: None,
            prompt_upsampling: false,
            seed: 42,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
        };
        let (canvas, mask) =
            apply_explicit_h3_image_edit_frame(&plain_edit_req, &mut plain_edit_refs, H3_IMAGE_GRID)
                .unwrap();
        assert!(canvas.is_none());
        assert!(mask.is_none());
        assert_eq!((plain_edit_refs[0].0, plain_edit_refs[0].1), (8, 16));
        assert_eq!(plain_edit_refs[0].2, portrait_rgb);
        assert!(plain_edit_req.summary_features().get("edit_preserve").is_none());

        // Explicit Dual-Box Outpaint `edit_frame` still prepares Picture 1 and produces an outpaint mask.
        let mut outpaint_refs = vec![(32u32, 32u32, vec![120u8; 32 * 32 * 3])];
        let outpaint_req = MinimaxH3ImageRequest {
            width: 64,
            height: 32,
            explicit_dimensions: true,
            aspect_ratio: None,
            edit_frame: Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            }),
            ..plain_edit_req.clone()
        };
        let (outpaint_canvas, outpaint_mask) =
            apply_explicit_h3_image_edit_frame(&outpaint_req, &mut outpaint_refs, 8).unwrap();
        assert_eq!(outpaint_canvas, Some((64, 32)));
        assert_eq!((outpaint_refs[0].0, outpaint_refs[0].1), (64, 32));
        let mask = outpaint_mask.expect("explicit outpaint edit_frame must emit outpaint_mask");
        assert_eq!(mask.len(), 64 * 32);
        assert!(mask.contains(&0));
        assert!(mask.contains(&255));
        assert_eq!(
            outpaint_req.summary_features().get("edit_preserve"),
            Some(&Value::Bool(true))
        );

        // Explicit pure-crop `edit_frame` crops Picture 1 without generating an outpaint paste-over mask.
        let mut crop_refs = vec![(32u32, 32u32, vec![90u8; 32 * 32 * 3])];
        let crop_req = MinimaxH3ImageRequest {
            width: 16,
            height: 16,
            explicit_dimensions: true,
            aspect_ratio: None,
            edit_frame: Some(EditFrame {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
            }),
            ..plain_edit_req
        };
        let (crop_canvas, crop_mask) =
            apply_explicit_h3_image_edit_frame(&crop_req, &mut crop_refs, 8).unwrap();
        assert_eq!(crop_canvas, Some((16, 16)));
        assert_eq!((crop_refs[0].0, crop_refs[0].1), (16, 16));
        assert!(crop_mask.is_none());
        assert!(crop_req.summary_features().get("edit_preserve").is_none());
    }
}
