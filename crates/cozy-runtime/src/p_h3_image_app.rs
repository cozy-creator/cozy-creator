//! Real prompt-conditioned `p-h3-image` (Pruna AI) handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::PH3Image` execution to:
//! - Live `cozy-llama` IPC Qwen3-VL-4B decoder layers `[12, 18, 24, 30]` + post-final-norm
//!   layer `35` (`result_norm`) multimodal hidden-state extraction via [`crate::llm_client`]
//!   (supporting up to `PH3_IMAGE_MAX_PICTURES = 8` reference pictures) or precomputed
//!   `.safetensors` override (refusing silent fallback!).
//! - Strict-FP32 [`minimax_h3::TextConnector`] standardization, bias-free `12800 -> 5120`
//!   projection, destandardization, and token-0 `sink_embedding` replacement.
//! - Shared 638-tensor [`minimax_h3::runner::MinimaxH3Pipeline`] running the fixed 8-step
//!   `PH3_IMAGE_SIGMAS` schedule (with `upscale(denoise)` tail skipping and 4 dummy stereo audio
//!   rows packed alongside the target image and discarded before decode).
//! - Shared 4-for-1 [`minimax_h3::PH3ImageVaeBridge`] (`H3VaeEncoder` + `H3ViTDecoder(PH3Image3d)`)
//!   + PNG / lossless WebP output encoding.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use minimax_h3::p_h3_image::{
    PH3_IMAGE_AUDIO_LATENTS, PH3_IMAGE_DEFAULT_MEGAPIXELS, PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
    PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS, PH3_IMAGE_GRID, PH3_IMAGE_MAX_PICTURES,
    PH3_IMAGE_MAX_SIDE, PH3_IMAGE_MIN_SIDE, PH3_IMAGE_PATCH_SIZE, PH3_IMAGE_PICTURE_MAX_PIXELS,
    PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_SHIFT, PH3_IMAGE_STEPS, PH3_IMAGE_UPSCALE_PROMPT,
    PH3_IMAGE_VISION_PIXELS, PH3_UPSAMPLER_IMAGE_PIXELS, PH3ImageConfig, PH3ImageVaeBridge,
    TextConnector, build_ph3_image_packed_layout, draw_ph3_image_rng, format_ph3_upsampler_prompt,
    is_ph3_edit_prompt, pack_ph3_image_latents, ph3_image_sigmas_f32, ph3_image_step_timesteps,
    ph3_image_timesteps, ph3_upscale_first_step, size_at_area, size_in_range,
    unpatchify_h3_image_rows_tensor,
};
use minimax_h3::ref2va::{DeterministicNormalRng, Ref2VaPackedPlan};
use minimax_h3::runner::MinimaxH3Pipeline;
use minimax_h3::{H3DualSchedule, MinimaxH3Scheduler};
use serde_json::Value;
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use crate::dispatch::ModelFamily;
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::{Error, Result};
use tensorfs::store::Checkpoint;

use crate::edit_frame::{
    EditFrame, aspect_ratio_mismatches, prepare_edit_frame, resolve_effective_edit_frame,
};
use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_image_face_identity_post_pass,
};
use crate::llm_client::{
    LlmClientConfig, LlmRefMedia, LlmRgbImage, SharedLlmClientCache,
    resolve_p_h3_image_hidden_states_cached, resolve_p_h3_image_upsampler_caption,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, IpcStepCallbacks, ReferenceRole, encode_rgb_with_format,
    is_vram_oom_error, maybe_preserve_edit_rgb8_masked, parse_reference_role_field,
    reclaim_vram_for_vae_decode, record_edit_reference_index,
};
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame, send_stage_frame};
use crate::warm_cache::WarmRunnerKey;
#[cfg(feature = "cuda")]
use crate::warm_cache::{ConstructionWarmCache, WarmAdapterKey, WarmRunner};

#[cfg(feature = "cuda")]
use minimax_h3::looks_like_ph3_text_connector_component;
#[cfg(feature = "cuda")]
use minimax_h3::runner::MinimaxH3Weights;
#[cfg(feature = "cuda")]
use minimax_h3::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig};
#[cfg(feature = "cuda")]
use minimax_h3::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
#[cfg(feature = "cuda")]
use minimax_h3::{MinimaxH3Config, MinimaxH3Modulation};
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Validated `p-h3-image` request parsed during `PrepareRequest` / `Invoke`.
#[derive(Debug, Clone)]
pub struct PH3ImageRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_dimensions: bool,
    pub megapixels: f64,
    pub aspect_ratio: Option<String>,
    pub references: Vec<ImageInputSource>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present on a
    /// non-`upscale` run.
    pub has_edit_target: bool,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    /// Opt-in official `PrunaAI/P-Image-OSS` Qwen3.5-9B prompt upsampler (`prompt_upsampler`).
    pub prompt_upsampling: bool,
    pub upscale: bool,
    pub denoise: f64,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
}

/// Optional lazy `PrunaAI/P-Image-OSS` Qwen3.5-9B `prompt_upsampler` (`generate.models.expander`
/// or embedded `prompt_upsampler` component on the primary checkpoint).
#[derive(Debug, Clone)]
pub struct PH3ImageExpanderSlot {
    pub snapshot: PathBuf,
    pub store: Option<PathBuf>,
    pub component: String,
    pub estimated_weight_bytes: u64,
}

impl PH3ImageExpanderSlot {
    pub fn from_checkpoint(
        snapshot: PathBuf,
        store: Option<PathBuf>,
        component: String,
        checkpoint: &Checkpoint,
    ) -> Self {
        let estimated_weight_bytes =
            crate::llm_client::estimate_llm_component_stored_bytes(checkpoint, Some(&component));
        Self {
            snapshot,
            store,
            component,
            estimated_weight_bytes,
        }
    }
}

pub(crate) fn ph3_expander_llm_config(
    base: &LlmClientConfig,
    slot: &PH3ImageExpanderSlot,
) -> LlmClientConfig {
    let mut cfg = base.clone();
    cfg.model_snapshot = Some(slot.snapshot.clone());
    cfg.model_store = slot.store.clone();
    cfg.model_component = Some(slot.component.clone());
    cfg.weights_fingerprint = None;
    cfg.estimated_weight_bytes =
        (slot.estimated_weight_bytes > 0).then_some(slot.estimated_weight_bytes);
    cfg.construction = "p-h3-image-prompt-upsampler".to_owned();
    cfg
}

/// Rewrite `<key>` prompt mentions into 1-based `<Picture N>` tags in a single pass so Qwen3-VL
/// `Ref2va` binds each reference picture cleanly without key collisions.
pub fn rewrite_picture_mentions(prompt: &str, reference_keys: &[String]) -> String {
    if reference_keys.is_empty() || !prompt.contains('<') {
        return prompt.to_owned();
    }
    let mut replacements: BTreeMap<&str, String> = BTreeMap::new();
    for (idx, key) in reference_keys.iter().enumerate() {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            continue;
        }
        replacements
            .entry(trimmed)
            .or_insert_with(|| format!("<Picture {}>", idx + 1));
    }
    if replacements.is_empty() {
        return prompt.to_owned();
    }

    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('>') {
            let candidate = after_open[..close].trim();
            let lookup = candidate
                .get(..5)
                .filter(|head| head.eq_ignore_ascii_case("edit:"))
                .map_or(candidate, |_| candidate[5..].trim());
            if let Some(replacement) = replacements.get(lookup) {
                out.push_str(replacement);
                rest = &after_open[close + 1..];
                continue;
            }
        }
        out.push('<');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

/// Resolve the effective output canvas `(width, height)` for `p-h3-image`:
/// when `aspect_ratio` is `None` and explicit `width`/`height` were not specified, inherit
/// Picture 1's aspect ratio snapped to `PH3_IMAGE_GRID` at `req.megapixels` (preventing
/// stretched non-square `upscale` and default-aspect edits!).
pub fn resolve_ph3_target_canvas(
    req: &PH3ImageRequest,
    first_ref_wh: Option<(u32, u32)>,
    vae_grid: u32,
) -> Result<(u32, u32)> {
    if req.aspect_ratio.is_none()
        && !req.explicit_dimensions
        && vae_grid == PH3_IMAGE_GRID
        && let Some((rw, rh)) = first_ref_wh
        && rw > 0
        && rh > 0
    {
        if let Some(frame) = req.edit_frame {
            let (fw, fh) = frame.framed_dimensions(rw, rh);
            return PH3ImageConfig::canonical()
                .snap_canvas(f64::from(fw), f64::from(fh), req.megapixels)
                .map_err(|e| Error::Config(e.to_string()));
        }
        return PH3ImageConfig::canonical()
            .snap_canvas(f64::from(rw), f64::from(rh), req.megapixels)
            .map_err(|e| Error::Config(e.to_string()));
    }
    Ok((req.width, req.height))
}

impl PH3ImageRequest {
    /// Parse and validate a `p-h3-image` request payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        let empty = serde_json::Map::new();
        let obj = match payload {
            Value::Object(m) => m,
            Value::Null => &empty,
            _ => return Err("p-h3-image request payload must be a JSON object".into()),
        };
        let canonical = PH3ImageConfig::canonical();

        let upscale = entrypoint.to_ascii_lowercase().contains("upscale")
            || obj.get("upscale").and_then(Value::as_bool).unwrap_or(false);

        let mut extracted_prompt = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        let raw_prompt = if upscale && extracted_prompt.text.trim().is_empty() {
            PH3_IMAGE_UPSCALE_PROMPT.to_owned()
        } else {
            extracted_prompt.text.clone()
        };

        let denoise = match obj
            .get("denoise")
            .or_else(|| obj.get("strength"))
            .filter(|v| !v.is_null())
        {
            None => PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "`denoise` must be a finite number in (0.0, 1.0]".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!("p-h3-image `denoise` ({d}) must be in (0.0, 1.0]"));
                }
                d
            }
        };

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => {
                if upscale {
                    PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS
                } else {
                    PH3_IMAGE_DEFAULT_MEGAPIXELS
                }
            }
            Some(v) => {
                let mp = v
                    .as_f64()
                    .ok_or_else(|| "`megapixels` must be a number in [1.0, 16.0]".to_owned())?;
                if !mp.is_finite()
                    || mp < canonical.min_megapixels
                    || mp > canonical.max_megapixels
                {
                    return Err(format!(
                        "p-h3-image `megapixels` ({mp}) must be in [{}..={}]",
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
                if !(PH3_IMAGE_MIN_SIDE..=PH3_IMAGE_MAX_SIDE).contains(&w)
                    || !(PH3_IMAGE_MIN_SIDE..=PH3_IMAGE_MAX_SIDE).contains(&h)
                {
                    return Err(format!(
                        "p-h3-image dimensions ({w}x{h}) must be within {PH3_IMAGE_MIN_SIDE}..={PH3_IMAGE_MAX_SIDE}"
                    ));
                }
                if !w.is_multiple_of(PH3_IMAGE_GRID) || !h.is_multiple_of(PH3_IMAGE_GRID) {
                    return Err(format!(
                        "p-h3-image dimensions ({w}x{h}) must be multiples of {PH3_IMAGE_GRID}"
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
                    "p-h3-image requires either both `width` and `height`, or neither (`aspect_ratio`/`megapixels`)"
                        .into(),
                );
            }
        };

        let mut references = Vec::new();
        let mut reference_keys = Vec::new();
        let mut found_edit_target = false;
        if let Some(arr_val) = obj
            .get("pictures")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("reference_images"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`pictures`/`references` must be a JSON array".to_owned())?;
            if arr.len() > PH3_IMAGE_MAX_PICTURES {
                return Err(format!(
                    "p-h3-image accepts at most {PH3_IMAGE_MAX_PICTURES} reference pictures (got {})",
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
                found_edit_target = true;
            }
        } else if let Some(single) = obj
            .get("image")
            .or_else(|| obj.get("picture"))
            .filter(|v| !v.is_null())
        {
            let role = parse_reference_role_field(single)?;
            found_edit_target = role == ReferenceRole::Edit;
            references.push(ImageInputSource::from_json(single, inputs_map, "image")?);
        } else if !extracted_prompt.image_references.is_empty() {
            if extracted_prompt.image_references.len() > PH3_IMAGE_MAX_PICTURES {
                return Err(format!(
                    "p-h3-image accepts at most {PH3_IMAGE_MAX_PICTURES} reference pictures (got {})",
                    extracted_prompt.image_references.len()
                ));
            }
            found_edit_target = extracted_prompt.promote_edit_to_front();
            for (key, src) in extracted_prompt.image_references {
                reference_keys.push(key);
                references.push(src);
            }
        }
        let has_edit_target = !upscale && found_edit_target;

        let prompt = rewrite_picture_mentions(&raw_prompt, &reference_keys);

        if upscale && references.is_empty() {
            return Err("p-h3-image `upscale` requires an input picture (`image` or `pictures[0]`)".into());
        }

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

        let prompt_upsampling = match obj.get("prompt_upsampling").filter(|v| !v.is_null()) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "p-h3-image `prompt_upsampling` must be a boolean".to_owned())?,
        };
        if upscale && prompt_upsampling {
            return Err(
                "p-h3-image `upscale` does not support `prompt_upsampling: true`; omit it or pass `false`"
                    .to_owned(),
            );
        }

        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let edit_frame = EditFrame::parse_field(obj)?;
        let face_identity = FaceIdentityMode::parse_field(obj)?;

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
            upscale,
            denoise,
            seed,
            num_images,
            output_format,
            hidden_states_path,
            face_identity,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for r in &mut self.references {
            r.resolve_inputs(inputs_map);
        }
    }

    pub(crate) fn to_generation_params(&self) -> GenerationParams {
        let steps = if self.upscale {
            ph3_upscale_first_step(self.denoise)
                .map(|first| PH3_IMAGE_STEPS.saturating_sub(first).max(1))
                .unwrap_or(PH3_IMAGE_STEPS)
        } else {
            PH3_IMAGE_STEPS
        };
        GenerationParams {
            prompt: self.prompt.clone(),
            negative_prompt: String::new(),
            width: self.width,
            height: self.height,
            steps,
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
        f.insert("steps".into(), Value::from(self.to_generation_params().steps));
        f.insert("megapixels".into(), Value::from(self.megapixels));
        f.insert("upscale".into(), Value::from(self.upscale));
        if self.upscale {
            f.insert("denoise".into(), Value::from(self.denoise));
        }
        f.insert("seed".into(), Value::from(self.seed));
        f.insert("num_images".into(), Value::from(self.num_images));
        f.insert("reference_count".into(), Value::from(self.references.len()));
        if self.has_edit_target {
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

/// Fetch Qwen3-VL-4B layers `[12, 18, 24, 30, 35]` via `cozy-llama` IPC (or precomputed
/// `.safetensors` override) and project through strict-FP32 [`TextConnector`] (using GPU
/// `cuBLASLt` FP32 `Linear` when `ctx` is backed by a CUDA engine) with token-0 `sink_embedding`
/// replacement. Refuses silent fallback!
#[allow(clippy::too_many_arguments)]
fn prepare_p_h3_image_conditioning_inner(
    prompt: &str,
    ref_images_rgb: &[(u32, u32, Vec<u8>)],
    connector: &TextConnector,
    gpu_ctx: Option<&StepCtx>,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let mut llm_refs = Vec::with_capacity(ref_images_rgb.len());
    for (w, h, rgb) in ref_images_rgb {
        let (vw, vh) = if *w >= PH3_IMAGE_GRID && *h >= PH3_IMAGE_GRID {
            size_at_area(*w, *h, PH3_IMAGE_VISION_PIXELS)
                .map_err(|e| Error::Config(e.to_string()))?
        } else {
            (*w, *h)
        };
        let resized = if vw == *w && vh == *h {
            rgb.clone()
        } else {
            strassen_media::resize::resize_cover_crop_rgb8(
                rgb,
                *w as usize,
                *h as usize,
                vw as usize,
                vh as usize,
                strassen_media::resize::RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| Error::Config(e.to_string()))?
        };
        llm_refs.push(LlmRefMedia::Image(LlmRgbImage::new(vw, vh, resized)?));
    }

    let expected_in_dim = connector.config.input_dim();
    let hs = resolve_p_h3_image_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        llm_refs,
        expected_in_dim,
    )?;
    if hs.hidden_dim != expected_in_dim {
        return Err(Error::Config(format!(
            "p-h3-image Qwen3-VL concatenated hidden_dim ({}) != TextConnector input_dim ({expected_in_dim})",
            hs.hidden_dim
        )));
    }

    let seq_len = hs.seq_len;
    let expected_bytes = seq_len * expected_in_dim * 2;
    if hs.hidden_states_bf16.len() != expected_bytes {
        return Err(Error::Config(format!(
            "p-h3-image hidden_states_bf16 len ({}) != expected ({expected_bytes})",
            hs.hidden_states_bf16.len()
        )));
    }

    let projected_f32 = if let Some(ctx) = gpu_ctx {
        connector
            .forward_concat_bf16_on_ctx(ctx, &hs.hidden_states_bf16, seq_len)
            .map_err(|e| Error::Kernel(format!("p-h3-image TextConnector forward: {e}")))?
    } else {
        let n_layers = connector.config.text_layers.len();
        let h_dim = connector.config.text_hidden_size;
        let mut per_layer: Vec<Vec<f32>> = vec![vec![0.0f32; seq_len * h_dim]; n_layers];
        let chunks = hs.hidden_states_bf16.as_chunks::<2>().0;
        for tok in 0..seq_len {
            let row_base = tok * expected_in_dim;
            for (l_idx, layer_buf) in per_layer.iter_mut().enumerate() {
                let src_base = row_base + l_idx * h_dim;
                let dst = &mut layer_buf[tok * h_dim..(tok + 1) * h_dim];
                for (c, slot) in dst.iter_mut().enumerate() {
                    *slot = bf16_bits_to_f32(u16::from_le_bytes(chunks[src_base + c]));
                }
            }
        }
        let layer_refs: Vec<&[f32]> = per_layer.iter().map(Vec::as_slice).collect();
        connector
            .forward_selected_layers_f32(&layer_refs, seq_len)
            .map_err(|e| Error::Kernel(format!("p-h3-image TextConnector forward: {e}")))?
    };

    let mut projected_bf16 = Vec::with_capacity(projected_f32.len() * 2);
    for &v in &projected_f32 {
        projected_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    Ok((projected_bf16, hs.token_tags, seq_len))
}

/// Fetch Qwen3-VL-4B layers `[12, 18, 24, 30, 35]` via `cozy-llama` IPC (or precomputed
/// `.safetensors` override) and project through strict-FP32 [`TextConnector`] with token-0
/// `sink_embedding` replacement. Refuses silent fallback!
#[allow(clippy::too_many_arguments)]
pub fn prepare_p_h3_image_conditioning_cached(
    prompt: &str,
    ref_images_rgb: &[(u32, u32, Vec<u8>)],
    connector: &TextConnector,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    prepare_p_h3_image_conditioning_inner(
        prompt,
        ref_images_rgb,
        connector,
        None,
        llm_cfg,
        llm_cache,
        precomputed_override,
    )
}

/// Compute the VAE input `(width, height)` for reference picture `ref_idx`.
///
/// Matches `packages/p-h3-image/p_h3_image/__init__.py`:
/// - For `upscale`, Picture 1 (`ref_idx == 0`) is resized directly to the target canvas
///   `(target_width, target_height)` (even above 8 MP, up to 16 MP) so it is VAE-encoded once
///   and reused both as `conditions[0]` and as the `start` latent.
/// - Otherwise, each reference picture is held to `1..=8` MP on `PH3_IMAGE_GRID` (or snapped
///   to `vae_grid` for synthetic test VAEs).
fn resolve_ph3_reference_vae_size(
    upscale: bool,
    ref_idx: usize,
    src_w: u32,
    src_h: u32,
    target_width: u32,
    target_height: u32,
    vae_grid: u32,
) -> Result<(u32, u32)> {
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
        let sw = ((src_w / vae_grid).max(1)) * vae_grid;
        let sh = ((src_h / vae_grid).max(1)) * vae_grid;
        Ok((sw, sh))
    }
}

/// Dynamic post-denoise VAE decode headroom target (bytes) scaled by output megapixels:
/// - `<= 1 MP` (`1024²`): `1.0 GiB` (keeps 1–2 MP `P-H3-Image` 100% resident on 32 GB RTX 5090),
/// - `1 MP..=2 MP`: scales smoothly from `1.0 GiB` to `1.5 GiB`,
/// - `2 MP..8 MP`: scales smoothly from `1.5 GiB` to `4.0 GiB`,
/// - `>= 8 MP`: caps at `4.0 GiB`.
#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
pub(crate) fn ph3_vae_decode_headroom_bytes(width: u32, height: u32) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const HEADROOM_1MP: u64 = 1024 * MIB;
    const HEADROOM_2MP: u64 = 1536 * MIB;
    const HEADROOM_8MP: u64 = 4096 * MIB;
    const MP1: u64 = 1024 * 1024;
    const MP2: u64 = 2 * MP1;
    const MP8: u64 = 8 * MP1;

    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels <= MP1 {
        HEADROOM_1MP
    } else if pixels <= MP2 {
        HEADROOM_1MP
            .saturating_add((HEADROOM_2MP - HEADROOM_1MP).saturating_mul(pixels - MP1) / (MP2 - MP1))
    } else if pixels < MP8 {
        HEADROOM_2MP
            .saturating_add((HEADROOM_8MP - HEADROOM_2MP).saturating_mul(pixels - MP2) / (MP8 - MP2))
    } else {
        HEADROOM_8MP
    }
}

/// Staged post-denoise VAE decode VRAM relief ladder (returns highest stage executed `0..=3`):
/// - Stage 0: live free VRAM already satisfies `required_bytes` -> zero teardown.
/// - Stage 1: trim non-graph-invalidating VMM ephemeral buffers and unused graph-mempool pages
///   only (keeps `cached_ctx`, captured `StepGraph`s, and all resident DiT VMM weights 100% intact).
/// - Stage 2: drop `cached_ctx` + cached `StepGraph` staging buffers, release cuDNN scratch, and
///   re-trim ephemeral buffers.
/// - Stage 3 (last resort): reclaim idle VMM weight pages (`reclaim_idle`) only when free VRAM
///   is still short (e.g. high-MP renders or tight 24 GB GPUs).
#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
pub(crate) fn relieve_ph3_vae_headroom_with(
    required_bytes: u64,
    query_free: impl Fn() -> Option<u64>,
    mut trim_ephemera: impl FnMut(),
    mut clear_cached_ctx: impl FnMut(),
    mut reclaim_vmm_weights: impl FnMut(),
) -> u8 {
    let Some(free0) = query_free() else {
        return 0;
    };
    if free0 >= required_bytes {
        return 0;
    }

    trim_ephemera();
    if query_free().is_some_and(|free| free >= required_bytes) {
        return 1;
    }

    clear_cached_ctx();
    if query_free().is_some_and(|free| free >= required_bytes) {
        return 2;
    }

    reclaim_vmm_weights();
    3
}

/// Optionally expand `req.prompt` through `PrunaAI/P-Image-OSS` Qwen3.5-9B `prompt_upsampler`
/// matching `diffusers/modular_pipelines/p_image_oss/prompt_upsampler.py`.
/// Propagates `Err(Error::Cancelled)` immediately while gracefully falling back to `Ok(None)` on
/// non-cancellation expander failures.
#[allow(clippy::too_many_arguments)]
fn maybe_expand_p_h3_image_prompt(
    req: &PH3ImageRequest,
    target_width: u32,
    target_height: u32,
    ref_decoded: &[(u32, u32, Vec<u8>)],
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&PH3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
) -> Result<Option<String>> {
    if !req.prompt_upsampling
        || req.upscale
        || req.prompt.trim().is_empty()
        || req.hidden_states_path.is_some()
        || is_ph3_edit_prompt(&req.prompt)
    {
        return Ok(None);
    }
    let Some(slot) = expander_slot else {
        tracing::warn!(
            "p-h3-image prompt_upsampling=true requested but no expander slot was bound; rendering prompt as written"
        );
        return Ok(None);
    };
    let chat_prompt =
        format_ph3_upsampler_prompt(&req.prompt, target_width, target_height, ref_decoded.len());
    let mut pup_images = Vec::with_capacity(ref_decoded.len());
    for (w, h, rgb) in ref_decoded {
        let (pw, ph) = if *w >= PH3_IMAGE_GRID && *h >= PH3_IMAGE_GRID {
            match size_at_area(*w, *h, PH3_UPSAMPLER_IMAGE_PIXELS) {
                Ok(dims) => dims,
                Err(err) => {
                    tracing::warn!(
                        "p-h3-image prompt upsampler image sizing failed ({err}); rendering prompt as written"
                    );
                    return Ok(None);
                }
            }
        } else {
            (*w, *h)
        };
        let resized = if pw == *w && ph == *h {
            rgb.clone()
        } else {
            match prepare_edit_frame(rgb, *w, *h, &EditFrame::identity(), pw, ph) {
                Ok(prepared) => prepared.rgb,
                Err(err) => {
                    tracing::warn!(
                        "p-h3-image prompt upsampler image resize failed ({err}); rendering prompt as written"
                    );
                    return Ok(None);
                }
            }
        };
        match LlmRgbImage::new(pw, ph, resized) {
            Ok(img) => pup_images.push(img),
            Err(err) => {
                tracing::warn!(
                    "p-h3-image prompt upsampler image prep failed ({err}); rendering prompt as written"
                );
                return Ok(None);
            }
        }
    }
    let exp_cfg = ph3_expander_llm_config(llm_cfg, slot);
    match resolve_p_h3_image_upsampler_caption(
        &exp_cfg,
        llm_cache,
        &chat_prompt,
        &pup_images,
        req.seed,
    ) {
        Ok(Some(expanded)) => Ok(Some(expanded)),
        Ok(None) => {
            tracing::warn!(
                "p-h3-image prompt upsampler returned an unparseable or truncated answer; rendering prompt as written"
            );
            Ok(None)
        }
        Err(Error::Cancelled) => Err(Error::Cancelled),
        Err(err) => {
            tracing::warn!(
                "p-h3-image prompt upsampler failed ({err}); rendering prompt as written"
            );
            Ok(None)
        }
    }
}

/// Execute `p-h3-image` end-to-end against pre-built [`MinimaxH3Pipeline`], [`TextConnector`], and
/// [`PH3ImageVaeBridge`] (works identically on both CPU and CUDA engines!).
///
/// Returns `(images, rewritten_prompt, cancelled, peak_vram_bytes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_p_h3_image_with_components<W: Write + Send>(
    request_id: &str,
    req: &PH3ImageRequest,
    pipeline: &mut MinimaxH3Pipeline,
    connector: &TextConnector,
    vae_bridge: &mut PH3ImageVaeBridge,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&PH3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let dit_cfg = pipeline.config().clone();
    if connector.config.out_channels != dit_cfg.text_dim as usize {
        return Err(Error::Config(format!(
            "p-h3-image TextConnector out_channels ({}) != H3 DiT text_dim ({})",
            connector.config.out_channels, dit_cfg.text_dim
        )));
    }

    if req.upscale && req.references.is_empty() {
        return Err(Error::Config(
            "p-h3-image `upscale` requires Picture 1 in `references`".into(),
        ));
    }

    // 1. Decode optional reference pictures FIRST so when `aspect_ratio` is `None` (and explicit
    //    `width`/`height` were not set), we inherit Picture 1's aspect ratio (and `edit_frame`)
    //    before sizing and zero-stretch edit framing!
    let ratio = vae_bridge.spatial_compression_ratio() as u32;
    let vae_grid = ratio * 2;
    let mut ref_decoded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(req.references.len());
    for src in &req.references {
        ref_decoded.push(src.decode_rgb()?);
    }

    let (target_width, target_height) = resolve_ph3_target_canvas(
        req,
        ref_decoded.first().map(|&(w, h, _)| (w, h)),
        vae_grid,
    )?;

    let mut outpaint_mask: Option<Vec<u8>> = None;
    if !req.upscale
        && (req.has_edit_target || req.edit_frame.is_some())
        && let Some((w0, h0, rgb0)) = ref_decoded.first_mut()
    {
        let effective_frame =
            resolve_effective_edit_frame(req.edit_frame, *w0, *h0, target_width, target_height);
        if !effective_frame.is_identity()
            || aspect_ratio_mismatches(*w0, *h0, target_width, target_height)
        {
            let prepared =
                prepare_edit_frame(rgb0, *w0, *h0, &effective_frame, target_width, target_height)
                    .map_err(Error::Config)?;
            outpaint_mask = prepared.mask_gray;
            *w0 = prepared.width;
            *h0 = prepared.height;
            *rgb0 = prepared.rgb;
        }
    }

    let raw_edit_source = if req.has_edit_target && !req.upscale {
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

    // 1b. Optionally expand `req.prompt` via PrunaAI/P-Image-OSS Qwen3.5-9B `prompt_upsampler`.
    if req.prompt_upsampling
        && !req.upscale
        && !req.prompt.trim().is_empty()
        && req.hidden_states_path.is_none()
        && expander_slot.is_some()
    {
        let _ = send_stage_frame(writer, request_id, "expanding prompt");
    }
    let rewritten_prompt = maybe_expand_p_h3_image_prompt(
        req,
        target_width,
        target_height,
        &ref_decoded,
        llm_cfg,
        expander_slot,
        llm_cache,
    )?;
    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), rewritten_prompt, true, 0));
    }
    let effective_prompt = rewritten_prompt
        .as_deref()
        .unwrap_or(req.prompt.as_str());

    let target_lat_h = target_height / ratio;
    let target_lat_w = target_width / ratio;
    if target_lat_h == 0
        || target_lat_w == 0
        || !target_lat_h.is_multiple_of(2)
        || !target_lat_w.is_multiple_of(2)
    {
        return Err(Error::Config(format!(
            "p-h3-image target latent grid ({target_lat_h}x{target_lat_w}) must be positive and even"
        )));
    }

    // Size reference pictures for the VAE encoder. For `upscale`, Picture 1 is resized ONCE to
    // `(target_width, target_height)` so it can be VAE-encoded once into `conditions[0]` and
    // reused directly as `start`.
    let mut ref_vae_resized: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ref_decoded.len());
    for (ref_idx, (w, h, rgb)) in ref_decoded.iter().enumerate() {
        let (vw, vh) = resolve_ph3_reference_vae_size(
            req.upscale,
            ref_idx,
            *w,
            *h,
            target_width,
            target_height,
            vae_grid,
        )?;
        let vae_rgb = if vw == *w && vh == *h {
            rgb.clone()
        } else {
            strassen_media::resize::resize_cover_crop_rgb8(
                rgb,
                *w as usize,
                *h as usize,
                vw as usize,
                vh as usize,
                strassen_media::resize::RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| Error::Config(e.to_string()))?
        };
        ref_vae_resized.push((vw, vh, vae_rgb));
    }

    let engine = Arc::clone(pipeline.engine());
    let vae_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;

    // 2. Extract Qwen3-VL-4B decoder layers [12, 18, 24, 30] + post-final-norm layer 35 and
    //    project through strict-FP32 TextConnector (GPU cuBLASLt FP32 on CUDA!).
    let (projected_prompt_bf16, text_tags, _seq_len) = prepare_p_h3_image_conditioning_inner(
        effective_prompt,
        &ref_decoded,
        connector,
        Some(&vae_ctx),
        llm_cfg,
        llm_cache,
        req.hidden_states_path.as_deref(),
    )?;

    // 3. Encode reference pictures via shared `H3VaeEncoder` (`ENCODE_SEED = 42`, FP16 round-trip),
    //    wrapping each encode inside `vae_ctx.scope(...)` so scratch never leaks across references!
    let mut ref_latents_owned: Vec<(u32, u32, Vec<f32>)> =
        Vec::with_capacity(ref_vae_resized.len());
    let mut ref_grids: Vec<(u32, u32)> = Vec::with_capacity(ref_vae_resized.len());
    for (vw, vh, vae_rgb) in &ref_vae_resized {
        let (lh, lw, vals) = vae_ctx.scope(|s| {
            let lat_t = vae_bridge
                .encode_picture_rgb8(s, vae_rgb, *vw as usize, *vh as usize, true)
                .map_err(|e| Error::Kernel(format!("p-h3-image ref VAE encode: {e}")))?;
            let lh = lat_t.dim(3)? as u32;
            let lw = lat_t.dim(4)? as u32;
            let vals = s.to_host_f32(&lat_t.contiguous(s)?)?;
            Ok((lh, lw, vals))
        })?;
        ref_grids.push((lh, lw));
        ref_latents_owned.push((lh, lw, vals));
    }

    // 4. For `upscale`, reuse `conditions[0]` directly as `start` (matching `p_h3_image/__init__.py`
    //    `start=conditions[0] if first else None` — zero duplicate resize/VAE encode).
    let first_step = if req.upscale {
        ph3_upscale_first_step(req.denoise).map_err(|e| Error::Config(e.to_string()))?
    } else {
        0
    };
    let upscale_start: Option<&[f32]> = if req.upscale && first_step > 0 {
        Some(ref_latents_owned[0].2.as_slice())
    } else {
        None
    };

    // 5. Build exact fixed 8-step `PH3_IMAGE_SIGMAS[first_step..]` dual schedule (video & dummy audio
    //    share the exact same timestep schedule `t_i = 1 - sigma_i`).
    let all_sigmas = ph3_image_sigmas_f32();
    let all_timesteps = ph3_image_timesteps();
    let sched_part = MinimaxH3Scheduler {
        shift: PH3_IMAGE_SHIFT,
        sigmas: all_sigmas[first_step..].to_vec(),
        timesteps: all_timesteps[first_step..].to_vec(),
    };
    let steps_per_img = sched_part.num_evaluations().max(1);
    let schedule = H3DualSchedule {
        turbo: true,
        video: sched_part.clone(),
        audio: sched_part,
        sol_dense_steps: steps_per_img,
    };

    // Build exact FP64 `[text | ref_pic_0..k | audio(4) | target_image]` packed layout & timestep plans.
    let layout = build_ph3_image_packed_layout(&text_tags, &ref_grids, target_lat_h, target_lat_w)
        .map_err(|e| Error::Config(e.to_string()))?;
    let mut row_timestep_plan = Vec::with_capacity(steps_per_img);
    for step_idx in first_step..PH3_IMAGE_STEPS {
        row_timestep_plan.push(
            ph3_image_step_timesteps(&layout, step_idx)
                .map_err(|e| Error::Config(e.to_string()))?,
        );
    }

    let num_images = req.num_images.max(1);
    let total_steps_all = (steps_per_img as u64) * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
        }
        let img_seed = req.seed.wrapping_add(u64::from(img_idx));
        let mut rng = DeterministicNormalRng::new(img_seed);
        let draws = draw_ph3_image_rng(&mut rng, &ref_grids, target_lat_h, target_lat_w)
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
        let (packed_video_latents, cond_rows) = pack_ph3_image_latents(
            &ref_slices,
            &ref_noise_slices,
            &draws.target_noise,
            upscale_start,
            first_step,
            target_lat_h,
            target_lat_w,
        )
        .map_err(|e| Error::Config(e.to_string()))?;

        let mut plan = Ref2VaPackedPlan {
            width: target_width,
            height: target_height,
            num_frames: 1,
            num_latent_frames: 1,
            latent_height: target_lat_h,
            latent_width: target_lat_w,
            num_audio_latents: PH3_IMAGE_AUDIO_LATENTS,
            patch_size: PH3_IMAGE_PATCH_SIZE,
            video_patch_dim: dit_cfg.video_patch_dim() as usize,
            audio_in_channels: dit_cfg.audio_in_channels as usize,
            position_ids: layout.position_ids.clone(),
            token_tags: layout.token_tags.clone(),
            text_indices: layout.text_indices.clone().collect(),
            video_indices: layout.video_indices.clone(),
            audio_indices: layout.audio_indices.clone().collect(),
            num_condition_video_rows: cond_rows,
            num_condition_audio_rows: 0,
            carried_video_rows: 0,
            guide_video_rows: 0,
            video_latents: packed_video_latents,
            audio_latents: draws.dummy_audio_noise,
            row_timestep_plan: row_timestep_plan.clone(),
        };

        // 6. Execute H3 DiT denoising via `MinimaxH3Pipeline::denoise_ref2va`.
        // Emit `"denoising"` step-0 progress frame right before step 1 so stage telemetry
        // separates text encoding / reference encoding from DiT denoising cleanly.
        if img_idx == 0 && !cancel_flag.load(Ordering::Acquire) {
            send_progress_frame(writer, request_id, "denoising", 0, total_steps_all, 0.0, 0)?;
        }
        let mut cbs = IpcStepCallbacks::new(
            request_id,
            "denoising",
            u64::from(img_idx) * (steps_per_img as u64) + 1,
            Some(total_steps_all),
            Arc::clone(&cancel_flag),
            writer,
        );
        let denoise_res = pipeline.denoise_ref2va(
            &mut plan,
            None,
            &schedule,
            &projected_prompt_bf16,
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
        let denoise_out = denoise_res?;
        peak_vram_bytes = peak_vram_bytes.max(denoise_out.telemetry.scratch_high_water_bytes as u64);
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), rewritten_prompt, true, peak_vram_bytes));
        }

        // 7. Discard the 4 dummy stereo audio rows (`denoise_out.target_audio`), unpatchify target
        //    image rows directly on GPU -> shared `H3ViTDecoder(PH3Image3d)` -> PNG/WebP encode.
        //    Use MP-scaled dynamic VAE headroom and staged relief so warm 1–2 MP renders stay
        //    100% resident on 32 GB GPUs without nuking VMM weights or cached StepGraphs.
        #[cfg(feature = "cuda")]
        {
            let vae_headroom = ph3_vae_decode_headroom_bytes(target_width, target_height);
            relieve_ph3_vae_headroom_with(
                vae_headroom,
                || {
                    engine
                        .mem_info()
                        .map(|(used, total)| total.saturating_sub(used))
                },
                || {
                    engine.release_ephemeral_buffers();
                    let _ = engine.trim_device_graph_mempool();
                },
                || {
                    pipeline.clear_cached_ctx();
                    engine.release_ephemeral_buffers();
                    let _ = engine.release_cudnn_scratch();
                },
                || {
                    let _ = strassen::internal::alloc::reclaim_idle(engine.device_ordinal(), true);
                },
            );
        }
        if !cancel_flag.load(Ordering::Acquire) {
            send_progress_frame(
                writer,
                request_id,
                "decoding",
                u64::from(img_idx),
                u64::from(num_images),
                0.0,
                total_steps_all + u64::from(img_idx),
            )?;
        }
        let decode_t0 = Instant::now();
        let map_ph3_vae_err = |e: minimax_h3::MinimaxH3Error| match e {
            minimax_h3::MinimaxH3Error::Strassen(Error::OutOfMemory(msg)) => {
                Error::OutOfMemory(format!("p-h3-image VAE decode: {msg}"))
            }
            other => Error::Kernel(format!("p-h3-image VAE decode: {other}")),
        };
        let run_decode_attempt = |bridge: &mut PH3ImageVaeBridge| {
            // `H3ViTDecoder(PH3Image3d)` was trained strictly with canonical 256×256 spatial
            // tiling; untiled or larger-tile decode produces severe 16×16 checkerboard grids.
            let mut dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            let z_5d = unpatchify_h3_image_rows_tensor(
                &dec_ctx,
                &denoise_out.target_video,
                target_lat_h,
                target_lat_w,
            )
            .map_err(|e| Error::Kernel(e.to_string()))?;
            bridge
                .decode_image_rgb8(&mut dec_ctx, &z_5d, true)
                .map_err(map_ph3_vae_err)
        };
        let chunk = match run_decode_attempt(vae_bridge) {
            Ok(c) => c,
            Err(err) if is_vram_oom_error(&err) => {
                tracing::warn!(
                    error = %err,
                    "p-h3-image VAE decode hit VRAM OOM; reclaiming VRAM and retrying with canonical 256x256 tiling"
                );
                vae_bridge.clear_graph_state();
                reclaim_vram_for_vae_decode(
                    &engine,
                    ph3_vae_decode_headroom_bytes(target_width, target_height),
                    llm_cache,
                    true,
                );
                run_decode_attempt(vae_bridge)?
            }
            Err(err) => return Err(err),
        };
        let rgb = maybe_preserve_edit_rgb8_masked(
            raw_edit_source.as_ref(),
            outpaint_mask.as_deref(),
            chunk.data,
            chunk.width as u32,
            chunk.height as u32,
            "p-h3-image",
        )?;
        let rgb = apply_image_face_identity_post_pass(
            req.face_identity,
            rgb,
            chunk.width as u32,
            chunk.height as u32,
            &ref_decoded,
            face_identity_bindings,
            Some(Arc::clone(pipeline.engine())),
            "p-h3-image",
        )?;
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

/// Build the exact [`WarmRunnerKey`] for `p-h3-image` (`TextConnector` + `MinimaxH3Pipeline` +
/// `PH3ImageVaeBridge`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_p_h3_image_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    vae_comp_name: &str,
    connector_sha256: &str,
    connector_comp_name: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::PH3Image,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
    .with_companion("vae_comp", vae_comp_name)
    .with_companion("text_connector", connector_sha256)
    .with_companion("text_connector_comp", connector_comp_name)
}

/// Resident GPU runner for `ModelFamily::PH3Image` cached across warm invokes.
#[cfg(feature = "cuda")]
pub(crate) struct WarmPH3ImageRunner {
    connector: TextConnector,
    pipeline: MinimaxH3Pipeline,
    vae_bridge: PH3ImageVaeBridge,
    active_adapters: Vec<WarmAdapterKey>,
}

#[cfg(feature = "cuda")]
impl WarmPH3ImageRunner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        self.vae_bridge.clear_graph_state();
        self.pipeline.clear_cached_ctx();
        self.pipeline.engine().release_ephemeral_buffers();
        self.pipeline.engine().reclaim_own_vmm_weights();
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.pipeline.engine())]
    }
}

/// Live CUDA GPU execution for `ModelFamily::PH3Image`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_p_h3_image_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    req: &PH3ImageRequest,
    primary_checkpoint: Arc<Checkpoint>,
    text_connector_checkpoint: Option<Arc<Checkpoint>>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    warm_cache: &ConstructionWarmCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    expander_slot: Option<&PH3ImageExpanderSlot>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let find_text_connector = |ck: &Arc<Checkpoint>| -> Option<String> {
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

    let (conn_ck, conn_name) = if let Some(tck) = text_connector_checkpoint {
        let name = find_text_connector(&tck).ok_or_else(|| {
            Error::Config(
                "p-h3-image text_connector binding does not contain a valid 6-tensor FP32 `text_connector` component"
                    .into(),
            )
        })?;
        (tck, name)
    } else if let Some(name) = find_text_connector(&primary_checkpoint) {
        (Arc::clone(&primary_checkpoint), name)
    } else {
        return Err(Error::Config(
            "p-h3-image is missing required FP32 `text_connector` component in Load.models".into(),
        ));
    };

    let (vae_ck, vae_comp_name) = if let Some(vck) = vae_checkpoint {
        let name = if vck.header().component("vae").is_some() {
            "vae"
        } else {
            "video_vae"
        };
        (vck, name)
    } else if primary_checkpoint.header().component("vae").is_some() {
        (Arc::clone(&primary_checkpoint), "vae")
    } else if primary_checkpoint.header().component("video_vae").is_some() {
        (Arc::clone(&primary_checkpoint), "video_vae")
    } else {
        return Err(Error::Config(
            "p-h3-image is missing required `vae`/`video_vae` component in Load.models".into(),
        ));
    };

    let quant_policy = QuantPolicy::auto();
    let requested_adapters = crate::lora_slots::transformer_adapter_keys(lora_slots);
    let warm_key = build_p_h3_image_warm_key(
        device,
        vram_budget_bytes,
        &primary_checkpoint.id().sha256,
        &vae_ck.id().sha256,
        vae_comp_name,
        &conn_ck.id().sha256,
        &conn_name,
        quant_policy.clone(),
    );

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::PH3Image(mut runner)) => {
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set =
                    crate::lora_slots::load_transformer_lora_set("p-h3-image", lora_slots)?;
                runner
                    .pipeline
                    .set_loras((!lora_set.is_empty()).then_some(lora_set));
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "p-h3-image hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }
            *runner
        }
        _ => {
            let connector = TextConnector::from_checkpoint(&conn_ck, &conn_name).map_err(|e| {
                Error::Weights(format!("p-h3-image TextConnector load failed: {e}"))
            })?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(device)
                    .with_sidecar_path(sidecar_path)
                    .with_optional_vram_budget_bytes(vram_cap_bytes),
            )?;
            let _ = connector.preupload_on_engine(Arc::clone(&engine)).map_err(|e| {
                Error::Weights(format!("p-h3-image TextConnector GPU upload failed: {e}"))
            })?;

            let dit_comp = primary_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = MinimaxH3Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&primary_checkpoint),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let weights = MinimaxH3Weights::load(&dit_cfg, &dit_loader)?;
            let lora_set = crate::lora_slots::load_transformer_lora_set("p-h3-image", lora_slots)?;
            let mut pipeline = MinimaxH3Pipeline::new(Arc::clone(&engine), weights, true);
            if !lora_set.is_empty() {
                pipeline.set_loras(Some(lora_set));
            }
            let adaln_tables = crate::minimax_h3_app::load_base_adaln_tables_from_checkpoint(
                &primary_checkpoint,
                "transformer",
                &dit_cfg,
            )?;
            if dit_cfg.modulation == MinimaxH3Modulation::AdalnPruned && adaln_tables.is_none() {
                return Err(Error::Config(
                    "p-h3-image AdaLN-pruned transformer checkpoint is missing required baked AdaLN tables (`norm_out.table` / `*.adaln_proj.table`)"
                        .into(),
                ));
            }
            if let Some(tables) = adaln_tables {
                pipeline.set_adaln_tables(Some(tables));
            }

            let vae_comp = vae_ck
                .component(vae_comp_name)
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dec_cfg = H3ViTDecoderConfig::from_component(vae_comp, H3DecoderMode::PH3Image3d)
                .map_err(|e| {
                    Error::Config(format!("p-h3-image VAE PH3Image3d decoder config: {e}"))
                })?;
            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&vae_ck),
                vae_comp_name,
                QuantPolicy::force_bf16(),
            )?;
            let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).map_err(|e| {
                Error::Config(format!("p-h3-image VAE PH3Image3d decoder init: {e}"))
            })?;
            let vae_bridge = PH3ImageVaeBridge::decoder_only(decoder)
                .map_err(|e| Error::Config(e.to_string()))?;

            WarmPH3ImageRunner {
                connector,
                pipeline,
                vae_bridge,
                active_adapters: requested_adapters,
            }
        }
    };

    // Lazily load `H3VaeEncoder` ONLY when reference/upscale images are supplied so pure T2I
    // never eagerly touches encoder weights.
    if (!req.references.is_empty() || req.upscale) && !warm.vae_bridge.has_encoder() {
        let enc_loader = WeightLoader::from_checkpoint_live(
            Arc::clone(warm.pipeline.engine()),
            Arc::clone(&vae_ck),
            vae_comp_name,
            QuantPolicy::force_bf16(),
        )?;
        let encoder = H3VaeEncoder::load(H3VaeEncoderConfig::canonical(), &enc_loader).map_err(
            |e| {
                Error::Config(format!(
                    "p-h3-image VAE encoder init for reference/upscale request (component `{vae_comp_name}`): {e}"
                ))
            },
        )?;
        warm.vae_bridge.set_encoder(encoder);
    }

    // Register the active engine (including freshly built cold runners) so `LlmClientCheckout::drop`
    // and `ensure_vram_for_llm_load` count its live DiT + VAE VRAM while held out of `warm_cache`.
    let _incoming_engine_guard = llm_cache
        .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(warm.pipeline.engine())));

    let res = execute_p_h3_image_with_components(
        request_id,
        req,
        &mut warm.pipeline,
        &warm.connector,
        &mut warm.vae_bridge,
        face_identity_bindings,
        llm_cfg,
        expander_slot,
        llm_cache,
        cancel_flag,
        writer,
    );
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::PH3Image(Box::new(warm)));
    }
    res
}

#[cfg(test)]
mod tests {
    use minimax_h3::p_h3_image::{PH3_IMAGE_TEXT_LAYERS, TextConnectorConfig};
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
    fn ph3_image_request_validation_cozy_llama_text_connector_and_cpu_pipeline() {
        // 1. Validate default 4 MP generation (owner decision 2026-12-13), 8 MP upscale default,
        //    explicit 8 MP aspect snapping, and > 8 picture refusal.
        let req_default_sq = PH3ImageRequest::from_payload(
            &json!({"prompt": "cobalt glass teapot"}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req_default_sq.megapixels, 4.0);
        assert_eq!((req_default_sq.width, req_default_sq.height), (2048, 2048));
        assert!(!req_default_sq.upscale);

        let req_default_16_9 = PH3ImageRequest::from_payload(
            &json!({"prompt": "cobalt glass teapot", "aspect_ratio": "16:9"}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req_default_16_9.megapixels, 4.0);
        assert_eq!(
            (req_default_16_9.width, req_default_16_9.height),
            (2720, 1536)
        );

        let req_up_default = PH3ImageRequest::from_payload(
            &json!({"image": {"data_uri": "data:image/png;base64,AA=="}}),
            "upscale",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(req_up_default.upscale);
        assert_eq!(req_up_default.megapixels, 8.0);
        assert_eq!((req_up_default.width, req_up_default.height), (2912, 2912));

        let req_8mp = PH3ImageRequest::from_payload(
            &json!({"prompt": "cobalt glass teapot", "aspect_ratio": "16:9", "megapixels": 8.0}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!((req_8mp.width, req_8mp.height), (3872, 2176));
        assert!(!req_8mp.upscale);

        assert!(
            PH3ImageRequest::from_payload(
                &json!({"megapixels": 0.5}),
                "generate",
                &BTreeMap::new()
            )
            .is_err()
        );
        assert!(
            PH3ImageRequest::from_payload(&json!({}), "upscale", &BTreeMap::new()).is_err()
        );

        // 2. End-to-end 8-step CPU pipeline + mock `cozy-llama` Qwen3-VL-4B + FP32 TextConnector
        //    + shared H3 DiT + PH3ImageVaeBridge (`PH3Image3d`)!
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("ph3-img-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        // 5 layers (l_out-{12,18,24,30} + result_norm) * 4 hidden_size = 20 concat input dim -> 32 H3 DiT text_dim.
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            20,
            4,
            vec![1; 4],
            PH3_IMAGE_TEXT_LAYERS[..4].to_vec(),
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let conn_cfg = TextConnectorConfig {
            text_layers: PH3_IMAGE_TEXT_LAYERS.to_vec(),
            text_hidden_size: 4,
            out_channels: 32,
        };
        let connector = TextConnector::new(
            conn_cfg,
            vec![0.0; 20],
            vec![1.0; 20],
            vec![0.05; 32 * 20],
            vec![0.0; 32],
            vec![1.0; 32],
            vec![0.1; 32],
        )
        .unwrap();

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
        dit.audio_in_channels = 32;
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
            mode: H3DecoderMode::PH3Image3d,
            latent_channels: 24,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_dim_ratio: 0.75,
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

        let mut pipeline = MinimaxH3Pipeline::synthetic(
            Arc::clone(&engine),
            dit,
            QuantLane::Bf16,
            31,
            false,
        )
        .unwrap();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 37);
        let encoder = H3VaeEncoder::load(enc_cfg, &vae_loader).unwrap();
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).unwrap();
        let mut bridge = PH3ImageVaeBridge::new(encoder, decoder).unwrap();

        let req = PH3ImageRequest {
            prompt: "emerald glass lantern".into(),
            width: 8,
            height: 8,
            explicit_dimensions: true,
            megapixels: 8.0,
            aspect_ratio: Some("1:1".into()),
            references: Vec::new(),
            has_edit_target: false,
            edit_frame: None,
            prompt_upsampling: false,
            upscale: false,
            denoise: PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
            seed: 11,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
            face_identity: FaceIdentityMode::Off,
        };
        let mut sink = Vec::new();
        let (images, rewritten, cancelled, _peak) = execute_p_h3_image_with_components(
            "req-ph3-1",
            &req,
            &mut pipeline,
            &connector,
            &mut bridge,
            &FaceIdentityBindings::default(),
            &llm_cfg,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        assert!(rewritten.is_none());
        srv.join().unwrap();

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].width, images[0].height), (8, 8));
        assert_eq!(&images[0].png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Verify accurate stage progress frames: `"denoising"` 0/8 precedes 1/8..=8/8 and
        // `"decoding"` 0/1 precedes 1/1 so telemetry reports exact TE vs denoise vs decode times.
        let mut cursor = std::io::Cursor::new(&sink);
        let mut stages: Vec<(String, Option<u64>, Option<u64>)> = Vec::new();
        while let Ok(Some(raw)) = executor_api::read_frame(&mut cursor) {
            if let Ok(frame) = serde_json::from_slice::<executor_api::Frame>(&raw)
                && !frame.stage.is_empty()
            {
                stages.push((frame.stage, frame.position, frame.total));
            }
        }
        assert_eq!(
            stages.first(),
            Some(&("denoising".to_owned(), Some(0), Some(8))),
            "must emit denoising 0/8 before step 1; got {stages:?}"
        );
        assert_eq!(
            stages.get(1),
            Some(&("denoising".to_owned(), Some(1), Some(8))),
            "must emit denoising 1/8 after step 1; got {stages:?}"
        );
        assert_eq!(
            stages.get(8),
            Some(&("denoising".to_owned(), Some(8), Some(8))),
            "must emit denoising 8/8 after final step; got {stages:?}"
        );
        assert_eq!(
            stages.get(9),
            Some(&("decoding".to_owned(), Some(0), Some(1))),
            "must emit decoding 0/1 before VAE decode; got {stages:?}"
        );
        assert_eq!(
            stages.get(10),
            Some(&("decoding".to_owned(), Some(1), Some(1))),
            "must emit decoding 1/1 after VAE decode; got {stages:?}"
        );

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_p_h3_image_conditioning_cached(
                "missing llm",
                &[],
                &connector,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn ph3_image_upscale_16mp_sizing_and_single_vae_encode_reuse() {
        // 1. At 16 MP (4096x4096), `upscale` Picture 1 MUST be resized to the full target canvas
        //    (4096x4096), NOT clamped to the 8 MP edit picture ceiling!
        let up_size = resolve_ph3_reference_vae_size(
            true,
            0,
            1024,
            1024,
            4096,
            4096,
            PH3_IMAGE_GRID,
        )
        .unwrap();
        assert_eq!(up_size, (4096, 4096));

        // Non-upscale edit still clamps a 16 MP reference to the ~8 MP edit preset (2912x2912).
        let edit_size = resolve_ph3_reference_vae_size(
            false,
            0,
            4096,
            4096,
            4096,
            4096,
            PH3_IMAGE_GRID,
        )
        .unwrap();
        assert_eq!(edit_size, (2912, 2912));

        // 2. End-to-end CPU upscale run with a 4x4 input -> 8x8 target canvas:
        //    verifies Picture 1 is resized to target canvas (8x8), VAE-encoded once into
        //    conditions[0], reused directly as `start` (matching target latent grid), and
        //    receives the `"Edit <Picture 1>. "` prompt prefix + `include_final_norm=true`.
        let dir = tempfile::tempdir().unwrap();
        let src_webp_bytes =
            strassen_media::image::encode_webp_rgb(&[128u8; 4 * 4 * 3], 4, 4).unwrap();
        let src_webp_path = dir.path().join("input_4x4.webp");
        std::fs::write(&src_webp_path, &src_webp_bytes).unwrap();

        let sock = dir.path().join("ph3-upscale-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            20,
            4,
            vec![1, 0, 1, 1],
            PH3_IMAGE_TEXT_LAYERS[..4].to_vec(),
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };

        let conn_cfg = TextConnectorConfig {
            text_layers: PH3_IMAGE_TEXT_LAYERS.to_vec(),
            text_hidden_size: 4,
            out_channels: 32,
        };
        let connector = TextConnector::new(
            conn_cfg,
            vec![0.0; 20],
            vec![1.0; 20],
            vec![0.05; 32 * 20],
            vec![0.0; 32],
            vec![1.0; 32],
            vec![0.1; 32],
        )
        .unwrap();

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
        dit.audio_in_channels = 32;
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
            mode: H3DecoderMode::PH3Image3d,
            latent_channels: 24,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_dim_ratio: 0.75,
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

        let mut pipeline = MinimaxH3Pipeline::synthetic(
            Arc::clone(&engine),
            dit,
            QuantLane::Bf16,
            41,
            false,
        )
        .unwrap();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 43);
        let encoder = H3VaeEncoder::load(enc_cfg, &vae_loader).unwrap();
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).unwrap();
        let mut bridge = PH3ImageVaeBridge::new(encoder, decoder).unwrap();

        let req = PH3ImageRequest {
            prompt: PH3_IMAGE_UPSCALE_PROMPT.into(),
            width: 8,
            height: 8,
            explicit_dimensions: true,
            megapixels: 16.0,
            aspect_ratio: Some("1:1".into()),
            references: vec![ImageInputSource::Path(src_webp_path)],
            has_edit_target: false,
            edit_frame: None,
            prompt_upsampling: false,
            upscale: true,
            denoise: PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
            seed: 19,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
            face_identity: FaceIdentityMode::Off,
        };
        let mut sink = Vec::new();
        let (images, rewritten, cancelled, _peak) = execute_p_h3_image_with_components(
            "req-ph3-upscale-1",
            &req,
            &mut pipeline,
            &connector,
            &mut bridge,
            &FaceIdentityBindings::default(),
            &llm_cfg,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        assert!(rewritten.is_none());
        srv.join().unwrap();

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].width, images[0].height), (8, 8));
        assert_eq!(&images[0].png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    }

    #[test]
    fn ph3_image_pure_t2i_runs_decoder_only_and_lazy_encoder_enables_references() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("ph3-img-lazy-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let srv = crate::llm_client::tests::spawn_mock_cozy_llama_server(
            listener,
            20,
            4,
            vec![1; 4],
            PH3_IMAGE_TEXT_LAYERS[..4].to_vec(),
        );
        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let conn_cfg = TextConnectorConfig {
            text_layers: PH3_IMAGE_TEXT_LAYERS.to_vec(),
            text_hidden_size: 4,
            out_channels: 32,
        };
        let connector = TextConnector::new(
            conn_cfg,
            vec![0.0; 20],
            vec![1.0; 20],
            vec![0.05; 32 * 20],
            vec![0.0; 32],
            vec![1.0; 32],
            vec![0.1; 32],
        )
        .unwrap();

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
        dit.audio_in_channels = 32;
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
            mode: H3DecoderMode::PH3Image3d,
            latent_channels: 24,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 16,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_dim_ratio: 0.75,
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
        let mut pipeline = MinimaxH3Pipeline::synthetic(
            Arc::clone(&engine),
            dit,
            QuantLane::Bf16,
            51,
            false,
        )
        .unwrap();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 53);
        let decoder = H3ViTDecoder::load(dec_cfg, &vae_loader).unwrap();
        // Pure T2I initializes bridge decoder-only (NO `H3VaeEncoder` loaded!).
        let mut bridge = PH3ImageVaeBridge::decoder_only(decoder).unwrap();
        assert!(!bridge.has_encoder());

        let t2i_req = PH3ImageRequest {
            prompt: "sunlit moss on river stones".into(),
            width: 8,
            height: 8,
            explicit_dimensions: true,
            megapixels: 1.0,
            aspect_ratio: Some("1:1".into()),
            references: Vec::new(),
            has_edit_target: false,
            edit_frame: None,
            prompt_upsampling: false,
            upscale: false,
            denoise: PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
            seed: 23,
            num_images: 1,
            output_format: ImageFormat::Png,
            hidden_states_path: None,
            face_identity: FaceIdentityMode::Off,
        };
        let mut sink = Vec::new();
        let (images, rewritten, cancelled, _peak) = execute_p_h3_image_with_components(
            "req-ph3-t2i-decoder-only",
            &t2i_req,
            &mut pipeline,
            &connector,
            &mut bridge,
            &FaceIdentityBindings::default(),
            &llm_cfg,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .unwrap();
        assert!(rewritten.is_none());
        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!(&images[0].png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Reference encoding on a decoder-only bridge fails with a clear contextual error.
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let ref_rgb = vec![128_u8; 8 * 8 * 3];
        let err = bridge
            .encode_picture_rgb8(&ctx, &ref_rgb, 8, 8, false)
            .expect_err("decoder-only bridge must refuse picture encoding without encoder");
        assert!(
            err.to_string().contains("H3VaeEncoder"),
            "unexpected error: {err}"
        );

        // Once lazily attached via `set_encoder`, picture encoding works cleanly.
        let encoder = H3VaeEncoder::load(enc_cfg, &vae_loader).unwrap();
        bridge.set_encoder(encoder);
        assert!(bridge.has_encoder());
        let lat = bridge.encode_picture_rgb8(&ctx, &ref_rgb, 8, 8, false).unwrap();
        assert_eq!(lat.shape(), &[1, 24, 1, 2, 2]);
        srv.join().unwrap();
    }

    #[test]
    fn ph3_image_rewrites_mentions_enforces_max_pictures_and_inherits_aspect_ratio() {
        let mut inputs = BTreeMap::new();
        for i in 0..9 {
            inputs.insert(format!("in{i}"), PathBuf::from(format!("/tmp/ref_{i}.png")));
        }

        // 1. `<key>` mentions rewrite cleanly in a single pass to 1-based `<Picture N>`.
        let req = PH3ImageRequest::from_payload(
            &json!({
                "instructions": {
                    "text": "put <hero.1> next to <castle> while keeping <hero.1> smiling",
                    "references": [
                        {"key": "hero.1", "type": "image", "input": "in0"},
                        {"key": "castle", "type": "image", "input": "in1"}
                    ]
                },
                "megapixels": 8.0
            }),
            "image",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            req.prompt,
            "put <Picture 1> next to <Picture 2> while keeping <Picture 1> smiling"
        );
        assert_eq!(req.references.len(), 2);
        assert!(req.aspect_ratio.is_none());
        assert!(!req.explicit_dimensions);

        // 2. Inheriting Picture 1's 16:9 aspect ratio when `aspect_ratio` is `None` produces 16:9!
        let (tw, th) = resolve_ph3_target_canvas(&req, Some((1920, 1080)), PH3_IMAGE_GRID).unwrap();
        assert!(tw > th, "expected landscape 16:9 canvas, got {tw}x{th}");
        assert_eq!((tw, th), (3872, 2176));

        // 3. Explicit `aspect_ratio` overrides Picture 1's aspect ratio.
        let req_explicit_ar = PH3ImageRequest::from_payload(
            &json!({
                "image": {"file": "in0"},
                "aspect_ratio": "1:1",
                "megapixels": 8.0
            }),
            "upscale",
            &inputs,
        )
        .unwrap();
        let (sw, sh) =
            resolve_ph3_target_canvas(&req_explicit_ar, Some((1920, 1080)), PH3_IMAGE_GRID)
                .unwrap();
        assert_eq!(sw, sh);

        // 4. `> PH3_IMAGE_MAX_PICTURES` (9) via `prompt.references` fails loudly!
        let too_many_refs: Vec<Value> = (0..=PH3_IMAGE_MAX_PICTURES)
            .map(|i| json!({"key": format!("k{i}"), "type": "image", "input": format!("in{i}")}))
            .collect();
        let err = PH3ImageRequest::from_payload(
            &json!({
                "prompt": {
                    "text": "collage",
                    "references": too_many_refs
                }
            }),
            "generate",
            &inputs,
        )
        .unwrap_err();
        assert!(err.contains("at most"), "unexpected error: {err}");
    }

    #[test]
    fn ph3_dynamic_vae_headroom_staged_relief_and_32gb_te_coresidency() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;

        // 1. Dynamic VAE decode headroom scales smoothly from 1.0 GiB (<= 1 MP / 1024^2)
        //    to 1.5 GiB at 2 MP and 4.0 GiB at >= 8 MP.
        let h_1024 = ph3_vae_decode_headroom_bytes(1024, 1024);
        let h_2mp = ph3_vae_decode_headroom_bytes(1448, 1448);
        let h_4mp = ph3_vae_decode_headroom_bytes(2048, 2048);
        let h_8mp = ph3_vae_decode_headroom_bytes(3872, 2176);
        let h_16mp = ph3_vae_decode_headroom_bytes(4096, 4096);
        assert_eq!(h_1024, gib, "1024^2 must need 1.0 GiB (<= 1.5 GiB)");
        assert!(h_1024 <= 1536 * mib);
        assert!(
            (1530 * mib..=1550 * mib).contains(&h_2mp),
            "~2 MP must need ~1.5 GiB, got {} MiB",
            h_2mp / mib
        );
        assert!(h_2mp < h_4mp && h_4mp < h_8mp);
        assert_eq!(h_8mp, 4 * gib, "8 MP must cap at 4.0 GiB");
        assert_eq!(h_16mp, 4 * gib, "16 MP must cap at 4.0 GiB");

        // 2. Staged relief on 32 GB RTX 5090 at 1024^2 with 1.3 GiB free: Stage 0 (zero teardown!).
        let free_1_3g = std::cell::Cell::new(1331 * mib);
        let (mut trimmed, mut cleared, mut reclaimed) = (0u32, 0u32, 0u32);
        let stage = relieve_ph3_vae_headroom_with(
            h_1024,
            || Some(free_1_3g.get()),
            || trimmed += 1,
            || cleared += 1,
            || reclaimed += 1,
        );
        assert_eq!(stage, 0);
        assert_eq!((trimmed, cleared, reclaimed), (0, 0, 0));

        // 3. Staged relief at 2 MP with 1.3 GiB free: Stage 1 ephemeral trim suffices -> zero
        //    `clear_cached_ctx` and zero VMM weight `reclaim_idle`!
        let free_2mp = std::cell::Cell::new(1331 * mib);
        let (mut trimmed, mut cleared, mut reclaimed) = (0u32, 0u32, 0u32);
        let stage = relieve_ph3_vae_headroom_with(
            h_2mp,
            || Some(free_2mp.get()),
            || {
                trimmed += 1;
                free_2mp.set(free_2mp.get() + 512 * mib);
            },
            || cleared += 1,
            || reclaimed += 1,
        );
        assert_eq!(stage, 1);
        assert_eq!((trimmed, cleared, reclaimed), (1, 0, 0));

        // 4. Staged relief at 8 MP with tight 0.5 GiB free: escalates cleanly to Stage 3.
        let free_8mp = std::cell::Cell::new(512 * mib);
        let (mut trimmed, mut cleared, mut reclaimed) = (0u32, 0u32, 0u32);
        let stage = relieve_ph3_vae_headroom_with(
            h_8mp,
            || Some(free_8mp.get()),
            || {
                trimmed += 1;
                free_8mp.set(free_8mp.get() + 256 * mib);
            },
            || {
                cleared += 1;
                free_8mp.set(free_8mp.get() + 256 * mib);
            },
            || reclaimed += 1,
        );
        assert_eq!(stage, 3);
        assert_eq!((trimmed, cleared, reclaimed), (1, 1, 1));

        // 5. Co-residency on 32 GB RTX 5090 (`32_607 MiB`): P-H3-Image (19 GiB DiT + 1.1 GiB VAE +
        //    0.2 GiB activations = 20.3 GiB) + Qwen3-VL-4B (4.6 GiB weights / 6.5 GiB live NVML)
        //    MUST stay co-resident on 32 GB even with 1.3 GiB live free, and MUST reclaim on 24 GB!
        let total_5090 = 32_607 * mib;
        let total_4090 = 24 * gib;
        let ph3_verified_peak = 20_787 * mib; // ~20.3 GiB (19 GiB DiT + 1.1 GiB VAE + 0.2 GiB act)
        let ph3_weights = 20_582 * mib; // ~20.1 GiB
        let post_te_5090 =
            crate::server::post_te_required_headroom_bytes(ph3_verified_peak, ph3_weights, total_5090);
        assert!(
            post_te_5090 <= ph3_verified_peak + gib,
            "post-TE headroom must use lean <= 1 GiB margin, got {} MiB",
            post_te_5090 / mib
        );
        let te_4b_weights = 4_710 * mib; // 4.6 GiB
        let te_4b_nvml = 6_656 * mib; // 6.5 GiB including KV/compute/ctx
        assert!(
            !crate::llm_client::should_reclaim_te_after_encode(
                post_te_5090,
                te_4b_weights,
                total_5090,
                Some(3_500 * mib),
                ph3_weights,
            ),
            "P-H3-Image (19 GB) + Qwen3-VL-4B (4.6 GB) MUST stay co-resident on 32 GB RTX 5090"
        );
        assert!(
            !crate::llm_client::should_reclaim_te_after_encode(
                post_te_5090,
                te_4b_nvml,
                total_5090,
                Some(1_331 * mib),
                ph3_verified_peak,
            ),
            "P-H3-Image + Qwen3-VL-4B (6.5 GiB NVML) MUST stay co-resident on 32 GB even at 1.3 GiB live free"
        );
        let post_te_4090 =
            crate::server::post_te_required_headroom_bytes(ph3_verified_peak, ph3_weights, total_4090);
        assert!(
            crate::llm_client::should_reclaim_te_after_encode(
                post_te_4090,
                te_4b_weights,
                total_4090,
                Some(1_500 * mib),
                ph3_weights,
            ),
            "P-H3-Image (20.3 GiB) + Qwen3-VL-4B (4.6 GiB) MUST reclaim TE on tight 24 GB RTX 4090"
        );

        // 6. `should_preserve_matching_te`: cold invoke MUST NOT preserve TE when `te_vram == 0`
        //    (unknown footprint), MUST preserve on 32 GB when authoritative TE + model fits, and
        //    MUST reclaim on 24 GB cold when TE + model does not fit!
        assert!(
            !crate::server::should_preserve_matching_te(true, false, post_te_5090, 0, total_5090),
            "cold invoke with te_vram == 0 must not blindly preserve TE"
        );
        assert!(
            crate::server::should_preserve_matching_te(
                true,
                false,
                post_te_5090,
                te_4b_nvml,
                total_5090
            ),
            "cold invoke on 32 GB must preserve matching Qwen3-VL-4B when model + TE fits"
        );
        assert!(
            !crate::server::should_preserve_matching_te(
                true,
                false,
                post_te_4090,
                te_4b_weights,
                total_4090
            ),
            "cold invoke on 24 GB must not preserve matching TE when model + TE exceeds usable VRAM"
        );
        assert!(
            !crate::server::should_preserve_matching_te(
                false,
                true,
                post_te_5090,
                te_4b_weights,
                total_5090
            ),
            "non-matching TE must never be preserved"
        );
        assert!(
            crate::server::should_preserve_matching_te(true, true, post_te_5090, 0, total_5090),
            "warm GPU-resident incoming model may preserve matching TE until post-TE reclaim check"
        );
    }

    #[test]
    fn ph3_image_prompt_upsampling_edit_frame_and_verbatim_prompt_formatting() {
        use minimax_h3::p_h3_image::{
            parse_ph3_upsampler_answer, ph3_upsampler_aspect_ratio_label,
        };
        use serde_json::json;

        let def = PH3ImageRequest::from_payload(
            &json!({"prompt": "a lantern"}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!def.prompt_upsampling);
        assert!(def.edit_frame.is_none());

        let null_val = PH3ImageRequest::from_payload(
            &json!({"prompt": "a lantern", "prompt_upsampling": null}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!null_val.prompt_upsampling);

        let off = PH3ImageRequest::from_payload(
            &json!({"prompt": "a lantern", "prompt_upsampling": false}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!off.prompt_upsampling);

        let on = PH3ImageRequest::from_payload(
            &json!({"prompt": "a lantern", "prompt_upsampling": true}),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(on.prompt_upsampling);

        // Non-boolean and upscale + prompt_upsampling: true must be refused.
        assert!(
            PH3ImageRequest::from_payload(
                &json!({"prompt": "a lantern", "prompt_upsampling": "on"}),
                "generate",
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            PH3ImageRequest::from_payload(
                &json!({"image": "a.png", "prompt_upsampling": true}),
                "upscale",
                &BTreeMap::new(),
            )
            .is_err()
        );

        // `edit_frame` parsing and framed canvas resolution.
        let framed = PH3ImageRequest::from_payload(
            &json!({
                "prompt": "extend sky",
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            "generate",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            framed.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (fw, fh) = resolve_ph3_target_canvas(&framed, Some((1024, 1024)), PH3_IMAGE_GRID)
            .unwrap();
        assert!(fw > fh, "2x wide edit_frame on square source must produce landscape canvas, got {fw}x{fh}");

        // Verbatim PrunaAI/P-Image-OSS prompt upsampler chat format & parser.
        assert_eq!(ph3_upsampler_aspect_ratio_label(2912, 2912), "1:1");
        assert_eq!(ph3_upsampler_aspect_ratio_label(3840, 2160), "16:9");
        let t2i_chat = format_ph3_upsampler_prompt("a brass lantern", 3840, 2160, 0);
        assert_eq!(
            t2i_chat,
            "<|im_start|>user\nAspect ratio: 16:9\nRequest: a brass lantern<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        let edit_chat = format_ph3_upsampler_prompt("make the sky sunset", 2048, 2048, 2);
        assert_eq!(
            edit_chat,
            "<|im_start|>user\n<Picture 1>: <__media__><Picture 2>: <__media__>Edit <Picture 1>. make the sky sunset<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        let already_prefixed =
            format_ph3_upsampler_prompt("Edit <Picture 1>. make the sky sunset", 2048, 2048, 2);
        assert_eq!(already_prefixed, edit_chat);
        assert_eq!(
            parse_ph3_upsampler_answer(
                "thinking...\n</think>\nA warmly lit studio photograph of a brass lantern on oak wood.",
                false,
            ),
            Some("A warmly lit studio photograph of a brass lantern on oak wood.".to_owned())
        );
        assert_eq!(
            parse_ph3_upsampler_answer(
                "thinking...\n</think>\nEdit <Picture 1>. Replace the overcast sky with warm sunset clouds. Keep the foreground architecture unchanged.",
                true,
            ),
            Some("Edit <Picture 1>. Replace the overcast sky with warm sunset clouds. Keep the foreground architecture unchanged.".to_owned())
        );
        assert!(parse_ph3_upsampler_answer("truncated without closing think tag", false).is_none());
    }

    #[test]
    fn ph3_image_transformer_lora_slots_extract_key_and_load_cleanly() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let d = 8usize;
        let r = 2usize;
        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&vec![0.1f32; d * d]);
        let (a_off, a_len) = push_f32(&vec![0.25f32; r * d]);
        let (b_off, b_len) = push_f32(&vec![0.5f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();
        let loc = |offset, length| Body::Data(Location { chunk: 0, offset, length });

        let make_ck = |comp: Component| {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let r_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r_ref.sha256).unwrap())
        };

        let base_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("h3", "1", "MinimaxH3Transformer"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "transformer_blocks.0.attn.to_q.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });
        let lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("h3.lora", "1", "PH3StyleLora"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        let slots = crate::lora_slots::extract_transformer_lora_slots(
            &base_ck,
            [("generate.models.style_lora", &lora_ck)],
        );
        assert_eq!(slots.len(), 1);
        let keys = crate::lora_slots::transformer_adapter_keys(&slots);
        assert_eq!(keys.len(), 1);
        assert_ne!(keys, crate::lora_slots::transformer_adapter_keys(&[]));

        let lora_set = crate::lora_slots::load_transformer_lora_set("p-h3-image", &slots).unwrap();
        assert_eq!(lora_set.len(), 1);
        assert!(!lora_set.is_empty());
    }

    #[test]
    fn ph3_image_rewrite_picture_mentions_strips_edit_prefix_case_insensitively() {
        let keys = vec!["ash5".to_owned(), "jacket".to_owned()];
        assert_eq!(
            rewrite_picture_mentions("Put <jacket> onto <edit:ash5> in the studio", &keys),
            "Put <Picture 2> onto <Picture 1> in the studio"
        );
        assert_eq!(
            rewrite_picture_mentions("Relight <EDIT:ash5> softly", &keys),
            "Relight <Picture 1> softly"
        );
    }
}
