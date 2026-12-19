//! Real prompt-conditioned Ideogram 4.6 dev (`ModelFamily::Ideogram46`) handler.
//!
//! Wires `cozy-runtime`'s `ModelFamily::Ideogram46` execution (`generate`, `image` canvas box) to:
//! - Live `cozy-llama` IPC Qwen3-VL-8B-Instruct 13-layer raw interleaved extraction
//!   (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `packing = "gemma_interleaved"`, `[S, 53248]`
//!   BF16) via [`crate::llm_client::resolve_hidden_states_cached`], with
//!   `add_generation_prompt = !has_references`, or precomputed `.safetensors` override.
//! - [`ideogram_4_6::Ideogram46Pipeline`] (529-tensor Diffusers split or 461-tensor Comfy fused
//!   34-layer single-stream DiT, 12-step CFG-free `V4_6_TURBO_12` logit-normal Euler loop,
//!   4×4 reference image encoding, and raw model output on `<edit:name>` matching xs-261 C1).
//! - Process-wide [`SharedFlux2VaeCache`] + [`SharedLlmClientCache`] reuse across model swaps.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::dispatch::ModelFamily;
#[cfg(feature = "cuda")]
use ideogram_4_6::{Flux2Vae, Ideogram46Config, Ideogram46Flux2VaeBnStats, Ideogram46Transformer};
use ideogram_4_6::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_IN_CHANNELS, IDEOGRAM46_MAX_TEXT_TOKENS,
    IDEOGRAM46_PIXEL_STRIDE, Ideogram46DenoiseConditioning, Ideogram46GenerateParams,
    Ideogram46Pipeline, SnapbackParams,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, QuantPolicy};
use strassen::engine::Engine;
use strassen::{DenoiseGeometry, Error, Result};
use strassen_media::image::RgbImage;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

use crate::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_inherited_canvas_aspect,
};
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, SharedLlmClientCache,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, encode_rgba_with_format,
    parse_reference_role_field, record_edit_reference_index,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::sdxl_app::deterministic_gaussian_f32;
use crate::server::{
    GeneratedImage, GenerationParams, OutputSchema, parse_generation_params, send_progress_frame,
    send_stage_frame,
};
#[cfg(feature = "cuda")]
use crate::warm_cache::{SharedFlux2VaeEntry, WarmAdapterKey};
use crate::warm_cache::{SharedVaeKey, WarmRunnerKey};

#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
#[cfg(feature = "cuda")]
use strassen_components::vae::autoencoder_kl::VaeConfig;

/// Default output area in binary megapixels (`1024²`) for Ideogram 4.6
/// (Owner decision 2026-12-18: 4 MP default across all image generation/edit models).
pub const IDEOGRAM46_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on Ideogram 4.6's 16-pixel stride (`IDEOGRAM46_PIXEL_STRIDE`), within `256..=8192` px sides,
/// `<= 16 MiP` (`IDEOGRAM46_MAX_IMAGE_PIXELS`), and `<= 6:1` aspect ratio
/// (`IDEOGRAM46_MAX_ASPECT_RATIO`).
pub fn resolve_ideogram_4_6_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = ideogram_4_6::IDEOGRAM46_MIN_IMAGE_SIDE;
    const MAX_SIDE: u32 = ideogram_4_6::IDEOGRAM46_MAX_IMAGE_SIDE;
    const GRID: u32 = ideogram_4_6::IDEOGRAM46_PIXEL_STRIDE;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);
    const MAX_PIXELS: u64 = ideogram_4_6::IDEOGRAM46_MAX_IMAGE_PIXELS;
    const MAX_RATIO: f64 = ideogram_4_6::IDEOGRAM46_MAX_ASPECT_RATIO;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Ideogram 4.6 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Ideogram 4.6 `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let ratio = (f64::from(aspect_w) / f64::from(aspect_h)).clamp(1.0 / MAX_RATIO, MAX_RATIO);
    let area =
        (target_megapixels * (1u64 << 20) as f64).clamp(MIN_PIXELS as f64, MAX_PIXELS as f64);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    while u64::from(w) * u64::from(h) > MAX_PIXELS {
        if w >= h && w > MIN_SIDE {
            w -= GRID;
        } else if h > MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    while f64::from(w.max(h)) > MAX_RATIO * f64::from(w.min(h)) {
        if w > h && w > MIN_SIDE {
            w -= GRID;
        } else if h > w && h > MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    Ok((w, h))
}

/// Ideogram 4.6 dev request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct Ideogram46RequestExtras {
    /// Ordered reference images for multi-ref / multi-turn editing (with any `<edit:name>` target
    /// promoted to index `0`).
    pub references: Vec<ImageInputSource>,
    /// Ordered reference mention keys matching `references` (`<key>` / `<edit:key>` -> `image N`).
    pub reference_keys: Vec<String>,
    /// Optional binary inpaint edit mask.
    pub mask: Option<ImageInputSource>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) image reference is present.
    pub has_edit_target: bool,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    /// Optional target output area in binary megapixels (`1024²`).
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    /// Optional logit-normal schedule mean `mu` override (default `1.25`).
    pub mu: f64,
    /// Optional logit-normal schedule `std` override (default `2.25`).
    pub std: f64,
    /// Optional resolution-shift slope `alpha` override (default `0.25`).
    pub alpha: f64,
    pub output_format: ImageFormat,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for Ideogram46RequestExtras {
    fn default() -> Self {
        Self {
            references: Vec::new(),
            reference_keys: Vec::new(),
            mask: None,
            has_edit_target: false,
            edit_frame: None,
            megapixels: None,
            explicit_dimensions: true,
            mu: IDEOGRAM46_DEFAULT_MU,
            std: IDEOGRAM46_DEFAULT_STD,
            alpha: IDEOGRAM46_DEFAULT_ALPHA,
            output_format: ImageFormat::Webp,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

impl Ideogram46RequestExtras {
    /// Parse Ideogram 4.6 extensions from a `PrepareRequest` / `Invoke` JSON payload.
    pub fn from_payload(
        payload: &Value,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                explicit_dimensions: false,
                ..Self::default()
            });
        };

        // Rule 2 & Owner decisions (2026-12-13, 2026-12-18): hard-cut raw `snapback` /
        // `diff_snapback` toggles with loud refusal pointing users to `<edit:name>`.
        for retired in ["snapback", "diff_snapback"] {
            if obj.contains_key(retired) {
                return Err(format!(
                    "The `{retired}` option is retired on Ideogram 4.6. \
                     Use `<edit:name>` in your prompt to edit an image in place, \
                     or `<name>` to use it as a reference."
                ));
            }
        }

        let mut references = Vec::new();
        let mut reference_keys = Vec::new();
        let mut has_edit_target = false;
        let mut extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
        if !extracted.image_references.is_empty() {
            has_edit_target = extracted.promote_edit_to_front();
            for (key, src) in extracted.image_references {
                reference_keys.push(key);
                references.push(src);
            }
        }

        if references.is_empty() {
            if let Some(arr_val) = obj
                .get("reference_images")
                .or_else(|| obj.get("references"))
                .or_else(|| obj.get("images"))
                .filter(|v| !v.is_null())
            {
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| "`reference_images` must be a JSON array".to_owned())?;
                let mut edit_idx: Option<usize> = None;
                for (i, item) in arr.iter().enumerate() {
                    let role = parse_reference_role_field(item)?;
                    let ref_key = item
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
                        staged,
                        &format!("reference_images[{i}]"),
                    )?);
                    reference_keys.push(ref_key);
                }
                if let Some(idx) = edit_idx {
                    if idx > 0 {
                        let edit_src = references.remove(idx);
                        let edit_key = reference_keys.remove(idx);
                        references.insert(0, edit_src);
                        reference_keys.insert(0, edit_key);
                    }
                    has_edit_target = true;
                }
            } else if let Some(single) = obj.get("image").filter(|v| !v.is_null()) {
                let role = parse_reference_role_field(single)?;
                let ref_key = single
                    .as_object()
                    .and_then(|m| {
                        m.get("key")
                            .or_else(|| m.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_owned();
                has_edit_target = role == crate::media_io::ReferenceRole::Edit;
                references.push(ImageInputSource::from_json(single, staged, "image")?);
                reference_keys.push(ref_key);
            }
        }

        let mask = obj
            .get("mask")
            .or_else(|| obj.get("mask_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "mask"))
            .transpose()?;

        let mu = obj
            .get("mu")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(IDEOGRAM46_DEFAULT_MU);
        let std = obj
            .get("std")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(IDEOGRAM46_DEFAULT_STD);
        let alpha = obj
            .get("alpha")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(IDEOGRAM46_DEFAULT_ALPHA);

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let mp = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
                if !mp.is_finite() || mp <= 0.0 {
                    return Err(format!("`megapixels` ({mp}) must be finite and positive"));
                }
                Some(mp)
            }
        };
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null())
            || obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };
        let edit_frame = EditFrame::parse_field(obj)?;
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            references,
            reference_keys,
            mask,
            has_edit_target,
            edit_frame,
            megapixels,
            explicit_dimensions,
            mu,
            std,
            alpha,
            output_format,
            profile,
            attention_backend,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        for r in &mut self.references {
            r.resolve_inputs(staged)?;
        }
        if let Some(ref mut m) = self.mask {
            m.resolve_inputs(staged)?;
        }
        Ok(())
    }

    pub fn default_steps() -> usize {
        IDEOGRAM46_DEFAULT_STEPS
    }

    /// Ideogram 4.6 dev is CFG-free (`1.0`).
    pub fn default_guidance() -> f32 {
        1.0
    }
}

#[cfg(feature = "cuda")]
fn decode_tfs_f32(dtype: &tensorfs::format::Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        tensorfs::format::Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        tensorfs::format::Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()),
        other => Err(Error::Weights(format!(
            "unsupported VAE BN stats dtype {other:?} (expected F32 or BF16)"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn read_flux2_vae_bn_stats(vae_checkpoint: &Checkpoint) -> Result<Ideogram46Flux2VaeBnStats> {
    let comp = vae_checkpoint
        .component("vae")
        .map_err(|e| Error::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
    let cfg = VaeConfig::from_component(comp)?;
    if !cfg.has_batch_norm {
        return Ok(Ideogram46Flux2VaeBnStats::none());
    }
    let read_f32_vec = |key: &str| -> Result<Option<Vec<f32>>> {
        let Some(t) = comp.tensors.iter().find(|t| t.key == key) else {
            return Ok(None);
        };
        let raw = vae_checkpoint
            .read("vae", key)
            .map_err(|e| Error::Weights(format!("read vae.{key}: {e}")))?;
        Ok(Some(decode_tfs_f32(&t.dtype, &raw)?))
    };
    Ok(Ideogram46Flux2VaeBnStats {
        bn_mean: read_f32_vec("bn.running_mean")?,
        bn_var: read_f32_vec("bn.running_var")?,
        bn_eps: cfg.batch_norm_eps,
    })
}

/// Zero-GPU prepared inputs for Ideogram 4.6 (decoded references/mask + Qwen3-VL 13-layer text
/// hidden states).
///
/// Running this phase BEFORE cold-loading the ~20 GiB Ideogram DiT + `Flux2Vae` eliminates cold
/// VRAM overlap between `cozy-llama` (16 GiB) and the DiT, preserves full GPU offload in
/// `cozy-llama`, and surfaces `"expanding prompt"` / `"encoding prompt"` immediately instead of
/// blocking behind cold DiT weight loading.
pub(crate) struct PreparedIdeogram46Inputs {
    ref_images: Vec<RgbImage>,
    effective_width: u32,
    effective_height: u32,
    mask_gray: Option<(Vec<u8>, usize, usize)>,
    hs: ExtractedHiddenStates,
}

/// Output `(width, height)` when the caller omitted `width`, `height` and `aspect_ratio`: an edit
/// target (`has_edit_target` or `edit_frame`) keeps its framed ratio at `extras.megapixels` or
/// `IDEOGRAM46_DEFAULT_MEGAPIXELS` (`4.0` MP, Owner decision 2026-12-18); plain references never
/// set the shape (Owner decision 2026-12-17), so the request's default canvas stands.
fn resolve_ideogram46_effective_dimensions(
    params_w: u32,
    params_h: u32,
    extras: &Ideogram46RequestExtras,
    first_ref_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
        extras.explicit_dimensions,
        extras.has_edit_target,
        extras.edit_frame,
        first_ref_dims,
    ) {
        let target_mp = extras.megapixels.unwrap_or(IDEOGRAM46_DEFAULT_MEGAPIXELS);
        return resolve_ideogram_4_6_size(fw, fh, target_mp);
    }
    Ok((params_w, params_h))
}

/// Resolve the effective `(width, height)` for an Ideogram 4.6 request using probed header
/// dimensions from reference 0 when available (falling back to `req.params.width/height`).
fn resolve_ideogram46_probed_dimensions(req: &Ideogram46AppRequest) -> (u32, u32) {
    let first_ref_dims = req
        .extras
        .references
        .first()
        .and_then(ImageInputSource::probe_dimensions);
    resolve_ideogram46_effective_dimensions(
        req.params.width,
        req.params.height,
        &req.extras,
        first_ref_dims,
    )
    .unwrap_or((req.params.width, req.params.height))
}

/// Apply an explicit `edit_frame` crop/outpaint to reference 0 without ever stretching pixels.
///
/// Matches `qwen_image_2_app.rs`, `minimax_h3_image_app.rs`, and `p_h3_image_app.rs`: only an
/// explicit `extras.edit_frame` crops or outpaints Picture 1. An `<edit:name>` picture without
/// `edit_frame` whose shape differs from an explicitly requested canvas goes to Ideogram 4.6
/// at its own aspect ratio (snapped independently to 32 px in `encode_reference_images`) instead
/// of being auto-letterboxed and overwritten via `diff_snapback`.
///
/// Returns an outpaint mask for `diff_snapback` only when `outpaint_paste_allowed` confirms the
/// canvas does not upscale the source beyond `KEEP_MAX_UPSCALE` (quality audit ED-1).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn apply_explicit_ideogram46_edit_frame(
    ref_images: &mut [RgbImage],
    extras: &Ideogram46RequestExtras,
    effective_width: u32,
    effective_height: u32,
) -> Result<Option<Vec<u8>>> {
    let Some(effective_frame) = extras.edit_frame else {
        return Ok(None);
    };
    let Some(ref0) = ref_images.first_mut() else {
        return Ok(None);
    };
    let rw = ref0.width as u32;
    let rh = ref0.height as u32;
    if effective_frame.is_identity()
        && !aspect_ratio_mismatches(rw, rh, effective_width, effective_height)
    {
        return Ok(None);
    }
    let prepared = prepare_edit_frame(
        &ref0.data,
        rw,
        rh,
        &effective_frame,
        effective_width,
        effective_height,
    )
    .map_err(Error::Config)?;
    let outpaint_mask = if outpaint_paste_allowed(
        prepared.mask_gray.as_deref(),
        &effective_frame,
        rw,
        rh,
        effective_width,
        effective_height,
    ) {
        prepared.mask_gray
    } else {
        None
    };
    *ref0 = RgbImage::new(
        prepared.width as usize,
        prepared.height as usize,
        prepared.rgb,
    )
    .map_err(|e| Error::Media(format!("reference image: {e}")))?;
    Ok(outpaint_mask)
}

/// Combine a user inpaint mask `(mw, mh)` with an outpaint mask `(ew, eh)` using zero-stretch
/// cover-crop alignment (`strassen_media::resize::cover_crop_region`) so non-square masks are
/// never stretched into a mismatched canvas aspect ratio.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn merge_user_mask_with_outpaint(
    user_gray: &[u8],
    mw: usize,
    mh: usize,
    mut outpaint_mask: Vec<u8>,
    ew: usize,
    eh: usize,
) -> Result<Vec<u8>> {
    if outpaint_mask.len() != ew.saturating_mul(eh) {
        return Err(Error::Config(format!(
            "Ideogram 4.6 outpaint mask length {} != expected {} ({ew}x{eh})",
            outpaint_mask.len(),
            ew.saturating_mul(eh)
        )));
    }
    if user_gray.len() != mw.saturating_mul(mh) {
        return Err(Error::Config(format!(
            "Ideogram 4.6 user mask length {} != expected {} ({mw}x{mh})",
            user_gray.len(),
            mw.saturating_mul(mh)
        )));
    }
    let crop = strassen_media::resize::cover_crop_region(mw, mh, ew, eh)
        .map_err(|e| Error::Config(format!("Ideogram 4.6 mask cover-crop failed: {e}")))?;
    for y in 0..eh {
        let sy = crop.y + ((y * crop.height) / eh).min(crop.height - 1);
        for x in 0..ew {
            let sx = crop.x + ((x * crop.width) / ew).min(crop.width - 1);
            let idx = y * ew + x;
            outpaint_mask[idx] = outpaint_mask[idx].max(user_gray[sy * mw + sx]);
        }
    }
    Ok(outpaint_mask)
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn prepare_ideogram46_inputs<W: Write + Send + ?Sized>(
    request_id: &str,
    params: &GenerationParams,
    extras: &Ideogram46RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    llm_dim: usize,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<(Option<PreparedIdeogram46Inputs>, bool)> {
    // 1. Decode any reference images and optional mask.
    let mut ref_images: Vec<RgbImage> = Vec::with_capacity(extras.references.len());
    for src in &extras.references {
        let (w, h, rgb) = src.decode_rgb()?;
        ref_images.push(
            RgbImage::new(w as usize, h as usize, rgb)
                .map_err(|e| Error::Media(format!("reference image: {e}")))?,
        );
    }
    let first_ref_dims = ref_images
        .first()
        .map(|img| (img.width as u32, img.height as u32));
    let (effective_width, effective_height) = resolve_ideogram46_effective_dimensions(
        params.width,
        params.height,
        extras,
        first_ref_dims,
    )
    .map_err(Error::Config)?;
    let mut effective_params = params.clone();
    effective_params.prompt = params.prompt.clone();
    effective_params.width = effective_width;
    effective_params.height = effective_height;

    let outpaint_mask = apply_explicit_ideogram46_edit_frame(
        &mut ref_images,
        extras,
        effective_width,
        effective_height,
    )?;

    let mask_gray: Option<(Vec<u8>, usize, usize)> = match (extras.mask.as_ref(), outpaint_mask) {
        (Some(m), Some(om)) => {
            let (w, h, rgb) = m.decode_rgb()?;
            let user_gray: Vec<u8> = rgb.chunks_exact(3).map(|px| px[0]).collect();
            let ew = effective_width as usize;
            let eh = effective_height as usize;
            let merged = merge_user_mask_with_outpaint(
                &user_gray,
                w as usize,
                h as usize,
                om,
                ew,
                eh,
            )?;
            Some((merged, ew, eh))
        }
        (Some(m), None) => {
            let (w, h, rgb) = m.decode_rgb()?;
            let gray: Vec<u8> = rgb.chunks_exact(3).map(|px| px[0]).collect();
            Some((gray, w as usize, h as usize))
        }
        (None, Some(om)) => Some((om, effective_width as usize, effective_height as usize)),
        (None, None) => None,
    };

    let has_references = !ref_images.is_empty();

    let effective_prompt = effective_params.prompt.as_str();
    if cancel_flag.load(Ordering::Acquire) {
        return Ok((None, true));
    }

    // 2. Encode prompt via unmodified Qwen3-VL-8B-Instruct 13-layer `GemmaInterleaved` extraction
    //    (`add_generation_prompt = !has_references`).
    let hs = crate::llm_client::resolve_hidden_states_cached_with_stage(
        llm_cfg,
        llm_cache,
        None,
        &LlmHiddenStateQuery::ideogram_4_6(effective_prompt, has_references, Some(llm_dim)),
        "Ideogram 4.6 Qwen3-VL-8B hidden states",
        |stage| {
            let _ = send_stage_frame(writer, request_id, stage);
        },
    )?;
    if hs.seq_len > IDEOGRAM46_MAX_TEXT_TOKENS {
        return Err(Error::Config(format!(
            "Ideogram 4.6 prompt exceeds the {IDEOGRAM46_MAX_TEXT_TOKENS} token limit; shorten the prompt and retry"
        )));
    }

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((None, true));
    }

    Ok((
        Some(PreparedIdeogram46Inputs {
            ref_images,
            effective_width,
            effective_height,
            mask_gray,
            hs,
        }),
        false,
    ))
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_ideogram46_denoise_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    pipeline: &mut Ideogram46Pipeline,
    params: &GenerationParams,
    extras: &Ideogram46RequestExtras,
    prepared: PreparedIdeogram46Inputs,
    t_start: Instant,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), true, 0));
    }

    let PreparedIdeogram46Inputs {
        ref_images,
        effective_width,
        effective_height,
        mask_gray,
        hs,
    } = prepared;
    // 3. Encode reference images through shared Flux2Vae into 4x4 `(ph, pw, C=32)` tokens.
    if !ref_images.is_empty() {
        let _ = send_stage_frame(writer, request_id, "encoding reference images");
    }
    let reference_latents = pipeline.encode_reference_images(&ref_images)?;
    let cond = Ideogram46DenoiseConditioning {
        llm_features_bf16: hs.hidden_states_bf16,
        num_text_tokens: hs.seq_len,
        llm_features_dim: hs.hidden_dim,
        reference_latents,
    };

    let grid_h = (effective_height / IDEOGRAM46_PIXEL_STRIDE) as usize;
    let grid_w = (effective_width / IDEOGRAM46_PIXEL_STRIDE) as usize;
    let latent_elems = grid_h * grid_w * IDEOGRAM46_IN_CHANNELS;

    // When an explicit inpaint/outpaint mask is supplied and the source reference or mask does not
    // match `(effective_width, effective_height)`, align both to the output grid via cover-crop so
    // `Ideogram46Pipeline::generate_rgba8` does not silently skip `diff_snapback`.
    let ew = effective_width as usize;
    let eh = effective_height as usize;
    let aligned_mask_gray = match mask_gray {
        Some((bytes, mw, mh)) if mw != ew || mh != eh => {
            let crop = strassen_media::resize::cover_crop_region(mw, mh, ew, eh).map_err(|e| {
                Error::Config(format!("Ideogram 4.6 mask cover-crop failed: {e}"))
            })?;
            let mut resized = vec![0u8; ew * eh];
            for y in 0..eh {
                let sy = crop.y + ((y * crop.height) / eh).min(crop.height - 1);
                for x in 0..ew {
                    let sx = crop.x + ((x * crop.width) / ew).min(crop.width - 1);
                    resized[y * ew + x] = bytes[sy * mw + sx];
                }
            }
            Some((resized, ew, eh))
        }
        other => other,
    };
    let snapback_ref: Option<RgbImage> = if aligned_mask_gray.is_some()
        && let Some(ref0) = ref_images.first()
        && (ref0.width != ew || ref0.height != eh)
    {
        let resized = strassen_media::resize::resize_cover_crop_rgb8(
            &ref0.data,
            ref0.width,
            ref0.height,
            ew,
            eh,
            strassen_media::resize::RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| {
            Error::Config(format!("Ideogram 4.6 snapback reference resize failed: {e}"))
        })?;
        Some(
            RgbImage::new(ew, eh, resized)
                .map_err(|e| Error::Media(format!("snapback reference image: {e}")))?,
        )
    } else {
        None
    };

    let num_images = params.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);
    for img_idx in 0..num_images {
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let init_latents = deterministic_gaussian_f32(img_seed, latent_elems);

        let gen_params = Ideogram46GenerateParams {
            width: effective_width,
            height: effective_height,
            steps: params.steps,
            mu: extras.mu,
            std: extras.std,
            alpha: extras.alpha,
            seed: img_seed,
            // Only invoke Ideogram's legacy `diff_snapback` when an explicit inpaint/outpaint mask
            // was supplied.
            snapback: aligned_mask_gray.is_some(),
            snapback_params: SnapbackParams::default(),
        };

        // Transition explicitly to `"denoising"` (0 / steps) before Step 0 / CUDA graph capture so
        // graph compilation never appears stuck under `"encoding prompt"` or
        // `"encoding reference images"`.
        if !cancel_flag.load(Ordering::Relaxed) {
            let _ = send_progress_frame(
                writer,
                request_id,
                "denoising",
                0,
                params.steps.max(1) as u64,
                0.0,
                0,
            );
        }

        let mut last_step = Instant::now();
        let out = pipeline.generate_rgba8(
            &gen_params,
            &cond,
            init_latents,
            snapback_ref.as_ref().or_else(|| ref_images.first()),
            aligned_mask_gray
                .as_ref()
                .map(|(b, w, h)| (b.as_slice(), *w, *h)),
            |step, total| {
                let step_ms = last_step.elapsed().as_secs_f64() * 1000.0;
                last_step = Instant::now();
                let _ = send_progress_frame(
                    writer,
                    request_id,
                    "denoising",
                    step as u64,
                    total as u64,
                    step_ms,
                    1,
                );
            },
            || cancel_flag.load(Ordering::Relaxed),
        )?;

        if out.cancelled {
            return Ok((Vec::new(), true, 0));
        }

        let out_w = out.image.width;
        let out_h = out.image.height;
        let rgba = out.image.rgba8;
        let encoded = encode_rgba_with_format(&rgba, out_w, out_h, extras.output_format)?;
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    tracing::info!(
        request_id,
        width = effective_width,
        height = effective_height,
        steps = params.steps,
        refs = ref_images.len(),
        elapsed_ms = t_start.elapsed().as_millis() as u64,
        "ideogram-4-6 generation complete"
    );

    Ok((images, false, 0))
}

/// Execute Ideogram 4.6 dev generation against any caller-provided [`Ideogram46Pipeline`]
/// (CPU or CUDA).
///
/// Returns `(images, cancelled, peak_vram_bytes)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_ideogram46_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    pipeline: &mut Ideogram46Pipeline,
    params: &GenerationParams,
    extras: &Ideogram46RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    let t_start = Instant::now();
    let llm_dim = pipeline.transformer().config.llm_features_dim;
    let (prepared, cancelled) = prepare_ideogram46_inputs(
        request_id,
        params,
        extras,
        llm_cfg,
        llm_cache,
        llm_dim,
        &cancel_flag,
        writer,
    )?;
    let Some(prepared) = prepared else {
        return Ok((Vec::new(), cancelled, 0));
    };
    execute_ideogram46_denoise_with_pipeline(
        request_id,
        pipeline,
        params,
        extras,
        prepared,
        t_start,
        cancel_flag,
        writer,
    )
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_ideogram46_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_weights_fp: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Ideogram46,
        device,
        primary_sha256,
        vae_weights_fp,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::Ideogram46` cached across warm invokes on
/// `LoadedConstruction`.
///
/// Field declaration order is safety-critical: `pipeline` drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub struct WarmIdeogram46Runner {
    pipeline: Ideogram46Pipeline,
    dit_lane: strassen::QuantLane,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmIdeogram46Runner {
    _unused: (),
}

impl Runner for WarmIdeogram46Runner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        #[cfg(feature = "cuda")]
        {
            let mut out = vec![Arc::clone(&self.engine)];
            if let Some(vae_engine) = self.pipeline.vae_engine() {
                out.push(Arc::clone(vae_engine));
            }
            out
        }
        #[cfg(not(feature = "cuda"))]
        {
            Vec::new()
        }
    }

    fn supports_host_ram_demotion(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.engines().iter().any(|e| e.use_vmm_streaming())
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn set_loras(&mut self, set: Option<Arc<LoraSet>>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.set_loras(set);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.pipeline.clear_graph_cache();
            self.pipeline.detach_shared_vae();
            self.engine.release_ephemeral_buffers();
        }
    }

    fn demote(&mut self) {
        self.release_scratch();
        #[cfg(feature = "cuda")]
        {
            let _ = self.engine.reclaim_own_vmm_weights();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Strict serde wire schema for `ideogram-4-6` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Ideogram46WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    megapixels: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    num_inference_steps: Option<Value>,
    #[serde(default)]
    guidance: Option<Value>,
    #[serde(default)]
    guidance_scale: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    num_images: Option<Value>,
    #[serde(default)]
    batch_size: Option<Value>,
    #[serde(default)]
    edit_frame: Option<Value>,
    #[serde(default)]
    mask: Option<Value>,
    #[serde(default)]
    mask_image: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    images: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    reference_images: Option<Value>,
    #[serde(default)]
    mu: Option<Value>,
    #[serde(default)]
    std: Option<Value>,
    #[serde(default)]
    alpha: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

fn check_ideogram46_retired_fields(payload: &Value) -> std::result::Result<(), String> {
    let Some(obj) = payload.as_object() else {
        return Ok(());
    };
    for retired in ["snapback", "diff_snapback"] {
        if obj.contains_key(retired) {
            return Err(format!(
                "The `{retired}` option is retired on Ideogram 4.6. \
                 Use `<edit:name>` in your prompt to edit an image in place, \
                 or `<name>` to use it as a reference."
            ));
        }
    }
    if obj.contains_key("keep_unchanged") {
        return Err(
            "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference."
                .to_owned(),
        );
    }
    Ok(())
}

/// Strongly-typed `ideogram-4-6` request parsed and validated by [`Ideogram46App`].
#[derive(Debug, Clone)]
pub struct Ideogram46AppRequest {
    pub params: GenerationParams,
    pub extras: Ideogram46RequestExtras,
}

impl<'de> Deserialize<'de> for Ideogram46AppRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(
            &normalized,
            &["edit_frame", "profile", "attention_backend", "attention_kernel"],
        );
        check_ideogram46_retired_fields(&sanitized).map_err(serde::de::Error::custom)?;
        let _wire: Ideogram46WireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras = Ideogram46RequestExtras::from_payload(&sanitized, &StagedInputs::empty())
            .map_err(serde::de::Error::custom)?;
        let params = parse_generation_params(
            &sanitized,
            "generate",
            ModelFamily::Ideogram46,
            "ideogram-4-6-dev",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `ideogram-4-6` (`cr-362`).
pub struct Ideogram46App;

const IDEOGRAM46_COMMON_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "steps",
    "num_inference_steps",
    "guidance",
    "guidance_scale",
    "turbo",
    "num_images",
    "batch_size",
    "edit_frame",
    "mask",
    "mask_image",
    "image",
    "images",
    "references",
    "reference_images",
    "mu",
    "std",
    "alpha",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const IDEOGRAM46_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: IDEOGRAM46_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: IDEOGRAM46_COMMON_FIELDS,
    },
];

impl ModelApp for Ideogram46App {
    const FAMILY: &'static str = "ideogram-4-6";
    type Request = Ideogram46AppRequest;
    type Runner = WarmIdeogram46Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: IDEOGRAM46_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let normalized = if payload.is_null() {
            json!({})
        } else {
            payload.clone()
        };
        check_ideogram46_retired_fields(&normalized)?;
        let _wire: Ideogram46WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid ideogram-4-6 request: {e}"))?;
        let extras = Ideogram46RequestExtras::from_payload(&normalized, staged)?;
        let params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::Ideogram46,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let pre_encode_query = Some(LlmHiddenStateQuery::ideogram_4_6(
            &params.prompt,
            !extras.references.is_empty(),
            None,
        ));
        let adjustments = params.adjustments.clone();
        Ok((
            Ideogram46AppRequest { params, extras },
            adjustments,
            pre_encode_query,
        ))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.extras.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        let (w, h) = resolve_ideogram46_probed_dimensions(req);
        Some(
            DenoiseGeometry::image(w, h)
                .with_text_tokens(strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET)
                .with_reference_tokens(crate::server::estimate_ideogram46_reference_tokens(
                    w,
                    h,
                    &req.extras.references,
                )),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let (w, h) = resolve_ideogram46_probed_dimensions(req);
        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(w));
        features.insert("height".into(), Value::from(h));
        features.insert("steps".into(), Value::from(req.params.steps));
        features.insert(
            "guidance_scale".into(),
            Value::from(req.params.guidance_scale),
        );
        features.insert("seed".into(), Value::from(req.params.seed));
        features.insert("num_images".into(), Value::from(req.params.num_images));
        features.insert("turbo".into(), Value::from(req.params.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = req.params.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(req.extras.output_format.as_str()),
        );
        features.insert(
            "reference_count".into(),
            Value::from(req.extras.references.len()),
        );
        if req.extras.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let (active_dit, active_vae) = bind.select_dit_and_vae(req.params.turbo);
        let vae_source = active_vae.unwrap_or_else(|| Arc::clone(&active_dit));
        let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(ctx.device, &vae_source);
        build_ideogram46_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &active_dit.id().sha256,
            &vae_key.warm_key_tag(),
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = bind
                .find_checkpoint_by_sha(&key.primary_sha256)
                .unwrap_or_else(|| Arc::clone(&bind.primary_checkpoint));
            let explicit_slot_vae = || {
                bind.active_slots()
                    .find(|(k, ck)| {
                        matches!(
                            k.rsplit('.').next().unwrap_or(k).to_ascii_lowercase().as_str(),
                            "vae" | "video_vae" | "vae_decoder"
                        ) && ck.header().component("vae").is_some()
                    })
                    .map(|(_, ck)| Arc::clone(ck))
            };
            let bundled_vae = || {
                active_dit
                    .header()
                    .component("vae")
                    .is_some()
                    .then(|| Arc::clone(&active_dit))
            };
            let fallback_vae = || {
                bind.vae_checkpoint
                    .as_ref()
                    .filter(|ck| ck.header().component("vae").is_some())
                    .cloned()
            };
            let vae_source = if bind.vae_explicit {
                explicit_slot_vae()
                    .or_else(bundled_vae)
                    .or_else(fallback_vae)
            } else {
                bundled_vae()
                    .or_else(fallback_vae)
                    .or_else(explicit_slot_vae)
            }
            .ok_or_else(|| {
                Error::Config(
                    "Ideogram 4.6 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                        .into(),
                )
            })?;
            let bn_stats = read_flux2_vae_bn_stats(&vae_source)?;
            let dit_comp = active_dit
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Ideogram46Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let activation_headroom_bytes = ideogram46_activation_headroom_bytes(2048, 2048);
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&active_dit),
                "transformer",
                QuantPolicy::auto(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), activation_headroom_bytes);
            let transformer = Ideogram46Transformer::load(&dit_cfg, &dit_loader)?;
            let dit_lane = dit_loader.dominant_lane();
            let init_attn_policy = crate::resolve_image_attention_policy_for_lane(
                InferenceProfile::Quality,
                None,
                engine.arch(),
                dit_lane,
            )?;
            let pipeline = Ideogram46Pipeline::new(Arc::clone(&engine), transformer)
                .with_vae_bn_stats(bn_stats)
                .with_attn_policy(init_attn_policy);
            Ok(WarmIdeogram46Runner {
                pipeline,
                dit_lane,
                active_adapters: Vec::new(),
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, key, ctx);
            Err(Error::Unsupported(
                "Ideogram 4.6 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(feature = "cuda")]
        {
            let bind = ctx.binding();
            let (active_dit, active_vae) = bind.select_dit_and_vae(req.params.turbo);
            let vae_source = active_vae
                .or_else(|| {
                    active_dit
                        .header()
                        .component("vae")
                        .is_some()
                        .then(|| Arc::clone(&active_dit))
                })
                .ok_or_else(|| {
                    Error::Config(
                        "Ideogram 4.6 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                            .into(),
                    )
                })?;
            let policies = ctx.policies().clone();
            let shared_flux2_vae = ctx.shared_flux2_vae().ok_or_else(|| {
                Error::Config("Ideogram 4.6 RunCtx missing shared_flux2_vae cache".into())
            })?;
            if !runner.pipeline.has_vae() {
                let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(policies.device, &vae_source);
                let (shared_vae, vae_hit) = shared_flux2_vae.get_or_try_insert_with(
                    vae_key.clone(),
                    || -> Result<SharedFlux2VaeEntry> {
                        let vae_engine = Engine::cuda(
                            EngineConfig::new()
                                .with_device(policies.device)
                                .with_sidecar_path(&policies.sidecar_path),
                        )?;
                        let vae = Flux2Vae::from_checkpoint(
                            Arc::clone(&vae_engine),
                            Arc::clone(&vae_source),
                        )?;
                        Ok(SharedFlux2VaeEntry {
                            vae: Arc::new(vae),
                            engine: vae_engine,
                        })
                    },
                )?;
                if vae_hit {
                    tracing::info!(
                        vae_weights_fp = %vae_key.weights_fingerprint,
                        vae_config_fp = %vae_key.config_fingerprint,
                        "Ideogram 4.6 reused shared Flux2Vae by weight+config fingerprint (0s reload)"
                    );
                }
                runner
                    .pipeline
                    .set_shared_vae(shared_vae.vae, shared_vae.engine);
            }

            let lora_slots = crate::lora_slots::extract_transformer_lora_slots(
                &active_dit,
                bind.active_slots()
                    .filter(|(k, _)| !matches!(k.rsplit('.').next().unwrap_or(k), "full" | "model")),
            );
            let requested_adapters = crate::lora_slots::transformer_adapter_keys(&lora_slots);
            if runner.active_adapters != requested_adapters {
                let lora_set = if lora_slots.is_empty() {
                    None
                } else {
                    Some(crate::lora_slots::load_transformer_lora_set(
                        "Ideogram 4.6",
                        &lora_slots,
                    )?)
                };
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters;
            }

            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("Ideogram 4.6 RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let attn_policy = crate::resolve_image_attention_policy_for_lane(
                req.extras.profile,
                req.extras.attention_backend,
                runner.engine.arch(),
                runner.dit_lane,
            )?;
            runner.pipeline.set_attn_policy(attn_policy);
            runner.engine.set_planned_denoise_steps(Some(req.params.steps.max(1)));

            let request_id = ctx.request_id().to_owned();
            let cancel_flag = ctx.cancel_token();
            let (images, cancelled, _) = execute_ideogram46_with_pipeline(
                &request_id,
                &mut runner.pipeline,
                &req.params,
                &req.extras,
                &llm_cfg,
                llm_cache,
                cancel_flag,
                ctx.writer_mut(),
            )?;
            let peak_vram_bytes = runner.engine.mem_info().map_or(0, |(used, _)| used);
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes });
            }
            let (out_w, out_h) = images
                .first()
                .map_or((req.params.width, req.params.height), |img| {
                    (img.width, img.height)
                });
            let references = crate::media_io::bound_references(&req.extras.references, req.extras.has_edit_target)?;
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: req.params.prompt,
                width: out_w,
                height: out_h,
                steps: req.params.steps,
                guidance_scale: req.params.guidance_scale,
                seed: req.params.seed,
                references,
                peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "Ideogram 4.6 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

/// Estimate CUDA activation headroom (`StepCtx` + attention/MLP intermediates) from output
/// resolution so `WeightLoader::with_vram_budget` switches to VMM block streaming before a
/// 24 GiB GPU OOMs on `bf16` 4 MP (`2048×2048`, ~2.63 GiB `StepCtx`) generations.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn ideogram46_activation_headroom_bytes(width: u32, height: u32) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels >= 3_500_000 {
        3_072 * MIB
    } else if pixels >= 1_500_000 {
        1_536 * MIB
    } else {
        512 * MIB
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;

    #[test]
    fn ideogram46_extras_parses_structured_prompt_edit_role_and_refuses_retired_snapback() {
        // 1. Plain `<name>` reference -> `has_edit_target == false`
        let payload = json!({
            "prompt": {
                "text": "change the teapot to emerald ceramic",
                "references": [
                    { "type": "image", "key": "teapot", "file": "a_ref" }
                ]
            },
            "mu": 1.3,
            "std": 2.0,
            "alpha": 0.2,
            "output_format": "webp"
        });
        let mut staged = StagedInputs::empty();
        staged.insert("a_ref", PathBuf::from("/tmp/a.png"));
        staged.insert("hat_ref", PathBuf::from("/tmp/hat.png"));
        staged.insert("scene_ref", PathBuf::from("/tmp/scene.png"));
        let extras = Ideogram46RequestExtras::from_payload(&payload, &staged).unwrap();
        assert_eq!(extras.references.len(), 1);
        assert!(!extras.has_edit_target);
        assert!((extras.mu - 1.3).abs() < 1e-12);
        assert!((extras.std - 2.0).abs() < 1e-12);
        assert!((extras.alpha - 0.2).abs() < 1e-12);
        assert_eq!(extras.output_format, ImageFormat::Webp);

        // 2. `<edit:name>` (`role == "edit"`) at index 1 promotes to front and sets `has_edit_target = true`.
        let edit_payload = json!({
            "prompt": {
                "text": "put <hat> on <scene>",
                "references": [
                    { "type": "image", "key": "hat", "file": "hat_ref", "role": "reference" },
                    { "type": "image", "key": "scene", "file": "scene_ref", "role": "edit" }
                ]
            }
        });
        let edit_extras = Ideogram46RequestExtras::from_payload(&edit_payload, &staged).unwrap();
        assert!(edit_extras.has_edit_target);
        assert_eq!(
            edit_extras.references[0],
            ImageInputSource::Staged(PathBuf::from("/tmp/scene.png"))
        );
        assert_eq!(
            edit_extras.reference_keys,
            vec!["scene".to_owned(), "hat".to_owned()]
        );

        // 3. Rule-2 retired-key refusal: `snapback` and `diff_snapback` fail loudly even when false/null!
        for retired_key in ["snapback", "diff_snapback"] {
            for val in [json!(true), json!(false), Value::Null] {
                let err = Ideogram46RequestExtras::from_payload(
                    &json!({ retired_key: val }),
                    &StagedInputs::empty(),
                )
                .unwrap_err();
                assert!(err.contains(retired_key), "{err}");
                assert!(err.contains("<edit:name>"), "{err}");
                assert!(!err.contains("Owner decision"), "{err}");
                assert!(!err.contains("2026-"), "{err}");
            }
        }
    }

    #[test]
    fn ideogram46_llm_query_sets_13_layers_gemma_interleaved_and_chat_switch() {
        let q_t2i = LlmHiddenStateQuery::ideogram_4_6("a misty valley", false, Some(53248));
        assert_eq!(
            q_t2i.layers,
            vec![0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
        );
        assert_eq!(q_t2i.packing.as_deref(), Some("gemma_interleaved"));
        assert!(!q_t2i.add_special_tokens);
        assert!(q_t2i.parse_special);
        assert!(q_t2i.prompt.ends_with("<|im_start|>assistant\n"));

        let q_i2i = LlmHiddenStateQuery::ideogram_4_6("add snow", true, Some(53248));
        assert_eq!(q_i2i.prompt, "<|im_start|>user\nadd snow<|im_end|>\n");
        assert!(!q_i2i.prompt.contains("assistant"));
    }

    #[test]
    fn ideogram46_register_incoming_engine_scoped_raii_and_dedup() {
        use strassen::SmArch;
        use strassen::engine::Engine;

        let cache = SharedLlmClientCache::new();
        let eng1 = Engine::cpu(SmArch::Sm90);
        let eng2 = Engine::cpu(SmArch::Sm90);
        assert_eq!(cache.incoming_engine_count(), 0);

        {
            let _g1 = cache.register_incoming_engine_scoped(Arc::clone(&eng1));
            assert_eq!(cache.incoming_engine_count(), 1);

            // Re-registering the same engine deduplicates and leaves cleanup to the outer guard.
            {
                let _g1_nested = cache.register_incoming_engine_scoped(Arc::clone(&eng1));
                assert_eq!(cache.incoming_engine_count(), 1);
            }
            assert_eq!(cache.incoming_engine_count(), 1);

            let _g2 = cache.register_incoming_engine_scoped(Arc::clone(&eng2));
            assert_eq!(cache.incoming_engine_count(), 2);
        }

        // Dropping both guards removes all registered engines without leaking stale entries.
        assert_eq!(cache.incoming_engine_count(), 0);
    }

    #[test]
    fn ideogram46_megapixels_size_resolution_respects_grid_and_bounds() {
        // Owner decision (2026-12-18): Ideogram 4.6 defaults to 4.0 MP (2048×2048 at 1:1).
        assert_eq!(
            resolve_ideogram_4_6_size(1, 1, IDEOGRAM46_DEFAULT_MEGAPIXELS).unwrap(),
            (2048, 2048)
        );
        assert_eq!(resolve_ideogram_4_6_size(1, 1, 4.0).unwrap(), (2048, 2048));
        assert_eq!(resolve_ideogram_4_6_size(1, 1, 2.0).unwrap(), (1456, 1456));
        assert_eq!(resolve_ideogram_4_6_size(1, 1, 1.0).unwrap(), (1024, 1024));
        assert_eq!(resolve_ideogram_4_6_size(16, 9, 4.0).unwrap(), (2736, 1536));
        assert_eq!(resolve_ideogram_4_6_size(6, 1, 4.0).unwrap(), (4992, 832));
        assert_eq!(resolve_ideogram_4_6_size(1, 1, 16.0).unwrap(), (4096, 4096));

        for (aw, ah) in [(1, 1), (16, 9), (9, 16), (6, 1), (1, 6), (20, 1)] {
            for mp in [0.25, 1.0, 2.0, 4.0, 16.0, 32.0] {
                let (w, h) = resolve_ideogram_4_6_size(aw, ah, mp).unwrap();
                assert_eq!(w % IDEOGRAM46_PIXEL_STRIDE, 0);
                assert_eq!(h % IDEOGRAM46_PIXEL_STRIDE, 0);
                ideogram_4_6::check_image_size("output", w, h).unwrap();
            }
        }
        assert!(resolve_ideogram_4_6_size(0, 1, 4.0).is_err());
        assert!(resolve_ideogram_4_6_size(1, 0, 4.0).is_err());
        assert!(resolve_ideogram_4_6_size(1, 1, 0.0).is_err());
        assert!(resolve_ideogram_4_6_size(1, 1, f64::NAN).is_err());
    }

    #[test]
    fn ideogram46_activation_headroom_scales_with_resolution() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(ideogram46_activation_headroom_bytes(1024, 1024), 512 * MIB);
        assert_eq!(
            ideogram46_activation_headroom_bytes(1456, 1456),
            1_536 * MIB
        );
        assert_eq!(
            ideogram46_activation_headroom_bytes(1920, 1080),
            1_536 * MIB
        );
        assert_eq!(
            ideogram46_activation_headroom_bytes(2048, 2048),
            3_072 * MIB
        );
        assert_eq!(
            ideogram46_activation_headroom_bytes(2736, 1536),
            3_072 * MIB
        );
    }

    #[test]
    fn ideogram46_parses_and_validates_edit_frame() {
        let mut inputs = StagedInputs::empty();
        inputs.insert("in0", PathBuf::from("/tmp/portrait.png"));

        let parsed = Ideogram46RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": {
                    "text": "extend scene around <hero>",
                    "references": [{"key": "hero", "type": "image", "file": "in0", "role": "edit"}]
                },
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            &inputs,
        )
        .unwrap();
        assert!(parsed.has_edit_target);
        assert_eq!(
            parsed.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (fw, fh) = parsed.edit_frame.unwrap().framed_dimensions(768, 1024);
        let (out_w, out_h) = resolve_ideogram_4_6_size(fw, fh, 1.0).unwrap();
        assert!(
            out_w > out_h,
            "2x outpaint of 3:4 must be landscape, got {out_w}x{out_h}"
        );

        assert!(
            Ideogram46RequestExtras::from_payload(
                &serde_json::json!({"edit_frame": {"x": 1.5, "y": 0.0, "w": 1.0, "h": 1.0}}),
                &inputs,
            )
            .is_err()
        );
    }

    #[test]
    fn ideogram46_default_edit_megapixels_defaults_to_4mp_and_preserves_aspect_ratio() {
        // Owner decision (2026-12-18): omitted `megapixels` on `<edit:>` defaults to 4.0 MP while
        // preserving the edited image's aspect ratio; explicit `megapixels` overrides still apply.
        let edit_extras = Ideogram46RequestExtras {
            explicit_dimensions: false,
            has_edit_target: true,
            ..Default::default()
        };
        let (w, h) =
            resolve_ideogram46_effective_dimensions(2048, 2048, &edit_extras, Some((480, 576)))
                .unwrap();
        assert_eq!((w, h), (1872, 2240));
        let src_ratio = 480.0 / 576.0;
        let out_ratio = f64::from(w) / f64::from(h);
        assert!((out_ratio - src_ratio).abs() < 0.01);

        let explicit_1mp = Ideogram46RequestExtras {
            explicit_dimensions: false,
            has_edit_target: true,
            megapixels: Some(1.0),
            ..Default::default()
        };
        assert_eq!(
            resolve_ideogram46_effective_dimensions(2048, 2048, &explicit_1mp, Some((480, 576)))
                .unwrap(),
            (928, 1120)
        );
        let explicit_16mp = Ideogram46RequestExtras {
            explicit_dimensions: false,
            has_edit_target: true,
            megapixels: Some(16.0),
            ..Default::default()
        };
        assert_eq!(
            resolve_ideogram46_effective_dimensions(2048, 2048, &explicit_16mp, Some((2048, 2048)))
                .unwrap(),
            (4096, 4096)
        );

        // A plain `<ref>` never sets the canvas shape.
        let ref_extras = Ideogram46RequestExtras {
            explicit_dimensions: false,
            has_edit_target: false,
            ..Default::default()
        };
        assert_eq!(
            resolve_ideogram46_effective_dimensions(2048, 2048, &ref_extras, Some((1920, 1080)))
                .unwrap(),
            (2048, 2048)
        );
        // Explicit dimensions always win over reference aspect ratio.
        let explicit_extras = Ideogram46RequestExtras {
            explicit_dimensions: true,
            has_edit_target: false,
            ..Default::default()
        };
        assert_eq!(
            resolve_ideogram46_effective_dimensions(
                2048,
                2048,
                &explicit_extras,
                Some((1920, 1080))
            )
            .unwrap(),
            (2048, 2048)
        );
    }

    #[test]
    fn ideogram46_edit_portrait_and_landscape_preserve_aspect_without_auto_letterbox() {
        // 1. Portrait 768×1344 (9:16) `<edit:name>` without explicit dimensions keeps 9:16 canvas
        //    and never modifies or letterboxes reference 0.
        let edit_extras = Ideogram46RequestExtras {
            explicit_dimensions: false,
            has_edit_target: true,
            edit_frame: None,
            ..Default::default()
        };
        let (pw, ph) =
            resolve_ideogram46_effective_dimensions(1456, 1456, &edit_extras, Some((768, 1344)))
                .unwrap();
        assert!(pw < ph, "portrait edit must stay portrait, got {pw}x{ph}");
        assert_eq!(pw % IDEOGRAM46_PIXEL_STRIDE, 0);
        assert_eq!(ph % IDEOGRAM46_PIXEL_STRIDE, 0);
        let portrait_ratio = 768.0 / 1344.0;
        let portrait_out_ratio = f64::from(pw) / f64::from(ph);
        assert!(
            ((portrait_out_ratio / portrait_ratio) - 1.0).abs() < 0.02,
            "portrait ratio drifted: {pw}x{ph} ({portrait_out_ratio:.4} vs {portrait_ratio:.4})"
        );

        let portrait_ref = RgbImage::new(768, 1344, vec![42u8; 768 * 1344 * 3]).unwrap();
        let mut refs = vec![portrait_ref.clone()];
        let mask = apply_explicit_ideogram46_edit_frame(&mut refs, &edit_extras, pw, ph).unwrap();
        assert!(mask.is_none());
        assert_eq!((refs[0].width, refs[0].height), (768, 1344));

        // 2. Landscape 1344×768 (16:9) `<edit:name>` without explicit dimensions keeps 16:9 canvas.
        let (lw, lh) =
            resolve_ideogram46_effective_dimensions(1456, 1456, &edit_extras, Some((1344, 768)))
                .unwrap();
        assert!(lw > lh, "landscape edit must stay landscape, got {lw}x{lh}");
        let landscape_ratio = 1344.0 / 768.0;
        let landscape_out_ratio = f64::from(lw) / f64::from(lh);
        assert!(
            ((landscape_out_ratio / landscape_ratio) - 1.0).abs() < 0.02,
            "landscape ratio drifted: {lw}x{lh} ({landscape_out_ratio:.4} vs {landscape_ratio:.4})"
        );
        let landscape_ref = RgbImage::new(1344, 768, vec![99u8; 1344 * 768 * 3]).unwrap();
        let mut lrefs = vec![landscape_ref.clone()];
        let lmask =
            apply_explicit_ideogram46_edit_frame(&mut lrefs, &edit_extras, lw, lh).unwrap();
        assert!(lmask.is_none());
        assert_eq!((lrefs[0].width, lrefs[0].height), (1344, 768));

        // 3. Portrait 768×1344 `<edit:name>` with an explicit mismatched 16:9 canvas (1936×1088)
        //    and NO `edit_frame` must NOT synthesize auto-letterbox bars or an outpaint snapback
        //    mask; reference 0 stays untouched at its native 768×1344 aspect ratio.
        let mismatched_edit = Ideogram46RequestExtras {
            explicit_dimensions: true,
            has_edit_target: true,
            edit_frame: None,
            ..Default::default()
        };
        let mut mismatched_refs = vec![portrait_ref.clone()];
        let mismatched_mask =
            apply_explicit_ideogram46_edit_frame(&mut mismatched_refs, &mismatched_edit, 1936, 1088)
                .unwrap();
        assert!(
            mismatched_mask.is_none(),
            "unrequested outpaint snapback mask must not be synthesized without explicit edit_frame"
        );
        assert_eq!(
            (mismatched_refs[0].width, mismatched_refs[0].height),
            (768, 1344)
        );
        assert_eq!(mismatched_refs[0].data, portrait_ref.data);

        // 4. Multi-reference mixed portrait (768×1344) + landscape (1344×768) plain references
        //    retain their independent native shapes.
        let multi_ref_extras = Ideogram46RequestExtras {
            explicit_dimensions: true,
            has_edit_target: false,
            edit_frame: None,
            ..Default::default()
        };
        let mut multi_refs = vec![portrait_ref, landscape_ref];
        let multi_mask =
            apply_explicit_ideogram46_edit_frame(&mut multi_refs, &multi_ref_extras, 1456, 1456)
                .unwrap();
        assert!(multi_mask.is_none());
        assert_eq!((multi_refs[0].width, multi_refs[0].height), (768, 1344));
        assert_eq!((multi_refs[1].width, multi_refs[1].height), (1344, 768));
    }

    #[test]
    fn ideogram46_explicit_edit_frame_outpaint_guards_upscale_and_cover_crops_user_mask() {
        let frame = EditFrame {
            x: -0.5,
            y: 0.0,
            w: 2.0,
            h: 1.0,
        };
        let outpaint_extras = Ideogram46RequestExtras {
            explicit_dimensions: true,
            has_edit_target: true,
            edit_frame: Some(frame),
            ..Default::default()
        };

        // 1. 1.0× scale explicit outpaint (768×1024 -> 1536×1024) frames unstretched and allows
        //    snapback outpaint mask (center = 0, left/right margins = 255).
        let mut refs_1x = vec![RgbImage::new(768, 1024, vec![120u8; 768 * 1024 * 3]).unwrap()];
        let mask_1x =
            apply_explicit_ideogram46_edit_frame(&mut refs_1x, &outpaint_extras, 1536, 1024)
                .unwrap()
                .expect("1x explicit outpaint should retain outpaint mask");
        assert_eq!((refs_1x[0].width, refs_1x[0].height), (1536, 1024));
        assert_eq!(mask_1x[512 * 1536 + 768], 0);
        assert_eq!(mask_1x[512 * 1536 + 10], 255);
        assert_eq!(mask_1x[512 * 1536 + 1525], 255);

        // 2. Heavy-upscale explicit outpaint (256×384 -> 2048×1536, 4× scale) frames reference 0
        //    unstretched for the model, but suppresses snapback paste-over (`None`, ED-1).
        let mut refs_4x = vec![RgbImage::new(256, 384, vec![120u8; 256 * 384 * 3]).unwrap()];
        let mask_4x =
            apply_explicit_ideogram46_edit_frame(&mut refs_4x, &outpaint_extras, 2048, 1536)
                .unwrap();
        assert_eq!((refs_4x[0].width, refs_4x[0].height), (2048, 1536));
        assert!(
            mask_4x.is_none(),
            "4x upscaled outpaint must not enable blurry diff_snapback paste-over"
        );

        // 3. Merging a portrait 100×200 user mask (horizontal white band y=90..110) onto a
        //    landscape 200×100 outpaint canvas uses uniform cover-crop (crop y=75..125, h=50 ->
        //    2× uniform scale => band covers y=30..70, NOT squished to 10 rows).
        let mut user_gray = vec![0u8; 100 * 200];
        for y in 90..110 {
            for x in 0..100 {
                user_gray[y * 100 + x] = 200;
            }
        }
        let mut outpaint = vec![0u8; 200 * 100];
        for y in 0..100 {
            outpaint[y * 200] = 255;
        }
        let merged =
            merge_user_mask_with_outpaint(&user_gray, 100, 200, outpaint, 200, 100).unwrap();
        let center_band_rows = (0..100).filter(|&y| merged[y * 200 + 100] == 200).count();
        assert_eq!(
            center_band_rows, 40,
            "uniform 2x cover-crop must map 20 src rows to 40 dst rows, got {center_band_rows}"
        );
        assert_eq!(merged[0], 255, "outpaint margin must be preserved");
    }

    #[test]
    fn ideogram46_denoise_geometry_and_summary_features_use_probed_edit_dimensions() {
        let params = parse_generation_params(
            &json!({"prompt": "edit <photo>"}),
            "image",
            ModelFamily::Ideogram46,
            "ideogram-4-6-dev",
        )
        .unwrap();
        // Owner decision (2026-12-18): Ideogram 4.6 defaults to 4.0 MP (2048×2048 at 1:1).
        assert_eq!((params.width, params.height), (2048, 2048));

        let req = Ideogram46AppRequest {
            params,
            extras: Ideogram46RequestExtras {
                references: vec![ImageInputSource::InlineRgb {
                    width: 768,
                    height: 1344,
                    rgb: vec![0u8; 768 * 1344 * 3],
                }],
                reference_keys: vec!["photo".to_owned()],
                has_edit_target: true,
                explicit_dimensions: false,
                ..Default::default()
            },
        };
        let (eff_w, eff_h) =
            resolve_ideogram46_effective_dimensions(1456, 1456, &req.extras, Some((768, 1344)))
                .unwrap();
        assert!(eff_w < eff_h);

        let geom = Ideogram46App::denoise_geometry(&req).unwrap();
        assert_eq!((geom.width, geom.height), (eff_w, eff_h));

        let meta = PrepareMeta {
            application: "ideogram-4-6",
            variant_name: "ideogram-4-6-dev",
            block_count: 34,
            residency_mode: None,
            output_schema: None,
        };
        let summary = Ideogram46App::summary_features(&req, &meta);
        assert_eq!(summary.get("width"), Some(&Value::from(eff_w)));
        assert_eq!(summary.get("height"), Some(&Value::from(eff_h)));
    }

    #[test]
    fn ideogram46_owner_2026_12_18_raw_output_and_uniform_reference_canvas_rules() {
        // 1. Plain multi-ref generation (e.g. cm-011 P-short-jog / P-short-kick: two non-square
        //    references with no `<edit:>` role and no explicit aspect_ratio) keeps the default
        //    1:1 canvas (1456x1456), preserves reference order, and never synthesizes snapback.
        let mut staged = StagedInputs::empty();
        staged.insert("p1_ref", PathBuf::from("/tmp/p1.png"));
        staged.insert("a4_ref", PathBuf::from("/tmp/a4.png"));
        let multi_ref_payload = json!({
            "prompt": {
                "text": "Put the woman from Image 1 in the pose of Image 2, realistic style.",
                "references": [
                    { "type": "image", "key": "p1", "file": "p1_ref", "role": "reference" },
                    { "type": "image", "key": "a4", "file": "a4_ref", "role": "reference" }
                ]
            }
        });
        let extras = Ideogram46RequestExtras::from_payload(&multi_ref_payload, &staged).unwrap();
        assert!(!extras.has_edit_target);
        assert!(!extras.explicit_dimensions);
        assert_eq!(extras.reference_keys, vec!["p1".to_owned(), "a4".to_owned()]);
        assert_eq!(
            resolve_ideogram46_effective_dimensions(1456, 1456, &extras, Some((768, 1344)))
                .unwrap(),
            (1456, 1456)
        );
        let mut ref_imgs = vec![
            RgbImage::new(768, 1344, vec![10u8; 768 * 1344 * 3]).unwrap(),
            RgbImage::new(1344, 768, vec![20u8; 1344 * 768 * 3]).unwrap(),
        ];
        assert!(
            apply_explicit_ideogram46_edit_frame(&mut ref_imgs, &extras, 1456, 1456)
                .unwrap()
                .is_none()
        );

        // 2. Explicit `<edit:name>` (e.g. cm-011 W-short-a1) without `edit_frame` or `mask`
        //    inherits ref 0's portrait shape and produces no outpaint/snapback paste-back mask.
        let edit_payload = json!({
            "prompt": {
                "text": "Make Image 1 realistic.",
                "references": [
                    { "type": "image", "key": "a1", "file": "a4_ref", "role": "edit" }
                ]
            }
        });
        let edit_extras = Ideogram46RequestExtras::from_payload(&edit_payload, &staged).unwrap();
        assert!(edit_extras.has_edit_target);
        assert!(edit_extras.edit_frame.is_none());
        assert!(edit_extras.mask.is_none());
        let (ew, eh) =
            resolve_ideogram46_effective_dimensions(1456, 1456, &edit_extras, Some((768, 1344)))
                .unwrap();
        assert!(ew < eh, "explicit <edit:> must inherit portrait shape, got {ew}x{eh}");
        let mut edit_imgs = vec![RgbImage::new(768, 1344, vec![30u8; 768 * 1344 * 3]).unwrap()];
        assert!(
            apply_explicit_ideogram46_edit_frame(&mut edit_imgs, &edit_extras, ew, eh)
                .unwrap()
                .is_none()
        );
    }
}
