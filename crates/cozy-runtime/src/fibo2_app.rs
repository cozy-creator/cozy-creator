//! Real prompt-conditioned Bria Fibo 2.0 (`ModelFamily::Fibo2`, Dev & Edit Turbo) handler.
//!
//! Wires `cozy-runtime`'s `ModelFamily::Fibo2` execution (`generate`, `generate_turbo`, `image`
//! canvas box) to:
//! - Live `cozy-llama` IPC Qwen3-VL-4B 15-layer F32 extraction (`l_out-{4,6,8,10,12,15,17,19,
//!   21,23,26,28,30,32,34}`, `max_layer = 35`) with exact float32 per-layer unit-RMSNorm
//!   (`eps = 1e-6`) -> 6 BF16 bundles `[6, S, 7680]` via [`crate::llm_client`], or precomputed
//!   `.safetensors` override (refusing silent fallback!).
//! - Optional lazy `briaai/fibo-vlm` & `briaai/fibo-edit-vlm` structured-JSON prompt upsampling
//!   via `cozy-llama` `generate` mode + [`fibo_2::clean_upsampler_caption`].
//! - Multi-slot `model` (Edit Turbo) / `full` (Dev) selection for the `image` canvas box,
//!   `text_encoder`, lazy `upsampler`/`edit_upsampler`, and caller PEFT `loras` (`LoraSet`).
//! - [`fibo_2::Fibo2Pipeline`] (783-tensor `BriaFibo2Transformer2DModel`, 2-pass CFG, T2I
//!   text-image noise gate `t <= 0.9`, multi-ref editing, pure-Rust 20px `text_render` glyph
//!   strips) + shared `AutoencoderKLFlux2` (`Flux2Vae`) + PNG / lossless WebP output encoding.

use std::collections::BTreeMap;
use std::io::Write;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fibo_2::{
    BriaFibo2ImageProcessor, FIBO2_DEFAULT_NEGATIVE_PROMPT, FIBO2_DEV_DEFAULT_GUIDANCE,
    FIBO2_DEV_DEFAULT_STEPS, FIBO2_HIRES_TRIGGER_PIXELS, FIBO2_MAX_EDIT_PICTURES,
    FIBO2_MAX_MEGAPIXELS, FIBO2_MIN_MEGAPIXELS, FIBO2_MTMD_MEDIA_MARKER, FIBO2_PIXEL_STRIDE,
    FIBO2_T2I_NEGATIVE_PROMPT, FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL, FIBO2_TEXT_LAYER_DIM,
    FIBO2_TURBO_DEFAULT_GUIDANCE, FIBO2_TURBO_DEFAULT_STEPS, FIBO2_UPSAMPLER_IMAGE_SIZE,
    Fibo2DenoiseConditioning, Fibo2GenerateParams, Fibo2Pipeline, Fibo2TextBundles,
    draw_text_image, extract_text_render_strings, fibo2_hires_base_size, format_prompt_references,
    prepare_edit_prompt, prepare_t2i_prompt,
};
use serde_json::Value;
use strassen::adapter::QuantPolicy;
use crate::dispatch::ModelFamily;
#[cfg(feature = "cuda")]
use strassen::adapter::{LoraSet, parse_lora_key};
use strassen::{Error, Result};
use strassen_media::image::RgbImage;
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

use crate::edit_frame::{
    EditFrame, aspect_ratio_mismatches, prepare_edit_frame, resolve_effective_edit_frame,
};
use crate::face_identity_app::{
    FaceIdentityBindings, FaceIdentityMode, apply_image_face_identity_post_pass_rgba8_rgb_images,
};
use crate::llm_client::{
    SharedLlmClientCache, LlmClientConfig, LlmRgbImage, resolve_fibo2_bundles_cached,
    resolve_fibo2_upsampler_caption,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, ReferenceRole, encode_rgba_with_format,
    maybe_preserve_edit_rgba8_masked, parse_reference_role_field, record_edit_reference_index,
};
use crate::sdxl_app::deterministic_gaussian_f32;
use crate::server::{GeneratedImage, GenerationParams, send_progress_frame, send_stage_frame};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};
#[cfg(feature = "cuda")]
use crate::warm_cache::{
    ConstructionWarmCache, SharedFlux2VaeCache, SharedFlux2VaeEntry, SharedVaeKey, WarmRunner,
};

#[cfg(feature = "cuda")]
use fibo_2::{BriaFibo2Transformer2DModel, Fibo2Config, Flux2Vae};
#[cfg(feature = "cuda")]
use strassen::engine::{Engine, EngineConfig};
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Verbatim upstream `briaai/RMBG-3.0` matting instruction (`Bria-AI/RMBG-3.0/dev/remove_bg.py`).
///
/// RMBG-3.0 was fine-tuned exclusively on this exact instruction; altering it yields a color image
/// instead of a soft grayscale alpha matte.
pub const RMBG3_INSTRUCTION: &str = "Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.";

/// Verbatim upstream `briaai/RMBG-3.0` distilled step count (`RMBG3_STEPS = 4`).
pub const RMBG3_STEPS: usize = 4;

/// Verbatim upstream `briaai/RMBG-3.0` guidance scale (`RMBG3_GUIDANCE = 1.0`, no CFG).
pub const RMBG3_GUIDANCE: f32 = 1.0;

/// Build the exact JSON edit prompt required by `briaai/RMBG-3.0`.
pub fn rmbg3_prompt_json() -> String {
    serde_json::json!({ "edit_instruction": RMBG3_INSTRUCTION }).to_string()
}

/// Returns `true` when `construction_app` / `entrypoint` invokes `briaai/RMBG-3.0` soft alpha
/// matting on the shared Fibo 2.0 + FLUX.2 VAE stack.
pub fn is_rmbg3_request(construction_app: &str, entrypoint: &str) -> bool {
    construction_app.eq_ignore_ascii_case("rmbg_3:app")
        || entrypoint.eq_ignore_ascii_case("remove_background")
}

/// Output rendering mode for `briaai/RMBG-3.0` (`rmbg-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rmbg3OutputMode {
    /// Transparent RGBA cutout (`A = predicted 8-bit soft alpha matte`).
    #[default]
    RgbaCutout,
    /// Opaque RGB composited onto pure white `[255, 255, 255]` (`A = 255`).
    WhiteBackground,
    /// Grayscale 8-bit alpha matte (`[a, a, a, 255]`).
    AlphaMask,
}

impl Rmbg3OutputMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RgbaCutout => "rgba",
            Self::WhiteBackground => "white",
            Self::AlphaMask => "mask",
        }
    }

    pub fn parse(raw: Option<&str>) -> std::result::Result<Self, String> {
        match raw.map(str::trim) {
            None | Some("") | Some("rgba") | Some("cutout") | Some("transparent") => {
                Ok(Self::RgbaCutout)
            }
            Some("white") | Some("white_background") => Ok(Self::WhiteBackground),
            Some("mask") | Some("matte") | Some("alpha") => Ok(Self::AlphaMask),
            Some(other) => Err(format!(
                "unsupported rmbg-3 `output_mode` {other:?} (expected `rgba`, `white`, or `mask`)"
            )),
        }
    }
}

/// Apply `briaai/RMBG-3.0`'s generated matte (`matte_rgba` at `matte_w x matte_h`) back onto the
/// original input image (`orig_rgb`), matching upstream `Bria-AI/RMBG-3.0/dev/remove_bg.py`:
/// 1. Convert predicted matte to Rec.601 grayscale `"L"` (`(299*R + 587*G + 114*B + 500) / 1000`).
/// 2. Resize matte back to `(orig_rgb.width, orig_rgb.height)` with Lanczos-3.
/// 3. Emit uniform RGBA8 according to `mode` (`RgbaCutout`, `WhiteBackground`, or `AlphaMask`).
pub fn apply_rmbg3_matte_to_rgba8(
    orig_rgb: &RgbImage,
    matte_rgba: &[u8],
    matte_w: u32,
    matte_h: u32,
    mode: Rmbg3OutputMode,
) -> Result<Vec<u8>> {
    orig_rgb
        .validate()
        .map_err(|e| Error::Media(format!("rmbg-3 original image invalid: {e}")))?;
    let matte_pixels = (matte_w as usize)
        .checked_mul(matte_h as usize)
        .ok_or_else(|| Error::Media("rmbg-3 matte dimension overflow".into()))?;
    if matte_pixels == 0 || matte_rgba.len() != matte_pixels * 4 {
        return Err(Error::Media(format!(
            "rmbg-3 matte buffer length {} != expected {} for {matte_w}x{matte_h}x4",
            matte_rgba.len(),
            matte_pixels * 4
        )));
    }
    let mut luma = Vec::with_capacity(matte_pixels);
    for px in matte_rgba.as_chunks::<4>().0 {
        let y = (299u32 * u32::from(px[0]) + 587u32 * u32::from(px[1]) + 114u32 * u32::from(px[2])
            + 500)
            / 1000;
        luma.push(y.min(255) as u8);
    }
    let alpha = strassen_media::resize::resize_lanczos3_plane_u8(
        &luma,
        matte_w as usize,
        matte_h as usize,
        orig_rgb.width,
        orig_rgb.height,
        strassen_media::resize::RoundingMode::TiesToEven,
    )
    .map_err(|e| Error::Media(format!("rmbg-3 matte Lanczos-3 resize failed: {e}")))?;

    let mut out = Vec::with_capacity(orig_rgb.width * orig_rgb.height * 4);
    match mode {
        Rmbg3OutputMode::RgbaCutout => {
            for (px, a) in orig_rgb.data.as_chunks::<3>().0.iter().zip(alpha) {
                out.extend_from_slice(&[px[0], px[1], px[2], a]);
            }
        }
        Rmbg3OutputMode::WhiteBackground => {
            for (px, a) in orig_rgb.data.as_chunks::<3>().0.iter().zip(alpha) {
                let af = u16::from(a);
                let inv = 255 - af;
                let r = ((u16::from(px[0]) * af + 255 * inv + 127) / 255) as u8;
                let g = ((u16::from(px[1]) * af + 255 * inv + 127) / 255) as u8;
                let b = ((u16::from(px[2]) * af + 255 * inv + 127) / 255) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        Rmbg3OutputMode::AlphaMask => {
            for a in alpha {
                out.extend_from_slice(&[a, a, a, 255]);
            }
        }
    }
    Ok(out)
}

/// Fibo 2.0 request extensions parsed alongside [`GenerationParams`] for `generate`,
/// `generate_turbo`, the `image` canvas box, and `briaai/RMBG-3.0` (`rmbg-3`).
#[derive(Debug, Clone)]
pub struct Fibo2RequestExtras {
    /// Ordered edit reference images (up to 4, matching `packages/fibo-2`).
    pub images: Vec<ImageInputSource>,
    /// Optional ordered reference keys from a structured `Prompt[Image]` payload (for `<key>` ->
    /// `<image_N>` / `key.replace('.', " ")` rewriting).
    pub reference_keys: Vec<String>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present.
    pub has_edit_target: bool,
    /// Optional binary inpaint/edit mask (only valid with exactly 1 edit image).
    pub mask: Option<ImageInputSource>,
    /// Whether to run optional `fibo-vlm` / `fibo-edit-vlm` prompt-to-JSON upsampling when bound.
    pub prompt_upsampling: bool,
    /// Whether to render 20px `text_render` glyph strips for Qwen3-VL.
    pub render_text_images: bool,
    /// Whether this invocation targets the `image` canvas box (`model` = Turbo, `full` = Dev).
    pub is_canvas_box: bool,
    pub output_format: ImageFormat,
    pub hidden_states_path: Option<PathBuf>,
    pub negative_hidden_states_path: Option<PathBuf>,
    /// Optional target output area in binary megapixels (`1024²`, default `1.0`) used to preserve
    /// `images[0]`'s aspect ratio when editing without explicit `aspect_ratio`/`width`/`height`.
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    /// Universal post-generation face-identity preservation mode (`"off" | "refine" | "lock"`).
    pub face_identity: FaceIdentityMode,
    /// When `Some`, runs `briaai/RMBG-3.0` generative 4-step soft alpha matting and composites
    /// the Lanczos-resized matte back onto the original input image.
    pub rmbg3_mode: Option<Rmbg3OutputMode>,
}

impl Default for Fibo2RequestExtras {
    fn default() -> Self {
        Self {
            images: Vec::new(),
            reference_keys: Vec::new(),
            has_edit_target: false,
            mask: None,
            prompt_upsampling: false,
            render_text_images: true,
            is_canvas_box: false,
            output_format: ImageFormat::Webp,
            hidden_states_path: None,
            negative_hidden_states_path: None,
            megapixels: None,
            explicit_dimensions: true,
            edit_frame: None,
            face_identity: FaceIdentityMode::Off,
            rmbg3_mode: None,
        }
    }
}

/// Preserve `references[0]`'s aspect ratio at `megapixels` (default `1.0` MP, clamped to Fibo 2.0's
/// `0.25..=4.0` MP range) on Fibo 2.0's 16-pixel grid.
pub fn resolve_fibo2_edit_dimensions(
    ref0_w: u32,
    ref0_h: u32,
    megapixels: Option<f64>,
) -> (u32, u32) {
    let mp = megapixels
        .unwrap_or(1.0)
        .clamp(FIBO2_MIN_MEGAPIXELS, FIBO2_MAX_MEGAPIXELS);
    let area = (mp * 1_048_576.0).round() as u32;
    let aspect = f64::from(ref0_w.max(1)) / f64::from(ref0_h.max(1));
    BriaFibo2ImageProcessor::default().get_image_size(aspect, area)
}

impl Fibo2RequestExtras {
    /// Parse Fibo 2.0 extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        Self::from_payload_with_app(payload, "", entrypoint, inputs_map)
    }

    /// Parse Fibo 2.0 (or `rmbg_3:app` / `remove_background`) extensions from a `PrepareRequest` /
    /// `Invoke` payload.
    pub fn from_payload_with_app(
        payload: &Value,
        construction_app: &str,
        entrypoint: &str,
        inputs_map: &BTreeMap<String, PathBuf>,
    ) -> std::result::Result<Self, String> {
        if is_rmbg3_request(construction_app, entrypoint) {
            let obj = payload
                .as_object()
                .ok_or_else(|| "rmbg-3 request payload must be a JSON object".to_owned())?;
            let img_val = obj
                .get("image")
                .or_else(|| obj.get("picture"))
                .or_else(|| obj.get("input"))
                .filter(|v| !v.is_null())
                .ok_or_else(|| {
                    "rmbg-3 requires an input image (`image`, `picture`, or `input`)".to_owned()
                })?;
            let image = ImageInputSource::from_json(img_val, inputs_map, "image")?;
            let rmbg_mode_val = obj
                .get("output_mode")
                .filter(|v| !v.is_null())
                .or_else(|| obj.get("mode").filter(|v| !v.is_null()));
            let rmbg_mode_raw = match rmbg_mode_val {
                None => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => {
                    return Err(
                        "rmbg-3 `output_mode` must be a string (`rgba`, `white`, or `mask`)"
                            .to_owned(),
                    );
                }
            };
            let rmbg_mode = Rmbg3OutputMode::parse(rmbg_mode_raw)?;
            let output_format = match obj.get("output_format").filter(|v| !v.is_null()) {
                None => ImageFormat::Webp,
                Some(Value::String(s)) => ImageFormat::parse(s)?,
                Some(_) => {
                    return Err(
                        "rmbg-3 `output_format` must be a string (`webp` or `png`)".to_owned(),
                    );
                }
            };
            let hidden_states_path = obj
                .get("hidden_states_path")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            return Ok(Self {
                images: vec![image],
                reference_keys: Vec::new(),
                has_edit_target: false,
                mask: None,
                prompt_upsampling: false,
                render_text_images: false,
                is_canvas_box: false,
                output_format,
                hidden_states_path,
                negative_hidden_states_path: None,
                megapixels: Some(1.0),
                explicit_dimensions: false,
                edit_frame: None,
                face_identity: FaceIdentityMode::Off,
                rmbg3_mode: Some(rmbg_mode),
            });
        }

        let ep_lower = entrypoint.to_ascii_lowercase();
        let is_canvas_box = ep_lower == "image";
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                is_canvas_box,
                explicit_dimensions: false,
                ..Self::default()
            });
        };

        let mut images = Vec::new();
        let mut reference_keys = Vec::new();
        let mut has_edit_target = false;

        // 1. Structured `Prompt[Image]` object on `prompt` or `instructions`:
        //    promotes `<edit:name>` (`role == "edit"`) to index `0` BEFORE mention rewriting and
        //    before truncating to `FIBO2_MAX_EDIT_PICTURES` (4).
        let mut extracted = crate::media_io::extract_prompt_and_references(obj, inputs_map)?;
        if !extracted.image_references.is_empty() {
            has_edit_target = extracted.promote_edit_to_front();
            for (key, src) in extracted.image_references {
                reference_keys.push(key);
                images.push(src);
            }
        }

        // 2. Explicit `images` / `references` / `pictures` / single `image` arrays/fields.
        if images.is_empty() {
            if let Some(arr_val) = obj
                .get("images")
                .or_else(|| obj.get("references"))
                .or_else(|| obj.get("pictures"))
                .filter(|v| !v.is_null())
            {
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| "`images` must be a JSON array".to_owned())?;
                let mut edit_idx: Option<usize> = None;
                for (i, item) in arr.iter().enumerate() {
                    let role = parse_reference_role_field(item)?;
                    let idx = images.len();
                    record_edit_reference_index(&mut edit_idx, idx, role)?;
                    let key = item
                        .as_object()
                        .and_then(|m| {
                            m.get("key")
                                .or_else(|| m.get("name"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("")
                        .to_owned();
                    images.push(ImageInputSource::from_json(
                        item,
                        inputs_map,
                        &format!("images[{i}]"),
                    )?);
                    reference_keys.push(key);
                }
                if let Some(idx) = edit_idx {
                    if idx > 0 {
                        let img = images.remove(idx);
                        let key = reference_keys.remove(idx);
                        images.insert(0, img);
                        reference_keys.insert(0, key);
                    }
                    has_edit_target = true;
                }
            } else if let Some(single) = obj.get("image").filter(|v| !v.is_null()) {
                let role = parse_reference_role_field(single)?;
                has_edit_target = role == ReferenceRole::Edit;
                images.push(ImageInputSource::from_json(single, inputs_map, "image")?);
            }
        }

        // Truncate excess pictures beyond `FIBO2_MAX_EDIT_PICTURES` (4) matching `packages/fibo-2`.
        if images.len() > FIBO2_MAX_EDIT_PICTURES {
            tracing::warn!(
                "Fibo 2.0 edits at most {FIBO2_MAX_EDIT_PICTURES} pictures (got {}); keeping first {FIBO2_MAX_EDIT_PICTURES}",
                images.len()
            );
            images.truncate(FIBO2_MAX_EDIT_PICTURES);
            if reference_keys.len() > FIBO2_MAX_EDIT_PICTURES {
                reference_keys.truncate(FIBO2_MAX_EDIT_PICTURES);
            }
        }

        let mask = obj
            .get("mask")
            .or_else(|| obj.get("mask_image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, inputs_map, "mask"))
            .transpose()?;
        if mask.is_some() && images.len() != 1 {
            return Err("Fibo 2.0 `mask` requires exactly one edit image".into());
        }

        let prompt_upsampling = obj
            .get("prompt_upsampling")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let render_text_images = obj
            .get("render_text_images")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };
        let hidden_states_path = obj
            .get("hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let negative_hidden_states_path = obj
            .get("negative_hidden_states_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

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
        let edit_frame = EditFrame::parse_field(obj)?;
        let face_identity = FaceIdentityMode::parse_field(obj)?;

        Ok(Self {
            images,
            reference_keys,
            has_edit_target,
            mask,
            prompt_upsampling,
            render_text_images,
            is_canvas_box,
            output_format,
            hidden_states_path,
            negative_hidden_states_path,
            megapixels,
            explicit_dimensions,
            edit_frame,
            face_identity,
            rmbg3_mode: None,
        })
    }

    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        for img in &mut self.images {
            img.resolve_inputs(inputs_map);
        }
        if let Some(ref mut m) = self.mask {
            m.resolve_inputs(inputs_map);
        }
    }

    pub fn default_steps(variant: &str, turbo: bool) -> usize {
        if turbo || variant.contains("turbo") {
            FIBO2_TURBO_DEFAULT_STEPS
        } else {
            FIBO2_DEV_DEFAULT_STEPS
        }
    }

    pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
        if turbo || variant.contains("turbo") {
            FIBO2_TURBO_DEFAULT_GUIDANCE
        } else {
            FIBO2_DEV_DEFAULT_GUIDANCE
        }
    }
}

/// Optional lazy VLM upsampler slot binding `(snapshot, store, component)`.
pub(crate) type UpsamplerSlotBinding = (PathBuf, Option<PathBuf>, String);

/// Bound TensorFS PEFT LoRA slot resolved from `Load.models` for a Fibo 2.0 invocation.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub(crate) struct Fibo2LoraSlot {
    pub(crate) slot_name: String,
    pub(crate) checkpoint: Arc<Checkpoint>,
    pub(crate) sha256: String,
}

/// Extract active caller PEFT LoRA checkpoints targeting Fibo 2.0's `"transformer"` component.
#[cfg(feature = "cuda")]
pub(crate) fn extract_fibo2_lora_slots<'a>(
    active_dit_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<Fibo2LoraSlot> {
    let primary_sha = &active_dit_checkpoint.id().sha256;
    let mut out = Vec::new();
    for (slot_name, ck) in slots {
        if Arc::ptr_eq(ck, active_dit_checkpoint)
            || &ck.id().sha256 == primary_sha
            || crate::server::is_optional_companion_slot(slot_name)
        {
            continue;
        }
        let Some(tf) = ck.header().component("transformer") else {
            continue;
        };
        if !tf.tensors.iter().any(|t| parse_lora_key(&t.key).is_some()) {
            continue;
        }
        out.push(Fibo2LoraSlot {
            slot_name: slot_name.to_owned(),
            checkpoint: Arc::clone(ck),
            sha256: ck.id().sha256.clone(),
        });
    }
    out.sort_by(|a, b| {
        a.slot_name
            .cmp(&b.slot_name)
            .then_with(|| a.sha256.cmp(&b.sha256))
    });
    out
}

/// Load bound TensorFS PEFT Fibo 2.0 LoRA slots into a runtime [`LoraSet`].
#[cfg(feature = "cuda")]
pub(crate) fn load_fibo2_lora_set(loras: &[Fibo2LoraSlot]) -> Result<Option<Arc<LoraSet>>> {
    if loras.is_empty() {
        return Ok(None);
    }
    let mut set = LoraSet::empty();
    for slot in loras {
        let mut adapter =
            flux_2::load_flux2_turbo_lora_from_checkpoint(&slot.checkpoint, 1.0).map_err(|e| {
                Error::Weights(format!(
                    "failed to load Fibo 2.0 LoRA slot {:?} ({}): {e}",
                    slot.slot_name, slot.sha256
                ))
            })?;
        adapter.name = format!("{}:{}", slot.slot_name, slot.sha256);
        set.push(adapter);
    }
    Ok(Some(Arc::new(set)))
}

fn to_llm_rgb(img: &RgbImage) -> Result<LlmRgbImage> {
    LlmRgbImage::new(img.width as u32, img.height as u32, img.data.clone())
}

fn upsampler_llm_config(
    base: &LlmClientConfig,
    binding: &UpsamplerSlotBinding,
    tag: &str,
) -> LlmClientConfig {
    let mut cfg = base.clone();
    cfg.model_snapshot = Some(binding.0.clone());
    cfg.model_store = binding.1.clone();
    cfg.model_component = Some(binding.2.clone());
    // Clear any inherited text-encoder `weights_fingerprint` and `estimated_weight_bytes` so
    // switching between the text encoder and an upsampler VLM never falsely treats them as
    // sharing weights or mis-sizes pre-LLM VRAM relief.
    cfg.weights_fingerprint = None;
    cfg.estimated_weight_bytes = None;
    cfg.construction = format!("fibo2-{tag}");
    cfg
}

/// Resolve the prompt caption Fibo 2.0 encodes (exact port of `packages/fibo-2/fibo_2/__init__.py::_caption`),
/// invoking optional bound `upsampler` / `edit_upsampler` VLMs via `cozy-llama` `generate` mode.
///
/// Returns `(caption, rewritten_prompt)` where `rewritten_prompt` is `Some(caption)` strictly when
/// the VLM prompt upsampler expanded the user's raw prompt into structured Fibo JSON.
#[allow(clippy::too_many_arguments)]
fn resolve_caption(
    raw_prompt: &str,
    edit_images: &[RgbImage],
    extras: &Fibo2RequestExtras,
    seed: u64,
    llm_cfg: &LlmClientConfig,
    upsampler_binding: Option<&UpsamplerSlotBinding>,
    edit_upsampler_binding: Option<&UpsamplerSlotBinding>,
    llm_cache: Option<&SharedLlmClientCache>,
) -> Result<(String, Option<String>)> {
    let (rewritten, _, warning) = format_prompt_references(raw_prompt, &extras.reference_keys);
    if let Some(w) = warning {
        tracing::warn!("{w}");
    }

    // Already a JSON object? Validate edit_instruction when editing.
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&rewritten) {
        if !edit_images.is_empty() && !map.contains_key("edit_instruction") {
            return Err(Error::Config(
                r#"an edit's JSON prompt needs an "edit_instruction": add one saying what to change, or send plain text"#
                    .into(),
            ));
        }
        return Ok((rewritten, None));
    }

    if !extras.prompt_upsampling || edit_images.len() > 1 {
        return Ok((rewritten, None));
    }

    if edit_images.is_empty() {
        let Some(binding) = upsampler_binding else {
            return Ok((rewritten, None));
        };
        let cfg = upsampler_llm_config(llm_cfg, binding, "upsampler");
        match resolve_fibo2_upsampler_caption(&cfg, llm_cache, &rewritten, None, seed) {
            Ok(cleaned) => {
                let expanded = (!cleaned.trim().is_empty()).then(|| cleaned.clone());
                Ok((cleaned, expanded))
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(err) => {
                tracing::warn!("fibo-2 prompt upsampler failed ({err}); sending prompt as typed");
                Ok((rewritten, None))
            }
        }
    } else {
        let Some(binding) = edit_upsampler_binding else {
            return Ok((rewritten, None));
        };
        let thumb =
            BriaFibo2ImageProcessor::thumbnail_max_side(&edit_images[0], FIBO2_UPSAMPLER_IMAGE_SIZE)?;
        let llm_img = to_llm_rgb(&thumb)?;
        let cfg = upsampler_llm_config(llm_cfg, binding, "edit-upsampler");
        match resolve_fibo2_upsampler_caption(
            &cfg,
            llm_cache,
            &rewritten,
            Some(llm_img),
            seed,
        ) {
            Ok(cleaned) => {
                let expanded = (!cleaned.trim().is_empty()).then(|| cleaned.clone());
                Ok((cleaned, expanded))
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(err) => {
                tracing::warn!(
                    "fibo-2 edit prompt upsampler failed ({err}); sending prompt as typed"
                );
                Ok((rewritten, None))
            }
        }
    }
}

/// Shared Fibo 2.0 execution helper for both live CUDA GPU pipelines and CPU unit tests.
///
/// Returns `(images, rewritten_prompt, cancelled, peak_vram_bytes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_fibo2_with_pipeline<W: Write + Send>(
    request_id: &str,
    pipeline: &mut Fibo2Pipeline,
    params: &GenerationParams,
    extras: &Fibo2RequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    face_identity_engine: Option<Arc<strassen::engine::Engine>>,
    llm_cfg: &LlmClientConfig,
    upsampler_binding: Option<&UpsamplerSlotBinding>,
    edit_upsampler_binding: Option<&UpsamplerSlotBinding>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let t_start = Instant::now();
    let layer_dim = pipeline.transformer().config.cap_feat_dim / 3;
    if layer_dim == 0 || !pipeline.transformer().config.cap_feat_dim.is_multiple_of(3) {
        return Err(Error::Config(format!(
            "Fibo 2.0 cap_feat_dim ({}) must be a positive multiple of 3",
            pipeline.transformer().config.cap_feat_dim
        )));
    }

    // 1. Decode input edit images & optional binary mask.
    let mut edit_images = Vec::with_capacity(extras.images.len());
    for src in &extras.images {
        let (w, h, rgb) = src.decode_rgb()?;
        edit_images.push(
            RgbImage::new(w as usize, h as usize, rgb)
                .map_err(|e| Error::Media(format!("edit image: {e}")))?,
        );
    }
    let rmbg3_orig = extras
        .rmbg3_mode
        .and_then(|_| edit_images.first().cloned());
    if extras.rmbg3_mode.is_some() && rmbg3_orig.is_none() {
        return Err(Error::Config(
            "rmbg-3 requires an input image for soft alpha matting".into(),
        ));
    }
    let (effective_w, effective_h) = if !edit_images.is_empty() && !extras.explicit_dimensions {
        let (fw, fh) = extras.edit_frame.map_or(
            (edit_images[0].width as u32, edit_images[0].height as u32),
            |f| f.framed_dimensions(edit_images[0].width as u32, edit_images[0].height as u32),
        );
        resolve_fibo2_edit_dimensions(fw, fh, extras.megapixels)
    } else {
        (params.width, params.height)
    };
    let mut outpaint_mask: Option<Vec<u8>> = None;
    if (extras.has_edit_target || extras.edit_frame.is_some())
        && let Some(edit0) = edit_images.first_mut()
    {
        let rw = edit0.width as u32;
        let rh = edit0.height as u32;
        let effective_frame =
            resolve_effective_edit_frame(extras.edit_frame, rw, rh, effective_w, effective_h);
        if !effective_frame.is_identity()
            || aspect_ratio_mismatches(rw, rh, effective_w, effective_h)
        {
            let prepared = prepare_edit_frame(
                &edit0.data,
                rw,
                rh,
                &effective_frame,
                effective_w,
                effective_h,
            )
            .map_err(Error::Config)?;
            outpaint_mask = prepared.mask_gray;
            *edit0 = RgbImage::new(
                prepared.width as usize,
                prepared.height as usize,
                prepared.rgb,
            )
            .map_err(|e| Error::Media(format!("edit image: {e}")))?;
        }
    }
    let raw_edit_source = if extras.has_edit_target {
        edit_images
            .first()
            .map(|img| {
                qwen_image_2::SourceImage::from_rgb8(img.width, img.height, img.data.clone())
            })
            .transpose()
            .map_err(|e| Error::Config(e.to_string()))?
    } else {
        None
    };
    let mask_image = match extras.mask {
        Some(ref m) => {
            let (w, h, rgb) = m.decode_rgb()?;
            Some(
                RgbImage::new(w as usize, h as usize, rgb)
                    .map_err(|e| Error::Media(format!("mask image: {e}")))?,
            )
        }
        None => None,
    };

    // 2. Resolve optional VLM caption upsampling (per first seed).
    let will_upsample = extras.prompt_upsampling
        && edit_images.len() <= 1
        && ((edit_images.is_empty() && upsampler_binding.is_some())
            || (!edit_images.is_empty() && edit_upsampler_binding.is_some()));
    if will_upsample {
        let _ = send_stage_frame(writer, request_id, "upsampling prompt");
    }
    let (caption, rewritten_prompt) = resolve_caption(
        &params.prompt,
        &edit_images,
        extras,
        params.seed,
        llm_cfg,
        upsampler_binding,
        edit_upsampler_binding,
        llm_cache,
    )?;

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), rewritten_prompt, true, 0));
    }

    // 3. Preprocess edit images into VAE crops + 768px Qwen3-VL copies. When routing >1.25 MiP
    //    targets through two-stage hires, keep edit reference crops at Pass-1 1 MP so Pass-2
    //    context latents stay <= ~20.5K tokens.
    let use_hires = u64::from(effective_w) * u64::from(effective_h) > FIBO2_HIRES_TRIGGER_PIXELS;
    let (pass1_w, pass1_h) = if use_hires {
        fibo2_hires_base_size(effective_w, effective_h)
    } else {
        (effective_w, effective_h)
    };
    let processor = BriaFibo2ImageProcessor::default();
    let (vae_crops, te_edit_images) = processor.preprocess(
        &edit_images,
        Some(pass1_w),
        Some(pass1_h),
        mask_image.as_ref(),
    )?;

    // 4. Render 20px `text_render` glyph strips when enabled.
    let text_render_strips: Vec<RgbImage> = if extras.render_text_images {
        extract_text_render_strings(&caption)
            .iter()
            .map(|s| draw_text_image(s))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let has_text_images = !text_render_strips.is_empty();

    // 5. Encode prompt (with edit + text images), optional T2I base prompt (without text images),
    //    and optional negative prompt (when guidance > 1.0) through `cozy-llama`.
    let (formatted_prompt, mut prompt_llm_images) = if !te_edit_images.is_empty() {
        let p = prepare_edit_prompt(
            &caption,
            te_edit_images.len(),
            has_text_images,
            FIBO2_MTMD_MEDIA_MARKER,
        );
        let imgs = te_edit_images
            .iter()
            .map(to_llm_rgb)
            .collect::<Result<Vec<_>>>()?;
        (p, imgs)
    } else {
        let p = prepare_t2i_prompt(
            &caption,
            has_text_images.then_some(FIBO2_MTMD_MEDIA_MARKER),
        );
        (p, Vec::new())
    };
    for strip in &text_render_strips {
        prompt_llm_images.push(to_llm_rgb(strip)?);
    }

    let prompt_bundles: Fibo2TextBundles =
        crate::llm_client::resolve_fibo2_bundles_cached_with_stage(
            llm_cfg,
            llm_cache,
            extras.hidden_states_path.as_deref(),
            &formatted_prompt,
            prompt_llm_images,
            layer_dim,
            |stage| {
                let _ = send_stage_frame(writer, request_id, stage);
            },
        )?;

    let base_bundles = if has_text_images && te_edit_images.is_empty() {
        let base_prompt = prepare_t2i_prompt(&caption, Some(""));
        Some(resolve_fibo2_bundles_cached(
            llm_cfg,
            llm_cache,
            None,
            &base_prompt,
            Vec::new(),
            layer_dim,
        )?)
    } else {
        None
    };

    let do_cfg = params.guidance_scale > 1.0;
    let negative_bundles = if do_cfg {
        let neg_raw = if !params.negative_prompt.is_empty() {
            params.negative_prompt.as_str()
        } else if te_edit_images.is_empty() {
            FIBO2_T2I_NEGATIVE_PROMPT
        } else {
            FIBO2_DEFAULT_NEGATIVE_PROMPT
        };
        let neg_fmt = prepare_t2i_prompt(neg_raw, None);
        Some(resolve_fibo2_bundles_cached(
            llm_cfg,
            llm_cache,
            extras.negative_hidden_states_path.as_deref(),
            &neg_fmt,
            Vec::new(),
            layer_dim,
        )?)
    } else {
        None
    };

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), rewritten_prompt, true, 0));
    }

    // 6. Encode edit reference crops through shared `Flux2Vae`.
    let context_latents = if vae_crops.is_empty() {
        Vec::new()
    } else {
        let _ = send_stage_frame(writer, request_id, "encoding reference images");
        pipeline.encode_reference_crops(&vae_crops)?
    };

    if cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), rewritten_prompt, true, 0));
    }

    let cond = Fibo2DenoiseConditioning {
        prompt: prompt_bundles,
        base: base_bundles,
        negative: negative_bundles,
        context_latents,
    };

    let pass1_rows = (pass1_h / FIBO2_PIXEL_STRIDE) as usize;
    let pass1_cols = (pass1_w / FIBO2_PIXEL_STRIDE) as usize;
    let patch_c = pipeline.transformer().config.patch_channels();
    let num_images = params.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);

    for img_idx in 0..num_images {
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let init_noise = deterministic_gaussian_f32(img_seed, pass1_rows * pass1_cols * patch_c);
        let gen_params = Fibo2GenerateParams {
            width: effective_w,
            height: effective_h,
            steps: params.steps,
            guidance_scale: params.guidance_scale,
            seed: img_seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        };
        let mut last_step = Instant::now();
        let out = if use_hires {
            pipeline.generate_hires_png(
                &gen_params,
                params.turbo,
                Some((pass1_w, pass1_h)),
                &cond,
                init_noise,
                |stage, step, total| {
                    if total == 0 {
                        let _ = send_stage_frame(writer, request_id, stage);
                        last_step = Instant::now();
                    } else if step == 0 {
                        let _ = send_progress_frame(
                            writer,
                            request_id,
                            stage,
                            0,
                            total as u64,
                            0.0,
                            0,
                        );
                        last_step = Instant::now();
                    } else {
                        let step_ms = last_step.elapsed().as_secs_f64() * 1000.0;
                        last_step = Instant::now();
                        let _ = send_progress_frame(
                            writer,
                            request_id,
                            stage,
                            step as u64,
                            total as u64,
                            step_ms,
                            1,
                        );
                    }
                },
                || cancel_flag.load(Ordering::Relaxed),
            )?
        } else {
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
            pipeline.generate_png(
                &gen_params,
                &cond,
                init_noise,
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
            )?
        };
        if out.cancelled {
            return Ok((images, rewritten_prompt, true, 0));
        }

        let out_w = out.image.width;
        let out_h = out.image.height;
        if let (Some(rmbg_mode), Some(orig)) = (extras.rmbg3_mode, rmbg3_orig.as_ref()) {
            let final_rgba =
                apply_rmbg3_matte_to_rgba8(orig, &out.image.rgba8, out_w, out_h, rmbg_mode)?;
            let orig_w = orig.width as u32;
            let orig_h = orig.height as u32;
            let encoded =
                encode_rgba_with_format(&final_rgba, orig_w, orig_h, extras.output_format)?;
            images.push(GeneratedImage {
                png_bytes: encoded,
                width: orig_w,
                height: orig_h,
                seed: img_seed,
            });
            continue;
        }
        let apply_face_pass = extras.face_identity.is_enabled() && !edit_images.is_empty();
        let encoded = if raw_edit_source.is_some() || apply_face_pass {
            let mut rgba = if raw_edit_source.is_some() {
                maybe_preserve_edit_rgba8_masked(
                    raw_edit_source.as_ref(),
                    outpaint_mask.as_deref(),
                    out.image.rgba8,
                    out_w,
                    out_h,
                    "fibo-2",
                )?
            } else {
                out.image.rgba8
            };
            if apply_face_pass {
                rgba = apply_image_face_identity_post_pass_rgba8_rgb_images(
                    extras.face_identity,
                    rgba,
                    out_w,
                    out_h,
                    &edit_images,
                    face_identity_bindings,
                    face_identity_engine.clone(),
                    "fibo-2",
                )?;
            }
            encode_rgba_with_format(&rgba, out_w, out_h, extras.output_format)?
        } else {
            match extras.output_format {
                ImageFormat::Png => out.png_bytes,
                other => encode_rgba_with_format(&out.image.rgba8, out_w, out_h, other)?,
            }
        };
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    tracing::info!(
        request_id,
        width = effective_w,
        height = effective_h,
        hires = use_hires,
        steps = params.steps,
        guidance = params.guidance_scale,
        refs = edit_images.len(),
        elapsed_ms = t_start.elapsed().as_millis() as u64,
        "fibo-2 generation complete"
    );

    let peak_vram_bytes = 0u64;
    let _ = FIBO2_TEXT_LAYER_DIM;
    Ok((images, rewritten_prompt, false, peak_vram_bytes))
}

/// Build the deterministic runtime adapter fingerprint list for hot-swapping `Arc<LoraSet>` on a
/// warm [`WarmFibo2Runner`] without invalidating base DiT weights.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn fibo2_adapter_keys(lora_digests: &[(String, String)]) -> Vec<WarmAdapterKey> {
    lora_digests
        .iter()
        .map(|(name, sha)| WarmAdapterKey::new(name.clone(), sha.clone(), "lora", 1.0))
        .collect()
}

/// Build the base-only [`WarmRunnerKey`] for Bria Fibo 2.0 (`Fibo2Pipeline` + shared `Flux2Vae`
/// + active DiT checkpoint, distinguishing Dev `full` vs Edit Turbo `model`).
///
/// Owner decision (2026-12-10, #4296): caller PEFT LoRA slots are decoupled from `WarmRunnerKey`
/// so swapping/toggling LoRAs reuses the resident base `Fibo2Pipeline` and swaps ONLY `Arc<LoraSet>`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_fibo2_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_weights_fp: &str,
    _lora_digests: &[(String, String)],
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Fibo2,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_weights_fp,
        quant_policy,
    )
}

/// Release cached `StepGraph` + persistent non-VMM `DeviceBuf` staging states (`warm_states`),
/// detach the strong shared `Flux2Vae` reference, release ephemeral GPU scratch buffers, and
/// demote resident VMM weight pages to host RAM for a warm Fibo-2 runner (used by Tier-2/3 idle
/// sibling eviction and `Map(Level::Ram)`).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn release_fibo2_gpu_ephemera(
    pipeline: &mut Fibo2Pipeline,
    engine: &strassen::engine::Engine,
) -> usize {
    pipeline.clear_graph_cache();
    pipeline.detach_shared_vae();
    engine.release_ephemeral_buffers();
    engine.reclaim_own_vmm_weights()
}

/// Resident GPU runner for `ModelFamily::Fibo2` cached across warm invokes on `LoadedConstruction`.
///
/// Field declaration order is safety-critical: `pipeline` (which owns the cached `StepGraph`,
/// persistent FP32 latents/staging buffers, and `StepCtx`) drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub(crate) struct WarmFibo2Runner {
    pipeline: Fibo2Pipeline,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(feature = "cuda")]
impl WarmFibo2Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        let _ = release_fibo2_gpu_ephemera(&mut self.pipeline, &self.engine);
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(vae_engine) = self.pipeline.vae_engine() {
            out.push(Arc::clone(vae_engine));
        }
        out
    }
}

/// Live CUDA GPU execution for `ModelFamily::Fibo2` backed by unified [`ConstructionWarmCache`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_fibo2_real_gpu_pipeline<W: Write + Send>(
    request_id: &str,
    dit_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[Fibo2LoraSlot],
    warm_cache: &ConstructionWarmCache,
    shared_flux2_vae: &SharedFlux2VaeCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &Fibo2RequestExtras,
    face_identity_bindings: &FaceIdentityBindings,
    llm_cfg: &LlmClientConfig,
    upsampler_binding: Option<&UpsamplerSlotBinding>,
    edit_upsampler_binding: Option<&UpsamplerSlotBinding>,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let vae_source = vae_checkpoint
        .or_else(|| {
            dit_checkpoint
                .header()
                .component("vae")
                .is_some()
                .then(|| Arc::clone(&dit_checkpoint))
        })
        .ok_or_else(|| {
            Error::Config(
                "Fibo 2.0 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                    .into(),
            )
        })?;

    let quant_policy = QuantPolicy::auto();
    let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(device, &vae_source);
    let vae_warm_tag = vae_key.warm_key_tag();
    let lora_digests: Vec<(String, String)> = lora_slots
        .iter()
        .map(|s| (s.slot_name.clone(), s.sha256.clone()))
        .collect();
    let requested_adapters = fibo2_adapter_keys(&lora_digests);
    let warm_key = build_fibo2_warm_key(
        device,
        vram_budget_bytes,
        &dit_checkpoint.id().sha256,
        &vae_warm_tag,
        &lora_digests,
        quant_policy.clone(),
    );

    let get_or_load_shared_vae = || -> Result<SharedFlux2VaeEntry> {
        let (shared_vae, vae_hit) = shared_flux2_vae.get_or_try_insert_with(
            vae_key.clone(),
            || -> Result<SharedFlux2VaeEntry> {
                let vae_engine = Engine::cuda(
                    EngineConfig::new()
                        .with_device(device)
                        .with_sidecar_path(sidecar_path),
                )?;
                let vae =
                    Flux2Vae::from_checkpoint(Arc::clone(&vae_engine), Arc::clone(&vae_source))?;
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
                "Fibo 2.0 reused shared Flux2Vae by weight+config fingerprint (0s reload)"
            );
        }
        Ok(shared_vae)
    };

    let (cached, evicted_device) = warm_cache.take_matching_or_evict(&warm_key);
    if let Some(ev_dev) = evicted_device {
        let _ = strassen::internal::alloc::reclaim_idle(ev_dev, true);
    }
    let mut warm = match cached {
        Some(WarmRunner::Fibo2(mut runner)) => {
            if !runner.pipeline.has_vae() {
                let shared_vae = get_or_load_shared_vae()?;
                runner
                    .pipeline
                    .set_shared_vae(shared_vae.vae, shared_vae.engine);
            }
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set = load_fibo2_lora_set(lora_slots)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters.clone();
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "Fibo 2.0 hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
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

            let dit_comp = dit_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Fibo2Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&dit_checkpoint),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = BriaFibo2Transformer2DModel::load(&dit_cfg, &dit_loader)?;

            let shared_vae = get_or_load_shared_vae()?;

            let mut pipeline = Fibo2Pipeline::new(Arc::clone(&engine), transformer)
                .with_shared_vae(shared_vae.vae, shared_vae.engine);
            if let Some(lora_set) = load_fibo2_lora_set(lora_slots)? {
                pipeline = pipeline.with_loras(lora_set);
            }
            WarmFibo2Runner {
                pipeline,
                active_adapters: requested_adapters.clone(),
                engine,
            }
        }
    };

    // Register the active engine while held out of `warm_cache` so `ensure_vram_for_llm_load` and
    // `LlmClientCheckout::drop` account for its live VRAM across `cozy-llama` calls.
    let _incoming_engine_guard =
        llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&warm.engine)));

    let res = execute_fibo2_with_pipeline(
        request_id,
        &mut warm.pipeline,
        params,
        extras,
        face_identity_bindings,
        Some(Arc::clone(&warm.engine)),
        llm_cfg,
        upsampler_binding,
        edit_upsampler_binding,
        llm_cache,
        cancel_flag,
        writer,
    );
    let peak_vram_bytes = warm.engine.mem_info().map_or(0, |(used, _)| used);
    if res.is_ok() {
        warm_cache.insert(warm_key, WarmRunner::Fibo2(Box::new(warm)));
    }
    res.map(|(images, rewritten_prompt, cancelled, _)| {
        (images, rewritten_prompt, cancelled, peak_vram_bytes)
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::Path;

    use executor_api::{Command, RESULT_DOCUMENT, read_frame, write_frame};
    use fibo_2::{
        BriaFibo2Transformer2DModel, FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES, Fibo2Config,
        Fibo2Variant, Flux2Vae,
    };
    use platform::ipc::LocalListener;
    use sdxl::vae::{VaeConfig, VaeDecoder, VaeEncoder};
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::scheduler::bf16_bits_to_f32;
    use strassen::weights::WeightLoader;

    use super::*;
    use crate::llm_client::{
        ExtractedHiddenStatesF32, LlmHiddenStateQuery, assemble_fibo2_bundles_from_15_layers_f32,
    };

    fn encode_f32_safetensors(seq_len: usize, hidden_dim: usize, vals: &[f32]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let hdr = json!({
            "__metadata__": {"captured_layers": "l_out-4,l_out-34"},
            "hidden_states": {
                "dtype": "F32",
                "shape": [seq_len, hidden_dim],
                "data_offsets": [0, raw.len()],
            }
        });
        let mut hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + raw.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&raw);
        out
    }

    fn spawn_mock_fibo2_cozy_llama(
        listener: LocalListener,
        layer_dim: usize,
        seq_len: usize,
        vlm_caption_json: String,
        released: Arc<std::sync::Mutex<Vec<String>>>,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let own = platform::process::Birth::own()
                .and_then(|b| platform::process::Exact::open(&b))
                .expect("open own process handle")
                .expect("own process handle");
            let Ok(Some(mut stream)) = listener.accept_unless(&own) else {
                return;
            };
            let mut prepared: BTreeMap<String, String> = BTreeMap::new();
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
                        // Fire-and-forget: real `cozy-llama` returns `Ok(None)` with no reply frame.
                        released
                            .lock()
                            .unwrap()
                            .extend(rel.constructions);
                    }
                    Command::Map(map) => {
                        if map.level == executor_api::Level::Ram {
                            released.lock().unwrap().push(map.construction);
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
                        prepared.insert(req.request_id.clone(), mode);
                        let _ = write_frame(
                            &mut stream,
                            &json!({"reply": "prepare_request", "ok": true, "request_id": req.request_id}),
                        );
                    }
                    Command::Invoke(inv) => {
                        let mode = prepared
                            .remove(&inv.request_id)
                            .unwrap_or_else(|| inv.entrypoint.clone());
                        if mode == "generate" {
                            let doc = json!({
                                "text": vlm_caption_json,
                                "finish_reason": "stop",
                            });
                            std::fs::write(
                                inv.spool.join(RESULT_DOCUMENT),
                                serde_json::to_vec(&doc).unwrap(),
                            )
                            .unwrap();
                        } else {
                            let dim = FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len() * layer_dim;
                            let vals: Vec<f32> = (0..(seq_len * dim))
                                .map(|i| ((i as f32) * 0.11).sin() * 2.0 + 0.5)
                                .collect();
                            let st = encode_f32_safetensors(seq_len, dim, &vals);
                            let fname = "tensor-hidden_states.safetensors";
                            std::fs::write(inv.spool.join(fname), &st).unwrap();
                            let doc = json!({
                                "artifact": {"filename": fname},
                                "captured_layers": FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES
                                    .iter()
                                    .map(|l| format!("l_out-{l}"))
                                    .collect::<Vec<_>>(),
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
        })
    }

    #[test]
    fn fibo2_15_layer_f32_rmsnorm_bundle_assembly_and_query_schema() {
        let q = LlmHiddenStateQuery::fibo2("hello", Vec::new(), Some(15 * 2560));
        let p = q.to_prepare_payload();
        assert_eq!(p["dtype"], "f32");
        assert_eq!(p["max_layer"], 35);
        assert_eq!(p["layers"].as_array().unwrap().len(), 15);
        assert_eq!(p["layers"][0], 4);
        assert_eq!(p["layers"][14], 34);
        assert!(p["prompt"].as_str().unwrap().starts_with("<|im_start|>user\n"));

        // Verify per-layer F32 unit-RMSNorm and 6-bundle mapping (bundle 0 == bundle 3 = [8,19,30]).
        let layer_dim = 8usize;
        let seq_len = 2usize;
        let mut data = Vec::with_capacity(seq_len * 15 * layer_dim);
        for s in 0..seq_len {
            for u in 0..15 {
                let scale = (u as f32) + 1.0 + (s as f32) * 0.5;
                for c in 0..layer_dim {
                    data.push(((c as f32) + 1.0) * scale);
                }
            }
        }
        let raw = ExtractedHiddenStatesF32 {
            data_f32: data,
            seq_len,
            hidden_dim: 15 * layer_dim,
            captured_layers: Vec::new(),
        };
        let bundles = assemble_fibo2_bundles_from_15_layers_f32(&raw, layer_dim).unwrap();
        assert_eq!(bundles.seq_len, seq_len);
        assert_eq!(bundles.cap_feat_dim, 3 * layer_dim);
        // Bundle 0 ([8, 19, 30]) and Bundle 3 ([8, 19, 30]) must be bit-identical!
        assert_eq!(bundles.bundles_bf16[0], bundles.bundles_bf16[3]);
        // Every normalized layer slice must have RMS ≈ 1.0!
        let b0 = &bundles.bundles_bf16[0];
        let first_slice: Vec<f32> = b0[..layer_dim * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let rms = (first_slice.iter().map(|v| v * v).sum::<f32>() / layer_dim as f32).sqrt();
        assert!((rms - 1.0).abs() < 0.02, "unit RMSNorm expected ~1.0, got {rms}");
    }

    #[test]
    fn fibo2_request_parsing_vlm_upsampling_and_end_to_end_cpu_pipeline() {
        // 1. Parse canvas box `image` payload with structured `Prompt[Image]` references
        let extras = Fibo2RequestExtras::from_payload(
            &json!({
                "instructions": {
                    "text": "Put <cat.1> on <sofa.2>",
                    "references": {
                        "cat.1": {"type": "image", "data_uri": "data:image/png;base64,AA=="},
                        "sofa.2": {"type": "image", "data_uri": "data:image/png;base64,AA=="}
                    }
                },
                "turbo": false,
                "prompt_upsampling": true,
                "output_format": "png"
            }),
            "image",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(extras.is_canvas_box);
        assert_eq!(extras.output_format, ImageFormat::Png);
        assert_eq!(extras.images.len(), 2);
        assert_eq!(extras.reference_keys, vec!["cat.1", "sofa.2"]);

        // 1b. Parse array-form `Prompt[Image]` references matching `e2e/cpu/tiny/fibo_2.py`
        //     where `"file"` is omitted at PrepareRequest and bound in `Invoke.inputs`.
        let mut array_extras = Fibo2RequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "<fox> on <snow>",
                    "references": [
                        {"key": "fox", "type": "image"},
                        {"key": "note", "type": "text"},
                        {"key": "snow", "type": "image"}
                    ]
                },
                "megapixels": 0.25,
                "prompt_upsampling": false
            }),
            "generate_turbo",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(array_extras.reference_keys, vec!["fox", "snow"]);
        assert_eq!(array_extras.images.len(), 2);
        let mut invoke_inputs = BTreeMap::new();
        invoke_inputs.insert(
            "prompt.references.0.file".to_owned(),
            PathBuf::from("/tmp/fox.png"),
        );
        invoke_inputs.insert(
            "prompt.references.2.file".to_owned(),
            PathBuf::from("/tmp/snow.png"),
        );
        array_extras.resolve_inputs(&invoke_inputs);
        assert!(matches!(
            &array_extras.images[0],
            ImageInputSource::Path(p) if p == Path::new("/tmp/fox.png")
        ));
        assert!(matches!(
            &array_extras.images[1],
            ImageInputSource::Path(p) if p == Path::new("/tmp/snow.png")
        ));

        // 1c. Array-form `instructions.references` on the `"image"` canvas box uses `instructions.*` prefix
        let mut box_array = Fibo2RequestExtras::from_payload(
            &json!({
                "instructions": {
                    "text": "give <fox> a hat",
                    "references": [{"key": "fox", "type": "image"}]
                },
                "turbo": true
            }),
            "image",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(box_array.is_canvas_box);
        assert_eq!(box_array.reference_keys, vec!["fox"]);
        let mut box_inputs = BTreeMap::new();
        box_inputs.insert(
            "instructions.references.0.file".to_owned(),
            PathBuf::from("/tmp/box_fox.png"),
        );
        box_array.resolve_inputs(&box_inputs);
        assert!(matches!(
            &box_array.images[0],
            ImageInputSource::Path(p) if p == Path::new("/tmp/box_fox.png")
        ));

        // 2. End-to-end live mock `cozy-llama` (both VLM `generate` + 15-layer F32
        //    `encode_hidden_states` with `text_render` glyph strip!) + tiny CPU Fibo2Pipeline + Flux2Vae!
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("fibo2-llm.ipc");
        let listener = LocalListener::bind(&sock).unwrap();
        let released = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let vlm_json = json!({
            "short_description": "A red neon sign reading OPEN",
            "text_render": [{"text": "OPEN"}],
            "pickascore": 0.90,
            "aesthetic_score": 7.7
        })
        .to_string();
        let srv = spawn_mock_fibo2_cozy_llama(listener, 8, 6, vlm_json, Arc::clone(&released));

        let llm_cfg = LlmClientConfig {
            endpoint: Some(sock),
            spool_root: Some(dir.path().to_path_buf()),
            ..LlmClientConfig::default()
        };
        let upsampler_slot = (
            PathBuf::from("sha256:upsampler"),
            None,
            "model".to_owned(),
        );

        let engine = Engine::cpu(SmArch::Sm89);
        let dit_cfg = Fibo2Config {
            variant: Fibo2Variant::Custom,
            in_channels: 4,
            patch_size: 2,
            dim: 32,
            n_layers: 6,
            n_refiner_layers: 2,
            n_heads: 2,
            norm_eps: 1e-5,
            cap_feat_dim: 24, // 3 * 8
            ffn_hidden_dim: 64,
            adaln_embed_dim: 16,
            timestep_mid_dim: 32,
            injection_layer_ids: vec![1, 2, 3, 4, 5],
            perceiver_num_layers: 2,
            min_num_gist_tokens: 4,
            max_num_gist_tokens: 8,
            gist_step: 2,
            gist_min_text_len: 4,
            gist_max_text_len: 16,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: [4, 6, 6],
            axes_lens: [64, 32, 32],
        };
        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11);
        let transformer = BriaFibo2Transformer2DModel::load(&dit_cfg, &dit_loader).unwrap();

        let vae_cfg = VaeConfig {
            latent_channels: 4,
            block_out_channels: vec![8, 8, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            has_batch_norm: false,
            ..VaeConfig::flux2()
        };
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 22);
        let vae_dec = VaeDecoder::load(vae_cfg.clone(), &vae_loader).unwrap();
        let vae_enc = VaeEncoder::load(vae_cfg.clone(), &vae_loader).unwrap();
        let vae = Flux2Vae::new(vae_cfg, Some(vae_enc), Some(vae_dec), None, None).unwrap();

        let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), transformer).with_vae(vae);
        let params = GenerationParams {
            prompt: "a neon sign saying OPEN".into(),
            negative_prompt: String::new(),
            width: 32,
            height: 32,
            steps: 2,
            guidance_scale: 5.0,
            seed: 42,
            num_images: 1,
            turbo: false,
            aspect_ratio: None,
        };
        let t2i_extras = Fibo2RequestExtras {
            prompt_upsampling: true,
            ..Fibo2RequestExtras::default()
        };
        let cache = SharedLlmClientCache::new();
        let mut progress_sink = Cursor::new(Vec::<u8>::new());
        let (images, rewritten_prompt, cancelled, _) = execute_fibo2_with_pipeline(
            "req-fibo2-test",
            &mut pipe,
            &params,
            &t2i_extras,
            &FaceIdentityBindings::default(),
            None,
            &llm_cfg,
            Some(&upsampler_slot),
            None,
            Some(&cache),
            Arc::new(AtomicBool::new(false)),
            &mut progress_sink,
        )
        .expect("end-to-end fibo2 pipeline");
        drop(cache);
        let _ = srv.join();

        let expanded = rewritten_prompt
            .as_deref()
            .expect("prompt_upsampling=true with bound upsampler must return expanded Fibo JSON");
        let expanded_val: Value =
            serde_json::from_str(expanded).expect("expanded Fibo prompt must be valid JSON");
        assert_eq!(
            expanded_val["short_description"],
            json!("A red neon sign reading OPEN")
        );
        assert_ne!(expanded, params.prompt);

        // Switching from `fibo2-upsampler` to `default` (text_encoder) MUST have demoted the
        // old upsampler construction via `Map(Level::Ram)` so `cozy-llama` drops its VRAM cleanly
        // while preserving `PinnedGgufHostCache`!
        assert!(
            released
                .lock()
                .unwrap()
                .contains(&"fibo2-upsampler".to_owned()),
            "expected Map(Level::Ram) / Release for fibo2-upsampler before loading text_encoder, got {:?}",
            released.lock().unwrap()
        );

        assert!(!cancelled);
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].width, 32);
        assert_eq!(images[0].height, 32);
        assert_eq!(&images[0].png_bytes[..4], b"RIFF");
        assert_eq!(&images[0].png_bytes[8..12], b"WEBP");

        // `upsampler_llm_config` must clear any inherited text-encoder `weights_fingerprint` so
        // switching between upsampler VLM and text_encoder always releases the prior model!
        let mut te_cfg = LlmClientConfig::default();
        te_cfg.weights_fingerprint = Some("text-encoder-weight-fp".into());
        let up_cfg = upsampler_llm_config(&te_cfg, &upsampler_slot, "upsampler");
        assert!(
            up_cfg.weights_fingerprint.is_none(),
            "upsampler_llm_config must not inherit text_encoder weights_fingerprint"
        );
        assert_eq!(up_cfg.construction, "fibo2-upsampler");
    }

    #[test]
    fn fibo2_resolve_caption_omits_rewritten_prompt_when_upsampling_skipped() {
        let llm_cfg = LlmClientConfig::default();
        let upsampler_slot = (
            PathBuf::from("sha256:upsampler"),
            None,
            "model".to_owned(),
        );

        // 1. `prompt_upsampling = false` leaves `rewritten_prompt` as `None`.
        let no_upsample = Fibo2RequestExtras {
            prompt_upsampling: false,
            ..Fibo2RequestExtras::default()
        };
        let (caption, rewritten) = resolve_caption(
            "a red barn in snow",
            &[],
            &no_upsample,
            42,
            &llm_cfg,
            Some(&upsampler_slot),
            None,
            None,
        )
        .unwrap();
        assert_eq!(caption, "a red barn in snow");
        assert_eq!(rewritten, None);

        // 2. `prompt_upsampling = true` without a bound upsampler leaves `rewritten_prompt` as `None`.
        let default_extras = Fibo2RequestExtras {
            prompt_upsampling: true,
            ..Fibo2RequestExtras::default()
        };
        assert!(!Fibo2RequestExtras::default().prompt_upsampling);
        assert!(
            !Fibo2RequestExtras::from_payload(&json!({}), "image", &BTreeMap::new())
                .unwrap()
                .prompt_upsampling
        );
        let (caption, rewritten) = resolve_caption(
            "a red barn in snow",
            &[],
            &default_extras,
            42,
            &llm_cfg,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(caption, "a red barn in snow");
        assert_eq!(rewritten, None);

        // 3. Pre-structured JSON prompt skips VLM upsampling and leaves `rewritten_prompt` as `None`.
        let raw_json = r#"{"short_description":"A red barn in snow"}"#;
        let (caption, rewritten) = resolve_caption(
            raw_json,
            &[],
            &default_extras,
            42,
            &llm_cfg,
            Some(&upsampler_slot),
            None,
            None,
        )
        .unwrap();
        assert_eq!(caption, raw_json);
        assert_eq!(rewritten, None);
    }

    #[test]
    fn fibo2_release_gpu_ephemera_clears_graph_cache_detaches_vae_and_releases_scratch() {
        let engine = Engine::cpu(SmArch::Sm90);
        let dit_cfg = Fibo2Config {
            variant: Fibo2Variant::Custom,
            in_channels: 4,
            patch_size: 2,
            dim: 32,
            n_layers: 6,
            n_refiner_layers: 2,
            n_heads: 2,
            norm_eps: 1e-5,
            cap_feat_dim: 24,
            ffn_hidden_dim: 64,
            adaln_embed_dim: 16,
            timestep_mid_dim: 32,
            injection_layer_ids: vec![1, 2, 3, 4, 5],
            perceiver_num_layers: 2,
            min_num_gist_tokens: 4,
            max_num_gist_tokens: 8,
            gist_step: 2,
            gist_min_text_len: 4,
            gist_max_text_len: 16,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: [4, 6, 6],
            axes_lens: [64, 32, 32],
        };
        let dit_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
        let transformer = BriaFibo2Transformer2DModel::load(&dit_cfg, &dit_loader).unwrap();
        let vae_engine = Engine::cpu(SmArch::Sm90);
        let shared_vae = Arc::new(Flux2Vae::new(VaeConfig::flux2(), None, None, None, None).unwrap());
        let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), transformer)
            .with_shared_vae(Arc::clone(&shared_vae), Arc::clone(&vae_engine));
        assert!(pipe.has_vae());
        assert!(pipe.vae_engine().is_some());
        assert_eq!(Arc::strong_count(&shared_vae), 2);
        assert_eq!(Arc::strong_count(&vae_engine), 2);

        // Demoting a warm Fibo-2 runner on Tier-2/3 sibling eviction / Map(Level::Ram) MUST clear
        // `Fibo2WarmGraphState` (which holds non-VMM `cuMemAlloc` `DeviceBuf` tensors), detach the
        // strong `Arc<Flux2Vae>`/`Arc<Engine>` so `SharedFlux2VaePool::trim()` can actually free
        // VRAM, release engine scratch buffers, and reclaim VMM weight pages.
        let reclaimed = release_fibo2_gpu_ephemera(&mut pipe, &engine);
        assert_eq!(reclaimed, 0, "CPU engine has 0 VMM weight bytes to reclaim");
        assert_eq!(engine.ephemeral_vram_bytes(), 0);
        assert_eq!(pipe.cached_graph_count(), 0);
        assert!(!pipe.has_vae());
        assert!(pipe.vae_engine().is_none());
        assert_eq!(Arc::strong_count(&shared_vae), 1);
        assert_eq!(Arc::strong_count(&vae_engine), 1);
    }

    #[test]
    fn fibo2_edit_preserves_reference_aspect_ratio_and_matches_upstream_bria_upsampler_temperature() {
        // 1. Official Bria upsampler temperatures (`briaai/FIBO-VLM-prompt-to-JSON@986ca8c4`,
        //    `briaai/FIBO-edit-prompt-to-JSON@6d815165`, `packages` `rc/0.29.0` `xs-222`):
        //    `0.2` for T2I and `0.4` for edits, seeded from the render's seed.
        assert_eq!(fibo_2::FIBO2_UPSAMPLER_TEMPERATURE, 0.2);
        assert_eq!(fibo_2::FIBO2_EDIT_UPSAMPLER_TEMPERATURE, 0.4);

        // 2. Editing without explicit `aspect_ratio`/`width`/`height` preserves `references[0]`
        //    aspect ratio at requested/default megapixels (1.0 MP) instead of forcing 1024x1024.
        let edit_extras = Fibo2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": "change sky to sunset",
                "image": "/tmp/wide.png"
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!edit_extras.explicit_dimensions);
        assert_eq!(edit_extras.megapixels, None);
        let (w_wide, h_wide) = resolve_fibo2_edit_dimensions(1920, 1080, edit_extras.megapixels);
        assert!(w_wide > h_wide, "16:9 edit must stay landscape, got {w_wide}x{h_wide}");
        assert_eq!(w_wide % FIBO2_PIXEL_STRIDE, 0);
        assert_eq!(h_wide % FIBO2_PIXEL_STRIDE, 0);

        let (w_tall, h_tall) = resolve_fibo2_edit_dimensions(1080, 1920, Some(0.5));
        assert!(h_tall > w_tall, "9:16 edit must stay portrait, got {w_tall}x{h_tall}");
        assert!(u64::from(w_tall) * u64::from(h_tall) < 700_000);

        // Explicit `aspect_ratio` marks `explicit_dimensions = true`.
        let explicit = Fibo2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": "change sky",
                "image": "/tmp/wide.png",
                "aspect_ratio": "1:1"
            }),
            "edit",
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(explicit.explicit_dimensions);

        // 3. Hires 2 MP / 4 MP canvas resolution clamps cleanly to 0.25..=4.0 MP.
        let (w_2mp, h_2mp) = resolve_fibo2_edit_dimensions(1024, 1024, Some(2.0));
        assert_eq!((w_2mp, h_2mp), (1456, 1456));
        assert!(u64::from(w_2mp) * u64::from(h_2mp) > FIBO2_HIRES_TRIGGER_PIXELS);

        let (w_4mp, h_4mp) = resolve_fibo2_edit_dimensions(1024, 1024, Some(4.0));
        assert_eq!((w_4mp, h_4mp), (2048, 2048));
        assert!(u64::from(w_4mp) * u64::from(h_4mp) > FIBO2_HIRES_TRIGGER_PIXELS);

        // Above 4.0 MP clamps to 4.0 MP; below 0.25 MP clamps to 0.25 MP.
        assert_eq!(
            resolve_fibo2_edit_dimensions(1024, 1024, Some(8.0)),
            (2048, 2048)
        );
        assert_eq!(
            resolve_fibo2_edit_dimensions(1024, 1024, Some(0.1)),
            (512, 512)
        );

        let (w_4mp_wide, h_4mp_wide) = resolve_fibo2_edit_dimensions(1920, 1080, Some(4.0));
        assert!(w_4mp_wide > h_4mp_wide);
        assert!(w_4mp_wide.is_multiple_of(FIBO2_PIXEL_STRIDE));
        assert!(h_4mp_wide.is_multiple_of(FIBO2_PIXEL_STRIDE));
        assert!(u64::from(w_4mp_wide) * u64::from(h_4mp_wide) > 3_700_000);
    }

    #[test]
    fn fibo2_parses_and_validates_edit_frame() {
        let parsed = Fibo2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": "extend sky seamlessly",
                "image": "/tmp/portrait.png",
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            "image",
            &BTreeMap::new(),
        )
        .unwrap();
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
        assert_eq!((fw, fh), (1536, 1024));
        let (ew, eh) = resolve_fibo2_edit_dimensions(fw, fh, parsed.megapixels);
        assert!(ew > eh, "outpainted 3:2 frame must produce landscape canvas, got {ew}x{eh}");

        assert!(
            Fibo2RequestExtras::from_payload(
                &serde_json::json!({"edit_frame": {"x": 1.5, "y": 0.0, "w": 1.0, "h": 1.0}}),
                "image",
                &BTreeMap::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn rmbg3_request_parsing_prompt_and_soft_alpha_matting_modes() {
        assert!(is_rmbg3_request("rmbg_3:app", "remove_background"));
        assert!(is_rmbg3_request("fibo_2:app", "remove_background"));
        assert!(!is_rmbg3_request("fibo_2:app", "image"));

        let prompt_val: Value = serde_json::from_str(&rmbg3_prompt_json()).unwrap();
        assert_eq!(prompt_val["edit_instruction"], RMBG3_INSTRUCTION);
        assert_eq!(RMBG3_STEPS, 4);
        assert_eq!(RMBG3_GUIDANCE, 1.0);

        let rgb = [40u8, 120, 220].repeat(6 * 4);
        let img_json = serde_json::json!({
            "width": 6,
            "height": 4,
            "rgb_base64": crate::llm_client::encode_base64(&rgb),
        });
        let req = Fibo2RequestExtras::from_payload_with_app(
            &serde_json::json!({
                "image": img_json,
                "output_mode": "rgba",
                "output_format": "png",
            }),
            "rmbg_3:app",
            "remove_background",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(req.rmbg3_mode, Some(Rmbg3OutputMode::RgbaCutout));
        assert!(!req.prompt_upsampling);
        assert!(!req.render_text_images);
        assert_eq!(req.images.len(), 1);
        assert_eq!(req.output_format, ImageFormat::Png);

        // Missing image refused loudly.
        assert!(
            Fibo2RequestExtras::from_payload_with_app(
                &serde_json::json!({}),
                "rmbg_3:app",
                "remove_background",
                &BTreeMap::new(),
            )
            .is_err()
        );
        // Non-string output_mode / output_format refused loudly instead of silently defaulting.
        assert!(
            Fibo2RequestExtras::from_payload_with_app(
                &serde_json::json!({ "image": img_json, "output_mode": 123 }),
                "rmbg_3:app",
                "remove_background",
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            Fibo2RequestExtras::from_payload_with_app(
                &serde_json::json!({ "image": img_json, "output_format": true }),
                "rmbg_3:app",
                "remove_background",
                &BTreeMap::new(),
            )
            .is_err()
        );

        // Soft alpha matte (4x4) resized back to 6x4 original via Lanczos-3 preserves original
        // RGB + soft grayscale alpha for RGBA cutout, compact white background, and alpha mask.
        let orig = RgbImage::new(6, 4, rgb).unwrap();
        let mut matte_rgba = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                let v = if x < 2 { 255u8 } else if y < 2 { 128u8 } else { 0u8 };
                matte_rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }

        let cutout = apply_rmbg3_matte_to_rgba8(
            &orig,
            &matte_rgba,
            4,
            4,
            Rmbg3OutputMode::RgbaCutout,
        )
        .unwrap();
        assert_eq!(cutout.len(), 6 * 4 * 4);
        assert_eq!(&cutout[0..3], &[40, 120, 220]);
        assert!(cutout[3] >= 240, "left foreground must be near-opaque, got {}", cutout[3]);
        let br = (3 * 6 + 5) * 4;
        assert!(cutout[br + 3] <= 16, "bottom-right background must be near-transparent, got {}", cutout[br + 3]);
        let png_rgba = encode_rgba_with_format(&cutout, 6, 4, ImageFormat::Png).unwrap();
        assert_eq!(png_rgba[25], 6); // RGBA PNG with soft alpha!

        let white = apply_rmbg3_matte_to_rgba8(
            &orig,
            &matte_rgba,
            4,
            4,
            Rmbg3OutputMode::WhiteBackground,
        )
        .unwrap();
        assert!(white.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
        let png_white = encode_rgba_with_format(&white, 6, 4, ImageFormat::Png).unwrap();
        assert_eq!(png_white[25], 2); // Compact opaque RGB PNG!

        let mask = apply_rmbg3_matte_to_rgba8(
            &orig,
            &matte_rgba,
            4,
            4,
            Rmbg3OutputMode::AlphaMask,
        )
        .unwrap();
        assert!(mask.as_chunks::<4>().0.iter().all(|px| px[0] == px[1] && px[1] == px[2] && px[3] == 255));
    }
}
