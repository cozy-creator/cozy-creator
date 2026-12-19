//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for Bria Fibo 2.0 (Dev & Edit Turbo)
//! (`_/fibo-2`) and companion Bria RMBG 3.0 (`_/rmbg-3`) (`cr-407` Wave 2A).
//!
//! Single-source-of-truth schema flattened directly from [`cozy_model_catalog::models::fibo_2`]
//! and [`cozy_model_catalog::models::rmbg_3`], compiled under `#![forbid(unsafe_code)]`,
//! `#![deny(unreachable_pub)]`, `#![deny(unused_variables)]`, and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]` so every advertised field is guaranteed to
//! be consumed.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cozy_model_catalog::models::fibo_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FIBO2_SPEC,
};
use cozy_model_catalog::models::rmbg_3::{
    RemoveBackgroundInput, RemoveBackgroundInputFields, SPEC as RMBG3_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, SchemaError, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, LoraSet, ModelWorkload};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphCache, GraphKey, GraphOwner, TensorSig};
use strassen::tensor::DType;
use strassen::noise::Noise;
use strassen::scheduler::f32_to_bf16_bits;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen::{DenoiseGeometry, Error};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::media::{ImageOutputFormat, SourceImage, encode_image_rgba};
use strassen_components::vae::autoencoder_kl::Flux2Vae;
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    resolve_effective_edit_frame, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, preserve_unchanged_rgba8_masked};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::image::RgbImage;
use strassen_media::resize::{RoundingMode, resize_lanczos3_plane_u8};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation,
    Result, RunCtx, SlotPool, TextEncodeRequest, TextEncodeRgbImage, WeightSlots,
};

use crate::caption::{
    BriaFibo2ImageProcessor, FIBO2_DEFAULT_NEGATIVE_PROMPT, FIBO2_MTMD_MEDIA_MARKER,
    FIBO2_T2I_NEGATIVE_PROMPT, draw_text_image, extract_text_render_strings, prepare_edit_prompt,
    prepare_t2i_prompt, wrap_qwen3_vl_chat_turn,
};
use crate::config::{
    FIBO2_DEV_DEFAULT_GUIDANCE, FIBO2_DEV_DEFAULT_STEPS, FIBO2_HIRES_TRIGGER_PIXELS,
    FIBO2_MAX_EDIT_PICTURES, FIBO2_MAX_GUIDANCE, FIBO2_MAX_MEGAPIXELS, FIBO2_MAX_SIDE,
    FIBO2_MAX_TEXT_TOKENS, FIBO2_MIN_MEGAPIXELS, FIBO2_PIXEL_STRIDE, FIBO2_TEXT_BUNDLES_LAYER_OUT,
    FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL, FIBO2_TEXT_MAX_LAYER,
    FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES, FIBO2_TURBO_DEFAULT_GUIDANCE, FIBO2_TURBO_DEFAULT_STEPS,
};
#[cfg(feature = "cuda")]
use crate::config::Fibo2Config;
#[cfg(feature = "cuda")]
use crate::model::BriaFibo2Transformer2DModel;
use crate::pipeline::{
    Fibo2DenoiseConditioning, Fibo2DenoiseHooks, Fibo2GenerateParams, Fibo2Pipeline,
    Fibo2TextBundles, fibo2_hires_base_size,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const RETIRED_KEEP_UNCHANGED_REASON: &str = "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.";

/// Companion `ModelSpec`s served by [`Fibo2Plugin`].
static FIBO2_COMPANION_SPECS: &[&ModelSpec] = &[&RMBG3_SPEC];

// ============================================================================
// Public Constants & Helpers (Fibo 2.0 + RMBG 3.0)
// ============================================================================

/// Verbatim upstream `briaai/RMBG-3.0` matting instruction (`Bria-AI/RMBG-3.0/dev/remove_bg.py`).
pub const RMBG3_INSTRUCTION: &str = "Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.";

/// Verbatim upstream `briaai/RMBG-3.0` distilled step count (`RMBG3_STEPS = 4`).
pub const RMBG3_STEPS: usize = 4;

/// Verbatim upstream `briaai/RMBG-3.0` guidance scale (`RMBG3_GUIDANCE = 1.0`, no CFG).
pub const RMBG3_GUIDANCE: f32 = 1.0;

/// Default step count for Fibo 2.0 Dev (`50`) or Edit Turbo (`4`).
pub fn default_steps(variant: &str, turbo: bool) -> usize {
    if turbo || variant.contains("turbo") {
        FIBO2_TURBO_DEFAULT_STEPS
    } else {
        FIBO2_DEV_DEFAULT_STEPS
    }
}

/// Default guidance scale for Fibo 2.0 Dev (`5.0`) or Edit Turbo (`1.0`).
pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
    if turbo || variant.contains("turbo") {
        FIBO2_TURBO_DEFAULT_GUIDANCE
    } else {
        FIBO2_DEV_DEFAULT_GUIDANCE
    }
}

/// Build the exact JSON edit prompt required by `briaai/RMBG-3.0`.
pub fn rmbg3_prompt_json() -> String {
    json!({ "edit_instruction": RMBG3_INSTRUCTION }).to_string()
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
/// original input image (`orig_rgb`), matching upstream `Bria-AI/RMBG-3.0/dev/remove_bg.py`.
pub fn apply_rmbg3_matte_to_rgba8(
    orig_rgb: &RgbImage,
    matte_rgba: &[u8],
    matte_w: u32,
    matte_h: u32,
    mode: Rmbg3OutputMode,
) -> strassen::Result<Vec<u8>> {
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
        let y = (299u32 * u32::from(px[0])
            + 587u32 * u32::from(px[1])
            + 114u32 * u32::from(px[2])
            + 500)
            / 1000;
        luma.push(y.min(255) as u8);
    }
    let alpha = resize_lanczos3_plane_u8(
        &luma,
        matte_w as usize,
        matte_h as usize,
        orig_rgb.width,
        orig_rgb.height,
        RoundingMode::TiesToEven,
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

/// Preserve `references[0]`'s aspect ratio at `megapixels` (default `4.0` MP, Owner decision
/// 2026-12-18; clamped to Fibo 2.0's `0.25..=4.0` MP range) on Fibo 2.0's 16-pixel grid.
pub fn resolve_fibo2_edit_dimensions(ref0_w: u32, ref0_h: u32, megapixels: Option<f64>) -> (u32, u32) {
    let mp = megapixels
        .unwrap_or(DEFAULT_IMAGE_MEGAPIXELS)
        .clamp(FIBO2_MIN_MEGAPIXELS, FIBO2_MAX_MEGAPIXELS);
    let area = (mp * 1_048_576.0).round() as u32;
    let aspect = f64::from(ref0_w.max(1)) / f64::from(ref0_h.max(1));
    BriaFibo2ImageProcessor::default().get_image_size(aspect, area)
}

/// Build a Fibo 2.0 Qwen3-VL-4B 15-layer FP32 [`TextEncodeRequest`] (`max_layer = 35`,
/// `dtype = "f32"` for exact float32 per-layer unit-RMSNorm before BF16 bundle assembly).
pub fn fibo2_text_encode_request(
    prompt: &str,
    images: Vec<TextEncodeRgbImage>,
    expected_15_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = wrap_qwen3_vl_chat_turn(prompt);
    let mut req = TextEncodeRequest::new(formatted, FIBO2_MAX_TEXT_TOKENS)
        .with_layer_indices(
            FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES
                .iter()
                .map(|&l| l as i32)
                .collect(),
        )
        .with_max_layer(FIBO2_TEXT_MAX_LAYER)
        .with_hf_hidden_state_index(false)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true)
        .with_dtype("f32")
        .with_images(images);
    if let Some(dim) = expected_15_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Assemble Fibo 2.0's 6 normalized `[6, S, 3 * layer_dim]` BF16 text bundles from 15 unique
/// FP32 decoder layer outputs `[S, 15 * layer_dim]` using exact float32 per-layer unit-RMSNorm
/// (`eps = 1e-6`, matching upstream `briaai/FIBO-2` & `llm_client`).
pub fn assemble_fibo2_bundles_from_15_layers_f32(
    data_f32: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    layer_dim: usize,
) -> Result<Fibo2TextBundles> {
    const NUM_UNIQUE: usize = FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len();
    let expected_dim = NUM_UNIQUE
        .checked_mul(layer_dim)
        .ok_or_else(|| ModelError::TextEncoder("fibo2 layer_dim overflow".into()))?;
    if hidden_dim != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "Fibo 2.0 15-layer hidden_dim ({hidden_dim}) != expected {expected_dim} (15 * {layer_dim})"
        )));
    }
    if data_f32.len() != seq_len * expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "Fibo 2.0 F32 element count ({}) != expected {}",
            data_f32.len(),
            seq_len * expected_dim
        )));
    }

    let unique = &FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES;
    debug_assert_eq!(
        FIBO2_TEXT_BUNDLES_LAYER_OUT[0],
        FIBO2_TEXT_BUNDLES_LAYER_OUT[3],
        "bundle 0 (perceiver) and bundle 3 (layer 22) share [8, 19, 30]"
    );
    let bundle_u_idx: [[usize; 3]; 5] = std::array::from_fn(|k| {
        let tri = FIBO2_TEXT_BUNDLES_LAYER_OUT[k + 1];
        [
            unique.iter().position(|&x| x == tri[0]).expect("valid l_out"),
            unique.iter().position(|&x| x == tri[1]).expect("valid l_out"),
            unique.iter().position(|&x| x == tri[2]).expect("valid l_out"),
        ]
    });

    let cap_feat_dim = layer_dim * 3;
    let bundle_bytes = seq_len * cap_feat_dim * 2;
    let mut unique_bundles: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::with_capacity(bundle_bytes));
    let inv_d = 1.0_f32 / (layer_dim as f32);
    for s in 0..seq_len {
        let row_base = s * expected_dim;
        for (k, dst) in unique_bundles.iter_mut().enumerate() {
            for &ui in &bundle_u_idx[k] {
                let src = &data_f32[row_base + ui * layer_dim..row_base + (ui + 1) * layer_dim];
                let mean_sq: f32 = src.iter().map(|&v| v * v).sum::<f32>() * inv_d;
                let inv_rms = 1.0_f32 / (mean_sq + 1e-6_f32).sqrt();
                for &v in src {
                    dst.extend_from_slice(&f32_to_bf16_bits(v * inv_rms).to_le_bytes());
                }
            }
        }
    }

    let [b1, b2, b3, b4, b5] = unique_bundles;
    let b0 = b3.clone();
    let bundles = Fibo2TextBundles {
        bundles_bf16: [b0, b1, b2, b3, b4, b5],
        seq_len,
        cap_feat_dim,
    };
    bundles.validate()?;
    Ok(bundles)
}

// ============================================================================
// Typed `#[derive(ModelInputs)]` Entrypoint Contracts (Single Source of Truth)
// ============================================================================

/// Wire input contract for `fibo-2/generate` (flattens catalog [`GenerateInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate",
    summary = "Fibo 2.0 Dev, 50 steps with CFG 5: text to image, or an edit of up to four ordered pictures.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Fibo2GenerateInputs {
    #[cozy(flatten)]
    pub catalog: GenerateInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = false)]
    pub turbo: bool,
    #[cozy(default = true)]
    pub render_text_images: bool,
    #[cozy(alias = "images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub output_format: Option<String>,
    pub lora_mode: Option<Value>,
    pub face_identity: Option<Value>,
}

/// Wire input contract for `fibo-2/generate_turbo` (flattens catalog [`GenerateTurboInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "generate_turbo",
    summary = "Fibo 2.0 Edit Turbo, 4 steps without guidance: text to image, or an edit of up to four ordered pictures.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Fibo2GenerateTurboInputs {
    #[cozy(flatten)]
    pub catalog: GenerateTurboInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(default = true)]
    pub render_text_images: bool,
    #[cozy(alias = "images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub output_format: Option<String>,
    pub lora_mode: Option<Value>,
    pub face_identity: Option<Value>,
}

/// Wire input contract for `fibo-2/image` (flattens catalog [`ImageInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "image",
    summary = "Fibo 2.0 on a canvas: Edit Turbo, or Dev.",
    retired("keep_unchanged" => "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.")
)]
pub struct Fibo2ImageInputs {
    #[cozy(flatten)]
    pub catalog: ImageInput,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[cozy(alias = "batch_size", default = 1, range(1..=16))]
    pub num_images: u32,
    #[cozy(alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(alias = "guidance_scale")]
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    #[cozy(default = true)]
    pub render_text_images: bool,
    #[cozy(alias = "images", alias = "pictures")]
    pub references: Option<Vec<Value>>,
    pub image: Option<Value>,
    pub output_format: Option<String>,
    pub lora_mode: Option<Value>,
    pub face_identity: Option<Value>,
}

/// Wire input contract for `rmbg-3/remove_background` (flattens catalog [`RemoveBackgroundInput`]).
#[derive(Debug, ModelInputs)]
#[cozy(
    entrypoint = "remove_background",
    summary = "Bria RMBG 3.0 generative soft alpha matting (4-step Fibo 2.0 + FLUX.2 VAE): transparent RGBA cutout, white composite, or 8-bit grayscale alpha matte."
)]
pub struct Rmbg3RemoveBackgroundInputs {
    #[cozy(flatten)]
    pub catalog: RemoveBackgroundInput,
}

// ============================================================================
// Normalized Internal Request & 4-Entry Text Bundle LRU Cache
// ============================================================================

/// Noise PRNG selection for Fibo 2.0 initial latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fibo2NoiseSource {
    /// Legacy xorshift64* + Box-Muller (`Noise::xorshift64star`, reproducing Cozy 0.28 /
    /// `54bf79feb5` saved seeds bit-for-bit).
    #[default]
    Xorshift64Star,
    /// Explicit SplitMix64 + Box-Muller (`Noise::splitmix64`).
    SplitMix64,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, parity mode).
    TorchCpu,
}

#[derive(Debug, Clone)]
struct PreparedReference {
    media: StagedMedia,
    is_edit: bool,
}

#[derive(Debug, Clone)]
struct NormalizedFibo2Request {
    entrypoint: String,
    prompt_text: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    guidance_scale: f32,
    seed: u64,
    num_images: u32,
    turbo: bool,
    render_text_images: bool,
    edit_frame: Option<EditFrame>,
    mask: Option<StagedMedia>,
    references: Vec<PreparedReference>,
    has_edit_target: bool,
    rmbg3_mode: Option<Rmbg3OutputMode>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedFibo2Request {
    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<()> {
        for (i, r) in self.references.iter_mut().enumerate() {
            r.media
                .resolve(&format!("images[{i}]"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut m) = self.mask {
            m.resolve("mask", MediaKind::Image, staged)?;
        }
        Ok(())
    }

    fn effective_dimensions(&self, first_ref_dims: Option<(u32, u32)>) -> (u32, u32) {
        if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.has_edit_target || self.rmbg3_mode.is_some() || self.mask.is_some(),
            self.edit_frame,
            first_ref_dims,
        ) {
            return resolve_fibo2_edit_dimensions(fw, fh, self.megapixels);
        }
        (self.width, self.height)
    }
}

const FIBO2_BUNDLE_CACHE_CAPACITY: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Fibo2BundleCacheKey {
    formatted_prompt: String,
    images_fingerprint: (u64, u64),
    layer_dim: usize,
}

fn mix_fibo2_cache_bytes(mut h1: u64, mut h2: u64, bytes: &[u8]) -> (u64, u64) {
    const K1: u64 = 0x9e37_79b9_7f4a_7c15;
    const K2: u64 = 0xbf58_476d_1ce4_e5b9;
    h1 = (h1 ^ (bytes.len() as u64)).wrapping_mul(K1);
    h2 = (h2 ^ (bytes.len() as u64).rotate_left(17)).wrapping_mul(K2);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let w = u64::from_le_bytes(chunk);
        h1 = (h1 ^ w).wrapping_mul(K1).rotate_left(27);
        h2 = (h2 ^ w.wrapping_add(K2)).wrapping_mul(K2).rotate_left(31);
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(tail);
        h1 = (h1 ^ w).wrapping_mul(K1).rotate_left(27);
        h2 = (h2 ^ w.wrapping_add(K2)).wrapping_mul(K2).rotate_left(31);
    }
    (h1, h2)
}

fn text_rgb_images_fingerprint(images: &[TextEncodeRgbImage]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325_u64 ^ (images.len() as u64);
    let mut h2 = 0x8422_2325_cbf2_9ce4_u64;
    for img in images {
        let dims = (u64::from(img.width) << 32) | u64::from(img.height);
        h1 = (h1 ^ dims).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if let Some(ref id) = img.id {
            (h1, h2) = mix_fibo2_cache_bytes(h1, h2, id.as_bytes());
        }
        (h1, h2) = mix_fibo2_cache_bytes(h1, h2, &img.rgb);
    }
    (h1, h2)
}

#[derive(Default)]
struct Fibo2BundleCache {
    entries: Vec<(Fibo2BundleCacheKey, Fibo2TextBundles)>,
}

impl Fibo2BundleCache {
    fn get(&mut self, key: &Fibo2BundleCacheKey) -> Option<Fibo2TextBundles> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos);
        let cloned = entry.1.clone();
        self.entries.push(entry);
        Some(cloned)
    }

    fn insert(&mut self, key: Fibo2BundleCacheKey, bundles: Fibo2TextBundles) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= FIBO2_BUNDLE_CACHE_CAPACITY {
            self.entries.remove(0);
        }
        self.entries.push((key, bundles));
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

// ============================================================================
// Wire Parsing Helpers
// ============================================================================

fn parse_role_is_edit(role: Option<&str>) -> std::result::Result<bool, String> {
    match role {
        None => Ok(false),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "reference" | "ref" => Ok(false),
            "edit" => Ok(true),
            other => Err(format!(
                "unsupported reference `role` {other:?} (expected `reference` or `edit`)"
            )),
        },
    }
}

fn parse_single_wire_ref(field: &str, item: Value) -> Result<PreparedReference> {
    match item {
        Value::Object(mut obj) => {
            let role_str = match obj.remove("role") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s),
                Some(_) => {
                    return Err(ModelError::InvalidInput(format!(
                        "`{field}.role` must be a string (`reference` or `edit`)"
                    )));
                }
            };
            let is_edit =
                parse_role_is_edit(role_str.as_deref()).map_err(ModelError::InvalidInput)?;
            let media = StagedMedia::from_wire_value(field, Value::Object(obj))?;
            Ok(PreparedReference { media, is_edit })
        }
        other => {
            let media = StagedMedia::from_wire_value(field, other)?;
            Ok(PreparedReference {
                media,
                is_edit: false,
            })
        }
    }
}

fn collect_references(
    prompt: PromptInput,
    explicit_refs: Option<Vec<Value>>,
    single_image: Option<Value>,
) -> Result<(String, Vec<PreparedReference>, bool)> {
    let mut out = Vec::new();
    let mut edit_idx: Option<usize> = None;

    if !prompt.references.is_empty() {
        for r in prompt.references {
            let is_edit =
                parse_role_is_edit(r.role.as_deref()).map_err(ModelError::InvalidInput)?;
            if is_edit {
                if edit_idx.is_some() {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                    ));
                }
                edit_idx = Some(out.len());
            }
            out.push(PreparedReference {
                media: r.media,
                is_edit,
            });
        }
    } else if let Some(arr) = explicit_refs
        && !arr.is_empty()
    {
        for (i, item) in arr.into_iter().enumerate() {
            let parsed = parse_single_wire_ref(&format!("images[{i}]"), item)?;
            if parsed.is_edit {
                if edit_idx.is_some() {
                    return Err(ModelError::InvalidInput(
                        "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references".into(),
                    ));
                }
                edit_idx = Some(out.len());
            }
            out.push(parsed);
        }
    } else if let Some(single) = single_image
        && !single.is_null()
    {
        let parsed = parse_single_wire_ref("image", single)?;
        if parsed.is_edit {
            edit_idx = Some(0);
        }
        out.push(parsed);
    }

    if let Some(idx) = edit_idx
        && idx > 0
    {
        let edited = out.remove(idx);
        out.insert(0, edited);
        edit_idx = Some(0);
    }

    if out.len() > FIBO2_MAX_EDIT_PICTURES {
        return Err(ModelError::InvalidInput(format!(
            "Fibo 2.0 edits at most {FIBO2_MAX_EDIT_PICTURES} pictures; this request has {}",
            out.len()
        )));
    }

    Ok((prompt.text, out, edit_idx.is_some()))
}

fn convert_catalog_edit_frame(
    frame: Option<cozy_model_catalog::shared::EditFrame>,
) -> Result<Option<EditFrame>> {
    let Some(f) = frame else {
        return Ok(None);
    };
    let ef = EditFrame {
        x: f.x,
        y: f.y,
        w: f.w,
        h: f.h,
    };
    ef.validate().map_err(ModelError::InvalidInput)?;
    Ok(Some(ef))
}

struct CommonFibo2Fields {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width: Option<u32>,
    height: Option<u32>,
    seed: Option<u64>,
    steps: Option<i64>,
    guidance: Option<f64>,
    negative_prompt: Option<String>,
    turbo: bool,
    num_images: u32,
    render_text_images: bool,
    edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    mask: Option<StagedMedia>,
    references: Option<Vec<Value>>,
    image: Option<Value>,
    output_format: Option<String>,
    lora_mode: Option<Value>,
    face_identity: Option<Value>,
}

fn normalize_fibo2(
    entrypoint: &str,
    fields: CommonFibo2Fields,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
    let CommonFibo2Fields {
        prompt,
        aspect_ratio,
        megapixels,
        width: explicit_w,
        height: explicit_h,
        seed,
        steps: raw_steps,
        guidance: raw_guidance,
        negative_prompt,
        turbo,
        num_images,
        render_text_images,
        edit_frame: edit_frame_raw,
        mask,
        references: explicit_refs,
        image: single_image,
        output_format,
        lora_mode,
        face_identity,
    } = fields;

    // Host/envelope fields accepted on the wire for compatibility.
    let _ = (lora_mode, face_identity);

    if let Some(mp) = megapixels
        && (!mp.is_finite() || mp <= 0.0)
    {
        return Err(ModelError::InvalidInput(format!(
            "`megapixels` ({mp}) must be finite and positive"
        )));
    }

    let (prompt_text, references, has_edit_target) =
        collect_references(prompt, explicit_refs, single_image)?;
    if mask.is_some() && references.len() != 1 {
        return Err(ModelError::InvalidInput(
            "Fibo 2.0 `mask` requires exactly one edit image".into(),
        ));
    }
    let edit_frame = convert_catalog_edit_frame(edit_frame_raw)?;

    let eff_turbo = entrypoint.contains("turbo") || turbo;
    let explicit_dimensions =
        explicit_w.is_some() || explicit_h.is_some() || aspect_ratio.is_some();
    let aspect_ratio_str = aspect_ratio.as_ref().map(|a| a.as_str().to_owned());
    let aspect_f = match aspect_ratio.as_ref() {
        Some(ar) => ar.width_part() / ar.height_part(),
        None => 1.0,
    };
    let clamped_mp = megapixels
        .unwrap_or(DEFAULT_IMAGE_MEGAPIXELS)
        .clamp(FIBO2_MIN_MEGAPIXELS, FIBO2_MAX_MEGAPIXELS);
    let area = (clamped_mp * 1_048_576.0).round() as u32;
    let (ar_w, ar_h) = BriaFibo2ImageProcessor::default().get_image_size(aspect_f, area);

    let mut adjustments = Vec::new();
    let (width, height) = if explicit_w.is_some() || explicit_h.is_some() {
        let req_w = u64::from(explicit_w.unwrap_or(ar_w));
        let req_h = u64::from(explicit_h.unwrap_or(ar_h));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput(
                "`width` and `height` must be positive integers".into(),
            ));
        }
        let size_rule = SizeRule::new(FIBO2_PIXEL_STRIDE, 64, FIBO2_MAX_SIDE);
        let (sw, sh, warning) = size_rule.snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size",
                "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{sw}x{sh}"),
                "reason": msg,
                "source": "handler",
            }));
        }
        (sw, sh)
    } else {
        (ar_w, ar_h)
    };

    let steps = match raw_steps {
        Some(s) if s > 0 => s as usize,
        Some(s) => {
            return Err(ModelError::InvalidInput(format!(
                "`steps` must be >= 1, got {s}"
            )));
        }
        None => default_steps(&meta.variant_name, eff_turbo),
    };
    let guidance_scale = match raw_guidance {
        Some(g) => {
            let gf = g as f32;
            if !gf.is_finite() || !(0.0..=FIBO2_MAX_GUIDANCE).contains(&gf) {
                return Err(ModelError::InvalidInput(format!(
                    "Fibo 2.0 guidance ({gf}) must be finite and in [0.0, {FIBO2_MAX_GUIDANCE}]"
                )));
            }
            gf
        }
        None => default_guidance(&meta.variant_name, eff_turbo),
    };

    if meta.single_image_output && num_images > 1 {
        return Err(ModelError::InvalidInput(format!(
            "entrypoint {entrypoint:?} declares a single-image output schema and cannot return num_images={num_images}"
        )));
    }

    let output_format = match output_format.as_deref() {
        Some(s) => ImageFormat::parse(s)?,
        None => ImageFormat::Webp,
    };
    if output_format == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "Fibo 2.0 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    let seed = seed.unwrap_or(42);

    Ok(NormalizedFibo2Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text,
        negative_prompt: negative_prompt.unwrap_or_default(),
        width,
        height,
        aspect_ratio: aspect_ratio_str,
        megapixels,
        explicit_dimensions,
        steps,
        guidance_scale,
        seed,
        num_images,
        turbo: eff_turbo,
        render_text_images,
        edit_frame,
        mask,
        references,
        has_edit_target,
        rmbg3_mode: None,
        output_format,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: Fibo2GenerateInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
    let Fibo2GenerateInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        render_text_images,
        references,
        image,
        output_format,
        lora_mode,
        face_identity,
    } = inputs.into_fields();
    let GenerateInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        guidance,
        negative_prompt,
        edit_frame,
        mask,
    } = catalog.into_fields();
    normalize_fibo2(
        "generate",
        CommonFibo2Fields {
            prompt,
            aspect_ratio,
            megapixels,
            width,
            height,
            seed,
            steps,
            guidance,
            negative_prompt,
            turbo,
            num_images,
            render_text_images,
            edit_frame,
            mask,
            references,
            image,
            output_format,
            lora_mode,
            face_identity,
        },
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: Fibo2GenerateTurboInputs,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
    let Fibo2GenerateTurboInputsFields {
        catalog,
        width,
        height,
        num_images,
        turbo,
        guidance,
        negative_prompt,
        render_text_images,
        references,
        image,
        output_format,
        lora_mode,
        face_identity,
    } = inputs.into_fields();
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        edit_frame,
        mask,
    } = catalog.into_fields();
    normalize_fibo2(
        "generate_turbo",
        CommonFibo2Fields {
            prompt,
            aspect_ratio,
            megapixels,
            width,
            height,
            seed,
            steps,
            guidance,
            negative_prompt,
            turbo,
            num_images,
            render_text_images,
            edit_frame,
            mask,
            references,
            image,
            output_format,
            lora_mode,
            face_identity,
        },
        meta,
    )
}

fn consume_image_inputs(
    inputs: Fibo2ImageInputs,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
    let Fibo2ImageInputsFields {
        catalog,
        width,
        height,
        num_images,
        steps,
        guidance,
        negative_prompt,
        render_text_images,
        references,
        image,
        output_format,
        lora_mode,
        face_identity,
    } = inputs.into_fields();
    let ImageInputFields {
        instructions,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        mask,
    } = catalog.into_fields();
    let mp_opt = if explicit_mp_present {
        Some(megapixels as f64)
    } else {
        None
    };
    normalize_fibo2(
        "image",
        CommonFibo2Fields {
            prompt: instructions,
            aspect_ratio,
            megapixels: mp_opt,
            width,
            height,
            seed,
            steps,
            guidance,
            negative_prompt,
            turbo,
            num_images,
            render_text_images,
            edit_frame,
            mask,
            references,
            image,
            output_format,
            lora_mode,
            face_identity,
        },
        meta,
    )
}

fn consume_rmbg3_inputs(inputs: Rmbg3RemoveBackgroundInputs) -> Result<NormalizedFibo2Request> {
    let Rmbg3RemoveBackgroundInputsFields { catalog } = inputs.into_fields();
    let RemoveBackgroundInputFields {
        image,
        output_mode,
        output_format,
        seed,
    } = catalog.into_fields();

    let rmbg_mode =
        Rmbg3OutputMode::parse(Some(&output_mode)).map_err(ModelError::InvalidInput)?;
    let fmt = ImageFormat::parse(&output_format)?;
    if fmt == ImageFormat::Jpeg {
        return Err(ModelError::InvalidInput(
            "rmbg-3 supports lossless `webp` or `png` output_format".into(),
        ));
    }

    Ok(NormalizedFibo2Request {
        entrypoint: "remove_background".to_owned(),
        prompt_text: rmbg3_prompt_json(),
        negative_prompt: String::new(),
        width: 1024,
        height: 1024,
        aspect_ratio: None,
        megapixels: Some(1.0),
        explicit_dimensions: false,
        steps: RMBG3_STEPS,
        guidance_scale: RMBG3_GUIDANCE,
        seed: seed.unwrap_or(0),
        num_images: 1,
        turbo: true,
        render_text_images: false,
        edit_frame: None,
        mask: None,
        references: vec![PreparedReference {
            media: image,
            is_edit: false,
        }],
        has_edit_target: false,
        rmbg3_mode: Some(rmbg_mode),
        output_format: fmt,
        adjustments: Vec::new(),
    })
}

fn resolve_caption(raw_prompt: &str, edit_images: &[RgbImage]) -> Result<String> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw_prompt)
        && !edit_images.is_empty()
        && !map.contains_key("edit_instruction")
    {
        return Err(ModelError::InvalidInput(
            r#"an edit's JSON prompt needs an "edit_instruction": add one saying what to change, or send plain text"#
                .into(),
        ));
    }
    Ok(raw_prompt.to_owned())
}

fn decode_staged_image_rgb(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    let path = resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })?;
    let file_bytes = std::fs::read(path).map_err(|e| {
        ModelError::Execution(format!("read staged image {}: {e}", path.display()))
    })?;
    let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&file_bytes));
    let (w, h, rgb) = strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    Ok((w, h, rgb, digest))
}

fn to_encode_rgb(img: &RgbImage) -> Result<TextEncodeRgbImage> {
    TextEncodeRgbImage::validated(img.width as u32, img.height as u32, img.data.clone())
}

fn hash_attention_policy(policy: &AttentionPolicy) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let repr = format!("{policy:?}");
    let mut h = FNV_OFFSET;
    for &b in repr.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

// ============================================================================
// Warm `ModelSession` + `ModelPlugin`
// ============================================================================

/// Warm GPU/CPU session for Bria Fibo 2.0 (Dev & Edit Turbo) and RMBG 3.0.
///
/// Field declaration order is safety-critical: `pipeline` (which owns the LRU `StepGraph` cache,
/// fixed-VA persistent FP32 latents/staging buffers, and reusable `StepCtx`), `graph_cache`, and
/// `slots` MUST drop BEFORE `engine`.
pub struct Fibo2Session {
    pipeline: Fibo2Pipeline,
    graph_owner: GraphOwner<()>,
    graph_cache: GraphCache<()>,
    slots: SlotPool,
    bundle_cache: Fibo2BundleCache,
    loras: Arc<LoraSet>,
    lora_epoch: u64,
    instance_id: u64,
    engine: Arc<Engine>,
}

impl Fibo2Session {
    /// Construct a warm Fibo 2.0 session from an already-constructed [`Fibo2Pipeline`].
    pub fn from_pipeline(engine: Arc<Engine>, pipeline: Fibo2Pipeline) -> Self {
        let graph_cache = GraphCache::new(16);
        let graph_owner = graph_cache.create_owner();
        Self {
            pipeline,
            graph_owner,
            graph_cache,
            slots: SlotPool::new(),
            bundle_cache: Fibo2BundleCache::default(),
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            engine,
        }
    }

    fn ensure_vae(&mut self, weights: &WeightSlots) -> Result<()> {
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            self.pipeline
                .set_shared_vae(Arc::clone(&handle.vae), Arc::clone(&handle.engine));
            return Ok(());
        }
        if self.pipeline.has_vae() {
            return Ok(());
        }
        let vae_ckpt = weights.checkpoint("vae").or_else(|| {
            weights
                .checkpoint("transformer")
                .filter(|ck| ck.header().component("vae").is_some())
        });
        let Some(ckpt) = vae_ckpt else {
            return Err(ModelError::Weights(
                "Fibo 2.0 checkpoint is missing required `vae` component and no shared Flux2Vae resource was bound".into(),
            ));
        };
        let vae = Arc::new(Flux2Vae::from_checkpoint(
            Arc::clone(&self.engine),
            Arc::clone(ckpt),
        )?);
        self.pipeline
            .set_shared_vae(vae, Arc::clone(&self.engine));
        Ok(())
    }
}

impl ModelSession for Fibo2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(vae_engine) = self.pipeline.vae_engine() {
            out.push(Arc::clone(vae_engine));
        }
        out
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engines().iter().any(|e| e.use_vmm_streaming())
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        if Arc::ptr_eq(&self.loras, &loras) || (self.loras.is_empty() && loras.is_empty()) {
            return Ok(());
        }
        self.loras = Arc::clone(&loras);
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.pipeline
            .set_loras((!loras.is_empty()).then_some(loras));
        self.graph_cache.clear();
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.bundle_cache.clear();
        self.pipeline.clear_graph_cache();
        self.pipeline.detach_shared_vae();
        self.slots.clear();
        self.graph_cache.clear();
        self.engine.release_ephemeral_buffers();
    }

    fn demote(&mut self) {
        self.release_scratch();
        let _ = self.engine.reclaim_own_vmm_weights();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] implementation for `_/fibo-2` (and companion `_/rmbg-3`).
#[derive(Debug, Clone)]
pub struct Fibo2Plugin {
    noise_source: Fibo2NoiseSource,
}

impl Default for Fibo2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Fibo2Plugin {
    pub fn new() -> Self {
        Self {
            noise_source: Fibo2NoiseSource::Xorshift64Star,
        }
    }

    pub fn with_noise_source(mut self, source: Fibo2NoiseSource) -> Self {
        self.noise_source = source;
        self
    }

    fn sample_noise_f32(&self, seed: u64, count: usize) -> Vec<f32> {
        match self.noise_source {
            Fibo2NoiseSource::Xorshift64Star => Noise::xorshift64star(seed).randn_f32(count),
            Fibo2NoiseSource::SplitMix64 => Noise::splitmix64(seed).randn_f32(count),
            Fibo2NoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(count),
        }
    }

    fn encode_fibo2_bundles(
        ctx: &mut RunCtx<'_>,
        prompt: &str,
        images: Vec<TextEncodeRgbImage>,
        layer_dim: usize,
        tap_text_hidden: bool,
    ) -> Result<Fibo2TextBundles> {
        let key = Fibo2BundleCacheKey {
            formatted_prompt: prompt.to_owned(),
            images_fingerprint: text_rgb_images_fingerprint(&images),
            layer_dim,
        };
        if !tap_text_hidden
            && let Some(cached) = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
                .and_then(|sess| sess.bundle_cache.get(&key))
        {
            ctx.set_stage("encoding prompt");
            return Ok(cached);
        }

        let expected_15_dim = FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len() * layer_dim;
        let out = ctx
            .text_encoder()
            .encode(&fibo2_text_encode_request(prompt, images, Some(expected_15_dim)))?;
        if out.shape.len() != 2 || out.shape[0] == 0 || out.shape[1] != expected_15_dim {
            return Err(ModelError::TextEncoder(format!(
                "Fibo 2.0 15-layer hidden states shape {:?} != expected [S>0, {expected_15_dim}]",
                out.shape
            )));
        }
        let (seq_len, hidden_dim) = (out.shape[0], out.shape[1]);
        let data_f32 = out.to_f32_vec();
        if tap_text_hidden && ctx.tap_enabled() {
            ctx.tap_f32("text.hidden", None, vec![seq_len, hidden_dim], &data_f32);
        }
        let assembled =
            assemble_fibo2_bundles_from_15_layers_f32(&data_f32, seq_len, hidden_dim, layer_dim)?;
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
        {
            sess.bundle_cache.insert(key, assembled.clone());
        }
        Ok(assembled)
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedFibo2Request,
    ) -> Result<ModelOutput> {
        if ctx.session_mut().is_none() {
            let loaded = self.load_session(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(loaded);
        }

        let (cap_feat_dim, patch_c, dit_dominant_lane, instance_id) = {
            let weights = ctx.weights().clone();
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
                .ok_or_else(|| {
                    ModelError::Execution("RunCtx session is not a Fibo2Session".into())
                })?;
            sess.ensure_vae(&weights)?;
            let cfg = &sess.pipeline.transformer().config;
            (
                cfg.cap_feat_dim,
                cfg.patch_channels(),
                sess.pipeline.transformer().dominant_lane,
                sess.instance_id,
            )
        };
        let layer_dim = cap_feat_dim / 3;
        if layer_dim == 0 || !cap_feat_dim.is_multiple_of(3) {
            return Err(ModelError::InvalidInput(format!(
                "Fibo 2.0 cap_feat_dim ({cap_feat_dim}) must be a positive multiple of 3"
            )));
        }

        // Resolve attention policy for active quantized lane & arch.
        let engine = Arc::clone(ctx.engine());
        let quant_policy = ctx.quant_policy().clone();
        let dit_lane = quant_policy.resolve_lane("", dit_dominant_lane, engine.arch());
        let mut attn_policy = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            ctx.profile(),
            engine.arch(),
            dit_lane,
        );
        if let Some(backend) = ctx.attention_backend() {
            attn_policy = attn_policy.with_validated_backend(backend, engine.arch())?;
        }
        let attn_policy_hash = hash_attention_policy(&attn_policy);
        let ctx_loras = Arc::clone(ctx.loras());
        let lora_epoch = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
                .expect("Fibo2Session attached");
            sess.pipeline.set_attn_policy(attn_policy);
            if !Arc::ptr_eq(&sess.loras, &ctx_loras)
                && !(sess.loras.is_empty() && ctx_loras.is_empty())
            {
                sess.set_loras(ctx_loras)?;
            }
            sess.lora_epoch
        };
        engine.set_planned_denoise_steps(Some(req.steps.max(1)));

        // 1. Decode input edit images & optional binary mask.
        let mut edit_images = Vec::with_capacity(req.references.len());
        let mut bound_refs = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
            edit_images.push(
                RgbImage::new(w as usize, h as usize, rgb)
                    .map_err(|e| ModelError::InvalidInput(format!("edit image: {e}")))?,
            );
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 {
                    "edit".to_owned()
                } else {
                    "reference".to_owned()
                },
            });
        }
        let rmbg3_orig = req.rmbg3_mode.and_then(|_| edit_images.first().cloned());
        if req.rmbg3_mode.is_some() && rmbg3_orig.is_none() {
            return Err(ModelError::InvalidInput(
                "rmbg-3 requires an input image for soft alpha matting".into(),
            ));
        }

        let first_ref_dims = edit_images
            .first()
            .map(|img| (img.width as u32, img.height as u32));
        let (effective_w, effective_h) = req.effective_dimensions(first_ref_dims);

        let mut outpaint_mask: Option<Vec<u8>> = None;
        let mut paste_allowed = false;
        if (req.has_edit_target || req.edit_frame.is_some())
            && let Some(edit0) = edit_images.first_mut()
        {
            let rw = edit0.width as u32;
            let rh = edit0.height as u32;
            let effective_frame =
                resolve_effective_edit_frame(req.edit_frame, rw, rh, effective_w, effective_h);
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
                .map_err(ModelError::InvalidInput)?;
                outpaint_mask = prepared.mask_gray;
                paste_allowed = req.edit_frame.is_some()
                    && outpaint_paste_allowed(
                        outpaint_mask.as_deref(),
                        &effective_frame,
                        rw,
                        rh,
                        effective_w,
                        effective_h,
                    );
                *edit0 = RgbImage::new(
                    prepared.width as usize,
                    prepared.height as usize,
                    prepared.rgb,
                )
                .map_err(|e| ModelError::InvalidInput(format!("edit image: {e}")))?;
            }
        }
        let raw_edit_source = if req.has_edit_target && paste_allowed {
            edit_images
                .first()
                .map(|img| SourceImage::from_rgb8(img.width, img.height, img.data.clone()))
                .transpose()
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?
        } else {
            None
        };
        let mask_image = match req.mask {
            Some(ref m) => {
                let (w, h, rgb, _digest) = decode_staged_image_rgb(m)?;
                Some(
                    RgbImage::new(w as usize, h as usize, rgb)
                        .map_err(|e| ModelError::InvalidInput(format!("mask image: {e}")))?,
                )
            }
            None => None,
        };

        let caption = resolve_caption(&req.prompt_text, &edit_images)?;

        // 2. Preprocess edit images into VAE crops + 768px Qwen3-VL copies.
        let use_hires =
            u64::from(effective_w) * u64::from(effective_h) > FIBO2_HIRES_TRIGGER_PIXELS;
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

        // 3. Render 20px `text_render` glyph strips when enabled.
        let text_render_strips: Vec<RgbImage> = if req.render_text_images {
            extract_text_render_strings(&caption)
                .iter()
                .map(|s| draw_text_image(s))
                .collect::<strassen::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let has_text_images = !text_render_strips.is_empty();

        // 4. Encode prompt, optional T2I base prompt (without text images), and optional negative prompt.
        let (formatted_prompt, mut prompt_llm_images) = if !te_edit_images.is_empty() {
            let p = prepare_edit_prompt(
                &caption,
                te_edit_images.len(),
                has_text_images,
                FIBO2_MTMD_MEDIA_MARKER,
            );
            let imgs = te_edit_images
                .iter()
                .map(to_encode_rgb)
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
            prompt_llm_images.push(to_encode_rgb(strip)?);
        }

        let tap_enabled = ctx.tap_enabled();
        let prompt_bundles = Self::encode_fibo2_bundles(
            ctx,
            &formatted_prompt,
            prompt_llm_images,
            layer_dim,
            tap_enabled,
        )?;

        let base_bundles = if has_text_images && te_edit_images.is_empty() {
            let base_prompt = prepare_t2i_prompt(&caption, Some(""));
            Some(Self::encode_fibo2_bundles(
                ctx,
                &base_prompt,
                Vec::new(),
                layer_dim,
                false,
            )?)
        } else {
            None
        };

        let do_cfg = req.guidance_scale > 1.0;
        let negative_bundles = if do_cfg {
            let neg_raw = if !req.negative_prompt.is_empty() {
                req.negative_prompt.as_str()
            } else if te_edit_images.is_empty() {
                FIBO2_T2I_NEGATIVE_PROMPT
            } else {
                FIBO2_DEFAULT_NEGATIVE_PROMPT
            };
            let neg_fmt = prepare_t2i_prompt(neg_raw, None);
            Some(Self::encode_fibo2_bundles(
                ctx,
                &neg_fmt,
                Vec::new(),
                layer_dim,
                false,
            )?)
        } else {
            None
        };

        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // 5. Encode edit reference crops through shared `Flux2Vae`.
        let context_latents = if vae_crops.is_empty() {
            Vec::new()
        } else {
            ctx.set_stage("encoding reference images");
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
                .expect("Fibo2Session attached");
            sess.pipeline.encode_reference_crops(&vae_crops)?
        };
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        // Track structural GraphKey on `Fibo2Session::graph_cache`.
        let regime_tag = if req.rmbg3_mode.is_some() {
            "fibo2_rmbg3"
        } else if use_hires {
            "fibo2_hires"
        } else if do_cfg {
            "fibo2_cfg"
        } else {
            "fibo2_turbo"
        };
        let mut key_builder = GraphKey::builder(0, 0)
            .model_instance_id(instance_id)
            .regime(&ExecutionRegime::new(regime_tag))
            .lora_epoch(lora_epoch)
            .attention_policy_hash(attn_policy_hash);
        if let Ok(sig) = TensorSig::from_contiguous(
            &[1, effective_h as usize, effective_w as usize],
            DType::Bf16,
            0,
        ) {
            key_builder = key_builder.push_io_sig(sig);
        }
        let graph_key = key_builder.build();
        if let Some(sess) = ctx
            .session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
        {
            let _ = sess
                .graph_owner
                .get_or_capture(graph_key, |_| Ok(((), ())), |_, _| Ok(()));
        }

        let cond = Fibo2DenoiseConditioning {
            prompt: prompt_bundles,
            base: base_bundles,
            negative: negative_bundles,
            context_latents,
        };

        let pass1_rows = (pass1_h / FIBO2_PIXEL_STRIDE) as usize;
        let pass1_cols = (pass1_w / FIBO2_PIXEL_STRIDE) as usize;
        let num_images = req.num_images.max(1);
        let media_format = match req.output_format {
            ImageFormat::Png => ImageOutputFormat::Png,
            ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
        };
        let cancel_arc = Arc::clone(ctx.cancellation());
        let yield_gate_arc = ctx.yield_gate().cloned();
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let mut final_out_dims = (effective_w, effective_h);

        for img_idx in 0..num_images {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let init_noise = self.sample_noise_f32(img_seed, pass1_rows * pass1_cols * patch_c);
            let gen_params = Fibo2GenerateParams {
                width: effective_w,
                height: effective_h,
                steps: req.steps,
                guidance_scale: req.guidance_scale,
                seed: img_seed,
                text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
            };

            let mut v0_captured: Option<(Vec<f32>, usize, usize)> = None;
            let mut lat_captured: Option<(Vec<f32>, usize, usize)> = None;
            let mut tap_v0_fn = |v: Vec<f32>, tokens: usize, ch: usize| {
                v0_captured = Some((v, tokens, ch));
            };
            let mut tap_lat_fn = |lat: &[f32], tokens: usize, ch: usize| {
                lat_captured = Some((lat.to_vec(), tokens, ch));
            };

            let out = {
                let mut hooks = Fibo2DenoiseHooks {
                    yield_gate: yield_gate_arc.as_ref(),
                    cancel_flag: Some(cancel_arc.as_ref()),
                    on_step0_velocity: tap_enabled
                        .then_some(&mut tap_v0_fn as &mut dyn FnMut(Vec<f32>, usize, usize)),
                    on_final_latents: tap_enabled
                        .then_some(&mut tap_lat_fn as &mut dyn FnMut(&[f32], usize, usize)),
                };
                if use_hires {
                    let (_, sess_opt, sink) = ctx.run_parts_mut();
                    let sess = sess_opt
                        .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
                        .expect("Fibo2Session attached");
                    let mut last_stage = String::new();
                    sess.pipeline.generate_hires_rgba8_with_hooks(
                        &gen_params,
                        req.turbo,
                        Some((pass1_w, pass1_h)),
                        &cond,
                        init_noise,
                        &mut hooks,
                        |stage, step, total| {
                            if stage != last_stage {
                                sink.on_stage(stage);
                                last_stage.clear();
                                last_stage.push_str(stage);
                            }
                            if total > 0 && step > 0 {
                                sink.on_progress(step, total, None);
                            }
                        },
                        || cancel_arc.load(Ordering::Relaxed),
                    )?
                } else {
                    ctx.set_stage("denoising");
                    let (_, sess_opt, sink) = ctx.run_parts_mut();
                    let sess = sess_opt
                        .and_then(|s| s.as_any_mut().downcast_mut::<Fibo2Session>())
                        .expect("Fibo2Session attached");
                    sess.pipeline.generate_rgba8_with_hooks(
                        &gen_params,
                        &cond,
                        init_noise,
                        &mut hooks,
                        |step, total| {
                            if total > 0 {
                                sink.on_progress(step, total, None);
                            }
                        },
                        || cancel_arc.load(Ordering::Relaxed),
                    )?
                }
            };

            if out.cancelled || ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            if let Some((used, _)) = engine.mem_info() {
                peak_vram_bytes = peak_vram_bytes.max(used);
            }
            if let Some((v0, tokens, ch)) = v0_captured {
                ctx.tap_f32("v.step0", Some(0), vec![tokens, ch], &v0);
            }
            if let Some((lf, tokens, ch)) = lat_captured {
                ctx.tap_f32("latent.final", None, vec![tokens, ch], &lf);
            }

            let out_w = out.image.width;
            let out_h = out.image.height;
            let (final_rgba, final_w, final_h) =
                if let (Some(rmbg_mode), Some(orig)) = (req.rmbg3_mode, rmbg3_orig.as_ref()) {
                    let matted = apply_rmbg3_matte_to_rgba8(
                        orig,
                        &out.image.rgba8,
                        out_w,
                        out_h,
                        rmbg_mode,
                    )?;
                    (matted, orig.width as u32, orig.height as u32)
                } else if let Some(src) = raw_edit_source.as_ref() {
                    let cfg_keep = KeepUnchangedConfig::default();
                    let (preserved, _kept) = preserve_unchanged_rgba8_masked(
                        src,
                        outpaint_mask.as_deref(),
                        out.image.rgba8,
                        out_w as usize,
                        out_h as usize,
                        &cfg_keep,
                    )
                    .map_err(|e| {
                        ModelError::Execution(format!("fibo-2 edit pixel preservation failed: {e}"))
                    })?;
                    (preserved, out_w, out_h)
                } else {
                    (out.image.rgba8, out_w, out_h)
                };
            final_out_dims = (final_w, final_h);

            if ctx.tap_enabled() {
                let img_f32: Vec<f32> = final_rgba.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32(
                    "image",
                    None,
                    vec![final_h as usize, final_w as usize, 4],
                    &img_f32,
                );
                let mut rgb8 = Vec::with_capacity((final_w as usize) * (final_h as usize) * 3);
                for px in final_rgba.as_chunks::<4>().0 {
                    rgb8.extend_from_slice(&px[..3]);
                }
                ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
            }

            let encoded = encode_image_rgba(&final_rgba, final_w, final_h, media_format)
                .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))?;
            ctx.set_stage("decoding");
            ctx.progress((img_idx as usize) + 1, num_images as usize);

            let artifact = ctx.emit_image(
                encoded,
                req.output_format,
                final_w,
                final_h,
                Some(img_seed),
                Some(req.prompt_text.clone()),
            )?;
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.steps = req.steps;
        meta_mut.guidance_scale = req.guidance_scale;
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        meta_mut.adjustments = req.adjustments;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

impl ModelPlugin for Fibo2Plugin {
    type Inputs = Fibo2GenerateInputs;

    fn spec(&self) -> &'static ModelSpec {
        &FIBO2_SPEC
    }

    fn companion_specs(&self) -> &'static [&'static ModelSpec] {
        FIBO2_COMPANION_SPECS
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = weights.checkpoint("transformer").ok_or_else(|| {
                ModelError::Weights("Fibo 2.0 requires `transformer` checkpoint slot".into())
            })?;
            let has_vae = weights.checkpoint("vae").is_some()
                || active_dit.header().component("vae").is_some()
                || weights
                    .resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
                    .is_some();
            if !has_vae {
                return Err(ModelError::Weights(
                    "Fibo 2.0 checkpoint is missing required `vae` component and no companion VAE binding was provided"
                        .into(),
                ));
            }
            let dit_comp = active_dit
                .component("transformer")
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let dit_cfg = Fibo2Config::from_component(dit_comp)?;
            let quant_policy = weights
                .resource::<QuantPolicy>("quant_policy")
                .map(|q| (*q).clone())
                .unwrap_or_else(QuantPolicy::auto);
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(active_dit),
                "transformer",
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = BriaFibo2Transformer2DModel::load(&dit_cfg, &dit_loader)?;
            let mut pipeline = Fibo2Pipeline::new(Arc::clone(&engine), transformer);
            if let Some(handle) =
                weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
            {
                pipeline.set_shared_vae(Arc::clone(&handle.vae), Arc::clone(&handle.engine));
            }
            Ok(Box::new(Fibo2Session::from_pipeline(engine, pipeline)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "Fibo 2.0 live checkpoint loading requires a CUDA build (`--features cuda`)".into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let normalized_payload = if payload.is_null() {
            json!({})
        } else {
            payload
        };

        let req = if is_rmbg3_request(&meta.application, entrypoint) {
            let inputs = Rmbg3RemoveBackgroundInputs::from_wire_value(normalized_payload)?;
            consume_rmbg3_inputs(inputs)?
        } else {
            let ep_name = match entrypoint {
                "" | "generate" => "generate",
                "generate_turbo" => "generate_turbo",
                "image" => "image",
                other => {
                    return Err(ModelError::InvalidInput(format!(
                        "plugin `{}` does not support entrypoint `{other}`",
                        FIBO2_SPEC.id
                    )));
                }
            };
            if let Some(obj) = normalized_payload.as_object()
                && obj.contains_key("keep_unchanged")
            {
                return Err(ModelError::Schema(SchemaError::RetiredField {
                    entrypoint: ep_name,
                    field: "keep_unchanged".to_owned(),
                    reason: RETIRED_KEEP_UNCHANGED_REASON.to_owned(),
                }));
            }
            let explicit_mp_present = normalized_payload
                .as_object()
                .and_then(|o| o.get("megapixels"))
                .is_some_and(|v| !v.is_null());

            match ep_name {
                "generate" => {
                    let inputs = Fibo2GenerateInputs::from_wire_value(normalized_payload)?;
                    consume_generate_inputs(inputs, meta)?
                }
                "generate_turbo" => {
                    let inputs = Fibo2GenerateTurboInputs::from_wire_value(normalized_payload)?;
                    consume_generate_turbo_inputs(inputs, meta)?
                }
                "image" => {
                    let inputs = Fibo2ImageInputs::from_wire_value(normalized_payload)?;
                    consume_image_inputs(inputs, explicit_mp_present, meta)?
                }
                _ => unreachable!(),
            }
        };

        let ref_tokens =
            estimate_fibo2_reference_tokens(req.width, req.height, req.references.len() as u32);
        let geometry = DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
            .with_reference_tokens(ref_tokens);

        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.width));
        features.insert("height".into(), Value::from(req.height));
        features.insert("steps".into(), Value::from(req.steps));
        features.insert("guidance_scale".into(), Value::from(req.guidance_scale));
        features.insert("seed".into(), Value::from(req.seed));
        features.insert("num_images".into(), Value::from(req.num_images));
        features.insert("turbo".into(), Value::from(req.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = req.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(req.output_format.as_str()),
        );
        features.insert("reference_count".into(), Value::from(req.references.len()));
        if req.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        if let Some(rmbg_mode) = req.rmbg3_mode {
            features.insert("output_mode".into(), Value::from(rmbg_mode.as_str()));
        }

        let adjustments = req.adjustments.clone();
        let turbo = req.turbo;
        Ok(PreparedInvocation {
            entrypoint: req.entrypoint.clone(),
            request: Box::new(req),
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode: None,
            turbo,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared
            .request
            .downcast_mut::<NormalizedFibo2Request>()
            .ok_or_else(|| {
                ModelError::InvalidInput("Fibo2Plugin received mismatched prepared request".into())
            })?;
        req.resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedFibo2Request>()
            .map_err(|_| {
                ModelError::InvalidInput("Fibo2Plugin received mismatched prepared request".into())
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, &meta)?;
        req.resolve_staged(ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

fn estimate_fibo2_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let patch_tokens = u64::from(width / FIBO2_PIXEL_STRIDE)
        .saturating_mul(u64::from(height / FIBO2_PIXEL_STRIDE));
    patch_tokens
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod plugin_tests {
    use super::*;
    use strassen::scheduler::bf16_bits_to_f32;

    #[test]
    fn fibo2_plugin_prepare_rmbg3_and_bundle_assembly() {
        let plugin = Fibo2Plugin::new();
        assert_eq!(plugin.companion_specs().len(), 1);
        assert_eq!(plugin.companion_specs()[0].id, "_/rmbg-3");

        let meta = PrepareMeta {
            application: "fibo_2:app".into(),
            variant_name: "fibo-2-dev".into(),
            block_count: 44,
            residency_mode: Some(json!("vmm")),
            single_image_output: false,
        };

        // 1. Default `generate`: 4 MP (2048x2048), 50 steps, guidance 5.0.
        let prep = plugin
            .prepare("generate", json!({"prompt": "editorial fashion photo"}), &meta)
            .expect("prepare generate");
        assert!(!prep.turbo);
        assert_eq!(prep.features["width"], json!(2048));
        assert_eq!(prep.features["height"], json!(2048));
        assert_eq!(prep.features["steps"], json!(50));
        assert_eq!(prep.features["guidance_scale"], json!(5.0));

        // 2. `rmbg-3` companion entrypoint: 1 MP (1024x1024), 4 steps, guidance 1.0, output_mode.
        let rmbg_meta = PrepareMeta {
            application: "rmbg_3:app".into(),
            variant_name: "rmbg-3.0".into(),
            block_count: 44,
            residency_mode: None,
            single_image_output: true,
        };
        let prep_rmbg = plugin
            .prepare(
                "remove_background",
                json!({"image": {"asset": "input-1"}, "output_mode": "rgba"}),
                &rmbg_meta,
            )
            .expect("prepare remove_background");
        assert!(prep_rmbg.turbo);
        assert_eq!(prep_rmbg.features["width"], json!(1024));
        assert_eq!(prep_rmbg.features["height"], json!(1024));
        assert_eq!(prep_rmbg.features["steps"], json!(RMBG3_STEPS));
        assert_eq!(prep_rmbg.features["guidance_scale"], json!(RMBG3_GUIDANCE));
        assert_eq!(prep_rmbg.features["output_mode"], json!("rgba"));

        // 3. Retired `keep_unchanged` fails loudly.
        let err = plugin
            .prepare("generate", json!({"prompt": "hi", "keep_unchanged": false}), &meta)
            .unwrap_err();
        assert!(err.to_string().contains("keep_unchanged"));

        // 4. Verify 15-layer FP32 unit-RMSNorm -> 6 BF16 bundles (bundle 0 == bundle 3).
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
        let bundles = assemble_fibo2_bundles_from_15_layers_f32(&data, seq_len, 15 * layer_dim, layer_dim)
            .expect("bundle assembly");
        assert_eq!(bundles.bundles_bf16[0], bundles.bundles_bf16[3]);
        // Unit RMS check on first layer slice of bundle 0.
        let slice0: Vec<f32> = bundles.bundles_bf16[0][..layer_dim * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let mean_sq = slice0.iter().map(|v| v * v).sum::<f32>() / (layer_dim as f32);
        assert!((mean_sq - 1.0).abs() < 0.02, "expected unit RMS, got {mean_sq}");

        // 5. Default seed is deterministic `42` and default noise matches 54bf79feb5 bit-for-bit.
        assert_eq!(prep.features["seed"], json!(42));
        assert_eq!(
            plugin.sample_noise_f32(42, 32),
            strassen::noise::legacy_xorshift64star_gaussian_f32(42, 32),
            "Fibo 2.0 default noise must match 54bf79feb5 bit-for-bit"
        );
    }
}
