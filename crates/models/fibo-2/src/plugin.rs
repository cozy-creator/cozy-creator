//! Thin `ModelPlugin` and warm `ModelSession` adapter for Bria Fibo 2.0 (Dev & Edit Turbo,
//! `_/fibo-2`) and companion Bria RMBG 3.0 (`_/rmbg-3`), delegating planning, residency, CUDA
//! graph capture, and execution directly to `strassen::author` + `strassen::exec::CudaExecBackend`
//! + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use cozy_model_catalog::models::fibo_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FIBO2_SPEC,
};
use cozy_model_catalog::models::rmbg_3::{
    RemoveBackgroundInput, RemoveBackgroundInputFields, SPEC as RMBG3_SPEC,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{AuthorError, MemoryWeightResolver, decode_f32_slice, encode_f32_slice};
use strassen::ctx::StepCtx;
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OomStepDownRunner, OpGraph, PlanError, PlanLadder, ResidencyMode, StepDownAttempt,
    StepDownOutcome, StepDownReceipt, ValId, WeightByteSource, WeightEncoding, compile_plan_ladder,
};
use strassen::noise::Noise;
use strassen::{DType, DenoiseGeometry, Error, StepYieldGate};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::fixture::{bf16_bytes_to_f32, f32_to_bf16_bytes};
use strassen_components::hires::hiflow_guide_velocity_host_f32;
use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae, VaeTileConfig};
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, crop_edit_frame_overlap_rgb8, is_pure_outpaint,
    outpaint_paste_allowed, prepare_edit_frame, resolve_effective_edit_frame,
    resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, SourceImage, preserve_unchanged_rgba8_masked};
use strassen_media::fit::SizeRule;
use strassen_media::image::RgbImage;
use strassen_media::resize::{RoundingMode, resize_lanczos3_plane_u8, resize_lanczos3_rgb8};
use strassen_model::media::decode_staged_image_rgb;
use strassen_model::output::{ImageTaps, emit_rgba8_image_with_taps};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin,
    PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest, TextEncodeRgbImage,
    VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots,
};
use tensorfs::ExecLayout;
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::caption::{
    BriaFibo2ImageProcessor, FIBO2_DEFAULT_NEGATIVE_PROMPT, FIBO2_MTMD_MEDIA_MARKER,
    FIBO2_T2I_NEGATIVE_PROMPT, draw_text_image, extract_text_render_strings, prepare_edit_prompt,
    prepare_t2i_prompt, wrap_qwen3_vl_chat_turn,
};
use crate::config::{
    FIBO2_DEV_DEFAULT_GUIDANCE, FIBO2_DEV_DEFAULT_STEPS, FIBO2_HIRES_PASS2_SEED_SALT,
    FIBO2_HIRES_TRIGGER_PIXELS, FIBO2_MAX_EDIT_PICTURES, FIBO2_MAX_GUIDANCE, FIBO2_MAX_MEGAPIXELS,
    FIBO2_MAX_SIDE, FIBO2_MAX_TEXT_TOKENS, FIBO2_MIN_MEGAPIXELS, FIBO2_PIXEL_STRIDE,
    FIBO2_TEXT_BUNDLES_LAYER_OUT, FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL, FIBO2_TEXT_MAX_LAYER,
    FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES, FIBO2_TURBO_DEFAULT_GUIDANCE, FIBO2_TURBO_DEFAULT_STEPS,
    Fibo2Config, Fibo2ContextLatent, Fibo2DenoiseConditioning, Fibo2DenoiseOutput,
    Fibo2GenerateOutput, Fibo2GenerateParams, Fibo2HiFlowConfig, Fibo2TextBundles,
    bucket_fibo2_text_len, fibo2_cfg_euler_step_f32, fibo2_hires_base_size,
    fibo2_hires_pass2_plan, fibo2_sigmas_with_terminal,
};
use crate::model::{
    FIBO2_TEXT_PAD_LOGIT_BIAS, Fibo2StepSpec, compute_fibo2_image_rope_tables_f32,
    compute_fibo2_joint_rope_tables_f32, compute_gist_count, derive_manifest_from_author_forward,
    encode_fibo2_rope_tables_f32, fibo2_timestep_sinusoidal_pair_bytes, record_fibo2_perceiver_graph,
    record_fibo2_step_graph, synthetic_tensor_values,
};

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

/// Preserve `references[0]`'s aspect ratio at `megapixels` (default `4.0` MP; clamped to Fibo 2.0's
/// `0.25..=4.0` MP range) on Fibo 2.0's 16-pixel grid.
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
/// (`eps = 1e-6`, matching upstream `briaai/FIBO-2`).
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

/// Callback receiving final host FP32 latents and their `(tokens, channels)` dimensions.
pub type Fibo2FinalLatentsTap<'a> = &'a mut dyn FnMut(&[f32], usize, usize);

/// Optional cooperative preemption & parity-tap hooks for Fibo 2.0 denoising runs.
#[derive(Default)]
pub struct Fibo2DenoiseHooks<'a> {
    pub yield_gate: Option<&'a Arc<StepYieldGate>>,
    pub cancel_flag: Option<&'a AtomicBool>,
    pub on_step0_velocity: Option<&'a mut dyn FnMut(Vec<f32>, usize, usize)>,
    pub on_final_latents: Option<Fibo2FinalLatentsTap<'a>>,
}

// ============================================================================
// Normalized Internal Request & 4-Entry Text Bundle LRU Cache
// ============================================================================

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
    references: Vec<StagedMedia>,
    has_edit_target: bool,
    rmbg3_mode: Option<Rmbg3OutputMode>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedFibo2Request {
    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<()> {
        for (i, r) in self.references.iter_mut().enumerate() {
            r.resolve(&format!("images[{i}]"), MediaKind::Image, staged)?;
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
    edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    mask: Option<StagedMedia>,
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
        edit_frame: edit_frame_raw,
        mask,
    } = fields;

    strassen_model::geometry::validate_megapixels(megapixels)?;

    let (prompt_text, references, edit) =
        strassen_model::media::take_edit_references(prompt, "Fibo 2.0", FIBO2_MAX_EDIT_PICTURES)?;
    let has_edit_target = edit.is_some();
    if mask.is_some() && references.len() != 1 {
        return Err(ModelError::InvalidInput(
            "Fibo 2.0 `mask` requires exactly one edit image".into(),
        ));
    }
    let edit_frame = strassen_model::geometry::validated_edit_frame(
        edit_frame_raw.map(|f| EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior)),
    )?;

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

    let ((width, height), adjustments) = strassen_model::geometry::resolve_image_overrides(
        (explicit_w, explicit_h),
        (ar_w, ar_h),
        SizeRule::new(FIBO2_PIXEL_STRIDE, 64, FIBO2_MAX_SIDE),
    )?;
    let steps = strassen_model::prepare::positive_steps(
        raw_steps,
        default_steps(&meta.variant_name, eff_turbo),
    )?;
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
        num_images: 1,
        turbo: eff_turbo,
        render_text_images: true,
        edit_frame,
        mask,
        references,
        has_edit_target,
        rmbg3_mode: None,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn consume_generate_inputs(
    inputs: GenerateInput,
    width: Option<u32>,
    height: Option<u32>,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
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
    } = inputs.into_fields();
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
            turbo: false,
            edit_frame,
            mask,
        },
        meta,
    )
}

fn consume_generate_turbo_inputs(
    inputs: GenerateTurboInput,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
    let GenerateTurboInputFields {
        prompt,
        aspect_ratio,
        megapixels,
        seed,
        steps,
        edit_frame,
        mask,
    } = inputs.into_fields();
    normalize_fibo2(
        "generate_turbo",
        CommonFibo2Fields {
            prompt,
            aspect_ratio,
            megapixels,
            width: None,
            height: None,
            seed,
            steps,
            guidance: None,
            negative_prompt: None,
            turbo: true,
            edit_frame,
            mask,
        },
        meta,
    )
}

fn consume_image_inputs(
    inputs: ImageInput,
    explicit_mp_present: bool,
    meta: &PrepareMeta,
) -> Result<NormalizedFibo2Request> {
    let ImageInputFields {
        prompt,
        turbo,
        aspect_ratio,
        megapixels,
        seed,
        edit_frame,
        mask,
    } = inputs.into_fields();
    normalize_fibo2(
        "image",
        CommonFibo2Fields {
            prompt,
            aspect_ratio,
            megapixels: explicit_mp_present.then_some(megapixels as f64),
            width: None,
            height: None,
            seed,
            steps: None,
            guidance: None,
            negative_prompt: None,
            turbo,
            edit_frame,
            mask,
        },
        meta,
    )
}

fn consume_rmbg3_inputs(inputs: RemoveBackgroundInput) -> Result<NormalizedFibo2Request> {
    let RemoveBackgroundInputFields {
        image,
        output_mode,
        output_format,
        seed,
    } = inputs.into_fields();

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
        references: vec![image],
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

fn to_encode_rgb(img: &RgbImage) -> Result<TextEncodeRgbImage> {
    TextEncodeRgbImage::validated(img.width as u32, img.height as u32, img.data.clone())
}

fn tokens_to_chw_f32(tokens: &[f32], hw: usize, channels: usize) -> Vec<f32> {
    debug_assert_eq!(tokens.len(), hw * channels);
    let mut chw = vec![0.0_f32; hw * channels];
    for pos in 0..hw {
        let base = pos * channels;
        for c in 0..channels {
            chw[c * hw + pos] = tokens[base + c];
        }
    }
    chw
}

// ============================================================================
// Backend-Agnostic Checkpoint WeightByteSource (with Live LoRA Hot-Swap)
// ============================================================================

#[derive(Debug, Clone)]
struct Fibo2CheckpointWeight {
    phys_key: String,
    src_dtype: CozyDtype,
    encoding: WeightEncoding,
    shape: Vec<usize>,
}

enum BaseWeightStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, Fibo2CheckpointWeight>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

struct Fibo2WeightSource {
    base: BaseWeightStore,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

fn pack_fibo2_encoded_tensor_bytes(
    checkpoint: &Checkpoint,
    component: &str,
    phys: &str,
    encoding: WeightEncoding,
    shape: &[usize],
) -> std::result::Result<Vec<u8>, ExecError> {
    let tensor = checkpoint.tensor(component, phys).map_err(|e| ExecError::Backend {
        context: format!("checkpoint.tensor({component}/{phys})"),
        detail: e.to_string(),
    })?;
    let layout = encoding.quant_layout(shape).ok_or_else(|| ExecError::Backend {
        context: phys.to_owned(),
        detail: format!("no canonical {encoding} device layout for shape {shape:?}"),
    })?;
    let total = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: phys.to_owned(),
        detail: format!("{encoding} layout length {} overflows usize", layout.bytes),
    })?;
    let mut out = vec![0u8; total];
    for part_spec in layout.parts() {
        let part = tensor.part(part_spec.role).ok_or_else(|| ExecError::Backend {
            context: phys.to_owned(),
            detail: format!("{encoding} missing encoded part {:?}", part_spec.role),
        })?;
        let off = usize::try_from(part_spec.offset).map_err(|_| ExecError::Backend {
            context: phys.to_owned(),
            detail: "quant part offset overflows usize".into(),
        })?;
        let dst_len = usize::try_from(part_spec.bytes).map_err(|_| ExecError::Backend {
            context: phys.to_owned(),
            detail: "quant part length overflows usize".into(),
        })?;
        let widen_to_f32 = matches!(
            (encoding, part_spec.role),
            (WeightEncoding::Int8 | WeightEncoding::Fp8, "scale")
                | (WeightEncoding::NvFp4, "scale_2")
        );
        if widen_to_f32 {
            let src_len = usize::try_from(part.length).map_err(|_| ExecError::Backend {
                context: format!("{phys}:{}", part.role),
                detail: format!("part length {} overflows usize", part.length),
            })?;
            let mut raw = vec![0u8; src_len];
            checkpoint
                .bytes_into(&part.at(), &mut raw)
                .map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.bytes_into({component}/{phys}:{})", part.role),
                    detail: e.to_string(),
                })?;
            let src_dt = match &part.dtype {
                CozyDtype::F32 => DType::F32,
                CozyDtype::BF16 => DType::Bf16,
                CozyDtype::F16 => DType::Fp16,
                other => {
                    return Err(ExecError::Backend {
                        context: format!("{phys}:{}", part.role),
                        detail: format!("unsupported quantized scale dtype {other:?}"),
                    });
                }
            };
            let widened = if src_dt == DType::F32 {
                raw
            } else {
                let vals = decode_f32_slice(&raw, src_dt).map_err(|e| ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::F32).map_err(|e| ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: e.to_string(),
                })?
            };
            if widened.len() != dst_len {
                return Err(ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: format!(
                        "widened scale length {} != expected {dst_len}",
                        widened.len()
                    ),
                });
            }
            out[off..off + dst_len].copy_from_slice(&widened);
        } else if (encoding, part_spec.role) == (WeightEncoding::NvFp4, "scale") {
            let refuse = |detail: String| ExecError::Backend { context: format!("{phys}:{}", part.role), detail };
            let &[n, k] = shape else { return Err(refuse(format!("an NVFP4 weight of {shape:?}"))) };
            let mut raw = vec![0u8; usize::try_from(part.length).map_err(|e| refuse(e.to_string()))?];
            checkpoint.bytes_into(&part.at(), &mut raw).map_err(|e| refuse(e.to_string()))?;
            strassen::exec::graph::nvfp4_scales_in_order(&raw, n, k, &mut out[off..off + dst_len]).map_err(refuse)?;
        } else {
            if part.length != part_spec.bytes {
                return Err(ExecError::Backend {
                    context: format!("{phys}:{}", part.role),
                    detail: format!(
                        "part length {} != expected {}",
                        part.length, part_spec.bytes
                    ),
                });
            }
            checkpoint
                .bytes_into(&part.at(), &mut out[off..off + dst_len])
                .map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.bytes_into({component}/{phys}:{})", part.role),
                    detail: e.to_string(),
                })?;
        }
    }
    Ok(out)
}

impl WeightByteSource for Fibo2WeightSource {
    fn serves_packed_encoding(&self, encoding: WeightEncoding) -> bool {
        matches!(
            encoding,
            WeightEncoding::Int8 | WeightEncoding::Fp8 | WeightEncoding::NvFp4
        )
    }

    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let (base_bytes, encoding) = match &self.base {
            BaseWeightStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let entry = key_map.get(key).ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                if matches!(
                    entry.encoding,
                    WeightEncoding::Int8 | WeightEncoding::Fp8 | WeightEncoding::NvFp4
                ) {
                    let packed = pack_fibo2_encoded_tensor_bytes(
                        checkpoint,
                        component,
                        &entry.phys_key,
                        entry.encoding,
                        &entry.shape,
                    )?;
                    (packed, entry.encoding)
                } else {
                    let raw = checkpoint
                        .read(component, &entry.phys_key)
                        .map_err(|e| ExecError::Backend {
                            context: format!("checkpoint.read({component}/{})", entry.phys_key),
                            detail: e.to_string(),
                        })?;
                    let src_dtype = match &entry.src_dtype {
                        CozyDtype::BF16 => DType::Bf16,
                        CozyDtype::F16 => DType::Fp16,
                        CozyDtype::F32 => DType::F32,
                        other => {
                            return Err(ExecError::Backend {
                                context: entry.phys_key.clone(),
                                detail: format!("unsupported Fibo 2.0 weight dtype {other:?}"),
                            });
                        }
                    };
                    let bytes = if src_dtype == self.target_dtype {
                        raw
                    } else {
                        let vals = decode_f32_slice(&raw, src_dtype).map_err(|e| {
                            ExecError::Backend {
                                context: entry.phys_key.clone(),
                                detail: e.to_string(),
                            }
                        })?;
                        encode_f32_slice(&vals, self.target_dtype).map_err(|e| {
                            ExecError::Backend {
                                context: entry.phys_key.clone(),
                                detail: e.to_string(),
                            }
                        })?
                    };
                    (bytes, entry.encoding)
                }
            }
            BaseWeightStore::Memory(map) => {
                let bytes = map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                let enc = match self.target_dtype {
                    DType::Bf16 => WeightEncoding::Bf16,
                    DType::Fp16 => WeightEncoding::F16,
                    DType::F32 => WeightEncoding::F32,
                    other => {
                        return Err(ExecError::Backend {
                            context: key.to_owned(),
                            detail: format!("unsupported Fibo 2.0 target dtype {other}"),
                        });
                    }
                };
                (bytes, enc)
            }
        };
        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(base_bytes);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(base_bytes);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_bytes);
        }
        let dtype = match encoding {
            WeightEncoding::Bf16 => DType::Bf16,
            WeightEncoding::F16 => DType::Fp16,
            WeightEncoding::F32 => DType::F32,
            other => {
                return Err(ExecError::Backend {
                    context: key.to_owned(),
                    detail: format!(
                        "unsupported host LoRA overlay on quantized Fibo 2.0 encoding {other}"
                    ),
                });
            }
        };
        apply_lora_deltas_bytes(&base_bytes, dtype, &deltas)
    }
}

fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "lora decode".into(),
        detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 = (0..rank)
                        .map(|r| d.up[o * rank + r] * d.down[r * in_f + i])
                        .sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f {
                    w[row + i] += d.strength * (v_row[i] * inv - w[row + i]);
                }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 {
                        continue;
                    }
                    for i in 0..in_f {
                        w[row + i] += u * d.down[r * in_f + i];
                    }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "lora encode".into(),
        detail: e.to_string(),
    })
}

fn resolver_and_key_map_from_checkpoint(
    ckpt: &Checkpoint,
    component_name: &str,
    target_dtype: DType,
) -> Result<(MemoryWeightResolver, BTreeMap<String, Fibo2CheckpointWeight>)> {
    let comp = ckpt
        .component(component_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let dense_enc = match target_dtype {
        DType::Bf16 => WeightEncoding::Bf16,
        DType::Fp16 => WeightEncoding::F16,
        DType::F32 => WeightEncoding::F32,
        other => {
            return Err(ModelError::Weights(format!(
                "unsupported Fibo 2.0 target dtype {other}"
            )));
        }
    };
    let mut resolver = MemoryWeightResolver::new();
    let mut key_map = BTreeMap::new();
    for t in &comp.tensors {
        let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
        let layout =
            ExecLayout::validate_canonical(t).map_err(|e| ModelError::Weights(e.to_string()))?;
        let enc = match layout {
            ExecLayout::Plain(CozyDtype::F32 | CozyDtype::F16 | CozyDtype::BF16) => dense_enc,
            ExecLayout::Plain(_) => continue,
            ExecLayout::Int8ConvRot => WeightEncoding::Int8,
            ExecLayout::Fp8Rowwise => WeightEncoding::Fp8,
            ExecLayout::Nvfp4 => WeightEncoding::NvFp4,
            other => {
                return Err(ModelError::Weights(format!(
                    "Fibo 2.0 tensor {:?}: canonical layout {other:?} has no native Strassen exec WeightEncoding",
                    t.key
                )));
            }
        };
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        resolver
            .insert_shaped("model", &canon, shape.clone(), enc)
            .map_err(map_author_err)?;
        key_map.insert(
            canon,
            Fibo2CheckpointWeight {
                phys_key: t.key.clone(),
                src_dtype: t.dtype.clone(),
                encoding: enc,
                shape,
            },
        );
    }
    Ok((resolver, key_map))
}

fn convert_bf16_bytes_to_dtype(bf16_bytes: &[u8], dtype: DType) -> Result<Vec<u8>> {
    if dtype == DType::Bf16 {
        return Ok(bf16_bytes.to_vec());
    }
    let vals = decode_f32_slice(bf16_bytes, DType::Bf16).map_err(map_author_err)?;
    encode_f32_slice(&vals, dtype).map_err(map_author_err)
}

fn pad_bundle_bytes(raw_bytes: &[u8], actual_len: usize, target_len: usize, cap_feat_dim: usize, dtype: DType) -> Vec<u8> {
    if target_len <= actual_len {
        return raw_bytes.to_vec();
    }
    let elem_bytes = match dtype {
        DType::F32 => 4usize,
        _ => 2usize,
    };
    let mut padded = vec![0u8; target_len * cap_feat_dim * elem_bytes];
    padded[..raw_bytes.len()].copy_from_slice(raw_bytes);
    padded
}

fn encode_inj_bias_f32_bytes(actual_len: usize, bucket_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bucket_len * 4);
    for i in 0..bucket_len {
        let v = if i < actual_len {
            0.0_f32
        } else {
            FIBO2_TEXT_PAD_LOGIT_BIAS
        };
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn map_author_err(e: AuthorError) -> ModelError {
    ModelError::Execution(format!("strassen::author error: {e}"))
}

fn map_plan_err(e: PlanError) -> ModelError {
    ModelError::Execution(format!("strassen::exec plan error: {e}"))
}

fn map_exec_err(e: ExecError) -> ModelError {
    ModelError::Execution(format!("strassen::exec error: {e}"))
}

fn build_hardware_budget(ctx: &RunCtx<'_>, steps: usize) -> HardwareBudget {
    let vram_cap_bytes = ctx
        .invoke_meta()
        .vram_cap_bytes
        .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|b| *b));
    let usable_vram_bytes = ctx
        .weights()
        .resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY)
        .map(|b| *b)
        .or_else(|| ctx.engine().mem_info().map(|(_used, total)| total))
        .unwrap_or(16 * 1024 * 1024 * 1024);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: steps.max(1),
        block_compute_ms_hint: 5.0,
    }
}

fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) =
                    OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

// ============================================================================
// Warm `Fibo2Session` (`ModelSession` on `strassen::author` + `CudaExecBackend`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PlanCacheKey {
    Perceiver {
        text_len: usize,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    Step {
        spec: Fibo2StepSpec,
        dtype: DType,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GistCacheKey {
    lora_epoch: u64,
    dtype: DType,
    text_len: usize,
    bundle_0_sha256: String,
}

const FIBO2_GIST_CACHE_CAPACITY: usize = 8;

/// Prepared prompt conditioning for `strassen::author` step execution (Perceiver gist +
/// optionally 128-token bucket-padded injection bundles + exact additive logit bias).
struct PreparedAuthorText {
    gist_bytes: Vec<u8>,
    num_gist_tokens: usize,
    inj_text_len: usize,
    inj_bundles: Vec<Vec<u8>>,
    inj_bias_bytes: Option<Vec<u8>>,
}

/// Warm GPU/CPU session for Bria Fibo 2.0 (Dev & Edit Turbo) and RMBG 3.0 on `strassen::author`
/// + `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field declaration order ensures `backend` and cached plans drop before `engine`.
pub struct Fibo2Session {
    config: Fibo2Config,
    activation_dtype: DType,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    plan_cache: HashMap<PlanCacheKey, (OpGraph, PlanLadder)>,
    step_plan_hits: u64,
    step_plan_misses: u64,
    gist_cache: Vec<(GistCacheKey, Vec<u8>)>,
    bundle_cache: Fibo2BundleCache,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    lora_epoch: u64,
    token_bucketing_enabled: bool,
    vae: Option<Arc<Flux2Vae>>,
    vae_engine: Option<Arc<Engine>>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    engine: Arc<Engine>,
}

impl Fibo2Session {
    /// Construct a warm synthetic Fibo 2.0 session for deterministic offline & parity testing.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: Fibo2Config,
        seed: u64,
        dtype: DType,
        enable_cuda_graphs: bool,
    ) -> Result<Self> {
        config.validate()?;
        let enc = match dtype {
            DType::F32 => WeightEncoding::F32,
            DType::Bf16 => WeightEncoding::Bf16,
            DType::Fp16 => WeightEncoding::F16,
            other => {
                return Err(ModelError::Weights(format!(
                    "Fibo2Session::synthetic unsupported dtype {other}"
                )));
            }
        };
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs,
                oom_limit_bytes: None,
            },
        );
        let mut resolver = MemoryWeightResolver::new();
        let mut base = BTreeMap::new();
        for (idx, exp) in derive_manifest_from_author_forward(&config)?
            .0
            .into_iter()
            .enumerate()
        {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let numel: usize = shape.iter().product();
            let vals = synthetic_tensor_values(&exp.key, idx, numel, seed);
            resolver
                .insert_shaped("model", &exp.key, shape, enc)
                .map_err(map_author_err)?;
            let bytes = encode_f32_slice(&vals, dtype).map_err(map_author_err)?;
            base.insert(exp.key, bytes);
        }
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        backend.bind_weight_source(Arc::new(Fibo2WeightSource {
            base: BaseWeightStore::Memory(base),
            target_dtype: dtype,
            loras: Arc::clone(&loras),
        }));

        Ok(Self {
            config,
            activation_dtype: dtype,
            resolver,
            backend,
            plan_cache: HashMap::new(),
            step_plan_hits: 0,
            step_plan_misses: 0,
            gist_cache: Vec::new(),
            bundle_cache: Fibo2BundleCache::default(),
            loras,
            lora_epoch: 0,
            token_bucketing_enabled: true,
            vae: None,
            vae_engine: None,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        })
    }

    /// Attach a `Flux2Vae` directly (used by offline unit tests).
    pub fn with_vae(mut self, vae: Arc<Flux2Vae>) -> Self {
        self.vae = Some(vae);
        self.vae_engine = Some(Arc::clone(&self.engine));
        self
    }

    /// Enable or disable exact-masked 128-token bucketing for sparse cross-injection bundles.
    pub fn with_token_bucketing(mut self, enabled: bool) -> Self {
        if self.token_bucketing_enabled != enabled {
            self.token_bucketing_enabled = enabled;
            self.plan_cache.clear();
            self.step_plan_hits = 0;
            self.step_plan_misses = 0;
        }
        self
    }

    /// Number of compiled `(OpGraph, PlanLadder)` entries currently cached in this session.
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }

    /// Number of warm step-plan cache hits across denoising calls.
    pub fn step_plan_hits(&self) -> u64 {
        self.step_plan_hits
    }

    /// Number of cold step-plan compilations across denoising calls.
    pub fn step_plan_misses(&self) -> u64 {
        self.step_plan_misses
    }

    /// Inspect the underlying [`CudaExecBackend`] (for stats & residency telemetry).
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    /// Mutably inspect the underlying [`CudaExecBackend`].
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    /// Architectural config of this session.
    pub fn config(&self) -> &Fibo2Config {
        &self.config
    }

    fn ensure_vae(&mut self, weights: &WeightSlots) -> Result<()> {
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            self.vae = Some(Arc::clone(&handle.vae));
            self.vae_engine = Some(Arc::clone(&handle.engine));
            return Ok(());
        }
        if self.vae.is_some() {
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
        self.vae = Some(vae);
        self.vae_engine = Some(Arc::clone(&self.engine));
        Ok(())
    }

    fn run_plan_inputs(
        &mut self,
        key: PlanCacheKey,
        hw_budget: &HardwareBudget,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        let is_step = matches!(key, PlanCacheKey::Step { .. });
        if self.plan_cache.contains_key(&key) {
            if is_step {
                self.step_plan_hits += 1;
            }
        } else {
            if is_step {
                self.step_plan_misses += 1;
            }
            let graph = match &key {
                PlanCacheKey::Perceiver {
                    text_len, dtype, ..
                } => record_fibo2_perceiver_graph(&self.config, *text_len, *dtype, &self.resolver),
                PlanCacheKey::Step { spec, dtype, .. } => {
                    record_fibo2_step_graph(&self.config, spec, *dtype, &self.resolver)
                }
            }
            .map_err(map_author_err)?;
            let ladder = compile_plan_ladder(&graph, self.backend.target(), hw_budget)
                .map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (exec_out, receipt) =
            execute_plan_with_stepdown(&mut self.backend, graph, ladder, &input_map)
                .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((exec_out, output_ids))
    }

    fn prepare_author_text(
        &mut self,
        bundles: &Fibo2TextBundles,
        hw_budget: &HardwareBudget,
    ) -> Result<PreparedAuthorText> {
        bundles.validate()?;
        let dtype = self.activation_dtype;
        let text_len = bundles.seq_len;
        let num_gist = compute_gist_count(
            text_len,
            self.config.min_num_gist_tokens,
            self.config.max_num_gist_tokens,
            self.config.gist_step,
            self.config.gist_min_text_len,
            self.config.gist_max_text_len,
        );

        let b0_bytes = convert_bf16_bytes_to_dtype(&bundles.bundles_bf16[0], dtype)?;
        let cache_key = GistCacheKey {
            lora_epoch: self.lora_epoch,
            dtype,
            text_len,
            bundle_0_sha256: hex_digest(&b0_bytes),
        };
        let gist_bytes = if let Some(pos) = self.gist_cache.iter().position(|(k, _)| *k == cache_key)
        {
            let entry = self.gist_cache.remove(pos);
            let cloned = entry.1.clone();
            self.gist_cache.push(entry);
            cloned
        } else {
            let plan_key = PlanCacheKey::Perceiver {
                text_len,
                dtype,
                usable_vram_bytes: hw_budget.usable_vram_bytes,
                vram_cap_bytes: hw_budget.vram_cap_bytes,
            };
            let (out, ids) = self.run_plan_inputs(plan_key, hw_budget, vec![b0_bytes])?;
            let gist = out.outputs[&ids[0]].clone();
            if self.gist_cache.len() >= FIBO2_GIST_CACHE_CAPACITY {
                self.gist_cache.remove(0);
            }
            self.gist_cache.push((cache_key, gist.clone()));
            gist
        };

        let bucket_len = self
            .token_bucketing_enabled
            .then(|| bucket_fibo2_text_len(text_len));
        let inj_text_len = bucket_len.unwrap_or(text_len);
        let n_inj = self.config.injection_layer_ids.len();
        let mut inj_bundles = Vec::with_capacity(n_inj);
        for k in 0..n_inj {
            let raw = convert_bf16_bytes_to_dtype(&bundles.bundles_bf16[k + 1], dtype)?;
            inj_bundles.push(pad_bundle_bytes(
                &raw,
                text_len,
                inj_text_len,
                self.config.cap_feat_dim,
                dtype,
            ));
        }
        let inj_bias_bytes = bucket_len.map(|bl| encode_inj_bias_f32_bytes(text_len, bl));

        Ok(PreparedAuthorText {
            gist_bytes,
            num_gist_tokens: num_gist,
            inj_text_len,
            inj_bundles,
            inj_bias_bytes,
        })
    }

    fn encode_reference_crops(&self, crops: &[RgbImage]) -> Result<Vec<Fibo2ContextLatent>> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            ModelError::Weights("Fibo2Session::encode_reference_crops requires a loaded Flux2Vae".into())
        })?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let ctx = StepCtx::with_engine(Arc::clone(vae_engine), 128 * 1024 * 1024)?;
        let mut out = Vec::with_capacity(crops.len());
        for crop in crops {
            ctx.begin_step();
            let (tokens_bf16, rows, cols) = vae.encode_rgb8_to_tokens(
                &ctx,
                &crop.data,
                crop.width as u32,
                crop.height as u32,
            )?;
            out.push(Fibo2ContextLatent {
                tokens_bf16,
                rows: rows as usize,
                cols: cols as usize,
            });
        }
        Ok(out)
    }

    fn decode_latents_to_rgb8(
        &self,
        latents_f32: &[f32],
        rows: usize,
        cols: usize,
        tile_config: VaeTileConfig,
    ) -> Result<DecodedFlux2Image> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            ModelError::Weights("Fibo2Session::decode_latents_to_rgb8 requires a loaded Flux2Vae".into())
        })?;
        let tokens_bf16 = f32_to_bf16_bytes(latents_f32);
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let ctx = StepCtx::with_engine(Arc::clone(vae_engine), 128 * 1024 * 1024)?;
        ctx.begin_step();
        Ok(vae.decode_tokens_to_rgb8(&ctx, &tokens_bf16, rows as u32, cols as u32, tile_config)?)
    }

    fn encode_rgba8_to_tokens_tiled_f32(
        &self,
        rgba8: &[u8],
        width: u32,
        height: u32,
        tile_config: VaeTileConfig,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            ModelError::Weights(
                "Fibo2Session::encode_rgba8_to_tokens_tiled_f32 requires a loaded Flux2Vae".into(),
            )
        })?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let ctx = StepCtx::with_engine(Arc::clone(vae_engine), 128 * 1024 * 1024)?;
        ctx.begin_step();
        let (tokens_bf16, rows, cols) =
            vae.encode_rgba8_to_tokens_tiled(&ctx, rgba8, width, height, tile_config)?;
        Ok((bf16_bytes_to_f32(&tokens_bf16), rows as usize, cols as usize))
    }

    /// Run Fibo 2.0's `FlowMatchEulerDiscreteScheduler` denoising loop directly over packed FP32
    /// tokens using `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`.
    pub fn denoise_tokens<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(ModelError::InvalidInput(format!(
                "Fibo2Session dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let img_tokens =
            ((params.height / FIBO2_PIXEL_STRIDE) * (params.width / FIBO2_PIXEL_STRIDE)) as usize;
        let sigmas = fibo2_sigmas_with_terminal(params.steps, img_tokens);
        let hw_budget = HardwareBudget {
            usable_vram_bytes: self
                .engine
                .mem_info()
                .map(|(_, total)| total)
                .unwrap_or(16 * 1024 * 1024 * 1024),
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: params.steps.max(1),
            block_compute_ms_hint: 5.0,
        };
        let mut hooks = Fibo2DenoiseHooks::default();
        self.denoise_with_schedule_and_hooks(
            params,
            cond,
            initial_latents_f32,
            &sigmas,
            None,
            None,
            &hw_budget,
            &mut hooks,
            on_step,
            is_cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_with_schedule_and_hooks<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        mut latents_f32: Vec<f32>,
        sigmas: &[f64],
        rope_base_grid: Option<(usize, usize)>,
        hiflow_anchor: Option<(&[f32], Fibo2HiFlowConfig)>,
        hw_budget: &HardwareBudget,
        hooks: &mut Fibo2DenoiseHooks<'_>,
        mut on_step: F,
        mut is_cancelled: C,
    ) -> Result<Fibo2DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if sigmas.len() < 2 {
            return Err(ModelError::InvalidInput(
                "Fibo 2.0 schedule must contain at least 2 sigmas (steps + terminal)".into(),
            ));
        }
        let rows = (params.height / FIBO2_PIXEL_STRIDE) as usize;
        let cols = (params.width / FIBO2_PIXEL_STRIDE) as usize;
        let img_tokens = rows * cols;
        let patch_c = self.config.patch_channels();
        if latents_f32.len() != img_tokens * patch_c {
            return Err(ModelError::InvalidInput(format!(
                "Fibo 2.0 initial latents len ({}) != expected {} ([{rows}x{cols}, {patch_c}])",
                latents_f32.len(),
                img_tokens * patch_c
            )));
        }

        let do_cfg = params.guidance_scale > 1.0;
        if do_cfg && cond.negative.is_none() {
            return Err(ModelError::InvalidInput(
                "Fibo 2.0 guidance_scale > 1.0 requires negative prompt bundles".into(),
            ));
        }

        let dtype = self.activation_dtype;
        let ctx_grids: Vec<(usize, usize)> = cond
            .context_latents
            .iter()
            .map(|c| (c.rows, c.cols))
            .collect();
        let ctx_tokens: usize = ctx_grids.iter().map(|&(r, c)| r * c).sum();
        let ctx_bytes: Option<Vec<u8>> = if ctx_tokens > 0 {
            let mut joined = Vec::new();
            for cl in &cond.context_latents {
                let converted = convert_bf16_bytes_to_dtype(&cl.tokens_bf16, dtype)?;
                joined.extend_from_slice(&converted);
            }
            Some(joined)
        } else {
            None
        };

        let (img_cos_f32, img_sin_f32) = compute_fibo2_image_rope_tables_f32(
            &self.config,
            rows,
            cols,
            &ctx_grids,
            rope_base_grid,
        )?;
        let (img_cos_bytes, img_sin_bytes) = encode_fibo2_rope_tables_f32(&img_cos_f32, &img_sin_f32);

        let prompt_prep = self.prepare_author_text(&cond.prompt, hw_budget)?;
        let (prompt_jcos_f32, prompt_jsin_f32) = compute_fibo2_joint_rope_tables_f32(
            &self.config,
            prompt_prep.num_gist_tokens,
            rows,
            cols,
            &ctx_grids,
            rope_base_grid,
        )?;
        let (prompt_jcos, prompt_jsin) =
            encode_fibo2_rope_tables_f32(&prompt_jcos_f32, &prompt_jsin_f32);

        let base_prep = match cond.base.as_ref() {
            Some(b) => {
                let prep = self.prepare_author_text(b, hw_budget)?;
                let (jcos_f32, jsin_f32) = compute_fibo2_joint_rope_tables_f32(
                    &self.config,
                    prep.num_gist_tokens,
                    rows,
                    cols,
                    &ctx_grids,
                    rope_base_grid,
                )?;
                let (jcos, jsin) = encode_fibo2_rope_tables_f32(&jcos_f32, &jsin_f32);
                Some((prep, jcos, jsin))
            }
            None => None,
        };

        let neg_prep = if do_cfg {
            let neg_raw = cond.negative.as_ref().expect("checked");
            let prep = self.prepare_author_text(neg_raw, hw_budget)?;
            let (jcos_f32, jsin_f32) = compute_fibo2_joint_rope_tables_f32(
                &self.config,
                prep.num_gist_tokens,
                rows,
                cols,
                &ctx_grids,
                rope_base_grid,
            )?;
            let (jcos, jsin) = encode_fibo2_rope_tables_f32(&jcos_f32, &jsin_f32);
            Some((prep, jcos, jsin))
        } else {
            None
        };

        let hiflow_anchor_chw = hiflow_anchor
            .map(|(x0_hi, hf_cfg)| (tokens_to_chw_f32(x0_hi, img_tokens, patch_c), hf_cfg));

        let total_steps = sigmas.len() - 1;
        let mut steps_executed = 0usize;
        let mut cancelled = false;
        let _yield_guard = hooks.yield_gate.map(|g| g.enter_loop());

        for step_idx in 0..total_steps {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let sigma = sigmas[step_idx];
            let next_sigma = sigmas[step_idx + 1];
            let dt = (next_sigma - sigma) as f32;

            let use_base = base_prep.is_some() && sigma > params.text_images_max_noise_level;
            let (active_cond, active_jcos, active_jsin) = if use_base {
                let (p, c, s) = base_prep.as_ref().expect("checked");
                (p, c, s)
            } else {
                (&prompt_prep, &prompt_jcos, &prompt_jsin)
            };

            let spec = Fibo2StepSpec {
                img_tokens,
                ctx_tokens,
                cond_gist_tokens: active_cond.num_gist_tokens,
                cond_inj_text_len: active_cond.inj_text_len,
                cond_has_inj_bias: active_cond.inj_bias_bytes.is_some(),
                do_cfg,
                neg_gist_tokens: neg_prep.as_ref().map_or(0, |(p, _, _)| p.num_gist_tokens),
                neg_inj_text_len: neg_prep.as_ref().map_or(0, |(p, _, _)| p.inj_text_len),
                neg_has_inj_bias: neg_prep
                    .as_ref()
                    .is_some_and(|(p, _, _)| p.inj_bias_bytes.is_some()),
            };

            let lat_bytes = encode_f32_slice(&latents_f32, dtype).map_err(map_author_err)?;
            let t_pair_bytes =
                fibo2_timestep_sinusoidal_pair_bytes(sigma as f32, self.config.t_scale, dtype)?;

            let mut ordered = Vec::with_capacity(24);
            ordered.push(lat_bytes);
            ordered.push(t_pair_bytes);
            ordered.push(img_cos_bytes.clone());
            ordered.push(img_sin_bytes.clone());
            ordered.push(active_cond.gist_bytes.clone());
            ordered.push(active_jcos.clone());
            ordered.push(active_jsin.clone());
            for b in &active_cond.inj_bundles {
                ordered.push(b.clone());
            }
            if let Some(ref cb) = ctx_bytes {
                ordered.push(cb.clone());
            }
            if let Some(ref bias) = active_cond.inj_bias_bytes {
                ordered.push(bias.clone());
            }
            if let Some((neg_p, neg_c, neg_s)) = neg_prep.as_ref() {
                ordered.push(neg_p.gist_bytes.clone());
                ordered.push(neg_c.clone());
                ordered.push(neg_s.clone());
                for b in &neg_p.inj_bundles {
                    ordered.push(b.clone());
                }
                if let Some(ref nb) = neg_p.inj_bias_bytes {
                    ordered.push(nb.clone());
                }
            }

            let key = PlanCacheKey::Step {
                spec,
                dtype,
                usable_vram_bytes: hw_budget.usable_vram_bytes,
                vram_cap_bytes: hw_budget.vram_cap_bytes,
            };
            let (out, ids) = self.run_plan_inputs(key, hw_budget, ordered)?;
            let v_cond = decode_f32_slice(&out.outputs[&ids[0]], dtype).map_err(map_author_err)?;
            let v_uncond = if do_cfg {
                Some(decode_f32_slice(&out.outputs[&ids[1]], dtype).map_err(map_author_err)?)
            } else {
                None
            };

            let v_blended = if let Some(ref vu) = v_uncond {
                let g = params.guidance_scale;
                v_cond
                    .iter()
                    .zip(vu.iter())
                    .map(|(&c, &u)| u + g * (c - u))
                    .collect::<Vec<_>>()
            } else {
                v_cond.clone()
            };

            if step_idx == 0
                && let Some(tap_v0) = hooks.on_step0_velocity.as_deref_mut()
            {
                tap_v0(v_blended.clone(), img_tokens, patch_c);
            }

            let active_hiflow = hiflow_anchor_chw.as_ref().and_then(|(anchor_chw, hf_cfg)| {
                let (lambda, beta_hf) = hf_cfg.weights_at(sigma);
                (lambda > 0.0 || beta_hf > 0.0).then_some((anchor_chw.as_slice(), lambda, beta_hf))
            });
            if let Some((anchor_chw, lambda, beta_hf)) = active_hiflow {
                let v_hi_chw = tokens_to_chw_f32(&v_blended, img_tokens, patch_c);
                let z_t_chw = tokens_to_chw_f32(&latents_f32, img_tokens, patch_c);
                let v_guided_chw = hiflow_guide_velocity_host_f32(
                    &v_hi_chw,
                    &z_t_chw,
                    anchor_chw,
                    patch_c,
                    rows,
                    cols,
                    sigma,
                    lambda,
                    beta_hf,
                );
                for pos in 0..img_tokens {
                    let base = pos * patch_c;
                    for c in 0..patch_c {
                        latents_f32[base + c] += dt * v_guided_chw[c * img_tokens + pos];
                    }
                }
            } else {
                fibo2_cfg_euler_step_f32(
                    &mut latents_f32,
                    &v_cond,
                    v_uncond.as_deref(),
                    params.guidance_scale,
                    dt,
                )?;
            }

            steps_executed += 1;
            on_step(steps_executed, total_steps);

            if steps_executed < total_steps
                && let Some(gate) = hooks.yield_gate
            {
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    hooks.cancel_flag,
                    &mut self.backend,
                    |b| {
                        b.drain_and_release_ephemeral();
                        Ok(0)
                    },
                    |_| Ok(()),
                )?;
            }
        }

        if let Some(tap_lat) = hooks.on_final_latents.as_deref_mut() {
            tap_lat(&latents_f32, img_tokens, patch_c);
        }

        Ok(Fibo2DenoiseOutput {
            latents_f32,
            rows,
            cols,
            steps_executed,
            cancelled,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_rgba8_with_hooks<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        hw_budget: &HardwareBudget,
        tile_config: VaeTileConfig,
        hooks: &mut Fibo2DenoiseHooks<'_>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(ModelError::InvalidInput(format!(
                "Fibo2 dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let img_tokens =
            ((params.height / FIBO2_PIXEL_STRIDE) * (params.width / FIBO2_PIXEL_STRIDE)) as usize;
        let sigmas = fibo2_sigmas_with_terminal(params.steps, img_tokens);
        let denoise = self.denoise_with_schedule_and_hooks(
            params,
            cond,
            initial_latents_f32,
            &sigmas,
            None,
            None,
            hw_budget,
            hooks,
            on_step,
            is_cancelled,
        )?;
        if denoise.cancelled {
            return Ok(Fibo2GenerateOutput::cancelled(params, denoise.steps_executed));
        }
        let image =
            self.decode_latents_to_rgb8(&denoise.latents_f32, denoise.rows, denoise.cols, tile_config)?;
        Ok(Fibo2GenerateOutput {
            image,
            png_bytes: Vec::new(),
            steps_executed: denoise.steps_executed,
            cancelled: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_hires_rgba8_with_hooks<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        turbo: bool,
        base_dims: Option<(u32, u32)>,
        cond: &Fibo2DenoiseConditioning,
        pass1_initial_latents_f32: Vec<f32>,
        hw_budget: &HardwareBudget,
        tile_config: VaeTileConfig,
        hooks: &mut Fibo2DenoiseHooks<'_>,
        mut on_progress: F,
        mut is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(&str, usize, usize),
        C: FnMut() -> bool,
    {
        if self.vae.is_none() {
            return Err(ModelError::Weights(
                "Fibo2 hires generation requires a loaded Flux2Vae".into(),
            ));
        }
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(ModelError::InvalidInput(format!(
                "Fibo2 hires target dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let (base_w, base_h) =
            base_dims.unwrap_or_else(|| fibo2_hires_base_size(params.width, params.height));
        let base_rows = (base_h / FIBO2_PIXEL_STRIDE) as usize;
        let base_cols = (base_w / FIBO2_PIXEL_STRIDE) as usize;
        let target_rows = (params.height / FIBO2_PIXEL_STRIDE) as usize;
        let target_cols = (params.width / FIBO2_PIXEL_STRIDE) as usize;

        // Pass 1: native 1 MP generation with unmodified RoPE.
        let pass1_params = Fibo2GenerateParams {
            width: base_w,
            height: base_h,
            ..params.clone()
        };
        let pass1_steps = pass1_params.steps.max(1);
        if !is_cancelled() {
            on_progress("denoising (1 MP)", 0, pass1_steps);
        }
        let pass1_sigmas = fibo2_sigmas_with_terminal(pass1_params.steps, base_rows * base_cols);
        let mut pass1_hooks = Fibo2DenoiseHooks {
            yield_gate: hooks.yield_gate,
            cancel_flag: hooks.cancel_flag,
            on_step0_velocity: hooks.on_step0_velocity.take(),
            on_final_latents: None,
        };
        let pass1 = self.denoise_with_schedule_and_hooks(
            &pass1_params,
            cond,
            pass1_initial_latents_f32,
            &pass1_sigmas,
            None,
            None,
            hw_budget,
            &mut pass1_hooks,
            |step, total| on_progress("denoising (1 MP)", step, total),
            &mut is_cancelled,
        )?;
        if pass1.cancelled || is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, pass1.steps_executed));
        }

        // Pixel-space transition: 1 MP VAE decode -> Lanczos-3 upscale -> tiled VAE encode.
        on_progress("upscaling", 0, 0);
        let pass1_img =
            self.decode_latents_to_rgb8(&pass1.latents_f32, pass1.rows, pass1.cols, tile_config)?;
        if is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, pass1.steps_executed));
        }
        let pass1_rgb = pass1_img.to_rgb8();
        let upscaled_rgb8 = resize_lanczos3_rgb8(
            &pass1_rgb,
            pass1_img.width as usize,
            pass1_img.height as usize,
            params.width as usize,
            params.height as usize,
            RoundingMode::TiesToEven,
        )
        .map_err(|e| Error::Media(format!("Fibo2 hires Lanczos-3 upscale failed: {e}")))?;
        let upscaled_rgba8 = if pass1_img.has_transparency() {
            let alpha_src: Vec<u8> = pass1_img
                .rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[3])
                .collect();
            let alpha_up = resize_lanczos3_plane_u8(
                &alpha_src,
                pass1_img.width as usize,
                pass1_img.height as usize,
                params.width as usize,
                params.height as usize,
                RoundingMode::TiesToEven,
            )
            .map_err(|e| Error::Media(format!("Fibo2 hires alpha Lanczos-3 upscale failed: {e}")))?;
            let mut out = Vec::with_capacity(alpha_up.len() * 4);
            for (rgb_px, a) in upscaled_rgb8.as_chunks::<3>().0.iter().zip(alpha_up) {
                out.extend_from_slice(&[rgb_px[0], rgb_px[1], rgb_px[2], a]);
            }
            out
        } else {
            strassen_media::image::rgb8_to_rgba8(&upscaled_rgb8)
        };
        let (x_0_hi, enc_rows, enc_cols) = self.encode_rgba8_to_tokens_tiled_f32(
            &upscaled_rgba8,
            params.width,
            params.height,
            tile_config,
        )?;
        if enc_rows != target_rows || enc_cols != target_cols {
            return Err(ModelError::Execution(format!(
                "Fibo2 hires encoded token grid ({enc_rows}x{enc_cols}) != target ({target_rows}x{target_cols})"
            )));
        }
        if is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, pass1.steps_executed));
        }

        // Pass 2: high-res refinement with NTK-by-parts RoPE, inverse-exp-shift schedule & HiFlow-Lite.
        let plan =
            fibo2_hires_pass2_plan(params.width, params.height, turbo, params.guidance_scale);
        let pass2_seed = params.seed ^ FIBO2_HIRES_PASS2_SEED_SALT;
        let eps = Noise::torch_cpu(pass2_seed).randn_f32(x_0_hi.len());
        let keep = (1.0 - plan.t_start) as f32;
        let add = plan.t_start as f32;
        let pass2_init_f32: Vec<f32> = x_0_hi
            .iter()
            .zip(eps.iter())
            .map(|(&x0, &e)| keep * x0 + add * e)
            .collect();

        let pass2_params = Fibo2GenerateParams {
            width: params.width,
            height: params.height,
            steps: plan.refine_steps,
            guidance_scale: plan.guidance_scale,
            seed: pass2_seed,
            text_images_max_noise_level: params.text_images_max_noise_level,
        };
        on_progress("refining", 0, plan.refine_steps);
        let mut pass2_hooks = Fibo2DenoiseHooks {
            yield_gate: hooks.yield_gate,
            cancel_flag: hooks.cancel_flag,
            on_step0_velocity: None,
            on_final_latents: hooks.on_final_latents.take(),
        };
        let pass2 = self.denoise_with_schedule_and_hooks(
            &pass2_params,
            cond,
            pass2_init_f32,
            &plan.sigmas,
            Some((base_rows, base_cols)),
            Some((&x_0_hi, plan.hiflow)),
            hw_budget,
            &mut pass2_hooks,
            |step, total| on_progress("refining", step, total),
            &mut is_cancelled,
        )?;
        let total_steps_executed = pass1.steps_executed + pass2.steps_executed;
        if pass2.cancelled || is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, total_steps_executed));
        }

        let image =
            self.decode_latents_to_rgb8(&pass2.latents_f32, pass2.rows, pass2.cols, tile_config)?;
        Ok(Fibo2GenerateOutput {
            image,
            png_bytes: Vec::new(),
            steps_executed: total_steps_executed,
            cancelled: false,
        })
    }
}

impl ModelSession for Fibo2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some(ref vae_engine) = self.vae_engine
            && !Arc::ptr_eq(vae_engine, &self.engine)
        {
            out.push(Arc::clone(vae_engine));
        }
        out
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.gist_cache.clear();
        self.backend.drain_and_release_ephemeral();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.bundle_cache.clear();
        self.gist_cache.clear();
        self.vae = None;
        self.vae_engine = None;
        self.backend.drain_and_release_ephemeral();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Fibo2Plugin (`ModelPlugin` Thin Adapter)
// ============================================================================

/// Strassen v1 [`ModelPlugin`] implementation for `_/fibo-2` (and companion `_/rmbg-3`).
#[derive(Debug, Clone)]
pub struct Fibo2Plugin {
    use_graphs: bool,
}

impl Default for Fibo2Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Fibo2Plugin {
    pub fn new() -> Self {
        Self { use_graphs: true }
    }

    pub fn with_graphs(mut self, use_graphs: bool) -> Self {
        self.use_graphs = use_graphs;
        self
    }

    pub(crate) fn sample_noise_f32(seed: u64, count: usize) -> Vec<f32> {
        Noise::torch_cpu(seed).randn_f32(count)
    }

    fn encode_fibo2_bundles(
        ctx: &mut RunCtx<'_>,
        prompt: &str,
        images: Vec<TextEncodeRgbImage>,
        layer_dim: usize,
        tap_text_hidden: bool,
        emit_cold_boot_stages: bool,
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
            if emit_cold_boot_stages {
                ctx.set_stage("encoding prompt");
            }
            return Ok(cached);
        }

        let expected_15_dim = FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len() * layer_dim;
        let te_req = fibo2_text_encode_request(prompt, images, Some(expected_15_dim));
        let out = if emit_cold_boot_stages {
            ctx.set_stage("loading text encoder");
            let mut saw_encoding_stage = false;
            let (out, _) = {
                let (te, sink) = ctx.text_encoder_and_sink_mut();
                te.encode_with_tags_and_stage(&te_req, &mut |stage| {
                    if stage == "encoding prompt" {
                        saw_encoding_stage = true;
                    }
                    sink.on_stage(stage);
                })?
            };
            if !saw_encoding_stage {
                ctx.set_stage("encoding prompt");
            }
            out
        } else {
            ctx.text_encoder().encode(&te_req)?
        };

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
        let ctx_loras = Arc::clone(ctx.loras());
        let (cap_feat_dim, patch_c) = {
            let weights = ctx.weights().clone();
            let sess = ctx.ensure_session::<Fibo2Session>(self)?;
            sess.ensure_vae(&weights)?;
            if !ctx_loras.is_empty()
                && !Arc::ptr_eq(&*sess.loras.read().unwrap_or_else(|e| e.into_inner()), &ctx_loras)
            {
                sess.set_loras(ctx_loras)?;
            }
            sess.last_residency_modes.clear();
            sess.last_step_downs = 0;
            (sess.config.cap_feat_dim, sess.config.patch_channels())
        };
        let layer_dim = cap_feat_dim / 3;
        if layer_dim == 0 || !cap_feat_dim.is_multiple_of(3) {
            return Err(ModelError::InvalidInput(format!(
                "Fibo 2.0 cap_feat_dim ({cap_feat_dim}) must be a positive multiple of 3"
            )));
        }

        let engine = Arc::clone(ctx.engine());
        engine.set_planned_denoise_steps(Some(req.steps.max(1)));

        // 1. Decode input edit images & optional binary mask.
        let mut edit_images = Vec::with_capacity(req.references.len());
        let mut bound_refs = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(r)?;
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
        let mut unpadded_outpaint_edit = false;
        let interior_preserve =
            is_pure_outpaint(req.edit_frame, &req.prompt_text, edit_images.len());
        if (req.has_edit_target || req.edit_frame.is_some())
            && let Some(edit0) = edit_images.first_mut()
        {
            let rw = edit0.width as u32;
            let rh = edit0.height as u32;
            let effective_frame =
                resolve_effective_edit_frame(req.edit_frame, rw, rh, effective_w, effective_h);
            if effective_frame.has_outpaint() && !interior_preserve {
                unpadded_outpaint_edit = true;
                if let Some(explicit) = req.edit_frame {
                    let (ov_rgb, ov_w, ov_h) =
                        crop_edit_frame_overlap_rgb8(&edit0.data, rw, rh, &explicit)
                            .map_err(ModelError::InvalidInput)?;
                    *edit0 = RgbImage::new(ov_w as usize, ov_h as usize, ov_rgb)
                        .map_err(|e| ModelError::InvalidInput(format!("edit image: {e}")))?;
                }
            } else if !effective_frame.is_identity()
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
                paste_allowed = interior_preserve
                    && req.edit_frame.is_some()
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
        let (preprocess_w, preprocess_h) = if unpadded_outpaint_edit && edit_images.len() == 1 {
            (None, None)
        } else {
            (Some(pass1_w), Some(pass1_h))
        };
        let processor = BriaFibo2ImageProcessor::default();
        let (vae_crops, te_edit_images) = processor.preprocess(
            &edit_images,
            preprocess_w,
            preprocess_h,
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
            true,
        )?;

        let base_bundles = if has_text_images && te_edit_images.is_empty() {
            let base_prompt = prepare_t2i_prompt(&caption, Some(""));
            Some(Self::encode_fibo2_bundles(
                ctx,
                &base_prompt,
                Vec::new(),
                layer_dim,
                false,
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
            let sess = ctx.session_as_mut::<Fibo2Session>()?;
            sess.encode_reference_crops(&vae_crops)?
        };
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let cond = Fibo2DenoiseConditioning {
            prompt: prompt_bundles,
            base: base_bundles,
            negative: negative_bundles,
            context_latents,
        };

        let hw_budget = build_hardware_budget(ctx, req.steps);
        let tile_config = VaeTileConfig::for_vram(hw_budget.effective_cap_bytes());

        let pass1_rows = (pass1_h / FIBO2_PIXEL_STRIDE) as usize;
        let pass1_cols = (pass1_w / FIBO2_PIXEL_STRIDE) as usize;
        let num_images = req.num_images.max(1);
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
            let init_noise = Self::sample_noise_f32(img_seed, pass1_rows * pass1_cols * patch_c);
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
                    sess.generate_hires_rgba8_with_hooks(
                        &gen_params,
                        req.turbo,
                        Some((pass1_w, pass1_h)),
                        &cond,
                        init_noise,
                        &hw_budget,
                        tile_config,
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
                    sess.generate_rgba8_with_hooks(
                        &gen_params,
                        &cond,
                        init_noise,
                        &hw_budget,
                        tile_config,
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

            ctx.set_stage("decoding");
            let artifact = emit_rgba8_image_with_taps(
                ctx,
                &final_rgba,
                final_w,
                final_h,
                req.output_format,
                Some(img_seed),
                Some(req.prompt_text.clone()),
                false,
                ImageTaps::Every,
            )?;
            ctx.progress((img_idx as usize) + 1, num_images as usize);
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = req.prompt_text;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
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
    type Inputs = GenerateInput;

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
        let config = Fibo2Config::from_component(dit_comp)?;
        let activation_dtype = DType::Bf16;
        let (resolver, key_map) =
            resolver_and_key_map_from_checkpoint(active_dit, "transformer", activation_dtype)?;
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));

        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: self.use_graphs && engine.is_cuda(),
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(Arc::new(Fibo2WeightSource {
            base: BaseWeightStore::Checkpoint {
                checkpoint: Arc::clone(active_dit),
                component: "transformer".to_owned(),
                key_map,
            },
            target_dtype: activation_dtype,
            loras: Arc::clone(&loras),
        }));

        let mut sess = Fibo2Session {
            config,
            activation_dtype,
            resolver,
            backend,
            plan_cache: HashMap::new(),
            step_plan_hits: 0,
            step_plan_misses: 0,
            gist_cache: Vec::new(),
            bundle_cache: Fibo2BundleCache::default(),
            loras,
            lora_epoch: 0,
            token_bucketing_enabled: true,
            vae: None,
            vae_engine: None,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        };
        if let Some(handle) =
            weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY)
        {
            sess.vae = Some(Arc::clone(&handle.vae));
            sess.vae_engine = Some(Arc::clone(&handle.engine));
        }
        Ok(Box::new(sess))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let req = if is_rmbg3_request(&meta.application, entrypoint) {
            let mut data = if payload.is_null() { json!({}) } else { payload };
            strassen_model::normalize_reference_maps(&mut data);
            let inputs = RemoveBackgroundInput::from_wire_value(data)?;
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
            let mut normalized_payload = self.normalize_request(ep_name, payload)?;
            let explicit_mp_present = !normalized_payload["megapixels"].is_null();

            match ep_name {
                "generate" => {
                    let width = strassen_model::prepare::take_wire_field(
                        &mut normalized_payload,
                        "generate",
                        "width",
                        &[],
                    )?;
                    let height = strassen_model::prepare::take_wire_field(
                        &mut normalized_payload,
                        "generate",
                        "height",
                        &[],
                    )?;
                    let inputs = GenerateInput::from_wire_value(normalized_payload)?;
                    consume_generate_inputs(inputs, width, height, meta)?
                }
                "generate_turbo" => {
                    let inputs = GenerateTurboInput::from_wire_value(normalized_payload)?;
                    consume_generate_turbo_inputs(inputs, meta)?
                }
                "image" => {
                    let inputs = ImageInput::from_wire_value(normalized_payload)?;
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
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode: None,
            turbo,
            ..PreparedInvocation::new(req.entrypoint.clone(), req)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        prepared
            .request_mut::<NormalizedFibo2Request>()?
            .resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedFibo2Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut req = consume_generate_inputs(inputs, None, None, &meta)?;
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
    use strassen::diffusion::bf16_bits_to_f32;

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
            encode_only: false,
            profile: None,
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
            encode_only: false,
            profile: None,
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
        let bundles =
            assemble_fibo2_bundles_from_15_layers_f32(&data, seq_len, 15 * layer_dim, layer_dim)
                .expect("bundle assembly");
        assert_eq!(bundles.bundles_bf16[0], bundles.bundles_bf16[3]);
        let slice0: Vec<f32> = bundles.bundles_bf16[0][..layer_dim * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let mean_sq = slice0.iter().map(|v| v * v).sum::<f32>() / (layer_dim as f32);
        assert!((mean_sq - 1.0).abs() < 0.02, "expected unit RMS, got {mean_sq}");

        // 5. Default seed is `42`; initial noise is `torch_cpu(seed)`.
        assert_eq!(prep.features["seed"], json!(42));
        assert_eq!(
            Fibo2Plugin::sample_noise_f32(42, 32),
            Noise::torch_cpu(42).randn_f32(32),
            "Fibo 2.0 initial noise must be torch_cpu(seed)"
        );
    }

    #[test]
    fn fibo2_weight_source_supports_encoded_layouts_and_composed_adapter_keys() {
        use strassen::author::WeightResolver;
        use tensorfs::format::{
            Body, CHUNKS_DIR, ClassRef, Config, Encoding, GlobalScale, HEADER_PATH, Header,
            Location, Metadata, NibbleOrder, ObjectRef, Part, ScaleLayout, Tensor as CozyTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(CHUNKS_DIR)).unwrap();

        let mut chunk = vec![0u8; 32 * 1024];
        // int8.convrot [64, 64] weight + F32 scale
        let i8_w: Vec<u8> = (0..(64 * 64)).map(|i| (i % 127) as u8).collect();
        let i8_s: Vec<u8> = (0..64)
            .flat_map(|i| ((i as f32 + 1.0) * 0.125).to_le_bytes())
            .collect();
        chunk[0..4096].copy_from_slice(&i8_w);
        chunk[4096..4096 + 256].copy_from_slice(&i8_s);
        // nvfp4 [64, 64] weight + scale + scale_2
        let nv_w = vec![0x21u8; 2048];
        let nv_s = vec![0x38u8; 256];
        let nv_s2 = 2.0f32.to_le_bytes();
        chunk[8192..8192 + 2048].copy_from_slice(&nv_w);
        chunk[12288..12288 + 256].copy_from_slice(&nv_s);
        chunk[16384..16388].copy_from_slice(&nv_s2);

        let chunk_ref = ObjectRef::of(&chunk);
        std::fs::write(dir.path().join(CHUNKS_DIR).join(&chunk_ref.sha256), &chunk).unwrap();

        let adapter_asset = br#"{"adapters":[]}"#;
        let adapter_ref = ObjectRef::of(adapter_asset);
        std::fs::write(
            dir.path().join(CHUNKS_DIR).join(&adapter_ref.sha256),
            adapter_asset,
        )
        .unwrap();

        let tensors = vec![
            CozyTensor {
                key: "layers.0.attention.to_q.base_layer.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![64, 64],
                body: Body::Encoded {
                    encoding: Encoding::int8_convrot(16),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: CozyDtype::I8,
                            shape: vec![64, 64],
                            chunk: 0,
                            offset: 0,
                            length: 4096,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: CozyDtype::F32,
                            shape: vec![64],
                            chunk: 0,
                            offset: 4096,
                            length: 256,
                        },
                    ],
                },
            },
            CozyTensor {
                key: "layers.0.feed_forward.w1.base_layer.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![64, 64],
                body: Body::Encoded {
                    encoding: Encoding::nvfp4(
                        GlobalScale::Multiply,
                        NibbleOrder::LowFirst,
                        ScaleLayout::RowMajor,
                    ),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: CozyDtype::F4,
                            shape: vec![64, 64],
                            chunk: 0,
                            offset: 8192,
                            length: 2048,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: CozyDtype::F8_E4M3,
                            shape: vec![64, 4],
                            chunk: 0,
                            offset: 12288,
                            length: 256,
                        },
                        Part {
                            role: "scale_2".into(),
                            dtype: CozyDtype::F32,
                            shape: vec![1],
                            chunk: 0,
                            offset: 16384,
                            length: 4,
                        },
                    ],
                },
            },
            CozyTensor {
                key: "layers.0.attention_norm1.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 20480,
                    length: 128,
                }),
            },
        ];

        // 1. Composed adapter view (`model_adapters.json` present) canonicalizes `.base_layer.weight`
        //    and packs canonical `int8.convrot` & `nvfp4` tensors.
        let mut composed_assets = BTreeMap::new();
        composed_assets.insert(
            strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
            adapter_ref,
        );
        let composed_hdr = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![tensorfs::format::Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.35.0", "BriaFibo2Transformer2DModel"),
                config: Config::new(),
                tensors: tensors.clone(),
                assets: composed_assets,
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        std::fs::write(dir.path().join(HEADER_PATH), composed_hdr.to_cbor().unwrap()).unwrap();
        let ckpt = Arc::new(Checkpoint::folder(dir.path(), None).unwrap());
        let (resolver, key_map) =
            resolver_and_key_map_from_checkpoint(&ckpt, "transformer", DType::Bf16).unwrap();

        assert_eq!(
            resolver
                .resolve("model", "layers.0.attention.to_q.weight")
                .unwrap()
                .encoding,
            WeightEncoding::Int8
        );
        assert_eq!(
            resolver
                .resolve("model", "layers.0.feed_forward.w1.weight")
                .unwrap()
                .encoding,
            WeightEncoding::NvFp4
        );
        assert_eq!(
            resolver
                .resolve("model", "layers.0.attention_norm1.weight")
                .unwrap()
                .encoding,
            WeightEncoding::Bf16
        );

        let src = Fibo2WeightSource {
            base: BaseWeightStore::Checkpoint {
                checkpoint: Arc::clone(&ckpt),
                component: "transformer".into(),
                key_map,
            },
            target_dtype: DType::Bf16,
            loras: Arc::new(RwLock::new(LoraSet::empty_arc())),
        };
        assert!(src.serves_packed_encoding(WeightEncoding::Int8));
        assert!(src.serves_packed_encoding(WeightEncoding::Fp8));
        assert!(src.serves_packed_encoding(WeightEncoding::NvFp4));

        let q_packed = src
            .load_weight_bytes("model", "layers.0.attention.to_q.weight")
            .unwrap();
        let q_layout = WeightEncoding::Int8.quant_layout(&[64, 64]).unwrap();
        assert_eq!(q_packed.len(), q_layout.bytes as usize);
        assert_eq!(&q_packed[..4096], &i8_w);
        let scale_part = q_layout.parts().iter().find(|p| p.role == "scale").unwrap();
        assert_eq!(
            &q_packed[scale_part.offset as usize..(scale_part.offset + scale_part.bytes) as usize],
            &i8_s
        );

        let w1_packed = src
            .load_weight_bytes("model", "layers.0.feed_forward.w1.weight")
            .unwrap();
        let w1_layout = WeightEncoding::NvFp4.quant_layout(&[64, 64]).unwrap();
        assert_eq!(w1_packed.len(), w1_layout.bytes as usize);
        assert_eq!(&w1_packed[..2048], &nv_w);

        // 2. Non-composed checkpoint (without `model_adapters.json`) MUST NOT strip `.base_layer.weight`.
        let raw_hdr = Header::new(
            vec![chunk_ref],
            None,
            vec![tensorfs::format::Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.35.0", "BriaFibo2Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        std::fs::write(dir.path().join(HEADER_PATH), raw_hdr.to_cbor().unwrap()).unwrap();
        let raw_ckpt = Checkpoint::folder(dir.path(), None).unwrap();
        let (raw_resolver, _) =
            resolver_and_key_map_from_checkpoint(&raw_ckpt, "transformer", DType::Bf16).unwrap();
        assert!(!raw_resolver.contains("model", "layers.0.attention.to_q.weight"));
        assert!(raw_resolver.contains("model", "layers.0.attention.to_q.base_layer.weight"));
    }
}
