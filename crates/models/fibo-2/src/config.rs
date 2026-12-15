//! Bria Fibo 2.0 (`BriaFibo2Transformer2DModel`) configuration, checkpoint inspection,
//! 783-tensor bijective manifest verification, quantization lane helpers, and
//! [`DitArchitecture`] implementation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::internal::graph::BlockGraphSpec;
use strassen::internal::kernels::{BlockKernelOp, QuantLane};
use strassen::internal::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};
use strassen_components::manifest::ComponentInspector;
use strassen_components::schedule::linear_seq_shift;
use tensorfs::format::Component;

use crate::model::BriaFibo2Transformer2DModel;

/// Canonical tensor count of `BriaFibo2Transformer2DModel` (`crates/tensorfs/families/fibo-2.json`).
pub const FIBO2_EXPECTED_TRANSFORMER_TENSORS: usize = 783;

/// Canonical tensor count of the shared `AutoencoderKLFlux2` VAE (`fibo-2.json`).
pub const FIBO2_EXPECTED_VAE_TENSORS: usize = 251;

/// VAE latent channel count (`AutoencoderKLFlux2`).
pub const FIBO2_IN_CHANNELS: usize = 32;

/// Spatial patch size applied to 32-channel VAE latents (`32 * 2 * 2 = 128` DiT patch width).
pub const FIBO2_PATCH_SIZE: usize = 2;

/// VAE spatial downsampling factor (`AutoencoderKLFlux2`, 8×).
pub const FIBO2_VAE_SCALE_FACTOR: u32 = 8;

/// Pixels per DiT token (`FIBO2_VAE_SCALE_FACTOR * FIBO2_PATCH_SIZE = 16`).
pub const FIBO2_PIXEL_STRIDE: u32 = 16;

/// Canonical hidden width (`28 * 128 = 3584`).
pub const FIBO2_DIM: usize = 3584;

/// Canonical attention head count (`28`, `head_dim = 128`).
pub const FIBO2_N_HEADS: usize = 28;

/// Canonical main DiT block count (`layers.0..43`).
pub const FIBO2_N_LAYERS: usize = 44;

/// Canonical noise-refiner block count (`noise_refiner.0..1`).
pub const FIBO2_N_REFINER_LAYERS: usize = 2;

/// Canonical Perceiver Resampler layer count (`perceiver.layers.0..1`).
pub const FIBO2_PERCEIVER_NUM_LAYERS: usize = 2;

/// Canonical text-bundle feature width (`3 * 2560 = 7680`).
pub const FIBO2_CAP_FEAT_DIM: usize = 7680;

/// Canonical AdaLN timestep embedding width (`ADALN_EMBED_DIM = 256`).
pub const FIBO2_ADALN_EMBED_DIM: usize = 256;

/// Canonical timestep MLP hidden width (`t_embedder.mlp.0` output).
pub const FIBO2_TIMESTEP_MID_DIM: usize = 1024;

/// Canonical SwiGLU FFN intermediate width (`((3584 * 8) / 3) / 64 * 64 = 9536`).
pub const FIBO2_FFN_HIDDEN_DIM: usize = 9536;

/// Default RMSNorm epsilon across QK-norm, pre/post block norms, and Perceiver norms.
pub const FIBO2_NORM_EPS: f32 = 1e-5;

/// Default non-affine LayerNorm epsilon in `final_layer`.
pub const FIBO2_FINAL_NORM_EPS: f32 = 1e-6;

/// Canonical sparse cross-attention injection block indices (5 layers).
pub const FIBO2_INJECTION_LAYER_IDS: [usize; 5] = [6, 14, 22, 30, 38];

/// Minimum dynamic gist token count produced by the Perceiver Resampler.
pub const FIBO2_MIN_GIST_TOKENS: usize = 256;

/// Maximum dynamic gist token count (`perceiver.latent_queries` rows).
pub const FIBO2_MAX_GIST_TOKENS: usize = 512;

/// Quantization step for dynamic gist count.
pub const FIBO2_GIST_STEP: usize = 64;

/// Lower text-length clamp for dynamic gist count linear mapping.
pub const FIBO2_GIST_MIN_TEXT_LEN: usize = 256;

/// Upper text-length clamp for dynamic gist count linear mapping.
pub const FIBO2_GIST_MAX_TEXT_LEN: usize = 2048;

/// Base frequency `theta` for Fibo 2.0's 3D interleaved RoPE.
pub const FIBO2_ROPE_THETA: f64 = 256.0;

/// Per-axis head-dimension split `(32 + 48 + 48 = 128)`.
pub const FIBO2_ROPE_AXES_DIMS: [usize; 3] = [32, 48, 48];

/// Maximum RoPE table lengths per axis `(t, h, w)`.
pub const FIBO2_ROPE_AXES_LENS: [usize; 3] = [2048, 512, 512];

/// Timestep scale passed into `t_embedder` (`t * 1000.0`).
pub const FIBO2_T_SCALE: f64 = 1000.0;

/// Maximum noise level (`sigma <= 0.9`) at which T2I text-render images are active.
pub const FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL: f64 = 0.9;

/// Maximum pixel side for Qwen3-VL encoder reference copies (`768 px`).
pub const FIBO2_TEXT_ENCODER_IMAGE_SIZE: u32 = 768;

/// Maximum pixel side for `fibo-edit-vlm` upsampler thumbnail (`1024 px`).
pub const FIBO2_UPSAMPLER_IMAGE_SIZE: u32 = 1024;

/// Maximum Qwen3-VL prompt token length.
pub const FIBO2_MAX_TEXT_TOKENS: usize = 4096;

/// Maximum edit reference pictures admitted by the Fibo 2.0 serving app (`packages/fibo-2`).
pub const FIBO2_MAX_EDIT_PICTURES: usize = 4;

/// Maximum edit reference pictures admitted by the raw DiT pipeline (`BriaFibo2Pipeline`).
pub const FIBO2_PIPELINE_MAX_IMAGES: usize = 5;

/// Minimum allowed image side in pixels (`4 * 16 = 64`).
pub const FIBO2_MIN_SIDE: u32 = 64;

/// Maximum allowed image side in pixels (`512 * 16 = 8192`, matching the RoPE axis table).
pub const FIBO2_MAX_SIDE: u32 = 8192;

/// Minimum allowed image area in megapixels (`0.25 MP`).
pub const FIBO2_MIN_MEGAPIXELS: f64 = 0.25;

/// Pass-1 native training area cap in binary megapixels (`1.0 MP`, `1024×1024`).
///
/// Requests exceeding [`FIBO2_HIRES_TRIGGER_PIXELS`] (`1.25 MiP`) automatically route through the
/// native training-free two-stage hires pipeline (1 MP Pass 1 -> Lanczos-3 -> 2–4 MP Pass 2).
pub const FIBO2_NATIVE_MAX_MEGAPIXELS: f64 = 1.0;

/// Pixel-area threshold (`1.25 MiP = 1_310_720` px) above which Fibo 2.0 automatically routes
/// through its native training-free two-stage hires-fix pipeline.
pub const FIBO2_HIRES_TRIGGER_PIXELS: u64 = 1_310_720;

/// Maximum allowed image area in megapixels (`4.0 MP`, via native two-stage hires refinement).
pub const FIBO2_MAX_MEGAPIXELS: f64 = 4.0;

/// Default step count for Fibo 2.0 Dev (`generate`).
pub const FIBO2_DEV_DEFAULT_STEPS: usize = 50;

/// Maximum step count for Fibo 2.0 Dev (`generate`).
pub const FIBO2_DEV_MAX_STEPS: usize = 200;

/// Default CFG guidance scale for Fibo 2.0 Dev (`generate`).
pub const FIBO2_DEV_DEFAULT_GUIDANCE: f32 = 5.0;

/// Default step count for Fibo 2.0 Edit Turbo (`generate_turbo`).
pub const FIBO2_TURBO_DEFAULT_STEPS: usize = 4;

/// Maximum step count for Fibo 2.0 Edit Turbo (`generate_turbo`).
pub const FIBO2_TURBO_MAX_STEPS: usize = 50;

/// Default CFG guidance scale for Fibo 2.0 Edit Turbo (`generate_turbo`, CFG disabled).
pub const FIBO2_TURBO_DEFAULT_GUIDANCE: f32 = 1.0;

/// Maximum allowed CFG guidance scale (`packages/fibo-2`).
pub const FIBO2_MAX_GUIDANCE: f32 = 20.0;

/// FlowMatchEulerDiscreteScheduler dynamic-shift parameters.
pub const FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN: usize = 256;
pub const FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN: usize = 4096;
pub const FIBO2_SCHEDULER_BASE_SHIFT: f64 = 0.5;
pub const FIBO2_SCHEDULER_MAX_SHIFT: f64 = 1.15;

/// Unique sorted 0-based Qwen3-VL-4B decoder layer indices (`l_out-{k}`) tapped for Fibo 2.0.
///
/// Corresponds to HuggingFace 1-based `hidden_states` indices
/// `[5, 7, 9, 11, 13, 16, 18, 20, 22, 24, 27, 29, 31, 33, 35]`.
pub const FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES: [usize; 15] =
    [4, 6, 8, 10, 12, 15, 17, 19, 21, 23, 26, 28, 30, 32, 34];

/// Early-exit `max_layer` passed to `cozy-llama` (evaluates decoder layers `0..35`, stopping right
/// after `l_out-34`).
pub const FIBO2_TEXT_MAX_LAYER: usize = 35;

/// Qwen3-VL-4B single-layer hidden width (`2560`).
pub const FIBO2_TEXT_LAYER_DIM: usize = 2560;

/// Six 3-layer bundles assembled from [`FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES`] after per-layer
/// float32 unit-RMSNorm (`eps = 1e-6`), expressed as 0-based `l_out` indices.
///
/// Bundle 0 feeds `perceiver`; bundles 1..=5 feed `layers.{6, 14, 22, 30, 38}` respectively.
/// Matches Diffusers `TEXT_ENCODER_OUT_LAYERS = ((9,20,31), (5,16,27), (7,18,29), (9,20,31),
/// (11,22,33), (13,24,35))` (`l_out = hf_idx - 1`).
pub const FIBO2_TEXT_BUNDLES_LAYER_OUT: [[usize; 3]; 6] = [
    [8, 19, 30],
    [4, 15, 26],
    [6, 17, 28],
    [8, 19, 30],
    [10, 21, 32],
    [12, 23, 34],
];

/// Fibo 2.0 checkpoint variant (`Dev`, `EditTurbo`, or `Custom`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Fibo2Variant {
    /// `briaai/fibo-2-dev` (50 steps, CFG 5.0).
    Dev,
    /// `briaai/fibo-2-edit-turbo` (4 steps, CFG 1.0).
    EditTurbo,
    /// Non-standard / synthetic / tiny test dimensions.
    Custom,
}

/// Complete architectural configuration for [`BriaFibo2Transformer2DModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fibo2Config {
    pub variant: Fibo2Variant,
    pub in_channels: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: usize,
    pub norm_eps: f32,
    pub cap_feat_dim: usize,
    pub ffn_hidden_dim: usize,
    pub adaln_embed_dim: usize,
    pub timestep_mid_dim: usize,
    pub injection_layer_ids: Vec<usize>,
    pub perceiver_num_layers: usize,
    pub min_num_gist_tokens: usize,
    pub max_num_gist_tokens: usize,
    pub gist_step: usize,
    pub gist_min_text_len: usize,
    pub gist_max_text_len: usize,
    pub rope_theta: f64,
    pub t_scale: f64,
    pub axes_dims: [usize; 3],
    pub axes_lens: [usize; 3],
}

impl Fibo2Config {
    /// Canonical production Fibo 2.0 Dev configuration (783 tensors).
    pub fn dev() -> Self {
        Self::canonical(Fibo2Variant::Dev)
    }

    /// Canonical production Fibo 2.0 Edit Turbo configuration (783 tensors).
    pub fn edit_turbo() -> Self {
        Self::canonical(Fibo2Variant::EditTurbo)
    }

    fn canonical(variant: Fibo2Variant) -> Self {
        Self {
            variant,
            in_channels: FIBO2_IN_CHANNELS,
            patch_size: FIBO2_PATCH_SIZE,
            dim: FIBO2_DIM,
            n_layers: FIBO2_N_LAYERS,
            n_refiner_layers: FIBO2_N_REFINER_LAYERS,
            n_heads: FIBO2_N_HEADS,
            norm_eps: FIBO2_NORM_EPS,
            cap_feat_dim: FIBO2_CAP_FEAT_DIM,
            ffn_hidden_dim: FIBO2_FFN_HIDDEN_DIM,
            adaln_embed_dim: FIBO2_ADALN_EMBED_DIM,
            timestep_mid_dim: FIBO2_TIMESTEP_MID_DIM,
            injection_layer_ids: FIBO2_INJECTION_LAYER_IDS.to_vec(),
            perceiver_num_layers: FIBO2_PERCEIVER_NUM_LAYERS,
            min_num_gist_tokens: FIBO2_MIN_GIST_TOKENS,
            max_num_gist_tokens: FIBO2_MAX_GIST_TOKENS,
            gist_step: FIBO2_GIST_STEP,
            gist_min_text_len: FIBO2_GIST_MIN_TEXT_LEN,
            gist_max_text_len: FIBO2_GIST_MAX_TEXT_LEN,
            rope_theta: FIBO2_ROPE_THETA,
            t_scale: FIBO2_T_SCALE,
            axes_dims: FIBO2_ROPE_AXES_DIMS,
            axes_lens: FIBO2_ROPE_AXES_LENS,
        }
    }

    /// Per-head attention width (`dim / n_heads = 128`).
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads.max(1)
    }

    /// Packed input/output latent patch width (`patch_size * patch_size * in_channels = 128`).
    #[inline]
    pub fn patch_channels(&self) -> usize {
        self.patch_size * self.patch_size * self.in_channels
    }

    /// Total number of text conditioning bundles (`1 + injection_layer_ids.len() = 6`).
    #[inline]
    pub fn num_text_bundles(&self) -> usize {
        1 + self.injection_layer_ids.len()
    }

    /// 1-based bundle index for main block `layer_id` if it is a sparse injection block.
    #[inline]
    pub fn injection_bundle_index(&self, layer_id: usize) -> Option<usize> {
        self.injection_layer_ids
            .iter()
            .position(|&id| id == layer_id)
            .map(|idx| idx + 1)
    }

    /// Validate structural invariants before loading weights or running forward.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.patch_size == 0 {
            return Err(Error::Config(
                "Fibo2Config: in_channels and patch_size must be positive".into(),
            ));
        }
        if self.dim == 0 || self.n_heads == 0 || !self.dim.is_multiple_of(self.n_heads) {
            return Err(Error::Config(format!(
                "Fibo2Config: dim ({}) must be a positive multiple of n_heads ({})",
                self.dim, self.n_heads
            )));
        }
        let head_dim = self.head_dim();
        let axes_sum: usize = self.axes_dims.iter().sum();
        if axes_sum != head_dim {
            return Err(Error::Config(format!(
                "Fibo2Config: sum(axes_dims) ({axes_sum}) != head_dim ({head_dim})"
            )));
        }
        if self.axes_dims.iter().any(|&d| d == 0 || !d.is_multiple_of(2)) {
            return Err(Error::Config(format!(
                "Fibo2Config: axes_dims {:?} must all be positive even integers",
                self.axes_dims
            )));
        }
        if self.min_num_gist_tokens == 0
            || self.max_num_gist_tokens < self.min_num_gist_tokens
            || self.gist_step == 0
        {
            return Err(Error::Config(format!(
                "Fibo2Config: invalid gist bounds min={}, max={}, step={}",
                self.min_num_gist_tokens, self.max_num_gist_tokens, self.gist_step
            )));
        }
        if self.gist_max_text_len <= self.gist_min_text_len {
            return Err(Error::Config(format!(
                "Fibo2Config: gist_max_text_len ({}) must exceed gist_min_text_len ({})",
                self.gist_max_text_len, self.gist_min_text_len
            )));
        }
        for &id in &self.injection_layer_ids {
            if id >= self.n_layers {
                return Err(Error::Config(format!(
                    "Fibo2Config: injection_layer_id {id} >= n_layers ({})",
                    self.n_layers
                )));
            }
        }
        Ok(())
    }

    /// Infer [`Fibo2Config`] from a `cozytensors/1` `"transformer"` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let insp = ComponentInspector::new(component);
        let mut cfg = Self::dev();

        if let Some(v) = insp.get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = insp.get_usize("patch_size") {
            cfg.patch_size = v;
        }
        if let Some((out_d, in_c)) = insp.shape_2d("x_embedder.weight") {
            cfg.dim = out_d;
            let p2 = cfg.patch_size * cfg.patch_size;
            if p2 > 0 && in_c.is_multiple_of(p2) {
                cfg.in_channels = in_c / p2;
            }
        }
        if let Some(v) = insp.get_usize("dim") {
            cfg.dim = v;
        }
        if let Some(v) = insp.get_usize("n_layers") {
            cfg.n_layers = v;
        } else if let Some(n) = insp.count_indexed_prefix("layers.") {
            cfg.n_layers = n;
        }
        if let Some(v) = insp.get_usize("n_refiner_layers") {
            cfg.n_refiner_layers = v;
        } else if let Some(n) = insp.count_indexed_prefix("noise_refiner.") {
            cfg.n_refiner_layers = n;
        }
        if let Some(v) = insp.get_usize("n_heads") {
            cfg.n_heads = v;
        } else if let Some(hd) = insp.shape_1d("layers.0.attention.norm_q.weight")
            && hd > 0
            && cfg.dim.is_multiple_of(hd)
        {
            cfg.n_heads = cfg.dim / hd;
        }
        if let Some(v) = insp.get_f64("norm_eps") {
            cfg.norm_eps = v as f32;
        }
        if let Some(v) = insp.get_usize("cap_feat_dim") {
            cfg.cap_feat_dim = v;
        } else if let Some((_, kv_in)) =
            insp.shape_2d("perceiver.layers.0.cross_attention.to_k.weight")
        {
            cfg.cap_feat_dim = kv_in;
        }
        if let Some((ffn_h, _)) = insp.shape_2d("layers.0.feed_forward.w1.weight") {
            cfg.ffn_hidden_dim = ffn_h;
        } else {
            cfg.ffn_hidden_dim = ((cfg.dim * 8) / 3) / 64 * 64;
        }
        if let Some((mid, freq)) = insp.shape_2d("t_embedder.mlp.0.weight") {
            cfg.timestep_mid_dim = mid;
            let _ = freq;
        }
        if let Some((adaln_out, _)) = insp.shape_2d("t_embedder.mlp.2.weight") {
            cfg.adaln_embed_dim = adaln_out;
        } else {
            cfg.adaln_embed_dim = cfg.dim.min(FIBO2_ADALN_EMBED_DIM);
        }
        if let Some(v) = insp.get_usize("perceiver_num_layers") {
            cfg.perceiver_num_layers = v;
        } else if let Some(n) = insp.count_indexed_prefix("perceiver.layers.") {
            cfg.perceiver_num_layers = n;
        }
        if let Some((max_gist, _)) = insp.shape_2d("perceiver.latent_queries") {
            cfg.max_num_gist_tokens = max_gist;
        }
        if let Some(v) = insp.get_usize("min_num_gist_tokens") {
            cfg.min_num_gist_tokens = v;
        }
        if let Some(v) = insp.get_usize("max_num_gist_tokens") {
            cfg.max_num_gist_tokens = v;
        }
        if let Some(v) = insp.get_usize("gist_step") {
            cfg.gist_step = v;
        }
        if let Some(v) = insp.get_usize("gist_min_text_len") {
            cfg.gist_min_text_len = v;
        }
        if let Some(v) = insp.get_usize("gist_max_text_len") {
            cfg.gist_max_text_len = v;
        }
        if let Some(v) = insp.get_f64("rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(v) = insp.get_f64("t_scale") {
            cfg.t_scale = v;
        }
        if let Some(arr) = insp
            .config_json()
            .get("axes_dims")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a0), Some(a1), Some(a2)) =
                (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.axes_dims = [a0 as usize, a1 as usize, a2 as usize];
        }
        if let Some(arr) = insp
            .config_json()
            .get("axes_lens")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a0), Some(a1), Some(a2)) =
                (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.axes_lens = [a0 as usize, a1 as usize, a2 as usize];
        }
        if let Some(arr) = insp
            .config_json()
            .get("injection_layer_ids")
            .and_then(serde_json::Value::as_array)
        {
            let ids: Option<Vec<usize>> = arr
                .iter()
                .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect();
            if let Some(ids) = ids {
                cfg.injection_layer_ids = ids;
            }
        } else {
            let mut discovered = Vec::new();
            for i in 0..cfg.n_layers {
                if insp.has_tensor(&format!("layers.{i}.cross_attn_gate")) {
                    discovered.push(i);
                }
            }
            if !discovered.is_empty() {
                cfg.injection_layer_ids = discovered;
            }
        }

        let is_canonical = cfg.dim == FIBO2_DIM
            && cfg.n_layers == FIBO2_N_LAYERS
            && cfg.n_refiner_layers == FIBO2_N_REFINER_LAYERS
            && cfg.n_heads == FIBO2_N_HEADS
            && cfg.cap_feat_dim == FIBO2_CAP_FEAT_DIM
            && cfg.injection_layer_ids == FIBO2_INJECTION_LAYER_IDS;
        if !is_canonical {
            cfg.variant = Fibo2Variant::Custom;
        } else if let Some(name) = insp
            .get_str("_name_or_path")
            .or_else(|| insp.get_str("variant"))
            && name.to_ascii_lowercase().contains("turbo")
        {
            cfg.variant = Fibo2Variant::EditTurbo;
        }

        cfg.validate()?;
        Ok(cfg)
    }
}

/// Structural heuristic identifying a `BriaFibo2Transformer2DModel` component.
pub fn looks_like_fibo2_component(component: &Component) -> bool {
    if component.class.name == "BriaFibo2Transformer2DModel" {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("perceiver.latent_queries")
        && has("noise_refiner.0.adaLN_modulation.0.weight")
        && has("layers.0.adaLN_modulation.0.weight")
        && has("final_layer.adaLN_modulation.1.weight")
}

/// Per-tensor quantization lane assignment matching `packages/fibo-2/fibo_2/quantize.py`.
///
/// - In `int8.convrot` / `fp8.rowwise`: attention `to_{q,k,v}`, `to_out.0`, and FFN `w1`/`w3`
///   across `layers`, `noise_refiner`, and `perceiver` are quantized; `w2` (`9536` cols, not a
///   multiple of ConvRot 256), `adaLN_modulation`, embedders, and `final_layer` remain BF16.
/// - In `nvfp4`: `layers.*.feed_forward.w2.weight` is also quantized in NVFP4; `noise_refiner`
///   and `perceiver` `w2` remain BF16 while their attention + `w1`/`w3` follow `int8.convrot`.
pub fn fibo2_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if !key.ends_with(".weight") {
        return QuantLane::Bf16;
    }
    let is_attn_proj = key.ends_with(".to_q.weight")
        || key.ends_with(".to_k.weight")
        || key.ends_with(".to_v.weight")
        || key.ends_with(".to_out.0.weight");
    let is_w13 = key.ends_with(".w1.weight") || key.ends_with(".w3.weight");
    let is_main_w2 = key.starts_with("layers.") && key.ends_with(".feed_forward.w2.weight");

    match checkpoint_lane {
        QuantLane::Bf16 => QuantLane::Bf16,
        QuantLane::Nvfp4 => {
            if key.starts_with("layers.") && (is_attn_proj || is_w13 || is_main_w2) {
                QuantLane::Nvfp4
            } else if is_attn_proj || is_w13 {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            }
        }
        other => {
            if is_attn_proj || is_w13 {
                other
            } else {
                QuantLane::Bf16
            }
        }
    }
}

/// Resolution-aware exponential shift `mu` for Fibo 2.0's `FlowMatchEulerDiscreteScheduler`.
///
/// - For `image_seq_len <= 4096` (≤1 MP): exact existing linear shift
///   `linear_seq_shift(seq, 256, 4096, 0.5, 1.15)` (zero regression on native 1 MP).
/// - For `image_seq_len > 4096` (>1 MP): Esser log-SNR scaling
///   `1.15 + 0.5 * ln(seq / 4096.0)` so 2 MP (`8100`) -> `~1.491` and 4 MP (`16384`) -> `~1.843`
///   instead of unbounded linear extrapolation (`3.23`, `exp(mu) = 25.28`).
pub fn fibo2_resolution_mu(image_seq_len: usize) -> f64 {
    if image_seq_len <= FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN {
        linear_seq_shift(
            image_seq_len,
            FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN,
            FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN,
            FIBO2_SCHEDULER_BASE_SHIFT,
            FIBO2_SCHEDULER_MAX_SHIFT,
        )
    } else {
        FIBO2_SCHEDULER_MAX_SHIFT
            + 0.5 * ((image_seq_len as f64) / (FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN as f64)).ln()
    }
}

/// FlowMatchEulerDiscreteScheduler shifted sigma schedule for Fibo 2.0 (`steps` descending sigmas
/// in `(0, 1]`, plus optional trailing `0.0` via [`fibo2_sigmas_with_terminal`]).
pub fn fibo2_sigmas(steps: usize, image_seq_len: usize) -> Vec<f64> {
    let steps = steps.max(1);
    let mu = fibo2_resolution_mu(image_seq_len);
    let exp_mu = mu.exp();
    let end = 1.0 / (steps as f64);
    let mut out = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = if steps == 1 {
            1.0
        } else {
            1.0 + (end - 1.0) * (i as f64) / ((steps - 1) as f64)
        };
        let shifted = if t >= 1.0 {
            1.0
        } else if t <= 0.0 {
            0.0
        } else {
            exp_mu / (exp_mu + (1.0 / t - 1.0))
        };
        out.push(shifted);
    }
    out
}

/// Shifted sigma schedule with terminal `0.0` appended (length `steps + 1`).
pub fn fibo2_sigmas_with_terminal(steps: usize, image_seq_len: usize) -> Vec<f64> {
    let mut sigmas = fibo2_sigmas(steps, image_seq_len);
    sigmas.push(0.0);
    sigmas
}

/// Parse a `crates/tensorfs/families/fibo-2.json` family manifest and verify bijective
/// tensor-key + shape equality against `model.expected_tensors()`.
pub fn verify_manifest_bijection(
    model: &Fibo2Model,
    family_json: &str,
) -> std::result::Result<usize, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(family_json).map_err(|e| format!("parse fibo-2.json: {e}"))?;
    let keys_arr = parsed
        .get("components")
        .and_then(|c| c.get("transformer"))
        .and_then(|t| t.get("keys"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "fibo-2.json missing components.transformer.keys".to_owned())?;

    let mut manifest_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for entry in keys_arr {
        let arr = entry
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| "invalid key entry in fibo-2.json".to_owned())?;
        let key = arr[0]
            .as_str()
            .ok_or_else(|| "non-string key in fibo-2.json".to_owned())?
            .to_owned();
        let shape: Vec<u64> = arr[1]
            .as_array()
            .ok_or_else(|| format!("non-array shape for {key}"))?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| format!("non-u64 dim for {key}")))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        manifest_map.insert(key, shape);
    }

    let expected = model.expected_tensors();
    let mut expected_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for t in &expected {
        if expected_map.insert(t.key.clone(), t.shape.clone()).is_some() {
            return Err(format!("duplicate expected tensor key: {}", t.key));
        }
    }

    let missing: Vec<&String> = manifest_map
        .keys()
        .filter(|k| !expected_map.contains_key(*k))
        .collect();
    let extra: Vec<&String> = expected_map
        .keys()
        .filter(|k| !manifest_map.contains_key(*k))
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(format!(
            "fibo-2 manifest bijection failed: missing={} ({:?}), extra={} ({:?})",
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)]
        ));
    }
    for (k, m_shape) in &manifest_map {
        let e_shape = &expected_map[k];
        if m_shape != e_shape {
            return Err(format!(
                "shape mismatch for {k}: manifest={m_shape:?} != expected={e_shape:?}"
            ));
        }
    }
    Ok(expected_map.len())
}

/// [`DitArchitecture`] implementation for Bria Fibo 2.0 (`ModelFamily::Fibo2`).
#[derive(Debug, Clone)]
pub struct Fibo2Model {
    pub config: Fibo2Config,
}

impl Fibo2Model {
    pub fn new(config: Fibo2Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn dev() -> Self {
        Self {
            config: Fibo2Config::dev(),
        }
    }

    pub fn edit_turbo() -> Self {
        Self {
            config: Fibo2Config::edit_turbo(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Self::new(Fibo2Config::from_component(component)?)
    }

    /// Single-source-of-truth [`WeightManifest`] generated by running
    /// [`BriaFibo2Transformer2DModel::load`] over `WeightLoader::manifest()`.
    pub fn weight_manifest(&self) -> WeightManifest {
        let w = WeightLoader::manifest();
        let _ = BriaFibo2Transformer2DModel::load(&self.config, &w)
            .expect("valid Fibo2Config manifest load");
        w.finish_manifest()
    }
}

impl DitArchitecture for Fibo2Model {
    fn family(&self) -> &'static str {
        "fibo-2"
    }

    fn variant_name(&self) -> String {
        match self.config.variant {
            Fibo2Variant::Dev => "fibo-2-dev".to_owned(),
            Fibo2Variant::EditTurbo => "fibo-2-edit-turbo".to_owned(),
            Fibo2Variant::Custom => format!(
                "fibo-2-custom-{}d-{}l",
                self.config.dim, self.config.n_layers
            ),
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["BriaFibo2Transformer2DModel", "BriaFibo2Pipeline"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let img_tokens = geom.latent_tokens(FIBO2_PIXEL_STRIDE);
        let ref_tokens = geom.reference_tokens as usize;
        let gist_tokens = self.config.max_num_gist_tokens;
        let total_seq = (img_tokens + ref_tokens + gist_tokens) * (geom.batch.max(1) as usize);
        let dim = self.config.dim;
        let ffn = self.config.ffn_hidden_dim;
        // Main hidden stream + QKV + attention out + FFN gate/up + cross-attn scratch (BF16).
        let stream_bytes = (total_seq as u64) * (dim as u64) * 2;
        let ffn_bytes = (total_seq as u64) * (ffn as u64) * 2 * 2;
        stream_bytes * 10 + ffn_bytes + 64 * 1024 * 1024
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, _turbo: bool) -> Vec<f64> {
        let img_seq = geom.latent_tokens(FIBO2_PIXEL_STRIDE).max(1);
        fibo2_sigmas(steps, img_seq)
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let img_tokens = geom.latent_tokens(FIBO2_PIXEL_STRIDE);
        let ref_tokens = geom.reference_tokens as usize;
        let is_refiner = block_index < self.config.n_refiner_layers;
        let seq_len = if is_refiner {
            img_tokens + ref_tokens
        } else {
            self.config.max_num_gist_tokens + img_tokens + ref_tokens
        };
        let main_idx = block_index.saturating_sub(self.config.n_refiner_layers);
        let is_injection = !is_refiner && self.config.injection_bundle_index(main_idx).is_some();
        let block_name = if is_refiner {
            format!("noise_refiner.{block_index}")
        } else {
            format!("layers.{main_idx}")
        };
        let d = self.config.dim;
        let ff = self.config.ffn_hidden_dim;
        let heads = self.config.n_heads;
        let head_dim = self.config.head_dim();
        let fused = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let qk_lane = fibo2_tensor_lane(lane, &format!("{block_name}.attention.to_q.weight"));
        let w2_lane = fibo2_tensor_lane(lane, &format!("{block_name}.feed_forward.w2.weight"));
        let lin = |label: &str, suf: &str, inf: usize, outf: usize, l: QuantLane| {
            BlockKernelOp::Linear {
                label: label.into(),
                weight_key: format!("{block_name}.{suf}"),
                in_features: inf,
                out_features: outf,
                lane: l,
            }
        };

        let mut ops = vec![
            BlockKernelOp::ModulatedNorm {
                label: "rmsnorm1_adaln".into(),
                hidden_dim: d,
                fused_with_quant: fused,
            },
            lin("attn_q", "attention.to_q.weight", d, d, qk_lane),
            lin("attn_k", "attention.to_k.weight", d, d, qk_lane),
            lin("attn_v", "attention.to_v.weight", d, d, qk_lane),
            BlockKernelOp::QkRmsNormRope {
                label: "qk_rms_rope3d".into(),
                heads,
                head_dim,
                interleaved: true,
            },
            BlockKernelOp::Attention {
                label: "mha_sdpa".into(),
                heads,
                head_dim,
                seq_len,
            },
            lin("attn_out", "attention.to_out.0.weight", d, d, qk_lane),
        ];

        if is_injection {
            let cap_d = self.config.cap_feat_dim;
            ops.extend([
                lin("cross_q", "cross_attention.to_q.weight", d, d, qk_lane),
                lin("cross_k", "cross_attention.to_k.weight", cap_d, d, qk_lane),
                lin("cross_v", "cross_attention.to_v.weight", cap_d, d, qk_lane),
                BlockKernelOp::Attention {
                    label: "cross_injection_sdpa".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                lin(
                    "cross_out",
                    "cross_attention.to_out.0.weight",
                    d,
                    d,
                    qk_lane,
                ),
            ]);
        }

        ops.extend([
            BlockKernelOp::ModulatedNorm {
                label: "ffn_rmsnorm1_adaln".into(),
                hidden_dim: d,
                fused_with_quant: fused,
            },
            lin("ff_w1", "feed_forward.w1.weight", d, ff, qk_lane),
            lin("ff_w3", "feed_forward.w3.weight", d, ff, qk_lane),
            BlockKernelOp::GatedMlpResidual {
                label: "swiglu_tanh_gated_res".into(),
                hidden_dim: d,
                ff_dim: ff,
            },
            lin("ff_w2", "feed_forward.w2.weight", ff, d, w2_lane),
        ]);

        let linear_elems = (4 * d * d + 3 * d * ff) as u64
            + if is_injection {
                (2 * d * d + 2 * d * self.config.cap_feat_dim) as u64
            } else {
                0
            };
        let bpe = match qk_lane {
            QuantLane::Nvfp4 => 1,
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise => 1,
            _ => 2,
        };
        let region_bytes = linear_elems * bpe + (4 * d * self.config.adaln_embed_dim * 2) as u64;

        BlockGraphSpec {
            block_index,
            name: block_name,
            region_bytes,
            estimated_ms: if is_injection { 7.5 } else { 5.5 },
            ops,
        }
    }
}
