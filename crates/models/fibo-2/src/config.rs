//! Bria Fibo 2.0 (`BriaFibo2Transformer2DModel`) configuration, checkpoint inspection,
//! 783-tensor bijective manifest verification, quantization lane rules, resolution-aware
//! schedules, native two-stage hires plans, 128-token bucketing helpers, and [`DitArchitecture`].

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::diffusion::linear_seq_shift;
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen::{Error, Result};
use strassen_components::hires::{hiflow_anchor_weight, inverse_exp_shift_schedule};
use strassen_components::manifest::ComponentInspector;
use strassen_components::vae::autoencoder_kl::DecodedFlux2Image;
use tensorfs::format::Component;

use crate::caption::BriaFibo2ImageProcessor;
use crate::model::derive_manifest_from_author_forward;

/// Canonical tensor count of `BriaFibo2Transformer2DModel` (`crates/tensorfs-tools/families/fibo-2.json`).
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
pub const FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES: [usize; 15] =
    [4, 6, 8, 10, 12, 15, 17, 19, 21, 23, 26, 28, 30, 32, 34];

/// Early-exit `max_layer` passed to the text encoder (evaluates decoder layers `0..35`, stopping right
/// after `l_out-34`).
pub const FIBO2_TEXT_MAX_LAYER: usize = 35;

/// Qwen3-VL-4B single-layer hidden width (`2560`).
pub const FIBO2_TEXT_LAYER_DIM: usize = 2560;

/// Six 3-layer bundles assembled from [`FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES`] after per-layer
/// float32 unit-RMSNorm (`eps = 1e-6`), expressed as 0-based `l_out` indices.
pub const FIBO2_TEXT_BUNDLES_LAYER_OUT: [[usize; 3]; 6] = [
    [8, 19, 30],
    [4, 15, 26],
    [6, 17, 28],
    [8, 19, 30],
    [10, 21, 32],
    [12, 23, 34],
];

/// Seed salt XOR'd with `params.seed` to draw independent Pass-2 hires refinement noise.
pub const FIBO2_HIRES_PASS2_SEED_SALT: u64 = 0x4849_5245_5302;

/// Fixed token-length bucket granularity (`128` tokens) for exact-masked Fibo 2.0 text
/// cross-injection bundles (`layers.{6, 14, 22, 30, 38}`).
pub const FIBO2_TEXT_TOKEN_BUCKET_STEP: usize = 128;

/// Round `text_len` up to the next multiple of [`FIBO2_TEXT_TOKEN_BUCKET_STEP`] (`128`), clamping
/// inputs within `1..=FIBO2_MAX_TEXT_TOKENS` to `FIBO2_MAX_TEXT_TOKENS` (`0` passes through as `0`).
pub fn bucket_fibo2_text_len(text_len: usize) -> usize {
    if text_len == 0 {
        return 0;
    }
    let rounded = text_len
        .div_ceil(FIBO2_TEXT_TOKEN_BUCKET_STEP)
        .saturating_mul(FIBO2_TEXT_TOKEN_BUCKET_STEP);
    if text_len <= FIBO2_MAX_TEXT_TOKENS {
        rounded.min(FIBO2_MAX_TEXT_TOKENS)
    } else {
        rounded
    }
}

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

/// Complete architectural configuration for `BriaFibo2Transformer2DModel`.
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

    /// Tiny synthetic configuration exercising `perceiver`, `noise_refiner`, sparse injection
    /// blocks, and non-injection blocks for fast deterministic unit tests.
    pub fn tiny_test() -> Self {
        Self {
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
            gist_max_text_len: 32,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: [4, 6, 6],
            axes_lens: [64, 32, 32],
        }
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
        if let Some((mid, _freq)) = insp.shape_2d("t_embedder.mlp.0.weight") {
            cfg.timestep_mid_dim = mid;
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
    let mu = fibo2_resolution_mu(image_seq_len);
    strassen::diffusion::FlowMatch {
        grid: strassen::diffusion::FlowMatchGrid::DiffusersLinspace,
        shift: strassen::diffusion::FlowMatchShiftKind::Exponential(mu),
        terminal: None,
        append_zero: false,
        precision: strassen::diffusion::FlowMatchPrecision::F64,
    }
    .sigmas(steps, image_seq_len)
}

/// Shifted sigma schedule with terminal `0.0` appended (length `steps + 1`).
pub fn fibo2_sigmas_with_terminal(steps: usize, image_seq_len: usize) -> Vec<f64> {
    let mut sigmas = fibo2_sigmas(steps, image_seq_len);
    sigmas.push(0.0);
    sigmas
}

/// HiFlow-Lite low-frequency velocity anchor and high-frequency acceleration parameters for
/// Fibo 2.0 Pass-2 high-resolution refinement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fibo2HiFlowConfig {
    pub t_start: f64,
    pub t_end: f64,
    pub lambda0: f64,
    pub beta_hf: f64,
    pub beta_hf_t_min: f64,
    pub beta_hf_t_max: f64,
}

impl Fibo2HiFlowConfig {
    /// Evaluate `(lambda, beta_hf)` at rectified-flow timestep `sigma`.
    #[inline]
    pub fn weights_at(&self, sigma: f64) -> (f64, f64) {
        let lambda = hiflow_anchor_weight(sigma, self.t_start, self.t_end, self.lambda0);
        let beta_hf = if self.beta_hf > 0.0
            && (self.beta_hf_t_min..=self.beta_hf_t_max).contains(&sigma)
        {
            self.beta_hf
        } else {
            0.0
        };
        (lambda, beta_hf)
    }
}

/// Computed Pass-2 high-resolution refinement plan (schedule, guidance, and HiFlow-Lite config).
#[derive(Debug, Clone, PartialEq)]
pub struct Fibo2HiresPass2Plan {
    pub t_start: f64,
    pub refine_steps: usize,
    pub guidance_scale: f32,
    pub mu: f64,
    pub sigmas: Vec<f64>,
    pub hiflow: Fibo2HiFlowConfig,
}

/// Compute Pass-1 native 1 MP dimensions preserving `(target_width, target_height)` aspect ratio.
pub fn fibo2_hires_base_size(target_width: u32, target_height: u32) -> (u32, u32) {
    let aspect = f64::from(target_width.max(1)) / f64::from(target_height.max(1));
    let area = (FIBO2_NATIVE_MAX_MEGAPIXELS * 1_048_576.0).round() as u32;
    BriaFibo2ImageProcessor::default().get_image_size(aspect, area)
}

/// Build the Pass-2 refinement plan for a `(target_width, target_height)` hires generation.
pub fn fibo2_hires_pass2_plan(
    target_width: u32,
    target_height: u32,
    turbo: bool,
    guidance_scale: f32,
) -> Fibo2HiresPass2Plan {
    let rows = (target_height / FIBO2_PIXEL_STRIDE).max(1) as usize;
    let cols = (target_width / FIBO2_PIXEL_STRIDE).max(1) as usize;
    let img_tokens = rows * cols;
    let mu = fibo2_resolution_mu(img_tokens);
    let target_mp = (f64::from(target_width) * f64::from(target_height)) / 1_048_576.0;

    if turbo {
        let t_start = 0.50;
        let refine_steps = 2;
        let sigmas = inverse_exp_shift_schedule(t_start, mu, refine_steps);
        Fibo2HiresPass2Plan {
            t_start,
            refine_steps,
            guidance_scale: 1.0,
            mu,
            sigmas,
            hiflow: Fibo2HiFlowConfig {
                t_start,
                t_end: 0.12,
                lambda0: 0.25,
                beta_hf: 0.0,
                beta_hf_t_min: 0.0,
                beta_hf_t_max: 0.0,
            },
        }
    } else {
        let (t_start, refine_steps) = if target_mp <= 2.5 {
            (0.40, 10)
        } else {
            (0.38, 12)
        };
        let sigmas = inverse_exp_shift_schedule(t_start, mu, refine_steps);
        Fibo2HiresPass2Plan {
            t_start,
            refine_steps,
            guidance_scale: guidance_scale.min(4.5),
            mu,
            sigmas,
            hiflow: Fibo2HiFlowConfig {
                t_start,
                t_end: 0.12,
                lambda0: 0.30,
                beta_hf: 0.05,
                beta_hf_t_min: 0.10,
                beta_hf_t_max: 0.35,
            },
        }
    }
}

/// Strict-FP32 CFG blend + FlowMatch Euler step:
/// - Non-CFG (`pred_uncond == None`): `latents_f32[i] += dt * pred_cond[i]`
/// - CFG (`pred_uncond == Some(u)`): `latents_f32[i] += dt * (u[i] + guidance * (c[i] - u[i]))`.
pub fn fibo2_cfg_euler_step_f32(
    latents_f32: &mut [f32],
    pred_cond: &[f32],
    pred_uncond: Option<&[f32]>,
    guidance_scale: f32,
    dt: f32,
) -> Result<()> {
    if latents_f32.len() != pred_cond.len() {
        return Err(Error::Config(format!(
            "fibo2_cfg_euler_step_f32: latents len ({}) != pred_cond len ({})",
            latents_f32.len(),
            pred_cond.len()
        )));
    }
    if let Some(pu) = pred_uncond {
        if pu.len() != latents_f32.len() {
            return Err(Error::Config(format!(
                "fibo2_cfg_euler_step_f32: pred_uncond len ({}) != latents len ({})",
                pu.len(),
                latents_f32.len()
            )));
        }
        for ((x, &vc), &vu) in latents_f32.iter_mut().zip(pred_cond).zip(pu) {
            let v = vu + guidance_scale * (vc - vu);
            *x += dt * v;
        }
    } else {
        for (x, &vc) in latents_f32.iter_mut().zip(pred_cond) {
            *x += dt * vc;
        }
    }
    Ok(())
}

/// Generation parameters for Fibo 2.0 denoising runs.
#[derive(Debug, Clone)]
pub struct Fibo2GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    /// Noise threshold `t <= text_images_max_noise_level` for enabling T2I `text_render` images
    /// (default `0.9`, matching Diffusers `BriaFibo2Pipeline.text_images_max_noise_level`).
    pub text_images_max_noise_level: f64,
}

impl Fibo2GenerateParams {
    pub fn dev(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_DEV_DEFAULT_STEPS,
            guidance_scale: FIBO2_DEV_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }

    pub fn edit_turbo(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_TURBO_DEFAULT_STEPS,
            guidance_scale: FIBO2_TURBO_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }
}

/// Packed BF16 latent tokens for one edit reference image (`[rows * cols, patch_channels]`).
#[derive(Debug, Clone)]
pub struct Fibo2ContextLatent {
    pub tokens_bf16: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

/// Six-bundle text conditioning (`[6, seq_len, cap_feat_dim]` tightly packed BF16).
#[derive(Debug, Clone)]
pub struct Fibo2TextBundles {
    /// Tightly-packed BF16 bytes for 6 bundles, each `[seq_len, cap_feat_dim]`.
    pub bundles_bf16: [Vec<u8>; 6],
    pub seq_len: usize,
    pub cap_feat_dim: usize,
}

impl Fibo2TextBundles {
    pub fn validate(&self) -> Result<()> {
        if self.seq_len == 0 || self.cap_feat_dim == 0 {
            return Err(Error::Config(
                "Fibo2TextBundles seq_len and cap_feat_dim must be non-zero".into(),
            ));
        }
        let expected = self.seq_len * self.cap_feat_dim * 2;
        for (i, b) in self.bundles_bf16.iter().enumerate() {
            if b.len() != expected {
                return Err(Error::Config(format!(
                    "Fibo2TextBundles bundle[{i}] byte length {} != expected {expected} ([{}, {}] BF16)",
                    b.len(),
                    self.seq_len,
                    self.cap_feat_dim
                )));
            }
        }
        Ok(())
    }
}

/// Complete conditioning bundle passed to Fibo 2.0 denoising.
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseConditioning {
    /// Primary prompt bundles (with edit images & text images if any).
    pub prompt: Fibo2TextBundles,
    /// Optional base T2I prompt bundles without `text_render` images (used while
    /// `sigma > text_images_max_noise_level`).
    pub base: Option<Fibo2TextBundles>,
    /// Optional negative prompt bundles (required when `guidance_scale > 1.0`).
    pub negative: Option<Fibo2TextBundles>,
    /// Optional encoded edit reference image latents (0..=5).
    pub context_latents: Vec<Fibo2ContextLatent>,
}

/// Output of Fibo 2.0 denoising: final denoised FP32 packed latent tokens.
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseOutput {
    /// Final denoised packed tokens `[rows * cols, patch_channels]` in FP32.
    pub latents_f32: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Generated Fibo 2.0 pixels, optionally paired with PNG bytes.
#[derive(Debug, Clone)]
pub struct Fibo2GenerateOutput {
    pub image: DecodedFlux2Image,
    pub png_bytes: Vec<u8>,
    pub steps_executed: usize,
    pub cancelled: bool,
}

impl Fibo2GenerateOutput {
    pub(crate) fn cancelled(params: &Fibo2GenerateParams, steps_executed: usize) -> Self {
        Self {
            image: DecodedFlux2Image {
                rgba8: Vec::new(),
                width: params.width,
                height: params.height,
                stats: strassen_media::image::PixelIntegrityStats {
                    width: params.width,
                    height: params.height,
                    elements: 0,
                    non_finite: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                },
            },
            png_bytes: Vec::new(),
            steps_executed,
            cancelled: true,
        }
    }
}

/// Parse a `crates/tensorfs-tools/families/fibo-2.json` family manifest and verify bijective
/// tensor-key + shape equality against `model.expected_tensors()`.
pub fn verify_manifest_bijection(
    model: &Fibo2Model,
    family_json: &str,
) -> std::result::Result<usize, String> {
    let manifest_map =
        strassen::weights::parse_family_component_keys(family_json, "transformer")
            .map_err(|e| e.to_string())?;
    strassen::weights::verify_manifest_bijection(
        "fibo-2",
        &model.expected_tensors(),
        manifest_map.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
    )
    .map_err(|e| e.to_string())
}

/// [`DitArchitecture`] implementation for Bria Fibo 2.0 (`ModelFamily::Fibo2`), deriving both
/// `expected_tensors` and `block_groups` directly from the `strassen::author` forward graph.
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

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        derive_manifest_from_author_forward(&self.config)
            .expect("valid Fibo2Config author manifest")
            .0
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        derive_manifest_from_author_forward(&self.config)
            .expect("valid Fibo2Config author manifest")
            .1
    }
}
