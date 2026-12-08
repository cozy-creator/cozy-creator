//! Krea 2 architecture configuration, checkpoint inspection, manifest bijection helper,
//! built-in LoRA / control adapter descriptors, and [`DitArchitecture`] implementation.

use std::collections::BTreeMap;

use qwen_image_2::vae::QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS;
use serde::{Deserialize, Serialize};
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::v1::scheduler::Krea2ShiftSchedule;
use strassen::v1::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};
use tensorfs::format::Component;

use crate::model::Krea2Transformer2DModel;

/// Canonical tensor count of `Krea2Transformer2DModel` (`crates/tensorfs/families/krea-2.json`).
pub const KREA2_EXPECTED_TRANSFORMER_TENSORS: usize = 430;

/// Canonical tensor count of the shared RGB 8× `AutoencoderKLQwenImage` VAE (`krea-2.json`).
pub const KREA2_EXPECTED_VAE_TENSORS: usize = QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS;

/// Spatial patch size applied to 16-channel VAE latents (`16 * 2 * 2 = 64` DiT channels).
pub const KREA2_PATCH_SIZE: usize = 2;

/// VAE spatial downsampling factor (`AutoencoderKLQwenImage`, 8×).
pub const KREA2_VAE_SCALE_FACTOR: u32 = 8;

/// Pixels per DiT token (`KREA2_VAE_SCALE_FACTOR * KREA2_PATCH_SIZE = 16`).
pub const KREA2_PIXEL_STRIDE: u32 = 16;

/// Head-dimension split across `(t, h, w)` rotary axes (`32 + 48 + 48 = 128`).
pub const KREA2_ROPE_AXES_DIMS: [usize; 3] = [32, 48, 48];

/// Base frequency `theta` for Krea 2's 3D interleaved RoPE.
pub const KREA2_ROPE_THETA: f64 = 1000.0;

/// Default epsilon for every zero-centered `Krea2RMSNorm`.
pub const KREA2_NORM_EPS: f32 = 1e-5;

/// Indices into Qwen3-VL-4B `hidden_states` tuple (0 is embedding output) tapped by Krea 2.
///
/// Corresponds to transformer layer outputs `l_out-{1,4,7,10,13,16,19,22,25,28,31,34}`.
pub const KREA2_TEXT_SELECT_LAYERS: [usize; 12] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35];

/// 0-based Qwen3-VL-4B decoder layer indices (`l_out-{1,4,7,...,34}`) matching [`KREA2_TEXT_SELECT_LAYERS`].
pub const KREA2_TEXT_LAYER_OUT_INDICES: [usize; 12] = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34];

/// Maximum text tokens fed to the DiT after stripping the 34-token system prefix.
pub const KREA2_MAX_TEXT_TOKENS: usize = 512;

/// Number of dropped system-prompt prefix tokens in the Qwen-Image chat template.
pub const KREA2_PREFIX_TOKENS: usize = 34;

/// Number of assistant suffix tokens appended after the user prompt.
pub const KREA2_SUFFIX_TOKENS: usize = 5;

/// Qwen-Image chat template system prefix (`packages/krea-2/krea_2/model.py`).
pub const KREA2_PROMPT_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";

/// Qwen-Image chat template assistant suffix (`packages/krea-2/krea_2/model.py`).
pub const KREA2_PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// Default step count for Krea 2 Raw (`generate`).
pub const KREA2_RAW_DEFAULT_STEPS: usize = 52;

/// Default Krea CFG scale for Krea 2 Raw (`generate`: `v_cond + 3.5 * (v_cond - v_uncond)`).
pub const KREA2_RAW_DEFAULT_GUIDANCE: f32 = 3.5;

/// Default step count for Krea 2 Turbo (`generate_turbo`).
pub const KREA2_TURBO_DEFAULT_STEPS: usize = 8;

/// Default Krea CFG scale for Krea 2 Turbo (`generate_turbo`: no negative branch).
pub const KREA2_TURBO_DEFAULT_GUIDANCE: f32 = 0.0;

/// Minimum allowed image side in pixels (`packages/krea-2`).
pub const KREA2_MIN_SIDE: u32 = 256;

/// Maximum allowed image side in pixels (`packages/krea-2`).
pub const KREA2_MAX_SIDE: u32 = 4096;

/// Maximum allowed Krea CFG guidance scale (`packages/krea-2`).
pub const KREA2_MAX_GUIDANCE: f32 = 20.0;

/// Krea 2 checkpoint regime (Raw vs Turbo distilled vs Custom).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Krea2Variant {
    /// Full Krea 2 Raw checkpoint (resolution-shifted schedule, CFG guidance 3.5, 52 steps).
    Raw,
    /// Distilled Krea 2 Turbo checkpoint (fixed `mu = 1.15`, guidance 0.0, 8 steps).
    Turbo,
    /// Non-standard / synthetic / custom architecture dimensions.
    Custom,
}

/// Built-in Krea 2 adapter / control LoRA families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Krea2BuiltinAdapter {
    /// Image editing LoRA (sequence-concatenated reference latents with `t >= 1` RoPE + optional `RowBias`).
    Edit,
    /// Depth control LoRA (channel-concat control latent via `img_in.modules_to_save [6144, 128]`).
    Depth,
    /// Pose control LoRA (channel-concat or reference-token pose conditioning).
    Pose,
    /// Lineart / silhouette control LoRA (channel-concat via `img_in.modules_to_save [6144, 128]` or reference tokens).
    Lineart,
    /// Inpainting LoRA (channel-concat masked image / mask conditioning + optional latent mask blend).
    Inpaint,
}

impl Krea2BuiltinAdapter {
    /// All 5 built-in Krea 2 adapter modes in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Edit,
        Self::Depth,
        Self::Pose,
        Self::Lineart,
        Self::Inpaint,
    ];

    /// Canonical snake_case adapter identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::Depth => "depth",
            Self::Pose => "pose",
            Self::Lineart => "lineart",
            Self::Inpaint => "inpaint",
        }
    }

    /// Stable numeric discriminator included in `StepGraph` `geometry_hash`.
    #[inline]
    pub const fn mode_id(self) -> usize {
        match self {
            Self::Edit => 1,
            Self::Depth => 2,
            Self::Pose => 3,
            Self::Lineart => 4,
            Self::Inpaint => 5,
        }
    }

    /// Whether this adapter supports a widened `img_in.modules_to_save` channel-concat projection.
    #[inline]
    pub const fn supports_img_in_modules_to_save(self) -> bool {
        matches!(self, Self::Depth | Self::Pose | Self::Lineart | Self::Inpaint)
    }

    /// Default widened `img_in.modules_to_save` input channel count (`2 * base_in_channels = 128`).
    #[inline]
    pub const fn default_widened_in_channels(self, base_in_channels: usize) -> usize {
        match self {
            Self::Edit => base_in_channels,
            Self::Depth | Self::Pose | Self::Lineart | Self::Inpaint => {
                base_in_channels.saturating_mul(2)
            }
        }
    }
}

/// Complete architectural configuration for [`Krea2Transformer2DModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Krea2Config {
    pub variant: Krea2Variant,
    /// Transformer hidden dimension (`6144 = 48 * 128`).
    pub dim: usize,
    /// Query attention head count (`48`).
    pub num_heads: usize,
    /// Key/value head count for GQA (`12`, 4Q:1KV ratio).
    pub num_kv_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// SwiGLU feed-forward hidden size (`16384`).
    pub intermediate: usize,
    /// Number of single-stream DiT blocks (`28`).
    pub num_layers: usize,
    /// Patchified latent input channels (`64 = 16 * 2 * 2`).
    pub in_channels: usize,
    /// Patchified latent output channels (`64`).
    pub out_channels: usize,
    /// Latent patch size (`2`).
    pub patch_size: usize,
    /// Sinusoidal timestep embedding width (`256`).
    pub timestep_embed_dim: usize,
    /// Number of tapped Qwen3-VL-4B layers stacked per text token (`12`).
    pub text_num_layers: usize,
    /// Hidden width of the tapped Qwen3-VL-4B text features (`2560`).
    pub text_dim: usize,
    /// Query head count inside `Krea2TextFusion` (`20`).
    pub text_num_heads: usize,
    /// KV head count inside `Krea2TextFusion` (`20`).
    pub text_num_kv_heads: usize,
    /// SwiGLU intermediate width inside `Krea2TextFusion` (`6912`).
    pub text_intermediate: usize,
    /// Number of per-token layerwise fusion blocks (`2`).
    pub num_layerwise_text_blocks: usize,
    /// Number of sequence-level text refiner blocks (`2`).
    pub num_refiner_text_blocks: usize,
    /// 3D interleaved RoPE axis dimensions `[t, h, w]` summing to `head_dim` (`[32, 48, 48]`).
    pub axes_dims_rope: [usize; 3],
    /// RoPE base frequency (`1000.0`).
    pub rope_theta: f64,
    /// Zero-centered RMSNorm epsilon (`1e-5`).
    pub eps: f32,
    /// Tapped Qwen3-VL-4B `hidden_states` indices (`[2, 5, ..., 35]`).
    pub text_select_layers: Vec<usize>,
}

impl Default for Krea2Config {
    fn default() -> Self {
        Self::raw()
    }
}

impl Krea2Config {
    /// Canonical Krea 2 Raw 12.8B configuration (430 tensors, `krea-2.json`).
    pub fn raw() -> Self {
        Self {
            variant: Krea2Variant::Raw,
            dim: 6144,
            num_heads: 48,
            num_kv_heads: 12,
            head_dim: 128,
            intermediate: 16384,
            num_layers: 28,
            in_channels: 64,
            out_channels: 64,
            patch_size: KREA2_PATCH_SIZE,
            timestep_embed_dim: 256,
            text_num_layers: 12,
            text_dim: 2560,
            text_num_heads: 20,
            text_num_kv_heads: 20,
            text_intermediate: 6912,
            num_layerwise_text_blocks: 2,
            num_refiner_text_blocks: 2,
            axes_dims_rope: KREA2_ROPE_AXES_DIMS,
            rope_theta: KREA2_ROPE_THETA,
            eps: KREA2_NORM_EPS,
            text_select_layers: KREA2_TEXT_SELECT_LAYERS.to_vec(),
        }
    }

    /// Canonical Krea 2 Turbo 12.8B configuration (identical tensor topology to Raw, distilled schedule).
    pub fn turbo() -> Self {
        let mut cfg = Self::raw();
        cfg.variant = Krea2Variant::Turbo;
        cfg
    }

    /// Compact synthetic Krea 2 configuration for deterministic unit tests.
    ///
    /// Preserves every architectural invariant: GQA 4Q:1KV (`num_heads = 4, num_kv_heads = 1`),
    /// 3D interleaved RoPE `[4, 6, 6]` (`sum == head_dim == 16`), `theta = 1000.0`,
    /// `eps = 1e-5`, `patch_size = 2`, `TextFusion` (2 layerwise + projector + 2 refiner),
    /// and 2 DiT blocks.
    pub fn tiny_test() -> Self {
        Self {
            variant: Krea2Variant::Custom,
            dim: 64,
            num_heads: 4,
            num_kv_heads: 1,
            head_dim: 16,
            intermediate: 128,
            num_layers: 2,
            in_channels: 16,
            out_channels: 16,
            patch_size: 2,
            timestep_embed_dim: 16,
            text_num_layers: 4,
            text_dim: 32,
            text_num_heads: 2,
            text_num_kv_heads: 2,
            text_intermediate: 64,
            num_layerwise_text_blocks: 2,
            num_refiner_text_blocks: 2,
            axes_dims_rope: [4, 6, 6],
            rope_theta: KREA2_ROPE_THETA,
            eps: KREA2_NORM_EPS,
            text_select_layers: vec![2, 5, 8, 11],
        }
    }

    /// Key/value projection output width (`num_kv_heads * head_dim`, `1536` for canonical Krea 2).
    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Per-head dimension inside `Krea2TextFusion` (`text_dim / text_num_heads`, `128` canonically).
    #[inline]
    pub fn text_head_dim(&self) -> usize {
        self.text_dim / self.text_num_heads.max(1)
    }

    /// Key/value projection width inside `Krea2TextFusion`.
    #[inline]
    pub fn text_kv_dim(&self) -> usize {
        self.text_num_kv_heads * self.text_head_dim()
    }

    /// Unpacked VAE latent channel count (`in_channels / (patch_size * patch_size)`, `16` canonically).
    #[inline]
    pub fn vae_channels(&self) -> usize {
        let p2 = self.patch_size.saturating_mul(self.patch_size).max(1);
        self.in_channels / p2
    }

    /// Validate all structural invariants, returning [`Error::Config`] loudly on any violation.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 {
            return Err(Error::Config("Krea2Config::dim must be > 0".into()));
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err(Error::Config(format!(
                "Krea2Config attention dims must be > 0 (heads={}, kv_heads={}, head_dim={})",
                self.num_heads, self.num_kv_heads, self.head_dim
            )));
        }
        if self.num_heads.checked_mul(self.head_dim) != Some(self.dim) {
            return Err(Error::Config(format!(
                "Krea2Config dim ({}) != num_heads ({}) * head_dim ({})",
                self.dim, self.num_heads, self.head_dim
            )));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(Error::Config(format!(
                "Krea2Config num_heads ({}) must be a positive multiple of num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            )));
        }
        if self.intermediate == 0 || self.num_layers == 0 {
            return Err(Error::Config(format!(
                "Krea2Config intermediate ({}) and num_layers ({}) must be > 0",
                self.intermediate, self.num_layers
            )));
        }
        if self.in_channels == 0 || self.out_channels == 0 || self.patch_size == 0 {
            return Err(Error::Config(format!(
                "Krea2Config in_channels ({}), out_channels ({}), and patch_size ({}) must be > 0",
                self.in_channels, self.out_channels, self.patch_size
            )));
        }
        let p2 = self
            .patch_size
            .checked_mul(self.patch_size)
            .ok_or_else(|| Error::Config("Krea2Config patch_size^2 overflow".into()))?;
        if !self.in_channels.is_multiple_of(p2) || !self.out_channels.is_multiple_of(p2) {
            return Err(Error::Config(format!(
                "Krea2Config in_channels ({}) and out_channels ({}) must be divisible by patch_size^2 ({p2})",
                self.in_channels, self.out_channels
            )));
        }
        if self.timestep_embed_dim == 0 || !self.timestep_embed_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "Krea2Config timestep_embed_dim ({}) must be positive and even",
                self.timestep_embed_dim
            )));
        }
        if self.text_num_layers == 0 || self.text_dim == 0 || self.text_intermediate == 0 {
            return Err(Error::Config(format!(
                "Krea2Config text_num_layers ({}), text_dim ({}), and text_intermediate ({}) must be > 0",
                self.text_num_layers, self.text_dim, self.text_intermediate
            )));
        }
        if self.text_num_heads == 0
            || self.text_num_kv_heads == 0
            || !self.text_dim.is_multiple_of(self.text_num_heads)
            || !self.text_num_heads.is_multiple_of(self.text_num_kv_heads)
        {
            return Err(Error::Config(format!(
                "Krea2Config invalid text attention geometry: text_dim={}, text_num_heads={}, text_num_kv_heads={}",
                self.text_dim, self.text_num_heads, self.text_num_kv_heads
            )));
        }
        let rope_sum: usize = self.axes_dims_rope.iter().sum();
        if rope_sum != self.head_dim {
            return Err(Error::Config(format!(
                "Krea2Config sum(axes_dims_rope) ({rope_sum}) != head_dim ({})",
                self.head_dim
            )));
        }
        for (ax, &d) in self.axes_dims_rope.iter().enumerate() {
            if d == 0 || !d.is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "Krea2Config axes_dims_rope[{ax}] = {d} must be positive and even"
                )));
            }
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::Config(format!(
                "Krea2Config rope_theta ({}) must be finite and > 0",
                self.rope_theta
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::Config(format!(
                "Krea2Config eps ({}) must be finite and > 0",
                self.eps
            )));
        }
        if !self.text_select_layers.is_empty()
            && self.text_select_layers.len() != self.text_num_layers
        {
            return Err(Error::Config(format!(
                "Krea2Config text_select_layers len ({}) != text_num_layers ({})",
                self.text_select_layers.len(),
                self.text_num_layers
            )));
        }
        Ok(())
    }

    fn matches_canonical_topology(&self) -> bool {
        let canon = Self::raw();
        self.dim == canon.dim
            && self.num_heads == canon.num_heads
            && self.num_kv_heads == canon.num_kv_heads
            && self.head_dim == canon.head_dim
            && self.intermediate == canon.intermediate
            && self.num_layers == canon.num_layers
            && self.in_channels == canon.in_channels
            && self.out_channels == canon.out_channels
            && self.patch_size == canon.patch_size
            && self.timestep_embed_dim == canon.timestep_embed_dim
            && self.text_num_layers == canon.text_num_layers
            && self.text_dim == canon.text_dim
            && self.text_num_heads == canon.text_num_heads
            && self.text_num_kv_heads == canon.text_num_kv_heads
            && self.text_intermediate == canon.text_intermediate
            && self.num_layerwise_text_blocks == canon.num_layerwise_text_blocks
            && self.num_refiner_text_blocks == canon.num_refiner_text_blocks
            && self.axes_dims_rope == canon.axes_dims_rope
    }

    /// Infer [`Krea2Config`] from a `tensorfs::format::Component` (`component = "transformer"`).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::raw();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);

        let mut max_blk: Option<usize> = None;
        let mut max_lw: Option<usize> = None;
        let mut max_rf: Option<usize> = None;
        let mut img_dim: Option<usize> = None;
        let mut img_in_c: Option<usize> = None;
        let mut out_c: Option<usize> = None;
        let mut kv_dim: Option<usize> = None;
        let mut head_dim: Option<usize> = None;
        let mut intermediate: Option<usize> = None;
        let mut t_dim: Option<usize> = None;
        let mut txt_dim: Option<usize> = None;
        let mut txt_layers: Option<usize> = None;
        let mut txt_hd: Option<usize> = None;
        let mut txt_kv_dim: Option<usize> = None;
        let mut txt_inter: Option<usize> = None;

        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_blk = Some(max_blk.map_or(idx, |m| m.max(idx)));
            }
            if let Some(rest) = t.key.strip_prefix("text_fusion.layerwise_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_lw = Some(max_lw.map_or(idx, |m| m.max(idx)));
            }
            if let Some(rest) = t.key.strip_prefix("text_fusion.refiner_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_rf = Some(max_rf.map_or(idx, |m| m.max(idx)));
            }
            match t.key.as_str() {
                "img_in.weight" if t.shape.len() == 2 => {
                    img_dim = Some(t.shape[0] as usize);
                    img_in_c = Some(t.shape[1] as usize);
                }
                "final_layer.linear.weight" if t.shape.len() == 2 => {
                    out_c = Some(t.shape[0] as usize);
                }
                "time_embed.linear_1.weight" if t.shape.len() == 2 => {
                    t_dim = Some(t.shape[1] as usize);
                }
                "txt_in.linear_1.weight" if t.shape.len() == 2 => {
                    txt_dim = Some(t.shape[1] as usize);
                }
                "text_fusion.projector.weight" if t.shape.len() == 2 => {
                    txt_layers = Some(t.shape[1] as usize);
                }
                "text_fusion.layerwise_blocks.0.attn.norm_q.weight" if t.shape.len() == 1 => {
                    txt_hd = Some(t.shape[0] as usize);
                }
                "text_fusion.layerwise_blocks.0.attn.to_k.weight" if t.shape.len() == 2 => {
                    txt_kv_dim = Some(t.shape[0] as usize);
                }
                "text_fusion.layerwise_blocks.0.ff.up.weight" if t.shape.len() == 2 => {
                    txt_inter = Some(t.shape[0] as usize);
                }
                "transformer_blocks.0.attn.norm_q.weight" if t.shape.len() == 1 => {
                    head_dim = Some(t.shape[0] as usize);
                }
                "transformer_blocks.0.attn.to_k.weight" if t.shape.len() == 2 => {
                    kv_dim = Some(t.shape[0] as usize);
                }
                "transformer_blocks.0.ff.up.weight" if t.shape.len() == 2 => {
                    intermediate = Some(t.shape[0] as usize);
                }
                _ => {}
            }
        }

        if let Some(v) = get_usize("in_channels").or(img_in_c) {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("out_channels").or(out_c) {
            cfg.out_channels = v;
        } else {
            cfg.out_channels = cfg.in_channels;
        }
        if let Some(v) = get_usize("attention_head_dim").or(head_dim) {
            cfg.head_dim = v;
        }
        if let Some(v) = get_usize("num_attention_heads") {
            cfg.num_heads = v;
            cfg.dim = v.saturating_mul(cfg.head_dim);
        } else if let Some(d) = img_dim {
            cfg.dim = d;
            if cfg.head_dim > 0 && d.is_multiple_of(cfg.head_dim) {
                cfg.num_heads = d / cfg.head_dim;
            }
        }
        if let Some(v) = get_usize("num_key_value_heads") {
            cfg.num_kv_heads = v;
        } else if let Some(kd) = kv_dim
            && cfg.head_dim > 0
            && kd.is_multiple_of(cfg.head_dim)
        {
            cfg.num_kv_heads = kd / cfg.head_dim;
        }
        if let Some(v) = get_usize("intermediate_size").or(intermediate) {
            cfg.intermediate = v;
        }
        if let Some(v) = get_usize("num_layers") {
            cfg.num_layers = v;
        } else if let Some(m) = max_blk {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_usize("timestep_embed_dim").or(t_dim) {
            cfg.timestep_embed_dim = v;
        }
        if let Some(v) = get_usize("text_hidden_dim").or(txt_dim) {
            cfg.text_dim = v;
        }
        if let Some(v) = get_usize("num_text_layers").or(txt_layers) {
            cfg.text_num_layers = v;
            if v != cfg.text_select_layers.len() {
                cfg.text_select_layers.clear();
            }
        }
        if let Some(v) = get_usize("text_num_attention_heads") {
            cfg.text_num_heads = v;
        } else if let Some(thd) = txt_hd
            && thd > 0
            && cfg.text_dim.is_multiple_of(thd)
        {
            cfg.text_num_heads = cfg.text_dim / thd;
        }
        if let Some(v) = get_usize("text_num_key_value_heads") {
            cfg.text_num_kv_heads = v;
        } else if let Some(tkd) = txt_kv_dim {
            let thd = txt_hd.unwrap_or_else(|| cfg.text_head_dim());
            if thd > 0 && tkd.is_multiple_of(thd) {
                cfg.text_num_kv_heads = tkd / thd;
            }
        }
        if let Some(v) = get_usize("text_intermediate_size").or(txt_inter) {
            cfg.text_intermediate = v;
        }
        if let Some(v) = get_usize("num_layerwise_text_blocks") {
            cfg.num_layerwise_text_blocks = v;
        } else if let Some(m) = max_lw {
            cfg.num_layerwise_text_blocks = m + 1;
        }
        if let Some(v) = get_usize("num_refiner_text_blocks") {
            cfg.num_refiner_text_blocks = v;
        } else if let Some(m) = max_rf {
            cfg.num_refiner_text_blocks = m + 1;
        }
        if let Some(axes) = json
            .get("axes_dims_rope")
            .and_then(serde_json::Value::as_array)
            && axes.len() == 3
            && let (Some(a0), Some(a1), Some(a2)) =
                (axes[0].as_u64(), axes[1].as_u64(), axes[2].as_u64())
        {
            cfg.axes_dims_rope = [a0 as usize, a1 as usize, a2 as usize];
        } else if cfg.axes_dims_rope.iter().sum::<usize>() != cfg.head_dim
            && cfg.head_dim.is_multiple_of(2)
            && cfg.head_dim >= 6
        {
            let t = ((cfg.head_dim / 4) & !1).max(2);
            let rem = cfg.head_dim.saturating_sub(t);
            let h = (rem / 2) & !1;
            cfg.axes_dims_rope = [t, h, rem.saturating_sub(h)];
        }
        if let Some(theta) = get_f64("rope_theta") {
            cfg.rope_theta = theta;
        }
        if let Some(eps) = get_f64("norm_eps") {
            cfg.eps = eps as f32;
        }

        let is_distilled = json
            .get("is_distilled")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        cfg.variant = if cfg.matches_canonical_topology() {
            if is_distilled {
                Krea2Variant::Turbo
            } else {
                Krea2Variant::Raw
            }
        } else {
            Krea2Variant::Custom
        };

        cfg.validate()?;
        Ok(cfg)
    }
}

/// Detect whether a `tensorfs::format::Component` matches a Krea 2 transformer checkpoint.
pub fn looks_like_krea2_component(component: &Component) -> bool {
    if component.class.name == "Krea2Transformer2DModel" {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("img_in.weight")
        && has("time_mod_proj.weight")
        && has("text_fusion.projector.weight")
        && has("transformer_blocks.0.attn.to_gate.weight")
        && has("transformer_blocks.0.scale_shift_table")
        && has("final_layer.scale_shift_table")
}

/// Resolve the active quantization lane for a Krea 2 transformer tensor key.
///
/// Matches `packages/krea-2/krea_2/quantize.py`: every linear inside the 28 DiT blocks
/// (`attn.to_*`, `ff.*`) is quantizable; `text_fusion`, embedders, modulation, norms,
/// and `final_layer` stay BF16/unquantized.
pub fn krea2_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    let is_block_linear = key.starts_with("transformer_blocks.")
        && (key.ends_with(".attn.to_q.weight")
            || key.ends_with(".attn.to_k.weight")
            || key.ends_with(".attn.to_v.weight")
            || key.ends_with(".attn.to_gate.weight")
            || key.ends_with(".attn.to_out.0.weight")
            || key.ends_with(".ff.gate.weight")
            || key.ends_with(".ff.up.weight")
            || key.ends_with(".ff.down.weight"));
    if is_block_linear {
        checkpoint_lane
    } else {
        QuantLane::Bf16
    }
}

/// Verify an exact 1-to-1 bijection (keys AND shapes) between a [`DitArchitecture::expected_tensors`]
/// manifest and a TensorFS family manifest (`crates/tensorfs/families/krea-2.json`).
pub fn verify_manifest_bijection(
    expected: &[ExpectedTensor],
    family_keys: &[(String, Vec<u64>)],
) -> Result<()> {
    let mut exp_map: BTreeMap<&str, &[u64]> = BTreeMap::new();
    for t in expected {
        if exp_map.insert(t.key.as_str(), t.shape.as_slice()).is_some() {
            return Err(Error::Config(format!(
                "duplicate expected tensor key in Krea 2 manifest: {:?}",
                t.key
            )));
        }
    }
    let mut fam_map: BTreeMap<&str, &[u64]> = BTreeMap::new();
    for (k, shape) in family_keys {
        if fam_map.insert(k.as_str(), shape.as_slice()).is_some() {
            return Err(Error::Config(format!(
                "duplicate family tensor key in reference manifest: {k:?}"
            )));
        }
    }

    let missing: Vec<&str> = fam_map
        .keys()
        .copied()
        .filter(|k| !exp_map.contains_key(k))
        .collect();
    let extra: Vec<&str> = exp_map
        .keys()
        .copied()
        .filter(|k| !fam_map.contains_key(k))
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error::Config(format!(
            "Krea 2 manifest key mismatch: missing {} ({:?}), extra {} ({:?})",
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)],
        )));
    }
    for (k, fam_shape) in &fam_map {
        let exp_shape = exp_map[k];
        if exp_shape != *fam_shape {
            return Err(Error::Config(format!(
                "Krea 2 manifest shape mismatch for {k:?}: expected {exp_shape:?}, family has {fam_shape:?}"
            )));
        }
    }
    Ok(())
}

/// Krea 2 DiT topology descriptor implementing [`DitArchitecture`] (`ModelFamily::Krea2`).
#[derive(Debug, Clone)]
pub struct Krea2Model {
    pub config: Krea2Config,
}

impl Krea2Model {
    pub fn new(config: Krea2Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn raw() -> Self {
        Self {
            config: Krea2Config::raw(),
        }
    }

    pub fn turbo() -> Self {
        Self {
            config: Krea2Config::turbo(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self {
            config: Krea2Config::from_component(component)?,
        })
    }

    /// Single-source-of-truth weight manifest derived directly from `Krea2Transformer2DModel::load`.
    pub fn manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        Krea2Transformer2DModel::load(&self.config, &loader)
            .expect("validated Krea2Config manifest");
        loader.finish_manifest()
    }

    /// Estimate peak activation & attention scratch bytes for `batch` and `total_seq_tokens`.
    pub fn estimate_activation_bytes_for_seq(&self, batch: u32, total_seq_tokens: usize) -> u64 {
        let s = total_seq_tokens as u64;
        let b = u64::from(batch.max(1));
        let d = self.config.dim as u64;
        let ff = self.config.intermediate as u64;
        let tokens = b.saturating_mul(s);
        // Residual stream + gated Q/K/V/O/gate or SwiGLU (gate + up + act) working buffers in BF16.
        let attn_work = tokens.saturating_mul(d.saturating_mul(4)).saturating_mul(2);
        let ffn_work = tokens.saturating_mul(ff.saturating_mul(2)).saturating_mul(2);
        tokens
            .saturating_mul(d.saturating_mul(2))
            .saturating_mul(2)
            .saturating_add(attn_work.max(ffn_work))
            .saturating_add(64 * 1024 * 1024)
    }

    /// Estimate aligned byte footprint of one streamed `Krea2TransformerBlock` under `lane`.
    pub fn estimated_block_bytes(&self, lane: QuantLane) -> u64 {
        let num: u64 = match lane {
            QuantLane::Bf16 | QuantLane::Fp16 => 200,
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => 102,
            QuantLane::W4A8ConvRot | QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => 56,
        };
        let manifest = self.manifest();
        manifest
            .weights
            .iter()
            .filter(|w| w.group == "transformer_blocks.0")
            .map(|w| {
                let elems = w.shape.numel().unwrap_or(0) as u64;
                let bytes = if w.quantizable {
                    elems.saturating_mul(num).div_ceil(100)
                } else {
                    elems.saturating_mul(2)
                };
                (bytes + 255) & !255
            })
            .sum()
    }

    /// Total aligned BF16 byte size of the pinned shared group.
    pub fn pinned_bf16_bytes(&self) -> u64 {
        self.manifest().pinned_bytes()
    }
}

impl DitArchitecture for Krea2Model {
    fn family(&self) -> ModelFamily {
        ModelFamily::Krea2
    }

    fn variant_name(&self) -> String {
        match self.config.variant {
            Krea2Variant::Raw => "krea-2-raw".into(),
            Krea2Variant::Turbo => "krea-2-turbo".into(),
            Krea2Variant::Custom => format!(
                "krea-2-custom-{}l-h{}",
                self.config.num_layers, self.config.dim
            ),
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["Krea2Transformer2DModel"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        self.estimate_activation_bytes_for_seq(
            geom.batch,
            geom.total_sequence_tokens(KREA2_PIXEL_STRIDE),
        )
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        let distilled = turbo || self.config.variant == Krea2Variant::Turbo;
        let sched = if distilled {
            Krea2ShiftSchedule::turbo()
        } else {
            Krea2ShiftSchedule::raw(geom.latent_tokens(KREA2_PIXEL_STRIDE))
        };
        sched.sigmas(steps.max(1))
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let d = self.config.dim;
        let kv_d = self.config.kv_dim();
        let ff = self.config.intermediate;
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let seq_len = geom.total_sequence_tokens(KREA2_PIXEL_STRIDE);
        let p = format!("transformer_blocks.{block_index}");
        let fused = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let lin_lane = krea2_tensor_lane(lane, &format!("{p}.attn.to_q.weight"));
        let lin = |label: &str, suf: &str, inf: usize, outf: usize| BlockKernelOp::Linear {
            label: label.into(),
            weight_key: format!("{p}.{suf}"),
            in_features: inf,
            out_features: outf,
            lane: lin_lane,
        };
        BlockGraphSpec {
            block_index,
            name: p.clone(),
            region_bytes: self.estimated_block_bytes(lane),
            estimated_ms: if seq_len > 8192 { 22.0 } else { 6.5 },
            ops: vec![
                BlockKernelOp::ModulatedNorm {
                    label: "zero_center_rmsnorm1_adaln".into(),
                    hidden_dim: d,
                    fused_with_quant: fused,
                },
                lin("attn_q", "attn.to_q.weight", d, d),
                lin("attn_k", "attn.to_k.weight", d, kv_d),
                lin("attn_v", "attn.to_v.weight", d, kv_d),
                lin("attn_gate", "attn.to_gate.weight", d, d),
                BlockKernelOp::QkRmsNormRope {
                    label: "qk_zc_rms_rope3d".into(),
                    heads,
                    head_dim,
                    interleaved: true,
                },
                BlockKernelOp::Attention {
                    label: "gqa_48q_12kv_sdpa".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                lin("attn_out", "attn.to_out.0.weight", d, d),
                BlockKernelOp::ModulatedNorm {
                    label: "zero_center_rmsnorm2_adaln".into(),
                    hidden_dim: d,
                    fused_with_quant: fused,
                },
                lin("ff_gate", "ff.gate.weight", d, ff),
                lin("ff_up", "ff.up.weight", d, ff),
                BlockKernelOp::GatedMlpResidual {
                    label: "swiglu_gated_res".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                lin("ff_down", "ff.down.weight", ff, d),
            ],
        }
    }
}
