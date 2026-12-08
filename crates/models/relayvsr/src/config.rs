//! RelayVSR configuration, upfront validation, checkpoint detection, `DitArchitecture`
//! contract, and single-source-of-truth 834-tensor (`WanVSR`) / 200-tensor (`FlashVSR`) manifests.

use serde::{Deserialize, Serialize};
use strassen::graph::{BlockGraphSpec, BlockKernelOp};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily};
use strassen::v1::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};
use tensorfs::format::Component;

use crate::attention::SpatialWindow;
use crate::flash_vsr::FlashVsr;
use crate::wan_vsr::WanVsr;

/// Canonical architecture identifier (`config.json` `model.architecture`).
pub const ARCHITECTURE_NAME: &str = "RelayVSR";

/// Default RelayVSR model identifier (`kopper/relayvsr@0.2.0`).
pub const DEFAULT_MODEL_ID: &str = "kopper/relayvsr@0.2.0";

/// Checkpoint component name for the 5B keyframe denoiser (`WanVSR`, 834 tensors).
pub const WAN_COMPONENT_NAME: &str = "wan";

/// Checkpoint component name for the 32M streaming decoder (`FlashVSR`, 200 tensors).
pub const FLASH_COMPONENT_NAME: &str = "flash";

/// Exact tensor count in `wan.safetensors.header` (`24` shared + `30 * 27` block tensors).
pub const WAN_VSR_EXPECTED_TENSOR_COUNT: usize = 834;

/// Exact tensor count in `flash.safetensors.header` (`20` shared + `10 * 18` block tensors).
pub const FLASH_VSR_EXPECTED_TENSOR_COUNT: usize = 200;

/// Fixed one-step distilled diffusion timestep (`t = 1000.0`, `sigma = 1.0`).
pub const WAN_FIXED_TIMESTEP: f64 = 1000.0;

/// Pixel-unshuffle downscale factor inside `WanVSR::lq_proj`.
pub const WAN_LQ_UNSHUFFLE_FACTOR: usize = 16;

/// Spatial downscale factor of `FlashVSR::lr_encoder` (strides `2, 2, 1`).
pub const FLASH_ENCODER_SCALE: usize = 4;

/// Input LR frame replicate-padding alignment (`STRIDE = 8`, yielding `4 * 8 = 32` at 4× scale).
pub const FRAME_STRIDE: usize = 8;

/// Configuration for `WanVSR` (one-step distilled Wan2.2-TI2V-5B keyframe denoiser, 834 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WanVsrConfig {
    /// Model hidden width (`num_heads * head_dim = 3072`).
    pub dim: usize,
    /// Number of attention heads (`24`).
    pub num_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Feed-forward intermediate width (`14336`).
    pub ffn_dim: usize,
    /// Number of transformer layers (`30`).
    pub num_layers: usize,
    /// Input latent channels (`48`).
    pub in_channels: usize,
    /// Output velocity / latent channels (`48`).
    pub out_channels: usize,
    /// Static prompt embedding hidden width (`4096`).
    pub text_dim: usize,
    /// Static prompt sequence length (`512`).
    pub text_tokens: usize,
    /// Sinusoidal timestep frequency width (`256`).
    pub freq_dim: usize,
    /// 3D patch embedding kernel & stride `[t, h, w]` (`[1, 2, 2]`).
    pub patch_size: [usize; 3],
    /// Normalization epsilon (`1e-6`).
    pub eps: f32,
    /// First hidden width in `lq_proj` (`768`).
    pub lq_proj_hidden_dim1: usize,
    /// Second hidden width in `lq_proj` (`3072`).
    pub lq_proj_hidden_dim2: usize,
    /// 3D RoPE channel spans `[temporal, height, width]` (`[44, 42, 42]`, sum == `head_dim`).
    pub rope_spans: [usize; 3],
    /// Shifted-inward 2D self-attention spatial window `[rows, cols]` (`[22, 40]`).
    pub window_size: SpatialWindow,
    /// Maximum keyframes held in the unrotated KV ring cache, current keyframe included (`4`).
    pub ring_keyframes: usize,
    /// RoPE temporal origin trails the newest keyframe by `training_frames - 1` (`8`).
    pub temporal_rope_training_frames: usize,
    /// Fixed one-step distilled diffusion timestep (`1000.0`).
    pub fixed_timestep: f64,
}

impl Default for WanVsrConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl WanVsrConfig {
    /// Canonical RelayVSR `WanVSR` (`refvsr-wan-v1`, 834 BF16 tensors).
    pub fn canonical() -> Self {
        Self {
            dim: 3072,
            num_heads: 24,
            head_dim: 128,
            ffn_dim: 14336,
            num_layers: 30,
            in_channels: 48,
            out_channels: 48,
            text_dim: 4096,
            text_tokens: 512,
            freq_dim: 256,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            lq_proj_hidden_dim1: 768,
            lq_proj_hidden_dim2: 3072,
            rope_spans: [44, 42, 42],
            window_size: [22, 40],
            ring_keyframes: 4,
            temporal_rope_training_frames: 8,
            fixed_timestep: WAN_FIXED_TIMESTEP,
        }
    }

    /// Compact valid `WanVSR` config for fast deterministic CPU unit tests.
    pub fn tiny_test() -> Self {
        Self {
            dim: 32,
            num_heads: 2,
            head_dim: 16,
            ffn_dim: 64,
            num_layers: 2,
            in_channels: 8,
            out_channels: 8,
            text_dim: 16,
            text_tokens: 4,
            freq_dim: 16,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            lq_proj_hidden_dim1: 16,
            lq_proj_hidden_dim2: 32,
            rope_spans: [8, 4, 4],
            window_size: [2, 2],
            ring_keyframes: 4,
            temporal_rope_training_frames: 8,
            fixed_timestep: WAN_FIXED_TIMESTEP,
        }
    }

    /// Validate all structural hyperparameters upfront.
    pub fn validate(&self) -> Result<()> {
        if self.num_heads == 0 || self.head_dim == 0 || self.dim == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig requires positive dim/num_heads/head_dim, got dim={}, num_heads={}, head_dim={}",
                self.dim, self.num_heads, self.head_dim
            )));
        }
        let expected_dim = self
            .num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::Config("WanVsrConfig num_heads * head_dim overflow".into()))?;
        if self.dim != expected_dim {
            return Err(Error::Config(format!(
                "WanVsrConfig dim {} != num_heads * head_dim ({expected_dim})",
                self.dim
            )));
        }
        if self.ffn_dim == 0 || self.num_layers == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig requires positive ffn_dim and num_layers, got ffn_dim={}, num_layers={}",
                self.ffn_dim, self.num_layers
            )));
        }
        if self.in_channels == 0 || self.out_channels == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig requires positive in/out channels, got in={}, out={}",
                self.in_channels, self.out_channels
            )));
        }
        if self.text_dim == 0 || self.text_tokens == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig requires positive text_dim and text_tokens, got text_dim={}, text_tokens={}",
                self.text_dim, self.text_tokens
            )));
        }
        if self.freq_dim < 2 || !self.freq_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "WanVsrConfig freq_dim {} must be even and >= 2",
                self.freq_dim
            )));
        }
        if self.patch_size[0] != 1 || self.patch_size[1] == 0 || self.patch_size[2] == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig patch_size {:?} must have patch_t == 1 and positive spatial patch",
                self.patch_size
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::Config(format!(
                "WanVsrConfig eps {} must be finite and positive",
                self.eps
            )));
        }
        if self.lq_proj_hidden_dim1 == 0 || self.lq_proj_hidden_dim2 == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig requires positive lq_proj hidden dims, got ({}, {})",
                self.lq_proj_hidden_dim1, self.lq_proj_hidden_dim2
            )));
        }
        let mut span_sum: usize = 0;
        for (ax, &span) in self.rope_spans.iter().enumerate() {
            if span == 0 || !span.is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "WanVsrConfig rope_spans[{ax}] = {span} must be positive and even"
                )));
            }
            span_sum = span_sum
                .checked_add(span)
                .ok_or_else(|| Error::Config("WanVsrConfig rope_spans sum overflow".into()))?;
        }
        if span_sum != self.head_dim {
            return Err(Error::Config(format!(
                "WanVsrConfig sum(rope_spans) = {span_sum} != head_dim {}",
                self.head_dim
            )));
        }
        if self.window_size[0] == 0 || self.window_size[1] == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig window_size {:?} must be positive",
                self.window_size
            )));
        }
        if self.ring_keyframes == 0 || self.temporal_rope_training_frames == 0 {
            return Err(Error::Config(format!(
                "WanVsrConfig requires positive ring_keyframes and temporal_rope_training_frames, got ({}, {})",
                self.ring_keyframes, self.temporal_rope_training_frames
            )));
        }
        if self.ring_keyframes > self.temporal_rope_training_frames {
            return Err(Error::Config(format!(
                "WanVsrConfig ring_keyframes ({}) must be <= temporal_rope_training_frames ({})",
                self.ring_keyframes, self.temporal_rope_training_frames
            )));
        }
        if !self.fixed_timestep.is_finite() || self.fixed_timestep < 0.0 {
            return Err(Error::Config(format!(
                "WanVsrConfig fixed_timestep {} must be finite and non-negative",
                self.fixed_timestep
            )));
        }
        Ok(())
    }

    /// Output projection channels (`out_channels * prod(patch_size)`).
    pub fn proj_out_dim(&self) -> Result<usize> {
        self.out_channels
            .checked_mul(self.patch_size[0])
            .and_then(|v| v.checked_mul(self.patch_size[1]))
            .and_then(|v| v.checked_mul(self.patch_size[2]))
            .ok_or_else(|| Error::Config("WanVsrConfig proj_out_dim overflow".into()))
    }

    /// Single-source-of-truth [`WeightManifest`] generated directly by [`WanVsr::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let loader = WeightLoader::manifest();
        let _ = WanVsr::load(&loader, self)?;
        Ok(loader.finish_manifest())
    }

    /// Exact expected tensors derived directly from [`Self::manifest`].
    pub fn expected_tensors(&self) -> Result<Vec<ExpectedTensor>> {
        Ok(self.manifest()?.to_expected_tensors())
    }

    /// Infer [`WanVsrConfig`] from a `tensorfs` `wan` component's tensor shapes.
    pub fn from_component(component: &Component) -> Result<Self> {
        let shape_of = |key: &str| -> Result<&[u64]> {
            component
                .tensors
                .iter()
                .find(|t| t.key == key)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::Weights(format!("WanVSR component missing tensor {key:?}")))
        };

        let patch_w = shape_of("patch_embedding.weight")?;
        if patch_w.len() != 5 {
            return Err(Error::Config(format!(
                "WanVSR patch_embedding.weight expected 5D shape, got {patch_w:?}"
            )));
        }
        let dim = patch_w[0] as usize;
        let in_channels = patch_w[1] as usize;
        let patch_size = [patch_w[2] as usize, patch_w[3] as usize, patch_w[4] as usize];

        let prompt_sh = shape_of("prompt_embeds")?;
        if prompt_sh.len() != 3 {
            return Err(Error::Config(format!(
                "WanVSR prompt_embeds expected 3D shape, got {prompt_sh:?}"
            )));
        }
        let text_tokens = prompt_sh[1] as usize;
        let text_dim = prompt_sh[2] as usize;

        let time_l1 = shape_of("condition_embedder.time_embedder.linear_1.weight")?;
        if time_l1.len() != 2 {
            return Err(Error::Config(format!(
                "WanVSR time_embedder.linear_1.weight expected 2D shape, got {time_l1:?}"
            )));
        }
        let freq_dim = time_l1[1] as usize;

        let ffn_w = shape_of("blocks.0.ffn.net.0.proj.weight")?;
        if ffn_w.len() != 2 {
            return Err(Error::Config(format!(
                "WanVSR blocks.0.ffn.net.0.proj.weight expected 2D shape, got {ffn_w:?}"
            )));
        }
        let ffn_dim = ffn_w[0] as usize;

        let lq1 = shape_of("lq_proj.conv1.weight")?;
        if lq1.len() != 4 {
            return Err(Error::Config(format!(
                "WanVSR lq_proj.conv1.weight expected 4D shape, got {lq1:?}"
            )));
        }
        let lq2 = shape_of("lq_proj.conv2.weight")?;
        if lq2.len() != 4 {
            return Err(Error::Config(format!(
                "WanVSR lq_proj.conv2.weight expected 4D shape, got {lq2:?}"
            )));
        }
        let lq_proj_hidden_dim1 = lq1[0] as usize;
        let lq_proj_hidden_dim2 = lq2[0] as usize;

        let proj_out = shape_of("proj_out.weight")?;
        if proj_out.len() != 2 {
            return Err(Error::Config(format!(
                "WanVSR proj_out.weight expected 2D shape, got {proj_out:?}"
            )));
        }
        let patch_prod = patch_size[0]
            .checked_mul(patch_size[1])
            .and_then(|v| v.checked_mul(patch_size[2]))
            .ok_or_else(|| Error::Config("WanVSR patch_size product overflow".into()))?;
        if patch_prod == 0 || !(proj_out[0] as usize).is_multiple_of(patch_prod) {
            return Err(Error::Config(format!(
                "WanVSR proj_out.weight shape {proj_out:?} incompatible with patch_size {patch_size:?}"
            )));
        }
        let out_channels = (proj_out[0] as usize) / patch_prod;

        let num_layers = component
            .tensors
            .iter()
            .filter_map(|t| {
                let rest = t.key.strip_prefix("blocks.")?;
                let idx_str = rest.split('.').next()?;
                idx_str.parse::<usize>().ok()
            })
            .max()
            .map(|m| m + 1)
            .ok_or_else(|| Error::Weights("WanVSR component contains no blocks.<i/> tensors".into()))?;

        let mut cfg = Self::canonical();
        cfg.dim = dim;
        cfg.head_dim = if dim.is_multiple_of(128) { 128 } else { cfg.head_dim };
        cfg.num_heads = dim / cfg.head_dim;
        cfg.ffn_dim = ffn_dim;
        cfg.num_layers = num_layers;
        cfg.in_channels = in_channels;
        cfg.out_channels = out_channels;
        cfg.text_dim = text_dim;
        cfg.text_tokens = text_tokens;
        cfg.freq_dim = freq_dim;
        cfg.patch_size = patch_size;
        cfg.lq_proj_hidden_dim1 = lq_proj_hidden_dim1;
        cfg.lq_proj_hidden_dim2 = lq_proj_hidden_dim2;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Named `FlashVSR` architecture size variants (`FlashVSRConditionNet.VARIANTS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlashVariant {
    HalfS,
    S,
    M,
    B,
    L,
    Xl,
    Custom,
}

impl FlashVariant {
    /// `(depth, dim, heads, kv_heads)` for named upstream variants.
    pub fn dimensions(self) -> Option<(usize, usize, usize, usize)> {
        match self {
            Self::HalfS => Some((7, 512, 8, 2)),
            Self::S => Some((10, 512, 8, 2)),
            Self::M => Some((11, 640, 10, 2)),
            Self::B => Some((12, 768, 12, 3)),
            Self::L => Some((14, 1024, 16, 4)),
            Self::Xl => Some((14, 1536, 24, 3)),
            Self::Custom => None,
        }
    }
}

/// Configuration for `FlashVSR` (32M-parameter GQA streaming decoder, 200 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlashVsrConfig {
    /// Named size variant (`FlashVariant::S` canonical).
    pub variant: FlashVariant,
    /// Number of transformer blocks (`10`).
    pub depth: usize,
    /// Model width (`512`).
    pub dim: usize,
    /// Query attention heads (`8`).
    pub heads: usize,
    /// Grouped key/value attention heads (`2`).
    pub kv_heads: usize,
    /// Per-head dimension (`64`).
    pub head_dim: usize,
    /// SwiGLU feed-forward hidden width (`ceil(dim * mlp_ratio / 64) * 64 = 1408`).
    pub hidden: usize,
    /// Keyframe condition latent channels (`48`).
    pub condition_channels: usize,
    /// Three conv channel widths in `lr_encoder` (`[64, 128, 128]`).
    pub encoder_channels: [usize; 3],
    /// Spatial head hidden width before `residual_projection` (`1024`).
    pub spatial_head_dim: usize,
    /// Spatial super-resolution factor (`4`).
    pub upscale_factor: usize,
    /// 3D RoPE base theta (`10000.0`).
    pub rope_theta: f64,
    /// RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
    /// 3D RoPE channel spans `[temporal, height, width]` (`[16, 24, 24]`, sum == `head_dim`).
    pub rope_spans: [usize; 3],
    /// Half-open truncated 2D window for condition planes (`[48, 48]`).
    pub cond_window: SpatialWindow,
    /// Half-open truncated 2D window for video planes (`[24, 24]`).
    pub video_window: SpatialWindow,
    /// Number of previous decoded frames retained in `FlashHistory` (`1`).
    pub history_frames: usize,
}

impl Default for FlashVsrConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl FlashVsrConfig {
    /// Canonical RelayVSR `FlashVSR` (`refvsr-flash-v1` variant `S`, 200 tensors).
    pub fn canonical() -> Self {
        Self {
            variant: FlashVariant::S,
            depth: 10,
            dim: 512,
            heads: 8,
            kv_heads: 2,
            head_dim: 64,
            hidden: 1408,
            condition_channels: 48,
            encoder_channels: [64, 128, 128],
            spatial_head_dim: 1024,
            upscale_factor: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            rope_spans: [16, 24, 24],
            cond_window: [48, 48],
            video_window: [24, 24],
            history_frames: 1,
        }
    }

    /// Compact valid `FlashVSR` config for fast deterministic CPU unit tests.
    pub fn tiny_test() -> Self {
        Self {
            variant: FlashVariant::Custom,
            depth: 2,
            dim: 32,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            hidden: 64,
            condition_channels: 8,
            encoder_channels: [8, 16, 16],
            spatial_head_dim: 32,
            upscale_factor: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            rope_spans: [2, 2, 4],
            cond_window: [4, 4],
            video_window: [2, 2],
            history_frames: 1,
        }
    }

    /// Validate all `FlashVSR` structural hyperparameters upfront.
    pub fn validate(&self) -> Result<()> {
        if self.depth == 0 || self.dim == 0 || self.heads == 0 || self.kv_heads == 0 || self.head_dim == 0 {
            return Err(Error::Config(format!(
                "FlashVsrConfig requires positive depth/dim/heads/kv_heads/head_dim, got depth={}, dim={}, heads={}, kv_heads={}, head_dim={}",
                self.depth, self.dim, self.heads, self.kv_heads, self.head_dim
            )));
        }
        let expected_dim = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::Config("FlashVsrConfig heads * head_dim overflow".into()))?;
        if self.dim != expected_dim {
            return Err(Error::Config(format!(
                "FlashVsrConfig dim {} != heads * head_dim ({expected_dim})",
                self.dim
            )));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(Error::Config(format!(
                "FlashVsrConfig heads {} must be divisible by kv_heads {}",
                self.heads, self.kv_heads
            )));
        }
        if self.hidden == 0 || self.condition_channels == 0 || self.spatial_head_dim == 0 || self.upscale_factor == 0 {
            return Err(Error::Config(format!(
                "FlashVsrConfig requires positive hidden/condition_channels/spatial_head_dim/upscale_factor, got ({}, {}, {}, {})",
                self.hidden, self.condition_channels, self.spatial_head_dim, self.upscale_factor
            )));
        }
        if self.encoder_channels.contains(&0) {
            return Err(Error::Config(format!(
                "FlashVsrConfig encoder_channels {:?} must all be positive",
                self.encoder_channels
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::Config(format!(
                "FlashVsrConfig rope_theta {} must be finite and positive",
                self.rope_theta
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Error::Config(format!(
                "FlashVsrConfig norm_eps {} must be finite and positive",
                self.norm_eps
            )));
        }
        let mut span_sum: usize = 0;
        for (ax, &span) in self.rope_spans.iter().enumerate() {
            if span == 0 || !span.is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "FlashVsrConfig rope_spans[{ax}] = {span} must be positive and even"
                )));
            }
            span_sum = span_sum
                .checked_add(span)
                .ok_or_else(|| Error::Config("FlashVsrConfig rope_spans sum overflow".into()))?;
        }
        if span_sum != self.head_dim {
            return Err(Error::Config(format!(
                "FlashVsrConfig sum(rope_spans) = {span_sum} != head_dim {}",
                self.head_dim
            )));
        }
        for (name, win) in [("cond_window", self.cond_window), ("video_window", self.video_window)] {
            if win[0] < 2 || win[1] < 2 || !win[0].is_multiple_of(2) || !win[1].is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "FlashVsrConfig {name} {win:?} must have even dimensions >= 2"
                )));
            }
        }
        let _ = self.residual_out_channels()?;
        Ok(())
    }

    /// Key/value projection total width (`kv_heads * head_dim = 128`).
    #[inline]
    pub fn kv_dim(&self) -> Result<usize> {
        self.kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::Config("FlashVsrConfig kv_dim overflow".into()))
    }

    /// Output pixel-shuffle factor (`FLASH_ENCODER_SCALE * upscale_factor = 16`).
    #[inline]
    pub fn shuffle_factor(&self) -> Result<usize> {
        FLASH_ENCODER_SCALE
            .checked_mul(self.upscale_factor)
            .ok_or_else(|| Error::Config("FlashVsrConfig shuffle_factor overflow".into()))
    }

    /// Output channels of `residual_projection` (`3 * shuffle^2 = 768`).
    #[inline]
    pub fn residual_out_channels(&self) -> Result<usize> {
        let s = self.shuffle_factor()?;
        s.checked_mul(s)
            .and_then(|s2| s2.checked_mul(3))
            .ok_or_else(|| Error::Config("FlashVsrConfig residual_out_channels overflow".into()))
    }

    /// Single-source-of-truth [`WeightManifest`] generated directly by [`FlashVsr::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let loader = WeightLoader::manifest();
        let _ = FlashVsr::load(&loader, self)?;
        Ok(loader.finish_manifest())
    }

    /// Exact expected tensors derived directly from [`Self::manifest`].
    pub fn expected_tensors(&self) -> Result<Vec<ExpectedTensor>> {
        Ok(self.manifest()?.to_expected_tensors())
    }

    /// Infer [`FlashVsrConfig`] from a `tensorfs` `flash` component's tensor shapes.
    pub fn from_component(component: &Component) -> Result<Self> {
        let shape_of = |key: &str| -> Result<&[u64]> {
            component
                .tensors
                .iter()
                .find(|t| t.key == key)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| Error::Weights(format!("FlashVSR component missing tensor {key:?}")))
        };

        let expect_rank = |key: &str, rank: usize| -> Result<&[u64]> {
            let sh = shape_of(key)?;
            if sh.len() != rank {
                return Err(Error::Config(format!(
                    "FlashVSR {key} expected {rank}D shape, got {sh:?}"
                )));
            }
            Ok(sh)
        };

        let c0 = expect_rank("lr_encoder.layers.0.weight", 4)?;
        let c2 = expect_rank("lr_encoder.layers.2.weight", 4)?;
        let c4 = expect_rank("lr_encoder.layers.4.weight", 4)?;
        let c6 = expect_rank("lr_encoder.layers.6.weight", 4)?;
        let cond_proj = expect_rank("condition_encoder.projection.weight", 4)?;
        let key_w = expect_rank("backbone.blocks.0.attention.key.weight", 2)?;
        let knorm = expect_rank("backbone.blocks.0.attention.key_norm.weight", 1)?;
        let down_w = expect_rank("backbone.blocks.0.feed_forward.down.weight", 2)?;
        let sp_w = expect_rank("spatial_head.0.weight", 2)?;
        let res_w = expect_rank("residual_projection.weight", 2)?;

        let dim = c6[0] as usize;
        let head_dim = knorm[0] as usize;
        let kv_dim = key_w[0] as usize;
        if head_dim == 0 || !dim.is_multiple_of(head_dim) || !kv_dim.is_multiple_of(head_dim) {
            return Err(Error::Config(format!(
                "FlashVSR incompatible dims: dim={dim}, kv_dim={kv_dim}, head_dim={head_dim}"
            )));
        }
        let heads = dim / head_dim;
        let kv_heads = kv_dim / head_dim;
        let hidden = down_w[1] as usize;
        let condition_channels = cond_proj[1] as usize;
        let spatial_head_dim = sp_w[0] as usize;
        let res_out = res_w[0] as usize;
        if !res_out.is_multiple_of(3) {
            return Err(Error::Config(format!(
                "FlashVSR residual_projection out dim {res_out} not divisible by 3"
            )));
        }
        let shuffle_sq = res_out / 3;
        let shuffle = (shuffle_sq as f64).sqrt().round() as usize;
        if shuffle * shuffle != shuffle_sq || !shuffle.is_multiple_of(FLASH_ENCODER_SCALE) {
            return Err(Error::Config(format!(
                "FlashVSR residual_projection out dim {res_out} is not 3 * (4 * scale)^2"
            )));
        }
        let upscale_factor = shuffle / FLASH_ENCODER_SCALE;

        let depth = component
            .tensors
            .iter()
            .filter_map(|t| {
                let rest = t.key.strip_prefix("backbone.blocks.")?;
                let idx_str = rest.split('.').next()?;
                idx_str.parse::<usize>().ok()
            })
            .max()
            .map(|m| m + 1)
            .ok_or_else(|| Error::Weights("FlashVSR component contains no backbone.blocks.<i/> tensors".into()))?;

        let variant = [
            FlashVariant::HalfS,
            FlashVariant::S,
            FlashVariant::M,
            FlashVariant::B,
            FlashVariant::L,
            FlashVariant::Xl,
        ]
        .into_iter()
        .find(|v| v.dimensions() == Some((depth, dim, heads, kv_heads)))
        .unwrap_or(FlashVariant::Custom);

        let mut cfg = Self::canonical();
        cfg.variant = variant;
        cfg.depth = depth;
        cfg.dim = dim;
        cfg.heads = heads;
        cfg.kv_heads = kv_heads;
        cfg.head_dim = head_dim;
        cfg.hidden = hidden;
        cfg.condition_channels = condition_channels;
        cfg.encoder_channels = [c0[0] as usize, c2[0] as usize, c4[0] as usize];
        cfg.spatial_head_dim = spatial_head_dim;
        cfg.upscale_factor = upscale_factor;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Combined configuration for both RelayVSR components (`wan` + `flash`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelayVsrConfig {
    pub wan: WanVsrConfig,
    pub flash: FlashVsrConfig,
}

impl Default for RelayVsrConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl RelayVsrConfig {
    /// Canonical RelayVSR checkpoint configuration (`kopper/relayvsr@0.2.0`).
    pub fn canonical() -> Self {
        Self {
            wan: WanVsrConfig::canonical(),
            flash: FlashVsrConfig::canonical(),
        }
    }

    /// Compact valid paired configuration for fast deterministic CPU unit tests.
    pub fn tiny_test() -> Self {
        Self {
            wan: WanVsrConfig::tiny_test(),
            flash: FlashVsrConfig::tiny_test(),
        }
    }

    /// Validate both `wan` and `flash` configurations plus cross-component channel compatibility.
    pub fn validate(&self) -> Result<()> {
        self.wan.validate()?;
        self.flash.validate()?;
        if self.wan.out_channels != self.flash.condition_channels {
            return Err(Error::Config(format!(
                "RelayVsrConfig mismatch: wan.out_channels ({}) != flash.condition_channels ({})",
                self.wan.out_channels, self.flash.condition_channels
            )));
        }
        Ok(())
    }
}

/// Detect whether a `tensorfs` component matches the 834-tensor `WanVSR` topology.
pub fn looks_like_wan_vsr_component(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("patch_embedding.weight")
        && has("lq_proj.conv1.weight")
        && has("lq_proj.norm1.weight")
        && has("lq_proj.out_proj.weight")
        && has("prompt_embeds")
        && has("blocks.0.attn1.norm_q.weight")
        && has("blocks.0.scale_shift_table")
}

/// Detect whether a `tensorfs` component matches the 200-tensor `FlashVSR` topology.
pub fn looks_like_flash_vsr_component(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("lr_encoder.layers.0.weight")
        && has("condition_encoder.projection.weight")
        && has("video_type_embedding")
        && has("condition_type_embedding")
        && has("backbone.blocks.0.attention.condition_key.weight")
        && has("backbone.blocks.0.attention.key_norm.weight")
        && has("backbone.blocks.0.attention.value_norm.weight")
        && has("residual_projection.weight")
}

/// RelayVSR architecture descriptor implementing [`DitArchitecture`] (`ModelFamily::RelayVsr`).
#[derive(Debug, Clone)]
pub struct RelayVsrModel {
    pub config: RelayVsrConfig,
}

impl Default for RelayVsrModel {
    fn default() -> Self {
        Self::canonical()
    }
}

impl RelayVsrModel {
    /// Construct a `RelayVsrModel` from validated configuration.
    pub fn new(config: RelayVsrConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Canonical `RelayVSR` model (`WanVSR` 834 tensors + `FlashVSR` 200 tensors).
    pub fn canonical() -> Self {
        Self {
            config: RelayVsrConfig::canonical(),
        }
    }

    /// Single-source-of-truth 834-tensor `WanVSR` manifest.
    pub fn wan_manifest(&self) -> Result<WeightManifest> {
        self.config.wan.manifest()
    }

    /// Single-source-of-truth 200-tensor `FlashVSR` manifest.
    pub fn flash_manifest(&self) -> Result<WeightManifest> {
        self.config.flash.manifest()
    }

    /// Expected `WanVSR` tensors (`834` for canonical config).
    pub fn wan_expected_tensors(&self) -> Result<Vec<ExpectedTensor>> {
        self.config.wan.expected_tensors()
    }

    /// Expected `FlashVSR` tensors (`200` for canonical config).
    pub fn flash_expected_tensors(&self) -> Result<Vec<ExpectedTensor>> {
        self.config.flash.expected_tensors()
    }
}

impl DitArchitecture for RelayVsrModel {
    fn family(&self) -> ModelFamily {
        ModelFamily::RelayVsr
    }

    fn variant_name(&self) -> String {
        if self.config == RelayVsrConfig::canonical() {
            "relayvsr-wan2.2-ti2v-5b-flash-s".to_owned()
        } else {
            format!(
                "relayvsr-custom-wan{}l-flash{}l",
                self.config.wan.num_layers, self.config.flash.depth
            )
        }
    }

    fn component_name(&self) -> &'static str {
        WAN_COMPONENT_NAME
    }

    fn class_names(&self) -> &'static [&'static str] {
        &[ARCHITECTURE_NAME, "WanVSR", "FlashVSR"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.config
            .wan
            .expected_tensors()
            .expect("validated WanVsrConfig manifest")
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.config
            .wan
            .manifest()
            .expect("validated WanVsrConfig manifest")
            .to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let ph = (geom.height as u64).div_ceil(32).max(1);
        let pw = (geom.width as u64).div_ceil(32).max(1);
        let tokens = ph * pw * (geom.batch.max(1) as u64);
        let d = self.config.wan.dim as u64;
        let ffn = self.config.wan.ffn_dim as u64;
        let ring = self.config.wan.ring_keyframes as u64;
        // Hidden states + QKV + ring KV slice + FFN scratch in BF16 (2 bytes/elem) + headroom.
        let hidden_bytes = tokens * d * 2;
        let ffn_bytes = tokens * ffn * 2;
        let ring_kv_bytes = tokens * d * 2 * 2 * ring;
        (hidden_bytes * 6 + ffn_bytes * 2 + ring_kv_bytes).max(64 * 1024 * 1024)
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, _steps: usize, _turbo: bool) -> Vec<f64> {
        // RelayVSR WanVSR is distilled to a single denoising step at t = 1000.0 (sigma = 1.0).
        vec![self.config.wan.fixed_timestep / 1000.0]
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let d = self.config.wan.dim;
        let ff = self.config.wan.ffn_dim;
        let heads = self.config.wan.num_heads;
        let head_dim = self.config.wan.head_dim;
        let ph = (geom.height as usize).div_ceil(32).max(1);
        let pw = (geom.width as usize).div_ceil(32).max(1);
        let seq_len = ph * pw;
        let p = format!("blocks.{block_index}");
        let fused = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let lin = |label: &str, suf: &str, inf: usize, outf: usize| BlockKernelOp::Linear {
            label: label.into(),
            weight_key: format!("{p}.{suf}"),
            in_features: inf,
            out_features: outf,
            lane,
        };
        let block_bytes = self
            .config
            .wan
            .manifest()
            .ok()
            .and_then(|m| m.groups.iter().find(|g| g.name == p).map(|g| g.aligned_bytes))
            .unwrap_or(0);
        BlockGraphSpec {
            block_index,
            name: p.clone(),
            region_bytes: block_bytes,
            estimated_ms: 4.5,
            ops: vec![
                BlockKernelOp::ModulatedNorm {
                    label: "norm1_adaln".into(),
                    hidden_dim: d,
                    fused_with_quant: fused,
                },
                lin("attn1_q", "attn1.to_q.weight", d, d),
                lin("attn1_k", "attn1.to_k.weight", d, d),
                lin("attn1_v", "attn1.to_v.weight", d, d),
                BlockKernelOp::QkRmsNormRope {
                    label: "attn1_qk_rms_3drope".into(),
                    heads,
                    head_dim,
                    interleaved: true,
                },
                BlockKernelOp::Attention {
                    label: "window_2d_ring_sdpa".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                lin("attn1_out", "attn1.to_out.0.weight", d, d),
                lin("attn2_q", "attn2.to_q.weight", d, d),
                lin("attn2_k", "attn2.to_k.weight", d, d),
                lin("attn2_v", "attn2.to_v.weight", d, d),
                BlockKernelOp::Attention {
                    label: "cross_prompt_sdpa".into(),
                    heads,
                    head_dim,
                    seq_len: self.config.wan.text_tokens,
                },
                lin("attn2_out", "attn2.to_out.0.weight", d, d),
                BlockKernelOp::ModulatedNorm {
                    label: "norm3_adaln".into(),
                    hidden_dim: d,
                    fused_with_quant: fused,
                },
                lin("ffn_proj", "ffn.net.0.proj.weight", d, ff),
                lin("ffn_out", "ffn.net.2.weight", ff, d),
            ],
        }
    }
}
