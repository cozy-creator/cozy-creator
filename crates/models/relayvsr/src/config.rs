//! RelayVSR configuration, upfront validation, checkpoint detection, and single-source-of-truth
//! 834-tensor (`WanVSR`) / 200-tensor (`FlashVSR`) weight specifications.

use serde::{Deserialize, Serialize};
use strassen::prelude::DType;
use strassen::{Error, Result};
use tensorfs::format::{
    COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN, Component, Header, V2_REQUIRED_ERROR,
};

/// Spatial 2D attention window `[rows, cols]`.
pub type SpatialWindow = [usize; 2];

/// Canonical architecture identifier (`config.json` `model.architecture`).
pub const ARCHITECTURE_NAME: &str = "RelayVSR";

/// Default RelayVSR model identifier (`kopper/relayvsr@0.2.1`, carrying `bf16` + `int8` lanes).
pub const DEFAULT_MODEL_ID: &str = "kopper/relayvsr@0.2.1";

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
#[serde(default)]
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
    /// Canonical RelayVSR `WanVSR` (`refvsr-wan-v1`, 834 tensors).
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

    /// Compact valid `WanVSR` config (`head_dim = 16`, CUDA `window_attention_3d`-compatible)
    /// for fast deterministic CPU tests and `sm_120` CUDA plan bind checks.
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
        let mut span_sum = 0usize;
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

    /// Exact tensor specification list (`834` tensors for [`Self::canonical`]).
    pub fn weight_specs(&self, dtype: DType) -> Result<Vec<(String, Vec<usize>, DType)>> {
        self.validate()?;
        let proj_out = self.proj_out_dim()?;
        let [pt, ph, pw] = self.patch_size;
        let unshuf_c = 3 * WAN_LQ_UNSHUFFLE_FACTOR * WAN_LQ_UNSHUFFLE_FACTOR;
        let d = self.dim;
        let mut specs = Vec::with_capacity(24 + self.num_layers * 27);
        let mut push = |key: String, shape: Vec<usize>| specs.push((key, shape, dtype));

        // 24 shared tensors.
        push("patch_embedding.weight".into(), vec![d, self.in_channels, pt, ph, pw]);
        push("patch_embedding.bias".into(), vec![d]);
        push("condition_embedder.time_embedder.linear_1.weight".into(), vec![d, self.freq_dim]);
        push("condition_embedder.time_embedder.linear_1.bias".into(), vec![d]);
        push("condition_embedder.time_embedder.linear_2.weight".into(), vec![d, d]);
        push("condition_embedder.time_embedder.linear_2.bias".into(), vec![d]);
        push("condition_embedder.time_proj.weight".into(), vec![6 * d, d]);
        push("condition_embedder.time_proj.bias".into(), vec![6 * d]);
        push("condition_embedder.text_embedder.linear_1.weight".into(), vec![d, self.text_dim]);
        push("condition_embedder.text_embedder.linear_1.bias".into(), vec![d]);
        push("condition_embedder.text_embedder.linear_2.weight".into(), vec![d, d]);
        push("condition_embedder.text_embedder.linear_2.bias".into(), vec![d]);
        push("lq_proj.conv1.weight".into(), vec![self.lq_proj_hidden_dim1, unshuf_c, 1, 1]);
        push("lq_proj.conv1.bias".into(), vec![self.lq_proj_hidden_dim1]);
        push("lq_proj.norm1.weight".into(), vec![self.lq_proj_hidden_dim1, 1, 1]);
        push(
            "lq_proj.conv2.weight".into(),
            vec![self.lq_proj_hidden_dim2, self.lq_proj_hidden_dim1, 3, 3],
        );
        push("lq_proj.conv2.bias".into(), vec![self.lq_proj_hidden_dim2]);
        push("lq_proj.norm2.weight".into(), vec![self.lq_proj_hidden_dim2, 1, 1]);
        push("lq_proj.out_proj.weight".into(), vec![d, self.lq_proj_hidden_dim2]);
        push("lq_proj.out_proj.bias".into(), vec![d]);
        push("proj_out.weight".into(), vec![proj_out, d]);
        push("proj_out.bias".into(), vec![proj_out]);
        push("scale_shift_table".into(), vec![1, 2, d]);
        push("prompt_embeds".into(), vec![1, self.text_tokens, self.text_dim]);

        // 27 tensors per transformer block.
        for i in 0..self.num_layers {
            let p = format!("blocks.{i}");
            for attn in ["attn1", "attn2"] {
                push(format!("{p}.{attn}.to_q.weight"), vec![d, d]);
                push(format!("{p}.{attn}.to_q.bias"), vec![d]);
                push(format!("{p}.{attn}.to_k.weight"), vec![d, d]);
                push(format!("{p}.{attn}.to_k.bias"), vec![d]);
                push(format!("{p}.{attn}.to_v.weight"), vec![d, d]);
                push(format!("{p}.{attn}.to_v.bias"), vec![d]);
                push(format!("{p}.{attn}.to_out.0.weight"), vec![d, d]);
                push(format!("{p}.{attn}.to_out.0.bias"), vec![d]);
                push(format!("{p}.{attn}.norm_q.weight"), vec![d]);
                push(format!("{p}.{attn}.norm_k.weight"), vec![d]);
            }
            push(format!("{p}.norm2.weight"), vec![d]);
            push(format!("{p}.norm2.bias"), vec![d]);
            push(format!("{p}.ffn.net.0.proj.weight"), vec![self.ffn_dim, d]);
            push(format!("{p}.ffn.net.0.proj.bias"), vec![self.ffn_dim]);
            push(format!("{p}.ffn.net.2.weight"), vec![d, self.ffn_dim]);
            push(format!("{p}.ffn.net.2.bias"), vec![d]);
            push(format!("{p}.scale_shift_table"), vec![1, 6, d]);
        }

        Ok(specs)
    }

    /// Deserialize and validate [`WanVsrConfig`] from a `cozytensors/2` component's canonical
    /// `config` map (`arch == cozy.relayvsr.wan/1`).
    pub fn from_config(component: &Component) -> Result<Self> {
        if component.config.is_empty() {
            return Err(Error::Config(format!(
                "WanVSR component '{}' has empty config; {V2_REQUIRED_ERROR}",
                component.name
            )));
        }
        let cfg: Self =
            serde_json::from_value(serde_json::Value::Object(component.config.clone())).map_err(
                |e| {
                    Error::Config(format!(
                        "parse WanVsrConfig from component '{}': {e}",
                        component.name
                    ))
                },
            )?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Locate the `cozy.relayvsr.wan/1` component in a `cozytensors/2` header and parse its config.
    pub fn from_v2_header(header: &Header) -> Result<(String, Self)> {
        if !header.is_v2() {
            return Err(Error::Weights(V2_REQUIRED_ERROR.into()));
        }
        let comp = header
            .component(WAN_COMPONENT_NAME)
            .filter(|c| header.component_arch(&c.name) == Some(COZY_ARCH_RELAYVSR_WAN))
            .or_else(|| {
                header
                    .components()
                    .iter()
                    .find(|c| header.component_arch(&c.name) == Some(COZY_ARCH_RELAYVSR_WAN))
            })
            .ok_or_else(|| {
                Error::Weights(format!(
                    "checkpoint has no `{COZY_ARCH_RELAYVSR_WAN}` component"
                ))
            })?;
        Ok((comp.name.clone(), Self::from_config(comp)?))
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

    /// Match `(depth, dim, heads, kv_heads)` to a named upstream variant (or `Custom`).
    pub fn from_dimensions(depth: usize, dim: usize, heads: usize, kv_heads: usize) -> Self {
        [
            Self::HalfS,
            Self::S,
            Self::M,
            Self::B,
            Self::L,
            Self::Xl,
        ]
        .into_iter()
        .find(|v| v.dimensions() == Some((depth, dim, heads, kv_heads)))
        .unwrap_or(Self::Custom)
    }
}

/// Configuration for `FlashVSR` (32M-parameter GQA streaming decoder, 200 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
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
    /// SwiGLU feed-forward hidden width (`1408`).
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

    /// Compact valid `FlashVSR` config (`head_dim = 16`, CUDA `window_attention_3d`-compatible)
    /// for fast deterministic CPU tests and `sm_120` CUDA plan bind checks.
    pub fn tiny_test() -> Self {
        Self {
            variant: FlashVariant::Custom,
            depth: 2,
            dim: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            hidden: 64,
            condition_channels: 8,
            encoder_channels: [8, 16, 16],
            spatial_head_dim: 32,
            upscale_factor: 4,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            rope_spans: [4, 6, 6],
            cond_window: [4, 4],
            video_window: [2, 2],
            history_frames: 1,
        }
    }

    /// Validate all `FlashVSR` structural hyperparameters upfront.
    pub fn validate(&self) -> Result<()> {
        if self.depth == 0
            || self.dim == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
        {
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
        if self.hidden == 0
            || self.condition_channels == 0
            || self.spatial_head_dim == 0
            || self.upscale_factor == 0
        {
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
        let mut span_sum = 0usize;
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
        for (name, win) in [
            ("cond_window", self.cond_window),
            ("video_window", self.video_window),
        ] {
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

    /// Exact tensor specification list (`200` tensors for [`Self::canonical`], including
    /// training-only `condition_rgb_projection` for 200/200 checkpoint bijection).
    pub fn weight_specs(&self, dtype: DType) -> Result<Vec<(String, Vec<usize>, DType)>> {
        self.validate()?;
        let kv_dim = self.kv_dim()?;
        let res_ch = self.residual_out_channels()?;
        let [c0, c1, c2] = self.encoder_channels;
        let d = self.dim;
        let mut specs = Vec::with_capacity(20 + self.depth * 18);
        let mut push = |key: String, shape: Vec<usize>| specs.push((key, shape, dtype));

        // 20 shared tensors.
        push("lr_encoder.layers.0.weight".into(), vec![c0, 3, 3, 3]);
        push("lr_encoder.layers.0.bias".into(), vec![c0]);
        push("lr_encoder.layers.2.weight".into(), vec![c1, c0, 3, 3]);
        push("lr_encoder.layers.2.bias".into(), vec![c1]);
        push("lr_encoder.layers.4.weight".into(), vec![c2, c1, 3, 3]);
        push("lr_encoder.layers.4.bias".into(), vec![c2]);
        push("lr_encoder.layers.6.weight".into(), vec![d, c2, 1, 1]);
        push("lr_encoder.layers.6.bias".into(), vec![d]);
        push("lr_encoder.norm.weight".into(), vec![d]);
        push("condition_encoder.projection.weight".into(), vec![d, self.condition_channels, 1, 1]);
        push("condition_encoder.projection.bias".into(), vec![d]);
        push("condition_encoder.norm.weight".into(), vec![d]);
        push("video_type_embedding".into(), vec![1, 1, d]);
        push("condition_type_embedding".into(), vec![1, 1, d]);
        push("spatial_head.0.weight".into(), vec![self.spatial_head_dim, d]);
        push("spatial_head.0.bias".into(), vec![self.spatial_head_dim]);
        push("residual_projection.weight".into(), vec![res_ch, self.spatial_head_dim]);
        push("residual_projection.bias".into(), vec![res_ch]);
        push("condition_rgb_projection.weight".into(), vec![res_ch, self.spatial_head_dim]);
        push("condition_rgb_projection.bias".into(), vec![res_ch]);

        // 18 tensors per transformer block.
        for i in 0..self.depth {
            let p = format!("backbone.blocks.{i}");
            push(format!("{p}.attention_norm.weight"), vec![d]);
            push(format!("{p}.attention.query.weight"), vec![d, d]);
            push(format!("{p}.attention.query.bias"), vec![d]);
            push(format!("{p}.attention.key.weight"), vec![kv_dim, d]);
            push(format!("{p}.attention.key.bias"), vec![kv_dim]);
            push(format!("{p}.attention.value.weight"), vec![kv_dim, d]);
            push(format!("{p}.attention.value.bias"), vec![kv_dim]);
            push(format!("{p}.attention.condition_key.weight"), vec![kv_dim, d]);
            push(format!("{p}.attention.condition_key.bias"), vec![kv_dim]);
            push(format!("{p}.attention.condition_value.weight"), vec![kv_dim, d]);
            push(format!("{p}.attention.condition_value.bias"), vec![kv_dim]);
            push(format!("{p}.attention.key_norm.weight"), vec![self.head_dim]);
            push(format!("{p}.attention.value_norm.weight"), vec![self.head_dim]);
            push(format!("{p}.attention.output.weight"), vec![d, d]);
            push(format!("{p}.attention.output.bias"), vec![d]);
            push(format!("{p}.feed_forward_norm.weight"), vec![d]);
            push(format!("{p}.feed_forward.gate_up_proj.weight"), vec![2 * self.hidden, d]);
            push(format!("{p}.feed_forward.down.weight"), vec![d, self.hidden]);
        }

        Ok(specs)
    }

    /// Deserialize and validate [`FlashVsrConfig`] from a `cozytensors/2` component's canonical
    /// `config` map (`arch == cozy.relayvsr.flash/1`).
    pub fn from_config(component: &Component) -> Result<Self> {
        if component.config.is_empty() {
            return Err(Error::Config(format!(
                "FlashVSR component '{}' has empty config; {V2_REQUIRED_ERROR}",
                component.name
            )));
        }
        let mut cfg: Self =
            serde_json::from_value(serde_json::Value::Object(component.config.clone())).map_err(
                |e| {
                    Error::Config(format!(
                        "parse FlashVsrConfig from component '{}': {e}",
                        component.name
                    ))
                },
            )?;
        if cfg.variant.dimensions() != Some((cfg.depth, cfg.dim, cfg.heads, cfg.kv_heads)) {
            cfg.variant = FlashVariant::from_dimensions(cfg.depth, cfg.dim, cfg.heads, cfg.kv_heads);
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Locate the `cozy.relayvsr.flash/1` component in a `cozytensors/2` header and parse its config.
    pub fn from_v2_header(header: &Header) -> Result<(String, Self)> {
        if !header.is_v2() {
            return Err(Error::Weights(V2_REQUIRED_ERROR.into()));
        }
        let comp = header
            .component(FLASH_COMPONENT_NAME)
            .filter(|c| header.component_arch(&c.name) == Some(COZY_ARCH_RELAYVSR_FLASH))
            .or_else(|| {
                header
                    .components()
                    .iter()
                    .find(|c| header.component_arch(&c.name) == Some(COZY_ARCH_RELAYVSR_FLASH))
            })
            .ok_or_else(|| {
                Error::Weights(format!(
                    "checkpoint has no `{COZY_ARCH_RELAYVSR_FLASH}` component"
                ))
            })?;
        Ok((comp.name.clone(), Self::from_config(comp)?))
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
    /// Canonical RelayVSR checkpoint configuration (`kopper/relayvsr@0.2.1`).
    pub fn canonical() -> Self {
        Self {
            wan: WanVsrConfig::canonical(),
            flash: FlashVsrConfig::canonical(),
        }
    }

    /// Compact valid paired configuration for fast deterministic CPU & bind tests.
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
