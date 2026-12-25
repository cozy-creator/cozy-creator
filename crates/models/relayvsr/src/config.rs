//! RelayVSR configuration, upfront validation, and `cozytensors/2` config deserialization.

use serde::{Deserialize, Serialize};
use strassen::{Error, Result};
use tensorfs::format::{
    COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN, Component, Header, V2_REQUIRED_ERROR,
};

macro_rules! ensure_cfg {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return Err(Error::Config(format!($($arg)+)));
        }
    };
}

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

/// Fixed one-step distilled diffusion timestep (`t = 1000.0`, `sigma = 1.0`).
pub const WAN_FIXED_TIMESTEP: f64 = 1000.0;

/// Pixel-unshuffle downscale factor inside `WanVSR::lq_proj`.
pub const WAN_LQ_UNSHUFFLE_FACTOR: usize = 16;

/// Spatial downscale factor of `FlashVSR::lr_encoder` (strides `2, 2, 1`).
pub const FLASH_ENCODER_SCALE: usize = 4;

/// Input LR frame replicate-padding alignment (`STRIDE = 8`, yielding `4 * 8 = 32` at 4× scale).
pub const FRAME_STRIDE: usize = 8;

fn validate_rope_spans(name: &str, spans: [usize; 3], head_dim: usize) -> Result<()> {
    let mut sum = 0usize;
    for (ax, span) in spans.into_iter().enumerate() {
        ensure_cfg!(
            span > 0 && span.is_multiple_of(2),
            "{name} rope_spans[{ax}] = {span} must be positive and even"
        );
        sum = sum
            .checked_add(span)
            .ok_or_else(|| Error::Config(format!("{name} rope_spans sum overflow")))?;
    }
    ensure_cfg!(
        sum == head_dim,
        "{name} sum(rope_spans) = {sum} != head_dim {head_dim}"
    );
    Ok(())
}

/// Configuration for `WanVSR` (one-step distilled Wan2.2-TI2V-5B keyframe denoiser, 834 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WanVsrConfig {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub num_layers: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub text_dim: usize,
    pub text_tokens: usize,
    pub freq_dim: usize,
    pub patch_size: [usize; 3],
    pub eps: f32,
    pub lq_proj_hidden_dim1: usize,
    pub lq_proj_hidden_dim2: usize,
    pub rope_spans: [usize; 3],
    pub window_size: SpatialWindow,
    pub ring_keyframes: usize,
    pub temporal_rope_training_frames: usize,
    pub fixed_timestep: f64,
}

impl Default for WanVsrConfig {
    /// Canonical RelayVSR `WanVSR` (`refvsr-wan-v1`, 834 tensors).
    fn default() -> Self {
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
}

impl WanVsrConfig {
    /// Validate all structural hyperparameters upfront.
    pub fn validate(&self) -> Result<()> {
        ensure_cfg!(
            self.dim > 0
                && self.num_heads > 0
                && self.head_dim > 0
                && self.ffn_dim > 0
                && self.num_layers > 0
                && self.in_channels > 0
                && self.out_channels > 0
                && self.text_dim > 0
                && self.text_tokens > 0
                && self.lq_proj_hidden_dim1 > 0
                && self.lq_proj_hidden_dim2 > 0
                && self.window_size[0] > 0
                && self.window_size[1] > 0
                && self.ring_keyframes > 0
                && self.temporal_rope_training_frames > 0,
            "WanVsrConfig requires positive dimensions, layers, channels, window, and ring sizes"
        );
        let expected_dim = self
            .num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::Config("WanVsrConfig num_heads * head_dim overflow".into()))?;
        ensure_cfg!(
            self.dim == expected_dim,
            "WanVsrConfig dim {} != num_heads * head_dim ({expected_dim})",
            self.dim
        );
        ensure_cfg!(
            self.freq_dim >= 2 && self.freq_dim.is_multiple_of(2),
            "WanVsrConfig freq_dim {} must be even and >= 2",
            self.freq_dim
        );
        ensure_cfg!(
            self.patch_size[0] == 1 && self.patch_size[1] > 0 && self.patch_size[2] > 0,
            "WanVsrConfig patch_size {:?} must have patch_t == 1 and positive spatial patch",
            self.patch_size
        );
        ensure_cfg!(
            self.eps.is_finite() && self.eps > 0.0,
            "WanVsrConfig eps {} must be finite and positive",
            self.eps
        );
        validate_rope_spans("WanVsrConfig", self.rope_spans, self.head_dim)?;
        ensure_cfg!(
            self.ring_keyframes <= self.temporal_rope_training_frames,
            "WanVsrConfig ring_keyframes ({}) must be <= temporal_rope_training_frames ({})",
            self.ring_keyframes,
            self.temporal_rope_training_frames
        );
        ensure_cfg!(
            self.fixed_timestep.is_finite() && self.fixed_timestep >= 0.0,
            "WanVsrConfig fixed_timestep {} must be finite and non-negative",
            self.fixed_timestep
        );
        let _ = self.proj_out_dim()?;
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

    /// Deserialize and validate [`WanVsrConfig`] from a `cozytensors/2` component's canonical
    /// `config` map (`arch == cozy.relayvsr.wan/1`).
    pub fn from_config(component: &Component) -> Result<Self> {
        ensure_cfg!(
            !component.config.is_empty(),
            "WanVSR component '{}' has empty config; {V2_REQUIRED_ERROR}",
            component.name
        );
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
    pub variant: FlashVariant,
    pub depth: usize,
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub condition_channels: usize,
    pub encoder_channels: [usize; 3],
    pub spatial_head_dim: usize,
    pub upscale_factor: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub rope_spans: [usize; 3],
    pub cond_window: SpatialWindow,
    pub video_window: SpatialWindow,
    pub history_frames: usize,
}

impl Default for FlashVsrConfig {
    /// Canonical RelayVSR `FlashVSR` (`refvsr-flash-v1` variant `S`, 200 tensors).
    fn default() -> Self {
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
}

impl FlashVsrConfig {
    /// Validate all `FlashVSR` structural hyperparameters upfront.
    pub fn validate(&self) -> Result<()> {
        ensure_cfg!(
            self.depth > 0
                && self.dim > 0
                && self.heads > 0
                && self.kv_heads > 0
                && self.head_dim > 0
                && self.hidden > 0
                && self.condition_channels > 0
                && self.spatial_head_dim > 0
                && self.upscale_factor > 0
                && !self.encoder_channels.contains(&0),
            "FlashVsrConfig requires positive dimensions, heads, channels, and upscale_factor"
        );
        let expected_dim = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::Config("FlashVsrConfig heads * head_dim overflow".into()))?;
        ensure_cfg!(
            self.dim == expected_dim,
            "FlashVsrConfig dim {} != heads * head_dim ({expected_dim})",
            self.dim
        );
        ensure_cfg!(
            self.heads.is_multiple_of(self.kv_heads),
            "FlashVsrConfig heads {} must be divisible by kv_heads {}",
            self.heads,
            self.kv_heads
        );
        ensure_cfg!(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "FlashVsrConfig rope_theta {} must be finite and positive",
            self.rope_theta
        );
        ensure_cfg!(
            self.norm_eps.is_finite() && self.norm_eps > 0.0,
            "FlashVsrConfig norm_eps {} must be finite and positive",
            self.norm_eps
        );
        validate_rope_spans("FlashVsrConfig", self.rope_spans, self.head_dim)?;
        for (name, win) in [
            ("cond_window", self.cond_window),
            ("video_window", self.video_window),
        ] {
            ensure_cfg!(
                win[0] >= 2 && win[1] >= 2 && win[0].is_multiple_of(2) && win[1].is_multiple_of(2),
                "FlashVsrConfig {name} {win:?} must have even dimensions >= 2"
            );
        }
        let _ = self.kv_dim()?;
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

    /// Deserialize and validate [`FlashVsrConfig`] from a `cozytensors/2` component's canonical
    /// `config` map (`arch == cozy.relayvsr.flash/1`).
    pub fn from_config(component: &Component) -> Result<Self> {
        ensure_cfg!(
            !component.config.is_empty(),
            "FlashVSR component '{}' has empty config; {V2_REQUIRED_ERROR}",
            component.name
        );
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
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RelayVsrConfig {
    pub wan: WanVsrConfig,
    pub flash: FlashVsrConfig,
}

impl RelayVsrConfig {
    /// Validate both `wan` and `flash` configurations plus cross-component channel compatibility.
    pub fn validate(&self) -> Result<()> {
        self.wan.validate()?;
        self.flash.validate()?;
        ensure_cfg!(
            self.wan.out_channels == self.flash.condition_channels,
            "RelayVsrConfig mismatch: wan.out_channels ({}) != flash.condition_channels ({})",
            self.wan.out_channels,
            self.flash.condition_channels
        );
        Ok(())
    }
}
