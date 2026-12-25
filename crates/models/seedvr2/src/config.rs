//! SeedVR2 7B configuration, validation, and `cozytensors/2` config deserialization.

use serde::{Deserialize, Serialize};
use strassen::{Error, Result};
use tensorfs::format::{
    COZY_ARCH_SEEDVR2_DIT, COZY_ARCH_SEEDVR2_VAE, Component, Header, V2_REQUIRED_ERROR,
};

macro_rules! ensure_cfg {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return Err(Error::Config(format!($($arg)+)));
        }
    };
}

/// Canonical architecture identifier (`model` component config `architecture`).
pub const ARCHITECTURE_NAME: &str = "SeedVR2-7B";

/// Default SeedVR2 7B model reference (`bytedance-seed/seedvr2-7b@0.1.1`, `bf16` + `int8` lanes).
pub const DEFAULT_MODEL_ID: &str = "bytedance-seed/seedvr2-7b@0.1.1";

/// Checkpoint component names (`bytedance-seed/seedvr2-7b@0.1.1`).
pub const DIT_COMPONENT_NAME: &str = "dit";
pub const VAE_COMPONENT_NAME: &str = "vae";
pub const CONDITIONING_COMPONENT_NAME: &str = "conditioning";

/// Fixed one-step distilled diffusion schedule endpoint (`t = 1000.0`, `sigma = 1.0`).
pub const SEEDVR2_FIXED_TIMESTEP: f64 = 1000.0;

/// Maximum DiT 2×2 patch tokens restored together in one temporal piece (matches upstream `PIECE`).
pub const SEEDVR2_DIT_MAX_PIECE_TOKENS: usize = 131_072;

/// Configuration for `NaDiT` (SeedVR2 7B Native-Resolution Diffusion Transformer, 1128 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SeedVr2DitConfig {
    pub vid_in_channels: usize,
    pub vid_out_channels: usize,
    pub vid_dim: usize,
    pub txt_in_dim: usize,
    pub txt_dim: usize,
    pub sinusoidal_dim: usize,
    pub emb_dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub expand_ratio: usize,
    pub norm_eps: f32,
    pub patch_size: [usize; 3],
    pub num_layers: usize,
    pub window: [usize; 3],
    pub text_tokens: usize,
    pub rope_freq_count: usize,
    pub rope_max_freq: f32,
}

impl Default for SeedVr2DitConfig {
    /// Canonical SeedVR2 7B `NaDiT` (`configs_7b/main.yaml`, 1128 tensors).
    fn default() -> Self {
        Self {
            vid_in_channels: 33,
            vid_out_channels: 16,
            vid_dim: 3072,
            txt_in_dim: 5120,
            txt_dim: 3072,
            sinusoidal_dim: 256,
            emb_dim: 6 * 3072,
            heads: 24,
            head_dim: 128,
            expand_ratio: 4,
            norm_eps: 1e-5,
            patch_size: [1, 2, 2],
            num_layers: 36,
            window: [4, 3, 3],
            text_tokens: 58,
            rope_freq_count: 10,
            rope_max_freq: 256.0,
        }
    }
}

impl SeedVr2DitConfig {
    pub fn validate(&self) -> Result<()> {
        ensure_cfg!(
            self.vid_dim > 0
                && self.txt_dim > 0
                && self.heads > 0
                && self.head_dim > 0
                && self.num_layers > 0
                && self.expand_ratio > 0
                && self.text_tokens > 0,
            "SeedVr2DitConfig requires positive dims, heads, layers, expand_ratio, and text_tokens"
        );
        ensure_cfg!(
            self.vid_dim == self.heads * self.head_dim && self.txt_dim == self.vid_dim,
            "SeedVr2DitConfig vid_dim={} txt_dim={} must equal heads*head_dim={}",
            self.vid_dim,
            self.txt_dim,
            self.heads * self.head_dim
        );
        ensure_cfg!(
            self.emb_dim == 6 * self.vid_dim,
            "SeedVr2DitConfig emb_dim={} must equal 6*vid_dim={}",
            self.emb_dim,
            6 * self.vid_dim
        );
        ensure_cfg!(
            self.vid_in_channels == self.vid_out_channels * 2 + 1,
            "SeedVr2DitConfig vid_in_channels={} must equal 2*vid_out_channels+1={}",
            self.vid_in_channels,
            self.vid_out_channels * 2 + 1
        );
        ensure_cfg!(
            self.patch_size == [1, 2, 2],
            "SeedVr2DitConfig requires patch_size [1, 2, 2], got {:?}",
            self.patch_size
        );
        ensure_cfg!(
            self.norm_eps.is_finite() && self.norm_eps > 0.0,
            "SeedVr2DitConfig norm_eps must be finite and positive"
        );
        ensure_cfg!(
            self.rope_freq_count * 6 <= self.head_dim,
            "SeedVr2DitConfig 6*rope_freq_count={} exceeds head_dim={}",
            self.rope_freq_count * 6,
            self.head_dim
        );
        Ok(())
    }

    pub fn patch_in_dim(&self) -> usize {
        self.vid_in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    pub fn patch_out_dim(&self) -> usize {
        self.vid_out_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        self.vid_dim * self.expand_ratio
    }

    /// Deserialize and validate [`SeedVr2DitConfig`] from a `cozytensors/2` component's canonical
    /// `config` map (`arch == cozy.seedvr2.dit/1`).
    pub fn from_config(dit: &Component) -> Result<Self> {
        ensure_cfg!(
            !dit.config.is_empty(),
            "SeedVR2 dit component '{}' has empty config; {V2_REQUIRED_ERROR}",
            dit.name
        );
        let cfg: Self = serde_json::from_value(serde_json::Value::Object(dit.config.clone()))
            .map_err(|e| {
                Error::Config(format!(
                    "parse SeedVr2DitConfig from component '{}': {e}",
                    dit.name
                ))
            })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Locate the `cozy.seedvr2.dit/1` component in a `cozytensors/2` header and parse its config.
    pub fn from_v2_header(header: &Header) -> Result<(String, Self)> {
        if !header.is_v2() {
            return Err(Error::Weights(V2_REQUIRED_ERROR.into()));
        }
        let comp = header
            .component(DIT_COMPONENT_NAME)
            .filter(|c| header.component_arch(&c.name) == Some(COZY_ARCH_SEEDVR2_DIT))
            .or_else(|| {
                header
                    .components()
                    .iter()
                    .find(|c| header.component_arch(&c.name) == Some(COZY_ARCH_SEEDVR2_DIT))
            })
            .ok_or_else(|| {
                Error::Weights(format!(
                    "checkpoint has no `{COZY_ARCH_SEEDVR2_DIT}` component"
                ))
            })?;
        Ok((comp.name.clone(), Self::from_config(comp)?))
    }
}

/// Configuration for `VideoAutoencoderKLWrapper` (`s8_c16_t4_inflation_sd3.yaml`, 250 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SeedVr2VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: [usize; 4],
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub temporal_scale_num: usize,
    pub spatial_downsample_factor: usize,
    pub temporal_downsample_factor: usize,
    pub slicing_sample_min_size: usize,
    pub slicing_latent_min_size: usize,
    pub scaling_factor: f32,
}

impl Default for SeedVr2VaeConfig {
    /// Canonical SeedVR2 7B 3D Causal VAE (`s8_c16_t4_inflation_sd3.yaml`, 250 tensors).
    fn default() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: [128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            temporal_scale_num: 2,
            spatial_downsample_factor: 8,
            temporal_downsample_factor: 4,
            slicing_sample_min_size: 4,
            slicing_latent_min_size: 1,
            scaling_factor: 0.9152,
        }
    }
}

impl SeedVr2VaeConfig {
    pub fn validate(&self) -> Result<()> {
        ensure_cfg!(
            self.in_channels == 3 && self.out_channels == 3,
            "SeedVr2VaeConfig requires 3 RGB channels"
        );
        ensure_cfg!(
            self.latent_channels > 0 && self.layers_per_block > 0 && self.norm_num_groups > 0,
            "SeedVr2VaeConfig requires positive channels/layers/groups"
        );
        for &c in &self.block_out_channels {
            ensure_cfg!(
                c > 0 && c.is_multiple_of(self.norm_num_groups),
                "SeedVr2VaeConfig block channel {c} not divisible by norm_num_groups {}",
                self.norm_num_groups
            );
        }
        ensure_cfg!(
            self.scaling_factor.is_finite() && self.scaling_factor > 0.0,
            "SeedVr2VaeConfig scaling_factor must be positive"
        );
        Ok(())
    }

    /// Whether encoder `down_blocks[i]` downsamples temporally (`i >= 4 - temporal_scale_num - 1`).
    pub fn down_block_is_temporal(&self, block_idx: usize) -> bool {
        block_idx < 3 && block_idx >= 4usize.saturating_sub(self.temporal_scale_num + 1)
    }

    /// Whether decoder `up_blocks[i]` upsamples temporally (`i < temporal_scale_num`).
    pub fn up_block_is_temporal(&self, block_idx: usize) -> bool {
        block_idx < self.temporal_scale_num
    }

    /// Deserialize and validate [`SeedVr2VaeConfig`] from a `cozytensors/2` component's canonical
    /// `config` map (`arch == cozy.seedvr2.vae/1`).
    pub fn from_config(vae: &Component) -> Result<Self> {
        ensure_cfg!(
            !vae.config.is_empty(),
            "SeedVR2 vae component '{}' has empty config; {V2_REQUIRED_ERROR}",
            vae.name
        );
        let cfg: Self = serde_json::from_value(serde_json::Value::Object(vae.config.clone()))
            .map_err(|e| {
                Error::Config(format!(
                    "parse SeedVr2VaeConfig from component '{}': {e}",
                    vae.name
                ))
            })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Locate the `cozy.seedvr2.vae/1` component in a `cozytensors/2` header and parse its config.
    pub fn from_v2_header(header: &Header) -> Result<(String, Self)> {
        if !header.is_v2() {
            return Err(Error::Weights(V2_REQUIRED_ERROR.into()));
        }
        let comp = header
            .component(VAE_COMPONENT_NAME)
            .filter(|c| header.component_arch(&c.name) == Some(COZY_ARCH_SEEDVR2_VAE))
            .or_else(|| {
                header
                    .components()
                    .iter()
                    .find(|c| header.component_arch(&c.name) == Some(COZY_ARCH_SEEDVR2_VAE))
            })
            .ok_or_else(|| {
                Error::Weights(format!(
                    "checkpoint has no `{COZY_ARCH_SEEDVR2_VAE}` component"
                ))
            })?;
        Ok((comp.name.clone(), Self::from_config(comp)?))
    }
}

/// Complete SeedVR2 7B model configuration (`NaDiT` + `VideoAutoencoderKLWrapper`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SeedVr2Config {
    pub dit: SeedVr2DitConfig,
    pub vae: SeedVr2VaeConfig,
}

impl SeedVr2Config {
    pub fn validate(&self) -> Result<()> {
        self.dit.validate()?;
        self.vae.validate()?;
        ensure_cfg!(
            self.dit.vid_out_channels == self.vae.latent_channels,
            "SeedVr2Config dit.vid_out_channels {} != vae.latent_channels {}",
            self.dit.vid_out_channels,
            self.vae.latent_channels
        );
        Ok(())
    }
}
