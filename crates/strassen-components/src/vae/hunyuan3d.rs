//! 3D Hunyuan VAE configuration; [`super::video_3d_net`] is the encoder and decoder.

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use crate::{Error, Result};

pub const HUNYUAN_IMAGE_3_VAE_TENSOR_COUNT: usize = 280;

pub const HUNYUAN_VIDEO_VAE_TENSOR_COUNT: usize = 248;

pub const HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR: f64 = 1.036_82;

pub const HUNYUAN_VIDEO_VAE_SCALING_FACTOR: f64 = 0.476_986;

/// Architectural variant of the 3D Hunyuan VAE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HunyuanVae3dVariant {
    /// Symmetric Conv3d + space-to-depth/depth-to-space DCAE (`Hunyuan-Image-3`, 280 keys).
    DcaeConv3d,
    /// Replicate-padded causal Conv3d + frame-causal mid attention (`Kandinsky-6` / HunyuanVideo, 248 keys).
    CausalVideo,
}

/// Configuration of the 3D Hunyuan VAE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HunyuanVae3dConfig {
    pub variant: HunyuanVae3dVariant,
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub ffactor_spatial: usize,
    pub ffactor_temporal: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub downsample_match_channel: bool,
    pub upsample_match_channel: bool,
    pub mid_block_add_attention: bool,
    pub clamp_output: bool,
    pub key_prefix: String,
}

impl HunyuanVae3dConfig {
    /// Canonical `Hunyuan-Image-3` `AutoencoderKLConv3D` (`f16t4`, `z=32`, 280 keys, `"vae."` prefix).
    pub fn hunyuan_image_3() -> Self {
        Self {
            variant: HunyuanVae3dVariant::DcaeConv3d, in_channels: 3, out_channels: 3,
            latent_channels: 32, block_out_channels: vec![128, 256, 512, 1024, 1024],
            layers_per_block: 2, ffactor_spatial: 16, ffactor_temporal: 4, norm_num_groups: 32,
            norm_eps: 1e-6, scaling_factor: HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR, shift_factor: 0.0,
            downsample_match_channel: true, upsample_match_channel: true,
            mid_block_add_attention: true, clamp_output: false, key_prefix: "vae.".to_owned(),
        }
    }

    /// Canonical `Kandinsky-6` `AutoencoderKLHunyuanVideo` (`f8t4`, `z=16`, 248 keys, no prefix).
    pub fn kandinsky_6() -> Self {
        Self {
            variant: HunyuanVae3dVariant::CausalVideo, in_channels: 3, out_channels: 3,
            latent_channels: 16, block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2, ffactor_spatial: 8, ffactor_temporal: 4, norm_num_groups: 32,
            norm_eps: 1e-6, scaling_factor: HUNYUAN_VIDEO_VAE_SCALING_FACTOR, shift_factor: 0.0,
            downsample_match_channel: false, upsample_match_channel: false,
            mid_block_add_attention: true, clamp_output: true, key_prefix: String::new(),
        }
    }

    /// Canonical `AutoencoderKLHunyuanVideo` preset (alias of [`Self::kandinsky_6`]).
    pub fn hunyuan_video() -> Self { Self::kandinsky_6() }

    pub fn tiny_dcae_conv3d() -> Self {
        Self {
            latent_channels: 4, block_out_channels: vec![8, 16, 16], layers_per_block: 1,
            ffactor_spatial: 4, ffactor_temporal: 2, norm_num_groups: 4, scaling_factor: 1.0,
            ..Self::hunyuan_image_3()
        }
    }

    pub fn tiny_causal_video() -> Self {
        Self {
            latent_channels: 4, block_out_channels: vec![4, 8, 8, 8], layers_per_block: 1,
            norm_num_groups: 2, ..Self::kandinsky_6()
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let json: serde_json::Value = component
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let is_dcae = component.class.name == "AutoencoderKLConv3D"
            || component.tensors.iter().any(|t| t.key.contains(".down.0.") || t.key.contains("mid.attn_1."));
        let mut cfg = if is_dcae { Self::hunyuan_image_3() } else { Self::kandinsky_6() };
        cfg.key_prefix = if component.tensors.iter().any(|t| t.key.starts_with("vae.")) { "vae.".into() } else { String::new() };
        let u = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let b = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);
        let f = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);
        if let Some(v) = u("in_channels") { cfg.in_channels = v; }
        if let Some(v) = u("out_channels") { cfg.out_channels = v; }
        if let Some(v) = u("latent_channels") { cfg.latent_channels = v; }
        if let Some(v) = u("layers_per_block") { cfg.layers_per_block = v; }
        if let Some(v) = u("norm_num_groups") { cfg.norm_num_groups = v; }
        if let Some(v) = u("ffactor_spatial").or_else(|| u("spatial_compression_ratio")) { cfg.ffactor_spatial = v; }
        if let Some(v) = u("ffactor_temporal").or_else(|| u("temporal_compression_ratio")) { cfg.ffactor_temporal = v; }
        if let Some(v) = f("scaling_factor") { cfg.scaling_factor = v; }
        if let Some(v) = f("shift_factor") { cfg.shift_factor = v; }
        if let Some(v) = b("mid_block_add_attention") { cfg.mid_block_add_attention = v; }
        if let Some(v) = b("downsample_match_channel") { cfg.downsample_match_channel = v; }
        if let Some(v) = b("upsample_match_channel") { cfg.upsample_match_channel = v; }
        if let Some(arr) = json.get("block_out_channels").and_then(serde_json::Value::as_array) {
            let ch: Vec<usize> = arr.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect();
            if !ch.is_empty() { cfg.block_out_channels = ch; }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.out_channels == 0 || self.latent_channels == 0
            || self.block_out_channels.is_empty() || self.block_out_channels.contains(&0)
            || self.layers_per_block == 0 || self.norm_num_groups == 0
            || !self.ffactor_spatial.is_power_of_two() || !self.ffactor_temporal.is_power_of_two()
            || !self.scaling_factor.is_finite() || self.scaling_factor <= 0.0 || !self.shift_factor.is_finite()
        {
            return Err(Error::Config(format!("invalid HunyuanVae3dConfig: {self:?}")));
        }
        Ok(())
    }

    /// Exact Diffusers `AutoencoderKLHunyuanVideo` per-level downsample stride / upsample factor.
    pub fn causal_level_factor(&self, level: usize) -> Option<(usize, usize, usize)> {
        let n = self.block_out_channels.len();
        let add_sp = level < self.ffactor_spatial.trailing_zeros() as usize;
        let add_t = level >= n.saturating_sub(1 + self.ffactor_temporal.trailing_zeros() as usize) && level + 1 < n;
        (add_sp || add_t).then_some((if add_t { 2 } else { 1 }, if add_sp { 2 } else { 1 }, if add_sp { 2 } else { 1 }))
    }
}
