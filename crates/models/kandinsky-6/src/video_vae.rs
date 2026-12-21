//! `AutoencoderKLHunyuanVideo` — 248-tensor Causal 3D Video VAE (`f8t4`, `16` latent channels,
//! `scaling_factor = 0.476986`), delegating cleanly to the shared
//! [`strassen_components::vae::hunyuan3d::HunyuanVae3d`] component (zero duplicated 3D VAE or
//! VRAM-budgeting boilerplate inside `kandinsky-6`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::tensor::Tensor;
use strassen::weights::{WeightLoader, WeightManifest};
use strassen_components::vae::hunyuan3d::{
    HunyuanVae3d, HunyuanVae3dConfig, HunyuanVae3dTileConfig, HunyuanVae3dVariant,
};
use tensorfs::format::Component;

use crate::config::KANDINSKY6_VIDEO_VAE_SCALING_FACTOR;
use crate::{Kandinsky6Error, Result};

/// Exact tensor count of `AutoencoderKLHunyuanVideo` (`vae/diffusion_pytorch_model.safetensors`).
pub use strassen_components::vae::hunyuan3d::HUNYUAN_VIDEO_VAE_TENSOR_COUNT;

/// Configuration for `AutoencoderKLHunyuanVideo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HunyuanVideoVaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub spatial_compression_ratio: usize,
    pub temporal_compression_ratio: usize,
    pub mid_block_add_attention: bool,
    pub scaling_factor: f64,
}

impl Default for HunyuanVideoVaeConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl HunyuanVideoVaeConfig {
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            mid_block_add_attention: true,
            scaling_factor: KANDINSKY6_VIDEO_VAE_SCALING_FACTOR,
        }
    }

    /// Tiny synthetic `AutoencoderKLHunyuanVideo` config (full 4-stage f8t4 topology with small
    /// channel widths) for fast CPU unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4, 8, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            norm_eps: 1e-6,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            mid_block_add_attention: true,
            scaling_factor: KANDINSKY6_VIDEO_VAE_SCALING_FACTOR,
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let shared = HunyuanVae3dConfig::from_component(component)?;
        Ok(Self {
            in_channels: shared.in_channels,
            out_channels: shared.out_channels,
            latent_channels: shared.latent_channels,
            block_out_channels: shared.block_out_channels,
            layers_per_block: shared.layers_per_block,
            norm_num_groups: shared.norm_num_groups,
            norm_eps: shared.norm_eps,
            spatial_compression_ratio: shared.ffactor_spatial,
            temporal_compression_ratio: shared.ffactor_temporal,
            mid_block_add_attention: shared.mid_block_add_attention,
            scaling_factor: shared.scaling_factor,
        })
    }

    fn to_shared(&self) -> HunyuanVae3dConfig {
        HunyuanVae3dConfig {
            variant: HunyuanVae3dVariant::CausalVideo,
            in_channels: self.in_channels,
            out_channels: self.out_channels,
            latent_channels: self.latent_channels,
            block_out_channels: self.block_out_channels.clone(),
            layers_per_block: self.layers_per_block,
            ffactor_spatial: self.spatial_compression_ratio,
            ffactor_temporal: self.temporal_compression_ratio,
            norm_num_groups: self.norm_num_groups,
            norm_eps: self.norm_eps,
            scaling_factor: self.scaling_factor,
            shift_factor: 0.0,
            downsample_match_channel: false,
            upsample_match_channel: false,
            mid_block_add_attention: self.mid_block_add_attention,
            clamp_output: true,
            key_prefix: String::new(),
        }
    }

    /// Exact Diffusers `HunyuanVideoEncoder3D` per-level downsample strides:
    /// for canonical `[128, 256, 512, 512]` (`spatial=8, temporal=4`):
    /// `down[0]=(1,2,2), down[1]=(2,2,2), down[2]=(2,2,2), down[3]=None`.
    pub fn downsample_strides(&self, level: usize) -> Option<(usize, usize, usize)> {
        self.to_shared().causal_level_factor(level)
    }

    /// Exact Diffusers `HunyuanVideoDecoder3D` per-level upsample factors:
    /// for canonical `[128, 256, 512, 512]` (`spatial=8, temporal=4`):
    /// `up[0]=(1,2,2), up[1]=(2,2,2), up[2]=(2,2,2), up[3]=None`.
    pub fn upsample_factors(&self, level: usize) -> Option<(usize, usize, usize)> {
        self.to_shared().causal_level_factor(level)
    }
}

/// Complete 248-tensor `AutoencoderKLHunyuanVideo` video VAE backed by [`HunyuanVae3d`].
pub struct AutoencoderKLHunyuanVideo {
    config: HunyuanVideoVaeConfig,
    inner: HunyuanVae3d,
}

impl AutoencoderKLHunyuanVideo {
    pub fn load(config: &HunyuanVideoVaeConfig, w: WeightLoader) -> Result<Self> {
        let inner = HunyuanVae3d::load(config.to_shared(), &w).map_err(Kandinsky6Error::from)?;
        Ok(Self {
            config: config.clone(),
            inner,
        })
    }

    pub fn config(&self) -> &HunyuanVideoVaeConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        self.inner.manifest()
    }

    /// Encode RGB video `[B, 3, T, H, W]` in `[-1, 1]` into scaled deterministic posterior mean
    /// latents `[B, 16, T_lat, H/8, W/8]` (already multiplied by `scaling_factor = 0.476986`).
    pub fn encode(&self, ctx: &StepCtx, video_ncthw: &Tensor) -> Result<Tensor> {
        self.encode_tiled(ctx, video_ncthw, 8, 2, 32, 8)
    }

    /// Encode RGB video with explicit latent-space temporal/spatial tile & overlap sizes.
    pub fn encode_tiled(
        &self,
        ctx: &StepCtx,
        video_ncthw: &Tensor,
        tile_lat_t: usize,
        overlap_lat_t: usize,
        tile_lat_hw: usize,
        overlap_lat_hw: usize,
    ) -> Result<Tensor> {
        let tile = HunyuanVae3dTileConfig {
            tile_lat_t,
            overlap_lat_t,
            tile_lat_hw,
            overlap_lat_hw,
        };
        self.inner
            .encode_tiled(ctx, video_ncthw, tile, None)
            .map_err(Kandinsky6Error::from)
    }

    /// Estimate peak GPU working-set bytes required to decode one `[b, C_lat, t_lat, h_lat, w_lat]`
    /// latent tile in BF16.
    pub fn estimate_decode_tile_vram_bytes(
        &self,
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> u64 {
        self.inner
            .estimate_decode_tile_vram_bytes(b, t_lat, h_lat, w_lat)
    }

    /// Select adaptive `(tile_lat_t, overlap_lat_t, tile_lat_hw, overlap_lat_hw)` for decoding
    /// `[b, C_lat, t_lat, h_lat, w_lat]` given live free GPU VRAM (`free_vram_bytes`).
    pub fn select_decode_tiling_for_free_vram(
        &self,
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        free_vram_bytes: Option<u64>,
    ) -> (usize, usize, usize, usize) {
        let tile = self
            .inner
            .select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, free_vram_bytes);
        (
            tile.tile_lat_t,
            tile.overlap_lat_t,
            tile.tile_lat_hw,
            tile.overlap_lat_hw,
        )
    }

    /// Decode scaled video latents `[B, 16, T_lat, H/8, W/8]` into RGB video `[B, 3, T, H, W]`
    /// clamped to `[-1.0, 1.0]` (`T = (T_lat - 1) * 4 + 1`) via shared adaptive tiling.
    pub fn decode(&self, ctx: &StepCtx, latents_ncthw: &Tensor) -> Result<Tensor> {
        self.inner
            .decode_adaptive(ctx, latents_ncthw)
            .map_err(Kandinsky6Error::from)
    }

    /// Decode scaled video latents with explicit latent-space temporal/spatial tile & overlap sizes.
    pub fn decode_tiled(
        &self,
        ctx: &StepCtx,
        latents_ncthw: &Tensor,
        tile_lat_t: usize,
        overlap_lat_t: usize,
        tile_lat_hw: usize,
        overlap_lat_hw: usize,
    ) -> Result<Tensor> {
        let tile = HunyuanVae3dTileConfig {
            tile_lat_t,
            overlap_lat_t,
            tile_lat_hw,
            overlap_lat_hw,
        };
        self.inner
            .decode_tiled(ctx, latents_ncthw, tile)
            .map_err(Kandinsky6Error::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_decode_tiling_adapts_to_free_vram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = HunyuanVideoVaeConfig::canonical();
        let vae = AutoencoderKLHunyuanVideo::load(&cfg, WeightLoader::manifest()).unwrap();

        let (b, t_lat, h_lat, w_lat) = (1, 31, 64, 96);

        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, None),
            (8, 2, 32, 4)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(0)),
            (8, 2, 32, 4)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, 4, h_lat, w_lat, Some(16 * GIB)),
            (4, 0, 96, 0)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(40 * GIB)),
            (8, 2, 96, 0)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(10 * GIB)),
            (4, 1, 96, 0)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(6 * GIB)),
            (4, 1, 64, 8)
        );
        assert_eq!(
            vae.select_decode_tiling_for_free_vram(b, t_lat, h_lat, w_lat, Some(2 * GIB)),
            (8, 2, 32, 4)
        );
    }
}
