//! LTX-2.5 170-tensor 3D Video VAE (`AutoencoderKLLTX2Video`) built cleanly on `strassen::v1`
//! (`#![forbid(unsafe_code)]`).
//!
//! Architecture (exact 170/170 bijection with `crates/tensorfs-tools/families/ltx-2-5.json` and Diffusers
//! 0.43 `AutoencoderKLLTX2Video` + `packages/ltx-2.5/ltx_2_5/vae.py`):
//! - **Latent statistics (`2` tensors):** `latents_mean [128]`, `latents_std [128]` for channelwise
//!   normalize `(z - mean) / std` and denormalize `z * std + mean`.
//! - **Encoder (`84` tensors):**
//!   - 4×4 spatial patchify (`3 -> 48` channels, exact Diffusers `(C, p_t, p_w, p_h)` order via
//!     two rank-5 permutes `<= MAX_NDIM = 6`).
//!   - `encoder.conv_in [128, 48, 3, 3, 3]` (causal temporal replicate pad + spatial zero pad).
//!   - 4 causal 3D down blocks (`4 + 6 + 4 + 2 = 16` resnets across `128, 256, 512, 1024` channels)
//!     + 4 residual space-to-depth `downsamplers.0.conv` (`(1,2,2)`, `(2,1,1)`, `(2,2,2)`,
//!       `(2,2,2)`).
//!   - 2 mid resnets `[1024]` -> `PerChannelRMSNorm` (`eps=1e-8`) -> `SiLU` ->
//!     `encoder.conv_out [129, 1024, 3, 3, 3]` (`128` mean + `1` broadcast logvar -> posterior
//!     `mode()`).
//!   - Spatial tiled encode (`tile_sample_min_h/w`, `tile_sample_stride_h/w`, `blend_v`/`blend_h`).
//! - **Decoder (`84` tensors):**
//!   - Denormalize `z * std + mean` -> `decoder.conv_in [1024, 128, 3, 3, 3]` (LTX-2.5 canonical
//!     `zeros` spatial padding; configurable `reflect` padding supported) -> 2 mid resnets `[1024]`.
//!   - 4 up blocks (`2 + 4 + 6 + 4 = 16` resnets across `512, 512, 256, 128` channels) + 4
//!     depth-to-space `upsamplers.0.conv` (`(2,2,2) f=2`, `(2,2,2) f=1`, `(2,1,1) f=2`,
//!     `(1,2,2) f=2`; LTX-2.5 canonical `upsample_residual: [false, false, false, false]`, with
//!     optional `upsample_residual = true` supported).
//!   - `PerChannelRMSNorm` (`eps=1e-8`) -> `SiLU` -> `decoder.conv_out [48, 128, 3, 3, 3]` ->
//!     4×4 spatial unpatchify -> `[B, 3, 8*(f - 1) + 1, 32*h, 32*w]`.
//!   - Spatial tiled decode (`blend_v`/`blend_h`) retaining only active overlap strips, with
//!     per-tile `StepCtx::scope`, per-stage `StepCtx::scoped_out`, and ping-pong resnet
//!     `StepCtx::scope` scratch reclamation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv3d, Conv3dConfig, RMSNorm, add_in_place, affine_modulate, cat, causal_pad3d, contiguous,
    copy_into, mul_spatial_gate_nchw, nchw_to_rgb8_neg1_pos1_cuda_if_supported, scale_in_place,
    silu, to_dtype, to_layout,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::{Ltx25Error, Ltx25ExpectedTensor, Result};

pub const LTX25_VIDEO_VAE_TENSOR_COUNT: usize = 170;
pub const LTX25_VIDEO_VAE_ENCODER_TENSOR_COUNT: usize = 84;
pub const LTX25_VIDEO_VAE_DECODER_TENSOR_COUNT: usize = 84;
pub const LTX25_VIDEO_VAE_STATS_TENSOR_COUNT: usize = 2;
pub const LTX25_VIDEO_VAE_DEFAULT_RMS_EPS: f32 = 1e-8;
pub const LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_MIN_HEIGHT: usize = 512;
pub const LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_MIN_WIDTH: usize = 512;
pub const LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_STRIDE_HEIGHT: usize = 448;
pub const LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_STRIDE_WIDTH: usize = 448;

// ============================================================================
// Configuration & Component Inspection
// ============================================================================

/// Spatial padding mode for `LTX2VideoCausalConv3d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialPaddingMode {
    Zeros,
    Reflect,
}

impl SpatialPaddingMode {
    fn from_str_name(name: &str) -> Result<Self> {
        match name {
            "zeros" => Ok(Self::Zeros),
            "reflect" => Ok(Self::Reflect),
            other => Err(Ltx25Error::Config(format!(
                "unsupported spatial_padding_mode {other:?} (expected \"zeros\" or \"reflect\")"
            ))),
        }
    }
}

/// Spatiotemporal down/upsampling stride mode used by LTX-2.5 Video VAE stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25VideoScaleMode {
    /// Spatial-only 2× scaling: stride `(1, 2, 2)`.
    Spatial,
    /// Temporal-only 2× scaling: stride `(2, 1, 1)`.
    Temporal,
    /// Joint spatiotemporal 2× scaling: stride `(2, 2, 2)`.
    Spatiotemporal,
}

impl Ltx25VideoScaleMode {
    #[inline]
    pub const fn stride(self) -> (usize, usize, usize) {
        match self {
            Self::Spatial => (1, 2, 2),
            Self::Temporal => (2, 1, 1),
            Self::Spatiotemporal => (2, 2, 2),
        }
    }

    #[inline]
    pub const fn stride_product(self) -> usize {
        let (st, sh, sw) = self.stride();
        st * sh * sw
    }

    fn from_str_name(name: &str) -> Result<Self> {
        match name {
            "spatial" => Ok(Self::Spatial),
            "temporal" => Ok(Self::Temporal),
            "spatiotemporal" => Ok(Self::Spatiotemporal),
            other => Err(Ltx25Error::Config(format!(
                "unsupported scale mode {other:?} (expected \"spatial\", \"temporal\", or \"spatiotemporal\")"
            ))),
        }
    }

    fn from_stride_product(prod: usize) -> Result<Self> {
        match prod {
            2 => Ok(Self::Temporal),
            4 => Ok(Self::Spatial),
            8 => Ok(Self::Spatiotemporal),
            other => Err(Ltx25Error::Config(format!(
                "cannot infer Ltx25VideoScaleMode from stride product {other}"
            ))),
        }
    }
}

/// Spatial tiling configuration matching Diffusers `AutoencoderKLLTX2Video.enable_tiling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25VideoTileConfig {
    pub enabled: bool,
    pub tile_sample_min_height: usize,
    pub tile_sample_min_width: usize,
    pub tile_sample_stride_height: usize,
    pub tile_sample_stride_width: usize,
}

impl Default for Ltx25VideoTileConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            tile_sample_min_height: LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_MIN_HEIGHT,
            tile_sample_min_width: LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_MIN_WIDTH,
            tile_sample_stride_height: LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_STRIDE_HEIGHT,
            tile_sample_stride_width: LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_STRIDE_WIDTH,
        }
    }
}

impl Ltx25VideoTileConfig {
    pub fn validate(&self, spatial_compression_ratio: usize) -> Result<()> {
        if spatial_compression_ratio == 0 {
            return Err(Ltx25Error::Config(
                "spatial_compression_ratio must be > 0".into(),
            ));
        }
        if self.tile_sample_min_height == 0
            || self.tile_sample_min_width == 0
            || self.tile_sample_stride_height == 0
            || self.tile_sample_stride_width == 0
        {
            return Err(Ltx25Error::Config(
                "tile sample sizes and strides must all be > 0".into(),
            ));
        }
        if self.tile_sample_stride_height > self.tile_sample_min_height
            || self.tile_sample_stride_width > self.tile_sample_min_width
        {
            return Err(Ltx25Error::Config(format!(
                "tile strides ({}, {}) must be <= tile sizes ({}, {})",
                self.tile_sample_stride_height,
                self.tile_sample_stride_width,
                self.tile_sample_min_height,
                self.tile_sample_min_width
            )));
        }
        for (label, v) in [
            ("tile_sample_min_height", self.tile_sample_min_height),
            ("tile_sample_min_width", self.tile_sample_min_width),
            ("tile_sample_stride_height", self.tile_sample_stride_height),
            ("tile_sample_stride_width", self.tile_sample_stride_width),
        ] {
            if !v.is_multiple_of(spatial_compression_ratio) {
                return Err(Ltx25Error::Config(format!(
                    "{label} ({v}) must be divisible by spatial_compression_ratio ({spatial_compression_ratio})"
                )));
            }
        }
        Ok(())
    }
}

/// Preserve `strassen::Error::OutOfMemory` (and other typed `strassen::Error` variants) when
/// converting `Ltx25Error` back across `StepCtx::scope` / `scoped_out` boundaries so
/// `strassen::adaptive::run_adaptive` always sees OOMs and steps down instead of failing mid-run.
#[inline]
fn ltx_err_to_strassen(err: Ltx25Error) -> strassen::Error {
    match err {
        Ltx25Error::Dit(se) => se,
        other => strassen::Error::Config(other.to_string()),
    }
}

/// Adaptive `(temporal_chunk, spatial_tile)` granularity for 3D causal LTX-2.5 Video VAE
/// decoding, ordered strictly from smallest (minimum atomic unit) to largest (fastest untiled
/// pass) so `Ord` matches `strassen::adaptive::AdaptiveOp::step_down`'s strict-decrease invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ltx25DecodeLevel {
    /// 3-latent temporal chunks, stride 1 (`M=2, S=1` -> 17 pixel frames/chunk, 8-frame linear blend) + 256×256 spatial tiles.
    Temporal1Spatial256,
    /// 3-latent temporal chunks, stride 1 (`M=2, S=1` -> 17 pixel frames/chunk, 8-frame linear blend) + 512×512 spatial tiles.
    Temporal1Spatial512,
    /// Half-duration temporal chunks (1-latent overlap blend) + 512×512 spatial tiles.
    HalfTemporalSpatial512,
    /// Quarter-duration temporal chunks (1-latent overlap blend, active for long videos `f >= 20`) + full spatial frame (zero spatial tile overhead).
    QuarterTemporalFullSpatial,
    /// Half-duration temporal chunks (1-latent overlap blend) + full spatial frame.
    HalfTemporalFullSpatial,
    /// Full untiled temporal + spatial pass (fastest when VRAM fits).
    Full,
}

impl Ltx25DecodeLevel {
    /// Coarsest starting level for `(f, sample_h, sample_w)` and `s_ratio`.
    pub const fn initial_for_shape(
        f: usize,
        sample_h: usize,
        sample_w: usize,
        s_ratio: usize,
    ) -> Self {
        let can_temporal = f > 3;
        let can_spatial_256 = (sample_h > 256 || sample_w > 256)
            && s_ratio > 0
            && 256usize.is_multiple_of(s_ratio)
            && 192usize.is_multiple_of(s_ratio);
        if !can_temporal && !can_spatial_256 {
            Self::Temporal1Spatial256
        } else {
            Self::Full
        }
    }

    /// Next strictly smaller `(temporal_chunk, spatial_tile)` level on `OutOfMemory` or VRAM cap:
    /// `(Full, Full) -> (half_t, Full) -> [(quarter_t, Full) if f>=20] -> (half_t, 512) -> (2/1, 512) -> (2/1, 256) -> None`.
    pub const fn step_down(
        self,
        f: usize,
        sample_h: usize,
        sample_w: usize,
        s_ratio: usize,
    ) -> Option<Self> {
        let has_half_t = f > 3;
        // For long clips (`f >= 20`, e.g. 10s = 31 latents), quarter-temporal full-spatial
        // (~4–5 chunks, zero spatial tiling overlap) cuts peak VRAM ~2× below `half_t` without
        // paying spatial tiling overhead.
        let has_quarter_t = f >= 20;
        // `half_temporal` already clamps to `(2, 1)` for `f = 4..=5`, so `Temporal1Spatial512`
        // only strictly shrinks the temporal chunk when `f > 5` (`f / 2 >= 3 > 2`).
        let has_t1 = f > 5;
        let can_spatial_512 = (sample_h > 512 || sample_w > 512)
            && s_ratio > 0
            && 512usize.is_multiple_of(s_ratio)
            && 448usize.is_multiple_of(s_ratio);
        let can_spatial_256 = (sample_h > 256 || sample_w > 256)
            && s_ratio > 0
            && 256usize.is_multiple_of(s_ratio)
            && 192usize.is_multiple_of(s_ratio);

        match self {
            Self::Full => {
                if has_half_t {
                    Some(Self::HalfTemporalFullSpatial)
                } else if can_spatial_512 {
                    Some(Self::HalfTemporalSpatial512)
                } else if has_t1 {
                    Some(Self::Temporal1Spatial512)
                } else if can_spatial_256 {
                    Some(Self::Temporal1Spatial256)
                } else {
                    None
                }
            }
            Self::HalfTemporalFullSpatial => {
                if has_quarter_t {
                    Some(Self::QuarterTemporalFullSpatial)
                } else if can_spatial_512 {
                    Some(Self::HalfTemporalSpatial512)
                } else if has_t1 {
                    Some(Self::Temporal1Spatial512)
                } else if can_spatial_256 {
                    Some(Self::Temporal1Spatial256)
                } else {
                    None
                }
            }
            Self::QuarterTemporalFullSpatial => {
                if can_spatial_512 {
                    Some(Self::HalfTemporalSpatial512)
                } else if has_t1 {
                    Some(Self::Temporal1Spatial512)
                } else if can_spatial_256 {
                    Some(Self::Temporal1Spatial256)
                } else {
                    None
                }
            }
            Self::HalfTemporalSpatial512 => {
                if has_t1 {
                    Some(Self::Temporal1Spatial512)
                } else if can_spatial_256 {
                    Some(Self::Temporal1Spatial256)
                } else {
                    None
                }
            }
            Self::Temporal1Spatial512 => {
                if can_spatial_256 {
                    Some(Self::Temporal1Spatial256)
                } else {
                    None
                }
            }
            Self::Temporal1Spatial256 => None,
        }
    }

    /// Resolve concrete `(temporal_chunk_min_f, temporal_chunk_stride_f)` and spatial
    /// [`Ltx25VideoTileConfig`] for `(f, sample_h, sample_w, s_ratio)`.
    pub fn resolve(
        self,
        f: usize,
        sample_h: usize,
        sample_w: usize,
        s_ratio: usize,
    ) -> (Option<(usize, usize)>, Ltx25VideoTileConfig) {
        let untiled_spatial = Ltx25VideoTileConfig {
            enabled: false,
            ..Ltx25VideoTileConfig::default()
        };
        let spatial_512 = if (sample_h > 512 || sample_w > 512)
            && s_ratio > 0
            && 512usize.is_multiple_of(s_ratio)
            && 448usize.is_multiple_of(s_ratio)
        {
            Ltx25VideoTileConfig {
                enabled: true,
                tile_sample_min_height: 512,
                tile_sample_min_width: 512,
                tile_sample_stride_height: 448,
                tile_sample_stride_width: 448,
            }
        } else {
            untiled_spatial
        };
        let spatial_256 = if (sample_h > 256 || sample_w > 256)
            && s_ratio > 0
            && 256usize.is_multiple_of(s_ratio)
            && 192usize.is_multiple_of(s_ratio)
        {
            Ltx25VideoTileConfig {
                enabled: true,
                tile_sample_min_height: 256,
                tile_sample_min_width: 256,
                tile_sample_stride_height: 192,
                tile_sample_stride_width: 192,
            }
        } else {
            untiled_spatial
        };
        let half_temporal = if f > 3 {
            let m = (f / 2).max(2);
            let s = (m - 1).max(1);
            Some((m, s))
        } else {
            None
        };
        let quarter_temporal = if f >= 20 {
            let m = (f / 4).max(4);
            let s = (m - 1).max(1);
            Some((m, s))
        } else {
            half_temporal
        };
        // Match Diffusers `autoencoder_kl_ltx2.py` (`tile_lat_min_f = 2`, `tile_lat_stride_f = 1`):
        // 3-latent chunks (`t_idx..t_idx + 2 + 1`, 17 pixel frames) with 1-latent stride so
        // `blend_num_frames = (2 - 1) * t_ratio = 8` (never 0-frame unblended seams).
        let t1_temporal = if f > 3 { Some((2, 1)) } else { None };

        match self {
            Self::Full => (None, untiled_spatial),
            Self::HalfTemporalFullSpatial => (half_temporal, untiled_spatial),
            Self::QuarterTemporalFullSpatial => (quarter_temporal, untiled_spatial),
            Self::HalfTemporalSpatial512 => (half_temporal, spatial_512),
            Self::Temporal1Spatial512 => (t1_temporal, spatial_512),
            Self::Temporal1Spatial256 => (t1_temporal, spatial_256),
        }
    }
}

/// Configuration for LTX-2.5 `AutoencoderKLLTX2Video`.
///
/// Field ordering matches Diffusers `AutoencoderKLLTX2Video` `vae/config.json`:
/// - `decoder_block_out_channels`, `decoder_layers_per_block`, `decoder_spatio_temporal_scaling`,
///   `upsample_residual`, and `upsample_factor` are stored in pixel-to-latent order and reversed
///   during decoder construction.
/// - `upsample_type` is stored directly in decoder execution order (latent-to-pixel), matching
///   Diffusers `LTX2VideoDecoder3d.__init__`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25VideoVaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub patch_size: usize,
    pub patch_size_t: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: Vec<usize>,
    pub spatio_temporal_scaling: Vec<bool>,
    pub downsample_type: Vec<Ltx25VideoScaleMode>,
    pub decoder_block_out_channels: Vec<usize>,
    pub decoder_layers_per_block: Vec<usize>,
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    pub upsample_type: Vec<Ltx25VideoScaleMode>,
    pub upsample_residual: Vec<bool>,
    pub upsample_factor: Vec<usize>,
    pub encoder_causal: bool,
    pub decoder_causal: bool,
    pub encoder_spatial_padding_mode: SpatialPaddingMode,
    pub decoder_spatial_padding_mode: SpatialPaddingMode,
    pub rms_norm_eps: f32,
    pub scaling_factor: f32,
    pub tiling: Ltx25VideoTileConfig,
}

impl Ltx25VideoVaeConfig {
    /// Canonical LTX-2.5 170-tensor `AutoencoderKLLTX2Video` configuration (exact 170/170
    /// bijection with `crates/tensorfs-tools/families/ltx-2-5.json`).
    pub fn ltx25() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 128,
            patch_size: 4,
            patch_size_t: 1,
            block_out_channels: vec![256, 512, 1024, 1024],
            layers_per_block: vec![4, 6, 4, 2, 2],
            spatio_temporal_scaling: vec![true, true, true, true],
            downsample_type: vec![
                Ltx25VideoScaleMode::Spatial,
                Ltx25VideoScaleMode::Temporal,
                Ltx25VideoScaleMode::Spatiotemporal,
                Ltx25VideoScaleMode::Spatiotemporal,
            ],
            decoder_block_out_channels: vec![256, 512, 512, 1024],
            decoder_layers_per_block: vec![4, 6, 4, 2, 2],
            decoder_spatio_temporal_scaling: vec![true, true, true, true],
            upsample_type: vec![
                Ltx25VideoScaleMode::Spatiotemporal,
                Ltx25VideoScaleMode::Spatiotemporal,
                Ltx25VideoScaleMode::Temporal,
                Ltx25VideoScaleMode::Spatial,
            ],
            upsample_residual: vec![false, false, false, false],
            upsample_factor: vec![2, 2, 1, 2],
            encoder_causal: true,
            decoder_causal: false,
            encoder_spatial_padding_mode: SpatialPaddingMode::Zeros,
            decoder_spatial_padding_mode: SpatialPaddingMode::Zeros,
            rms_norm_eps: LTX25_VIDEO_VAE_DEFAULT_RMS_EPS,
            scaling_factor: 1.0,
            tiling: Ltx25VideoTileConfig::default(),
        }
    }

    /// Total spatial compression ratio (`patch_size * product(spatial downsampler strides)` = `32`).
    pub fn spatial_compression_ratio(&self) -> usize {
        let mut factor = self.patch_size;
        for (&scaled, &mode) in self
            .spatio_temporal_scaling
            .iter()
            .zip(self.downsample_type.iter())
        {
            if scaled {
                factor *= mode.stride().1;
            }
        }
        factor
    }

    /// Total temporal compression ratio (`patch_size_t * product(temporal downsampler strides)` = `8`).
    pub fn temporal_compression_ratio(&self) -> usize {
        let mut factor = self.patch_size_t;
        for (&scaled, &mode) in self
            .spatio_temporal_scaling
            .iter()
            .zip(self.downsample_type.iter())
        {
            if scaled {
                factor *= mode.stride().0;
            }
        }
        factor
    }

    /// Patched encoder input channels (`in_channels * patch_size_t * patch_size^2` = `48`).
    #[inline]
    pub fn patched_in_channels(&self) -> usize {
        self.in_channels * self.patch_size_t * self.patch_size * self.patch_size
    }

    /// Patched decoder output channels (`out_channels * patch_size_t * patch_size^2` = `48`).
    #[inline]
    pub fn patched_out_channels(&self) -> usize {
        self.out_channels * self.patch_size_t * self.patch_size * self.patch_size
    }

    /// Validate all encoder/decoder dimensions, down/upsampler divisibility invariants, and tiling.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.out_channels == 0
            || self.latent_channels == 0
            || self.patch_size == 0
            || self.patch_size_t == 0
        {
            return Err(Ltx25Error::Config(
                "AutoencoderKLLTX2Video channels and patch sizes must be > 0".into(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "rms_norm_eps ({}) must be finite and positive",
                self.rms_norm_eps
            )));
        }
        if !self.scaling_factor.is_finite() || self.scaling_factor <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "scaling_factor ({}) must be finite and positive",
                self.scaling_factor
            )));
        }

        // Encoder checks.
        let n_down = self.block_out_channels.len();
        if n_down == 0 {
            return Err(Ltx25Error::Config(
                "block_out_channels must be non-empty".into(),
            ));
        }
        if self.layers_per_block.len() != n_down + 1
            || self.spatio_temporal_scaling.len() != n_down
            || self.downsample_type.len() != n_down
        {
            return Err(Ltx25Error::Config(format!(
                "encoder config length mismatch: block_out_channels={}, layers_per_block={}, scaling={}, downsample_type={}",
                n_down,
                self.layers_per_block.len(),
                self.spatio_temporal_scaling.len(),
                self.downsample_type.len()
            )));
        }
        let mut enc_ch = self.latent_channels;
        for i in 0..n_down {
            let next_ch = self.block_out_channels[i];
            if next_ch == 0 {
                return Err(Ltx25Error::Config(format!(
                    "encoder block {i} out_channels must be > 0"
                )));
            }
            if self.spatio_temporal_scaling[i] {
                let prod = self.downsample_type[i].stride_product();
                if !next_ch.is_multiple_of(prod) {
                    return Err(Ltx25Error::Config(format!(
                        "encoder down_blocks.{i} out_channels ({next_ch}) must be divisible by stride product ({prod})"
                    )));
                }
                if !(enc_ch * prod).is_multiple_of(next_ch) || (enc_ch * prod) / next_ch == 0 {
                    return Err(Ltx25Error::Config(format!(
                        "encoder down_blocks.{i} in_channels*stride_prod ({}*{prod}) must be a positive multiple of out_channels ({next_ch})",
                        enc_ch
                    )));
                }
            } else if enc_ch != next_ch {
                return Err(Ltx25Error::Config(format!(
                    "encoder down_blocks.{i} without downsampler requires equal channels ({enc_ch} vs {next_ch})"
                )));
            }
            enc_ch = next_ch;
        }

        // Decoder checks (reversing Diffusers pixel-to-latent arrays except `upsample_type`).
        let n_up = self.decoder_block_out_channels.len();
        if n_up == 0 {
            return Err(Ltx25Error::Config(
                "decoder_block_out_channels must be non-empty".into(),
            ));
        }
        if self.decoder_layers_per_block.len() != n_up + 1
            || self.decoder_spatio_temporal_scaling.len() != n_up
            || self.upsample_type.len() != n_up
            || self.upsample_residual.len() != n_up
            || self.upsample_factor.len() != n_up
        {
            return Err(Ltx25Error::Config(format!(
                "decoder config length mismatch: block_out_channels={}, layers_per_block={}, scaling={}, upsample_type={}, residual={}, factor={}",
                n_up,
                self.decoder_layers_per_block.len(),
                self.decoder_spatio_temporal_scaling.len(),
                self.upsample_type.len(),
                self.upsample_residual.len(),
                self.upsample_factor.len()
            )));
        }
        let rev_ch: Vec<usize> = self.decoder_block_out_channels.iter().copied().rev().collect();
        let rev_scale: Vec<bool> = self
            .decoder_spatio_temporal_scaling
            .iter()
            .copied()
            .rev()
            .collect();
        let rev_res: Vec<bool> = self.upsample_residual.iter().copied().rev().collect();
        let rev_fac: Vec<usize> = self.upsample_factor.iter().copied().rev().collect();

        let mut dec_ch = rev_ch[0];
        if dec_ch == 0 {
            return Err(Ltx25Error::Config(
                "decoder top channel count must be > 0".into(),
            ));
        }
        for i in 0..n_up {
            let uf = rev_fac[i];
            if uf == 0 || !dec_ch.is_multiple_of(uf) || !rev_ch[i].is_multiple_of(uf) {
                return Err(Ltx25Error::Config(format!(
                    "decoder up_blocks.{i} channels ({dec_ch}, {}) must be divisible by upsample_factor ({uf})",
                    rev_ch[i]
                )));
            }
            let in_c = dec_ch / uf;
            let out_c = rev_ch[i] / uf;
            if in_c != out_c {
                return Err(Ltx25Error::Config(format!(
                    "decoder up_blocks.{i} requires in_channels == out_channels ({in_c} vs {out_c}) for LTX-2.5 weight layout"
                )));
            }
            if rev_scale[i] {
                let up_in = out_c * uf;
                let prod = self.upsample_type[i].stride_product();
                if !(up_in * prod).is_multiple_of(uf) {
                    return Err(Ltx25Error::Config(format!(
                        "decoder up_blocks.{i} upsampler conv channels ({up_in}*{prod}) not divisible by upscale_factor ({uf})"
                    )));
                }
                if rev_res[i] && (!up_in.is_multiple_of(prod) || !prod.is_multiple_of(uf)) {
                    return Err(Ltx25Error::Config(format!(
                        "decoder up_blocks.{i} residual requires in_c ({up_in}) and stride_prod ({prod}) divisible by ({prod}, {uf})"
                    )));
                }
            }
            dec_ch = out_c;
        }

        // Verify encoder/decoder spatial & temporal compression match.
        let mut dec_spatial = self.patch_size;
        let mut dec_temporal = self.patch_size_t;
        for (&scaled, &mode) in rev_scale.iter().zip(self.upsample_type.iter()) {
            if scaled {
                let (st, sh, _) = mode.stride();
                dec_temporal *= st;
                dec_spatial *= sh;
            }
        }
        if dec_spatial != self.spatial_compression_ratio()
            || dec_temporal != self.temporal_compression_ratio()
        {
            return Err(Ltx25Error::Config(format!(
                "encoder compression (t={}, s={}) != decoder compression (t={dec_temporal}, s={dec_spatial})",
                self.temporal_compression_ratio(),
                self.spatial_compression_ratio()
            )));
        }

        self.tiling.validate(self.spatial_compression_ratio())?;
        Ok(())
    }

    /// Infer configuration from a `tensorfs` `vae` [`Component`] (reading `config` JSON when
    /// present and falling back to deterministic tensor-shape inference so empty-config test
    /// components still produce the exact 170-tensor LTX-2.5 geometry).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_f32 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64).map(|v| v as f32);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);
        let get_usize_vec = |k: &str| -> Option<Vec<usize>> {
            json.get(k)?
                .as_array()?
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        };
        let get_bool_vec = |k: &str| -> Option<Vec<bool>> {
            json.get(k)?
                .as_array()?
                .iter()
                .map(serde_json::Value::as_bool)
                .collect()
        };
        let get_mode_vec = |k: &str| -> Result<Option<Vec<Ltx25VideoScaleMode>>> {
            let Some(arr) = json.get(k).and_then(serde_json::Value::as_array) else {
                return Ok(None);
            };
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    Ltx25Error::Config(format!("non-string entry in VAE config {k:?}"))
                })?;
                out.push(Ltx25VideoScaleMode::from_str_name(s)?);
            }
            Ok(Some(out))
        };

        // Tensor-shape inference pass (handles components without config JSON).
        if !component.tensors.is_empty() {
            let mut enc_res_counts: BTreeMap<usize, usize> = BTreeMap::new();
            let mut enc_block_in: BTreeMap<usize, usize> = BTreeMap::new();
            let mut enc_ds_conv_out: BTreeMap<usize, usize> = BTreeMap::new();
            let mut enc_mid_res_count: usize = 0;

            let mut dec_res_counts: BTreeMap<usize, usize> = BTreeMap::new();
            let mut dec_block_out: BTreeMap<usize, usize> = BTreeMap::new();
            let mut dec_us_conv_shape: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
            let mut dec_mid_res_count: usize = 0;
            let mut dec_conv_in_out: Option<usize> = None;

            for t in &component.tensors {
                if t.key == "latents_mean" && t.shape.len() == 1 {
                    cfg.latent_channels = t.shape[0] as usize;
                } else if t.key == "encoder.conv_in.conv.weight" && t.shape.len() == 5 {
                    cfg.latent_channels = t.shape[0] as usize;
                    let patched = t.shape[1] as usize;
                    if patched.is_multiple_of(cfg.in_channels) {
                        let p2 = patched / cfg.in_channels;
                        let p = (p2 as f64).sqrt().round() as usize;
                        if p * p == p2 && p > 0 {
                            cfg.patch_size = p;
                        }
                    }
                } else if t.key == "decoder.conv_in.conv.weight" && t.shape.len() == 5 {
                    dec_conv_in_out = Some(t.shape[0] as usize);
                } else if let Some(rest) = t.key.strip_prefix("encoder.down_blocks.") {
                    if let Some((idx_s, tail)) = rest.split_once('.')
                        && let Ok(idx) = idx_s.parse::<usize>()
                    {
                        if let Some(r_tail) = tail.strip_prefix("resnets.")
                            && let Some((r_idx_s, r_name)) = r_tail.split_once('.')
                            && let Ok(r_idx) = r_idx_s.parse::<usize>()
                            && r_name == "conv1.conv.weight"
                            && t.shape.len() == 5
                        {
                            let entry = enc_res_counts.entry(idx).or_insert(0);
                            *entry = (*entry).max(r_idx + 1);
                            enc_block_in.insert(idx, t.shape[0] as usize);
                        } else if tail == "downsamplers.0.conv.conv.weight" && t.shape.len() == 5 {
                            enc_ds_conv_out.insert(idx, t.shape[0] as usize);
                        }
                    }
                } else if let Some(rest) = t.key.strip_prefix("encoder.mid_block.resnets.") {
                    if let Some((r_idx_s, r_name)) = rest.split_once('.')
                        && let Ok(r_idx) = r_idx_s.parse::<usize>()
                        && r_name == "conv1.conv.weight"
                    {
                        enc_mid_res_count = enc_mid_res_count.max(r_idx + 1);
                    }
                } else if let Some(rest) = t.key.strip_prefix("decoder.up_blocks.") {
                    if let Some((idx_s, tail)) = rest.split_once('.')
                        && let Ok(idx) = idx_s.parse::<usize>()
                    {
                        if let Some(r_tail) = tail.strip_prefix("resnets.")
                            && let Some((r_idx_s, r_name)) = r_tail.split_once('.')
                            && let Ok(r_idx) = r_idx_s.parse::<usize>()
                            && r_name == "conv1.conv.weight"
                            && t.shape.len() == 5
                        {
                            let entry = dec_res_counts.entry(idx).or_insert(0);
                            *entry = (*entry).max(r_idx + 1);
                            dec_block_out.insert(idx, t.shape[0] as usize);
                        } else if tail == "upsamplers.0.conv.conv.weight" && t.shape.len() == 5 {
                            dec_us_conv_shape.insert(idx, (t.shape[0] as usize, t.shape[1] as usize));
                        }
                    }
                } else if let Some(rest) = t.key.strip_prefix("decoder.mid_block.resnets.")
                    && let Some((r_idx_s, r_name)) = rest.split_once('.')
                    && let Ok(r_idx) = r_idx_s.parse::<usize>()
                    && r_name == "conv1.conv.weight"
                {
                    dec_mid_res_count = dec_mid_res_count.max(r_idx + 1);
                }
            }

            if !enc_res_counts.is_empty() {
                let n_down = enc_res_counts.len();
                let mut layers = Vec::with_capacity(n_down + 1);
                let mut out_ch = Vec::with_capacity(n_down);
                let mut scaling = Vec::with_capacity(n_down);
                let mut ds_modes = Vec::with_capacity(n_down);
                let enc_mid_ch = component
                    .tensors
                    .iter()
                    .find(|t| t.key == "encoder.mid_block.resnets.0.conv1.conv.weight")
                    .and_then(|t| t.shape.first().copied())
                    .map(|v| v as usize)
                    .unwrap_or(1024);

                for i in 0..n_down {
                    layers.push(*enc_res_counts.get(&i).unwrap_or(&0));
                    let next_c = if i + 1 < n_down {
                        *enc_block_in.get(&(i + 1)).unwrap_or(&enc_mid_ch)
                    } else {
                        enc_mid_ch
                    };
                    out_ch.push(next_c);
                    if let Some(&conv_out) = enc_ds_conv_out.get(&i) {
                        scaling.push(true);
                        let prod = next_c / conv_out.max(1);
                        ds_modes.push(Ltx25VideoScaleMode::from_stride_product(prod)?);
                    } else {
                        scaling.push(false);
                        ds_modes.push(Ltx25VideoScaleMode::Spatiotemporal);
                    }
                }
                layers.push(enc_mid_res_count);
                cfg.block_out_channels = out_ch;
                cfg.layers_per_block = layers;
                cfg.spatio_temporal_scaling = scaling;
                cfg.downsample_type = ds_modes;
            }

            if !dec_res_counts.is_empty() {
                let n_up = dec_res_counts.len();
                let mut rev_layers = Vec::with_capacity(n_up + 1);
                rev_layers.push(dec_mid_res_count);
                let mut rev_ch = Vec::with_capacity(n_up);
                let mut rev_fac = Vec::with_capacity(n_up);
                let mut rev_scale = Vec::with_capacity(n_up);
                let mut us_modes = Vec::with_capacity(n_up);

                let mut prev_c = dec_conv_in_out.unwrap_or(1024);
                for i in 0..n_up {
                    let out_c = *dec_block_out.get(&i).unwrap_or(&prev_c);
                    let fac = prev_c / out_c.max(1);
                    rev_layers.push(*dec_res_counts.get(&i).unwrap_or(&0));
                    rev_ch.push(out_c * fac);
                    rev_fac.push(fac);
                    if let Some(&(conv_out, _conv_in)) = dec_us_conv_shape.get(&i) {
                        rev_scale.push(true);
                        let prod = conv_out / out_c.max(1);
                        us_modes.push(Ltx25VideoScaleMode::from_stride_product(prod)?);
                    } else {
                        rev_scale.push(false);
                        us_modes.push(Ltx25VideoScaleMode::Spatiotemporal);
                    }
                    prev_c = out_c;
                }
                rev_layers.reverse();
                rev_ch.reverse();
                rev_fac.reverse();
                rev_scale.reverse();
                cfg.decoder_layers_per_block = rev_layers;
                cfg.decoder_block_out_channels = rev_ch;
                cfg.upsample_factor = rev_fac;
                cfg.decoder_spatio_temporal_scaling = rev_scale;
                cfg.upsample_type = us_modes;
                cfg.upsample_residual = vec![false; n_up];
            }
        }

        // Reject unsupported Diffusers modes loudly rather than silently ignoring them.
        if get_bool("timestep_conditioning") == Some(true) {
            return Err(Ltx25Error::Config(
                "AutoencoderKLLTX2Video timestep_conditioning=true is not supported on LTX-2.5 170-tensor VAE".into(),
            ));
        }
        if get_bool("decoder_inject_noise") == Some(true)
            || get_bool_vec("decoder_inject_noise")
                .is_some_and(|v| v.into_iter().any(|b| b))
        {
            return Err(Ltx25Error::Config(
                "AutoencoderKLLTX2Video decoder_inject_noise=true is not supported on LTX-2.5 170-tensor VAE".into(),
            ));
        }

        // Explicit JSON overrides take precedence when present.
        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("out_channels") {
            cfg.out_channels = v;
        }
        if let Some(v) = get_usize("latent_channels") {
            cfg.latent_channels = v;
        }
        if let Some(v) = get_usize("patch_size") {
            cfg.patch_size = v;
        }
        if let Some(v) = get_usize("patch_size_t") {
            cfg.patch_size_t = v;
        }
        if let Some(v) = get_usize_vec("block_out_channels") {
            cfg.block_out_channels = v;
        }
        if let Some(v) = get_usize_vec("layers_per_block") {
            cfg.layers_per_block = v;
        }
        if let Some(v) = get_bool_vec("spatio_temporal_scaling") {
            cfg.spatio_temporal_scaling = v;
        } else if let Some(b) = get_bool("spatio_temporal_scaling") {
            cfg.spatio_temporal_scaling = vec![b; cfg.block_out_channels.len()];
        }
        if let Some(v) = get_mode_vec("downsample_type")? {
            cfg.downsample_type = v;
        }
        if let Some(v) = get_usize_vec("decoder_block_out_channels") {
            cfg.decoder_block_out_channels = v;
        }
        if let Some(v) = get_usize_vec("decoder_layers_per_block") {
            cfg.decoder_layers_per_block = v;
        }
        if let Some(v) = get_bool_vec("decoder_spatio_temporal_scaling") {
            cfg.decoder_spatio_temporal_scaling = v;
        } else if let Some(b) = get_bool("decoder_spatio_temporal_scaling") {
            cfg.decoder_spatio_temporal_scaling = vec![b; cfg.decoder_block_out_channels.len()];
        }
        if let Some(v) = get_mode_vec("upsample_type")? {
            cfg.upsample_type = v;
        }
        if let Some(v) = get_bool_vec("upsample_residual") {
            cfg.upsample_residual = v;
        } else if let Some(b) = get_bool("upsample_residual") {
            cfg.upsample_residual = vec![b; cfg.decoder_block_out_channels.len()];
        }
        if let Some(v) = get_usize_vec("upsample_factor") {
            cfg.upsample_factor = v;
        }
        if let Some(v) = get_bool("encoder_causal") {
            cfg.encoder_causal = v;
        }
        if let Some(v) = get_bool("decoder_causal") {
            cfg.decoder_causal = v;
        }
        if let Some(s) = json
            .get("encoder_spatial_padding_mode")
            .and_then(serde_json::Value::as_str)
        {
            cfg.encoder_spatial_padding_mode = SpatialPaddingMode::from_str_name(s)?;
        }
        if let Some(s) = json
            .get("decoder_spatial_padding_mode")
            .and_then(serde_json::Value::as_str)
        {
            cfg.decoder_spatial_padding_mode = SpatialPaddingMode::from_str_name(s)?;
        }
        if let Some(v) = get_f32("scaling_factor") {
            cfg.scaling_factor = v;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Dry-run declarative manifest produced by [`AutoencoderKLLTX2Video::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let vae = AutoencoderKLLTX2Video::load(self.clone(), &loader)?;
        Ok(vae.manifest)
    }

    /// Expected tensor table derived directly from the single-source-of-truth [`WeightManifest`].
    pub fn expected_tensors(&self) -> Result<Vec<Ltx25ExpectedTensor>> {
        let manifest = self.manifest()?;
        Ok(manifest
            .weights
            .iter()
            .map(|w| Ltx25ExpectedTensor {
                key: w.key.clone(),
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect())
    }
}

/// Returns `true` if `component` looks like an LTX-2.5 `AutoencoderKLLTX2Video` checkpoint component.
pub fn looks_like_ltx25_video_vae_component(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("latents_mean")
        && has("latents_std")
        && has("encoder.conv_in.conv.weight")
        && has("decoder.conv_out.conv.weight")
}

// ============================================================================
// Pure Rank-<=6 Tensor Primitives (Native CPU + CUDA)
// ============================================================================

/// 4×4 (or general `p × p`, `p_t`) spatial-temporal patchify matching Diffusers
/// `LTX2VideoEncoder3d.forward`:
/// `[B, C, F * p_t, H * p, W * p] -> [B, C * p_t * p * p, F, H, W]`
/// with exact Diffusers channel order `(C, p_t, p_w, p_h)` (`permute(0, 1, 3, 7, 5, 2, 4, 6)`),
/// factored into two rank-5 permutes (`<= MAX_NDIM = 6`) for native CPU + CUDA execution.
pub fn patchify_3d(
    ctx: &StepCtx,
    x: &Tensor,
    patch_size: usize,
    patch_size_t: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "patchify_3d expects 5D [B, C, T, H, W], got {:?}",
            x.shape()
        )));
    }
    if patch_size == 0 || patch_size_t == 0 {
        return Err(Ltx25Error::Config(
            "patchify_3d patch sizes must be > 0".into(),
        ));
    }
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !t.is_multiple_of(patch_size_t)
        || !h.is_multiple_of(patch_size)
        || !w.is_multiple_of(patch_size)
    {
        return Err(Ltx25Error::Grid(format!(
            "patchify_3d input [T={t}, H={h}, W={w}] not divisible by (p_t={patch_size_t}, p={patch_size})"
        )));
    }
    if patch_size == 1 && patch_size_t == 1 {
        return Ok(contiguous(ctx, x)?);
    }
    let f = t / patch_size_t;
    let ph = h / patch_size;
    let pw = w / patch_size;
    let out_c = c * patch_size_t * patch_size * patch_size;
    let p2 = patch_size * patch_size;

    Ok(ctx.scoped_out([b, out_c, f, ph, pw], x.dtype(), |s, out| {
        let xc = contiguous(s, x)?;
        // Stage 1 (rank 5): [B*C*F*p_t, H_out, p_h, W_out, p_w] -> [B*C*F*p_t, p_w, p_h, H_out, W_out]
        let s1 = xc
            .view([b * c * f * patch_size_t, ph, patch_size, pw, patch_size])?
            .permute(&[0, 4, 2, 1, 3])?
            .contiguous(s)?;
        // Stage 2 (rank 5): [B*C, F, p_t, p_w*p_h, H_out*W_out] -> [B*C, p_t, p_w*p_h, F, H_out*W_out]
        let s2 = s1
            .view([b * c, f, patch_size_t, p2, ph * pw])?
            .permute(&[0, 2, 3, 1, 4])?
            .contiguous(s)?;
        let final_v = s2.view([b, out_c, f, ph, pw])?;
        copy_into(s, &final_v, out)
    })?)
}

/// Exact bit-for-bit inverse of [`patchify_3d`] matching Diffusers `LTX2VideoDecoder3d.forward`:
/// `[B, C * p_t * p * p, F, H, W] -> [B, C, F * p_t, H * p, W * p]`
/// (two rank-5 permutes `<= MAX_NDIM = 6` for native CPU + CUDA execution).
pub fn unpatchify_3d(
    ctx: &StepCtx,
    x: &Tensor,
    patch_size: usize,
    patch_size_t: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "unpatchify_3d expects 5D [B, C, F, H, W], got {:?}",
            x.shape()
        )));
    }
    if patch_size == 0 || patch_size_t == 0 {
        return Err(Ltx25Error::Config(
            "unpatchify_3d patch sizes must be > 0".into(),
        ));
    }
    let (b, c_in, f, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let factor = patch_size_t * patch_size * patch_size;
    if !c_in.is_multiple_of(factor) {
        return Err(Ltx25Error::Grid(format!(
            "unpatchify_3d channels ({c_in}) not divisible by p_t*p*p ({factor})"
        )));
    }
    if patch_size == 1 && patch_size_t == 1 {
        return Ok(contiguous(ctx, x)?);
    }
    let c = c_in / factor;
    let p2 = patch_size * patch_size;

    Ok(ctx.scoped_out(
        [b, c, f * patch_size_t, h * patch_size, w * patch_size],
        x.dtype(),
        |s, out| {
            let xc = contiguous(s, x)?;
            // Stage 1 (rank 5): [B*C, p_t, p_w*p_h, F, H*W] -> [B*C, F, p_t, p_w*p_h, H*W]
            let s1 = xc
                .view([b * c, patch_size_t, p2, f, h * w])?
                .permute(&[0, 3, 1, 2, 4])?
                .contiguous(s)?;
            // Stage 2 (rank 5): [B*C*F*p_t, p_w, p_h, H, W] -> [B*C*F*p_t, H, p_h, W, p_w]
            let s2 = s1
                .view([b * c * f * patch_size_t, patch_size, patch_size, h, w])?
                .permute(&[0, 3, 2, 4, 1])?
                .contiguous(s)?;
            let final_v = s2.view([b, c, f * patch_size_t, h * patch_size, w * patch_size])?;
            copy_into(s, &final_v, out)
        },
    )?)
}

/// Exact bit-for-bit NDHWC (`Layout::Nhwc`) counterpart of [`unpatchify_3d`]:
/// `[B, F, H, W, C * p_t * p * p] -> [B, F * p_t, H * p, W * p, C]` (`Layout::Nhwc`),
/// matching Diffusers `(C, p_t, p_w, p_h)` channel layout in a single rank-5 permute when
/// `patch_size_t == 1` (eliminating intermediate NCDHW transposes).
pub fn unpatchify_3d_ndhwc(
    ctx: &StepCtx,
    x: &Tensor,
    patch_size: usize,
    patch_size_t: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "unpatchify_3d_ndhwc expects 5D [B, F, H, W, C], got {:?}",
            x.shape()
        )));
    }
    if patch_size == 0 || patch_size_t == 0 {
        return Err(Ltx25Error::Config(
            "unpatchify_3d_ndhwc patch sizes must be > 0".into(),
        ));
    }
    let (b, f, h, w, c_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let factor = patch_size_t * patch_size * patch_size;
    if !c_in.is_multiple_of(factor) {
        return Err(Ltx25Error::Grid(format!(
            "unpatchify_3d_ndhwc channels ({c_in}) not divisible by p_t*p*p ({factor})"
        )));
    }
    if patch_size == 1 && patch_size_t == 1 {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nhwc));
    }
    let c = c_in / factor;
    let p2 = patch_size * patch_size;

    Ok(ctx
        .scoped_out(
            [b, f * patch_size_t, h * patch_size, w * patch_size, c],
            x.dtype(),
            |s, out| {
                let xc = contiguous(s, x)?;
                let spatial_src = if patch_size_t == 1 {
                    xc
                } else {
                    // Stage 1 (rank 5): [B*F, H*W, C, p_t, p*p] -> [B*F, p_t, H*W, C, p*p]
                    xc.view([b * f, h * w, c, patch_size_t, p2])?
                        .permute(&[0, 3, 1, 2, 4])?
                        .contiguous(s)?
                };
                // Stage 2 (rank 5): [B*F*p_t*H, W, C, p_w, p_h] -> [B*F*p_t*H, p_h, W, p_w, C]
                let unpatched = spatial_src
                    .view([b * f * patch_size_t * h, w, c, patch_size, patch_size])?
                    .permute(&[0, 4, 1, 3, 2])?
                    .contiguous(s)?
                    .view([b, f * patch_size_t, h * patch_size, w * patch_size, c])?;
                copy_into(s, &unpatched, out)
            },
        )?
        .with_layout(Layout::Nhwc))
}

/// 3D space-to-depth matching Diffusers `LTX2VideoDownsampler3d`:
/// `[B, C, T*st, H*sh, W*sw] -> [B, C*st*sh*sw, T, H, W]` with channel order `(C, st, sh, sw)`,
/// factored into rank `<= 5` permutes for native CPU + CUDA execution.
pub fn space_to_depth_3d(
    ctx: &StepCtx,
    x: &Tensor,
    stride: (usize, usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "space_to_depth_3d expects 5D [B, C, T, H, W], got {:?}",
            x.shape()
        )));
    }
    let (st, sh, sw) = stride;
    if st == 0 || sh == 0 || sw == 0 {
        return Err(Ltx25Error::Config(
            "space_to_depth_3d strides must be > 0".into(),
        ));
    }
    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if !t.is_multiple_of(st) || !h.is_multiple_of(sh) || !w.is_multiple_of(sw) {
        return Err(Ltx25Error::Grid(format!(
            "space_to_depth_3d shape [T={t}, H={h}, W={w}] not divisible by stride {stride:?}"
        )));
    }
    if st == 1 && sh == 1 && sw == 1 {
        return Ok(contiguous(ctx, x)?);
    }
    let (to, ho, wo) = (t / st, h / sh, w / sw);
    let out_c = c * st * sh * sw;

    Ok(ctx.scoped_out([b, out_c, to, ho, wo], x.dtype(), |s, out| {
        let xc = contiguous(s, x)?;
        let s1 = if sh == 1 && sw == 1 {
            xc
        } else {
            // [B*C*T_out*st, H_out, sh, W_out, sw] -> [B*C*T_out*st, sh, sw, H_out, W_out]
            xc.view([b * c * to * st, ho, sh, wo, sw])?
                .permute(&[0, 2, 4, 1, 3])?
                .contiguous(s)?
        };
        // [B*C, T_out, st, sh*sw, H_out*W_out] -> [B*C, st, sh*sw, T_out, H_out*W_out]
        let s2 = s1
            .view([b * c, to, st, sh * sw, ho * wo])?
            .permute(&[0, 2, 3, 1, 4])?
            .contiguous(s)?;
        let final_v = s2.view([b, out_c, to, ho, wo])?;
        copy_into(s, &final_v, out)
    })?)
}

/// 3D depth-to-space (exact inverse of [`space_to_depth_3d`]) matching Diffusers
/// `LTX2VideoUpsampler3d`:
/// `[B, C*st*sh*sw, T, H, W] -> [B, C, T*st, H*sh, W*sw]`,
/// factored into rank `<= 5` permutes for native CPU + CUDA execution.
pub fn depth_to_space_3d(
    ctx: &StepCtx,
    x: &Tensor,
    stride: (usize, usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "depth_to_space_3d expects 5D [B, C, T, H, W], got {:?}",
            x.shape()
        )));
    }
    let (st, sh, sw) = stride;
    if st == 0 || sh == 0 || sw == 0 {
        return Err(Ltx25Error::Config(
            "depth_to_space_3d strides must be > 0".into(),
        ));
    }
    let (b, c_in, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let prod = st * sh * sw;
    if !c_in.is_multiple_of(prod) {
        return Err(Ltx25Error::Grid(format!(
            "depth_to_space_3d channels ({c_in}) not divisible by stride product ({prod})"
        )));
    }
    if st == 1 && sh == 1 && sw == 1 {
        return Ok(contiguous(ctx, x)?);
    }
    let c = c_in / prod;

    Ok(ctx.scoped_out([b, c, t * st, h * sh, w * sw], x.dtype(), |s, out| {
        let xc = contiguous(s, x)?;
        // Stage 1 (rank 5): [B*C, st, sh*sw, T, H*W] -> [B*C, T, st, sh*sw, H*W]
        let s1 = xc
            .view([b * c, st, sh * sw, t, h * w])?
            .permute(&[0, 3, 1, 2, 4])?
            .contiguous(s)?;
        let final_v = if sh == 1 && sw == 1 {
            s1.view([b, c, t * st, h, w])?
        } else {
            // Stage 2 (rank 5): [B*C*T*st, sh, sw, H, W] -> [B*C*T*st, H, sh, W, sw]
            s1.view([b * c * t * st, sh, sw, h, w])?
                .permute(&[0, 3, 1, 4, 2])?
                .contiguous(s)?
                .view([b, c, t * st, h * sh, w * sw])?
        };
        copy_into(s, &final_v, out)
    })?)
}

/// Exact bit-for-bit NDHWC (`Layout::Nhwc`) counterpart of [`depth_to_space_3d`]:
/// `[B, T, H, W, C*st*sh*sw] -> [B, T*st, H*sh, W*sw, C]` (`Layout::Nhwc`) with channel order
/// `(C, st, sh, sw)`, factored into 1 rank-5 permute for temporal-only `(2, 1, 1)` or
/// spatial-only `(1, 2, 2)` and 2 rank-5 permutes for joint `(2, 2, 2)`.
pub fn depth_to_space_3d_ndhwc(
    ctx: &StepCtx,
    x: &Tensor,
    stride: (usize, usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "depth_to_space_3d_ndhwc expects 5D [B, T, H, W, C], got {:?}",
            x.shape()
        )));
    }
    let (st, sh, sw) = stride;
    if st == 0 || sh == 0 || sw == 0 {
        return Err(Ltx25Error::Config(
            "depth_to_space_3d_ndhwc strides must be > 0".into(),
        ));
    }
    let (b, t, h, w, c_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let prod = st * sh * sw;
    if !c_in.is_multiple_of(prod) {
        return Err(Ltx25Error::Grid(format!(
            "depth_to_space_3d_ndhwc channels ({c_in}) not divisible by stride product ({prod})"
        )));
    }
    if st == 1 && sh == 1 && sw == 1 {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nhwc));
    }
    let c = c_in / prod;

    Ok(ctx
        .scoped_out([b, t * st, h * sh, w * sw, c], x.dtype(), |s, out| {
            let xc = contiguous(s, x)?;
            let final_v = if sh == 1 && sw == 1 {
                // Temporal-only: [B, T, H*W, C, st] -> [B, T, st, H*W, C]
                xc.view([b, t, h * w, c, st])?
                    .permute(&[0, 1, 4, 2, 3])?
                    .contiguous(s)?
                    .view([b, t * st, h, w, c])?
            } else if st == 1 {
                // Spatial-only: [B*T*H, W, C, sh, sw] -> [B*T*H, sh, W, sw, C]
                xc.view([b * t * h, w, c, sh, sw])?
                    .permute(&[0, 3, 1, 4, 2])?
                    .contiguous(s)?
                    .view([b, t, h * sh, w * sw, c])?
            } else {
                // Spatiotemporal: stage 1 separates `st`, stage 2 separates `(sh, sw)`.
                let s1 = xc
                    .view([b * t, h * w, c, st, sh * sw])?
                    .permute(&[0, 3, 1, 2, 4])?
                    .contiguous(s)?;
                s1.view([b * t * st * h, w, c, sh, sw])?
                    .permute(&[0, 3, 1, 4, 2])?
                    .contiguous(s)?
                    .view([b, t * st, h * sh, w * sw, c])?
            };
            copy_into(s, &final_v, out)
        })?
        .with_layout(Layout::Nhwc))
}

/// Per-channel RMSNorm (`x / sqrt(mean(x^2, dim=channel) + eps)`) on 5D `[B, C, T, H, W]` (NCDHW)
/// or `[B, T, H, W, C]` (`Layout::Nhwc` — zero 5D transpose!) with optional fused trailing SiLU,
/// using `RMSNorm::no_affine` natively on both CPU and CUDA (BF16 & F32).
pub fn per_channel_rms_norm_3d(
    ctx: &StepCtx,
    x: &Tensor,
    eps: f32,
    apply_silu: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "per_channel_rms_norm_3d expects 5D [B, C, T, H, W] or NDHWC [B, T, H, W, C], got {:?}",
            x.shape()
        )));
    }
    let dtype = x.dtype();
    if x.layout() == Layout::Nhwc {
        let (b, t, h, w, c) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let rms = RMSNorm::no_affine(c, eps);
        return Ok(ctx
            .scoped_out([b, t, h, w, c], dtype, |s, out| {
                let xc = contiguous(s, x)?;
                if !apply_silu {
                    rms.forward_into(s, &xc, out)
                } else {
                    let normed = rms.forward(s, &xc)?;
                    let activated = silu(s, &normed)?;
                    copy_into(s, &activated, out)
                }
            })?
            .with_layout(Layout::Nhwc));
    }

    let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let rms = RMSNorm::no_affine(c, eps);

    Ok(ctx.scoped_out([b, c, t, h, w], dtype, |s, out| {
        let xc = contiguous(s, x)?;
        if dtype == DType::Bf16 {
            let as_4d = xc.view([b, c, t, h * w])?.with_layout(Layout::Nchw);
            let ch_last = to_layout(s, &as_4d, Layout::Nhwc)?;
            let normed = rms.forward(s, &ch_last)?;
            let activated = if apply_silu {
                silu(s, &normed)?
            } else {
                normed
            };
            let back = to_layout(s, &activated.with_layout(Layout::Nhwc), Layout::Nchw)?
                .view([b, c, t, h, w])?;
            copy_into(s, &back, out)
        } else {
            let ch_last = xc
                .view([b, c, t * h * w])?
                .permute(&[0, 2, 1])?
                .contiguous(s)?;
            let normed = rms.forward(s, &ch_last)?;
            let activated = if apply_silu {
                silu(s, &normed)?
            } else {
                normed
            };
            let back = activated
                .permute(&[0, 2, 1])?
                .contiguous(s)?
                .view([b, c, t, h, w])?;
            copy_into(s, &back, out)
        }
    })?)
}

/// Channel-wise affine transform `z * scale[c] + shift[c]` on 5D `[B, C, T, H, W]`.
fn channel_affine_5d(
    ctx: &StepCtx,
    z: &Tensor,
    scale_vals: &[f32],
    shift_vals: &[f32],
) -> Result<Tensor> {
    z.validate_live()?;
    if z.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "channel_affine_5d expects 5D [B, C, T, H, W], got {:?}",
            z.shape()
        )));
    }
    let (b, c, t, h, w) = (z.dim(0)?, z.dim(1)?, z.dim(2)?, z.dim(3)?, z.dim(4)?);
    if scale_vals.len() != c || shift_vals.len() != c {
        return Err(Ltx25Error::Config(format!(
            "latent stats length ({}, {}) != latent channels ({c})",
            scale_vals.len(),
            shift_vals.len()
        )));
    }
    let dtype = z.dtype();
    let scale_minus_one: Vec<f32> = scale_vals.iter().map(|&s| s - 1.0).collect();

    Ok(ctx.scoped_out([b, c, t, h, w], dtype, |s, out| {
        let zc = contiguous(s, z)?;
        if dtype == DType::Bf16 {
            let nhwc = to_layout(
                s,
                &zc.view([b, c, t, h * w])?.with_layout(Layout::Nchw),
                Layout::Nhwc,
            )?;
            let shift_t = s.from_host_f32_as_bf16(shift_vals, [c])?;
            let scale_t = s.from_host_f32_as_bf16(&scale_minus_one, [c])?;
            let modulated = affine_modulate(s, &nhwc, &shift_t, &scale_t)?;
            let nchw = to_layout(s, &modulated.with_layout(Layout::Nhwc), Layout::Nchw)?
                .view([b, c, t, h, w])?;
            copy_into(s, &nchw, out)
        } else if s.engine().is_cpu() {
            let ch_last = zc
                .view([b, c, t * h * w])?
                .permute(&[0, 2, 1])?
                .contiguous(s)?;
            let shift_t = s.from_host_f32(shift_vals, [c])?;
            let scale_t = s.from_host_f32(&scale_minus_one, [c])?;
            let modulated = affine_modulate(s, &ch_last, &shift_t, &scale_t)?;
            let back = modulated
                .permute(&[0, 2, 1])?
                .contiguous(s)?
                .view([b, c, t, h, w])?;
            copy_into(s, &back, out)
        } else {
            // Exact F32 fallback when invoked with F32 latents on CUDA.
            let mut vals = s.to_host_f32(&zc)?;
            let thw = t * h * w;
            for bi in 0..b {
                for ci in 0..c {
                    let sc = scale_vals[ci];
                    let sh = shift_vals[ci];
                    let base = (bi * c + ci) * thw;
                    for v in &mut vals[base..base + thw] {
                        *v = *v * sc + sh;
                    }
                }
            }
            let host = Tensor::from_host_f32(&vals, [b, c, t, h, w])?;
            copy_into(s, &host, out)
        }
    })?)
}

/// Normalize 5D video latents `[B, C, T, H, W]`: `((z - mean) * scaling_factor) / std`.
pub fn normalize_latents_5d(
    ctx: &StepCtx,
    z: &Tensor,
    mean: &[f32],
    std: &[f32],
    scaling_factor: f32,
) -> Result<Tensor> {
    if std.iter().any(|&s| !s.is_finite() || s == 0.0) {
        return Err(Ltx25Error::Config(
            "latents_std must be finite and non-zero for normalization".into(),
        ));
    }
    let scale: Vec<f32> = std.iter().map(|&s| scaling_factor / s).collect();
    let shift: Vec<f32> = mean
        .iter()
        .zip(std.iter())
        .map(|(&m, &s)| -m * scaling_factor / s)
        .collect();
    channel_affine_5d(ctx, z, &scale, &shift)
}

/// Denormalize 5D video latents `[B, C, T, H, W]`: `z * std / scaling_factor + mean`.
pub fn denormalize_latents_5d(
    ctx: &StepCtx,
    z: &Tensor,
    mean: &[f32],
    std: &[f32],
    scaling_factor: f32,
) -> Result<Tensor> {
    if !scaling_factor.is_finite() || scaling_factor == 0.0 {
        return Err(Ltx25Error::Config(
            "scaling_factor must be finite and non-zero".into(),
        ));
    }
    let scale: Vec<f32> = std.iter().map(|&s| s / scaling_factor).collect();
    channel_affine_5d(ctx, z, &scale, mean)
}

fn upload_ramp_tensor(
    s: &StepCtx,
    vals: &[f32],
    shape: [usize; 4],
    dtype: DType,
) -> strassen::Result<Tensor> {
    match dtype {
        DType::Bf16 => s.from_host_f32_as_bf16(vals, shape),
        DType::F32 => s.from_host_f32(vals, shape),
        other => {
            let f32_t = s.from_host_f32(vals, shape)?;
            to_dtype(s, &f32_t, other)
        }
    }
}

/// Exact Diffusers vertical overlap blend on 5D `[B, C, T, H, W]` in 3–4 broadcast tensor ops
/// (zero per-row kernel loop, zero 65-way `cat`):
/// for `y in 0..extent`: `out[:,:,:,y,:] = a[:,:,:,-extent+y,:] * (1 - y/extent) + b[:,:,:,y,:] * (y/extent)`.
pub fn blend_v(ctx: &StepCtx, a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
    a.validate_live()?;
    b.validate_live()?;
    if a.ndim() != 5 || b.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "blend_v expects 5D tensors, got a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let ha = a.dim(3)?;
    let hb = b.dim(3)?;
    let (bs, c, t, wb) = (b.dim(0)?, b.dim(1)?, b.dim(2)?, b.dim(4)?);
    if a.dim(0)? != bs || a.dim(1)? != c || a.dim(2)? != t || a.dim(4)? != wb {
        return Err(Ltx25Error::Config(format!(
            "blend_v non-blend dims mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let extent = ha.min(hb).min(blend_extent);
    if extent == 0 {
        return Ok(contiguous(ctx, b)?);
    }
    let dtype = b.dtype();

    Ok(ctx.scoped_out([bs, c, t, hb, wb], dtype, |s, out| {
        let (weights_a, weights_b) = strassen_media::tiling::linear_blend_weights(extent);
        let mut wa_vals = vec![0.0_f32; extent * wb];
        let mut wb_vals = vec![0.0_f32; extent * wb];
        for y in 0..extent {
            wa_vals[y * wb..(y + 1) * wb].fill(weights_a[y]);
            wb_vals[y * wb..(y + 1) * wb].fill(weights_b[y]);
        }
        let wa_gate = upload_ramp_tensor(s, &wa_vals, [1, 1, extent, wb], dtype)?;
        let wb_gate = upload_ramp_tensor(s, &wb_vals, [1, 1, extent, wb], dtype)?;

        let a_ov = a
            .narrow(3, ha - extent, extent)?
            .contiguous(s)?
            .view([1, bs * c * t, extent, wb])?;
        let b_ov = b
            .narrow(3, 0, extent)?
            .contiguous(s)?
            .view([1, bs * c * t, extent, wb])?;
        let mut blended = mul_spatial_gate_nchw(s, &a_ov, &wa_gate)?;
        let b_scaled = mul_spatial_gate_nchw(s, &b_ov, &wb_gate)?;
        add_in_place(s, &mut blended, &b_scaled)?;
        let blended_5d = blended.view([bs, c, t, extent, wb])?;

        if hb > extent {
            let b_rest = b.narrow(3, extent, hb - extent)?;
            let joined = cat(s, &[&blended_5d, &b_rest], 3)?;
            copy_into(s, &joined, out)
        } else {
            copy_into(s, &blended_5d, out)
        }
    })?)
}

/// Exact Diffusers horizontal overlap blend on 5D `[B, C, T, H, W]` in 3–4 broadcast tensor ops
/// (zero per-column kernel loop, zero 65-way `cat`):
/// for `x in 0..extent`: `out[:,:,:,:,x] = a[:,:,:,:,-extent+x] * (1 - x/extent) + b[:,:,:,:,x] * (x/extent)`.
pub fn blend_h(ctx: &StepCtx, a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
    a.validate_live()?;
    b.validate_live()?;
    if a.ndim() != 5 || b.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "blend_h expects 5D tensors, got a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let wa = a.dim(4)?;
    let wb = b.dim(4)?;
    let (bs, c, t, hb) = (b.dim(0)?, b.dim(1)?, b.dim(2)?, b.dim(3)?);
    if a.dim(0)? != bs || a.dim(1)? != c || a.dim(2)? != t || a.dim(3)? != hb {
        return Err(Ltx25Error::Config(format!(
            "blend_h non-blend dims mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let extent = wa.min(wb).min(blend_extent);
    if extent == 0 {
        return Ok(contiguous(ctx, b)?);
    }
    let dtype = b.dtype();

    Ok(ctx.scoped_out([bs, c, t, hb, wb], dtype, |s, out| {
        let (weights_a, weights_b) = strassen_media::tiling::linear_blend_weights(extent);
        let wa_gate = upload_ramp_tensor(s, &weights_a, [1, 1, 1, extent], dtype)?;
        let wb_gate = upload_ramp_tensor(s, &weights_b, [1, 1, 1, extent], dtype)?;

        let a_ov = a
            .narrow(4, wa - extent, extent)?
            .contiguous(s)?
            .view([1, bs * c * t * hb, 1, extent])?;
        let b_ov = b
            .narrow(4, 0, extent)?
            .contiguous(s)?
            .view([1, bs * c * t * hb, 1, extent])?;
        let mut blended = mul_spatial_gate_nchw(s, &a_ov, &wa_gate)?;
        let b_scaled = mul_spatial_gate_nchw(s, &b_ov, &wb_gate)?;
        add_in_place(s, &mut blended, &b_scaled)?;
        let blended_5d = blended.view([bs, c, t, hb, extent])?;

        if wb > extent {
            let b_rest = b.narrow(4, extent, wb - extent)?;
            let joined = cat(s, &[&blended_5d, &b_rest], 4)?;
            copy_into(s, &joined, out)
        } else {
            copy_into(s, &blended_5d, out)
        }
    })?)
}

/// Exact Diffusers temporal overlap blend on 5D `[B, C, T, H, W]` executed natively on GPU/CPU
/// in 3–4 broadcast tensor ops (eliminates single-threaded host FP32 temporal blend loops):
/// for `t in 0..extent`: `out[:,:,t,:,:] = a[:,:,-extent+t,:,:] * (1 - t/extent) + b[:,:,t,:,:] * (t/extent)`.
pub fn blend_t(ctx: &StepCtx, a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
    a.validate_live()?;
    b.validate_live()?;
    if a.ndim() != 5 || b.ndim() != 5 {
        return Err(Ltx25Error::Config(format!(
            "blend_t expects 5D tensors, got a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let ta = a.dim(2)?;
    let tb = b.dim(2)?;
    let (bs, c, hb, wb) = (b.dim(0)?, b.dim(1)?, b.dim(3)?, b.dim(4)?);
    if a.dim(0)? != bs || a.dim(1)? != c || a.dim(3)? != hb || a.dim(4)? != wb {
        return Err(Ltx25Error::Config(format!(
            "blend_t non-blend dims mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let extent = ta.min(tb).min(blend_extent);
    if extent == 0 {
        return Ok(contiguous(ctx, b)?);
    }
    let dtype = b.dtype();

    Ok(ctx.scoped_out([bs, c, tb, hb, wb], dtype, |s, out| {
        let (weights_a, weights_b) = strassen_media::tiling::linear_blend_weights(extent);
        let bc = bs * c;
        let mut wa_vals = Vec::with_capacity(bc * extent);
        let mut wb_vals = Vec::with_capacity(bc * extent);
        for _ in 0..bc {
            wa_vals.extend_from_slice(&weights_a);
            wb_vals.extend_from_slice(&weights_b);
        }
        let wa_gate = upload_ramp_tensor(s, &wa_vals, [bc * extent, 1, 1, 1], dtype)?;
        let wb_gate = upload_ramp_tensor(s, &wb_vals, [bc * extent, 1, 1, 1], dtype)?;

        let a_ov = a
            .narrow(2, ta - extent, extent)?
            .contiguous(s)?
            .view([bc * extent, hb * wb, 1, 1])?;
        let b_ov = b
            .narrow(2, 0, extent)?
            .contiguous(s)?
            .view([bc * extent, hb * wb, 1, 1])?;
        let mut blended = mul_spatial_gate_nchw(s, &a_ov, &wa_gate)?;
        let b_scaled = mul_spatial_gate_nchw(s, &b_ov, &wb_gate)?;
        add_in_place(s, &mut blended, &b_scaled)?;
        let blended_5d = blended.view([bs, c, extent, hb, wb])?;

        if tb > extent {
            let b_rest = b.narrow(2, extent, tb - extent)?;
            let joined = cat(s, &[&blended_5d, &b_rest], 2)?;
            copy_into(s, &joined, out)
        } else {
            copy_into(s, &blended_5d, out)
        }
    })?)
}

// ============================================================================
// Building Blocks (`LTX2VideoCausalConv3d`, ResNet, Downsampler, Upsampler)
// ============================================================================

/// Causal / symmetric temporal-replicate + spatial zero/reflect 3D convolution matching Diffusers
/// `LTX2VideoCausalConv3d` (`<name>.conv.{weight, bias}`).
#[derive(Debug, Clone)]
struct Ltx25CausalConv3d {
    conv: Conv3d,
    kernel_size: (usize, usize, usize),
    spatial_padding_mode: SpatialPaddingMode,
}

impl Ltx25CausalConv3d {
    fn load(
        w: &WeightLoader,
        name: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        spatial_padding_mode: SpatialPaddingMode,
    ) -> strassen::Result<Self> {
        let (ph, pw) = match spatial_padding_mode {
            SpatialPaddingMode::Zeros => (kernel_size.1 / 2, kernel_size.2 / 2),
            // Reflect padding is applied explicitly via `nn::causal_pad3d` before Conv3d.
            SpatialPaddingMode::Reflect => (0, 0),
        };
        let cfg = Conv3dConfig::symmetric(in_channels, out_channels, kernel_size, (0, ph, pw));
        let conv = w.pp(name).conv3d("conv", cfg)?;
        Ok(Self {
            conv,
            kernel_size,
            spatial_padding_mode,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, causal: bool) -> strassen::Result<Tensor> {
        x.validate_live()?;
        let is_ndhwc = x.layout() == Layout::Nhwc;
        let (b, t, h, w) = if is_ndhwc {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        } else {
            (x.dim(0)?, x.dim(2)?, x.dim(3)?, x.dim(4)?)
        };
        let t_dim: isize = if is_ndhwc { 1 } else { 2 };
        let c_out = self.conv.config.out_channels;
        let out_shape = if is_ndhwc {
            [b, t, h, w, c_out]
        } else {
            [b, c_out, t, h, w]
        };
        let out_layout = if is_ndhwc {
            Layout::Nhwc
        } else {
            Layout::Contiguous
        };
        let kt = self.kernel_size.0;
        let pad_h = self.kernel_size.1 / 2;
        let pad_w = self.kernel_size.2 / 2;

        ctx.scoped_out(out_shape, x.dtype(), |s, out| {
            let padded_t = if kt <= 1 {
                contiguous(s, x)?.with_layout(out_layout)
            } else if causal {
                let first = x.narrow(t_dim, 0, 1)?;
                let mut parts: Vec<&Tensor> = Vec::with_capacity(kt);
                for _ in 0..(kt - 1) {
                    parts.push(&first);
                }
                parts.push(x);
                cat(s, &parts, t_dim)?.with_layout(out_layout)
            } else {
                let left = (kt - 1) / 2;
                let right = (kt - 1) - left;
                let first = x.narrow(t_dim, 0, 1)?;
                let last = x.narrow(t_dim, t - 1, 1)?;
                let mut parts: Vec<&Tensor> = Vec::with_capacity(left + 1 + right);
                for _ in 0..left {
                    parts.push(&first);
                }
                parts.push(x);
                for _ in 0..right {
                    parts.push(&last);
                }
                cat(s, &parts, t_dim)?.with_layout(out_layout)
            };

            let conv_in = match self.spatial_padding_mode {
                SpatialPaddingMode::Zeros => padded_t,
                SpatialPaddingMode::Reflect if pad_h > 0 || pad_w > 0 => {
                    causal_pad3d(s, &padded_t, 0, (pad_w, pad_w, pad_h, pad_h))?
                }
                SpatialPaddingMode::Reflect => padded_t,
            };
            let y = self.conv.forward(s, &conv_in)?;
            copy_into(s, &y, out)
        })
        .map(|t| t.with_layout(out_layout))
    }
}

#[derive(Debug, Clone)]
struct Ltx25VideoResnetBlock3d {
    conv1: Ltx25CausalConv3d,
    conv2: Ltx25CausalConv3d,
    rms_norm_eps: f32,
}

impl Ltx25VideoResnetBlock3d {
    fn load(
        w: &WeightLoader,
        channels: usize,
        rms_norm_eps: f32,
        spatial_padding_mode: SpatialPaddingMode,
    ) -> strassen::Result<Self> {
        let conv1 = Ltx25CausalConv3d::load(
            w,
            "conv1",
            channels,
            channels,
            (3, 3, 3),
            spatial_padding_mode,
        )?;
        let conv2 = Ltx25CausalConv3d::load(
            w,
            "conv2",
            channels,
            channels,
            (3, 3, 3),
            spatial_padding_mode,
        )?;
        Ok(Self {
            conv1,
            conv2,
            rms_norm_eps,
        })
    }

    /// Compute the residual delta `conv2(silu(norm2(conv1(silu(norm1(x))))))` while reclaiming
    /// `norm1` and `conv1` buffers via `scoped_out` BEFORE `conv2` runs (halving peak scratch).
    fn forward_residual_delta(&self, ctx: &StepCtx, x: &Tensor, causal: bool) -> Result<Tensor> {
        let layout = x.layout();
        let n2 = ctx
            .scoped_out(x.dim_vec(), x.dtype(), |s, out| {
                let n1 = per_channel_rms_norm_3d(s, x, self.rms_norm_eps, true)
                    .map_err(ltx_err_to_strassen)?;
                let c1 = self.conv1.forward(s, &n1, causal)?;
                let n2 = per_channel_rms_norm_3d(s, &c1, self.rms_norm_eps, true)
                    .map_err(ltx_err_to_strassen)?;
                copy_into(s, &n2, out)
            })?
            .with_layout(layout);
        Ok(self.conv2.forward(ctx, &n2, causal)?)
    }
}

/// Residual 3D space-to-depth downsampler matching Diffusers `LTX2VideoDownsampler3d`.
#[derive(Debug, Clone)]
struct Ltx25VideoDownsampler3d {
    conv: Ltx25CausalConv3d,
    stride: (usize, usize, usize),
    out_channels: usize,
    group_size: usize,
}

impl Ltx25VideoDownsampler3d {
    fn load(
        w: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        mode: Ltx25VideoScaleMode,
        spatial_padding_mode: SpatialPaddingMode,
    ) -> strassen::Result<Self> {
        let stride = mode.stride();
        let prod = mode.stride_product();
        let group_size = (in_channels * prod) / out_channels;
        let conv_out_channels = out_channels / prod;
        let conv = Ltx25CausalConv3d::load(
            w,
            "conv",
            in_channels,
            conv_out_channels,
            (3, 3, 3),
            spatial_padding_mode,
        )?;
        Ok(Self {
            conv,
            stride,
            out_channels,
            group_size,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, causal: bool) -> Result<Tensor> {
        let (b, _c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let (st, sh, sw) = self.stride;
        let t_pad = t + (st - 1);
        if !t_pad.is_multiple_of(st) || !h.is_multiple_of(sh) || !w.is_multiple_of(sw) {
            return Err(Ltx25Error::Grid(format!(
                "downsampler input [T={t} (+{}), H={h}, W={w}] not divisible by stride {:?}",
                st - 1,
                self.stride
            )));
        }
        let (to, ho, wo) = (t_pad / st, h / sh, w / sw);
        let dtype = x.dtype();

        Ok(ctx.scoped_out([b, self.out_channels, to, ho, wo], dtype, |s, out| {
            // Prepend `x[:, :, :st - 1]` along temporal dim 2 when `st > 1`.
            let prepended = if st > 1 {
                let head = x.narrow(2, 0, st - 1)?;
                cat(s, &[&head, x], 2)?
            } else {
                contiguous(s, x)?
            };

            // Residual path: space-to-depth -> channel group mean (`[B, out_c, T_o, H_o, W_o]`).
            let residual = s.scoped_out([b, self.out_channels, to, ho, wo], dtype, |rs, res_out| {
                let s2d = space_to_depth_3d(rs, &prepended, self.stride)
                    .map_err(ltx_err_to_strassen)?;
                if self.group_size == 1 {
                    return copy_into(rs, &s2d, res_out);
                }
                let thw = to * ho * wo;
                let grouped = s2d.view([b * self.out_channels, self.group_size, thw])?;
                let mut acc = rs.alloc([b * self.out_channels, 1, thw], dtype)?;
                copy_into(rs, &grouped.narrow(1, 0, 1)?, &mut acc)?;
                for g in 1..self.group_size {
                    rs.scope(|gs| {
                        let part = grouped.narrow(1, g, 1)?.contiguous(gs)?;
                        add_in_place(gs, &mut acc, &part)
                    })?;
                }
                scale_in_place(rs, &mut acc, 1.0 / (self.group_size as f32))?;
                let mean_5d = acc.view([b, self.out_channels, to, ho, wo])?;
                copy_into(rs, &mean_5d, res_out)
            })?;

            // Main conv path: causal conv3d -> space-to-depth -> add residual.
            let conv_out = self.conv.forward(s, &prepended, causal)?;
            let mut main = space_to_depth_3d(s, &conv_out, self.stride)
                .map_err(ltx_err_to_strassen)?;
            add_in_place(s, &mut main, &residual)?;
            copy_into(s, &main, out)
        })?)
    }
}

/// Residual 3D depth-to-space upsampler matching Diffusers `LTX2VideoUpsampler3d`.
#[derive(Debug, Clone)]
struct Ltx25VideoUpsampler3d {
    conv: Ltx25CausalConv3d,
    stride: (usize, usize, usize),
    out_channels: usize,
    upscale_factor: usize,
    residual: bool,
}

impl Ltx25VideoUpsampler3d {
    fn load(
        w: &WeightLoader,
        in_channels: usize,
        mode: Ltx25VideoScaleMode,
        upscale_factor: usize,
        residual: bool,
        spatial_padding_mode: SpatialPaddingMode,
    ) -> strassen::Result<Self> {
        let stride = mode.stride();
        let prod = mode.stride_product();
        let conv_out_channels = (in_channels * prod) / upscale_factor;
        let out_channels = in_channels / upscale_factor;
        let conv = Ltx25CausalConv3d::load(
            w,
            "conv",
            in_channels,
            conv_out_channels,
            (3, 3, 3),
            spatial_padding_mode,
        )?;
        Ok(Self {
            conv,
            stride,
            out_channels,
            upscale_factor,
            residual,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, causal: bool) -> Result<Tensor> {
        let is_ndhwc = x.layout() == Layout::Nhwc;
        let (b, t, h, w) = if is_ndhwc {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        } else {
            (x.dim(0)?, x.dim(2)?, x.dim(3)?, x.dim(4)?)
        };
        let (st, sh, sw) = self.stride;
        let to = t * st - (st - 1);
        let ho = h * sh;
        let wo = w * sw;
        let dtype = x.dtype();
        let out_shape = if is_ndhwc {
            [b, to, ho, wo, self.out_channels]
        } else {
            [b, self.out_channels, to, ho, wo]
        };
        let out_layout = if is_ndhwc {
            Layout::Nhwc
        } else {
            Layout::Contiguous
        };
        let t_dim: isize = if is_ndhwc { 1 } else { 2 };
        let c_dim: isize = if is_ndhwc { 4 } else { 1 };

        Ok(ctx
            .scoped_out(out_shape, dtype, |s, out| {
                // Main path: causal conv3d -> depth-to-space -> trim leading `st - 1` frames.
                let conv_out = self.conv.forward(s, x, causal)?;
                let d2s = if is_ndhwc {
                    depth_to_space_3d_ndhwc(s, &conv_out, self.stride)
                        .map_err(ltx_err_to_strassen)?
                } else {
                    depth_to_space_3d(s, &conv_out, self.stride).map_err(ltx_err_to_strassen)?
                };
                let mut main = if st > 1 {
                    d2s.narrow(t_dim, st - 1, to)?
                        .contiguous(s)?
                        .with_layout(out_layout)
                } else {
                    d2s
                };

                if self.residual {
                    let res_d2s = if is_ndhwc {
                        depth_to_space_3d_ndhwc(s, x, self.stride).map_err(ltx_err_to_strassen)?
                    } else {
                        depth_to_space_3d(s, x, self.stride).map_err(ltx_err_to_strassen)?
                    };
                    let res_trim = if st > 1 {
                        res_d2s
                            .narrow(t_dim, st - 1, to)?
                            .contiguous(s)?
                            .with_layout(out_layout)
                    } else {
                        res_d2s
                    };
                    let repeats = (st * sh * sw) / self.upscale_factor;
                    let residual = if repeats > 1 {
                        let refs: Vec<&Tensor> = vec![&res_trim; repeats];
                        cat(s, &refs, c_dim)?
                    } else {
                        res_trim
                    };
                    add_in_place(s, &mut main, &residual)?;
                }

                copy_into(s, &main, out)
            })?
            .with_layout(out_layout))
    }
}

/// Run a chain of same-shape 3D ResNet blocks with constant `O(1)` scratch usage (accumulating
/// directly in `final_out` and rewinding each resnet's inner scope before the next resnet begins).
fn run_resnet_chain_constant_scratch(
    ctx: &StepCtx,
    resnets: &[Ltx25VideoResnetBlock3d],
    x: &Tensor,
    causal: bool,
) -> Result<Tensor> {
    let layout = x.layout();
    if resnets.is_empty() {
        return Ok(contiguous(ctx, x)?.with_layout(layout));
    }
    let shape = x.dim_vec();
    let dtype = x.dtype();
    Ok(ctx
        .scoped_out(shape, dtype, |stage_ctx, final_out| {
            copy_into(stage_ctx, x, final_out)?;
            *final_out = final_out.clone().with_layout(layout);
            for resnet in resnets {
                stage_ctx.scope(|s| {
                    let delta = resnet
                        .forward_residual_delta(s, final_out, causal)
                        .map_err(ltx_err_to_strassen)?;
                    add_in_place(s, final_out, &delta)
                })?;
            }
            Ok(())
        })?
        .with_layout(layout))
}

#[derive(Debug, Clone)]
struct Ltx25VideoDownBlock3d {
    resnets: Vec<Ltx25VideoResnetBlock3d>,
    downsampler: Option<Ltx25VideoDownsampler3d>,
}

impl Ltx25VideoDownBlock3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        num_layers: usize,
        scaled: bool,
        mode: Ltx25VideoScaleMode,
        rms_norm_eps: f32,
        spatial_padding_mode: SpatialPaddingMode,
    ) -> strassen::Result<Self> {
        let mut resnets = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            resnets.push(Ltx25VideoResnetBlock3d::load(
                &w.pp(format!("resnets.{i}")),
                in_channels,
                rms_norm_eps,
                spatial_padding_mode,
            )?);
        }
        let downsampler = if scaled {
            Some(Ltx25VideoDownsampler3d::load(
                &w.pp("downsamplers.0"),
                in_channels,
                out_channels,
                mode,
                spatial_padding_mode,
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsampler,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, causal: bool) -> Result<Tensor> {
        let h = run_resnet_chain_constant_scratch(ctx, &self.resnets, x, causal)?;
        match &self.downsampler {
            Some(ds) => ds.forward(ctx, &h, causal),
            None => Ok(h),
        }
    }
}

#[derive(Debug, Clone)]
struct Ltx25VideoUpBlock3d {
    upsampler: Option<Ltx25VideoUpsampler3d>,
    resnets: Vec<Ltx25VideoResnetBlock3d>,
}

impl Ltx25VideoUpBlock3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &WeightLoader,
        out_channels: usize,
        num_layers: usize,
        scaled: bool,
        mode: Ltx25VideoScaleMode,
        upscale_factor: usize,
        upsample_residual: bool,
        rms_norm_eps: f32,
        spatial_padding_mode: SpatialPaddingMode,
    ) -> strassen::Result<Self> {
        let upsampler = if scaled {
            Some(Ltx25VideoUpsampler3d::load(
                &w.pp("upsamplers.0"),
                out_channels * upscale_factor,
                mode,
                upscale_factor,
                upsample_residual,
                spatial_padding_mode,
            )?)
        } else {
            None
        };
        let mut resnets = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            resnets.push(Ltx25VideoResnetBlock3d::load(
                &w.pp(format!("resnets.{i}")),
                out_channels,
                rms_norm_eps,
                spatial_padding_mode,
            )?);
        }
        Ok(Self { upsampler, resnets })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, causal: bool) -> Result<Tensor> {
        let h = match &self.upsampler {
            Some(us) => us.forward(ctx, x, causal)?,
            None => contiguous(ctx, x)?.with_layout(x.layout()),
        };
        run_resnet_chain_constant_scratch(ctx, &self.resnets, &h, causal)
    }
}

// ============================================================================
// Top-Level `AutoencoderKLLTX2Video` (170 Tensors)
// ============================================================================

#[derive(Debug)]
struct VaeStatsInner {
    latents_mean: WeightTensor,
    latents_std: WeightTensor,
}

#[derive(Debug)]
struct VideoEncoderInner {
    conv_in: Ltx25CausalConv3d,
    down_blocks: Vec<Ltx25VideoDownBlock3d>,
    mid_resnets: Vec<Ltx25VideoResnetBlock3d>,
    conv_out: Ltx25CausalConv3d,
}

#[derive(Debug)]
struct VideoDecoderInner {
    conv_in: Ltx25CausalConv3d,
    mid_resnets: Vec<Ltx25VideoResnetBlock3d>,
    up_blocks: Vec<Ltx25VideoUpBlock3d>,
    conv_out: Ltx25CausalConv3d,
}

/// LTX-2.5 170-tensor 3D Video VAE (`AutoencoderKLLTX2Video`) on `strassen::v1`.
#[derive(Debug)]
pub struct AutoencoderKLLTX2Video {
    config: Ltx25VideoVaeConfig,
    stats: PinnedModule<VaeStatsInner>,
    encoder: PinnedModule<VideoEncoderInner>,
    decoder: PinnedModule<VideoDecoderInner>,
    manifest: WeightManifest,
}

impl AutoencoderKLLTX2Video {
    /// Load all 170 tensors cleanly via `WeightLoader` (works identically in `manifest()`,
    /// `synthetic()`, `from_host_bytes_map()`, and live GPU `from_checkpoint_live()` modes).
    pub fn load(config: Ltx25VideoVaeConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;

        let stats = loader.pinned_group("vae_stats", |w| {
            let latents_mean = w.tensor("latents_mean", [config.latent_channels])?;
            let latents_std = w.tensor("latents_std", [config.latent_channels])?;
            Ok(VaeStatsInner {
                latents_mean,
                latents_std,
            })
        })?;

        let encoder = loader.pinned_group("vae_encoder", |w| {
            let enc = w.pp("encoder");
            let pad_mode = config.encoder_spatial_padding_mode;
            let mut ch = config.latent_channels;
            let conv_in = Ltx25CausalConv3d::load(
                &enc,
                "conv_in",
                config.patched_in_channels(),
                ch,
                (3, 3, 3),
                pad_mode,
            )?;

            let mut down_blocks = Vec::with_capacity(config.block_out_channels.len());
            for i in 0..config.block_out_channels.len() {
                let next_ch = config.block_out_channels[i];
                down_blocks.push(Ltx25VideoDownBlock3d::load(
                    &enc.pp(format!("down_blocks.{i}")),
                    ch,
                    next_ch,
                    config.layers_per_block[i],
                    config.spatio_temporal_scaling[i],
                    config.downsample_type[i],
                    config.rms_norm_eps,
                    pad_mode,
                )?);
                ch = next_ch;
            }

            let mid_layers = *config.layers_per_block.last().unwrap_or(&0);
            let mid_pp = enc.pp("mid_block");
            let mut mid_resnets = Vec::with_capacity(mid_layers);
            for i in 0..mid_layers {
                mid_resnets.push(Ltx25VideoResnetBlock3d::load(
                    &mid_pp.pp(format!("resnets.{i}")),
                    ch,
                    config.rms_norm_eps,
                    pad_mode,
                )?);
            }

            let conv_out = Ltx25CausalConv3d::load(
                &enc,
                "conv_out",
                ch,
                config.latent_channels + 1,
                (3, 3, 3),
                pad_mode,
            )?;
            Ok(VideoEncoderInner {
                conv_in,
                down_blocks,
                mid_resnets,
                conv_out,
            })
        })?;

        let decoder = loader.pinned_group("vae_decoder", |w| {
            let dec = w.pp("decoder");
            let pad_mode = config.decoder_spatial_padding_mode;
            let rev_ch: Vec<usize> = config
                .decoder_block_out_channels
                .iter()
                .copied()
                .rev()
                .collect();
            let rev_layers: Vec<usize> = config
                .decoder_layers_per_block
                .iter()
                .copied()
                .rev()
                .collect();
            let rev_scale: Vec<bool> = config
                .decoder_spatio_temporal_scaling
                .iter()
                .copied()
                .rev()
                .collect();
            let rev_res: Vec<bool> = config.upsample_residual.iter().copied().rev().collect();
            let rev_fac: Vec<usize> = config.upsample_factor.iter().copied().rev().collect();

            let mut ch = rev_ch[0];
            let conv_in = Ltx25CausalConv3d::load(
                &dec,
                "conv_in",
                config.latent_channels,
                ch,
                (3, 3, 3),
                pad_mode,
            )?;

            let mid_pp = dec.pp("mid_block");
            let mut mid_resnets = Vec::with_capacity(rev_layers[0]);
            for i in 0..rev_layers[0] {
                mid_resnets.push(Ltx25VideoResnetBlock3d::load(
                    &mid_pp.pp(format!("resnets.{i}")),
                    ch,
                    config.rms_norm_eps,
                    pad_mode,
                )?);
            }

            let mut up_blocks = Vec::with_capacity(rev_ch.len());
            for i in 0..rev_ch.len() {
                let out_ch = rev_ch[i] / rev_fac[i];
                up_blocks.push(Ltx25VideoUpBlock3d::load(
                    &dec.pp(format!("up_blocks.{i}")),
                    out_ch,
                    rev_layers[i + 1],
                    rev_scale[i],
                    config.upsample_type[i],
                    rev_fac[i],
                    rev_res[i],
                    config.rms_norm_eps,
                    pad_mode,
                )?);
                ch = out_ch;
            }

            let conv_out = Ltx25CausalConv3d::load(
                &dec,
                "conv_out",
                ch,
                config.patched_out_channels(),
                (3, 3, 3),
                pad_mode,
            )?;
            Ok(VideoDecoderInner {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            })
        })?;

        let manifest = loader.finish_manifest();
        Ok(Self {
            config,
            stats,
            encoder,
            decoder,
            manifest,
        })
    }

    #[inline]
    pub fn config(&self) -> &Ltx25VideoVaeConfig {
        &self.config
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Enable spatial tiling with validated tile geometry.
    pub fn enable_tiling(&mut self, mut tiling: Ltx25VideoTileConfig) -> Result<()> {
        tiling.enabled = true;
        tiling.validate(self.config.spatial_compression_ratio())?;
        self.config.tiling = tiling;
        Ok(())
    }

    /// Read `(latents_mean, latents_std)` buffers as host `Vec<f32>`.
    pub fn latents_mean_std_f32(&self, ctx: &StepCtx) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok(self.stats.with_pinned(ctx, |st| {
            let mean = ctx.to_host_f32(st.latents_mean.as_tensor())?;
            let std = ctx.to_host_f32(st.latents_std.as_tensor())?;
            Ok((mean, std))
        })?)
    }

    /// Normalize latents `[B, C, F, H, W]` using checkpoint `latents_mean` & `latents_std`:
    /// `((z - latents_mean) * scaling_factor) / latents_std`.
    pub fn normalize_latents(&self, ctx: &StepCtx, z: &Tensor) -> Result<Tensor> {
        let (mean, std) = self.latents_mean_std_f32(ctx)?;
        normalize_latents_5d(ctx, z, &mean, &std, self.config.scaling_factor)
    }

    /// Denormalize latents `[B, C, F, H, W]` using checkpoint `latents_mean` & `latents_std`:
    /// `z * latents_std / scaling_factor + latents_mean`.
    pub fn denormalize_latents(&self, ctx: &StepCtx, z: &Tensor) -> Result<Tensor> {
        let (mean, std) = self.latents_mean_std_f32(ctx)?;
        denormalize_latents_5d(ctx, z, &mean, &std, self.config.scaling_factor)
    }

    /// Untiled raw encoder returning Diffusers posterior moments `[B, 2 * latent_channels, f, h, w]`
    /// (first `latent_channels` = mean, trailing `latent_channels` = broadcast scalar logvar).
    pub fn encode_moments_untiled(
        &self,
        ctx: &StepCtx,
        pixels: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        pixels.validate_live()?;
        if pixels.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Video::encode expects 5D [B, C, T, H, W], got {:?}",
                pixels.shape()
            )));
        }
        let (b, c, t, h, w) = (
            pixels.dim(0)?,
            pixels.dim(1)?,
            pixels.dim(2)?,
            pixels.dim(3)?,
            pixels.dim(4)?,
        );
        if c != self.config.in_channels {
            return Err(Ltx25Error::Config(format!(
                "encoder input channels ({c}) != configured in_channels ({})",
                self.config.in_channels
            )));
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        if t == 0 || !(t - 1).is_multiple_of(t_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder pixel frames ({t}) must satisfy {t_ratio}*k + 1"
            )));
        }
        if h == 0 || w == 0 || !h.is_multiple_of(s_ratio) || !w.is_multiple_of(s_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder spatial dims ({h}x{w}) must be positive multiples of {s_ratio}"
            )));
        }
        let f_lat = (t - 1) / t_ratio + 1;
        let h_lat = h / s_ratio;
        let w_lat = w / s_ratio;
        let use_causal = causal.unwrap_or(self.config.encoder_causal);
        let z_ch = self.config.latent_channels;
        let dtype = pixels.dtype();

        Ok(self.encoder.with_pinned(ctx, |enc| {
            ctx.scoped_out([b, 2 * z_ch, f_lat, h_lat, w_lat], dtype, |s, out| {
                let patched =
                    patchify_3d(s, pixels, self.config.patch_size, self.config.patch_size_t)
                        .map_err(ltx_err_to_strassen)?;
                let mut h_t = enc.conv_in.forward(s, &patched, use_causal)?;
                for block in &enc.down_blocks {
                    h_t = block
                        .forward(s, &h_t, use_causal)
                        .map_err(ltx_err_to_strassen)?;
                }
                h_t = run_resnet_chain_constant_scratch(s, &enc.mid_resnets, &h_t, use_causal)
                    .map_err(ltx_err_to_strassen)?;
                h_t = per_channel_rms_norm_3d(s, &h_t, self.config.rms_norm_eps, true)
                    .map_err(ltx_err_to_strassen)?;
                let raw = enc.conv_out.forward(s, &h_t, use_causal)?; // [B, z_ch + 1, f, h, w]

                // Diffusers: repeat the single logvar channel `z_ch - 1` more times so total channels = `2 * z_ch`.
                let last_ch = raw.narrow(1, z_ch, 1)?.contiguous(s)?;
                let mut parts: Vec<&Tensor> = Vec::with_capacity(z_ch);
                parts.push(&raw);
                for _ in 0..(z_ch - 1) {
                    parts.push(&last_ch);
                }
                let moments = cat(s, &parts, 1)?;
                copy_into(s, &moments, out)
            })
        })?)
    }

    /// Spatially tiled encoder matching Diffusers `AutoencoderKLLTX2Video.tiled_encode` &
    /// `packages/ltx-2.5/ltx_2_5/vae.py`: blends overlapping tiles in row-major order while
    /// retaining only active overlap strips (`above_strips` + `left_strip`).
    pub fn encode_moments_tiled(
        &self,
        ctx: &StepCtx,
        pixels: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        pixels.validate_live()?;
        if pixels.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "encode_moments_tiled expects 5D [B, C, T, H, W], got {:?}",
                pixels.shape()
            )));
        }
        let (b, c, t, height, width) = (
            pixels.dim(0)?,
            pixels.dim(1)?,
            pixels.dim(2)?,
            pixels.dim(3)?,
            pixels.dim(4)?,
        );
        if c != self.config.in_channels {
            return Err(Ltx25Error::Config(format!(
                "encoder input channels ({c}) != configured in_channels ({})",
                self.config.in_channels
            )));
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let tc = self.config.tiling;
        tc.validate(s_ratio)?;
        if t == 0 || !(t - 1).is_multiple_of(t_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder pixel frames ({t}) must satisfy {t_ratio}*k + 1"
            )));
        }
        if height == 0
            || width == 0
            || !height.is_multiple_of(s_ratio)
            || !width.is_multiple_of(s_ratio)
        {
            return Err(Ltx25Error::Grid(format!(
                "encoder spatial dims ({height}x{width}) must be positive multiples of {s_ratio}"
            )));
        }

        if height <= tc.tile_sample_min_height && width <= tc.tile_sample_min_width {
            return self.encode_moments_untiled(ctx, pixels, causal);
        }

        let f_lat = (t - 1) / t_ratio + 1;
        let lat_h = height / s_ratio;
        let lat_w = width / s_ratio;
        let tile_lat_min_h = tc.tile_sample_min_height / s_ratio;
        let tile_lat_min_w = tc.tile_sample_min_width / s_ratio;
        let tile_lat_step_h = tc.tile_sample_stride_height / s_ratio;
        let tile_lat_step_w = tc.tile_sample_stride_width / s_ratio;
        let blend_rows = tile_lat_min_h - tile_lat_step_h;
        let blend_cols = tile_lat_min_w - tile_lat_step_w;
        let out_ch = 2 * self.config.latent_channels;
        let dtype = pixels.dtype();

        Ok(self.encoder.with_pinned(ctx, |_| {
            ctx.scoped_out([b, out_ch, f_lat, lat_h, lat_w], dtype, |s, out| {
                let mut above_strips: Vec<Tensor> = Vec::new();
                let mut result_rows: Vec<Tensor> = Vec::new();
                let mut i = 0usize;
                while i < height {
                    let mut below_strips: Vec<Tensor> = Vec::new();
                    let mut left_strip: Option<Tensor> = None;
                    let mut row_crops: Vec<Tensor> = Vec::new();
                    let mut j = 0usize;
                    let mut col = 0usize;
                    let tile_px_h = tc.tile_sample_min_height.min(height - i);

                    while j < width {
                        let tile_px_w = tc.tile_sample_min_width.min(width - j);
                        let th = tile_px_h / s_ratio;
                        let tw = tile_px_w / s_ratio;
                        let crop_h = tile_lat_step_h.min(th);
                        let crop_w = tile_lat_step_w.min(tw);
                        let bh = blend_rows.min(th);
                        let bw = blend_cols.min(tw);
                        let need_below = i + tc.tile_sample_stride_height < height && bh > 0;
                        let need_left = j + tc.tile_sample_stride_width < width && bw > 0;

                        // Pre-allocate only the cropped tile and active overlap strips in `s`;
                        // full uncropped tile + blend intermediates rewind immediately when `ts` exits.
                        let mut crop = s.alloc([b, out_ch, f_lat, crop_h, crop_w], dtype)?;
                        let mut below_strip = if need_below {
                            Some(s.alloc([b, out_ch, f_lat, bh, tw], dtype)?)
                        } else {
                            None
                        };
                        let mut next_left = if need_left {
                            Some(s.alloc([b, out_ch, f_lat, th, bw], dtype)?)
                        } else {
                            None
                        };

                        s.scope(|ts| {
                            let tile_in = pixels
                                .narrow(3, i, tile_px_h)?
                                .narrow(4, j, tile_px_w)?;
                            let mut tile = self
                                .encode_moments_untiled(ts, &tile_in, causal)
                                .map_err(ltx_err_to_strassen)?;

                            if !above_strips.is_empty() {
                                tile = blend_v(ts, &above_strips[col], &tile, blend_rows)
                                    .map_err(ltx_err_to_strassen)?;
                            }
                            if let Some(ref left) = left_strip {
                                tile = blend_h(ts, left, &tile, blend_cols)
                                    .map_err(ltx_err_to_strassen)?;
                            }

                            if let Some(ref mut dst) = below_strip {
                                copy_into(ts, &tile.narrow(3, th - bh, bh)?, dst)?;
                            }
                            if let Some(ref mut dst) = next_left {
                                copy_into(ts, &tile.narrow(4, tw - bw, bw)?, dst)?;
                            }
                            copy_into(
                                ts,
                                &tile.narrow(3, 0, crop_h)?.narrow(4, 0, crop_w)?,
                                &mut crop,
                            )
                        })?;

                        if let Some(strip) = below_strip {
                            below_strips.push(strip);
                        }
                        left_strip = next_left;
                        row_crops.push(crop);

                        j += tc.tile_sample_stride_width;
                        col += 1;
                    }
                    let row_refs: Vec<&Tensor> = row_crops.iter().collect();
                    result_rows.push(cat(s, &row_refs, 4)?);
                    above_strips = below_strips;
                    i += tc.tile_sample_stride_height;
                }
                let row_refs: Vec<&Tensor> = result_rows.iter().collect();
                let joined = cat(s, &row_refs, 3)?;
                let trimmed = joined.narrow(3, 0, lat_h)?.narrow(4, 0, lat_w)?;
                copy_into(s, &trimmed, out)
            })
        })?)
    }

    /// Encode video pixels `[B, 3, 8k+1, 32h, 32w]` into posterior moments `[B, 256, k+1, h, w]`,
    /// automatically selecting spatial tiling when enabled and dimensions exceed tile minimums.
    pub fn encode_moments(
        &self,
        ctx: &StepCtx,
        pixels: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        let tc = self.config.tiling;
        if tc.enabled
            && (pixels.dim(3)? > tc.tile_sample_min_height
                || pixels.dim(4)? > tc.tile_sample_min_width)
        {
            self.encode_moments_tiled(ctx, pixels, causal)
        } else {
            self.encode_moments_untiled(ctx, pixels, causal)
        }
    }

    /// Encode video pixels `[B, 3, 8k+1, 32h, 32w]` into unnormalized posterior `mode()` latents
    /// `[B, 128, k+1, h, w]` (matching Python `VideoVAE.latents`).
    pub fn encode_unnormalized(
        &self,
        ctx: &StepCtx,
        pixels: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        pixels.validate_live()?;
        if pixels.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "encode_unnormalized expects 5D [B, C, T, H, W], got {:?}",
                pixels.shape()
            )));
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let (b, t, h, w) = (pixels.dim(0)?, pixels.dim(2)?, pixels.dim(3)?, pixels.dim(4)?);
        let z_ch = self.config.latent_channels;
        if t == 0 || !(t - 1).is_multiple_of(t_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder pixel frames ({t}) must satisfy {t_ratio}*k + 1"
            )));
        }
        if h == 0 || w == 0 || !h.is_multiple_of(s_ratio) || !w.is_multiple_of(s_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder spatial dims ({h}x{w}) must be positive multiples of {s_ratio}"
            )));
        }
        let out_shape = [b, z_ch, (t - 1) / t_ratio + 1, h / s_ratio, w / s_ratio];
        Ok(ctx.scoped_out(out_shape, pixels.dtype(), |s, out| {
            let moments = self
                .encode_moments(s, pixels, causal)
                .map_err(ltx_err_to_strassen)?;
            let mean = moments.narrow(1, 0, z_ch)?;
            copy_into(s, &mean, out)
        })?)
    }

    /// Encode video pixels `[B, 3, 8k+1, 32h, 32w]` into normalized posterior `mode()` latents
    /// `(mode - latents_mean) / latents_std` (`[B, 128, k+1, h, w]`).
    pub fn encode(
        &self,
        ctx: &StepCtx,
        pixels: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        let (mean, std) = self.latents_mean_std_f32(ctx)?;
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let (b, t, h, w) = (pixels.dim(0)?, pixels.dim(2)?, pixels.dim(3)?, pixels.dim(4)?);
        if t == 0 || !(t - 1).is_multiple_of(t_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder pixel frames ({t}) must satisfy {t_ratio}*k + 1"
            )));
        }
        if h == 0 || w == 0 || !h.is_multiple_of(s_ratio) || !w.is_multiple_of(s_ratio) {
            return Err(Ltx25Error::Grid(format!(
                "encoder spatial dims ({h}x{w}) must be positive multiples of {s_ratio}"
            )));
        }
        let out_shape = [
            b,
            self.config.latent_channels,
            (t - 1) / t_ratio + 1,
            h / s_ratio,
            w / s_ratio,
        ];
        Ok(ctx.scoped_out(out_shape, pixels.dtype(), |s, out| {
            let unnorm = self
                .encode_unnormalized(s, pixels, causal)
                .map_err(ltx_err_to_strassen)?;
            let norm = normalize_latents_5d(s, &unnorm, &mean, &std, self.config.scaling_factor)
                .map_err(ltx_err_to_strassen)?;
            copy_into(s, &norm, out)
        })?)
    }

    /// Untiled decoder operating on already-denormalized latents `[B, 128, f, h, w]` ->
    /// `[B, 3, 8*(f - 1) + 1, 32*h, 32*w]` with per-stage `scoped_out` scratch reclamation.
    pub fn decode_denormalized_untiled(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        latents.validate_live()?;
        if latents.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Video::decode expects 5D [B, C, F, H, W], got {:?}",
                latents.shape()
            )));
        }
        let (c, f, h, w) = (
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        if c != self.config.latent_channels {
            return Err(Ltx25Error::Config(format!(
                "decoder input channels ({c}) != configured latent_channels ({})",
                self.config.latent_channels
            )));
        }
        if f == 0 || h == 0 || w == 0 {
            return Err(Ltx25Error::Grid(format!(
                "decoder latent grid [F={f}, H={h}, W={w}] must be positive"
            )));
        }
        let use_causal = causal.unwrap_or(self.config.decoder_causal);

        Ok(self.decoder.with_pinned(ctx, |dec| {
            self.decode_denormalized_untiled_pinned(ctx, dec, latents, use_causal)
        })?)
    }

    fn decode_denormalized_untiled_pinned(
        &self,
        ctx: &StepCtx,
        dec: &VideoDecoderInner,
        latents: &Tensor,
        use_causal: bool,
    ) -> strassen::Result<Tensor> {
        let (b, f, h, w) = (
            latents.dim(0)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_t = (f - 1) * t_ratio + 1;
        let out_h = h * s_ratio;
        let out_w = w * s_ratio;
        let dtype = latents.dtype();
        // Keep all 5D decoder activations in NDHWC (`Layout::Nhwc`) end-to-end across Conv3d,
        // PerChannelRMSNorm, SiLU, depth-to-space, and unpatchify — converting layout ONLY once
        // on the tiny latent input and once on the final 3-channel RGB output!
        ctx.scoped_out(
            [b, self.config.out_channels, out_t, out_h, out_w],
            dtype,
            |s, out| {
                let lat_contig = latents.contiguous(s)?;
                let lat_ndhwc = to_layout(s, &lat_contig, Layout::Nhwc)?;
                let mut h_t = dec.conv_in.forward(s, &lat_ndhwc, use_causal)?;
                h_t = run_resnet_chain_constant_scratch(s, &dec.mid_resnets, &h_t, use_causal)
                    .map_err(ltx_err_to_strassen)?;
                for up in &dec.up_blocks {
                    h_t = up
                        .forward(s, &h_t, use_causal)
                        .map_err(ltx_err_to_strassen)?;
                }
                h_t = per_channel_rms_norm_3d(s, &h_t, self.config.rms_norm_eps, true)
                    .map_err(ltx_err_to_strassen)?;
                let patched = dec.conv_out.forward(s, &h_t, use_causal)?;
                let pixels_ndhwc = unpatchify_3d_ndhwc(
                    s,
                    &patched,
                    self.config.patch_size,
                    self.config.patch_size_t,
                )
                .map_err(ltx_err_to_strassen)?;
                let pixels = to_layout(s, &pixels_ndhwc, Layout::Nchw)?;
                copy_into(s, &pixels, out)
            },
        )
    }

    #[cfg(test)]
    fn decode_denormalized_untiled_ncdhw_ref(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        let use_causal = causal.unwrap_or(self.config.decoder_causal);
        let (b, f, h, w) = (
            latents.dim(0)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_t = (f - 1) * t_ratio + 1;
        let out_h = h * s_ratio;
        let out_w = w * s_ratio;
        let dtype = latents.dtype();
        Ok(self.decoder.with_pinned(ctx, |dec| {
            ctx.scoped_out(
                [b, self.config.out_channels, out_t, out_h, out_w],
                dtype,
                |s, out| {
                    let lat_contig = latents.contiguous(s)?;
                    let mut h_t = dec.conv_in.forward(s, &lat_contig, use_causal)?;
                    h_t = run_resnet_chain_constant_scratch(s, &dec.mid_resnets, &h_t, use_causal)
                        .map_err(ltx_err_to_strassen)?;
                    for up in &dec.up_blocks {
                        h_t = up
                            .forward(s, &h_t, use_causal)
                            .map_err(ltx_err_to_strassen)?;
                    }
                    h_t = per_channel_rms_norm_3d(s, &h_t, self.config.rms_norm_eps, true)
                        .map_err(ltx_err_to_strassen)?;
                    let patched = dec.conv_out.forward(s, &h_t, use_causal)?;
                    let pixels = unpatchify_3d(
                        s,
                        &patched,
                        self.config.patch_size,
                        self.config.patch_size_t,
                    )
                    .map_err(ltx_err_to_strassen)?;
                    copy_into(s, &pixels, out)
                },
            )
        })?)
    }

    /// Conservative peak VRAM estimate (bytes) for an untiled 3D causal decode of a single-batch
    /// latent volume `[1, C, f, h, w]` at `dtype`.
    ///
    /// Accounts for the final full-resolution NDHWC decoder feature stage (`5×` live activations
    /// covering scoped resnet ping-pong, temporal pad, conv output, and cuDNN workspace), the
    /// decoded RGB pixel output, and a 512 MiB allocator safety margin.
    pub fn estimate_untiled_decode_vram_bytes(
        &self,
        f: usize,
        h: usize,
        w: usize,
        dtype: DType,
    ) -> usize {
        if f == 0 || h == 0 || w == 0 {
            return 0;
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_t = (f - 1).saturating_mul(t_ratio).saturating_add(1);
        let out_h = h.saturating_mul(s_ratio);
        let out_w = w.saturating_mul(s_ratio);
        let elem = dtype.byte_size().max(1);

        let dec_last_c = self
            .config
            .decoder_block_out_channels
            .first()
            .copied()
            .unwrap_or(256)
            / self.config.upsample_factor.first().copied().unwrap_or(1).max(1);
        let feat_h = out_h / self.config.patch_size.max(1);
        let feat_w = out_w / self.config.patch_size.max(1);
        let feat_bytes = dec_last_c
            .saturating_mul(out_t)
            .saturating_mul(feat_h)
            .saturating_mul(feat_w)
            .saturating_mul(elem);
        let out_bytes = self
            .config
            .out_channels
            .saturating_mul(out_t)
            .saturating_mul(out_h)
            .saturating_mul(out_w)
            .saturating_mul(elem);
        feat_bytes
            .saturating_mul(5)
            .saturating_add(out_bytes)
            .saturating_add(512 * 1024 * 1024)
    }

    /// Estimate peak VRAM (bytes) for one concrete [`Ltx25DecodeLevel`] on `[1, C, f, h, w]`,
    /// including any active GPU-resident temporal blend tail buffer.
    pub fn estimate_decode_level_vram_bytes(
        &self,
        f: usize,
        h: usize,
        w: usize,
        dtype: DType,
        level: Ltx25DecodeLevel,
    ) -> usize {
        if f == 0 || h == 0 || w == 0 {
            return 0;
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let sample_h = h.saturating_mul(s_ratio);
        let sample_w = w.saturating_mul(s_ratio);
        let (temporal_spec, spatial_tile) = level.resolve(f, sample_h, sample_w, s_ratio);
        let chunk_f = match temporal_spec {
            Some((min_f, _stride_f)) => min_f.saturating_add(1).min(f),
            None => f,
        };
        let base_peak = if spatial_tile.enabled
            && (sample_h > spatial_tile.tile_sample_min_height
                || sample_w > spatial_tile.tile_sample_min_width)
        {
            self.estimate_tiled_decode_vram_bytes(chunk_f, h, w, dtype, spatial_tile)
        } else {
            self.estimate_untiled_decode_vram_bytes(chunk_f, h, w, dtype)
        };
        if let Some((min_f, stride_f)) = temporal_spec {
            let blend_frames = min_f.saturating_sub(stride_f).saturating_mul(t_ratio);
            let tail_bytes = self
                .config
                .out_channels
                .saturating_mul(blend_frames)
                .saturating_mul(sample_h)
                .saturating_mul(sample_w)
                .saturating_mul(dtype.byte_size().max(1));
            base_peak.saturating_add(tail_bytes)
        } else {
            base_peak
        }
    }

    /// Proactively pick the largest [`Ltx25DecodeLevel`] that fits `free_vram_bytes` BEFORE
    /// launching chunk/tile 0, avoiding reactive OOM recompute cascades on 32 GB / 24 GB / 16 GB /
    /// 6 GB-capped GPUs while preserving `run_adaptive` as a safety net for unexpected OOMs.
    pub fn select_decode_level_for_free_vram(
        &self,
        f: usize,
        h: usize,
        w: usize,
        dtype: DType,
        free_vram_bytes: Option<u64>,
    ) -> Ltx25DecodeLevel {
        let s_ratio = self.config.spatial_compression_ratio();
        let sample_h = h.saturating_mul(s_ratio);
        let sample_w = w.saturating_mul(s_ratio);
        let start = Ltx25DecodeLevel::initial_for_shape(f, sample_h, sample_w, s_ratio);
        let Some(free) = free_vram_bytes else {
            return start;
        };
        let mut lvl = start;
        loop {
            let need = self.estimate_decode_level_vram_bytes(f, h, w, dtype, lvl) as u64;
            if free >= need {
                return lvl;
            }
            match lvl.step_down(f, sample_h, sample_w, s_ratio) {
                Some(next) => lvl = next,
                None => return lvl,
            }
        }
    }

    /// Reclaim idle ephemeral scratch and any deficit of evictable DiT `StreamTail` VMM weight
    /// pages needed so the VAE sees full available VRAM headroom before picking the initial
    /// [`Ltx25DecodeLevel`].
    fn prepare_vram_and_select_level(
        &self,
        ctx: &StepCtx,
        f: usize,
        h: usize,
        w: usize,
        dtype: DType,
    ) -> Ltx25DecodeLevel {
        let engine = ctx.engine();
        if !engine.is_cuda() {
            return self.select_decode_level_for_free_vram(f, h, w, dtype, None);
        }
        engine.release_ephemeral_buffers();
        let effective_free = || -> Option<u64> {
            let (used, total) = engine.mem_info()?;
            let raw_free = total.saturating_sub(used);
            let budget = engine.vram_budget_bytes();
            if budget > 0 && budget < total {
                Some(raw_free.min(budget.saturating_sub(used.min(budget))))
            } else {
                Some(raw_free)
            }
        };
        if let Some(free_before) = effective_free() {
            let full_need = self.estimate_untiled_decode_vram_bytes(f, h, w, dtype) as u64;
            // Reserve 1 GiB headroom for VAE decoder weights (~800 MiB) + cuDNN plans.
            let target_free = full_need.saturating_add(1024 * 1024 * 1024);
            if free_before < target_free {
                let shortfall = usize::try_from(target_free - free_before).unwrap_or(usize::MAX);
                let _ = engine.reclaim_own_vmm_weights_up_to(shortfall);
            }
        }
        let free_after = effective_free();
        self.select_decode_level_for_free_vram(f, h, w, dtype, free_after)
    }

    fn estimate_tiled_decode_vram_bytes(
        &self,
        f: usize,
        h: usize,
        w: usize,
        dtype: DType,
        tc: Ltx25VideoTileConfig,
    ) -> usize {
        if f == 0 || h == 0 || w == 0 {
            return 0;
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_t = (f - 1).saturating_mul(t_ratio).saturating_add(1);
        let out_h = h.saturating_mul(s_ratio);
        let out_w = w.saturating_mul(s_ratio);
        let elem = dtype.byte_size().max(1);

        let tile_lh = (tc.tile_sample_min_height / s_ratio.max(1)).max(1).min(h);
        let tile_lw = (tc.tile_sample_min_width / s_ratio.max(1)).max(1).min(w);
        let tile_peak = self.estimate_untiled_decode_vram_bytes(f, tile_lh, tile_lw, dtype);
        let full_out_bytes = self
            .config
            .out_channels
            .saturating_mul(out_t)
            .saturating_mul(out_h)
            .saturating_mul(out_w)
            .saturating_mul(elem);
        // Tiled decode retains `out` + row crops + joined rows (~4× full RGB output) alongside one tile.
        tile_peak.saturating_add(full_out_bytes.saturating_mul(4))
    }

    /// Select an [`Ltx25VideoTileConfig`] given live free GPU VRAM (`free_vram_bytes`).
    ///
    /// - Preserves `self.config.tiling` when `free_vram_bytes` is `None` (CPU).
    /// - Disables spatial tiling (`enabled = false`) when `free_vram_bytes` comfortably fits the
    ///   untiled decode requirement.
    /// - Automatically enables spatial tiling when `free_vram_bytes` is below the untiled decode
    ///   requirement, and tightens tile size (`384×384` stride `320`, then `256×256` stride `192`
    ///   when divisible by `spatial_compression_ratio()`) if free VRAM is still tight.
    pub fn select_tiling_for_free_vram(
        &self,
        f: usize,
        h: usize,
        w: usize,
        dtype: DType,
        free_vram_bytes: Option<u64>,
    ) -> Ltx25VideoTileConfig {
        let mut tc = self.config.tiling;
        let Some(free) = free_vram_bytes else {
            return tc;
        };
        let untiled_need = self.estimate_untiled_decode_vram_bytes(f, h, w, dtype) as u64;
        if free >= untiled_need {
            tc.enabled = false;
            return tc;
        }
        tc.enabled = true;
        let s_ratio = self.config.spatial_compression_ratio();
        for &(tile_px, stride_px) in &[(384usize, 320usize), (256usize, 192usize)] {
            let cur_need = self.estimate_tiled_decode_vram_bytes(f, h, w, dtype, tc) as u64;
            if free >= cur_need {
                break;
            }
            if (tc.tile_sample_min_height > tile_px || tc.tile_sample_min_width > tile_px)
                && tile_px.is_multiple_of(s_ratio)
                && stride_px.is_multiple_of(s_ratio)
            {
                tc = Ltx25VideoTileConfig {
                    enabled: true,
                    tile_sample_min_height: tile_px,
                    tile_sample_min_width: tile_px,
                    tile_sample_stride_height: stride_px,
                    tile_sample_stride_width: stride_px,
                };
            }
        }
        tc
    }

    /// Spatially tiled decoder on already-denormalized latents matching Diffusers
    /// `AutoencoderKLLTX2Video.tiled_decode` and `packages/ltx-2.5/ltx_2_5/vae.py`:
    /// decodes one spatial tile at a time inside `scoped_out` and retains only active
    /// vertical/horizontal overlap strips (`blend_v`/`blend_h`).
    pub fn decode_denormalized_tiled(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        let mut tc = self.config.tiling;
        tc.enabled = true;
        self.decode_denormalized_with_tiling(ctx, latents, causal, tc)
    }

    /// Decode already-denormalized latents `[B, 128, f, h, w]` -> `[B, 3, 8*(f - 1) + 1, 32*h, 32*w]`
    /// using an explicit [`Ltx25VideoTileConfig`] (falling back to untiled when `tc.enabled == false`
    /// or dims fit within one tile).
    pub fn decode_denormalized_with_tiling(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        causal: Option<bool>,
        tc: Ltx25VideoTileConfig,
    ) -> Result<Tensor> {
        latents.validate_live()?;
        if latents.ndim() != 5 {
            return Err(Ltx25Error::Config(format!(
                "decode_denormalized_tiled expects 5D [B, C, F, H, W], got {:?}",
                latents.shape()
            )));
        }
        let (b, c, f, lat_h, lat_w) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
            latents.dim(4)?,
        );
        if c != self.config.latent_channels {
            return Err(Ltx25Error::Config(format!(
                "decoder input channels ({c}) != configured latent_channels ({})",
                self.config.latent_channels
            )));
        }
        if f == 0 || lat_h == 0 || lat_w == 0 {
            return Err(Ltx25Error::Grid(format!(
                "decoder latent grid [F={f}, H={lat_h}, W={lat_w}] must be positive"
            )));
        }
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        if !tc.enabled {
            return self.decode_denormalized_untiled(ctx, latents, causal);
        }
        tc.validate(s_ratio)?;

        let tile_lat_min_h = tc.tile_sample_min_height / s_ratio;
        let tile_lat_min_w = tc.tile_sample_min_width / s_ratio;
        let tile_lat_step_h = tc.tile_sample_stride_height / s_ratio;
        let tile_lat_step_w = tc.tile_sample_stride_width / s_ratio;

        if lat_h <= tile_lat_min_h && lat_w <= tile_lat_min_w {
            return self.decode_denormalized_untiled(ctx, latents, causal);
        }

        let blend_rows = tc.tile_sample_min_height - tc.tile_sample_stride_height;
        let blend_cols = tc.tile_sample_min_width - tc.tile_sample_stride_width;
        let out_t = (f - 1) * t_ratio + 1;
        let sample_h = lat_h * s_ratio;
        let sample_w = lat_w * s_ratio;
        let dtype = latents.dtype();

        let use_causal = causal.unwrap_or(self.config.decoder_causal);
        Ok(self.decoder.with_pinned(ctx, |dec| {
            ctx.scoped_out(
                [b, self.config.out_channels, out_t, sample_h, sample_w],
                dtype,
                |s, out| {
                    let mut above_strips: Vec<Tensor> = Vec::new();
                    let mut result_rows: Vec<Tensor> = Vec::new();
                    let mut i = 0usize;
                    while i < lat_h {
                        let mut below_strips: Vec<Tensor> = Vec::new();
                        let mut left_strip: Option<Tensor> = None;
                        let mut row_crops: Vec<Tensor> = Vec::new();
                        let mut j = 0usize;
                        let mut col = 0usize;
                        let tile_lh = tile_lat_min_h.min(lat_h - i);

                        while j < lat_w {
                            let tile_lw = tile_lat_min_w.min(lat_w - j);
                            let th = tile_lh * s_ratio;
                            let tw = tile_lw * s_ratio;
                            let crop_h = tc.tile_sample_stride_height.min(th);
                            let crop_w = tc.tile_sample_stride_width.min(tw);
                            let bh = blend_rows.min(th);
                            let bw = blend_cols.min(tw);
                            let need_below = i + tile_lat_step_h < lat_h && bh > 0;
                            let need_left = j + tile_lat_step_w < lat_w && bw > 0;

                            // Pre-allocate only the cropped tile and active overlap strips in `s`;
                            // full uncropped decoded tile + blend intermediates rewind immediately when `ts` exits.
                            let mut crop = s.alloc(
                                [b, self.config.out_channels, out_t, crop_h, crop_w],
                                dtype,
                            )?;
                            let mut below_strip = if need_below {
                                Some(s.alloc(
                                    [b, self.config.out_channels, out_t, bh, tw],
                                    dtype,
                                )?)
                            } else {
                                None
                            };
                            let mut next_left = if need_left {
                                Some(s.alloc(
                                    [b, self.config.out_channels, out_t, th, bw],
                                    dtype,
                                )?)
                            } else {
                                None
                            };

                            s.scope(|ts| {
                                let z_tile = latents
                                    .narrow(3, i, tile_lh)?
                                    .narrow(4, j, tile_lw)?
                                    .contiguous(ts)?;
                                let mut tile = self.decode_denormalized_untiled_pinned(
                                    ts,
                                    dec,
                                    &z_tile,
                                    use_causal,
                                )?;

                                if !above_strips.is_empty() {
                                    tile = blend_v(ts, &above_strips[col], &tile, blend_rows)
                                        .map_err(ltx_err_to_strassen)?;
                                }
                                if let Some(ref left) = left_strip {
                                    tile = blend_h(ts, left, &tile, blend_cols)
                                        .map_err(ltx_err_to_strassen)?;
                                }

                                if let Some(ref mut dst) = below_strip {
                                    let src = tile.narrow(3, th - bh, bh)?.contiguous(ts)?;
                                    copy_into(ts, &src, dst)?;
                                }
                                if let Some(ref mut dst) = next_left {
                                    let src = tile.narrow(4, tw - bw, bw)?.contiguous(ts)?;
                                    copy_into(ts, &src, dst)?;
                                }
                                let crop_src = tile
                                    .narrow(3, 0, crop_h)?
                                    .narrow(4, 0, crop_w)?
                                    .contiguous(ts)?;
                                copy_into(ts, &crop_src, &mut crop)
                            })?;

                            if let Some(strip) = below_strip {
                                below_strips.push(strip);
                            }
                            left_strip = next_left;
                            row_crops.push(crop);

                            j += tile_lat_step_w;
                            col += 1;
                        }
                        let row_refs: Vec<&Tensor> = row_crops.iter().collect();
                        result_rows.push(cat(s, &row_refs, 4)?);
                        above_strips = below_strips;
                        i += tile_lat_step_h;
                    }
                    let row_refs: Vec<&Tensor> = result_rows.iter().collect();
                    let joined = cat(s, &row_refs, 3)?;
                    let trimmed = joined.narrow(3, 0, sample_h)?.narrow(4, 0, sample_w)?;
                    copy_into(s, &trimmed, out)
                },
            )
        })?)
    }

    fn upload_latents_5d(
        s: &StepCtx,
        host: &[f32],
        shape: [usize; 5],
        dtype: DType,
    ) -> strassen::Result<Tensor> {
        match dtype {
            DType::Bf16 => s.from_host_f32_as_bf16(host, shape),
            DType::F32 => s.from_host_f32(host, shape),
            other => Err(strassen::Error::Unsupported(format!(
                "AutoencoderKLLTX2Video adaptive decode requires BF16 or F32, got {other}"
            ))),
        }
    }

    #[inline]
    fn norm_neg1_pos1_to_u8(v: f32) -> u8 {
        if !v.is_finite() {
            return 0;
        }
        ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8
    }

    /// Copy an emitted 5D `[B, C, emit_t, H, W]` chunk into host FP32 `out_host` (`[B, C, out_t, H, W]`),
    /// downloading raw BF16 bytes (2× less PCIe traffic than FP32 D2H) when `dtype == Bf16`.
    fn write_nchw_chunk_to_host_f32(
        s: &StepCtx,
        emit_slice: &Tensor,
        out_host: &mut [f32],
        out_t: usize,
        written_t: usize,
    ) -> strassen::Result<()> {
        let (b, out_c, emit_t, h, w) = (
            emit_slice.dim(0)?,
            emit_slice.dim(1)?,
            emit_slice.dim(2)?,
            emit_slice.dim(3)?,
            emit_slice.dim(4)?,
        );
        let px_hw = h * w;
        let contig = emit_slice.contiguous(s)?;
        let raw = s.to_host_bytes(&contig)?;
        match contig.dtype() {
            DType::Bf16 => {
                for bi in 0..b {
                    for ci in 0..out_c {
                        let src_elem_off = (bi * out_c + ci) * emit_t * px_hw;
                        let dst_off = ((bi * out_c + ci) * out_t + written_t) * px_hw;
                        let count = emit_t * px_hw;
                        let src_bytes = &raw[src_elem_off * 2..(src_elem_off + count) * 2];
                        let dst_slice = &mut out_host[dst_off..dst_off + count];
                        for (dst, pair) in dst_slice.iter_mut().zip(src_bytes.chunks_exact(2)) {
                            let bits = u16::from_le_bytes([pair[0], pair[1]]);
                            *dst = f32::from_bits(u32::from(bits) << 16);
                        }
                    }
                }
            }
            DType::F32 => {
                for bi in 0..b {
                    for ci in 0..out_c {
                        let src_elem_off = (bi * out_c + ci) * emit_t * px_hw;
                        let dst_off = ((bi * out_c + ci) * out_t + written_t) * px_hw;
                        let count = emit_t * px_hw;
                        let src_bytes = &raw[src_elem_off * 4..(src_elem_off + count) * 4];
                        let dst_slice = &mut out_host[dst_off..dst_off + count];
                        for (dst, quad) in dst_slice.iter_mut().zip(src_bytes.chunks_exact(4)) {
                            *dst = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                        }
                    }
                }
            }
            other => {
                return Err(strassen::Error::Unsupported(format!(
                    "write_nchw_chunk_to_host_f32 expects BF16 or F32, got {other}"
                )));
            }
        }
        Ok(())
    }

    /// Convert an emitted 5D `[B, 3, emit_t, H, W]` chunk into interleaved host RGB8
    /// (`[B, out_t, H, W, 3]`), using the GPU `nchw_to_rgb8` kernel on CUDA (4× less PCIe D2H
    /// traffic than FP32 and zero CPU float conversion!) and BF16-byte D2H fallback on CPU.
    fn write_nchw_chunk_to_host_rgb8(
        s: &StepCtx,
        emit_slice: &Tensor,
        rgb8_out: &mut [u8],
        out_t: usize,
        written_t: usize,
    ) -> strassen::Result<()> {
        let (b, out_c, emit_t, h, w) = (
            emit_slice.dim(0)?,
            emit_slice.dim(1)?,
            emit_slice.dim(2)?,
            emit_slice.dim(3)?,
            emit_slice.dim(4)?,
        );
        let px_hw = h * w;
        let contig = emit_slice.contiguous(s)?;
        if b == 1
            && out_c == 3
            && let Some(rgb8_gpu) = nchw_to_rgb8_neg1_pos1_cuda_if_supported(
                s,
                &contig.view([1, 3, emit_t * h, w])?,
            )?
        {
            let bytes = s.to_host_bytes(&rgb8_gpu)?;
            let dst_start = written_t * px_hw * 3;
            rgb8_out[dst_start..dst_start + bytes.len()].copy_from_slice(&bytes);
            return Ok(());
        }
        let raw = s.to_host_bytes(&contig)?;
        match contig.dtype() {
            DType::Bf16 => {
                for bi in 0..b {
                    for ti in 0..emit_t {
                        let dst_frame = (bi * out_t + written_t + ti) * px_hw * out_c;
                        for ci in 0..out_c {
                            let src_plane = ((bi * out_c + ci) * emit_t + ti) * px_hw;
                            let src_bytes = &raw[src_plane * 2..(src_plane + px_hw) * 2];
                            for (p, pair) in src_bytes.chunks_exact(2).enumerate() {
                                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                                let v = f32::from_bits(u32::from(bits) << 16);
                                rgb8_out[dst_frame + p * out_c + ci] =
                                    Self::norm_neg1_pos1_to_u8(v);
                            }
                        }
                    }
                }
            }
            DType::F32 => {
                for bi in 0..b {
                    for ti in 0..emit_t {
                        let dst_frame = (bi * out_t + written_t + ti) * px_hw * out_c;
                        for ci in 0..out_c {
                            let src_plane = ((bi * out_c + ci) * emit_t + ti) * px_hw;
                            let src_bytes = &raw[src_plane * 4..(src_plane + px_hw) * 4];
                            for (p, quad) in src_bytes.chunks_exact(4).enumerate() {
                                let v = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                rgb8_out[dst_frame + p * out_c + ci] =
                                    Self::norm_neg1_pos1_to_u8(v);
                            }
                        }
                    }
                }
            }
            other => {
                return Err(strassen::Error::Unsupported(format!(
                    "write_nchw_chunk_to_host_rgb8 expects BF16 or F32, got {other}"
                )));
            }
        }
        Ok(())
    }

    /// Copy trailing `tail_len` frames of `eff_px` (`[B, C, eff_t, H, W]`) into the leading
    /// `tail_len` temporal slots of `prev_tail_buf` (`[B, C, blend_num_frames, H, W]`), staying
    /// strictly contiguous for CUDA `copy_into` even when `tail_len < blend_num_frames`.
    fn store_gpu_temporal_tail(
        s: &StepCtx,
        eff_px: &Tensor,
        prev_tail_buf: &mut Tensor,
        tail_len: usize,
    ) -> strassen::Result<()> {
        let eff_t = eff_px.dim(2)?;
        let cap_t = prev_tail_buf.dim(2)?;
        let tail_src = eff_px.narrow(2, eff_t - tail_len, tail_len)?.contiguous(s)?;
        if tail_len == cap_t {
            copy_into(s, &tail_src, prev_tail_buf)
        } else {
            let (b, c) = (eff_px.dim(0)?, eff_px.dim(1)?);
            for bi in 0..b {
                for ci in 0..c {
                    let src_c = tail_src.narrow(0, bi, 1)?.narrow(1, ci, 1)?;
                    let mut dst_c = prev_tail_buf
                        .narrow(0, bi, 1)?
                        .narrow(1, ci, 1)?
                        .narrow(2, 0, tail_len)?;
                    copy_into(s, &src_c, &mut dst_c)?;
                }
            }
            Ok(())
        }
    }

    /// Core temporal-chunked GPU/CPU decode driver: keeps the active `blend_num_frames` overlap
    /// tail on GPU (`blend_t` in 3–4 GPU launches, zero CPU FP32 blend) and invokes `emit_chunk`
    /// ONLY on the emitted `[B, C, emit_t, H, W]` frames.
    #[allow(clippy::too_many_arguments)]
    fn decode_denormalized_chunks_streaming(
        &self,
        ctx: &StepCtx,
        latents_host: &[f32],
        shape: [usize; 5],
        dtype: DType,
        causal: Option<bool>,
        temporal_spec: Option<(usize, usize)>,
        spatial_tile: Ltx25VideoTileConfig,
        mut emit_chunk: impl FnMut(&StepCtx, &Tensor, usize) -> strassen::Result<()>,
    ) -> strassen::Result<[usize; 5]> {
        let [b, c, f, h, w] = shape;
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_c = self.config.out_channels;
        let out_t = (f - 1) * t_ratio + 1;
        let sample_h = h * s_ratio;
        let sample_w = w * s_ratio;
        let out_shape = [b, out_c, out_t, sample_h, sample_w];

        let Some((tile_lat_min_f, tile_lat_stride_f)) = temporal_spec else {
            ctx.scope(|s| {
                let z_t = Self::upload_latents_5d(s, latents_host, shape, dtype)?;
                let px_t = self
                    .decode_denormalized_with_tiling(s, &z_t, causal, spatial_tile)
                    .map_err(ltx_err_to_strassen)?;
                emit_chunk(s, &px_t, 0)
            })?;
            return Ok(out_shape);
        };

        let tile_sample_stride_f = tile_lat_stride_f * t_ratio;
        let blend_num_frames = tile_lat_min_f.saturating_sub(tile_lat_stride_f) * t_ratio;
        let lat_hw = h * w;
        let mut written_t = 0usize;

        ctx.scope(|outer_s| {
            let mut prev_tail_buf = if blend_num_frames > 0 {
                Some(outer_s.alloc([b, out_c, blend_num_frames, sample_h, sample_w], dtype)?)
            } else {
                None
            };
            let mut prev_tail_len = 0usize;
            let mut t_idx = 0usize;

            while t_idx < f && written_t < out_t {
                let t_end = (t_idx + tile_lat_min_f + 1).min(f);
                let chunk_f = t_end - t_idx;
                if t_idx > 0 && chunk_f <= 1 {
                    break;
                }

                let mut chunk_z_host = vec![0.0_f32; b * c * chunk_f * lat_hw];
                for bi in 0..b {
                    for ci in 0..c {
                        let src_bc = (bi * c + ci) * f;
                        let dst_bc = (bi * c + ci) * chunk_f;
                        let src_start = (src_bc + t_idx) * lat_hw;
                        let dst_start = dst_bc * lat_hw;
                        chunk_z_host[dst_start..dst_start + chunk_f * lat_hw]
                            .copy_from_slice(&latents_host[src_start..src_start + chunk_f * lat_hw]);
                    }
                }

                let chunk_out_t = (chunk_f - 1) * t_ratio + 1;
                // `Ltx25VideoUpsampler3d` trims leading `st - 1` frames, so for `t_idx > 0`,
                // `chunk_px[0]` is global frame `t_idx * t_ratio` (the duplicate causal anchor
                // already emitted by the previous chunk), and `chunk_px[1..chunk_out_t]` are
                // global frames `t_idx * t_ratio + 1 ..= (t_end - 1) * t_ratio`.
                let frame_offset = usize::from(t_idx > 0);
                let eff_t = chunk_out_t.saturating_sub(frame_offset);
                if eff_t == 0 {
                    break;
                }
                let target_emit = if t_idx == 0 {
                    tile_sample_stride_f + 1
                } else {
                    tile_sample_stride_f
                };
                let emit_t = target_emit.min(eff_t).min(out_t - written_t);
                let has_more_chunks =
                    t_idx + tile_lat_stride_f < f && written_t + emit_t < out_t;

                let next_tail_len = outer_s.scope(|s| -> strassen::Result<usize> {
                    let z_t =
                        Self::upload_latents_5d(s, &chunk_z_host, [b, c, chunk_f, h, w], dtype)?;
                    let chunk_px = self
                        .decode_denormalized_with_tiling(s, &z_t, causal, spatial_tile)
                        .map_err(ltx_err_to_strassen)?;
                    let eff_px = if frame_offset > 0 {
                        chunk_px.narrow(2, frame_offset, eff_t)?
                    } else {
                        chunk_px
                    };

                    // Blend leading `blend_num_frames` with `prev_tail_buf` on GPU without
                    // mutating `eff_px`, preserving unblended trailing frames for the next chunk.
                    let emit_view = if t_idx > 0 && blend_num_frames > 0 && prev_tail_len > 0 {
                        let prev_view = prev_tail_buf
                            .as_ref()
                            .expect("prev_tail_buf allocated when blend_num_frames > 0")
                            .narrow(2, 0, prev_tail_len)?;
                        let blended = blend_t(s, &prev_view, &eff_px, blend_num_frames)
                            .map_err(ltx_err_to_strassen)?;
                        blended.narrow(2, 0, emit_t)?
                    } else {
                        eff_px.narrow(2, 0, emit_t)?
                    };
                    emit_chunk(s, &emit_view, written_t)?;

                    if has_more_chunks && blend_num_frames > 0 {
                        let tail_len = eff_t.min(blend_num_frames);
                        if let Some(ref mut prev_buf) = prev_tail_buf {
                            Self::store_gpu_temporal_tail(s, &eff_px, prev_buf, tail_len)?;
                        }
                        Ok(tail_len)
                    } else {
                        Ok(0)
                    }
                })?;

                written_t += emit_t;
                prev_tail_len = next_tail_len;
                t_idx += tile_lat_stride_f;
            }
            Ok(())
        })?;

        if written_t != out_t {
            return Err(strassen::Error::Kernel(format!(
                "temporal tiled video VAE decode produced {written_t} frames, expected {out_t}"
            )));
        }
        Ok(out_shape)
    }

    /// Decode a denormalized host 5D latent `[B, C, F, H, W]` at one concrete
    /// `(temporal_chunk, spatial_tile)` configuration into host FP32 `[B, 3, T, H, W]`, running
    /// temporal blending on GPU and transferring only emitted frames in native BF16/F32 bytes.
    #[allow(clippy::too_many_arguments)]
    fn decode_denormalized_host_f32_once(
        &self,
        ctx: &StepCtx,
        latents_host: &[f32],
        shape: [usize; 5],
        dtype: DType,
        causal: Option<bool>,
        temporal_spec: Option<(usize, usize)>,
        spatial_tile: Ltx25VideoTileConfig,
    ) -> strassen::Result<([usize; 5], Vec<f32>)> {
        let [b, _c, f, h, w] = shape;
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_c = self.config.out_channels;
        let out_t = (f - 1) * t_ratio + 1;
        let px_hw = (h * s_ratio) * (w * s_ratio);
        let mut out_host = vec![0.0_f32; b * out_c * out_t * px_hw];
        let out_shape = self.decode_denormalized_chunks_streaming(
            ctx,
            latents_host,
            shape,
            dtype,
            causal,
            temporal_spec,
            spatial_tile,
            |s, emit_view, written_t| {
                Self::write_nchw_chunk_to_host_f32(s, emit_view, &mut out_host, out_t, written_t)
            },
        )?;
        Ok((out_shape, out_host))
    }

    /// Decode a denormalized host 5D latent `[B, C, F, H, W]` at one concrete
    /// `(temporal_chunk, spatial_tile)` configuration directly into interleaved host RGB8
    /// `[B, T, H, W, 3]`, converting `[-1, 1] -> [0, 255]` on GPU (`nchw_to_rgb8`) before D2H!
    #[allow(clippy::too_many_arguments)]
    fn decode_denormalized_host_rgb8_once(
        &self,
        ctx: &StepCtx,
        latents_host: &[f32],
        shape: [usize; 5],
        dtype: DType,
        causal: Option<bool>,
        temporal_spec: Option<(usize, usize)>,
        spatial_tile: Ltx25VideoTileConfig,
    ) -> strassen::Result<([usize; 5], Vec<u8>)> {
        let [b, _c, f, h, w] = shape;
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let out_c = self.config.out_channels;
        let out_t = (f - 1) * t_ratio + 1;
        let px_hw = (h * s_ratio) * (w * s_ratio);
        let mut rgb8_out = vec![0u8; b * out_t * px_hw * out_c];
        let out_shape = self.decode_denormalized_chunks_streaming(
            ctx,
            latents_host,
            shape,
            dtype,
            causal,
            temporal_spec,
            spatial_tile,
            |s, emit_view, written_t| {
                Self::write_nchw_chunk_to_host_rgb8(s, emit_view, &mut rgb8_out, out_t, written_t)
            },
        )?;
        Ok((out_shape, rgb8_out))
    }

    fn validate_host_latent_input(&self, latents_host: &[f32], shape: [usize; 5]) -> Result<()> {
        let [b, c, f, h, w] = shape;
        if c != self.config.latent_channels {
            return Err(Ltx25Error::Config(format!(
                "decoder input channels ({c}) != configured latent_channels ({})",
                self.config.latent_channels
            )));
        }
        if b == 0 || f == 0 || h == 0 || w == 0 {
            return Err(Ltx25Error::Grid(format!(
                "decoder latent grid [B={b}, F={f}, H={h}, W={w}] must be positive"
            )));
        }
        let expected_elems = b
            .checked_mul(c)
            .and_then(|v| v.checked_mul(f))
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| Ltx25Error::Grid("decoder latent shape overflow".into()))?;
        if latents_host.len() != expected_elems {
            return Err(Ltx25Error::Config(format!(
                "decoder host latent length {} != expected {expected_elems} for {:?}",
                latents_host.len(),
                shape
            )));
        }
        Ok(())
    }

    /// Proactive-VRAM + adaptive-OOM-safety-net 3D causal Video VAE decode returning host FP32
    /// `[B, 3, T, H, W]`: reclaims evictable DiT `StreamTail` weights as needed, picks the largest
    /// chunk/tile plan that fits live free VRAM BEFORE launching chunk 0, blends temporal seams on
    /// GPU, and transfers only emitted frames in BF16 bytes (2× smaller than FP32 D2H).
    pub fn decode_denormalized_host_f32_adaptive(
        &self,
        ctx: &StepCtx,
        latents_host: &[f32],
        shape: [usize; 5],
        dtype: DType,
        causal: Option<bool>,
    ) -> Result<([usize; 5], Vec<f32>)> {
        self.validate_host_latent_input(latents_host, shape)?;
        let [b, c, f, h, w] = shape;
        let s_ratio = self.config.spatial_compression_ratio();
        let sample_h = h * s_ratio;
        let sample_w = w * s_ratio;
        let initial_level = self.prepare_vram_and_select_level(ctx, f, h, w, dtype);
        let site_key = format!("ltx25_video_vae_decode:{}x{}x{}x{}x{}", b, c, f, h, w);

        Ok(ctx.engine().run_adaptive(
            site_key,
            initial_level,
            |lvl| lvl.step_down(f, sample_h, sample_w, s_ratio),
            |lvl| {
                let (temporal_spec, spatial_tile) = lvl.resolve(f, sample_h, sample_w, s_ratio);
                self.decode_denormalized_host_f32_once(
                    ctx,
                    latents_host,
                    shape,
                    dtype,
                    causal,
                    temporal_spec,
                    spatial_tile,
                )
            },
        )?)
    }

    /// Proactive-VRAM + adaptive-OOM-safety-net 3D causal Video VAE decode returning interleaved
    /// host RGB8 `[B, T, H, W, 3]` ready directly for MP4 muxing: reclaims evictable DiT weights,
    /// selects the largest fitting plan upfront, runs temporal blending + `[-1, 1] -> RGB8` on GPU,
    /// and transfers ONLY 1-byte U8 pixels over PCIe (4× less D2H traffic than FP32, zero CPU loop).
    pub fn decode_denormalized_host_rgb8_adaptive(
        &self,
        ctx: &StepCtx,
        latents_host: &[f32],
        shape: [usize; 5],
        dtype: DType,
        causal: Option<bool>,
    ) -> Result<([usize; 5], Vec<u8>)> {
        self.validate_host_latent_input(latents_host, shape)?;
        let [b, c, f, h, w] = shape;
        let s_ratio = self.config.spatial_compression_ratio();
        let sample_h = h * s_ratio;
        let sample_w = w * s_ratio;
        let initial_level = self.prepare_vram_and_select_level(ctx, f, h, w, dtype);
        let site_key = format!("ltx25_video_vae_decode_rgb8:{}x{}x{}x{}x{}", b, c, f, h, w);

        Ok(ctx.engine().run_adaptive(
            site_key,
            initial_level,
            |lvl| lvl.step_down(f, sample_h, sample_w, s_ratio),
            |lvl| {
                let (temporal_spec, spatial_tile) = lvl.resolve(f, sample_h, sample_w, s_ratio);
                self.decode_denormalized_host_rgb8_once(
                    ctx,
                    latents_host,
                    shape,
                    dtype,
                    causal,
                    temporal_spec,
                    spatial_tile,
                )
            },
        )?)
    }

    /// Decode already-denormalized latents `[B, 128, f, h, w]` -> `[B, 3, 8*(f - 1) + 1, 32*h, 32*w]`,
    /// automatically selecting spatial tiling when enabled and dims exceed tile minimums.
    pub fn decode_denormalized(
        &self,
        ctx: &StepCtx,
        latents: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        self.decode_denormalized_with_tiling(ctx, latents, causal, self.config.tiling)
    }

    /// Denormalize `z * latents_std + latents_mean` and decode to pixel space
    /// `[B, 3, 8*(f - 1) + 1, 32*h, 32*w]`.
    pub fn decode(
        &self,
        ctx: &StepCtx,
        normalized_latents: &Tensor,
        causal: Option<bool>,
    ) -> Result<Tensor> {
        let (mean, std) = self.latents_mean_std_f32(ctx)?;
        let s_ratio = self.config.spatial_compression_ratio();
        let t_ratio = self.config.temporal_compression_ratio();
        let (b, f, h, w) = (
            normalized_latents.dim(0)?,
            normalized_latents.dim(2)?,
            normalized_latents.dim(3)?,
            normalized_latents.dim(4)?,
        );
        if f == 0 || h == 0 || w == 0 {
            return Err(Ltx25Error::Grid(format!(
                "decoder latent grid [F={f}, H={h}, W={w}] must be positive"
            )));
        }
        let out_shape = [
            b,
            self.config.out_channels,
            (f - 1) * t_ratio + 1,
            h * s_ratio,
            w * s_ratio,
        ];
        Ok(ctx.scoped_out(out_shape, normalized_latents.dtype(), |s, out| {
            let denorm = denormalize_latents_5d(
                s,
                normalized_latents,
                &mean,
                &std,
                self.config.scaling_factor,
            )
            .map_err(ltx_err_to_strassen)?;
            let decoded = self
                .decode_denormalized(s, &denorm, causal)
                .map_err(ltx_err_to_strassen)?;
            copy_into(s, &decoded, out)
        })?)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::{QuantLane, SmArch};
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::tensor::DType;
    use strassen::weights::WeightLoader;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

    use super::*;

    fn tiny_vae_config() -> Ltx25VideoVaeConfig {
        // 2-stage tiny VAE: patch_size=2, spatial_compression=4 (2*2), temporal_compression=2 (1*2).
        // Encoder: 4 -> (Spatial 1,2,2) -> 8 -> (Temporal 2,1,1) -> 8 -> mid(8) -> conv_out(5)
        // Decoder: 4 -> conv_in(8) -> mid(8) -> up0(Temporal 2,1,1, fac=1 -> 8) -> up1(Spatial 1,2,2, fac=2 -> 4) -> conv_out(12) -> unpatch(2x2 -> 3)
        Ltx25VideoVaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            patch_size: 2,
            patch_size_t: 1,
            block_out_channels: vec![8, 8],
            layers_per_block: vec![1, 1, 1],
            spatio_temporal_scaling: vec![true, true],
            downsample_type: vec![
                Ltx25VideoScaleMode::Spatial,
                Ltx25VideoScaleMode::Temporal,
            ],
            decoder_block_out_channels: vec![8, 8],
            decoder_layers_per_block: vec![1, 1, 1],
            decoder_spatio_temporal_scaling: vec![true, true],
            upsample_type: vec![
                Ltx25VideoScaleMode::Temporal,
                Ltx25VideoScaleMode::Spatial,
            ],
            upsample_residual: vec![true, true],
            upsample_factor: vec![2, 1],
            encoder_causal: true,
            decoder_causal: false,
            encoder_spatial_padding_mode: SpatialPaddingMode::Zeros,
            decoder_spatial_padding_mode: SpatialPaddingMode::Reflect,
            rms_norm_eps: 1e-8,
            scaling_factor: 1.0,
            tiling: Ltx25VideoTileConfig {
                enabled: false,
                tile_sample_min_height: 16,
                tile_sample_min_width: 16,
                tile_sample_stride_height: 12,
                tile_sample_stride_width: 12,
            },
        }
    }

    #[test]
    fn ltx25_video_vae_keys_and_shapes_match_tensorfs_family_170_of_170() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs-tools/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
        let keys_arr = family_json["components"]["vae"]["keys"]
            .as_array()
            .expect("vae keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().unwrap();
            let name = pair[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            canonical.insert(name, shape);
        }

        let cfg = Ltx25VideoVaeConfig::ltx25();
        assert_eq!(cfg.spatial_compression_ratio(), 32);
        assert_eq!(cfg.temporal_compression_ratio(), 8);
        let manifest = cfg.manifest().expect("valid LTX-2.5 Video VAE manifest");
        assert_eq!(manifest.weights.len(), LTX25_VIDEO_VAE_TENSOR_COUNT);
        assert_eq!(canonical.len(), LTX25_VIDEO_VAE_TENSOR_COUNT);

        let rust_map: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|w| (w.key.clone(), w.shape.to_u64_vec()))
            .collect();
        assert_eq!(rust_map, canonical);

        // Verify 3 pinned groups: stats (2) + encoder (84) + decoder (84) = 170.
        assert_eq!(manifest.groups.len(), 3);
        assert_eq!(manifest.groups[0].name, "vae_stats");
        assert_eq!(manifest.groups[0].weights.len(), LTX25_VIDEO_VAE_STATS_TENSOR_COUNT);
        assert_eq!(manifest.groups[1].name, "vae_encoder");
        assert_eq!(
            manifest.groups[1].weights.len(),
            LTX25_VIDEO_VAE_ENCODER_TENSOR_COUNT
        );
        assert_eq!(manifest.groups[2].name, "vae_decoder");
        assert_eq!(
            manifest.groups[2].weights.len(),
            LTX25_VIDEO_VAE_DECODER_TENSOR_COUNT
        );
    }

    #[test]
    fn ltx25_video_vae_from_component_infers_170_tensor_config_without_json() {
        let expected = Ltx25VideoVaeConfig::ltx25().expected_tensors().unwrap();
        let tensors: Vec<TfsTensor> = expected
            .into_iter()
            .map(|exp| TfsTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: Dtype::BF16.byte_len(&exp.shape).unwrap(),
                }),
                shape: exp.shape,
            })
            .collect();
        let comp = Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.43.0", "AutoencoderKLLTX2Video"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_ltx25_video_vae_component(&comp));
        let inferred = Ltx25VideoVaeConfig::from_component(&comp).unwrap();
        assert_eq!(inferred, Ltx25VideoVaeConfig::ltx25());
    }

    #[test]
    fn patchify_unpatchify_4x4_bit_exact_roundtrip_and_diffusers_order() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let (b, c, f, h, w, p) = (1, 3, 3, 2, 2, 4);
        let numel = b * c * f * (h * p) * (w * p);
        let data: Vec<f32> = (0..numel).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let x = ctx.from_host_f32(&data, [b, c, f, h * p, w * p]).unwrap();

        let patched = patchify_3d(&ctx, &x, p, 1).unwrap();
        assert_eq!(patched.shape(), &[b, c * p * p, f, h, w]);

        // Verify exact Diffusers `(C, p_t, p_w, p_h)` channel layout at every coordinate.
        let p_vals = ctx.to_host_f32(&patched).unwrap();
        for ci in 0..c {
            for fi in 0..f {
                for hi in 0..h {
                    for wi in 0..w {
                        for dh in 0..p {
                            for dw in 0..p {
                                let src_idx = (((ci * f + fi) * (h * p) + (hi * p + dh)) * (w * p))
                                    + (wi * p + dw);
                                let p_ch = (ci * p + dw) * p + dh;
                                let dst_idx = (((p_ch * f + fi) * h + hi) * w) + wi;
                                assert_eq!(
                                    p_vals[dst_idx], data[src_idx],
                                    "diffusers patchify order mismatch at c={ci},f={fi},h={hi},w={wi},dh={dh},dw={dw}"
                                );
                            }
                        }
                    }
                }
            }
        }

        let restored = unpatchify_3d(&ctx, &patched, p, 1).unwrap();
        assert_eq!(restored.shape(), x.shape());
        let r_vals = ctx.to_host_f32(&restored).unwrap();
        assert_eq!(r_vals, data);
    }

    #[test]
    fn space_to_depth_and_depth_to_space_3d_bit_exact_roundtrip_all_modes() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        for mode in [
            Ltx25VideoScaleMode::Spatial,
            Ltx25VideoScaleMode::Temporal,
            Ltx25VideoScaleMode::Spatiotemporal,
        ] {
            let stride = mode.stride();
            let (b, c, to, ho, wo) = (1, 4, 2, 2, 3);
            let (t, h, w) = (to * stride.0, ho * stride.1, wo * stride.2);
            let numel = b * c * t * h * w;
            let data: Vec<f32> = (0..numel).map(|i| (i as f32) * 0.5 - 3.0).collect();
            let x = ctx.from_host_f32(&data, [b, c, t, h, w]).unwrap();

            let s2d = space_to_depth_3d(&ctx, &x, stride).unwrap();
            assert_eq!(s2d.shape(), &[b, c * mode.stride_product(), to, ho, wo]);

            // Verify exact Diffusers `(C, st, sh, sw)` ordering.
            let s2d_vals = ctx.to_host_f32(&s2d).unwrap();
            for ci in 0..c {
                for ti in 0..to {
                    for dt in 0..stride.0 {
                        for hi in 0..ho {
                            for dh in 0..stride.1 {
                                for wi in 0..wo {
                                    for dw in 0..stride.2 {
                                        let src_idx = (((ci * t + (ti * stride.0 + dt)) * h
                                            + (hi * stride.1 + dh))
                                            * w)
                                            + (wi * stride.2 + dw);
                                        let ch = ((ci * stride.0 + dt) * stride.1 + dh) * stride.2
                                            + dw;
                                        let dst_idx = (((ch * to + ti) * ho + hi) * wo) + wi;
                                        assert_eq!(s2d_vals[dst_idx], data[src_idx]);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let restored = depth_to_space_3d(&ctx, &s2d, stride).unwrap();
            assert_eq!(restored.shape(), x.shape());
            assert_eq!(ctx.to_host_f32(&restored).unwrap(), data);
        }
    }

    #[test]
    fn normalize_and_denormalize_latents_5d_roundtrip() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let mean = [0.25_f32, -0.5, 1.0, -0.125];
        let std = [1.5_f32, 0.75, 2.0, 1.25];
        let z_vals: Vec<f32> = (0..(4 * 2 * 2 * 2))
            .map(|i| (i as f32) * 0.1 - 1.5)
            .collect();
        let z = ctx.from_host_f32(&z_vals, [1, 4, 2, 2, 2]).unwrap();

        let norm = normalize_latents_5d(&ctx, &z, &mean, &std, 1.0).unwrap();
        let denorm = denormalize_latents_5d(&ctx, &norm, &mean, &std, 1.0).unwrap();
        let got = ctx.to_host_f32(&denorm).unwrap();
        for (a, b) in got.iter().zip(z_vals.iter()) {
            assert!((a - b).abs() < 1e-5, "roundtrip mismatch: got {a}, expected {b}");
        }
    }

    #[test]
    fn tiny_video_vae_encode_and_decode_untiled_tiled_and_scratch_reclamation() {
        let engine = Engine::cpu(SmArch::Sm89);
        let cfg = tiny_vae_config();
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let mut vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

        // 1) Untiled encode: [1, 3, 2*2+1=5, 16, 16] -> latent [1, 4, 3, 4, 4] (moments [1, 8, 3, 4, 4]).
        let px_data: Vec<f32> = (0..(3 * 5 * 16 * 16))
            .map(|i| ((i % 29) as f32) / 14.5 - 1.0)
            .collect();
        let pixels = ctx.from_host_f32_as_bf16(&px_data, [1, 3, 5, 16, 16]).unwrap();
        assert_eq!(pixels.dtype(), DType::Bf16);

        let pre_enc_cursor = ctx.scratch().cursor();
        let moments = vae.encode_moments_untiled(&ctx, &pixels, None).unwrap();
        assert_eq!(moments.shape(), &[1, 8, 3, 4, 4]);
        let post_enc_cursor = ctx.scratch().cursor();
        // Only the final moments tensor (256B-aligned) should remain allocated in parent scratch.
        let expected_moments_alloc = moments.byte_len().div_ceil(256) * 256;
        assert_eq!(post_enc_cursor - pre_enc_cursor, expected_moments_alloc);

        // Verify broadcast scalar logvar channels [4..8] are identical.
        let m_vals = ctx.to_host_f32(&moments).unwrap();
        assert!(m_vals.iter().all(|v| v.is_finite()));
        let plane = 3 * 4 * 4;
        for c_extra in 5..8 {
            assert_eq!(
                &m_vals[4 * plane..5 * plane],
                &m_vals[c_extra * plane..(c_extra + 1) * plane]
            );
        }

        let z_unnorm = vae.encode_unnormalized(&ctx, &pixels, None).unwrap();
        assert_eq!(z_unnorm.shape(), &[1, 4, 3, 4, 4]);
        let z_norm = vae.encode(&ctx, &pixels, None).unwrap();
        assert_eq!(z_norm.shape(), &[1, 4, 3, 4, 4]);

        // 2) Untiled decode: [1, 4, 3, 4, 4] -> [1, 3, 5, 16, 16].
        let pre_dec_cursor = ctx.scratch().cursor();
        let decoded_untiled = vae.decode_denormalized_untiled(&ctx, &z_unnorm, None).unwrap();
        assert_eq!(decoded_untiled.shape(), &[1, 3, 5, 16, 16]);
        let post_dec_cursor = ctx.scratch().cursor();
        let expected_dec_alloc = decoded_untiled.byte_len().div_ceil(256) * 256;
        assert_eq!(
            post_dec_cursor - pre_dec_cursor,
            expected_dec_alloc,
            "decode_denormalized_untiled must reclaim all intermediate resnet/upsampler scratch"
        );
        assert!(ctx.to_host_f32(&decoded_untiled).unwrap().iter().all(|v| v.is_finite()));

        // Full `decode` (denormalize + decode) also produces exact shape & finite values.
        let decoded_full = vae.decode(&ctx, &z_norm, None).unwrap();
        assert_eq!(decoded_full.shape(), &[1, 3, 5, 16, 16]);
        assert!(ctx.to_host_f32(&decoded_full).unwrap().iter().all(|v| v.is_finite()));

        // 3) Spatial tiled encode & tiled decode on 24x24 pixels (latent 6x6) with 16x16 tiles, stride 12 (overlap 4).
        vae.enable_tiling(Ltx25VideoTileConfig {
            enabled: true,
            tile_sample_min_height: 16,
            tile_sample_min_width: 16,
            tile_sample_stride_height: 12,
            tile_sample_stride_width: 12,
        })
        .unwrap();

        let big_px_data: Vec<f32> = (0..(3 * 3 * 24 * 24))
            .map(|i| ((i % 31) as f32) / 15.5 - 1.0)
            .collect();
        let big_px = ctx
            .from_host_f32_as_bf16(&big_px_data, [1, 3, 3, 24, 24])
            .unwrap();
        let tiled_z = vae.encode_unnormalized(&ctx, &big_px, None).unwrap();
        assert_eq!(tiled_z.shape(), &[1, 4, 2, 6, 6]);
        assert!(ctx.to_host_f32(&tiled_z).unwrap().iter().all(|v| v.is_finite()));

        let pre_tile_dec = ctx.scratch().cursor();
        let tiled_dec = vae.decode_denormalized(&ctx, &tiled_z, None).unwrap();
        assert_eq!(tiled_dec.shape(), &[1, 3, 3, 24, 24]);
        let post_tile_dec = ctx.scratch().cursor();
        assert_eq!(
            post_tile_dec - pre_tile_dec,
            tiled_dec.byte_len().div_ceil(256) * 256,
            "tiled decode must reclaim all tile & strip scratch on return"
        );
        assert!(ctx.to_host_f32(&tiled_dec).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn resnet_chain_reclaims_scratch_constantly_across_depth() {
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
        let resnets: Vec<Ltx25VideoResnetBlock3d> = (0..6)
            .map(|i| {
                Ltx25VideoResnetBlock3d::load(
                    &loader.pp(format!("r.{i}")),
                    8,
                    1e-8,
                    SpatialPaddingMode::Reflect,
                )
                .unwrap()
            })
            .collect();

        let run_with_depth = |depth: usize| -> (usize, usize) {
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
            let x = ctx
                .from_host_f32_as_bf16(&vec![0.25_f32; 8 * 2 * 4 * 4], [1, 8, 2, 4, 4])
                .unwrap();
            ctx.scratch().reset_high_water();
            let start = ctx.scratch().cursor();
            let y = run_resnet_chain_constant_scratch(&ctx, &resnets[..depth], &x, false).unwrap();
            let end = ctx.scratch().cursor();
            let hwm = ctx.scratch().high_water_bytes();
            assert_eq!(end - start, y.byte_len().div_ceil(256) * 256);
            (end - start, hwm)
        };

        let (kept_1, hwm_1) = run_with_depth(1);
        let (kept_6, hwm_6) = run_with_depth(6);
        assert_eq!(kept_1, kept_6);
        assert_eq!(
            hwm_1, hwm_6,
            "running 6 sequential resnets must have identical peak scratch high-water mark as 1 resnet"
        );
    }

    #[test]
    fn blend_v_and_blend_h_match_diffusers_linear_ramp_exact() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        // Constant tiles: a = 10.0, b = 20.0 -> blend_extent=4 produces rows [10, 12.5, 15, 17.5, 20, 20].
        let a = ctx.from_host_f32(&[10.0_f32; 6 * 6], [1, 1, 1, 6, 6]).unwrap();
        let b = ctx.from_host_f32(&[20.0_f32; 6 * 6], [1, 1, 1, 6, 6]).unwrap();

        let bv = blend_v(&ctx, &a, &b, 4).unwrap();
        let bv_vals = ctx.to_host_f32(&bv).unwrap();
        let expected = [10.0_f32, 12.5, 15.0, 17.5, 20.0, 20.0];
        for (y, &exp) in expected.iter().enumerate() {
            for x in 0..6 {
                assert!(
                    (bv_vals[y * 6 + x] - exp).abs() < 1e-5,
                    "blend_v mismatch at ({y},{x}): got {}, expected {exp}",
                    bv_vals[y * 6 + x]
                );
            }
        }

        let bh = blend_h(&ctx, &a, &b, 4).unwrap();
        let bh_vals = ctx.to_host_f32(&bh).unwrap();
        for y in 0..6 {
            for (x, &exp) in expected.iter().enumerate() {
                assert!(
                    (bh_vals[y * 6 + x] - exp).abs() < 1e-5,
                    "blend_h mismatch at ({y},{x}): got {}, expected {exp}",
                    bh_vals[y * 6 + x]
                );
            }
        }
        // Verify neither input tile was mutated in-place by blend_v or blend_h.
        assert!(ctx.to_host_f32(&a).unwrap().iter().all(|&v| v == 10.0));
        assert!(ctx.to_host_f32(&b).unwrap().iter().all(|&v| v == 20.0));
    }

    #[test]
    fn per_channel_rms_norm_3d_matches_exact_scalar_formula() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let (b, c, t, h, w) = (1, 4, 2, 2, 2);
        let vals: Vec<f32> = (0..(b * c * t * h * w))
            .map(|i| (i as f32) * 0.2 - 3.0)
            .collect();
        let x = ctx.from_host_f32(&vals, [b, c, t, h, w]).unwrap();
        let eps = 1e-8_f32;
        let out = per_channel_rms_norm_3d(&ctx, &x, eps, true).unwrap();
        let got = ctx.to_host_f32(&out).unwrap();

        let thw = t * h * w;
        for pos in 0..thw {
            let mut mean_sq = 0.0_f32;
            for ci in 0..c {
                let v = vals[ci * thw + pos];
                mean_sq += v * v;
            }
            let rms = (mean_sq / (c as f32) + eps).sqrt();
            for ci in 0..c {
                let n = vals[ci * thw + pos] / rms;
                let expected = n / (1.0 + (-n).exp());
                assert!(
                    (got[ci * thw + pos] - expected).abs() < 1e-5,
                    "per_channel_rms_norm_3d mismatch at c={ci}, pos={pos}: got {}, expected {expected}",
                    got[ci * thw + pos]
                );
            }
        }
    }

    #[test]
    fn from_component_matches_real_ltx25_bf16_inspect_json_vae_config() {
        let inspect: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/vectors/ltx-2.5-headers/lightricks-ltx-2.5-0.1.0-bf16.inspect.json"
        ))
        .expect("valid lightricks-ltx-2.5-0.1.0-bf16.inspect.json");
        let vae_entry = inspect["components"]
            .as_array()
            .expect("components array")
            .iter()
            .find(|c| c["name"].as_str() == Some("vae"))
            .expect("vae component in inspect.json");
        let config_map: Config = serde_json::from_value(vae_entry["config"].clone())
            .expect("valid vae Config map");
        let comp = Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.40.0.dev0", "AutoencoderKLLTX2Video"),
            config: config_map,
            tensors: Vec::new(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let parsed = Ltx25VideoVaeConfig::from_component(&comp).unwrap();
        assert_eq!(parsed, Ltx25VideoVaeConfig::ltx25());
        assert_eq!(parsed.upsample_residual, vec![false, false, false, false]);
        assert_eq!(parsed.decoder_spatial_padding_mode, SpatialPaddingMode::Zeros);
    }

    #[test]
    fn from_component_rejects_unsupported_vae_modes_loudly() {
        for bad_cfg in [
            serde_json::json!({ "timestep_conditioning": true }),
            serde_json::json!({ "decoder_inject_noise": [false, true, false, false, false] }),
            serde_json::json!({ "decoder_inject_noise": true }),
        ] {
            let config_map: Config = serde_json::from_value(bad_cfg).unwrap();
            let comp = Component {
                name: "vae".into(),
                class: ClassRef::new("diffusers", "0.43.0", "AutoencoderKLLTX2Video"),
                config: config_map,
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                config_file: None,
            };
            assert!(
                Ltx25VideoVaeConfig::from_component(&comp).is_err(),
                "expected unsupported VAE JSON config to fail loudly"
            );
        }
    }

    #[test]
    fn tiled_encode_and_decode_reject_zero_temporal_dim_without_underflow() {
        let engine = Engine::cpu(SmArch::Sm89);
        let mut cfg = tiny_vae_config();
        cfg.upsample_residual = vec![false, false];
        cfg.decoder_spatial_padding_mode = SpatialPaddingMode::Zeros;
        cfg.tiling.enabled = true;
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);
        let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

        let empty_px = ctx.alloc([1, 3, 0, 24, 24], DType::Bf16).unwrap();
        assert!(vae.encode_moments_tiled(&ctx, &empty_px, None).is_err());

        let empty_lat = ctx.alloc([1, 4, 0, 6, 6], DType::Bf16).unwrap();
        assert!(vae.decode_denormalized_tiled(&ctx, &empty_lat, None).is_err());

        // Also verify canonical `upsample_residual=false` + `Zeros` forward pass produces finite output.
        let z = ctx
            .from_host_f32_as_bf16(&[0.1_f32; 4 * 2 * 6 * 6], [1, 4, 2, 6, 6])
            .unwrap();
        let dec = vae.decode_denormalized_tiled(&ctx, &z, None).unwrap();
        assert_eq!(dec.shape(), &[1, 3, 3, 24, 24]);
        assert!(ctx.to_host_f32(&dec).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn select_tiling_for_free_vram_enables_and_tightens_under_consumer_vram_pressure() {
        // Canonical LTX-2.5 geometry (`s_ratio = 32`, `t_ratio = 8`) dry-run loaded via manifest.
        let mut cfg = Ltx25VideoVaeConfig::ltx25();
        cfg.tiling.enabled = false;
        let loader = WeightLoader::manifest();
        let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();

        // 720p 5s video (`1280x704`, 121 frames -> latent `[1, 128, 16, 22, 40]`).
        let (f, h, w) = (16, 22, 40);
        let untiled_need = vae.estimate_untiled_decode_vram_bytes(f, h, w, DType::Bf16) as u64;
        assert!(untiled_need > 8 * 1024 * 1024 * 1024);

        // 1. CPU (`None`) and abundant VRAM (`80 GiB` H100) preserve configured `tiling.enabled = false`.
        assert!(!vae.select_tiling_for_free_vram(f, h, w, DType::Bf16, None).enabled);
        assert!(
            !vae.select_tiling_for_free_vram(
                f,
                h,
                w,
                DType::Bf16,
                Some(80 * 1024 * 1024 * 1024)
            )
            .enabled
        );

        // 2. Below untiled need (e.g. `8 GiB` free) enables 512px tiling.
        let tc_mid = vae.select_tiling_for_free_vram(f, h, w, DType::Bf16, Some(8 * 1024 * 1024 * 1024));
        assert!(tc_mid.enabled);
        assert_eq!(tc_mid.tile_sample_min_height, 512);
        assert_eq!(tc_mid.tile_sample_min_width, 512);

        // 3. Very tight VRAM (`2 GiB` free) tightens all the way to `256x256` (stride `192`).
        let tc_tight = vae.select_tiling_for_free_vram(f, h, w, DType::Bf16, Some(2 * 1024 * 1024 * 1024));
        assert!(tc_tight.enabled);
        assert_eq!(tc_tight.tile_sample_min_height, 256);
        assert_eq!(tc_tight.tile_sample_stride_height, 192);
        tc_tight.validate(vae.config.spatial_compression_ratio()).unwrap();

        // 4. `decode_denormalized_with_tiling` overrides `config.tiling.enabled = false` cleanly on CPU.
        let engine = Engine::cpu(SmArch::Sm89);
        let mut tiny_cfg = tiny_vae_config();
        tiny_cfg.upsample_residual = vec![false, false];
        tiny_cfg.decoder_spatial_padding_mode = SpatialPaddingMode::Zeros;
        tiny_cfg.tiling.enabled = false;
        let tiny_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
        let tiny_vae = AutoencoderKLLTX2Video::load(tiny_cfg, &tiny_loader).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let z = ctx
            .from_host_f32_as_bf16(&[0.05_f32; 4 * 2 * 6 * 6], [1, 4, 2, 6, 6])
            .unwrap();
        let mut forced_tc = tiny_vae.config().tiling;
        forced_tc.enabled = true;
        let dec_forced = tiny_vae
            .decode_denormalized_with_tiling(&ctx, &z, None, forced_tc)
            .unwrap();
        let dec_tiled = tiny_vae.decode_denormalized_tiled(&ctx, &z, None).unwrap();
        assert_eq!(
            ctx.to_host_f32(&dec_forced).unwrap(),
            ctx.to_host_f32(&dec_tiled).unwrap()
        );
    }

    #[test]
    fn select_tiling_for_free_vram_disables_default_tiling_when_untiled_fits() {
        // Canonical `Ltx25VideoVaeConfig::ltx25()` ships with `tiling.enabled = true`.
        let cfg = Ltx25VideoVaeConfig::ltx25();
        assert!(cfg.tiling.enabled);
        let loader = WeightLoader::manifest();
        let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();

        let (f, h, w) = (16, 22, 40);
        // CPU (`None`) preserves configured `tiling.enabled = true`.
        assert!(vae.select_tiling_for_free_vram(f, h, w, DType::Bf16, None).enabled);
        // Abundant VRAM (`80 GiB` H100) MUST disable tiling so decode runs untiled.
        assert!(
            !vae.select_tiling_for_free_vram(
                f,
                h,
                w,
                DType::Bf16,
                Some(80 * 1024 * 1024 * 1024)
            )
            .enabled
        );
        // Tight VRAM still keeps tiling enabled and tightens tile dimensions.
        let tc_tight = vae.select_tiling_for_free_vram(
            f,
            h,
            w,
            DType::Bf16,
            Some(2 * 1024 * 1024 * 1024),
        );
        assert!(tc_tight.enabled);
        assert_eq!(tc_tight.tile_sample_min_height, 256);
    }

    #[test]
    fn adaptive_decode_level_steps_down_monotonically_and_temporal_chunking_matches_shape() {
        // 121-frame 768x512 video (f=16, sample_h=512, sample_w=768, s_ratio=32) steps down cleanly:
        // (Full, Full) -> (half_t, Full) -> (half_t, 512) -> (1, 512) -> (1, 256) -> None.
        let mut chain = vec![Ltx25DecodeLevel::initial_for_shape(16, 512, 768, 32)];
        while let Some(next) = chain.last().unwrap().step_down(16, 512, 768, 32) {
            assert!(next < *chain.last().unwrap());
            chain.push(next);
        }
        assert_eq!(
            chain,
            vec![
                Ltx25DecodeLevel::Full,
                Ltx25DecodeLevel::HalfTemporalFullSpatial,
                Ltx25DecodeLevel::HalfTemporalSpatial512,
                Ltx25DecodeLevel::Temporal1Spatial512,
                Ltx25DecodeLevel::Temporal1Spatial256,
            ]
        );

        // Verify temporal-chunked decode produces exact expected frame count and finite pixels on CPU.
        let engine = Engine::cpu(SmArch::Sm89);
        let mut cfg = tiny_vae_config();
        cfg.upsample_residual = vec![false, false];
        cfg.decoder_spatial_padding_mode = SpatialPaddingMode::Zeros;
        cfg.tiling.enabled = false;
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73);
        let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

        let shape = [1, 4, 5, 2, 2];
        let z_host: Vec<f32> = (0..(4 * 5 * 2 * 2))
            .map(|i| ((i % 13) as f32) * 0.05 - 0.3)
            .collect();
        let untiled_spatial = Ltx25VideoTileConfig {
            enabled: false,
            ..Ltx25VideoTileConfig::default()
        };

        // Default non-causal LTX-2.5 config (`decoder_causal = false`) produces exact expected
        // frame count and finite pixels for both untiled and temporal-chunked decode.
        let (noncausal_full_shape, noncausal_full_px) = vae
            .decode_denormalized_host_f32_adaptive(&ctx, &z_host, shape, DType::F32, None)
            .unwrap();
        assert_eq!(noncausal_full_shape, [1, 3, 9, 8, 8]);
        assert!(noncausal_full_px.iter().all(|v| v.is_finite()));
        let (noncausal_chunk_shape, noncausal_chunk_px) = vae
            .decode_denormalized_host_f32_once(
                &ctx,
                &z_host,
                shape,
                DType::F32,
                None,
                Some((2, 1)),
                untiled_spatial,
            )
            .unwrap();
        assert_eq!(noncausal_chunk_shape, noncausal_full_shape);
        assert_eq!(noncausal_chunk_px.len(), noncausal_full_px.len());
        assert!(noncausal_chunk_px.iter().all(|v| v.is_finite()));

        // Causal frame alignment check (`causal = Some(true)` because `tiny_vae_config()` sets
        // `decoder_causal = false` to mirror LTX-2.5's symmetric non-causal decoder):
        // 1. Frames 0..3 from chunk 0 (stride=1, t_ratio=2 -> tile_sample_stride_f + 1 = 3)
        //    must match untiled decode within tight tolerance (exact causal context).
        let (full_shape, full_px) = vae
            .decode_denormalized_host_f32_adaptive(&ctx, &z_host, shape, DType::F32, Some(true))
            .unwrap();
        assert_eq!(full_shape, [1, 3, 9, 8, 8]);
        assert!(full_px.iter().all(|v| v.is_finite()));

        let (chunk_shape, chunk_px) = vae
            .decode_denormalized_host_f32_once(
                &ctx,
                &z_host,
                shape,
                DType::F32,
                Some(true),
                Some((2, 1)),
                untiled_spatial,
            )
            .unwrap();
        assert_eq!(chunk_shape, full_shape);
        assert_eq!(chunk_px.len(), full_px.len());
        assert!(chunk_px.iter().all(|v| v.is_finite()));

        let out_c = full_shape[1];
        let out_t = full_shape[2];
        let px_hw = full_shape[3] * full_shape[4];
        let frame_max_diff = |a: &[f32], b: &[f32], t: usize| -> f32 {
            let mut max_d = 0.0_f32;
            for ci in 0..out_c {
                let off = (ci * out_t + t) * px_hw;
                for p in 0..px_hw {
                    max_d = max_d.max((a[off + p] - b[off + p]).abs());
                }
            }
            max_d
        };
        for t in 0..3 {
            let diff = frame_max_diff(&full_px, &chunk_px, t);
            assert!(
                diff < 1e-4,
                "leading causal frame {t} diverged between untiled and chunked decode: {diff}"
            );
        }

        // 2. Causal impulse test on latent frame `f - 1` (= 4): adding a spike ONLY at the final
        //    latent frame must leave pixel frames `0..7` untouched and shift pixel frames `7` and `8`
        //    in BOTH untiled and temporal-chunked decode (catches any 1-frame shift or dropped tail).
        let mut z_spike = z_host.clone();
        for ci in 0..4 {
            let base = (ci * 5 + 4) * 4;
            for p in 0..4 {
                z_spike[base + p] += 4.0;
            }
        }
        let (_, full_spike_px) = vae
            .decode_denormalized_host_f32_adaptive(&ctx, &z_spike, shape, DType::F32, Some(true))
            .unwrap();
        let (_, chunk_spike_px) = vae
            .decode_denormalized_host_f32_once(
                &ctx,
                &z_spike,
                shape,
                DType::F32,
                Some(true),
                Some((2, 1)),
                untiled_spatial,
            )
            .unwrap();
        for t in 0..7 {
            let full_delta = frame_max_diff(&full_spike_px, &full_px, t);
            let chunk_delta = frame_max_diff(&chunk_spike_px, &chunk_px, t);
            assert!(
                full_delta < 1e-4 && chunk_delta < 1e-4,
                "causal frame {t} leaked future latent 4: full={full_delta}, chunk={chunk_delta}"
            );
        }
        for t in 7..9 {
            let full_delta = frame_max_diff(&full_spike_px, &full_px, t);
            let chunk_delta = frame_max_diff(&chunk_spike_px, &chunk_px, t);
            assert!(
                full_delta > 1e-3 && chunk_delta > 1e-3,
                "final latent 4 impulse missing at aligned frame {t}: full={full_delta}, chunk={chunk_delta}"
            );
        }
    }

    #[test]
    fn proactive_decode_level_selection_fits_10s_720p_with_zero_oom_retries_across_vram_tiers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = Ltx25VideoVaeConfig::ltx25();
        let loader = WeightLoader::manifest();
        let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();

        // 10s 720p (`1280x704`, 241 frames -> latent `[1, 128, 31, 22, 40]`).
        let (f, h, w) = (31, 22, 40);
        let (sample_h, sample_w, s_ratio) = (h * 32, w * 32, 32);

        // Verify strict monotonic `step_down` chain including `QuarterTemporalFullSpatial` for `f = 31`.
        let mut chain = vec![Ltx25DecodeLevel::initial_for_shape(f, sample_h, sample_w, s_ratio)];
        while let Some(next) = chain.last().unwrap().step_down(f, sample_h, sample_w, s_ratio) {
            assert!(next < *chain.last().unwrap());
            chain.push(next);
        }
        assert_eq!(
            chain,
            vec![
                Ltx25DecodeLevel::Full,
                Ltx25DecodeLevel::HalfTemporalFullSpatial,
                Ltx25DecodeLevel::QuarterTemporalFullSpatial,
                Ltx25DecodeLevel::HalfTemporalSpatial512,
                Ltx25DecodeLevel::Temporal1Spatial512,
                Ltx25DecodeLevel::Temporal1Spatial256,
            ]
        );

        // 32 GB GPU with DiT weights reclaimed (~25 GiB free): selects `Full` untiled on try 0!
        let lvl_32g = vae.select_decode_level_for_free_vram(f, h, w, DType::Bf16, Some(25 * GIB));
        assert_eq!(lvl_32g, Ltx25DecodeLevel::Full);
        assert!(vae.estimate_decode_level_vram_bytes(f, h, w, DType::Bf16, lvl_32g) as u64 <= 25 * GIB);

        // 32 GB GPU with ~14 GiB free (half DiT pinned): selects `HalfTemporalFullSpatial` (2 chunks, zero spatial tiling)!
        let lvl_14g = vae.select_decode_level_for_free_vram(f, h, w, DType::Bf16, Some(14 * GIB));
        assert_eq!(lvl_14g, Ltx25DecodeLevel::HalfTemporalFullSpatial);
        assert!(vae.estimate_decode_level_vram_bytes(f, h, w, DType::Bf16, lvl_14g) as u64 <= 14 * GIB);

        // 6 GiB VRAM cap (~5.5 GiB free): selects `QuarterTemporalFullSpatial` (~4.8 GiB, zero spatial tiling)!
        let lvl_6g = vae.select_decode_level_for_free_vram(f, h, w, DType::Bf16, Some(5500 * 1024 * 1024));
        assert_eq!(lvl_6g, Ltx25DecodeLevel::QuarterTemporalFullSpatial);
        assert!(
            vae.estimate_decode_level_vram_bytes(f, h, w, DType::Bf16, lvl_6g) as u64
                <= 5500 * 1024 * 1024
        );

        // Tight 2 GiB free: proactively drops straight to `Temporal1Spatial512` (zero wasted OOM attempts).
        let lvl_2g = vae.select_decode_level_for_free_vram(f, h, w, DType::Bf16, Some(2 * GIB));
        assert_eq!(lvl_2g, Ltx25DecodeLevel::Temporal1Spatial512);
        assert!(vae.estimate_decode_level_vram_bytes(f, h, w, DType::Bf16, lvl_2g) as u64 <= 2 * GIB);
    }

    #[test]
    fn vectorized_blend_v_blend_h_and_blend_t_match_exact_scalar_ramp_bf16_and_f32() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let (b, c, t, h, w) = (1, 3, 6, 8, 10);
        let a_vals: Vec<f32> = (0..(b * c * t * h * w))
            .map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.1)
            .collect();
        let b_vals: Vec<f32> = (0..(b * c * t * h * w))
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.1)
            .collect();

        for (label, use_bf16, tol) in [("f32", false, 1e-5f32), ("bf16", true, 2e-2f32)] {
            let (a, b_t) = if use_bf16 {
                (
                    ctx.from_host_f32_as_bf16(&a_vals, [b, c, t, h, w]).unwrap(),
                    ctx.from_host_f32_as_bf16(&b_vals, [b, c, t, h, w]).unwrap(),
                )
            } else {
                (
                    ctx.from_host_f32(&a_vals, [b, c, t, h, w]).unwrap(),
                    ctx.from_host_f32(&b_vals, [b, c, t, h, w]).unwrap(),
                )
            };
            let a_ref = ctx.to_host_f32(&a).unwrap();
            let b_ref = ctx.to_host_f32(&b_t).unwrap();

            // 1. Vertical blend (axis 3, extent 5).
            let ext_v = 5usize;
            let got_v = ctx.to_host_f32(&blend_v(&ctx, &a, &b_t, ext_v).unwrap()).unwrap();
            for ci in 0..c {
                for ti in 0..t {
                    for y in 0..h {
                        for x in 0..w {
                            let idx = (((ci * t + ti) * h + y) * w) + x;
                            let exp = if y < ext_v {
                                let wb = (y as f32) / (ext_v as f32);
                                let a_idx = (((ci * t + ti) * h + (h - ext_v + y)) * w) + x;
                                a_ref[a_idx] * (1.0 - wb) + b_ref[idx] * wb
                            } else {
                                b_ref[idx]
                            };
                            assert!(
                                (got_v[idx] - exp).abs() <= tol,
                                "blend_v ({label}) mismatch at ({ci},{ti},{y},{x}): got={}, exp={exp}",
                                got_v[idx]
                            );
                        }
                    }
                }
            }

            // 2. Horizontal blend (axis 4, extent 6).
            let ext_h = 6usize;
            let got_h = ctx.to_host_f32(&blend_h(&ctx, &a, &b_t, ext_h).unwrap()).unwrap();
            for ci in 0..c {
                for ti in 0..t {
                    for y in 0..h {
                        for x in 0..w {
                            let idx = (((ci * t + ti) * h + y) * w) + x;
                            let exp = if x < ext_h {
                                let wb = (x as f32) / (ext_h as f32);
                                let a_idx = (((ci * t + ti) * h + y) * w) + (w - ext_h + x);
                                a_ref[a_idx] * (1.0 - wb) + b_ref[idx] * wb
                            } else {
                                b_ref[idx]
                            };
                            assert!(
                                (got_h[idx] - exp).abs() <= tol,
                                "blend_h ({label}) mismatch at ({ci},{ti},{y},{x}): got={}, exp={exp}",
                                got_h[idx]
                            );
                        }
                    }
                }
            }

            // 3. Temporal blend (axis 2, extent 4).
            let ext_t = 4usize;
            let got_t = ctx.to_host_f32(&blend_t(&ctx, &a, &b_t, ext_t).unwrap()).unwrap();
            for ci in 0..c {
                for ti in 0..t {
                    for y in 0..h {
                        for x in 0..w {
                            let idx = (((ci * t + ti) * h + y) * w) + x;
                            let exp = if ti < ext_t {
                                let wb = (ti as f32) / (ext_t as f32);
                                let a_idx = (((ci * t + (t - ext_t + ti)) * h + y) * w) + x;
                                a_ref[a_idx] * (1.0 - wb) + b_ref[idx] * wb
                            } else {
                                b_ref[idx]
                            };
                            assert!(
                                (got_t[idx] - exp).abs() <= tol,
                                "blend_t ({label}) mismatch at ({ci},{ti},{y},{x}): got={}, exp={exp}",
                                got_t[idx]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ndhwc_decoder_layout_invariance_matches_ncdhw_reference_exact() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

        // 1. Primitive bit-exact invariance: `depth_to_space_3d_ndhwc`, `unpatchify_3d_ndhwc`,
        //    and `per_channel_rms_norm_3d` in NDHWC vs NCDHW.
        for mode in [
            Ltx25VideoScaleMode::Spatial,
            Ltx25VideoScaleMode::Temporal,
            Ltx25VideoScaleMode::Spatiotemporal,
        ] {
            let stride = mode.stride();
            let (b, c, to, ho, wo) = (1, 3, 2, 2, 3);
            let c_in = c * mode.stride_product();
            let data: Vec<f32> = (0..(b * c_in * to * ho * wo))
                .map(|i| (i as f32) * 0.25 - 4.0)
                .collect();
            let x_ncdhw = ctx.from_host_f32(&data, [b, c_in, to, ho, wo]).unwrap();
            let x_ndhwc = to_layout(&ctx, &x_ncdhw, Layout::Nhwc).unwrap();
            let y_ncdhw = depth_to_space_3d(&ctx, &x_ncdhw, stride).unwrap();
            let y_ndhwc_back =
                to_layout(&ctx, &depth_to_space_3d_ndhwc(&ctx, &x_ndhwc, stride).unwrap(), Layout::Nchw)
                    .unwrap();
            assert_eq!(
                ctx.to_host_f32(&y_ncdhw).unwrap(),
                ctx.to_host_f32(&y_ndhwc_back).unwrap(),
                "depth_to_space_3d_ndhwc mismatch for {mode:?}"
            );
        }

        let up_data: Vec<f32> = (0..(3 * 16 * 2 * 2 * 3))
            .map(|i| (i as f32) * 0.125 - 5.0)
            .collect();
        let up_ncdhw = ctx.from_host_f32(&up_data, [1, 48, 2, 2, 3]).unwrap();
        let up_ndhwc = to_layout(&ctx, &up_ncdhw, Layout::Nhwc).unwrap();
        assert_eq!(
            ctx.to_host_f32(&unpatchify_3d(&ctx, &up_ncdhw, 4, 1).unwrap()).unwrap(),
            ctx.to_host_f32(
                &to_layout(&ctx, &unpatchify_3d_ndhwc(&ctx, &up_ndhwc, 4, 1).unwrap(), Layout::Nchw)
                    .unwrap()
            )
            .unwrap()
        );

        let rn_data: Vec<f32> = (0..(4 * 2 * 3 * 3))
            .map(|i| (i as f32) * 0.2 - 3.0)
            .collect();
        let rn_ncdhw = ctx.from_host_f32(&rn_data, [1, 4, 2, 3, 3]).unwrap();
        let rn_ndhwc = to_layout(&ctx, &rn_ncdhw, Layout::Nhwc).unwrap();
        let rn_ref = ctx
            .to_host_f32(&per_channel_rms_norm_3d(&ctx, &rn_ncdhw, 1e-8, true).unwrap())
            .unwrap();
        let rn_got = ctx
            .to_host_f32(
                &to_layout(
                    &ctx,
                    &per_channel_rms_norm_3d(&ctx, &rn_ndhwc, 1e-8, true).unwrap(),
                    Layout::Nchw,
                )
                .unwrap(),
            )
            .unwrap();
        for (a, b) in rn_ref.iter().zip(rn_got.iter()) {
            assert!((a - b).abs() < 1e-5, "NDHWC per_channel_rms_norm_3d mismatch: {a} vs {b}");
        }

        // 2. Full end-to-end decoder NDHWC vs NCDHW parity across both canonical `Zeros` (no
        //    upsample residual) and `Reflect` (with upsample residual) modes.
        for (pad_mode, up_res) in [
            (SpatialPaddingMode::Zeros, vec![false, false]),
            (SpatialPaddingMode::Reflect, vec![true, true]),
        ] {
            let mut cfg = tiny_vae_config();
            cfg.decoder_spatial_padding_mode = pad_mode;
            cfg.upsample_residual = up_res;
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 151);
            let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();
            let z_vals: Vec<f32> = (0..(4 * 3 * 3 * 3))
                .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.08)
                .collect();
            let z = ctx.from_host_f32(&z_vals, [1, 4, 3, 3, 3]).unwrap();
            let got_ndhwc_dec = ctx
                .to_host_f32(&vae.decode_denormalized_untiled(&ctx, &z, None).unwrap())
                .unwrap();
            let ref_ncdhw_dec = ctx
                .to_host_f32(&vae.decode_denormalized_untiled_ncdhw_ref(&ctx, &z, None).unwrap())
                .unwrap();
            let max_diff = got_ndhwc_dec
                .iter()
                .zip(ref_ncdhw_dec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "full NDHWC decoder diverged from NCDHW reference ({pad_mode:?}): max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn decode_denormalized_host_rgb8_adaptive_matches_f32_to_rgb8_untiled_and_chunked() {
        let engine = Engine::cpu(SmArch::Sm89);
        let mut cfg = tiny_vae_config();
        cfg.upsample_residual = vec![false, false];
        cfg.decoder_spatial_padding_mode = SpatialPaddingMode::Zeros;
        cfg.tiling.enabled = false;
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 211);
        let vae = AutoencoderKLLTX2Video::load(cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

        let shape = [1, 4, 5, 2, 2];
        let z_host: Vec<f32> = (0..(4 * 5 * 2 * 2))
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.06)
            .collect();
        let untiled_spatial = Ltx25VideoTileConfig {
            enabled: false,
            ..Ltx25VideoTileConfig::default()
        };

        let f32_nchw_to_rgb8 = |vals: &[f32], shp: [usize; 5]| -> Vec<u8> {
            let [_b, _c, t, h, w] = shp;
            let hw = h * w;
            let thw = t * hw;
            let mut out = Vec::with_capacity(thw * 3);
            for ti in 0..t {
                for p in 0..hw {
                    for ci in 0..3 {
                        let v = vals[ci * thw + ti * hw + p];
                        out.push(((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
                    }
                }
            }
            out
        };

        // 1. Untiled BF16 path.
        let (f32_shape, f32_px) = vae
            .decode_denormalized_host_f32_adaptive(&ctx, &z_host, shape, DType::Bf16, None)
            .unwrap();
        let (rgb_shape, rgb_px) = vae
            .decode_denormalized_host_rgb8_adaptive(&ctx, &z_host, shape, DType::Bf16, None)
            .unwrap();
        assert_eq!(rgb_shape, f32_shape);
        assert_eq!(rgb_px, f32_nchw_to_rgb8(&f32_px, f32_shape));

        // 2. Temporally chunked BF16 path (`Some((2, 1))`, GPU `blend_t` + emit-only D2H).
        let (c_f32_shape, c_f32_px) = vae
            .decode_denormalized_host_f32_once(
                &ctx,
                &z_host,
                shape,
                DType::Bf16,
                None,
                Some((2, 1)),
                untiled_spatial,
            )
            .unwrap();
        let (c_rgb_shape, c_rgb_px) = vae
            .decode_denormalized_host_rgb8_once(
                &ctx,
                &z_host,
                shape,
                DType::Bf16,
                None,
                Some((2, 1)),
                untiled_spatial,
            )
            .unwrap();
        assert_eq!(c_rgb_shape, c_f32_shape);
        assert_eq!(c_rgb_px, f32_nchw_to_rgb8(&c_f32_px, c_f32_shape));
    }
}
