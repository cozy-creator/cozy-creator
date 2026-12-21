//! Zero-Python `AutoencoderKLQwenImage21` (238-tensor RGBA 16× VAE) and lone-frame
//! `AutoencoderKLQwenImage` (194-tensor RGB 8× VAE for `krea-2` / `qwen-image` / `anima`)
//! encoder and exact row-strip tiled decoder on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Architecture (`AutoencoderKLQwenImage21`, bijective 238/238 with
//! `crates/tensorfs-tools/families/qwen-image-2.json`):
//! - **BF16/F32 mandatory (NEVER FP16):** Transparent RGBA decoder activations reach `~3.7e6`,
//!   far exceeding FP16's `65504` max; [`validate_vae_dtype`] refuses `DType::Fp16` loudly.
//! - **Encoder (`104` tensors):** 4-channel RGBA input `[-1, 1]` -> `encoder.conv_in [96, 4, 3, 3]`
//!   -> 5 residual `down_blocks` (`96 -> 96 -> 192 -> 384 -> 768 -> 768`, 2 resnets + spatial
//!   asymmetric `(0, 1, 0, 1)` downsample + exact lone-frame `AvgDown3D` shortcut) -> `mid_block`
//!   (2 resnets + single-head 2D self-attention) -> `norm_out [768, 1, 1, 1]` -> `conv_out
//!   [128, 768, 3, 3]` -> `quant_conv [128, 128, 1, 1]` -> posterior mode `[:64]` ->
//!   `(z - latents_mean) / latents_std` -> pack `[B, (H/16)*(W/16), 64]`.
//! - **Decoder (`134` tensors):** unpack & denormalize -> `post_quant_conv [64, 64, 1, 1]` ->
//!   `decoder.conv_in [1152, 64, 3, 3]` -> `mid_block (1152)` -> 5 `QwenImage21ResidualUpBlock`
//!   stages (`1152 -> 1152 -> 1152 -> 576 -> 288 -> 144`, 3 resnets + `upsampler.resample.1` +
//!   exact lone-frame `DupUp3D` `avg_shortcut` on stages `0..4`) -> `norm_out [144, 1, 1, 1]` ->
//!   `conv_out [4, 144, 3, 3]`.
//! - **Exact Row-Strip Tiled Decoder:** Uses [`VaeRowStripPlan`] (`halo = 2` resnets,
//!   `halo = 1, scale = 2` upsamplers, `halo = 0, scale = 2` `avg_shortcut`, `halo = 1` head)
//!   with [`StepCtx::scoped_out`] per stage/strip so peak activation scratch is `O(strip)` while
//!   producing mathematically identical interior/border outputs to untiled decoding.
//! - **RGBA Alpha Snap & Integrity Gate:** Refuses any `NaN`/`Inf` pixel loudly
//!   (`output_integrity`), snaps alpha `<= 4 -> 0` and `>= 251 -> 255` when
//!   `mean(alpha < 0.5) > 0.001` to emit `RGBA8`, else drops alpha to emit `RGB8`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::internal::models::ExpectedTensor;
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, Conv3d, Conv3dConfig, RMSNorm, UlyssesMode,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest};
use tensorfs::format::Component;

use crate::vae::autoencoder_kl::pad_bottom_right_zero_2d_nhwc;
use crate::{Error, Result};

/// Spatial latent downsample factor of `AutoencoderKLQwenImage21` (`16×`).
pub const QWEN2_VAE_SCALE_FACTOR: u32 = 16;

/// Canonical 238-tensor count of `AutoencoderKLQwenImage21` (`qwen-image-2`).
pub const QWEN2_EXPECTED_VAE_TENSORS: usize = 238;

/// Default 64-channel `latents_mean` for `AutoencoderKLQwenImage21`.
#[allow(clippy::approx_constant)]
pub const QWEN2_VAE_LATENTS_MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510,
    0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391,
    -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342,
    -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680,
    0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162,
    1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];

/// Default 64-channel `latents_std` for `AutoencoderKLQwenImage21`.
pub const QWEN2_VAE_LATENTS_STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904,
    2.8778, 3.7675, 3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075,
    3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490,
    3.7662, 3.6746, 3.4563, 3.8161,
];

/// Canonical metadata for `AutoencoderKLQwenImage21`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage2VaeMetadata {
    pub class_name: String,
    pub z_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub spatial_scale_factor: u32,
    pub temporal_scale_factor: u32,
    pub preferred_cuda_dtype: String,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl Default for QwenImage2VaeMetadata {
    fn default() -> Self {
        Self {
            class_name: "AutoencoderKLQwenImage21".into(),
            z_dim: 64,
            in_channels: 4,
            out_channels: 4,
            base_dim: 96,
            decoder_base_dim: 144,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            spatial_scale_factor: QWEN2_VAE_SCALE_FACTOR,
            temporal_scale_factor: 8,
            preferred_cuda_dtype: "bf16".into(),
            latents_mean: QWEN2_VAE_LATENTS_MEAN.to_vec(),
            latents_std: QWEN2_VAE_LATENTS_STD.to_vec(),
        }
    }
}

impl QwenImage2VaeMetadata {
    #[inline]
    pub fn normalize(&self, channel: usize, z: f32) -> f32 {
        (z - self.latents_mean[channel]) / self.latents_std[channel]
    }

    #[inline]
    pub fn denormalize(&self, channel: usize, z: f32) -> f32 {
        z * self.latents_std[channel] + self.latents_mean[channel]
    }
}

/// One stage in a [`VaeRowStripPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeRowStripStage {
    pub name: String,
    pub in_channels: usize,
    pub out_channels: usize,
    pub in_height: u32,
    pub in_width: u32,
    pub out_height: u32,
    pub out_width: u32,
    pub halo_rows: u32,
    pub spatial_scale: u32,
    pub strip_rows: u32,
    pub strip_count: u32,
    pub peak_strip_bytes: u64,
}

/// Row-strip working-set plan for exact tiled `AutoencoderKLQwenImage21` decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeRowStripPlan {
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub latent_width: u32,
    pub latent_height: u32,
    pub strip_budget_bytes: u64,
    pub stages: Vec<VaeRowStripStage>,
}

impl VaeRowStripPlan {
    pub fn for_canvas(width: u32, height: u32, strip_budget_bytes: u64) -> Result<Self> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(QWEN2_VAE_SCALE_FACTOR)
            || !height.is_multiple_of(QWEN2_VAE_SCALE_FACTOR)
        {
            return Err(Error::Config(format!(
                "VAE canvas ({width}x{height}) must be non-zero multiples of {QWEN2_VAE_SCALE_FACTOR}"
            )));
        }
        let meta = QwenImage2VaeMetadata::default();
        let (lat_h, lat_w) = (height / QWEN2_VAE_SCALE_FACTOR, width / QWEN2_VAE_SCALE_FACTOR);
        let budget = strip_budget_bytes.max(16 * 1024 * 1024);
        let make_stage = |name: String, in_c: usize, out_c: usize, in_h: u32, in_w: u32, halo: u32, scale: u32| {
            let bpr = (in_w as u64) * ((in_c + out_c * (scale as usize) * (scale as usize) * 2) as u64) * 2;
            let strip_rows = ((budget / bpr.max(1)).clamp(4, in_h as u64) as u32).min(in_h).max(1);
            VaeRowStripStage {
                name,
                in_channels: in_c,
                out_channels: out_c,
                in_height: in_h,
                in_width: in_w,
                out_height: in_h * scale,
                out_width: in_w * scale,
                halo_rows: halo,
                spatial_scale: scale,
                strip_rows,
                strip_count: in_h.div_ceil(strip_rows),
                peak_strip_bytes: ((strip_rows + 2 * halo).min(in_h) as u64) * bpr,
            }
        };
        let dec = [8, 8, 4, 2, 1].map(|m| meta.decoder_base_dim * m);
        let mut stages = vec![make_stage("mid_block".into(), dec[0], dec[0], lat_h, lat_w, 2, 1)];
        let (mut ch, mut cw) = (lat_h, lat_w);
        for i in 0..4 {
            stages.push(make_stage(format!("up_blocks.{i}.resnets"), dec[i], dec[i + 1], ch, cw, 2, 1));
            stages.push(make_stage(format!("up_blocks.{i}.upsampler"), dec[i + 1], dec[i + 1], ch, cw, 1, 2));
            ch *= 2;
            cw *= 2;
        }
        stages.push(make_stage("conv_out".into(), meta.decoder_base_dim, meta.out_channels, ch, cw, 1, 1));
        Ok(Self {
            canvas_width: width,
            canvas_height: height,
            latent_width: lat_w,
            latent_height: lat_h,
            strip_budget_bytes: budget,
            stages,
        })
    }
}

/// Canonical 194-tensor count of `AutoencoderKLQwenImage` (`krea-2` / `qwen-image` / `anima`).
pub const QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS: usize = 194;

/// Default epsilon for `QwenImage21RMS_norm` (`(1e-12)^2 = 1e-24` inside `sqrt(mean(x^2) + eps)`,
/// matching Diffusers `F.normalize(..., eps=1e-12)` accurately while staying safely above F32 subnormals).
pub const QWEN2_VAE_RMS_NORM_EPS: f32 = 1e-24;

/// Alpha noise snap band on decoded RGBA8 images: `<= 4 -> 0`, `>= 251 -> 255`.
pub const QWEN2_VAE_ALPHA_NOISE_BAND: u8 = 4;

/// Fraction of pixels with `alpha < 0.5` above which a decoded 4-channel canvas is kept as RGBA8.
pub const QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD: f64 = 0.001;

/// Default strip working-set budget for row-strip tiled decoding (128 MiB).
pub const QWEN2_VAE_DEFAULT_STRIP_BUDGET_BYTES: u64 = 128 * 1024 * 1024;

/// Default 16-channel `latents_mean` for `AutoencoderKLQwenImage` (`krea-2` / `qwen-image`).
pub const QWEN_IMAGE_RGB_LATENTS_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];

/// Default 16-channel `latents_std` for `AutoencoderKLQwenImage` (`krea-2` / `qwen-image`).
pub const QWEN_IMAGE_RGB_LATENTS_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652,
    1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
];

/// Enforce BF16 or F32 execution dtype for `AutoencoderKLQwenImage21` RGBA VAEs (loudly refuses FP16).
///
/// On transparent RGBA canvases, Qwen-Image 2.1's final decoder up-blocks carry activations up to
/// `~3.7e6`, overflowing FP16's `65504` maximum to `Inf`/`NaN`.
///
/// For config-aware validation that permits `DType::Fp16` on standard 3-channel RGB
/// `AutoencoderKLQwenImage` VAEs (Anima / Krea-2 / Qwen-Image-1), use
/// [`validate_vae_dtype_for_config`] or [`QwenImage21VaeConfig::validate_dtype`].
pub fn validate_vae_dtype(dtype: DType) -> Result<()> {
    match dtype {
        DType::Bf16 | DType::F32 => Ok(()),
        DType::Fp16 => Err(Error::Config(
            "AutoencoderKLQwenImage21 refuses DType::Fp16: transparent RGBA decoder activations \
             reach ~3.7e6 (overflowing FP16 max 65504 to NaN); use DType::Bf16 or DType::F32"
                .into(),
        )),
        other => Err(Error::Config(format!(
            "AutoencoderKLQwenImage21 requires DType::Bf16 or DType::F32, got {other}"
        ))),
    }
}

/// Config-aware dtype guard for Qwen-Image VAEs:
/// - **4-channel RGBA `AutoencoderKLQwenImage21`** (`config.is_rgba()`): loudly refuses
///   `DType::Fp16` because transparent RGBA activations reach `~3.7e6` (> FP16 max `65504`).
/// - **3-channel RGB `AutoencoderKLQwenImage`** (Anima / Krea-2 / Qwen-Image-1): allows
///   `DType::Fp16`, `DType::Bf16`, and `DType::F32` (FP16 delivers +9.5 dB decode PSNR vs BF16).
pub fn validate_vae_dtype_for_config(config: &QwenImage21VaeConfig, dtype: DType) -> Result<()> {
    if config.is_rgba() {
        validate_vae_dtype(dtype)
    } else {
        validate_vae_dtype_allowing_fp16(dtype)
    }
}

#[inline]
fn validate_vae_dtype_allowing_fp16(dtype: DType) -> Result<()> {
    match dtype {
        DType::Bf16 | DType::Fp16 | DType::F32 => Ok(()),
        other => Err(Error::Config(format!(
            "AutoencoderKLQwenImage requires DType::Bf16, DType::Fp16, or DType::F32, got {other}"
        ))),
    }
}

/// Supported Qwen-Image VAE architectural variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QwenImageVaeVariant {
    /// 238-tensor `AutoencoderKLQwenImage21` (16× spatial, 64-ch latent, 4-ch RGBA, residual
    /// `AvgDown3D` / `DupUp3D` shortcuts, 4D `QwenImage21CausalConv3d` weights).
    QwenImage21,
    /// 194-tensor lone-frame `AutoencoderKLQwenImage` (8× spatial, 16-ch latent, 3-ch RGB,
    /// non-residual flat encoder down blocks, 5D causal 3D conv weights for `krea-2` / `qwen-image`).
    QwenImageRgb,
    /// Custom/tiny parameterization (e.g. tests or fine-tuned geometry).
    Custom,
}

/// Structural configuration for [`QwenImage21Vae`] covering both the canonical 238-tensor
/// `AutoencoderKLQwenImage21` RGBA VAE and the 194-tensor lone-frame RGB `AutoencoderKLQwenImage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenImage21VaeConfig {
    pub variant: QwenImageVaeVariant,
    pub in_channels: usize,
    pub out_channels: usize,
    pub z_dim: usize,
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temperal_downsample: Vec<bool>,
    /// `true` for `AutoencoderKLQwenImage21` (`QwenImage21ResidualDownBlock` /
    /// `QwenImage21ResidualUpBlock` with `avg_shortcut`); `false` for `AutoencoderKLQwenImage`.
    pub is_residual: bool,
    /// `true` when causal conv weights are stored 4D `[O, I, kH, kW]` (`AutoencoderKLQwenImage21`);
    /// `false` when stored 5D `[O, I, kT, kH, kW]` (`AutoencoderKLQwenImage`).
    pub conv_weights_2d: bool,
    pub patch_size: Option<usize>,
    pub norm_eps: f32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl Default for QwenImage21VaeConfig {
    fn default() -> Self {
        Self::qwen_image_21()
    }
}

impl QwenImage21VaeConfig {
    /// Canonical 238-tensor `AutoencoderKLQwenImage21` configuration (`qwen-image-2.json`).
    pub fn qwen_image_21() -> Self {
        let meta = QwenImage2VaeMetadata::default();
        Self {
            variant: QwenImageVaeVariant::QwenImage21,
            in_channels: meta.in_channels,
            out_channels: meta.out_channels,
            z_dim: meta.z_dim,
            base_dim: meta.base_dim,
            decoder_base_dim: meta.decoder_base_dim,
            dim_mult: meta.dim_mult,
            num_res_blocks: meta.num_res_blocks,
            temperal_downsample: vec![false, true, true, true],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: QWEN2_VAE_LATENTS_MEAN.to_vec(),
            latents_std: QWEN2_VAE_LATENTS_STD.to_vec(),
        }
    }

    /// Canonical 194-tensor lone-frame RGB `AutoencoderKLQwenImage` configuration (`krea-2.json`).
    pub fn qwen_image_rgb() -> Self {
        Self {
            variant: QwenImageVaeVariant::QwenImageRgb,
            in_channels: 3,
            out_channels: 3,
            z_dim: 16,
            base_dim: 96,
            decoder_base_dim: 96,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temperal_downsample: vec![false, true, true],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: QWEN_IMAGE_RGB_LATENTS_MEAN.to_vec(),
            latents_std: QWEN_IMAGE_RGB_LATENTS_STD.to_vec(),
        }
    }

    /// Model-family preset alias for `qwen-image-2` (`AutoencoderKLQwenImage21`).
    pub fn qwen_image_2() -> Self {
        Self::qwen_image_21()
    }

    /// Model-family preset alias for `krea-2` (shared 194-tensor `AutoencoderKLQwenImage`).
    pub fn krea_2() -> Self {
        Self::qwen_image_rgb()
    }

    /// Model-family preset alias for `anima` (shared 194-tensor `AutoencoderKLQwenImage`).
    pub fn anima() -> Self {
        Self::qwen_image_rgb()
    }

    /// Returns `true` for 4-channel RGBA `AutoencoderKLQwenImage21` VAEs whose transparent
    /// decoder activations reach `~3.7e6` and therefore MUST refuse `DType::Fp16`.
    #[inline]
    pub fn is_rgba(&self) -> bool {
        self.variant == QwenImageVaeVariant::QwenImage21 || self.out_channels == 4
    }

    /// Validate an execution [`DType`] against this VAE configuration (refusing `DType::Fp16`
    /// strictly for RGBA `AutoencoderKLQwenImage21` while allowing `DType::Fp16` on 3-channel RGB
    /// `AutoencoderKLQwenImage`).
    #[inline]
    pub fn validate_dtype(&self, dtype: DType) -> Result<()> {
        validate_vae_dtype_for_config(self, dtype)
    }

    /// Spatial downsampling / upsampling factor (`2^(dim_mult.len() - 1) * patch_size.unwrap_or(1)`).
    #[inline]
    pub fn spatial_scale_factor(&self) -> u32 {
        let stages = self.dim_mult.len().saturating_sub(1);
        let patch = self.patch_size.unwrap_or(1) as u32;
        (1u32 << stages) * patch
    }

    /// Reversed `temperal_downsample` flags applied to decoder `up_blocks.0..(N-1)`.
    pub fn temperal_upsample(&self) -> Vec<bool> {
        self.temperal_downsample.iter().rev().copied().collect()
    }

    /// Encoder channel progression `[base_dim, base_dim*m0, base_dim*m1, ...]`.
    pub fn encoder_dims(&self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(self.dim_mult.len() + 1);
        dims.push(self.base_dim);
        for &m in &self.dim_mult {
            dims.push(self.base_dim * m);
        }
        dims
    }

    /// Decoder channel progression `[dec*m_last, dec*m_last, ..., dec*m0]`.
    pub fn decoder_dims(&self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(self.dim_mult.len() + 1);
        if let Some(&last) = self.dim_mult.last() {
            dims.push(self.decoder_base_dim * last);
        }
        for &m in self.dim_mult.iter().rev() {
            dims.push(self.decoder_base_dim * m);
        }
        dims
    }

    /// Validate structural invariants (non-empty `dim_mult`, matching `temperal_downsample`
    /// length, `latents_mean`/`latents_std` length, and residual shortcut divisibility).
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.out_channels == 0
            || self.z_dim == 0
            || self.base_dim == 0
            || self.decoder_base_dim == 0
            || self.num_res_blocks == 0
        {
            return Err(Error::Config(
                "VAE channel counts, base dims, and num_res_blocks must all be > 0".into(),
            ));
        }
        if self.dim_mult.is_empty() || self.dim_mult.contains(&0) {
            return Err(Error::Config(
                "VAE dim_mult must be non-empty and positive".into(),
            ));
        }
        let expected_temp = self.dim_mult.len().saturating_sub(1);
        if self.temperal_downsample.len() != expected_temp {
            return Err(Error::Config(format!(
                "VAE temperal_downsample len {} != dim_mult.len() - 1 ({expected_temp})",
                self.temperal_downsample.len()
            )));
        }
        if self.latents_mean.len() != self.z_dim || self.latents_std.len() != self.z_dim {
            return Err(Error::Config(format!(
                "VAE latents_mean ({}) and latents_std ({}) must both match z_dim ({})",
                self.latents_mean.len(),
                self.latents_std.len(),
                self.z_dim
            )));
        }
        if self.latents_std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(Error::Config(
                "VAE latents_std entries must be finite and strictly positive".into(),
            ));
        }
        if self.latents_mean.iter().any(|&m| !m.is_finite()) {
            return Err(Error::Config(
                "VAE latents_mean entries must be finite".into(),
            ));
        }
        if let Some(p) = self.patch_size
            && p == 0
        {
            return Err(Error::Config("VAE patch_size must be >= 1".into()));
        }
        if self.is_residual {
            let enc_dims = self.encoder_dims();
            for (i, w) in enc_dims.windows(2).enumerate() {
                let (in_d, out_d) = (w[0], w[1]);
                let down_flag = i + 1 < self.dim_mult.len();
                let ft = if down_flag && self.temperal_downsample[i] {
                    2
                } else {
                    1
                };
                let fs = if down_flag { 2 } else { 1 };
                let factor = ft * fs * fs;
                if !(in_d * factor).is_multiple_of(out_d) {
                    return Err(Error::Config(format!(
                        "encoder down_blocks.{i} AvgDown3D: in_dim ({in_d}) * factor ({factor}) \
                         is not divisible by out_dim ({out_d})"
                    )));
                }
            }
            let dec_dims = self.decoder_dims();
            let temp_up = self.temperal_upsample();
            for (i, w) in dec_dims.windows(2).enumerate() {
                let (in_d, out_d) = (w[0], w[1]);
                let up_flag = i + 1 < self.dim_mult.len();
                if up_flag {
                    let ft = if temp_up[i] { 2 } else { 1 };
                    let fs = 2;
                    let factor = ft * fs * fs;
                    if !(out_d * factor).is_multiple_of(in_d) {
                        return Err(Error::Config(format!(
                            "decoder up_blocks.{i} DupUp3D: out_dim ({out_d}) * factor ({factor}) \
                             is not divisible by in_dim ({in_d})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Infer [`QwenImage21VaeConfig`] from a `tensorfs::format::Component` (`component = "vae"`).
    pub fn from_component(component: &Component) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let mut is_residual = false;
        let mut conv_weights_2d = true;
        let mut in_channels = None;
        let mut out_channels = None;
        let mut z_dim = None;
        let mut base_dim = None;
        let mut decoder_base_dim = None;
        let mut enc_down_ch: BTreeMap<usize, usize> = BTreeMap::new();
        let mut enc_down_temp: BTreeMap<usize, bool> = BTreeMap::new();
        let mut enc_max_resnet: Option<usize> = None;

        for t in &component.tensors {
            match (t.key.as_str(), t.shape.as_slice()) {
                ("encoder.conv_in.weight", &[bd, ic, ..]) => {
                    base_dim = Some(bd as usize);
                    in_channels = Some(ic as usize);
                    conv_weights_2d = t.shape.len() == 4;
                }
                ("decoder.conv_in.weight", &[_, z, ..]) => {
                    z_dim = Some(z as usize);
                    conv_weights_2d = t.shape.len() == 4;
                }
                ("decoder.conv_out.weight", &[oc, dbd, ..]) => {
                    out_channels = Some(oc as usize);
                    decoder_base_dim = Some(dbd as usize);
                }
                _ => {}
            }
            if t.key.starts_with("encoder.down_blocks.") && t.key.contains(".resnets.") {
                is_residual = true;
                if let Some(rest) = t.key.strip_prefix("encoder.down_blocks.")
                    && let Some((st_s, tail)) = rest.split_once(".resnets.")
                    && let Ok(st) = st_s.parse::<usize>()
                    && let Some((r_s, leaf)) = tail.split_once('.')
                    && let Ok(r) = r_s.parse::<usize>()
                    && leaf == "conv1.weight"
                    && !t.shape.is_empty()
                {
                    if r == 0 {
                        enc_down_ch.insert(st, t.shape[0] as usize);
                    }
                    if st == 0 {
                        enc_max_resnet = Some(enc_max_resnet.map_or(r, |m| m.max(r)));
                    }
                }
            }
            if let Some(rest) = t.key.strip_prefix("encoder.down_blocks.")
                && let Some((st_s, tail)) = rest.split_once('.')
                && let Ok(st) = st_s.parse::<usize>()
                && tail == "downsampler.time_conv.weight"
            {
                enc_down_temp.insert(st, true);
            }
        }

        let is_21_class = component.class.name == "AutoencoderKLQwenImage21" || is_residual;
        let mut cfg = if is_21_class {
            Self::qwen_image_21()
        } else {
            Self::qwen_image_rgb()
        };
        cfg.is_residual = is_residual;
        cfg.conv_weights_2d = conv_weights_2d;

        if let Some(v) = json.get("in_channels").and_then(serde_json::Value::as_u64) {
            cfg.in_channels = v as usize;
        } else if let Some(v) = in_channels {
            cfg.in_channels = v;
        }
        if let Some(v) = json.get("out_channels").and_then(serde_json::Value::as_u64) {
            cfg.out_channels = v as usize;
        } else if let Some(v) = out_channels {
            cfg.out_channels = v;
        }
        if let Some(v) = json.get("z_dim").and_then(serde_json::Value::as_u64) {
            cfg.z_dim = v as usize;
        } else if let Some(v) = z_dim {
            cfg.z_dim = v;
        }
        if let Some(v) = json.get("base_dim").and_then(serde_json::Value::as_u64) {
            cfg.base_dim = v as usize;
        } else if let Some(v) = base_dim {
            cfg.base_dim = v;
        }
        if let Some(v) = json.get("decoder_base_dim").and_then(serde_json::Value::as_u64) {
            cfg.decoder_base_dim = v as usize;
        } else if let Some(v) = decoder_base_dim {
            cfg.decoder_base_dim = v;
        }
        if let Some(v) = json.get("num_res_blocks").and_then(serde_json::Value::as_u64) {
            cfg.num_res_blocks = v as usize;
        } else if let Some(m) = enc_max_resnet {
            cfg.num_res_blocks = m + 1;
        }
        if let Some(arr) = json.get("dim_mult").and_then(serde_json::Value::as_array) {
            let mults: Vec<usize> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            if mults.len() == arr.len() && !mults.is_empty() {
                cfg.dim_mult = mults;
            }
        } else if !enc_down_ch.is_empty() && cfg.base_dim > 0 {
            let mults: Vec<usize> = enc_down_ch.values().map(|&c| c / cfg.base_dim).collect();
            if !mults.is_empty() && !mults.contains(&0) {
                cfg.dim_mult = mults;
            }
        }
        if let Some(arr) = json
            .get("temperal_downsample")
            .and_then(serde_json::Value::as_array)
        {
            let flags: Vec<bool> = arr.iter().filter_map(serde_json::Value::as_bool).collect();
            if flags.len() == arr.len() {
                cfg.temperal_downsample = flags;
            }
        } else if is_residual {
            let n_down = cfg.dim_mult.len().saturating_sub(1);
            cfg.temperal_downsample = (0..n_down)
                .map(|i| enc_down_temp.get(&i).copied().unwrap_or(false))
                .collect();
        }
        if let Some(arr) = json.get("latents_mean").and_then(serde_json::Value::as_array) {
            let vals: Vec<f32> = arr
                .iter()
                .filter_map(|v| v.as_f64().map(|x| x as f32))
                .collect();
            if vals.len() == cfg.z_dim {
                cfg.latents_mean = vals;
            }
        }
        if let Some(arr) = json.get("latents_std").and_then(serde_json::Value::as_array) {
            let vals: Vec<f32> = arr
                .iter()
                .filter_map(|v| v.as_f64().map(|x| x as f32))
                .collect();
            if vals.len() == cfg.z_dim {
                cfg.latents_std = vals;
            }
        }
        if cfg.latents_mean.len() != cfg.z_dim {
            cfg.latents_mean = vec![0.0; cfg.z_dim];
        }
        if cfg.latents_std.len() != cfg.z_dim {
            cfg.latents_std = vec![1.0; cfg.z_dim];
        }
        cfg.patch_size = json
            .get("patch_size")
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize);

        cfg.variant = if cfg == Self::qwen_image_21() {
            QwenImageVaeVariant::QwenImage21
        } else if cfg == Self::qwen_image_rgb() {
            QwenImageVaeVariant::QwenImageRgb
        } else {
            QwenImageVaeVariant::Custom
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Configuration for exact halo row-strip tiled decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowStripConfig {
    /// Target working-set memory budget per row strip in bytes.
    pub strip_budget_bytes: u64,
    /// Optional hard cap on input rows per strip (e.g. for ultra-tight VRAM or deterministic
    /// multi-strip parity testing on small canvases).
    pub max_strip_rows: Option<usize>,
}

impl Default for RowStripConfig {
    fn default() -> Self {
        Self {
            strip_budget_bytes: QWEN2_VAE_DEFAULT_STRIP_BUDGET_BYTES,
            max_strip_rows: None,
        }
    }
}

impl RowStripConfig {
    pub fn with_budget(strip_budget_bytes: u64) -> Self {
        Self {
            strip_budget_bytes,
            max_strip_rows: None,
        }
    }

    pub fn from_plan(plan: &VaeRowStripPlan) -> Self {
        Self {
            strip_budget_bytes: plan.strip_budget_bytes,
            max_strip_rows: None,
        }
    }

    pub fn with_max_strip_rows(mut self, max_strip_rows: usize) -> Self {
        self.max_strip_rows = Some(max_strip_rows.max(1));
        self
    }

    fn strip_rows_for(
        &self,
        in_c: usize,
        out_c: usize,
        in_h: usize,
        in_w: usize,
        scale: usize,
        dtype: DType,
    ) -> usize {
        let elem_bytes = dtype.byte_size() as u64;
        let bpr = (in_w as u64)
            .saturating_mul((in_c + out_c * scale * scale * 2) as u64)
            .saturating_mul(elem_bytes)
            .max(1);
        let budget = self.strip_budget_bytes.max(16 * 1024 * 1024);
        let hi = (in_h as u64).max(1);
        let mut rows = ((budget / bpr).clamp(4.min(hi), hi) as usize)
            .min(in_h)
            .max(1);
        if let Some(cap) = self.max_strip_rows {
            rows = rows.min(cap.max(1)).min(in_h).max(1);
        }
        rows
    }
}

// ============================================================================
// Decoded RGBA Alpha Snap & Output Integrity Gate
// ============================================================================

/// Interleaved 8-bit pixel layout emitted by [`postprocess_decoded_nchw_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    /// 3 bytes per pixel (`R, G, B`). Emitted when the decoded canvas is opaque
    /// (`mean(alpha < 0.5) <= 0.001`) or 3-channel RGB.
    Rgb8,
    /// 4 bytes per pixel (`R, G, B, A`). Emitted when a 4-channel decoded canvas carries genuine
    /// transparency (`mean(alpha < 0.5) > 0.001`) after alpha noise snapping (`<=4 -> 0`, `>=251 -> 255`).
    Rgba8,
}

/// Post-processed 8-bit image buffer produced by the Qwen-Image 2.1 VAE decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub data: Vec<u8>,
}

impl DecodedImage {
    /// Convert into a uniform packed RGBA8 buffer (`[H, W, 4]`), setting `A = 255` for opaque
    /// RGB8 buffers and returning RGBA8 buffers directly without copying.
    pub fn into_rgba8(self) -> Vec<u8> {
        match self.format {
            PixelFormat::Rgba8 => self.data,
            PixelFormat::Rgb8 => strassen_media::image::rgb8_to_rgba8(&self.data),
        }
    }

    /// Borrow or lift pixels into a uniform packed RGBA8 buffer (`[H, W, 4]`).
    pub fn to_rgba8(&self) -> Vec<u8> {
        match self.format {
            PixelFormat::Rgba8 => self.data.clone(),
            PixelFormat::Rgb8 => strassen_media::image::rgb8_to_rgba8(&self.data),
        }
    }
}

/// Convert interleaved `RGBA8` (`[H, W, 4]`, `[0, 255]`) to `NCHW` `[1, 4, H, W]` `f32` in `[-1, 1]`
/// matching Diffusers `VaeImageProcessor.preprocess`.
pub fn preprocess_rgba8_to_nchw_f32(rgba: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    let expected = width
        .checked_mul(height)
        .and_then(|hw| hw.checked_mul(4))
        .ok_or_else(|| Error::Config("RGBA8 buffer size overflow".into()))?;
    if rgba.len() != expected {
        return Err(Error::Config(format!(
            "RGBA8 buffer length {} != expected {} ({width}x{height}x4)",
            rgba.len(),
            expected
        )));
    }
    let hw = width * height;
    let mut out = vec![0.0_f32; 4 * hw];
    for idx in 0..hw {
        let base = idx * 4;
        for c in 0..4 {
            out[c * hw + idx] = (f32::from(rgba[base + c]) / 255.0) * 2.0 - 1.0;
        }
    }
    Ok(out)
}

/// Apply Qwen-Image 2.1's output integrity gate (`NaN`/`Inf` refusal), `[-1, 1] -> [0, 255]`
/// quantization, transparency detection (`mean(alpha < 0.5) > 0.001`), and alpha noise snap
/// (`<= 4 -> 0`, `>= 251 -> 255`).
pub fn postprocess_decoded_nchw_f32(
    pixels_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<DecodedImage> {
    if channels != 3 && channels != 4 {
        return Err(Error::Config(format!(
            "postprocess_decoded_nchw_f32 expects 3 or 4 channels, got {channels}"
        )));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| Error::Config("decoded image dimension overflow".into()))?;
    if hw == 0 {
        return Err(Error::Config(
            "decoded image dimensions must be non-zero".into(),
        ));
    }
    let expected = channels
        .checked_mul(hw)
        .ok_or_else(|| Error::Config("decoded image element count overflow".into()))?;
    if pixels_chw.len() != expected {
        return Err(Error::Config(format!(
            "decoded pixel slice length {} != expected {} ({channels}x{height}x{width})",
            pixels_chw.len(),
            expected
        )));
    }

    // Integrity gate BEFORE clamping: reject any NaN or ±Inf loudly.
    strassen_media::image::check_finite_rgb(pixels_chw).map_err(|e| {
        Error::Kernel(format!(
            "output_integrity: Qwen-Image 2.1 VAE decoder {e}; refusing corrupt output (verify BF16/F32 execution lane)"
        ))
    })?;

    let quantize_u8 = |v: f32| -> u8 { (((v * 0.5 + 0.5).clamp(0.0, 1.0)) * 255.0).round() as u8 };

    if channels == 4 {
        let a_plane = &pixels_chw[3 * hw..4 * hw];
        let mut alpha_u8 = Vec::with_capacity(hw);
        let mut transparent_pixels = 0usize;
        for &a_f in a_plane {
            let q = quantize_u8(a_f);
            if (f32::from(q) / 255.0) < 0.5 {
                transparent_pixels += 1;
            }
            alpha_u8.push(q);
        }
        let transparent_fraction = (transparent_pixels as f64) / (hw as f64);
        if transparent_fraction > QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD {
            let mut data = Vec::with_capacity(hw * 4);
            for (idx, &raw_a) in alpha_u8.iter().enumerate() {
                let snapped_a = if raw_a <= QWEN2_VAE_ALPHA_NOISE_BAND {
                    0
                } else if raw_a >= 255 - QWEN2_VAE_ALPHA_NOISE_BAND {
                    255
                } else {
                    raw_a
                };
                data.push(quantize_u8(pixels_chw[idx]));
                data.push(quantize_u8(pixels_chw[hw + idx]));
                data.push(quantize_u8(pixels_chw[2 * hw + idx]));
                data.push(snapped_a);
            }
            return Ok(DecodedImage {
                width: width as u32,
                height: height as u32,
                format: PixelFormat::Rgba8,
                data,
            });
        }
    }

    let (data, _) =
        strassen_media::image::f32_chw_to_rgb_u8(&pixels_chw[..3 * hw], width as u32, height as u32)
            .map_err(|e| Error::Config(e.to_string()))?;
    Ok(DecodedImage {
        width: width as u32,
        height: height as u32,
        format: PixelFormat::Rgb8,
        data,
    })
}

/// Read batch element 0 of a decoded `[N, C, H, W]` NCHW [`Tensor`] to host and apply the
/// integrity gate + alpha snap via [`postprocess_decoded_nchw_f32`].
pub fn postprocess_decoded_tensor(ctx: &StepCtx, decoded_nchw: &Tensor) -> Result<DecodedImage> {
    if decoded_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "postprocess_decoded_tensor expects 4D [N, C, H, W], got {:?}",
            decoded_nchw.shape()
        )));
    }
    let (n, c, h, w) = (
        decoded_nchw.dim(0)?,
        decoded_nchw.dim(1)?,
        decoded_nchw.dim(2)?,
        decoded_nchw.dim(3)?,
    );
    if n == 0 {
        return Err(Error::Config(
            "postprocess_decoded_tensor received empty batch (N = 0)".into(),
        ));
    }
    let batch0 = decoded_nchw.narrow(0, 0, 1)?;
    let host_f32 = ctx.to_host_f32(&batch0)?;
    postprocess_decoded_nchw_f32(&host_f32, c, h, w)
}

// ============================================================================
// Latent Packing / Unpacking & Per-Channel Normalization
// ============================================================================

/// Pack `[B, C, H_lat, W_lat]` NCHW latents into DiT sequence layout `[B, H_lat * W_lat, C]`
/// matching Diffusers `QwenImage21Pipeline._pack_latents`.
pub fn pack_latents(ctx: &StepCtx, z_nchw: &Tensor) -> Result<Tensor> {
    if z_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "pack_latents expects 4D [B, C, H_lat, W_lat], got {:?}",
            z_nchw.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(z_nchw.dtype())?;
    let (b, c, h, w) = (
        z_nchw.dim(0)?,
        z_nchw.dim(1)?,
        z_nchw.dim(2)?,
        z_nchw.dim(3)?,
    );
    let nhwc = nn::to_layout(ctx, &z_nchw.clone().with_layout(Layout::Nchw), Layout::Nhwc)?;
    nhwc.view([b, h * w, c])
}

/// Unpack DiT latent sequence `[B, H_lat * W_lat, C]` into `[B, C, H_lat, W_lat]` NCHW
/// matching Diffusers `QwenImage21Pipeline._unpack_latents`.
pub fn unpack_latents(
    ctx: &StepCtx,
    packed: &Tensor,
    latent_height: usize,
    latent_width: usize,
) -> Result<Tensor> {
    if packed.ndim() != 3 {
        return Err(Error::Config(format!(
            "unpack_latents expects 3D [B, S, C], got {:?}",
            packed.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(packed.dtype())?;
    let (b, s, c) = (packed.dim(0)?, packed.dim(1)?, packed.dim(2)?);
    let expected_s = latent_height
        .checked_mul(latent_width)
        .ok_or_else(|| Error::Config("latent spatial token count overflow".into()))?;
    if s != expected_s {
        return Err(Error::Config(format!(
            "unpack_latents sequence length {s} != latent_height ({latent_height}) * latent_width ({latent_width}) = {expected_s}"
        )));
    }
    let packed_c = nn::contiguous(ctx, packed)?;
    let nhwc = packed_c
        .view([b, latent_height, latent_width, c])?
        .with_layout(Layout::Nhwc);
    nn::to_layout(ctx, &nhwc, Layout::Nchw)
}

fn upload_channel_vec(ctx: &StepCtx, vals: &[f32], dtype: DType) -> strassen::Result<Tensor> {
    match dtype {
        DType::F32 => {
            let host = Tensor::from_host_f32(vals, [vals.len()])?;
            let mut dst = ctx.alloc([vals.len()], DType::F32)?;
            nn::copy_into(ctx, &host, &mut dst)?;
            Ok(dst)
        }
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, [vals.len()]),
        DType::Fp16 => ctx.from_host_f32_as_fp16(vals, [vals.len()]),
        other => Err(strassen::Error::Config(format!(
            "AutoencoderKLQwenImage requires DType::Bf16, DType::Fp16, or DType::F32, got {other}"
        ))),
    }
}

/// Apply per-channel latent normalization `(z - mean) / std` to `[B, C, H_lat, W_lat]` NCHW.
pub fn normalize_latents_nchw(
    ctx: &StepCtx,
    z_nchw: &Tensor,
    mean: &[f32],
    std: &[f32],
) -> Result<Tensor> {
    if z_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "normalize_latents_nchw expects 4D [B, C, H, W], got {:?}",
            z_nchw.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(z_nchw.dtype())?;
    let (b, c, h, w) = (
        z_nchw.dim(0)?,
        z_nchw.dim(1)?,
        z_nchw.dim(2)?,
        z_nchw.dim(3)?,
    );
    if mean.len() != c || std.len() != c {
        return Err(Error::Config(format!(
            "normalize_latents_nchw stats len ({}, {}) != channels ({c})",
            mean.len(),
            std.len()
        )));
    }
    let dtype = z_nchw.dtype();
    let shift_vals: Vec<f32> = mean.iter().zip(std).map(|(&m, &s)| -m / s).collect();
    let scale_vals: Vec<f32> = std.iter().map(|&s| (1.0 / s) - 1.0).collect();
    let out = ctx.scoped_out([b, c, h, w], dtype, |s, dst| {
        let nhwc = nn::to_layout(s, &z_nchw.clone().with_layout(Layout::Nchw), Layout::Nhwc)?;
        let shift = upload_channel_vec(s, &shift_vals, dtype)?;
        let scale = upload_channel_vec(s, &scale_vals, dtype)?;
        let modulated = nn::affine_modulate(s, &nhwc, &shift, &scale)?;
        let nchw = nn::to_layout(s, &modulated.with_layout(Layout::Nhwc), Layout::Nchw)?;
        nn::copy_into(s, &nchw, dst)
    })?;
    Ok(out.with_layout(Layout::Nchw))
}

/// Apply per-channel latent denormalization `z * std + mean` to `[B, C, H_lat, W_lat]` NCHW.
pub fn denormalize_latents_nchw(
    ctx: &StepCtx,
    z_nchw: &Tensor,
    mean: &[f32],
    std: &[f32],
) -> Result<Tensor> {
    if z_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "denormalize_latents_nchw expects 4D [B, C, H, W], got {:?}",
            z_nchw.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(z_nchw.dtype())?;
    let (b, c, h, w) = (
        z_nchw.dim(0)?,
        z_nchw.dim(1)?,
        z_nchw.dim(2)?,
        z_nchw.dim(3)?,
    );
    if mean.len() != c || std.len() != c {
        return Err(Error::Config(format!(
            "denormalize_latents_nchw stats len ({}, {}) != channels ({c})",
            mean.len(),
            std.len()
        )));
    }
    let dtype = z_nchw.dtype();
    let scale_vals: Vec<f32> = std.iter().map(|&s| s - 1.0).collect();
    let out = ctx.scoped_out([b, c, h, w], dtype, |s, dst| {
        let nhwc = nn::to_layout(s, &z_nchw.clone().with_layout(Layout::Nchw), Layout::Nhwc)?;
        let shift = upload_channel_vec(s, mean, dtype)?;
        let scale = upload_channel_vec(s, &scale_vals, dtype)?;
        let modulated = nn::affine_modulate(s, &nhwc, &shift, &scale)?;
        let nchw = nn::to_layout(s, &modulated.with_layout(Layout::Nhwc), Layout::Nchw)?;
        nn::copy_into(s, &nchw, dst)
    })?;
    Ok(out.with_layout(Layout::Nchw))
}

// ============================================================================
// Exact Lone-Frame AvgDown3D & DupUp3D Shortcuts + Asymmetric Padding
// ============================================================================

/// Asymmetric `(pad_l=0, pad_r=1, pad_t=0, pad_b=1)` zero padding on `[N, C, H, W]` NCHW
/// matching Diffusers `nn.ZeroPad2d((0, 1, 0, 1))` before stride-2 `Conv2d(k=3, s=2, p=0)`.
#[allow(dead_code)]
fn pad_bottom_right_zero_2d(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (n, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let dtype = x.dtype();
    ctx.scoped_out([n, c, h + 1, w + 1], dtype, |s, out| {
        let xc = nn::contiguous(s, x)?;
        let col_src = xc
            .view([n * c * h, w])?
            .narrow(1, 0, 1)?
            .contiguous(s)?
            .view([n, c, h, 1])?;
        let mut zc = s.alloc([n, c, h, 1], dtype)?;
        nn::copy_into(s, &col_src, &mut zc)?;
        nn::scale_in_place(s, &mut zc, 0.0)?;
        let padded_w = nn::cat(s, &[&xc, &zc], 3)?;
        let row_src = padded_w
            .view([n * c, h * (w + 1)])?
            .narrow(1, 0, w + 1)?
            .contiguous(s)?
            .view([n, c, 1, w + 1])?;
        let mut zr = s.alloc([n, c, 1, w + 1], dtype)?;
        nn::copy_into(s, &row_src, &mut zr)?;
        nn::scale_in_place(s, &mut zr, 0.0)?;
        let padded = nn::cat(s, &[&padded_w, &zr], 2)?;
        nn::copy_into(s, &padded, out)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

/// 2×2 spatial average pooling on `[N, C, H, W]` NCHW (100% device-side on both CPU & CUDA).
fn avg_pool_2x2_nchw(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (n, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(strassen::Error::Config(format!(
            "avg_pool_2x2_nchw requires even H, W; got ({h}, {w})"
        )));
    }
    let (oh, ow) = (h / 2, w / 2);
    let dtype = x.dtype();
    ctx.scoped_out([n, c, oh, ow], dtype, |s, out| {
        let xc = nn::contiguous(s, x)?;
        let rows_pair = xc.view([n * c * oh, 2 * w])?;
        let mut row_sum = rows_pair.narrow(1, 0, w)?.contiguous(s)?;
        let row_odd = rows_pair.narrow(1, w, w)?.contiguous(s)?;
        nn::add_in_place(s, &mut row_sum, &row_odd)?;

        let cols_pair = row_sum.view([n * c * oh * ow, 2])?;
        let mut col_sum = cols_pair.narrow(1, 0, 1)?.contiguous(s)?;
        let col_odd = cols_pair.narrow(1, 1, 1)?.contiguous(s)?;
        nn::add_in_place(s, &mut col_sum, &col_odd)?;
        nn::scale_in_place(s, &mut col_sum, 0.25)?;
        let pooled = col_sum.view([n, c, oh, ow])?;
        nn::copy_into(s, &pooled, out)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

/// Exact lone-frame (`T = 1`) Diffusers `QwenImage21AvgDown3D` shortcut over `[N, in_c, H, W]` NCHW.
///
/// Matches `autoencoder_kl_qwenimage21.py` bit-for-bit:
/// - Left-pads `pad_t = (factor_t - 1) % factor_t` zero frames along time (so `T_padded = factor_t`,
///   with zeros in `0..pad_t` and `x` in `pad_t`).
/// - Groups `(c, dt, dh, dw)` into `[out_channels, group_size]` and averages over `group_size`.
/// - All canonical `AutoencoderKLQwenImage21` encoder stages hit 100% GPU-native device-side paths
///   with zero host round-trips!
pub fn avg_down_3d_lone_frame(
    ctx: &StepCtx,
    x_nchw: &Tensor,
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<Tensor> {
    if x_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame expects 4D [N, C, H, W], got {:?}",
            x_nchw.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(x_nchw.dtype())?;
    let (n, c, h, w) = (
        x_nchw.dim(0)?,
        x_nchw.dim(1)?,
        x_nchw.dim(2)?,
        x_nchw.dim(3)?,
    );
    if c != in_channels {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame channels {c} != in_channels {in_channels}"
        )));
    }
    let factor = factor_t * factor_s * factor_s;
    if factor == 0 || out_channels == 0 || !(in_channels * factor).is_multiple_of(out_channels) {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame invalid factors: in_c={in_channels}, out_c={out_channels}, ft={factor_t}, fs={factor_s}"
        )));
    }
    if !h.is_multiple_of(factor_s) || !w.is_multiple_of(factor_s) {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame spatial dims ({h}, {w}) must be divisible by factor_s ({factor_s})"
        )));
    }

    // Fast path 1 (down_blocks.4): identity (in_c == out_c, factor_t == 1, factor_s == 1).
    if in_channels == out_channels && factor_t == 1 && factor_s == 1 {
        return Ok(nn::contiguous(ctx, x_nchw)?.with_layout(Layout::Nchw));
    }

    // Fast path 2 (down_blocks.0): pure 2×2 spatial average pool (in_c == out_c, ft == 1, fs == 2).
    if in_channels == out_channels && factor_t == 1 && factor_s == 2 {
        return avg_pool_2x2_nchw(ctx, x_nchw);
    }

    // Fast path 3 (down_blocks.1..=3): out_c == 2 * in_c, ft == 2, fs == 2.
    // Because `pad_t = 1` prepends a zero frame at dt=0 and puts `x` at dt=1, and
    // `group_size = in_c * 8 / (2 * in_c) = 4`, even output channels `2*c` average the 4 zeros
    // of `(c, dt=0, dh, dw)` (= 0.0) and odd output channels `2*c + 1` average the 2×2 spatial
    // patch of `(c, dt=1, dh, dw)` (= avg_pool_2x2(x)[c]).
    if out_channels == 2 * in_channels && factor_t == 2 && factor_s == 2 {
        let (oh, ow) = (h / 2, w / 2);
        let dtype = x_nchw.dtype();
        let out = ctx.scoped_out([n, out_channels, oh, ow], dtype, |s, dst| {
            let pool = avg_pool_2x2_nchw(s, x_nchw)?;
            let mut zeros = s.alloc_like(&pool)?;
            nn::copy_into(s, &pool, &mut zeros)?;
            nn::scale_in_place(s, &mut zeros, 0.0)?;
            let hw = oh * ow;
            let z2 = zeros.view([n * in_channels, hw])?;
            let p2 = pool.view([n * in_channels, hw])?;
            let interleaved = nn::cat(s, &[&z2, &p2], 1)?.view([n, out_channels, oh, ow])?;
            nn::copy_into(s, &interleaved, dst)
        })?;
        return Ok(out.with_layout(Layout::Nchw));
    }

    // General exact fallback matching Diffusers QwenImage21AvgDown3D for arbitrary factors.
    let oh = h / factor_s;
    let ow = w / factor_s;
    let group_size = (in_channels * factor) / out_channels;
    let pad_t = (factor_t - 1) % factor_t;
    let vals = ctx.to_host_f32(&nn::contiguous(ctx, x_nchw)?)?;
    let mut out_f32 = vec![0.0_f32; n * out_channels * oh * ow];
    let inv_group = 1.0_f32 / (group_size as f32);
    for bi in 0..n {
        for oc in 0..out_channels {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0.0_f32;
                    for g in 0..group_size {
                        let flat = oc * group_size + g;
                        let ic = flat / factor;
                        let rem = flat % factor;
                        let dt = rem / (factor_s * factor_s);
                        let s_rem = rem % (factor_s * factor_s);
                        let dh = s_rem / factor_s;
                        let dw = s_rem % factor_s;
                        if dt == pad_t {
                            let iy = oy * factor_s + dh;
                            let ix = ox * factor_s + dw;
                            sum += vals[((bi * in_channels + ic) * h + iy) * w + ix];
                        }
                    }
                    out_f32[((bi * out_channels + oc) * oh + oy) * ow + ox] = sum * inv_group;
                }
            }
        }
    }
    let out = upload_f32_as_dtype(ctx, &out_f32, [n, out_channels, oh, ow], x_nchw.dtype())?;
    Ok(out.with_layout(Layout::Nchw))
}

/// Exact lone-frame (`T = 1, first_chunk = true`) Diffusers `QwenImage21DupUp3D` shortcut over
/// `[N, in_c, H, W]` NCHW.
///
/// Matches `autoencoder_kl_qwenimage21.py` bit-for-bit:
/// - `factor = factor_t * factor_s * factor_s`, `repeats = out_c * factor / in_c`.
/// - `first_chunk = true` keeps only `dt = factor_t - 1` (single frame output).
/// - Output `(b, oc, h * fs + dh, w * fs + dw)` reads input `(b, k / repeats, h, w)` where
///   `k = ((oc * ft + (ft - 1)) * fs + dh) * fs + dw`.
/// - All canonical `AutoencoderKLQwenImage21` decoder stages (`up_blocks.0..=3`) hit 100%
///   GPU-native device-side paths with zero host round-trips!
pub fn dup_up_3d_lone_frame(
    ctx: &StepCtx,
    x_nchw: &Tensor,
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<Tensor> {
    if x_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "dup_up_3d_lone_frame expects 4D [N, C, H, W], got {:?}",
            x_nchw.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(x_nchw.dtype())?;
    let (n, c, h, w) = (
        x_nchw.dim(0)?,
        x_nchw.dim(1)?,
        x_nchw.dim(2)?,
        x_nchw.dim(3)?,
    );
    if c != in_channels {
        return Err(Error::Config(format!(
            "dup_up_3d_lone_frame channels {c} != in_channels {in_channels}"
        )));
    }
    let factor = factor_t * factor_s * factor_s;
    if factor == 0 || in_channels == 0 || !(out_channels * factor).is_multiple_of(in_channels) {
        return Err(Error::Config(format!(
            "dup_up_3d_lone_frame invalid factors: in_c={in_channels}, out_c={out_channels}, ft={factor_t}, fs={factor_s}"
        )));
    }

    let oh = h * factor_s;
    let ow = w * factor_s;

    // Fast path 1 (up_blocks.0, up_blocks.1): in_c == out_c -> k / factor == oc for all (dh, dw).
    // Pure nearest-neighbor spatial upsampling!
    if in_channels == out_channels {
        return nn::upsample_nearest_2d(ctx, x_nchw, factor_s);
    }

    // Fast path 2 (up_blocks.2): in_c == 2 * out_c, factor_t == 2, factor_s == 2.
    // repeats = 4, dt = 1 -> k = oc*8 + 4 + 2*dh + dw -> k / 4 = 2*oc + 1 (odd channels!),
    // followed by 2× nearest-neighbor spatial upsampling.
    if in_channels == 2 * out_channels && factor_t == 2 && factor_s == 2 {
        let dtype = x_nchw.dtype();
        let hw = h * w;
        let out = ctx.scoped_out([n, out_channels, oh, ow], dtype, |s, dst| {
            let xc = nn::contiguous(s, x_nchw)?;
            let odd = xc
                .view([n * out_channels, 2 * hw])?
                .narrow(1, hw, hw)?
                .contiguous(s)?
                .view([n, out_channels, h, w])?
                .with_layout(Layout::Nchw);
            let up = nn::upsample_nearest_2d(s, &odd, 2)?;
            nn::copy_into(s, &up, dst)
        })?;
        return Ok(out.with_layout(Layout::Nchw));
    }

    // Fast path 3 (up_blocks.3): in_c == 2 * out_c, factor_t == 1, factor_s == 2.
    // repeats = 2, dt = 0 -> k = oc*4 + 2*dh + dw -> k / 2 = 2*oc + dh!
    // Even output rows (2*h + 0) read even channels 2*oc (width-repeated 2×);
    // odd output rows (2*h + 1) read odd channels 2*oc + 1 (width-repeated 2×).
    if in_channels == 2 * out_channels && factor_t == 1 && factor_s == 2 {
        let dtype = x_nchw.dtype();
        let hw = h * w;
        let out = ctx.scoped_out([n, out_channels, oh, ow], dtype, |s, dst| {
            let xc = nn::contiguous(s, x_nchw)?;
            let pair = xc.view([n * out_channels, 2 * hw])?;
            let even = pair
                .narrow(1, 0, hw)?
                .contiguous(s)?
                .view([n, out_channels, h, w])?
                .with_layout(Layout::Nchw);
            let odd = pair
                .narrow(1, hw, hw)?
                .contiguous(s)?
                .view([n, out_channels, h, w])?
                .with_layout(Layout::Nchw);
            let even_w2 = nn::upsample_nearest_2d(s, &even, 2)?
                .view([n * out_channels * h, 2 * ow])?
                .narrow(1, 0, ow)?
                .contiguous(s)?;
            let odd_w2 = nn::upsample_nearest_2d(s, &odd, 2)?
                .view([n * out_channels * h, 2 * ow])?
                .narrow(1, 0, ow)?
                .contiguous(s)?;
            let interleaved = nn::cat(s, &[&even_w2, &odd_w2], 1)?.view([n, out_channels, oh, ow])?;
            nn::copy_into(s, &interleaved, dst)
        })?;
        return Ok(out.with_layout(Layout::Nchw));
    }

    // General exact fallback matching Diffusers QwenImage21DupUp3D (first_chunk = true).
    let repeats = (out_channels * factor) / in_channels;
    let dt = factor_t - 1;
    let vals = ctx.to_host_f32(&nn::contiguous(ctx, x_nchw)?)?;
    let mut out_f32 = vec![0.0_f32; n * out_channels * oh * ow];
    for bi in 0..n {
        for oc in 0..out_channels {
            for dh in 0..factor_s {
                for dw in 0..factor_s {
                    let k = ((oc * factor_t + dt) * factor_s + dh) * factor_s + dw;
                    let ic = k / repeats;
                    for iy in 0..h {
                        let oy = iy * factor_s + dh;
                        for ix in 0..w {
                            let ox = ix * factor_s + dw;
                            out_f32[((bi * out_channels + oc) * oh + oy) * ow + ox] =
                                vals[((bi * in_channels + ic) * h + iy) * w + ix];
                        }
                    }
                }
            }
        }
    }
    let out = upload_f32_as_dtype(ctx, &out_f32, [n, out_channels, oh, ow], x_nchw.dtype())?;
    Ok(out.with_layout(Layout::Nchw))
}

fn avg_pool_2x2_nhwc(ctx: &StepCtx, x_nhwc: &Tensor) -> Result<Tensor> {
    let (n, h, w, c) = (
        x_nhwc.dim(0)?,
        x_nhwc.dim(1)?,
        x_nhwc.dim(2)?,
        x_nhwc.dim(3)?,
    );
    let (oh, ow) = (h / 2, w / 2);
    let dtype = x_nhwc.dtype();
    ctx.scoped_out([n, oh, ow, c], dtype, |s, out| {
        let xc = nn::contiguous(s, x_nhwc)?;
        let rows_pair = xc.view([n * oh, 2 * w * c])?;
        let mut row_sum = rows_pair.narrow(1, 0, w * c)?.contiguous(s)?;
        let row_odd = rows_pair.narrow(1, w * c, w * c)?.contiguous(s)?;
        nn::add_in_place(s, &mut row_sum, &row_odd)?;

        let cols_pair = row_sum.view([n * oh * ow, 2 * c])?;
        let mut col_sum = cols_pair.narrow(1, 0, c)?.contiguous(s)?;
        let col_odd = cols_pair.narrow(1, c, c)?.contiguous(s)?;
        nn::add_in_place(s, &mut col_sum, &col_odd)?;
        nn::scale_in_place(s, &mut col_sum, 0.25)?;
        let pooled = col_sum.view([n, oh, ow, c])?;
        nn::copy_into(s, &pooled, out)
    })
    .map(|t| t.with_layout(Layout::Nhwc))
    .map_err(Error::from)
}

/// Native `Layout::Nhwc` lone-frame `QwenImage21AvgDown3D` shortcut over `[N, H, W, in_c]` ->
/// `[N, H / factor_s, W / factor_s, out_c]` with zero per-stage NCHW transposes.
pub fn avg_down_3d_lone_frame_nhwc(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<Tensor> {
    if x_nhwc.ndim() != 4 {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame_nhwc expects 4D [N, H, W, C], got {:?}",
            x_nhwc.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(x_nhwc.dtype())?;
    let (n, h, w, c) = (
        x_nhwc.dim(0)?,
        x_nhwc.dim(1)?,
        x_nhwc.dim(2)?,
        x_nhwc.dim(3)?,
    );
    if c != in_channels {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame_nhwc channels {c} != in_channels {in_channels}"
        )));
    }
    let factor = factor_t * factor_s * factor_s;
    if factor == 0 || out_channels == 0 || !(in_channels * factor).is_multiple_of(out_channels) {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame_nhwc invalid factors: in_c={in_channels}, out_c={out_channels}, ft={factor_t}, fs={factor_s}"
        )));
    }
    if !h.is_multiple_of(factor_s) || !w.is_multiple_of(factor_s) {
        return Err(Error::Config(format!(
            "avg_down_3d_lone_frame_nhwc spatial dims ({h}, {w}) must be divisible by factor_s ({factor_s})"
        )));
    }

    if in_channels == out_channels && factor_t == 1 && factor_s == 1 {
        return Ok(nn::contiguous(ctx, x_nhwc)?.with_layout(Layout::Nhwc));
    }
    if in_channels == out_channels && factor_t == 1 && factor_s == 2 {
        return avg_pool_2x2_nhwc(ctx, x_nhwc);
    }
    if out_channels == 2 * in_channels && factor_t == 2 && factor_s == 2 {
        let (oh, ow) = (h / 2, w / 2);
        let dtype = x_nhwc.dtype();
        let out = ctx.scoped_out([n, oh, ow, out_channels], dtype, |s, dst| {
            let pool = avg_pool_2x2_nhwc(s, x_nhwc)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let mut zeros = s.alloc_like(&pool)?;
            nn::copy_into(s, &pool, &mut zeros)?;
            nn::scale_in_place(s, &mut zeros, 0.0)?;
            let z_col = zeros.view([n * oh * ow * in_channels, 1])?;
            let p_col = pool.view([n * oh * ow * in_channels, 1])?;
            let interleaved =
                nn::cat(s, &[&z_col, &p_col], 1)?.view([n, oh, ow, out_channels])?;
            nn::copy_into(s, &interleaved, dst)
        })?;
        return Ok(out.with_layout(Layout::Nhwc));
    }

    let x_nchw = nn::to_layout(ctx, &x_nhwc.clone().with_layout(Layout::Nhwc), Layout::Nchw)?;
    let y_nchw = avg_down_3d_lone_frame(ctx, &x_nchw, in_channels, out_channels, factor_t, factor_s)?;
    Ok(nn::to_layout(ctx, &y_nchw, Layout::Nhwc)?)
}

/// Exact lone-frame (`T = 1, first_chunk = true`) Diffusers `QwenImage21DupUp3D` shortcut over
/// native NHWC `[N, H, W, in_c]` -> `[N, H * factor_s, W * factor_s, out_c]`.
///
/// Mathematically identical to [`dup_up_3d_lone_frame`] while keeping activations natively in
/// `Layout::Nhwc` with zero `NCHW <-> NHWC` transposes.
pub fn dup_up_3d_lone_frame_nhwc(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<Tensor> {
    if x_nhwc.ndim() != 4 {
        return Err(Error::Config(format!(
            "dup_up_3d_lone_frame_nhwc expects 4D [N, H, W, C], got {:?}",
            x_nhwc.shape()
        )));
    }
    validate_vae_dtype_allowing_fp16(x_nhwc.dtype())?;
    let (n, h, w, c) = (
        x_nhwc.dim(0)?,
        x_nhwc.dim(1)?,
        x_nhwc.dim(2)?,
        x_nhwc.dim(3)?,
    );
    if c != in_channels {
        return Err(Error::Config(format!(
            "dup_up_3d_lone_frame_nhwc channels {c} != in_channels {in_channels}"
        )));
    }
    let factor = factor_t * factor_s * factor_s;
    if factor == 0 || in_channels == 0 || !(out_channels * factor).is_multiple_of(in_channels) {
        return Err(Error::Config(format!(
            "dup_up_3d_lone_frame_nhwc invalid factors: in_c={in_channels}, out_c={out_channels}, ft={factor_t}, fs={factor_s}"
        )));
    }

    let oh = h * factor_s;
    let ow = w * factor_s;
    let x_tagged = x_nhwc.clone().with_layout(Layout::Nhwc);

    // Fast path 1 (up_blocks.0, up_blocks.1): in_c == out_c -> pure nearest-neighbor NHWC upsample.
    if in_channels == out_channels {
        return Ok(nn::upsample_nearest_2d(ctx, &x_tagged, factor_s)?);
    }

    // Fast path 2 (up_blocks.2): in_c == 2 * out_c, factor_t == 2, factor_s == 2 -> odd channels
    // (2*oc + 1) followed by 2x nearest-neighbor NHWC upsample.
    if in_channels == 2 * out_channels && factor_t == 2 && factor_s == 2 {
        let dtype = x_nhwc.dtype();
        let out = ctx.scoped_out([n, oh, ow, out_channels], dtype, |s, dst| {
            let xc = nn::contiguous(s, &x_tagged)?;
            let odd = xc
                .view([n * h * w * out_channels, 2])?
                .narrow(1, 1, 1)?
                .contiguous(s)?
                .view([n, h, w, out_channels])?
                .with_layout(Layout::Nhwc);
            let up = nn::upsample_nearest_2d(s, &odd, 2)?;
            nn::copy_into(s, &up, dst)
        })?;
        return Ok(out.with_layout(Layout::Nhwc));
    }

    // Fast path 3 (up_blocks.3): in_c == 2 * out_c, factor_t == 1, factor_s == 2 -> even rows
    // read even channels 2*oc, odd rows read odd channels 2*oc + 1, both width-repeated 2x.
    if in_channels == 2 * out_channels && factor_t == 1 && factor_s == 2 {
        let dtype = x_nhwc.dtype();
        let out = ctx.scoped_out([n, oh, ow, out_channels], dtype, |s, dst| {
            let xc = nn::contiguous(s, &x_tagged)?;
            let h2 = xc
                .view([n, h, w, out_channels, 2])?
                .permute(&[0, 1, 4, 2, 3])?
                .contiguous(s)?
                .view([n, oh, w, out_channels])?
                .with_layout(Layout::Nhwc);
            let up = nn::upsample_nearest_2d_hw(s, &h2, 1, 2)?;
            nn::copy_into(s, &up, dst)
        })?;
        return Ok(out.with_layout(Layout::Nhwc));
    }

    // General exact fallback matching Diffusers QwenImage21DupUp3D (first_chunk = true) in NHWC.
    let repeats = (out_channels * factor) / in_channels;
    let dt = factor_t - 1;
    let vals = ctx.to_host_f32(&nn::contiguous(ctx, &x_tagged)?)?;
    let mut out_f32 = vec![0.0_f32; n * oh * ow * out_channels];
    for bi in 0..n {
        for oc in 0..out_channels {
            for dh in 0..factor_s {
                for dw in 0..factor_s {
                    let k = ((oc * factor_t + dt) * factor_s + dh) * factor_s + dw;
                    let ic = k / repeats;
                    for iy in 0..h {
                        let oy = iy * factor_s + dh;
                        for ix in 0..w {
                            let ox = ix * factor_s + dw;
                            out_f32[((bi * oh + oy) * ow + ox) * out_channels + oc] =
                                vals[((bi * h + iy) * w + ix) * in_channels + ic];
                        }
                    }
                }
            }
        }
    }
    let out = upload_f32_as_dtype(ctx, &out_f32, [n, oh, ow, out_channels], x_nhwc.dtype())?;
    Ok(out.with_layout(Layout::Nhwc))
}

fn upload_f32_as_dtype(
    ctx: &StepCtx,
    vals: &[f32],
    shape: [usize; 4],
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::F32 => {
            let host = Tensor::from_host_f32(vals, shape)?;
            let mut dst = ctx.alloc(shape, DType::F32)?;
            nn::copy_into(ctx, &host, &mut dst)?;
            Ok(dst)
        }
        DType::Bf16 => Ok(ctx.from_host_f32_as_bf16(vals, shape)?),
        DType::Fp16 => Ok(ctx.from_host_f32_as_fp16(vals, shape)?),
        other => {
            validate_vae_dtype_allowing_fp16(other)?;
            unreachable!()
        }
    }
}

// ============================================================================
// Core Building Blocks (Channel RMSNorm, Lone-Frame Conv, ResNet, Attention, Resample)
// ============================================================================

/// Channel-first spatial RMSNorm matching `QwenImage21RMS_norm` / `QwenImageRMS_norm`.
///
/// Declares `gamma` with exact Diffusers shape `[C, 1, 1, 1]` (`images = false`, resnets &
/// `norm_out`) or `[C, 1, 1]` (`images = true`, attention norm), and delegates execution to
/// `strassen::nn::RMSNorm` over NHWC `[N, H, W, C]`.
#[derive(Debug)]
struct QwenImage21RmsNorm {
    rms: RMSNorm,
}

impl QwenImage21RmsNorm {
    fn load(w: &WeightLoader, dim: usize, images: bool, eps: f32) -> strassen::Result<Self> {
        let gamma = if images {
            w.tensor("gamma", [dim, 1, 1])?
        } else {
            w.tensor("gamma", [dim, 1, 1, 1])?
        };
        Ok(Self {
            rms: RMSNorm {
                weight: Some(gamma),
                dim,
                eps,
                zero_center: false,
            },
        })
    }

    #[cfg(test)]
    fn forward_nhwc(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, c, h, w) = (x_nchw.dim(0)?, x_nchw.dim(1)?, x_nchw.dim(2)?, x_nchw.dim(3)?);
        ctx.scoped_out([n, h, w, c], x_nchw.dtype(), |s, out| {
            let nhwc = nn::to_layout(s, &x_nchw.clone().with_layout(Layout::Nchw), Layout::Nhwc)?;
            let normed = self.rms.forward(s, &nhwc)?;
            nn::copy_into(s, &normed, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }

    fn forward_nhwc_in(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        Ok(self.rms.forward(ctx, x_nhwc)?.with_layout(Layout::Nhwc))
    }

    fn forward_nhwc_silu(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w, c) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?, x_nhwc.dim(3)?);
        ctx.scoped_out([n, h, w, c], x_nhwc.dtype(), |s, out| {
            let normed = self.rms.forward(s, x_nhwc)?;
            let act = nn::silu(s, &normed)?;
            nn::copy_into(s, &act, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }

    #[cfg(test)]
    fn forward_nchw_silu(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, c, h, w) = (x_nchw.dim(0)?, x_nchw.dim(1)?, x_nchw.dim(2)?, x_nchw.dim(3)?);
        ctx.scoped_out([n, c, h, w], x_nchw.dtype(), |s, out| {
            let nhwc = nn::to_layout(s, &x_nchw.clone().with_layout(Layout::Nchw), Layout::Nhwc)?;
            let normed = self.rms.forward(s, &nhwc)?;
            let act = nn::silu(s, &normed)?.with_layout(Layout::Nhwc);
            let nchw = nn::to_layout(s, &act, Layout::Nchw)?;
            nn::copy_into(s, &nchw, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }
}

/// Lone-frame spatial convolution supporting both 4D `QwenImage21CausalConv3d` (`Conv2d`)
/// and 5D `QwenImageCausalConv3d` (`Conv3d` with causal left-padding evaluated at `T = 1`).
#[derive(Debug)]
enum LoneFrameConv {
    Conv2d(Conv2d),
    Causal3d(Conv3d),
}

impl LoneFrameConv {
    fn load(
        w: &WeightLoader,
        name: &str,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        padding: usize,
        conv_weights_2d: bool,
    ) -> strassen::Result<Self> {
        if conv_weights_2d {
            Ok(Self::Conv2d(w.conv2d(
                name,
                Conv2dConfig::new(in_c, out_c, (kernel, kernel)).with_padding((padding, padding)),
            )?))
        } else {
            let kt = kernel;
            Ok(Self::Causal3d(w.conv3d(
                name,
                Conv3dConfig::causal(in_c, out_c, (kt, kernel, kernel), kt - 1, padding, padding),
            )?))
        }
    }

    fn load_time_conv(
        w: &WeightLoader,
        name: &str,
        in_c: usize,
        out_c: usize,
        conv_weights_2d: bool,
    ) -> strassen::Result<Self> {
        if conv_weights_2d {
            Ok(Self::Conv2d(
                w.conv2d(name, Conv2dConfig::new(in_c, out_c, (1, 1)))?,
            ))
        } else {
            Ok(Self::Causal3d(w.conv3d(
                name,
                Conv3dConfig::causal(in_c, out_c, (3, 1, 1), 2, 0, 0),
            )?))
        }
    }

    fn out_channels(&self) -> usize {
        match self {
            Self::Conv2d(c) => c.config.out_channels,
            Self::Causal3d(c) => c.config.out_channels,
        }
    }

    fn weight_dtype(&self) -> DType {
        match self {
            Self::Conv2d(c) => c.weight.dtype,
            Self::Causal3d(c) => c.weight.dtype,
        }
    }

    #[cfg(test)]
    fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        match self {
            Self::Conv2d(c) => c.forward(ctx, &x_nchw.clone().with_layout(Layout::Nchw)),
            Self::Causal3d(c) => {
                let (n, ic, h, w) = (
                    x_nchw.dim(0)?,
                    x_nchw.dim(1)?,
                    x_nchw.dim(2)?,
                    x_nchw.dim(3)?,
                );
                let xc = nn::contiguous(ctx, x_nchw)?;
                let x5 = xc.view([n, ic, 1, h, w])?.with_layout(Layout::Contiguous);
                let y5 = c.forward(ctx, &x5)?;
                let oc = y5.dim(1)?;
                let oh = y5.dim(3)?;
                let ow = y5.dim(4)?;
                Ok(y5.view([n, oc, oh, ow])?.with_layout(Layout::Nchw))
            }
        }
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        match self {
            Self::Conv2d(c) => c.forward(ctx, &x_nhwc.clone().with_layout(Layout::Nhwc)),
            Self::Causal3d(c) => {
                let (n, h, w, ic) = (
                    x_nhwc.dim(0)?,
                    x_nhwc.dim(1)?,
                    x_nhwc.dim(2)?,
                    x_nhwc.dim(3)?,
                );
                let xc = nn::contiguous(ctx, x_nhwc)?;
                let x5 = xc.view([n, 1, h, w, ic])?.with_layout(Layout::Nhwc);
                let y5 = c.forward(ctx, &x5)?;
                let oh = y5.dim(2)?;
                let ow = y5.dim(3)?;
                let oc = y5.dim(4)?;
                Ok(y5.view([n, oh, ow, oc])?.with_layout(Layout::Nhwc))
            }
        }
    }
}

/// Residual block (`norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + conv_shortcut(x)`).
#[derive(Debug)]
struct QwenImage21ResidualBlock {
    norm1: QwenImage21RmsNorm,
    conv1: LoneFrameConv,
    norm2: QwenImage21RmsNorm,
    conv2: LoneFrameConv,
    conv_shortcut: Option<LoneFrameConv>,
}

impl QwenImage21ResidualBlock {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        eps: f32,
        conv_weights_2d: bool,
    ) -> strassen::Result<Self> {
        let norm1 = QwenImage21RmsNorm::load(&w.pp("norm1"), in_c, false, eps)?;
        let conv1 = LoneFrameConv::load(w, "conv1", in_c, out_c, 3, 1, conv_weights_2d)?;
        let norm2 = QwenImage21RmsNorm::load(&w.pp("norm2"), out_c, false, eps)?;
        let conv2 = LoneFrameConv::load(w, "conv2", out_c, out_c, 3, 1, conv_weights_2d)?;
        let conv_shortcut = if in_c != out_c {
            Some(LoneFrameConv::load(
                w,
                "conv_shortcut",
                in_c,
                out_c,
                1,
                0,
                conv_weights_2d,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn out_channels(&self) -> usize {
        self.conv2.out_channels()
    }

    #[cfg(test)]
    fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w) = (x_nchw.dim(0)?, x_nchw.dim(2)?, x_nchw.dim(3)?);
        let out_c = self.out_channels();
        ctx.scoped_out([n, out_c, h, w], x_nchw.dtype(), |s, out| {
            let h1_act = self.norm1.forward_nchw_silu(s, x_nchw)?;
            let h1 = self.conv1.forward(s, &h1_act)?;
            let h2_act = self.norm2.forward_nchw_silu(s, &h1)?;
            let mut h2 = self.conv2.forward(s, &h2_act)?;
            if let Some(ref sc) = self.conv_shortcut {
                let skip = sc.forward(s, x_nchw)?;
                nn::add_in_place(s, &mut h2, &skip)?;
            } else {
                nn::add_in_place(s, &mut h2, x_nchw)?;
            }
            nn::copy_into(s, &h2, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?);
        let out_c = self.out_channels();
        ctx.scoped_out([n, h, w, out_c], x_nhwc.dtype(), |s, out| {
            let h1_act = self.norm1.forward_nhwc_silu(s, x_nhwc)?;
            let h1 = self.conv1.forward_nhwc(s, &h1_act)?;
            let h2_act = self.norm2.forward_nhwc_silu(s, &h1)?;
            let mut h2 = self.conv2.forward_nhwc(s, &h2_act)?;
            if let Some(ref sc) = self.conv_shortcut {
                let skip = sc.forward_nhwc(s, x_nhwc)?;
                nn::add_in_place(s, &mut h2, &skip)?;
            } else {
                nn::add_in_place(s, &mut h2, x_nhwc)?;
            }
            nn::copy_into(s, &h2, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

/// Maximum `head_dim` accelerated by Tensor Core flash SDPA backends (`Cudnn9Flash` <= 256,
/// `StrassenFlashMma` == 128). Above `256` (notably `384` in Krea-2's 8× `QwenImageRgb` VAE,
/// `768` in Qwen-Image 2.1 encoder, and `1152` in decoder), `select_sdpa_backend` falls back to
/// slow scalar `StrassenFlashScalar` (or errors above [`CUDA_FLASH_SDPA_MAX_HEAD_DIM`]), so CUDA
/// BF16 routes to [`single_head_sdpa_large_dim`] (`cuBLASLt` tiled GEMM + `row_softmax_bf16`).
const CUDA_FAST_FLASH_SDPA_MAX_HEAD_DIM: usize = 256;

/// Hard maximum `head_dim` accepted by CUDA `strassen_flash_sdpa_bf16_scalar`. Above this limit
/// (`768` / `1152`), CUDA MUST route to [`single_head_sdpa_large_dim`] regardless of dtype or
/// sidecar capabilities so mid-block attention never returns `cudaErrorInvalidValue`.
const CUDA_FLASH_SDPA_MAX_HEAD_DIM: usize = 512;

/// Default query tile size (`Bq`) for GPU tiled cuBLASLt + row-softmax single-head SDPA.
const LARGE_DIM_SDPA_TILE_Q: usize = 2048;

#[inline]
fn should_use_tiled_single_head_sdpa(
    is_cuda: bool,
    has_row_softmax: bool,
    dtype: DType,
    head_dim: usize,
) -> bool {
    is_cuda
        && (head_dim > CUDA_FLASH_SDPA_MAX_HEAD_DIM
            || (head_dim > CUDA_FAST_FLASH_SDPA_MAX_HEAD_DIM
                && has_row_softmax
                && dtype == DType::Bf16))
}

fn single_head_attention(
    attn: &Attention,
    s: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n: usize,
    seq: usize,
    c: usize,
) -> strassen::Result<Tensor> {
    if should_use_tiled_single_head_sdpa(
        s.engine().is_cuda(),
        s.engine().has_row_softmax_bf16(),
        q.dtype(),
        c,
    ) {
        let mut ao_buf = s.alloc([n, seq, 1, c], q.dtype())?;
        single_head_sdpa_large_dim(s, q, k, v, &mut ao_buf)?;
        Ok(ao_buf)
    } else {
        attn.forward(
            s,
            q,
            k,
            v,
            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
        )
    }
}

/// Single-head SDPA for `[N, S, 1, D]` when `D > 512` (`768` encoder / `1152` decoder).
///
/// - On CUDA BF16 when the sidecar exports `strassen_row_softmax_bf16`, executes 100% GPU-resident
///   tiled cuBLASLt GEMM + FP32 row-softmax (`Bq = 2048`): `S = (Q_chunk @ K^T) / sqrt(D)` ->
///   `row_softmax` -> `O = P_chunk @ V` with zero host D2H transfers.
/// - On CPU (or older sidecars without `strassen_row_softmax_bf16`), executes exact FP32 online
///   softmax without allocating an `O(S^2)` score matrix.
fn single_head_sdpa_large_dim(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
) -> strassen::Result<()> {
    if ctx.engine().is_cuda()
        && ctx.engine().has_row_softmax_bf16()
        && q.dtype() == DType::Bf16
        && out.dtype() == DType::Bf16
    {
        return nn::tiled_single_head_sdpa_bf16(ctx, q, k, v, out, LARGE_DIM_SDPA_TILE_Q);
    }

    let (n, seq, d) = (q.dim(0)?, q.dim(1)?, q.dim(3)?);
    let q_f32 = ctx.to_host_f32(q)?;
    let k_f32 = ctx.to_host_f32(k)?;
    let v_f32 = ctx.to_host_f32(v)?;
    let scale = 1.0_f32 / (d as f32).sqrt();

    let mut out_f32 = vec![0.0_f32; n * seq * d];
    let mut acc = vec![0.0_f32; d];
    for bi in 0..n {
        let batch_base = bi * seq * d;
        for qi in 0..seq {
            let q_row = &q_f32[batch_base + qi * d..batch_base + (qi + 1) * d];
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0_f32;
            acc.fill(0.0);
            for ki in 0..seq {
                let k_row = &k_f32[batch_base + ki * d..batch_base + (ki + 1) * d];
                let mut dot = 0.0_f32;
                for di in 0..d {
                    dot += q_row[di] * k_row[di];
                }
                let s = dot * scale;
                let m_new = m.max(s);
                let alpha = if m.is_finite() { (m - m_new).exp() } else { 0.0 };
                let p = (s - m_new).exp();
                l = l * alpha + p;
                let v_row = &v_f32[batch_base + ki * d..batch_base + (ki + 1) * d];
                for di in 0..d {
                    acc[di] = acc[di] * alpha + p * v_row[di];
                }
                m = m_new;
            }
            let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
            let dst_row = &mut out_f32[batch_base + qi * d..batch_base + (qi + 1) * d];
            for di in 0..d {
                dst_row[di] = acc[di] * inv_l;
            }
        }
    }

    match out.dtype() {
        DType::F32 => {
            let host = Tensor::from_host_f32(&out_f32, [n, seq, 1, d])?;
            nn::copy_into(ctx, &host, out)
        }
        DType::Bf16 => {
            let uploaded = ctx.from_host_f32_as_bf16(&out_f32, [n, seq, 1, d])?;
            nn::copy_into(ctx, &uploaded, out)
        }
        DType::Fp16 => {
            let uploaded = ctx.from_host_f32_as_fp16(&out_f32, [n, seq, 1, d])?;
            nn::copy_into(ctx, &uploaded, out)
        }
        other => Err(strassen::Error::Config(format!(
            "single_head_sdpa_large_dim requires BF16, FP16, or F32, got {other}"
        ))),
    }
}

/// Single-head 2D self-attention block (`norm [C, 1, 1]` -> `to_qkv [3C, C, 1, 1]` -> SDPA ->
/// `proj [C, C, 1, 1]` + residual).
#[derive(Debug)]
struct QwenImage21AttentionBlock {
    norm: QwenImage21RmsNorm,
    to_qkv: Conv2d,
    proj: Conv2d,
    attn: Attention,
}

impl QwenImage21AttentionBlock {
    fn load(w: &WeightLoader, dim: usize, eps: f32) -> strassen::Result<Self> {
        let norm = QwenImage21RmsNorm::load(&w.pp("norm"), dim, true, eps)?;
        let to_qkv = w.conv2d("to_qkv", Conv2dConfig::new(dim, dim * 3, (1, 1)))?;
        let proj = w.conv2d("proj", Conv2dConfig::new(dim, dim, (1, 1)))?;
        Ok(Self {
            norm,
            to_qkv,
            proj,
            attn: Attention::new(1, dim),
        })
    }

    #[cfg(test)]
    fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, c, h, w) = (x_nchw.dim(0)?, x_nchw.dim(1)?, x_nchw.dim(2)?, x_nchw.dim(3)?);
        let seq = h * w;
        ctx.scoped_out([n, c, h, w], x_nchw.dtype(), |s, out| {
            // Run 1x1 `to_qkv` and `proj` in NCHW layout so CUDA takes the safe NCHW `conv2d_bf16`
            // path (resolves VAs after all scratch allocs + cuBLASLt fallback) instead of the
            // NHWC cuDNN path whose weight-transpose scratch alloc can invalidate pre-resolved VAs.
            let normed_nhwc = self.norm.forward_nhwc(s, x_nchw)?;
            let normed_nchw = nn::to_layout(s, &normed_nhwc, Layout::Nchw)?;
            let qkv_nchw = self.to_qkv.forward(s, &normed_nchw)?;
            let qkv_nhwc = nn::to_layout(s, &qkv_nchw, Layout::Nhwc)?;
            let qkv_2d = qkv_nhwc.view([n * seq, 3 * c])?;
            let q = qkv_2d.narrow(1, 0, c)?.contiguous(s)?.view([n, seq, 1, c])?;
            let k = qkv_2d.narrow(1, c, c)?.contiguous(s)?.view([n, seq, 1, c])?;
            let v = qkv_2d
                .narrow(1, 2 * c, c)?
                .contiguous(s)?
                .view([n, seq, 1, c])?;
            let ao_bshd = single_head_attention(&self.attn, s, &q, &k, &v, n, seq, c)?;
            let ao = ao_bshd.view([n, h, w, c])?.with_layout(Layout::Nhwc);
            let ao_nchw = nn::to_layout(s, &ao, Layout::Nchw)?;
            let mut proj_nchw = self.proj.forward(s, &ao_nchw)?;
            nn::add_in_place(s, &mut proj_nchw, x_nchw)?;
            nn::copy_into(s, &proj_nchw, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w, c) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?, x_nhwc.dim(3)?);
        let seq = h * w;
        ctx.scoped_out([n, h, w, c], x_nhwc.dtype(), |s, out| {
            let normed_nhwc = self.norm.forward_nhwc_in(s, x_nhwc)?;
            let qkv_nhwc = self.to_qkv.forward(s, &normed_nhwc)?;
            let qkv_2d = qkv_nhwc.view([n * seq, 3 * c])?;
            let q = qkv_2d.narrow(1, 0, c)?.contiguous(s)?.view([n, seq, 1, c])?;
            let k = qkv_2d.narrow(1, c, c)?.contiguous(s)?.view([n, seq, 1, c])?;
            let v = qkv_2d
                .narrow(1, 2 * c, c)?
                .contiguous(s)?
                .view([n, seq, 1, c])?;
            let ao_bshd = single_head_attention(&self.attn, s, &q, &k, &v, n, seq, c)?;
            let ao = ao_bshd.view([n, h, w, c])?.with_layout(Layout::Nhwc);
            let mut proj_nhwc = self.proj.forward(s, &ao)?;
            nn::add_in_place(s, &mut proj_nhwc, x_nhwc)?;
            nn::copy_into(s, &proj_nhwc, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

/// Mid-block (`resnets.0 -> attentions.0 -> resnets.1`).
#[derive(Debug)]
struct QwenImage21MidBlock {
    res0: QwenImage21ResidualBlock,
    attn: QwenImage21AttentionBlock,
    res1: QwenImage21ResidualBlock,
}

impl QwenImage21MidBlock {
    fn load(w: &WeightLoader, dim: usize, eps: f32, conv_weights_2d: bool) -> strassen::Result<Self> {
        let res0 = QwenImage21ResidualBlock::load(&w.pp("resnets.0"), dim, dim, eps, conv_weights_2d)?;
        let attn = QwenImage21AttentionBlock::load(&w.pp("attentions.0"), dim, eps)?;
        let res1 = QwenImage21ResidualBlock::load(&w.pp("resnets.1"), dim, dim, eps, conv_weights_2d)?;
        Ok(Self { res0, attn, res1 })
    }

    #[cfg(test)]
    fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, c, h, w) = (x_nchw.dim(0)?, x_nchw.dim(1)?, x_nchw.dim(2)?, x_nchw.dim(3)?);
        ctx.scoped_out([n, c, h, w], x_nchw.dtype(), |s, out| {
            let h0 = self.res0.forward(s, x_nchw)?;
            let ha = self.attn.forward(s, &h0)?;
            let h1 = self.res1.forward(s, &ha)?;
            nn::copy_into(s, &h1, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w, c) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?, x_nhwc.dim(3)?);
        ctx.scoped_out([n, h, w, c], x_nhwc.dtype(), |s, out| {
            let h0 = self.res0.forward_nhwc(s, x_nhwc)?;
            let ha = self.attn.forward_nhwc(s, &h0)?;
            let h1 = self.res1.forward_nhwc(s, &ha)?;
            nn::copy_into(s, &h1, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

/// Spatial downsampler (`ZeroPad2d((0,1,0,1)) -> Conv2d(k=3, s=2, p=0)` + optional checkpoint
/// `time_conv` weight kept for 238/194 manifest bijection, unused for lone-frame images).
#[derive(Debug)]
struct QwenImage21Downsampler {
    conv: Conv2d,
    _time_conv: Option<LoneFrameConv>,
}

impl QwenImage21Downsampler {
    fn load(
        w: &WeightLoader,
        dim: usize,
        temporal: bool,
        conv_weights_2d: bool,
    ) -> strassen::Result<Self> {
        let conv = w.pp("resample").conv2d(
            "1",
            Conv2dConfig::new(dim, dim, (3, 3))
                .with_stride((2, 2))
                .with_padding((0, 0)),
        )?;
        let time_conv = if temporal {
            Some(LoneFrameConv::load_time_conv(
                w,
                "time_conv",
                dim,
                dim,
                conv_weights_2d,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv,
            _time_conv: time_conv,
        })
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w, c) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?, x_nhwc.dim(3)?);
        ctx.scoped_out([n, h / 2, w / 2, c], x_nhwc.dtype(), |s, out| {
            let padded = pad_bottom_right_zero_2d_nhwc(s, x_nhwc)?;
            let down = self.conv.forward(s, &padded)?;
            nn::copy_into(s, &down, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

/// Spatial upsampler (`upsample_nearest_2d(2) -> Conv2d(k=3, p=1)` + optional checkpoint
/// `time_conv` weight kept for 238/194 manifest bijection, unused for lone-frame images).
#[derive(Debug)]
struct QwenImage21Upsampler {
    conv: Conv2d,
    _time_conv: Option<LoneFrameConv>,
}

impl QwenImage21Upsampler {
    fn load(
        w: &WeightLoader,
        in_dim: usize,
        out_dim: usize,
        temporal: bool,
        conv_weights_2d: bool,
    ) -> strassen::Result<Self> {
        let conv = w.pp("resample").conv2d(
            "1",
            Conv2dConfig::new(in_dim, out_dim, (3, 3)).with_padding((1, 1)),
        )?;
        let time_conv = if temporal {
            Some(LoneFrameConv::load_time_conv(
                w,
                "time_conv",
                in_dim,
                in_dim * 2,
                conv_weights_2d,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv,
            _time_conv: time_conv,
        })
    }

    fn out_channels(&self) -> usize {
        self.conv.config.out_channels
    }

    #[cfg(test)]
    fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w) = (x_nchw.dim(0)?, x_nchw.dim(2)?, x_nchw.dim(3)?);
        let out_c = self.out_channels();
        ctx.scoped_out([n, out_c, h * 2, w * 2], x_nchw.dtype(), |s, out| {
            let up = nn::upsample_nearest_2d(s, x_nchw, 2)?;
            let y = self.conv.forward(s, &up)?;
            nn::copy_into(s, &y, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?);
        let out_c = self.out_channels();
        ctx.scoped_out([n, h * 2, w * 2, out_c], x_nhwc.dtype(), |s, out| {
            let up = nn::upsample_nearest_2d(s, &x_nhwc.clone().with_layout(Layout::Nhwc), 2)?;
            let y = self.conv.forward(s, &up)?;
            nn::copy_into(s, &y, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

// ============================================================================
// Encoder & Decoder Stages
// ============================================================================

#[derive(Debug)]
struct AvgDownSpec {
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
}

#[derive(Debug)]
struct QwenImage21DownStage {
    resnets: Vec<QwenImage21ResidualBlock>,
    downsampler: Option<QwenImage21Downsampler>,
    avg_shortcut: Option<AvgDownSpec>,
}

#[derive(Debug)]
struct QwenImage21EncoderInner {
    conv_in: LoneFrameConv,
    down_blocks: Vec<QwenImage21DownStage>,
    mid_block: QwenImage21MidBlock,
    norm_out: QwenImage21RmsNorm,
    conv_out: LoneFrameConv,
    quant_conv: LoneFrameConv,
}

impl QwenImage21EncoderInner {
    fn load(cfg: &QwenImage21VaeConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let dims = cfg.encoder_dims();
        let first_c = *dims
            .first()
            .ok_or_else(|| strassen::Error::Config("empty encoder dims".into()))?;
        let last_c = *dims
            .last()
            .ok_or_else(|| strassen::Error::Config("empty encoder dims".into()))?;
        let two_z = cfg.z_dim * 2;
        let eps = cfg.norm_eps;
        let c2d = cfg.conv_weights_2d;

        let enc = w.pp("encoder");
        let conv_in = LoneFrameConv::load(&enc, "conv_in", cfg.in_channels, first_c, 3, 1, c2d)?;

        let mut down_blocks = Vec::with_capacity(cfg.dim_mult.len());
        let mut flat_idx = 0usize;
        for (i, pair) in dims.windows(2).enumerate() {
            let (in_dim, out_dim) = (pair[0], pair[1]);
            let down_flag = i + 1 < cfg.dim_mult.len();
            let temp_down = down_flag && cfg.temperal_downsample[i];

            if cfg.is_residual {
                let stage_w = enc.pp(format!("down_blocks.{i}"));
                let mut resnets = Vec::with_capacity(cfg.num_res_blocks);
                let mut cur_in = in_dim;
                for r in 0..cfg.num_res_blocks {
                    resnets.push(QwenImage21ResidualBlock::load(
                        &stage_w.pp(format!("resnets.{r}")),
                        cur_in,
                        out_dim,
                        eps,
                        c2d,
                    )?);
                    cur_in = out_dim;
                }
                let downsampler = if down_flag {
                    Some(QwenImage21Downsampler::load(
                        &stage_w.pp("downsampler"),
                        out_dim,
                        temp_down,
                        c2d,
                    )?)
                } else {
                    None
                };
                down_blocks.push(QwenImage21DownStage {
                    resnets,
                    downsampler,
                    avg_shortcut: Some(AvgDownSpec {
                        in_channels: in_dim,
                        out_channels: out_dim,
                        factor_t: if temp_down { 2 } else { 1 },
                        factor_s: if down_flag { 2 } else { 1 },
                    }),
                });
            } else {
                // Non-residual AutoencoderKLQwenImage flat `encoder.down_blocks.{0..10}`.
                let mut resnets = Vec::with_capacity(cfg.num_res_blocks);
                let mut cur_in = in_dim;
                for _ in 0..cfg.num_res_blocks {
                    resnets.push(QwenImage21ResidualBlock::load(
                        &enc.pp(format!("down_blocks.{flat_idx}")),
                        cur_in,
                        out_dim,
                        eps,
                        c2d,
                    )?);
                    flat_idx += 1;
                    cur_in = out_dim;
                }
                let downsampler = if down_flag {
                    let ds = QwenImage21Downsampler::load(
                        &enc.pp(format!("down_blocks.{flat_idx}")),
                        out_dim,
                        temp_down,
                        c2d,
                    )?;
                    flat_idx += 1;
                    Some(ds)
                } else {
                    None
                };
                down_blocks.push(QwenImage21DownStage {
                    resnets,
                    downsampler,
                    avg_shortcut: None,
                });
            }
        }

        let mid_block = QwenImage21MidBlock::load(&enc.pp("mid_block"), last_c, eps, c2d)?;
        let norm_out = QwenImage21RmsNorm::load(&enc.pp("norm_out"), last_c, false, eps)?;
        let conv_out = LoneFrameConv::load(&enc, "conv_out", last_c, two_z, 3, 1, c2d)?;
        let quant_conv = LoneFrameConv::load(w, "quant_conv", two_z, two_z, 1, 0, c2d)?;

        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            norm_out,
            conv_out,
            quant_conv,
        })
    }
}

#[derive(Debug)]
struct DupUpSpec {
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
}

#[derive(Debug)]
struct QwenImage21UpStage {
    resnets: Vec<QwenImage21ResidualBlock>,
    upsampler: Option<QwenImage21Upsampler>,
    avg_shortcut: Option<DupUpSpec>,
}

#[derive(Debug)]
struct QwenImage21DecoderInner {
    post_quant_conv: LoneFrameConv,
    conv_in: LoneFrameConv,
    mid_block: QwenImage21MidBlock,
    up_blocks: Vec<QwenImage21UpStage>,
    norm_out: QwenImage21RmsNorm,
    conv_out: LoneFrameConv,
}

impl QwenImage21DecoderInner {
    fn load(cfg: &QwenImage21VaeConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let dims = cfg.decoder_dims();
        let top_c = *dims
            .first()
            .ok_or_else(|| strassen::Error::Config("empty decoder dims".into()))?;
        let bot_c = *dims
            .last()
            .ok_or_else(|| strassen::Error::Config("empty decoder dims".into()))?;
        let eps = cfg.norm_eps;
        let c2d = cfg.conv_weights_2d;
        let temp_up = cfg.temperal_upsample();

        let post_quant_conv = LoneFrameConv::load(w, "post_quant_conv", cfg.z_dim, cfg.z_dim, 1, 0, c2d)?;
        let dec = w.pp("decoder");
        let conv_in = LoneFrameConv::load(&dec, "conv_in", cfg.z_dim, top_c, 3, 1, c2d)?;
        let mid_block = QwenImage21MidBlock::load(&dec.pp("mid_block"), top_c, eps, c2d)?;

        let mut up_blocks = Vec::with_capacity(cfg.dim_mult.len());
        for (i, pair) in dims.windows(2).enumerate() {
            let mut in_dim = pair[0];
            let out_dim = pair[1];
            if i > 0 && !cfg.is_residual {
                in_dim /= 2;
            }
            let up_flag = i + 1 < cfg.dim_mult.len();
            let temporal = up_flag && temp_up[i];

            let stage_w = dec.pp(format!("up_blocks.{i}"));
            let mut resnets = Vec::with_capacity(cfg.num_res_blocks + 1);
            let mut cur_in = in_dim;
            for r in 0..(cfg.num_res_blocks + 1) {
                resnets.push(QwenImage21ResidualBlock::load(
                    &stage_w.pp(format!("resnets.{r}")),
                    cur_in,
                    out_dim,
                    eps,
                    c2d,
                )?);
                cur_in = out_dim;
            }

            let (upsampler, avg_shortcut) = if up_flag {
                if cfg.is_residual {
                    let up = QwenImage21Upsampler::load(
                        &stage_w.pp("upsampler"),
                        out_dim,
                        out_dim,
                        temporal,
                        c2d,
                    )?;
                    let dup = DupUpSpec {
                        in_channels: in_dim,
                        out_channels: out_dim,
                        factor_t: if temporal { 2 } else { 1 },
                        factor_s: 2,
                    };
                    (Some(up), Some(dup))
                } else {
                    let up = QwenImage21Upsampler::load(
                        &stage_w.pp("upsamplers.0"),
                        out_dim,
                        out_dim / 2,
                        temporal,
                        c2d,
                    )?;
                    (Some(up), None)
                }
            } else {
                (None, None)
            };

            up_blocks.push(QwenImage21UpStage {
                resnets,
                upsampler,
                avg_shortcut,
            });
        }

        let norm_out = QwenImage21RmsNorm::load(&dec.pp("norm_out"), bot_c, false, eps)?;
        let conv_out = LoneFrameConv::load(&dec, "conv_out", bot_c, cfg.out_channels, 3, 1, c2d)?;

        Ok(Self {
            post_quant_conv,
            conv_in,
            mid_block,
            up_blocks,
            norm_out,
            conv_out,
        })
    }
}

// ============================================================================
// Exact Halo Row-Strip Combinator (`tiles.rows` on NHWC `[N, H, W, C]`)
// ============================================================================

/// Extract contiguous rows `[lo..hi)` from an NHWC `[N, H, W, C]` tensor.
///
/// For `N == 1`, `narrow(1, lo, hi - lo)` is already zero-copy contiguous (`is_contiguous() == true`).
fn extract_nhwc_row_strip(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    lo: usize,
    hi: usize,
) -> strassen::Result<Tensor> {
    let n = x_nhwc.dim(0)?;
    let strip_h = hi - lo;
    if n == 1 {
        return Ok(x_nhwc.narrow(1, lo, strip_h)?.with_layout(Layout::Nhwc));
    }
    let mut parts = Vec::with_capacity(n);
    for bi in 0..n {
        parts.push(x_nhwc.narrow(0, bi, 1)?.narrow(1, lo, strip_h)?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(nn::cat(ctx, &refs, 0)?.with_layout(Layout::Nhwc))
}

/// Write (or add in-place when `add_into == true`) an NHWC strip `[N, strip_h, W, C]` into
/// destination NHWC canvas `[N, H_out, W, C]` at rows `[dst_row_start .. dst_row_start + strip_h)`.
fn write_nhwc_row_strip(
    ctx: &StepCtx,
    src_nhwc: &Tensor,
    dst_nhwc: &mut Tensor,
    dst_row_start: usize,
    add_into: bool,
) -> strassen::Result<()> {
    let n = src_nhwc.dim(0)?;
    let strip_h = src_nhwc.dim(1)?;
    for bi in 0..n {
        let src_bi = src_nhwc.narrow(0, bi, 1)?;
        let mut dst_bi = dst_nhwc.narrow(0, bi, 1)?.narrow(1, dst_row_start, strip_h)?;
        if add_into {
            nn::add_in_place(ctx, &mut dst_bi, &src_bi)?;
        } else {
            nn::copy_into(ctx, &src_bi, &mut dst_bi)?;
        }
    }
    Ok(())
}

/// Run a row-local native NHWC operator `op` over an NHWC `[N, H, W, C_in]` canvas in exact
/// haloed row strips, writing (or adding when `add_into == true`) directly into caller-provided
/// NHWC destination `dst_nhwc` (`[N, H * scale, W * scale, C_out]`) with ZERO `NCHW <-> NHWC`
/// transposes per strip.
///
/// Every strip runs inside a fresh `ctx.scope(...)` so all intermediate conv/norm/upsample
/// buffers rewind immediately on strip completion.
#[allow(clippy::too_many_arguments)]
fn run_row_strips_nhwc_into<F>(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    dst_nhwc: &mut Tensor,
    halo: usize,
    scale: usize,
    strip_rows: usize,
    add_into: bool,
    mut op: F,
) -> Result<()>
where
    F: FnMut(&StepCtx, &Tensor) -> Result<Tensor>,
{
    let h_in = x_nhwc.dim(1)?;
    let _ = x_nchw_dtype_checked(x_nhwc)?;
    let step = strip_rows.max(1).min(h_in.max(1));

    let mut a = 0usize;
    while a < h_in {
        let b = (a + step).min(h_in);
        let lo = a.saturating_sub(halo);
        let hi = (b + halo).min(h_in);
        ctx.scope(|s_strip| {
            let x_strip_nhwc = extract_nhwc_row_strip(s_strip, x_nhwc, lo, hi)?;
            let y_strip_nhwc = op(s_strip, &x_strip_nhwc)?;
            let keep_start = (a - lo) * scale;
            let keep_len = (b - a) * scale;
            let trimmed = extract_nhwc_row_strip(
                s_strip,
                &y_strip_nhwc,
                keep_start,
                keep_start + keep_len,
            )?;
            write_nhwc_row_strip(s_strip, &trimmed, dst_nhwc, a * scale, add_into)
        })?;
        a = b;
    }
    Ok(())
}

/// Run a row-local NCHW operator `op` over an NHWC `[N, H, W, C_in]` canvas in exact haloed
/// row strips, writing into a freshly allocated owned persistent NHWC tensor
/// (`[N, H * scale, W * scale, C_out]`) so callers can drop the previous stage canvas immediately
/// instead of accumulating canvases in the LIFO scratch bump arena.
#[allow(clippy::too_many_arguments)]
fn run_row_strips_nhwc_persistent<F>(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    out_c: usize,
    halo: usize,
    scale: usize,
    strip_rows: usize,
    op: F,
) -> Result<Tensor>
where
    F: FnMut(&StepCtx, &Tensor) -> Result<Tensor>,
{
    let (n, h_in, w_in) = (x_nhwc.dim(0)?, x_nhwc.dim(1)?, x_nhwc.dim(2)?);
    let dtype = x_nchw_dtype_checked(x_nhwc)?;
    let mut out = ctx
        .alloc_persistent([n, h_in * scale, w_in * scale, out_c], dtype)?
        .with_layout(Layout::Nhwc);
    run_row_strips_nhwc_into(ctx, x_nhwc, &mut out, halo, scale, strip_rows, false, op)?;
    Ok(out)
}

/// Run a stride-2 spatial downsampling native NHWC operator `op` (`[N, H, W, C_in] ->
/// [N, H/2, W/2, C_out]`) in exact row strips on even input boundaries.
///
/// For `QwenImage21Downsampler` (`ZeroPad2d((0,1,0,1)) -> Conv2d(k=3, s=2)`), output row `oy`
/// reads input rows `2*oy, 2*oy+1, 2*oy+2`, so non-terminal strips include `bottom_halo_in_rows = 2`
/// extra input rows and trim the discarded extra output row, while the final strip stops at `h_in`
/// so bottom zero-padding matches untiled encoding bit-for-bit. Row-local 2×2 shortcuts
/// (`avg_down_3d_lone_frame_nhwc`) pass `bottom_halo_in_rows = 0`.
#[allow(clippy::too_many_arguments)]
fn run_row_strips_nhwc_down2_into<F>(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    dst_nhwc: &mut Tensor,
    bottom_halo_in_rows: usize,
    out_strip_rows: usize,
    add_into: bool,
    mut op: F,
) -> Result<()>
where
    F: FnMut(&StepCtx, &Tensor) -> Result<Tensor>,
{
    let h_in = x_nhwc.dim(1)?;
    let h_out = h_in / 2;
    let _ = x_nchw_dtype_checked(x_nhwc)?;
    let step = out_strip_rows.max(1).min(h_out.max(1));

    let mut oy = 0usize;
    while oy < h_out {
        let oy_end = (oy + step).min(h_out);
        let lo = oy * 2;
        let hi = if oy_end < h_out {
            (oy_end * 2 + bottom_halo_in_rows).min(h_in)
        } else {
            h_in
        };
        ctx.scope(|s_strip| {
            let x_strip = extract_nhwc_row_strip(s_strip, x_nhwc, lo, hi)?;
            let y_strip = op(s_strip, &x_strip)?;
            let keep_len = oy_end - oy;
            let trimmed = if y_strip.dim(1)? == keep_len {
                y_strip
            } else {
                extract_nhwc_row_strip(s_strip, &y_strip, 0, keep_len)?
            };
            write_nhwc_row_strip(s_strip, &trimmed, dst_nhwc, oy, add_into)
        })?;
        oy = oy_end;
    }
    Ok(())
}

#[inline]
fn x_nchw_dtype_checked(t: &Tensor) -> Result<DType> {
    let dt = t.dtype();
    validate_vae_dtype_allowing_fp16(dt)?;
    Ok(dt)
}

// ============================================================================
// Public Executable AutoencoderKLQwenImage21 VAE
// ============================================================================

/// Executable zero-Python `AutoencoderKLQwenImage21` (238-tensor RGBA 16× VAE) and
/// lone-frame `AutoencoderKLQwenImage` (194-tensor RGB 8× VAE) on `strassen::v1`.
///
/// Encoder and decoder live in separate [`PinnedModule`] weight regions (`vae_encoder`,
/// `vae_decoder`) so decoding does not keep encoder weights resident on tight VRAM tiers.
#[derive(Debug)]
pub struct QwenImage21Vae {
    pub config: QwenImage21VaeConfig,
    encoder: PinnedModule<QwenImage21EncoderInner>,
    decoder: PinnedModule<QwenImage21DecoderInner>,
    pub manifest: WeightManifest,
}

impl QwenImage21Vae {
    /// Load (or dry-run manifest) all 238 `AutoencoderKLQwenImage21` (or 194 `AutoencoderKLQwenImage`)
    /// tensors through a single [`WeightLoader`].
    pub fn load(config: QwenImage21VaeConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let encoder =
            loader.pinned_group("vae_encoder", |g| QwenImage21EncoderInner::load(&config, g))?;
        let decoder =
            loader.pinned_group("vae_decoder", |g| QwenImage21DecoderInner::load(&config, g))?;
        let manifest = loader.finish_manifest();
        Ok(Self {
            config,
            encoder,
            decoder,
            manifest,
        })
    }

    /// Stored weight dtype of the decoder (`post_quant_conv.weight`, typically `DType::Bf16`).
    #[inline]
    pub fn weight_dtype(&self) -> DType {
        self.decoder.post_quant_conv.weight_dtype()
    }

    /// Single-source-of-truth [`WeightManifest`] derived directly from [`Self::load`].
    pub fn manifest_for(config: QwenImage21VaeConfig) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let vae = Self::load(config, &loader)?;
        Ok(vae.manifest)
    }

    /// Expected tensor list for `config` (238 tensors for [`QwenImage21VaeConfig::qwen_image_21`],
    /// 194 tensors for [`QwenImage21VaeConfig::qwen_image_rgb`]).
    pub fn expected_tensors(config: QwenImage21VaeConfig) -> Result<Vec<ExpectedTensor>> {
        Ok(Self::manifest_for(config)?.to_expected_tensors())
    }

    fn validate_encode_input(&self, pixels_nchw: &Tensor) -> Result<(usize, usize, usize)> {
        self.config.validate_dtype(pixels_nchw.dtype())?;
        if pixels_nchw.ndim() != 4 {
            return Err(Error::Config(format!(
                "QwenImage21Vae encoder expects 4D [N, C, H, W], got {:?}",
                pixels_nchw.shape()
            )));
        }
        let (n, c, h, w) = (
            pixels_nchw.dim(0)?,
            pixels_nchw.dim(1)?,
            pixels_nchw.dim(2)?,
            pixels_nchw.dim(3)?,
        );
        if c != self.config.in_channels {
            return Err(Error::Config(format!(
                "QwenImage21Vae encoder input channels {c} != configured {}",
                self.config.in_channels
            )));
        }
        let scale = self.config.spatial_scale_factor() as usize;
        if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
            return Err(Error::Config(format!(
                "QwenImage21Vae encoder spatial dims ({h}, {w}) must be non-zero multiples of {scale}"
            )));
        }
        Ok((n, h / scale, w / scale))
    }

    fn validate_decode_input(&self, z_nchw: &Tensor) -> Result<(usize, usize, usize)> {
        self.config.validate_dtype(z_nchw.dtype())?;
        if z_nchw.ndim() != 4 {
            return Err(Error::Config(format!(
                "QwenImage21Vae decoder expects 4D [N, z_dim, H_lat, W_lat], got {:?}",
                z_nchw.shape()
            )));
        }
        let (n, c, h, w) = (
            z_nchw.dim(0)?,
            z_nchw.dim(1)?,
            z_nchw.dim(2)?,
            z_nchw.dim(3)?,
        );
        if c != self.config.z_dim {
            return Err(Error::Config(format!(
                "QwenImage21Vae decoder latent channels {c} != configured z_dim {}",
                self.config.z_dim
            )));
        }
        if h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "QwenImage21Vae decoder latent dims ({h}, {w}) must be non-zero"
            )));
        }
        Ok((n, h, w))
    }

    fn forward_encoder_moments(
        enc: &QwenImage21EncoderInner,
        ctx: &StepCtx,
        pixels_nchw: &Tensor,
    ) -> Result<Tensor> {
        let n = pixels_nchw.dim(0)?;
        let dtype = pixels_nchw.dtype();
        let (in_h, in_w) = (pixels_nchw.dim(2)?, pixels_nchw.dim(3)?);
        let first_c = enc.conv_in.out_channels();

        // Execute the entire encoder natively in `Layout::Nhwc` (converting once at pixel entry
        // and once on final posterior moments) so cuDNN 9 NHWC Tensor Core convolutions run with
        // zero per-conv layout transposes (matching `decode_nchw`!).
        let mut h = ctx
            .scoped_out([n, in_h, in_w, first_c], dtype, |s, dst| {
                let pixels_nhwc = nn::to_layout(
                    s,
                    &pixels_nchw.clone().with_layout(Layout::Nchw),
                    Layout::Nhwc,
                )?;
                let cin = enc.conv_in.forward_nhwc(s, &pixels_nhwc)?;
                nn::copy_into(s, &cin, dst)
            })?
            .with_layout(Layout::Nhwc);

        for stage in &enc.down_blocks {
            let (cur_h, cur_w) = (h.dim(1)?, h.dim(2)?);
            let out_c = stage
                .resnets
                .last()
                .map_or_else(|| h.dim(3).unwrap_or(0), QwenImage21ResidualBlock::out_channels);
            let (next_h, next_w) = if stage.downsampler.is_some() {
                (cur_h / 2, cur_w / 2)
            } else {
                (cur_h, cur_w)
            };

            h = ctx
                .scoped_out([n, next_h, next_w, out_c], dtype, |s, dst| {
                    let mut cur = h.clone();
                    for res in &stage.resnets {
                        cur = res.forward_nhwc(s, &cur)?;
                    }
                    if let Some(ref ds) = stage.downsampler {
                        cur = ds.forward_nhwc(s, &cur)?;
                    }
                    if let Some(ref avg) = stage.avg_shortcut {
                        let skip = avg_down_3d_lone_frame_nhwc(
                            s,
                            &h,
                            avg.in_channels,
                            avg.out_channels,
                            avg.factor_t,
                            avg.factor_s,
                        )
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        nn::add_in_place(s, &mut cur, &skip)?;
                    }
                    nn::copy_into(s, &cur, dst)
                })?
                .with_layout(Layout::Nhwc);
        }

        let (lat_h, lat_w) = (h.dim(1)?, h.dim(2)?);
        let two_z = enc.quant_conv.out_channels();
        let moments = ctx.scoped_out([n, two_z, lat_h, lat_w], dtype, |s, dst| {
            let mid = enc.mid_block.forward_nhwc(s, &h)?;
            let normed = enc.norm_out.forward_nhwc_silu(s, &mid)?;
            let raw = enc.conv_out.forward_nhwc(s, &normed)?;
            let q_nhwc = enc.quant_conv.forward_nhwc(s, &raw)?;
            let q_nchw = nn::to_layout(s, &q_nhwc, Layout::Nchw)?;
            nn::copy_into(s, &q_nchw, dst)
        })?;
        Ok(moments.with_layout(Layout::Nchw))
    }

    /// Exact halo row-strip encoder over `[N, in_channels, H, W]` pixels in `[-1, 1]` ->
    /// `[N, 2 * z_dim, H/scale, W/scale]` posterior moments (`QV-7`).
    ///
    /// Executes `conv_in` (`halo = 1`), every down-stage ResNet (`halo = 2`), stride-2
    /// downsampler (`bottom_halo = 2`, even row boundaries), and `avg_shortcut` (`halo = 0`)
    /// in bounded row strips with immediate persistent-buffer release between stages while keeping
    /// the 1/16-resolution `mid_block` self-attention global (exact, seam-free parity with untiled
    /// [`Self::forward_encoder_moments`] at ~1.5 GiB peak VRAM for 4 MP `upscale`).
    fn forward_encoder_moments_row_strips(
        enc: &QwenImage21EncoderInner,
        ctx: &StepCtx,
        pixels_nchw: &Tensor,
        strip_cfg: &RowStripConfig,
    ) -> Result<Tensor> {
        let n = pixels_nchw.dim(0)?;
        let in_c_pix = pixels_nchw.dim(1)?;
        let (in_h, in_w) = (pixels_nchw.dim(2)?, pixels_nchw.dim(3)?);
        let dtype = pixels_nchw.dtype();
        let first_c = enc.conv_in.out_channels();

        let pick_rows = |in_c: usize, out_ch: usize, h: usize, w: usize| -> usize {
            let mut rows = strip_cfg.strip_rows_for(in_c, out_ch, h, w, 1, dtype);
            if let Some(cap) = strip_cfg.max_strip_rows {
                rows = rows.min(cap.max(1)).min(h).max(1);
            }
            rows
        };

        let mut pixels_nhwc = ctx
            .alloc_persistent([n, in_h, in_w, in_c_pix], dtype)?
            .with_layout(Layout::Nhwc);
        ctx.scope(|s0| {
            let p = nn::to_layout(
                s0,
                &pixels_nchw.clone().with_layout(Layout::Nchw),
                Layout::Nhwc,
            )?;
            nn::copy_into(s0, &p, &mut pixels_nhwc)
        })?;
        let conv_in_rows = pick_rows(in_c_pix, first_c, in_h, in_w);
        let mut x_nhwc = run_row_strips_nhwc_persistent(
            ctx,
            &pixels_nhwc,
            first_c,
            1,
            1,
            conv_in_rows,
            |ss, strip| enc.conv_in.forward_nhwc(ss, strip),
        )?;
        drop(pixels_nhwc);

        for stage in &enc.down_blocks {
            let (cur_h, cur_w, stage_in_c) = (x_nhwc.dim(1)?, x_nhwc.dim(2)?, x_nhwc.dim(3)?);
            let out_c = stage
                .resnets
                .last()
                .map_or(stage_in_c, QwenImage21ResidualBlock::out_channels);

            let (mut cur, shortcut_in) = if let Some(first_res) = stage.resnets.first() {
                let first_out_c = first_res.out_channels();
                let rows0 = pick_rows(stage_in_c, first_out_c, cur_h, cur_w);
                let first_out = run_row_strips_nhwc_persistent(
                    ctx,
                    &x_nhwc,
                    first_out_c,
                    2,
                    1,
                    rows0,
                    |ss, strip| first_res.forward_nhwc(ss, strip),
                )?;
                let sc = if stage.avg_shortcut.is_some() {
                    Some(x_nhwc)
                } else {
                    drop(x_nhwc);
                    None
                };
                (first_out, sc)
            } else {
                let mut dup = ctx
                    .alloc_persistent([n, cur_h, cur_w, stage_in_c], dtype)?
                    .with_layout(Layout::Nhwc);
                ctx.scope(|s0| nn::copy_into(s0, &x_nhwc, &mut dup))?;
                let sc = if stage.avg_shortcut.is_some() {
                    Some(x_nhwc)
                } else {
                    drop(x_nhwc);
                    None
                };
                (dup, sc)
            };

            for res in stage.resnets.iter().skip(1) {
                let in_c = cur.dim(3)?;
                let res_out_c = res.out_channels();
                let rows = pick_rows(in_c, res_out_c, cur_h, cur_w);
                cur = run_row_strips_nhwc_persistent(
                    ctx,
                    &cur,
                    res_out_c,
                    2,
                    1,
                    rows,
                    |ss, strip| res.forward_nhwc(ss, strip),
                )?;
            }

            if let Some(ref ds) = stage.downsampler {
                let (next_h, next_w) = (cur_h / 2, cur_w / 2);
                let mut next_stage = ctx
                    .alloc_persistent([n, next_h, next_w, out_c], dtype)?
                    .with_layout(Layout::Nhwc);
                let ds_in_c = cur.dim(3)?;
                let ds_out_rows = (pick_rows(ds_in_c, out_c, cur_h, cur_w) / 2).max(1);
                run_row_strips_nhwc_down2_into(
                    ctx,
                    &cur,
                    &mut next_stage,
                    2,
                    ds_out_rows,
                    false,
                    |ss, strip| ds.forward_nhwc(ss, strip),
                )?;
                drop(cur);

                if let (Some(sc_in), Some(avg)) =
                    (shortcut_in.as_ref(), stage.avg_shortcut.as_ref())
                {
                    let sc_out_rows =
                        (pick_rows(stage_in_c, avg.out_channels, cur_h, cur_w) / 2).max(1);
                    run_row_strips_nhwc_down2_into(
                        ctx,
                        sc_in,
                        &mut next_stage,
                        0,
                        sc_out_rows,
                        true,
                        |ss, strip| {
                            avg_down_3d_lone_frame_nhwc(
                                ss,
                                strip,
                                avg.in_channels,
                                avg.out_channels,
                                avg.factor_t,
                                avg.factor_s,
                            )
                        },
                    )?;
                }
                drop(shortcut_in);
                x_nhwc = next_stage;
            } else {
                if let (Some(sc_in), Some(avg)) =
                    (shortcut_in.as_ref(), stage.avg_shortcut.as_ref())
                {
                    let sc_rows = pick_rows(stage_in_c, avg.out_channels, cur_h, cur_w);
                    run_row_strips_nhwc_into(
                        ctx,
                        sc_in,
                        &mut cur,
                        0,
                        1,
                        sc_rows,
                        true,
                        |ss, strip| {
                            avg_down_3d_lone_frame_nhwc(
                                ss,
                                strip,
                                avg.in_channels,
                                avg.out_channels,
                                avg.factor_t,
                                avg.factor_s,
                            )
                        },
                    )?;
                }
                drop(shortcut_in);
                x_nhwc = cur;
            }
        }

        let (lat_h, lat_w) = (x_nhwc.dim(1)?, x_nhwc.dim(2)?);
        let two_z = enc.quant_conv.out_channels();
        let moments = ctx.scoped_out([n, two_z, lat_h, lat_w], dtype, |s, dst| {
            let mid = enc.mid_block.forward_nhwc(s, &x_nhwc)?;
            let normed = enc.norm_out.forward_nhwc_silu(s, &mid)?;
            let raw = enc.conv_out.forward_nhwc(s, &normed)?;
            let q_nhwc = enc.quant_conv.forward_nhwc(s, &raw)?;
            let q_nchw = nn::to_layout(s, &q_nhwc, Layout::Nchw)?;
            nn::copy_into(s, &q_nchw, dst)
        })?;
        drop(x_nhwc);
        Ok(moments.with_layout(Layout::Nchw))
    }

    /// Encode `[N, in_channels, H, W]` pixels in `[-1, 1]` into raw Gaussian posterior moments
    /// `[N, 2 * z_dim, H/scale, W/scale]` (`[mean, logvar]`).
    pub fn encode_moments_nchw(&self, ctx: &StepCtx, pixels_nchw: &Tensor) -> Result<Tensor> {
        let (n, lat_h, lat_w) = self.validate_encode_input(pixels_nchw)?;
        let two_z = self.config.z_dim * 2;
        let out = self.encoder.with_pinned(ctx, |enc| {
            ctx.scoped_out([n, two_z, lat_h, lat_w], pixels_nchw.dtype(), |s, dst| {
                let moments = Self::forward_encoder_moments(enc, s, pixels_nchw)?;
                nn::copy_into(s, &moments, dst)
            })
        })?;
        Ok(out.with_layout(Layout::Nchw))
    }

    /// Encode `[N, in_channels, H, W]` pixels in `[-1, 1]` into normalized posterior mode
    /// `(moments[:, :z_dim] - latents_mean) / latents_std` (`[N, z_dim, H/scale, W/scale]`),
    /// using exact halo row-strip tiling when `strip_cfg` is `Some`.
    pub fn encode_nchw_with_strip_cfg(
        &self,
        ctx: &StepCtx,
        pixels_nchw: &Tensor,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<Tensor> {
        let (n, lat_h, lat_w) = self.validate_encode_input(pixels_nchw)?;
        let z = self.config.z_dim;
        let two_z = 2 * z;
        let hw = lat_h * lat_w;
        let dtype = pixels_nchw.dtype();
        let out = self.encoder.with_pinned(ctx, |enc| {
            ctx.scoped_out([n, z, lat_h, lat_w], dtype, |s, dst| {
                let moments = match strip_cfg {
                    Some(cfg) => Self::forward_encoder_moments_row_strips(enc, s, pixels_nchw, cfg)?,
                    None => Self::forward_encoder_moments(enc, s, pixels_nchw)?,
                };
                let mode = if n == 1 {
                    moments.narrow(1, 0, z)?.with_layout(Layout::Nchw)
                } else {
                    moments
                        .view([n, two_z * hw])?
                        .narrow(1, 0, z * hw)?
                        .contiguous(s)?
                        .view([n, z, lat_h, lat_w])?
                        .with_layout(Layout::Nchw)
                };
                let norm = normalize_latents_nchw(
                    s,
                    &mode,
                    &self.config.latents_mean,
                    &self.config.latents_std,
                )?;
                nn::copy_into(s, &norm, dst)
            })
        })?;
        Ok(out.with_layout(Layout::Nchw))
    }

    /// Encode `[N, in_channels, H, W]` pixels in `[-1, 1]` into normalized posterior mode
    /// `(moments[:, :z_dim] - latents_mean) / latents_std` (`[N, z_dim, H/scale, W/scale]`).
    pub fn encode_nchw(&self, ctx: &StepCtx, pixels_nchw: &Tensor) -> Result<Tensor> {
        self.encode_nchw_with_strip_cfg(ctx, pixels_nchw, None)
    }

    /// Encode `[N, in_channels, H, W]` pixels in `[-1, 1]` into DiT-ready normalized packed
    /// latents `[N, (H/scale)*(W/scale), z_dim]`, using exact halo row-strip tiling when
    /// `strip_cfg` is `Some`.
    pub fn encode_and_pack_with_strip_cfg(
        &self,
        ctx: &StepCtx,
        pixels_nchw: &Tensor,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<Tensor> {
        let (n, lat_h, lat_w) = self.validate_encode_input(pixels_nchw)?;
        let z = self.config.z_dim;
        let dtype = pixels_nchw.dtype();
        let out = ctx.scoped_out([n, lat_h * lat_w, z], dtype, |s, dst| {
            let z_norm = self.encode_nchw_with_strip_cfg(s, pixels_nchw, strip_cfg)?;
            let packed = pack_latents(s, &z_norm)?;
            nn::copy_into(s, &packed, dst)
        })?;
        Ok(out)
    }

    /// Encode `[N, in_channels, H, W]` pixels in `[-1, 1]` into DiT-ready normalized packed
    /// latents `[N, (H/scale)*(W/scale), z_dim]`.
    pub fn encode_and_pack(&self, ctx: &StepCtx, pixels_nchw: &Tensor) -> Result<Tensor> {
        self.encode_and_pack_with_strip_cfg(ctx, pixels_nchw, None)
    }

    /// Estimate peak GPU working-set bytes required for untiled [`Self::encode_nchw`] at pixel
    /// dimensions `(width, height)` (~1.6 GiB at 1 MP, ~6.4 GiB at 4 MP `upscale`, `QV-7`).
    pub fn estimate_untiled_encode_vram_bytes(width: u32, height: u32) -> u64 {
        let pixels = u64::from(width.max(1)).saturating_mul(u64::from(height.max(1)));
        pixels
            .saturating_mul(1536)
            .saturating_add(512 * 1024 * 1024)
            .clamp(1024 * 1024 * 1024, 32 * 1024 * 1024 * 1024)
    }

    /// Estimate peak GPU working-set bytes required for untiled [`Self::decode_nchw`] at output
    /// pixel dimensions `(width, height)`.
    pub fn estimate_untiled_decode_vram_bytes(width: u32, height: u32) -> u64 {
        let pixels = u64::from(width.max(1)).saturating_mul(u64::from(height.max(1)));
        pixels
            .saturating_mul(768)
            .saturating_add(768 * 1024 * 1024)
            .clamp(1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024)
    }

    /// Select untiled decoding (`None`) when live free GPU VRAM (`free_vram_bytes`) comfortably
    /// fits [`Self::decode_nchw`], or `Some(RowStripConfig::default())` when VRAM is tight or
    /// unknown (`None` / `0`).
    pub fn select_row_strip_config_for_free_vram(
        width: u32,
        height: u32,
        free_vram_bytes: Option<u64>,
    ) -> Option<RowStripConfig> {
        let needed = Self::estimate_untiled_decode_vram_bytes(width, height);
        match free_vram_bytes {
            Some(free) if free >= needed => None,
            _ => Some(RowStripConfig::default()),
        }
    }

    /// Untiled decoder forward over denormalized latents `[N, z_dim, H_lat, W_lat]` ->
    /// raw `[N, out_channels, H, W]` NCHW pixels.
    ///
    /// Executes all decoder convolutions, RMSNorms, upsamplers, attention, and residual shortcuts
    /// natively in `Layout::Nhwc` (converting once at latent entry and once on the final 3/4-ch
    /// pixel output) so cuDNN 9 Tensor Core convolutions run with zero per-conv layout transposes.
    pub fn decode_nchw(&self, ctx: &StepCtx, z_nchw: &Tensor) -> Result<Tensor> {
        let (n, lat_h, lat_w) = self.validate_decode_input(z_nchw)?;
        let scale = self.config.spatial_scale_factor() as usize;
        let out_h = lat_h * scale;
        let out_w = lat_w * scale;
        let out_c = self.config.out_channels;
        let dtype = z_nchw.dtype();

        let out = self.decoder.with_pinned(ctx, |dec| {
            ctx.scoped_out([n, out_c, out_h, out_w], dtype, |s, dst| {
                let z_nhwc = nn::to_layout(
                    s,
                    &z_nchw.clone().with_layout(Layout::Nchw),
                    Layout::Nhwc,
                )?;
                let pq = dec.post_quant_conv.forward_nhwc(s, &z_nhwc)?;
                let mut h = dec.conv_in.forward_nhwc(s, &pq)?;
                h = dec.mid_block.forward_nhwc(s, &h)?;

                for stage in &dec.up_blocks {
                    let (cur_h, cur_w) = (h.dim(1)?, h.dim(2)?);
                    let stage_out_c = stage
                        .upsampler
                        .as_ref()
                        .map(QwenImage21Upsampler::out_channels)
                        .unwrap_or_else(|| {
                            stage
                                .resnets
                                .last()
                                .map_or_else(|| h.dim(3).unwrap_or(0), QwenImage21ResidualBlock::out_channels)
                        });
                    let (next_h, next_w) = if stage.upsampler.is_some() {
                        (cur_h * 2, cur_w * 2)
                    } else {
                        (cur_h, cur_w)
                    };

                    h = s
                        .scoped_out([n, next_h, next_w, stage_out_c], dtype, |s_stage, s_dst| {
                            let mut cur = h.clone();
                            for res in &stage.resnets {
                                cur = res.forward_nhwc(s_stage, &cur)?;
                            }
                            if let Some(ref up) = stage.upsampler {
                                cur = up.forward_nhwc(s_stage, &cur)?;
                            }
                            if let Some(ref dup) = stage.avg_shortcut {
                                let skip = dup_up_3d_lone_frame_nhwc(
                                    s_stage,
                                    &h,
                                    dup.in_channels,
                                    dup.out_channels,
                                    dup.factor_t,
                                    dup.factor_s,
                                )?;
                                nn::add_in_place(s_stage, &mut cur, &skip)?;
                            }
                            nn::copy_into(s_stage, &cur, s_dst)
                        })?
                        .with_layout(Layout::Nhwc);
                }

                let normed = dec.norm_out.forward_nhwc_silu(s, &h)?;
                let rgb_nhwc = dec.conv_out.forward_nhwc(s, &normed)?;
                let rgb_nchw = nn::to_layout(s, &rgb_nhwc, Layout::Nchw)?;
                nn::copy_into(s, &rgb_nchw, dst)
            })
        })?;
        Ok(out.with_layout(Layout::Nchw))
    }

    /// Reference NCHW-layout untiled decoder kept strictly for parity testing against the native
    /// `Layout::Nhwc` decoder path.
    #[cfg(test)]
    fn decode_nchw_reference_nchw_layout(&self, ctx: &StepCtx, z_nchw: &Tensor) -> Result<Tensor> {
        let (n, lat_h, lat_w) = self.validate_decode_input(z_nchw)?;
        let scale = self.config.spatial_scale_factor() as usize;
        let out_h = lat_h * scale;
        let out_w = lat_w * scale;
        let out_c = self.config.out_channels;
        let dtype = z_nchw.dtype();

        let out = self.decoder.with_pinned(ctx, |dec| {
            ctx.scoped_out([n, out_c, out_h, out_w], dtype, |s, dst| {
                let pq = dec.post_quant_conv.forward(s, z_nchw)?;
                let mut h = dec.conv_in.forward(s, &pq)?;
                h = dec.mid_block.forward(s, &h)?;

                for stage in &dec.up_blocks {
                    let (cur_h, cur_w) = (h.dim(2)?, h.dim(3)?);
                    let stage_out_c = stage
                        .upsampler
                        .as_ref()
                        .map(QwenImage21Upsampler::out_channels)
                        .unwrap_or_else(|| {
                            stage
                                .resnets
                                .last()
                                .map_or_else(|| h.dim(1).unwrap_or(0), QwenImage21ResidualBlock::out_channels)
                        });
                    let (next_h, next_w) = if stage.upsampler.is_some() {
                        (cur_h * 2, cur_w * 2)
                    } else {
                        (cur_h, cur_w)
                    };

                    h = s
                        .scoped_out([n, stage_out_c, next_h, next_w], dtype, |s_stage, s_dst| {
                            let mut cur = h.clone();
                            for res in &stage.resnets {
                                cur = res.forward(s_stage, &cur)?;
                            }
                            if let Some(ref up) = stage.upsampler {
                                cur = up.forward(s_stage, &cur)?;
                            }
                            if let Some(ref dup) = stage.avg_shortcut {
                                let skip = dup_up_3d_lone_frame(
                                    s_stage,
                                    &h,
                                    dup.in_channels,
                                    dup.out_channels,
                                    dup.factor_t,
                                    dup.factor_s,
                                )?;
                                nn::add_in_place(s_stage, &mut cur, &skip)?;
                            }
                            nn::copy_into(s_stage, &cur, s_dst)
                        })?
                        .with_layout(Layout::Nchw);
                }

                let normed = dec.norm_out.forward_nchw_silu(s, &h)?;
                let rgb = dec.conv_out.forward(s, &normed)?;
                nn::copy_into(s, &rgb, dst)
            })
        })?;
        Ok(out.with_layout(Layout::Nchw))
    }

    /// Exact halo row-strip tiled decoder over denormalized latents `[N, z_dim, H_lat, W_lat]` ->
    /// raw `[N, out_channels, H, W]` NCHW pixels.
    ///
    /// Executes every ResNet (`halo = 2, scale = 1`), upsampler (`halo = 1, scale = 2`),
    /// `avg_shortcut` (`halo = 0, scale = 2`, added in-place), and output head (`halo = 1, scale = 1`)
    /// in bounded row strips sized via [`VaeRowStripPlan`] + [`RowStripConfig`] with
    /// [`StepCtx::scoped_out`] scratch reclamation on every stage and strip.
    pub fn decode_nchw_row_strips(
        &self,
        ctx: &StepCtx,
        z_nchw: &Tensor,
        strip_cfg: &RowStripConfig,
    ) -> Result<Tensor> {
        let (n, lat_h, lat_w) = self.validate_decode_input(z_nchw)?;
        let scale = self.config.spatial_scale_factor() as usize;
        let out_h = lat_h * scale;
        let out_w = lat_w * scale;
        let out_c = self.config.out_channels;
        let dtype = z_nchw.dtype();

        // Build canonical VaeRowStripPlan when canvas matches Qwen-Image 2.1's 16× geometry.
        let plan = if self.config.variant == QwenImageVaeVariant::QwenImage21
            && scale == QWEN2_VAE_SCALE_FACTOR as usize
        {
            VaeRowStripPlan::for_canvas(out_w as u32, out_h as u32, strip_cfg.strip_budget_bytes)
                .ok()
        } else {
            None
        };

        let pick_strip_rows =
            |stage_name: &str, in_c: usize, out_ch: usize, in_h: usize, in_w: usize, sc: usize| {
                let mut rows = plan
                    .as_ref()
                    .and_then(|p| p.stages.iter().find(|st| st.name == stage_name))
                    .map(|st| (st.strip_rows as usize).min(in_h).max(1))
                    .unwrap_or_else(|| {
                        strip_cfg.strip_rows_for(in_c, out_ch, in_h, in_w, sc, dtype)
                    });
                if let Some(cap) = strip_cfg.max_strip_rows {
                    rows = rows.min(cap.max(1)).min(in_h).max(1);
                }
                rows
            };

        let out = self.decoder.with_pinned(ctx, |dec| {
            ctx.scoped_out([n, out_c, out_h, out_w], dtype, |s, dst| {
                let top_c = dec.conv_in.out_channels();
                // Stage canvases live in owned persistent buffers dropped immediately upon stage
                // transition, so at most 2 consecutive stage canvases are resident at once and the
                // LIFO bump scratch arena holds only O(one strip) intermediates.
                let mut x_nhwc = s
                    .alloc_persistent([n, lat_h, lat_w, top_c], dtype)?
                    .with_layout(Layout::Nhwc);
                s.scope(|s0| {
                    let z_nhwc = nn::to_layout(
                        s0,
                        &z_nchw.clone().with_layout(Layout::Nchw),
                        Layout::Nhwc,
                    )?;
                    let pq = dec.post_quant_conv.forward_nhwc(s0, &z_nhwc)?;
                    let cin_nhwc = dec.conv_in.forward_nhwc(s0, &pq)?;
                    nn::copy_into(s0, &cin_nhwc, &mut x_nhwc)
                })?;

                // mid_block.resnets[0] (halo = 2, scale = 1)
                let mid_rows = pick_strip_rows("mid_block", top_c, top_c, lat_h, lat_w, 1);
                x_nhwc = run_row_strips_nhwc_persistent(
                    s,
                    &x_nhwc,
                    top_c,
                    2,
                    1,
                    mid_rows,
                    |ss, strip| dec.mid_block.res0.forward_nhwc(ss, strip),
                )?;

                // mid_block.attentions[0] (global 2D self-attention at latent resolution, native NHWC)
                {
                    let mut next = s
                        .alloc_persistent([n, lat_h, lat_w, top_c], dtype)?
                        .with_layout(Layout::Nhwc);
                    s.scope(|sa| {
                        let yn = dec.mid_block.attn.forward_nhwc(sa, &x_nhwc)?;
                        nn::copy_into(sa, &yn, &mut next)
                    })?;
                    x_nhwc = next;
                }

                // mid_block.resnets[1] (halo = 2, scale = 1)
                x_nhwc = run_row_strips_nhwc_persistent(
                    s,
                    &x_nhwc,
                    top_c,
                    2,
                    1,
                    mid_rows,
                    |ss, strip| dec.mid_block.res1.forward_nhwc(ss, strip),
                )?;

                // up_blocks[0..N]: drop each previous stage canvas immediately after transitioning
                // so peak canvas residency is bounded to 2 consecutive stages (~3.6 GiB at 4MP)
                // and zero stage canvases accumulate in the outer bump scratch arena.
                let mut cur_h = lat_h;
                let mut cur_w = lat_w;
                for (stage_idx, stage) in dec.up_blocks.iter().enumerate() {
                    let stage_in_c = x_nhwc.dim(3)?;
                    let res_stage_name = format!("up_blocks.{stage_idx}.resnets");
                    let up_stage_name = format!("up_blocks.{stage_idx}.upsampler");

                    if let Some(ref up) = stage.upsampler {
                        let stage_out_c = up.out_channels();
                        let (next_h, next_w) = (cur_h * 2, cur_w * 2);

                        let first_res = &stage.resnets[0];
                        let first_out_c = first_res.out_channels();
                        let rows0 = pick_strip_rows(
                            &res_stage_name,
                            stage_in_c,
                            first_out_c,
                            cur_h,
                            cur_w,
                            1,
                        );
                        let mut cur = run_row_strips_nhwc_persistent(
                            s,
                            &x_nhwc,
                            first_out_c,
                            2,
                            1,
                            rows0,
                            |ss, strip| first_res.forward_nhwc(ss, strip),
                        )?;

                        // Keep `x_nhwc` only when `avg_shortcut` still needs it; drop early
                        // otherwise (non-residual RGB variant).
                        let shortcut_in = if stage.avg_shortcut.is_some() {
                            Some(x_nhwc)
                        } else {
                            drop(x_nhwc);
                            None
                        };

                        for res in stage.resnets.iter().skip(1) {
                            let in_c = cur.dim(3)?;
                            let res_out_c = res.out_channels();
                            let rows =
                                pick_strip_rows(&res_stage_name, in_c, res_out_c, cur_h, cur_w, 1);
                            cur = run_row_strips_nhwc_persistent(
                                s,
                                &cur,
                                res_out_c,
                                2,
                                1,
                                rows,
                                |ss, strip| res.forward_nhwc(ss, strip),
                            )?;
                        }

                        let mut next_stage = s
                            .alloc_persistent([n, next_h, next_w, stage_out_c], dtype)?
                            .with_layout(Layout::Nhwc);
                        let up_in_c = cur.dim(3)?;
                        let up_rows = pick_strip_rows(
                            &up_stage_name,
                            up_in_c,
                            stage_out_c,
                            cur_h,
                            cur_w,
                            2,
                        );
                        run_row_strips_nhwc_into(
                            s,
                            &cur,
                            &mut next_stage,
                            1,
                            2,
                            up_rows,
                            false,
                            |ss, strip| up.forward_nhwc(ss, strip),
                        )?;
                        // Free `cur` before adding `avg_shortcut`.
                        drop(cur);

                        if let (Some(sc_in), Some(dup)) =
                            (shortcut_in.as_ref(), stage.avg_shortcut.as_ref())
                        {
                            let sc_rows = pick_strip_rows(
                                &up_stage_name,
                                stage_in_c,
                                dup.out_channels,
                                cur_h,
                                cur_w,
                                2,
                            );
                            run_row_strips_nhwc_into(
                                s,
                                sc_in,
                                &mut next_stage,
                                0,
                                2,
                                sc_rows,
                                true,
                                |ss, strip| {
                                    dup_up_3d_lone_frame_nhwc(
                                        ss,
                                        strip,
                                        dup.in_channels,
                                        dup.out_channels,
                                        dup.factor_t,
                                        dup.factor_s,
                                    )
                                },
                            )?;
                        }
                        drop(shortcut_in);

                        x_nhwc = next_stage;
                        cur_h = next_h;
                        cur_w = next_w;
                    } else {
                        // Final stage (no upsampler, e.g. up_blocks.4 at full canvas):
                        // each resnet transitions to a fresh owned persistent buffer and drops
                        // the previous buffer immediately (2.42 -> 1.21 GiB freed before resnets.1).
                        for res in &stage.resnets {
                            let in_c = x_nhwc.dim(3)?;
                            let res_out_c = res.out_channels();
                            let rows =
                                pick_strip_rows(&res_stage_name, in_c, res_out_c, cur_h, cur_w, 1);
                            x_nhwc = run_row_strips_nhwc_persistent(
                                s,
                                &x_nhwc,
                                res_out_c,
                                2,
                                1,
                                rows,
                                |ss, strip| res.forward_nhwc(ss, strip),
                            )?;
                        }
                    }
                }

                // Output head: norm_out -> silu -> conv_out (halo = 1, scale = 1, native NHWC)
                let head_in_c = x_nhwc.dim(3)?;
                let head_rows = pick_strip_rows("conv_out", head_in_c, out_c, cur_h, cur_w, 1);
                let out_nhwc = run_row_strips_nhwc_persistent(
                    s,
                    &x_nhwc,
                    out_c,
                    1,
                    1,
                    head_rows,
                    |ss, strip| {
                        let normed = dec.norm_out.forward_nhwc_silu(ss, strip)?;
                        dec.conv_out.forward_nhwc(ss, &normed)
                    },
                )?;
                drop(x_nhwc);

                s.scope(|s_head| {
                    let out_nchw = nn::to_layout(s_head, &out_nhwc, Layout::Nchw)?;
                    nn::copy_into(s_head, &out_nchw, dst)
                })
            })
        })?;
        Ok(out.with_layout(Layout::Nchw))
    }

    /// Unpack DiT latents `[N, (H/scale)*(W/scale), z_dim]`, denormalize (`z * std + mean`),
    /// and decode to `[N, out_channels, H, W]` NCHW pixels (row-strip tiled when `strip_cfg` is
    /// `Some`, untiled when `None`).
    pub fn unpack_and_decode(
        &self,
        ctx: &StepCtx,
        packed_latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<Tensor> {
        self.config.validate_dtype(packed_latents.dtype())?;
        let scale = self.config.spatial_scale_factor();
        if width == 0
            || height == 0
            || !width.is_multiple_of(scale)
            || !height.is_multiple_of(scale)
        {
            return Err(Error::Config(format!(
                "unpack_and_decode canvas ({width}x{height}) must be non-zero multiples of {scale}"
            )));
        }
        let lat_h = (height / scale) as usize;
        let lat_w = (width / scale) as usize;
        let n = packed_latents.dim(0)?;
        let out_c = self.config.out_channels;
        let dtype = packed_latents.dtype();

        let out = ctx.scoped_out([n, out_c, height as usize, width as usize], dtype, |s, dst| {
            let unpacked =
                unpack_latents(s, packed_latents, lat_h, lat_w)?;
            let denorm = denormalize_latents_nchw(
                s,
                &unpacked,
                &self.config.latents_mean,
                &self.config.latents_std,
            )
            ?;
            let decoded = match strip_cfg {
                Some(cfg) => self
                    .decode_nchw_row_strips(s, &denorm, cfg)
                    ?,
                None => self
                    .decode_nchw(s, &denorm)
                    ?,
            };
            nn::copy_into(s, &decoded, dst)
        })?;
        Ok(out.with_layout(Layout::Nchw))
    }

    /// Full DiT-to-image decode: unpack -> denormalize -> decode -> integrity gate -> alpha snap.
    pub fn unpack_and_decode_image(
        &self,
        ctx: &StepCtx,
        packed_latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<DecodedImage> {
        ctx.scope(|s| {
            let decoded = self.unpack_and_decode(s, packed_latents, width, height, strip_cfg)?;
            postprocess_decoded_tensor(s, &decoded)
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::QuantLane;
    use strassen::ctx::StepCtx;
    use strassen::tensor::DType;
    use strassen::weights::WeightLoader;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as FsTensor};

    use super::*;

    fn parse_family_vae_keys(json_str: &str) -> (String, BTreeMap<String, Vec<u64>>) {
        let root: serde_json::Value = serde_json::from_str(json_str).expect("valid family json");
        let vae = &root["components"]["vae"];
        let class_name = vae["class"].as_str().expect("vae class").to_owned();
        let mut map = BTreeMap::new();
        for entry in vae["keys"].as_array().expect("vae keys") {
            let pair = entry.as_array().expect("key/shape pair");
            let name = pair[0].as_str().expect("key string").to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|v| v.as_u64().expect("dim u64"))
                .collect();
            map.insert(name, shape);
        }
        (class_name, map)
    }

    /// Tiny residual RGBA config exercising all 4 `AvgDown3D` / `DupUp3D` shortcut regimes
    /// (`ft=1/fs=2`, `ft=2/fs=2` channel-double/halve, `ft=1/fs=2` channel-halve, `ft=1/fs=1`).
    fn tiny_qwen21_config() -> QwenImage21VaeConfig {
        QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            // 3 stages (2 spatial 2× steps -> 4× total):
            // enc dims: [4, 4, 8, 8], temp_down: [false, true]
            //   down_blocks.0: 4->4 (ft=1, fs=2)
            //   down_blocks.1: 4->8 (ft=2, fs=2)
            //   down_blocks.2: 8->8 (ft=1, fs=1)
            // dec dims: [8, 8, 8, 4], temp_up: [true, false]
            //   up_blocks.0: 8->8 (ft=2, fs=2) -> DupUp3D fast path 1
            //   up_blocks.1: 8->4 (ft=1, fs=2) -> DupUp3D fast path 3 (row-interleaved channels!)
            //   up_blocks.2: 4->4 (no upsampler)
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.5, 2.0, 0.8, 1.2],
        }
    }

    /// Tiny 4-stage residual config that ALSO exercises `DupUp3D` fast path 2 (`in_c = 2*out_c,
    /// ft = 2, fs = 2`, odd-channel selection) just like canonical `up_blocks.2`.
    fn tiny_qwen21_4stage_config() -> QwenImage21VaeConfig {
        QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 4,
            base_dim: 2,
            decoder_base_dim: 2,
            // enc dims: [2, 2, 4, 8, 8], temp_down: [false, true, true]
            // dec dims: [8, 8, 8, 4, 2], temp_up: [true, true, false]
            //   up_blocks.0: 8->8 (ft=2, fs=2) -> fast path 1
            //   up_blocks.1: 8->4 (ft=2, fs=2) -> fast path 2 (odd channels!)
            //   up_blocks.2: 4->2 (ft=1, fs=2) -> fast path 3 (even/odd row interleave!)
            //   up_blocks.3: 2->2 (no upsampler)
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true, true],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.25, -0.5, 0.75, -0.1],
            latents_std: vec![1.2, 1.8, 2.2, 0.9],
        }
    }

    #[test]
    fn manifest_bijection_238_tensors_matches_qwen_image_2_family_100_percent() {
        let (class_name, canonical) =
            parse_family_vae_keys(include_str!("../../../tensorfs-tools/families/qwen-image-2.json"));
        assert_eq!(class_name, "AutoencoderKLQwenImage21");
        assert_eq!(canonical.len(), QWEN2_EXPECTED_VAE_TENSORS);

        let expected = QwenImage21Vae::expected_tensors(QwenImage21VaeConfig::qwen_image_21())
            .expect("canonical 238-tensor manifest");
        assert_eq!(expected.len(), QWEN2_EXPECTED_VAE_TENSORS);
        let rust_map: BTreeMap<String, Vec<u64>> =
            expected.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(rust_map.len(), QWEN2_EXPECTED_VAE_TENSORS);
        assert_eq!(rust_map, canonical);

        // Also verify Config::from_component round-trips canonical AutoencoderKLQwenImage21.
        let comp = Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.41.0", "AutoencoderKLQwenImage21"),
            config: Config::new(),
            tensors: canonical
                .iter()
                .map(|(k, s)| FsTensor {
                    key: k.clone(),
                    dtype: Dtype::BF16,
                    shape: s.clone(),
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 0,
                    }),
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let inferred = QwenImage21VaeConfig::from_component(&comp).unwrap();
        assert_eq!(inferred, QwenImage21VaeConfig::qwen_image_21());
    }

    #[test]
    fn manifest_bijection_194_tensors_matches_krea_2_rgb_qwen_image_vae() {
        let (class_name, canonical) =
            parse_family_vae_keys(include_str!("../../../tensorfs-tools/families/krea-2.json"));
        assert_eq!(class_name, "AutoencoderKLQwenImage");
        assert_eq!(canonical.len(), QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS);

        let expected = QwenImage21Vae::expected_tensors(QwenImage21VaeConfig::qwen_image_rgb())
            .expect("canonical 194-tensor RGB manifest");
        assert_eq!(expected.len(), QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS);
        let rust_map: BTreeMap<String, Vec<u64>> =
            expected.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(rust_map.len(), QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS);
        assert_eq!(rust_map, canonical);
    }

    #[test]
    fn fp16_is_loudly_refused_everywhere() {
        assert!(validate_vae_dtype(DType::Bf16).is_ok());
        assert!(validate_vae_dtype(DType::F32).is_ok());
        let err = validate_vae_dtype(DType::Fp16).unwrap_err();
        assert!(
            err.to_string().contains("Fp16") && err.to_string().contains("3.7e6"),
            "unexpected error: {err}"
        );

        let cfg = tiny_qwen21_config();
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 7);
        let vae = QwenImage21Vae::load(cfg, &loader).unwrap();
        let ctx = StepCtx::new(16 * 1024 * 1024);

        let fp16_pixels = ctx.alloc([1, 4, 8, 8], DType::Fp16).unwrap();
        let fp16_latents = ctx.alloc([1, 4, 2, 2], DType::Fp16).unwrap();
        let fp16_packed = ctx.alloc([1, 4, 4], DType::Fp16).unwrap();

        assert!(vae.encode_moments_nchw(&ctx, &fp16_pixels).is_err());
        assert!(vae.encode_nchw(&ctx, &fp16_pixels).is_err());
        assert!(vae.encode_and_pack(&ctx, &fp16_pixels).is_err());
        assert!(vae.decode_nchw(&ctx, &fp16_latents).is_err());
        assert!(
            vae.decode_nchw_row_strips(&ctx, &fp16_latents, &RowStripConfig::default())
                .is_err()
        );
        assert!(vae.unpack_and_decode(&ctx, &fp16_packed, 8, 8, None).is_err());
    }

    /// Reference PyTorch/Diffusers `QwenImage21AvgDown3D` (`T = 1`) for direct parity testing.
    #[allow(clippy::too_many_arguments)]
    fn ref_avg_down_3d(
        x: &[f32],
        n: usize,
        in_c: usize,
        h: usize,
        w: usize,
        out_c: usize,
        ft: usize,
        fs: usize,
    ) -> Vec<f32> {
        let factor = ft * fs * fs;
        let group_size = (in_c * factor) / out_c;
        let pad_t = (ft - 1) % ft;
        let (oh, ow) = (h / fs, w / fs);
        let mut out = vec![0.0_f32; n * out_c * oh * ow];
        for bi in 0..n {
            for oc in 0..out_c {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut sum = 0.0_f32;
                        for g in 0..group_size {
                            let flat = oc * group_size + g;
                            let ic = flat / factor;
                            let rem = flat % factor;
                            let dt = rem / (fs * fs);
                            let s_rem = rem % (fs * fs);
                            let dh = s_rem / fs;
                            let dw = s_rem % fs;
                            if dt == pad_t {
                                sum += x[((bi * in_c + ic) * h + (oy * fs + dh)) * w
                                    + (ox * fs + dw)];
                            }
                        }
                        out[((bi * out_c + oc) * oh + oy) * ow + ox] = sum / (group_size as f32);
                    }
                }
            }
        }
        out
    }

    /// Reference PyTorch/Diffusers `QwenImage21DupUp3D` (`T = 1, first_chunk = true`) for parity.
    #[allow(clippy::too_many_arguments)]
    fn ref_dup_up_3d(
        x: &[f32],
        n: usize,
        in_c: usize,
        h: usize,
        w: usize,
        out_c: usize,
        ft: usize,
        fs: usize,
    ) -> Vec<f32> {
        let factor = ft * fs * fs;
        let repeats = (out_c * factor) / in_c;
        let dt = ft - 1;
        let (oh, ow) = (h * fs, w * fs);
        let mut out = vec![0.0_f32; n * out_c * oh * ow];
        for bi in 0..n {
            for oc in 0..out_c {
                for dh in 0..fs {
                    for dw in 0..fs {
                        let k = ((oc * ft + dt) * fs + dh) * fs + dw;
                        let ic = k / repeats;
                        for iy in 0..h {
                            for ix in 0..w {
                                out[((bi * out_c + oc) * oh + (iy * fs + dh)) * ow
                                    + (ix * fs + dw)] = x[((bi * in_c + ic) * h + iy) * w + ix];
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn avg_shortcut_down_and_dup_up_match_diffusers_bit_for_bit() {
        let ctx = StepCtx::new(32 * 1024 * 1024);

        // Cover every canonical encoder AvgDown3D regime:
        // (in_c, out_c, ft, fs, h, w)
        for &(in_c, out_c, ft, fs, h, w) in &[
            (6, 6, 1, 2, 8, 6),   // down_blocks.0: pure 2×2 avg pool
            (4, 8, 2, 2, 8, 6),   // down_blocks.1..3: pad_t=1 zero-interleaved 2×2 avg pool
            (8, 8, 1, 1, 4, 4),   // down_blocks.4: identity
            (8, 4, 1, 2, 4, 4),   // general fallback
        ] {
            let n = 2usize;
            let data: Vec<f32> = (0..n * in_c * h * w)
                .map(|i| ((i as f32 * 0.37).sin()) * 3.0 - 0.5)
                .collect();
            let x = ctx.from_host_f32(&data, [n, in_c, h, w]).unwrap();
            let got = avg_down_3d_lone_frame(&ctx, &x, in_c, out_c, ft, fs).unwrap();
            let got_f32 = ctx.to_host_f32(&got).unwrap();
            let expected = ref_avg_down_3d(&data, n, in_c, h, w, out_c, ft, fs);
            assert_eq!(got.shape(), &[n, out_c, h / fs, w / fs]);
            assert_eq!(got_f32.len(), expected.len());
            for (idx, (&a, &b)) in got_f32.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "AvgDown3D ({in_c}->{out_c}, ft={ft}, fs={fs}) mismatch at {idx}: got={a}, ref={b}"
                );
            }
        }

        // Cover every canonical decoder DupUp3D regime:
        for &(in_c, out_c, ft, fs, h, w) in &[
            (6, 6, 2, 2, 4, 5),   // up_blocks.0, 1: 2× nearest spatial repeat
            (8, 4, 2, 2, 4, 5),   // up_blocks.2: odd-channel select + 2× nearest
            (8, 4, 1, 2, 4, 5),   // up_blocks.3: even/odd channel row-interleaved + 2× width
            (4, 2, 1, 2, 3, 4),   // up_blocks.3 tiny
            (4, 8, 2, 2, 3, 3),   // general fallback
        ] {
            let n = 2usize;
            let data: Vec<f32> = (0..n * in_c * h * w)
                .map(|i| (i as f32) * 0.125 - 1.5)
                .collect();
            let x = ctx.from_host_f32(&data, [n, in_c, h, w]).unwrap();
            let got = dup_up_3d_lone_frame(&ctx, &x, in_c, out_c, ft, fs).unwrap();
            let got_f32 = ctx.to_host_f32(&got).unwrap();
            let expected = ref_dup_up_3d(&data, n, in_c, h, w, out_c, ft, fs);
            assert_eq!(got.shape(), &[n, out_c, h * fs, w * fs]);
            assert_eq!(got_f32.len(), expected.len());
            for (idx, (&a, &b)) in got_f32.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "DupUp3D ({in_c}->{out_c}, ft={ft}, fs={fs}) mismatch at {idx}: got={a}, ref={b}"
                );
            }
        }
    }

    #[test]
    fn channel_rms_norm_matches_diffusers_normalize_scale_gamma() {
        let ctx = StepCtx::new(8 * 1024 * 1024);
        let c = 4usize;
        let gamma_vals = [1.5_f32, 0.75, -0.5, 2.0];
        let gamma_bf16 = ctx
            .to_host_bytes(&ctx.from_host_f32_as_bf16(&gamma_vals, [c]).unwrap())
            .unwrap();
        let mut host_map = BTreeMap::new();
        host_map.insert("norm.gamma".to_owned(), gamma_bf16);
        let loader = WeightLoader::from_host_bytes_map(host_map, 1);
        let norm = QwenImage21RmsNorm::load(&loader.pp("norm"), c, false, QWEN2_VAE_RMS_NORM_EPS)
            .unwrap();

        // Pixel (0,0) non-zero, pixel (0,1) all-zero to test zero-vector stability.
        let x_data = vec![
            3.0_f32, 0.0, // c=0
            4.0, 0.0, // c=1
            0.0, 0.0, // c=2
            0.0, 0.0, // c=3
        ];
        let x = ctx.from_host_f32(&x_data, [1, c, 1, 2]).unwrap();
        let y_nhwc = norm.forward_nhwc(&ctx, &x).unwrap();
        let y = ctx.to_host_f32(&y_nhwc).unwrap();

        // Pixel 0: ||x||_2 = 5, sqrt(4) = 2 -> normalized*scale = [1.2, 1.6, 0, 0] -> * gamma = [1.8, 1.2, 0, 0]
        assert!((y[0] - 1.8).abs() < 1e-3, "got {}", y[0]);
        assert!((y[1] - 1.2).abs() < 1e-3, "got {}", y[1]);
        assert!(y[2].abs() < 1e-6);
        assert!(y[3].abs() < 1e-6);
        // Pixel 1 (all zero): finite zeros
        for &v in &y[4..8] {
            assert!(v.is_finite() && v.abs() < 1e-6, "got {v}");
        }
    }

    #[test]
    fn tiny_encoder_and_untiled_vs_row_strip_tiled_decoder_parity() {
        for (label, cfg, lat_h, lat_w) in [
            ("3stage-4x", tiny_qwen21_config(), 7usize, 5usize),
            ("4stage-8x", tiny_qwen21_4stage_config(), 5usize, 4usize),
        ] {
            let loader = WeightLoader::synthetic(QuantLane::Bf16, 42);
            let vae = QwenImage21Vae::load(cfg.clone(), &loader).unwrap();
            let ctx = StepCtx::new(64 * 1024 * 1024);
            let scale = cfg.spatial_scale_factor() as usize;
            let (img_h, img_w) = (lat_h * scale, lat_w * scale);

            // 1. Test encoder -> pack -> unpack -> denormalize round-trip (F32).
            let pix_data: Vec<f32> = (0..4 * img_h * img_w)
                .map(|i| ((i as f32 * 0.19).sin()) * 0.9)
                .collect();
            let pix_f32 = ctx.from_host_f32(&pix_data, [1, 4, img_h, img_w]).unwrap();
            let packed = vae.encode_and_pack(&ctx, &pix_f32).unwrap();
            assert_eq!(packed.shape(), &[1, lat_h * lat_w, cfg.z_dim]);
            let packed_vals = ctx.to_host_f32(&packed).unwrap();
            assert!(
                packed_vals.iter().all(|v| v.is_finite()),
                "{label}: non-finite encoder output"
            );

            // 2. Test untiled vs multi-strip row-tiled decoder parity across strip caps 1, 2, 3!
            //    Every single stage is forced into multiple overlapping-halo strips, proving
            //    halo=2 (resnets), halo=1/scale=2 (upsamplers), halo=0/scale=2 (avg_shortcut),
            //    and halo=1 (norm_out+conv_out) stitch identically to untiled decoding!
            let z_data: Vec<f32> = (0..cfg.z_dim * lat_h * lat_w)
                .map(|i| ((i as f32 * 0.31 + 0.7).cos()) * 0.5)
                .collect();
            let z_f32 = ctx.from_host_f32(&z_data, [1, cfg.z_dim, lat_h, lat_w]).unwrap();
            let untiled = vae.decode_nchw(&ctx, &z_f32).unwrap();
            assert_eq!(untiled.shape(), &[1, 4, img_h, img_w]);
            let untiled_vals = ctx.to_host_f32(&untiled).unwrap();
            assert!(untiled_vals.iter().all(|v| v.is_finite()));

            for max_rows in [1usize, 2, 3] {
                let strip_cfg = RowStripConfig::default().with_max_strip_rows(max_rows);
                let tiled = vae
                    .decode_nchw_row_strips(&ctx, &z_f32, &strip_cfg)
                    .unwrap();
                assert_eq!(tiled.shape(), untiled.shape());
                let tiled_vals = ctx.to_host_f32(&tiled).unwrap();
                let max_diff = untiled_vals
                    .iter()
                    .zip(tiled_vals.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "{label} F32 max_strip_rows={max_rows}: untiled vs tiled max_diff={max_diff}"
                );
            }

            // 3. Also test BF16 untiled vs row-strip tiled parity (matching production CUDA dtype).
            let z_bf16 = ctx
                .from_host_f32_as_bf16(&z_data, [1, cfg.z_dim, lat_h, lat_w])
                .unwrap();
            let untiled_bf16 = vae.decode_nchw(&ctx, &z_bf16).unwrap();
            let tiled_bf16 = vae
                .decode_nchw_row_strips(&ctx, &z_bf16, &RowStripConfig::default().with_max_strip_rows(2))
                .unwrap();
            let u_b = ctx.to_host_f32(&untiled_bf16).unwrap();
            let t_b = ctx.to_host_f32(&tiled_bf16).unwrap();
            let max_diff_bf16 = u_b
                .iter()
                .zip(t_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff_bf16 == 0.0,
                "{label} BF16 untiled vs row-strip tiled should be bit-identical on CPU, got max_diff={max_diff_bf16}"
            );

            // 4. End-to-end unpack_and_decode_image produces valid finite pixels.
            let img = vae
                .unpack_and_decode_image(
                    &ctx,
                    &packed,
                    img_w as u32,
                    img_h as u32,
                    Some(&RowStripConfig::default().with_max_strip_rows(2)),
                )
                .unwrap();
            assert_eq!(img.width, img_w as u32);
            assert_eq!(img.height, img_h as u32);
            let bpp = match img.format {
                PixelFormat::Rgb8 => 3,
                PixelFormat::Rgba8 => 4,
            };
            assert_eq!(img.data.len(), img_h * img_w * bpp);
        }
    }

    #[test]
    fn rgba_alpha_snap_opaque_rgb_drop_and_nan_integrity_gate() {
        let (h, w) = (10usize, 100usize);
        let hw = h * w; // 1000 pixels -> threshold > 0.001 means > 1 transparent pixel.

        // 1. Opaque canvas (1 pixel with alpha=0 -> fraction = 0.001 == threshold, NOT > 0.001;
        //    plus stray alpha 230/252 on opaque subject) -> MUST drop alpha and emit RGB8!
        let mut opaque = vec![0.0_f32; 4 * hw];
        for i in 0..hw {
            opaque[i] = 1.0; // R = 255
            opaque[hw + i] = -1.0; // G = 0
            opaque[2 * hw + i] = 0.0; // B = 128
            opaque[3 * hw + i] = 1.0; // A = 255
        }
        opaque[3 * hw] = -1.0; // single transparent pixel: 1/1000 == 0.001 (not > 0.001)
        opaque[3 * hw + 1] = 0.8; // stray alpha ~230
        let img_rgb = postprocess_decoded_nchw_f32(&opaque, 4, h, w).unwrap();
        assert_eq!(img_rgb.format, PixelFormat::Rgb8);
        assert_eq!(img_rgb.data.len(), hw * 3);
        assert_eq!(&img_rgb.data[0..3], &[255, 0, 128]);

        // 2. Transparent canvas (2 pixels < 0.5 -> 0.002 > 0.001) -> MUST emit RGBA8 with
        //    alpha <= 4 snapped to 0, alpha >= 251 snapped to 255, and mid-range preserved!
        let mut trans = vec![0.0_f32; 4 * hw];
        for i in 0..hw {
            trans[i] = 0.5;
            trans[hw + i] = -0.5;
            trans[2 * hw + i] = 0.0;
            trans[3 * hw + i] = 1.0;
        }
        // Helper: exact float in [-1, 1] that quantizes to target u8 `q`.
        let u8_to_f32 = |q: u8| (f32::from(q) / 255.0) * 2.0 - 1.0;
        let a_base = 3 * hw;
        trans[a_base] = u8_to_f32(4);       // <= 4 -> snap to 0
        trans[a_base + 1] = u8_to_f32(2);   // <= 4 -> snap to 0
        trans[a_base + 2] = u8_to_f32(5);   // stays 5
        trans[a_base + 3] = u8_to_f32(128); // stays 128
        trans[a_base + 4] = u8_to_f32(250); // stays 250
        trans[a_base + 5] = u8_to_f32(251); // >= 251 -> snap to 255
        trans[a_base + 6] = u8_to_f32(254); // >= 251 -> snap to 255
        let img_rgba = postprocess_decoded_nchw_f32(&trans, 4, h, w).unwrap();
        assert_eq!(img_rgba.format, PixelFormat::Rgba8);
        assert_eq!(img_rgba.data.len(), hw * 4);
        let alpha_at = |px: usize| img_rgba.data[px * 4 + 3];
        assert_eq!(alpha_at(0), 0);
        assert_eq!(alpha_at(1), 0);
        assert_eq!(alpha_at(2), 5);
        assert_eq!(alpha_at(3), 128);
        assert_eq!(alpha_at(4), 250);
        assert_eq!(alpha_at(5), 255);
        assert_eq!(alpha_at(6), 255);

        // 3. NaN & Inf integrity gate: MUST fail loudly with OutputIntegrity (`output_integrity`).
        let mut with_nan = opaque.clone();
        with_nan[hw + 17] = f32::NAN;
        let err_nan = postprocess_decoded_nchw_f32(&with_nan, 4, h, w).unwrap_err();
        assert!(
            matches!(err_nan, Error::Kernel(_))
                && err_nan.to_string().contains("output_integrity"),
            "unexpected NaN error: {err_nan}"
        );

        let mut with_inf = opaque;
        with_inf[3 * hw + 5] = f32::INFINITY;
        let err_inf = postprocess_decoded_nchw_f32(&with_inf, 4, h, w).unwrap_err();
        assert!(
            matches!(err_inf, Error::Kernel(_))
                && err_inf.to_string().contains("output_integrity"),
            "unexpected Inf error: {err_inf}"
        );
    }

    fn reference_bf16(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
        preprocess_rgba8_to_nchw_f32(rgba, width, height)
            .unwrap()
            .into_iter()
            .flat_map(|v| strassen::diffusion::f32_to_bf16_bits(v).to_le_bytes())
            .collect()
    }

    #[test]
    fn planar_bf16_matches_fp32_preprocessing_at_every_channel_level() {
        use crate::media::{SourceImage, source_image_to_rgba_bf16_chw};
        use strassen_media::image::{rgb8_to_rgba8, rgba8_to_rgb8};

        let rgba = (0..=255u8)
            .flat_map(|i| [i, i.wrapping_add(83), 255 - i, i.rotate_left(3)])
            .collect();
        let image = SourceImage::rgba8(32, 8, rgba).unwrap();
        let rgb = SourceImage::rgb8(32, 8, rgba8_to_rgb8(&image.pixels)).unwrap();
        assert_eq!(
            source_image_to_rgba_bf16_chw(&image).unwrap(),
            reference_bf16(&image.pixels, 32, 8),
        );
        assert_eq!(
            source_image_to_rgba_bf16_chw(&rgb).unwrap(),
            reference_bf16(&rgb8_to_rgba8(&rgb.pixels), 32, 8),
        );
    }

    #[test]
    fn planar_bf16_keeps_translucent_reference_edges_separate_from_white_text_input() {
        use crate::media::{SourceImage, source_image_to_rgba_bf16_chw};
        use strassen_media::image::composite_rgba8_over_white;
        use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};

        let source: Vec<_> = (0..72 * 48)
            .flat_map(|i| match i % 72 {
                0..24 => [255, 0, 127, 0],
                24..40 => [20, 150, 190, ((i % 72 - 24) * 16) as u8],
                _ => [111, 43, 2, 255],
            })
            .collect();
        let rounding = RoundingMode::TiesToEven;
        let rgba = resize_cover_crop_rgba8(&source, 72, 48, 32, 32, rounding).unwrap();
        let vlm = resize_cover_crop_rgb8(
            &composite_rgba8_over_white(&source), 72, 48, 32, 32, rounding,
        ).unwrap();
        let image = SourceImage::rgba8(32, 32, rgba).unwrap();
        let rgb = SourceImage::rgb8(32, 32, vlm).unwrap();
        assert!(image.pixels.chunks_exact(4).any(|p| (1..255).contains(&p[3])));
        assert_ne!(composite_rgba8_over_white(&image.pixels), rgb.pixels);
        let encoded = source_image_to_rgba_bf16_chw(&image).unwrap();
        assert_eq!(encoded, reference_bf16(&image.pixels, 32, 32));
        assert_ne!(encoded, source_image_to_rgba_bf16_chw(&rgb).unwrap());
    }

    #[test]
    fn planar_bf16_rejects_invalid_sources_before_allocating() {
        use crate::media::{SourceImage, source_image_to_rgba_bf16_chw};
        for (width, height, channels) in [
            (1, 1, 2), (0, 1, 3), (2, 2, 4), (usize::MAX, 2, 4), (usize::MAX, 1, 3),
        ] {
            let invalid = SourceImage { width, height, channels, pixels: vec![1, 2, 3, 4] };
            assert!(matches!(source_image_to_rgba_bf16_chw(&invalid), Err(Error::Config(_))));
        }
    }

    #[test]
    fn preprocess_rgba8_and_pack_unpack_normalize_round_trip() {
        let rgba = [0u8, 128, 255, 255, 255, 0, 128, 0];
        let nchw = preprocess_rgba8_to_nchw_f32(&rgba, 2, 1).unwrap();
        assert_eq!(nchw.len(), 8);
        assert!((nchw[0] - (-1.0)).abs() < 1e-6);
        assert!((nchw[1] - 1.0).abs() < 1e-6);
        assert!((nchw[6] - 1.0).abs() < 1e-6);
        assert!((nchw[7] - (-1.0)).abs() < 1e-6);

        let ctx = StepCtx::new(8 * 1024 * 1024);
        let z_vals: Vec<f32> = (0..4 * 3 * 2).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let z = ctx.from_host_f32(&z_vals, [1, 4, 3, 2]).unwrap();
        let mean = [0.5_f32, -1.0, 2.0, -0.25];
        let std = [2.0_f32, 3.5, 1.25, 4.0];

        let norm = normalize_latents_nchw(&ctx, &z, &mean, &std).unwrap();
        let packed = pack_latents(&ctx, &norm).unwrap();
        assert_eq!(packed.shape(), &[1, 6, 4]);
        let unpacked = unpack_latents(&ctx, &packed, 3, 2).unwrap();
        let restored = denormalize_latents_nchw(&ctx, &unpacked, &mean, &std).unwrap();
        let restored_vals = ctx.to_host_f32(&restored).unwrap();
        for (a, b) in z_vals.iter().zip(restored_vals.iter()) {
            assert!((a - b).abs() < 1e-4, "round-trip mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn batch2_and_non_residual_3d_rgb_variant_untiled_vs_row_strip_parity() {
        // 1. Batch = 2 residual RGBA parity (exercises multi-batch strip extraction/write & encode).
        let cfg_b2 = tiny_qwen21_config();
        let loader_b2 = WeightLoader::synthetic(QuantLane::Bf16, 99);
        let vae_b2 = QwenImage21Vae::load(cfg_b2.clone(), &loader_b2).unwrap();
        let ctx = StepCtx::new(64 * 1024 * 1024);
        let (lat_h, lat_w) = (5usize, 4usize);
        let scale = cfg_b2.spatial_scale_factor() as usize;
        let pix_b2: Vec<f32> = (0..2 * 4 * (lat_h * scale) * (lat_w * scale))
            .map(|i| ((i as f32 * 0.23).sin()) * 0.8)
            .collect();
        let x_b2 = ctx
            .from_host_f32(&pix_b2, [2, 4, lat_h * scale, lat_w * scale])
            .unwrap();
        let enc_b2 = vae_b2.encode_and_pack(&ctx, &x_b2).unwrap();
        assert_eq!(enc_b2.shape(), &[2, lat_h * lat_w, cfg_b2.z_dim]);

        let z_b2: Vec<f32> = (0..2 * cfg_b2.z_dim * lat_h * lat_w)
            .map(|i| ((i as f32 * 0.17).cos()) * 0.4)
            .collect();
        let zt_b2 = ctx
            .from_host_f32(&z_b2, [2, cfg_b2.z_dim, lat_h, lat_w])
            .unwrap();
        let u_b2 = ctx
            .to_host_f32(&vae_b2.decode_nchw(&ctx, &zt_b2).unwrap())
            .unwrap();
        let t_b2 = ctx
            .to_host_f32(
                &vae_b2
                    .decode_nchw_row_strips(
                        &ctx,
                        &zt_b2,
                        &RowStripConfig::default().with_max_strip_rows(2),
                    )
                    .unwrap(),
            )
            .unwrap();
        let diff_b2 = u_b2
            .iter()
            .zip(t_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff_b2 < 1e-4, "batch=2 untiled vs row-strip max_diff={diff_b2}");

        // 2. Tiny non-residual 5D-causal RGB AutoencoderKLQwenImage variant (krea-2 architecture).
        let cfg_rgb = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let loader_rgb = WeightLoader::synthetic(QuantLane::Bf16, 123);
        let vae_rgb = QwenImage21Vae::load(cfg_rgb.clone(), &loader_rgb).unwrap();
        let pix_rgb: Vec<f32> = (0..3 * 16 * 12)
            .map(|i| ((i as f32 * 0.29).sin()) * 0.7)
            .collect();
        let x_rgb = ctx.from_host_f32(&pix_rgb, [1, 3, 16, 12]).unwrap();
        let z_enc = vae_rgb.encode_nchw(&ctx, &x_rgb).unwrap();
        assert_eq!(z_enc.shape(), &[1, 4, 4, 3]);
        let u_rgb = ctx
            .to_host_f32(&vae_rgb.decode_nchw(&ctx, &z_enc).unwrap())
            .unwrap();
        let t_rgb = ctx
            .to_host_f32(
                &vae_rgb
                    .decode_nchw_row_strips(
                        &ctx,
                        &z_enc,
                        &RowStripConfig::default().with_max_strip_rows(2),
                    )
                    .unwrap(),
            )
            .unwrap();
        let diff_rgb = u_rgb
            .iter()
            .zip(t_rgb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_rgb < 1e-4,
            "non-residual 5D-causal RGB untiled vs row-strip max_diff={diff_rgb}"
        );
    }

    #[test]
    fn krea2_rgb_mid_attn_dim_384_routes_to_tiled_gemm_sdpa_on_cuda() {
        // Krea-2's 8× QwenImageRgb VAE has c = head_dim = 384 (> 256 cuDNN/MMA limit, <= 512),
        // which previously fell back to `StrassenFlashScalar`. Verify CUDA BF16 routes c=384
        // (and 768/1152) to `single_head_sdpa_large_dim` (tiled cuBLASLt + row_softmax_bf16),
        // while keeping d <= 256 on fast flash attention and CPU on reference `Attention`.
        for (is_cuda, has_row_softmax, dtype, dim, expected) in [
            (true, true, DType::Bf16, 384, true),
            (true, true, DType::Bf16, 512, true),
            (true, true, DType::Bf16, 768, true),
            (true, false, DType::Bf16, 768, true),
            (true, false, DType::Bf16, 384, false),
            (true, true, DType::Bf16, 256, false),
            (true, true, DType::Bf16, 128, false),
            (false, true, DType::Bf16, 384, false),
        ] {
            assert_eq!(
                should_use_tiled_single_head_sdpa(is_cuda, has_row_softmax, dtype, dim),
                expected,
                "is_cuda={is_cuda}, has_row_softmax={has_row_softmax}, dtype={dtype}, dim={dim}"
            );
        }

        // Numerical BF16 parity at Krea-2's exact c = 384 head_dim.
        let ctx = StepCtx::new(16 * 1024 * 1024);
        let (n, seq, dim) = (1usize, 9usize, 384usize);
        let q_v: Vec<f32> = (0..n * seq * dim)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.5)
            .collect();
        let k_v: Vec<f32> = (0..n * seq * dim)
            .map(|i| ((i as f32 * 0.023 + 0.4).cos()) * 0.5)
            .collect();
        let v_v: Vec<f32> = (0..n * seq * dim)
            .map(|i| ((i as f32 * 0.011 - 0.2).sin()) * 0.8)
            .collect();
        let q = ctx.from_host_f32_as_bf16(&q_v, [n, seq, 1, dim]).unwrap();
        let k = ctx.from_host_f32_as_bf16(&k_v, [n, seq, 1, dim]).unwrap();
        let v = ctx.from_host_f32_as_bf16(&v_v, [n, seq, 1, dim]).unwrap();
        let ref_bf16 = Attention::new(1, dim)
            .forward(
                &ctx,
                &q,
                &k,
                &v,
                AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
            )
            .unwrap();
        let mut got_bf16 = ctx.alloc([n, seq, 1, dim], DType::Bf16).unwrap();
        single_head_sdpa_large_dim(&ctx, &q, &k, &v, &mut got_bf16).unwrap();
        let max_diff = ctx
            .to_host_f32(&ref_bf16)
            .unwrap()
            .into_iter()
            .zip(ctx.to_host_f32(&got_bf16).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-2, "dim=384 BF16 SDPA max_diff={max_diff}");
    }

    #[test]
    fn large_head_dim_single_head_sdpa_matches_reference_attention() {
        // Exercises `dim > CUDA_FLASH_SDPA_MAX_HEAD_DIM` (576 > 512, same regime as encoder 768
        // and decoder 1152 mid-block single-head self-attention) in both F32 and BF16!
        let ctx = StepCtx::new(32 * 1024 * 1024);
        let (n, seq, dim) = (1usize, 9usize, 576usize);
        let q_vals: Vec<f32> = (0..n * seq * dim)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.5)
            .collect();
        let k_vals: Vec<f32> = (0..n * seq * dim)
            .map(|i| ((i as f32 * 0.023 + 0.4).cos()) * 0.5)
            .collect();
        let v_vals: Vec<f32> = (0..n * seq * dim)
            .map(|i| ((i as f32 * 0.011 - 0.2).sin()) * 0.8)
            .collect();
        let attn = Attention::new(1, dim);

        // F32 parity
        let q_f32 = ctx.from_host_f32(&q_vals, [n, seq, 1, dim]).unwrap();
        let k_f32 = ctx.from_host_f32(&k_vals, [n, seq, 1, dim]).unwrap();
        let v_f32 = ctx.from_host_f32(&v_vals, [n, seq, 1, dim]).unwrap();
        let ref_f32 = attn
            .forward(
                &ctx,
                &q_f32,
                &k_f32,
                &v_f32,
                AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
            )
            .unwrap();
        let mut got_f32 = ctx.alloc([n, seq, 1, dim], DType::F32).unwrap();
        single_head_sdpa_large_dim(&ctx, &q_f32, &k_f32, &v_f32, &mut got_f32).unwrap();
        let r_f = ctx.to_host_f32(&ref_f32).unwrap();
        let g_f = ctx.to_host_f32(&got_f32).unwrap();
        let max_diff_f32 = r_f
            .iter()
            .zip(g_f.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff_f32 < 1e-5, "dim={dim} F32 SDPA max_diff={max_diff_f32}");

        // BF16 parity
        let q_bf16 = ctx.from_host_f32_as_bf16(&q_vals, [n, seq, 1, dim]).unwrap();
        let k_bf16 = ctx.from_host_f32_as_bf16(&k_vals, [n, seq, 1, dim]).unwrap();
        let v_bf16 = ctx.from_host_f32_as_bf16(&v_vals, [n, seq, 1, dim]).unwrap();
        let ref_bf16 = attn
            .forward(
                &ctx,
                &q_bf16,
                &k_bf16,
                &v_bf16,
                AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
            )
            .unwrap();
        let mut got_bf16 = ctx.alloc([n, seq, 1, dim], DType::Bf16).unwrap();
        single_head_sdpa_large_dim(&ctx, &q_bf16, &k_bf16, &v_bf16, &mut got_bf16).unwrap();
        let r_b = ctx.to_host_f32(&ref_bf16).unwrap();
        let g_b = ctx.to_host_f32(&got_bf16).unwrap();
        let max_diff_bf16 = r_b
            .iter()
            .zip(g_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff_bf16 < 1e-2, "dim={dim} BF16 SDPA max_diff={max_diff_bf16}");
    }

    #[test]
    fn row_strip_decoder_scratch_bounded_and_no_stage_accumulation() {
        // Verify that `decode_nchw_row_strips` never accumulates intermediate stage canvases in
        // the outer LIFO bump scratch arena: post-decode cursor holds ONLY the final `[1, 4, H, W]`
        // output tensor, and high-water scratch stays strictly lower than untiled decode!
        let cfg = tiny_qwen21_4stage_config();
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 77);
        let vae = QwenImage21Vae::load(cfg.clone(), &loader).unwrap();
        let (lat_h, lat_w) = (6usize, 6usize);
        let scale = cfg.spatial_scale_factor() as usize;
        let (img_h, img_w) = (lat_h * scale, lat_w * scale);
        let z_data: Vec<f32> = (0..cfg.z_dim * lat_h * lat_w)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
            .collect();

        // Measure untiled high-water scratch
        let ctx_untiled = StepCtx::new(64 * 1024 * 1024);
        let z_u = ctx_untiled
            .from_host_f32_as_bf16(&z_data, [1, cfg.z_dim, lat_h, lat_w])
            .unwrap();
        let out_u = vae.decode_nchw(&ctx_untiled, &z_u).unwrap();
        let untiled_hw = ctx_untiled.scratch().high_water_bytes();
        let expected_out_aligned = strassen::ctx::align_up_256(out_u.byte_len());

        // Measure row-strip tiled cursor & high-water scratch
        let ctx_tiled = StepCtx::new(64 * 1024 * 1024);
        let z_t = ctx_tiled
            .from_host_f32_as_bf16(&z_data, [1, cfg.z_dim, lat_h, lat_w])
            .unwrap();
        assert_eq!(ctx_tiled.scratch().cursor(), 0);
        let out_t = vae
            .decode_nchw_row_strips(
                &ctx_tiled,
                &z_t,
                &RowStripConfig::default().with_max_strip_rows(2),
            )
            .unwrap();
        let tiled_cursor = ctx_tiled.scratch().cursor();
        let tiled_hw = ctx_tiled.scratch().high_water_bytes();

        assert_eq!(out_t.shape(), &[1, 4, img_h, img_w]);
        assert_eq!(
            tiled_cursor, expected_out_aligned,
            "outer bump-arena cursor must hold ONLY the final output canvas (got {tiled_cursor} B vs {expected_out_aligned} B)"
        );
        assert!(
            tiled_hw < untiled_hw,
            "row-strip tiled scratch high-water ({tiled_hw} B) must be strictly lower than untiled ({untiled_hw} B)"
        );
    }

    #[test]
    fn tiled_single_head_sdpa_large_dim_matches_direct_attention_on_cpu() {
        let ctx = StepCtx::new(8 * 1024 * 1024);
        let (n, seq, d) = (2usize, 23usize, 64usize);
        let q_v: Vec<f32> = (0..n * seq * d).map(|i| ((i as f32) * 0.09).sin()).collect();
        let k_v: Vec<f32> = (0..n * seq * d).map(|i| ((i as f32) * 0.13).cos()).collect();
        let v_v: Vec<f32> = (0..n * seq * d).map(|i| ((i as f32) * 0.17).sin()).collect();

        let q = ctx.from_host_f32(&q_v, [n, seq, 1, d]).unwrap();
        let k = ctx.from_host_f32(&k_v, [n, seq, 1, d]).unwrap();
        let v = ctx.from_host_f32(&v_v, [n, seq, 1, d]).unwrap();

        let mut direct_out = ctx.alloc([n, seq, 1, d], DType::F32).unwrap();
        single_head_sdpa_large_dim(&ctx, &q, &k, &v, &mut direct_out).unwrap();
        let direct_f32 = ctx.to_host_f32(&direct_out).unwrap();

        // Non-divisible tile_q = 7 exercises multiple chunks + remainder tail across N=2 batches.
        let mut tiled_out = ctx.alloc([n, seq, 1, d], DType::F32).unwrap();
        nn::tiled_single_head_sdpa_bf16(&ctx, &q, &k, &v, &mut tiled_out, 7).unwrap();
        let tiled_f32 = ctx.to_host_f32(&tiled_out).unwrap();

        assert_eq!(direct_f32.len(), tiled_f32.len());
        let max_diff = direct_f32
            .iter()
            .zip(tiled_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "tiled single-head SDPA diverged from direct online-softmax attention (max_diff={max_diff})"
        );
    }

    #[test]
    fn dup_up_3d_lone_frame_nhwc_matches_nchw_across_all_fast_paths_and_fallback() {
        let ctx = StepCtx::new(16 * 1024 * 1024);
        let (n, h, w) = (2usize, 4usize, 5usize);
        // Covers fast path 1 (in==out), fast path 2 (2x, ft=2, fs=2), fast path 3 (2x, ft=1, fs=2),
        // and general fallback (in=6, out=3, ft=1, fs=2? no -> in=6, out=4, ft=3, fs=2 -> repeats=8).
        let cases = [
            ("fast1_identity_c", 4usize, 4usize, 2usize, 2usize),
            ("fast2_odd_c_ft2", 8, 4, 2, 2),
            ("fast3_interleaved_ft1", 8, 4, 1, 2),
            ("general_fallback", 6, 4, 3, 2),
        ];
        for (label, in_c, out_c, ft, fs) in cases {
            let vals: Vec<f32> = (0..n * in_c * h * w)
                .map(|i| ((i as f32) * 0.21 - 0.3).sin())
                .collect();
            let x_nchw = ctx
                .from_host_f32(&vals, [n, in_c, h, w])
                .unwrap()
                .with_layout(Layout::Nchw);
            let x_nhwc = nn::to_layout(&ctx, &x_nchw, Layout::Nhwc).unwrap();

            let y_nchw = dup_up_3d_lone_frame(&ctx, &x_nchw, in_c, out_c, ft, fs).unwrap();
            let y_nhwc = dup_up_3d_lone_frame_nhwc(&ctx, &x_nhwc, in_c, out_c, ft, fs).unwrap();
            assert_eq!(y_nhwc.layout(), Layout::Nhwc, "{label}: expected NHWC layout");
            assert_eq!(y_nhwc.shape(), &[n, h * fs, w * fs, out_c]);

            let y_back = nn::to_layout(&ctx, &y_nhwc, Layout::Nchw).unwrap();
            let ref_v = ctx.to_host_f32(&y_nchw).unwrap();
            let got_v = ctx.to_host_f32(&y_back).unwrap();
            let max_diff = ref_v
                .iter()
                .zip(got_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff == 0.0,
                "{label}: dup_up_3d_lone_frame_nhwc diverged from NCHW (max_diff={max_diff})"
            );
        }
    }

    #[test]
    fn native_nhwc_decoder_matches_reference_nchw_decoder_on_rgba_and_rgb() {
        let ctx = StepCtx::new(64 * 1024 * 1024);

        // 1. Residual 4D-conv RGBA QwenImage21 (3-stage and 4-stage exercising all DupUp3D fast paths).
        let cfg_rgb = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };

        for (label, cfg, n, lat_h, lat_w) in [
            ("qwen21-4stage-rgba", tiny_qwen21_4stage_config(), 1usize, 5usize, 4usize),
            ("qwen21-3stage-b2", tiny_qwen21_config(), 2usize, 4usize, 5usize),
            ("krea2-causal3d-rgb", cfg_rgb, 1usize, 4usize, 5usize),
        ] {
            let loader = WeightLoader::synthetic(QuantLane::Bf16, 314);
            let vae = QwenImage21Vae::load(cfg.clone(), &loader).unwrap();
            let z_data: Vec<f32> = (0..n * cfg.z_dim * lat_h * lat_w)
                .map(|i| ((i as f32 * 0.27 + 0.5).cos()) * 0.45)
                .collect();

            // F32 parity: NHWC untiled & NHWC row-strip tiled vs reference NCHW untiled.
            let z_f32 = ctx
                .from_host_f32(&z_data, [n, cfg.z_dim, lat_h, lat_w])
                .unwrap();
            let ref_f32 = ctx
                .to_host_f32(&vae.decode_nchw_reference_nchw_layout(&ctx, &z_f32).unwrap())
                .unwrap();
            let nhwc_untiled_f32 = ctx
                .to_host_f32(&vae.decode_nchw(&ctx, &z_f32).unwrap())
                .unwrap();
            let nhwc_tiled_f32 = ctx
                .to_host_f32(
                    &vae.decode_nchw_row_strips(
                        &ctx,
                        &z_f32,
                        &RowStripConfig::default().with_max_strip_rows(2),
                    )
                    .unwrap(),
                )
                .unwrap();
            let diff_u_f32 = ref_f32
                .iter()
                .zip(nhwc_untiled_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let diff_t_f32 = ref_f32
                .iter()
                .zip(nhwc_tiled_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                diff_u_f32 < 1e-5,
                "{label} F32 NHWC untiled vs NCHW ref max_diff={diff_u_f32}"
            );
            assert!(
                diff_t_f32 < 1e-5,
                "{label} F32 NHWC row-strip vs NCHW ref max_diff={diff_t_f32}"
            );

            // BF16 parity: bit-exact match on CPU between NHWC untiled, NHWC row-strip, and NCHW ref!
            let z_bf16 = ctx
                .from_host_f32_as_bf16(&z_data, [n, cfg.z_dim, lat_h, lat_w])
                .unwrap();
            let ref_bf16 = ctx
                .to_host_f32(&vae.decode_nchw_reference_nchw_layout(&ctx, &z_bf16).unwrap())
                .unwrap();
            let nhwc_untiled_bf16 = ctx
                .to_host_f32(&vae.decode_nchw(&ctx, &z_bf16).unwrap())
                .unwrap();
            let nhwc_tiled_bf16 = ctx
                .to_host_f32(
                    &vae.decode_nchw_row_strips(
                        &ctx,
                        &z_bf16,
                        &RowStripConfig::default().with_max_strip_rows(2),
                    )
                    .unwrap(),
                )
                .unwrap();
            let diff_u_bf16 = ref_bf16
                .iter()
                .zip(nhwc_untiled_bf16.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let diff_t_bf16 = ref_bf16
                .iter()
                .zip(nhwc_tiled_bf16.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(
                diff_u_bf16, 0.0,
                "{label} BF16 NHWC untiled vs NCHW ref must be bit-identical on CPU (got {diff_u_bf16})"
            );
            assert_eq!(
                diff_t_bf16, 0.0,
                "{label} BF16 NHWC row-strip vs NCHW ref must be bit-identical on CPU (got {diff_t_bf16})"
            );
        }
    }

    #[test]
    fn select_row_strip_config_adapts_to_free_vram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let need_1mp = QwenImage21Vae::estimate_untiled_decode_vram_bytes(1024, 1024);
        let need_4mp = QwenImage21Vae::estimate_untiled_decode_vram_bytes(2048, 2048);
        assert!(need_1mp >= GIB && need_1mp < 2 * GIB);
        assert!(need_4mp > 3 * GIB && need_4mp <= 5 * GIB);

        // Unknown / CPU (`None`) or tight VRAM keeps row-strip tiling active.
        assert_eq!(
            QwenImage21Vae::select_row_strip_config_for_free_vram(2048, 2048, None),
            Some(RowStripConfig::default())
        );
        assert_eq!(
            QwenImage21Vae::select_row_strip_config_for_free_vram(2048, 2048, Some(0)),
            Some(RowStripConfig::default())
        );
        assert_eq!(
            QwenImage21Vae::select_row_strip_config_for_free_vram(2048, 2048, Some(need_4mp - 1)),
            Some(RowStripConfig::default())
        );
        // Sufficient free VRAM selects untiled (`None`) for a single GPU pass.
        assert_eq!(
            QwenImage21Vae::select_row_strip_config_for_free_vram(2048, 2048, Some(need_4mp)),
            None
        );
        assert_eq!(
            QwenImage21Vae::select_row_strip_config_for_free_vram(1024, 1024, Some(4 * GIB)),
            None
        );
    }

    #[test]
    fn fp16_allowed_for_3ch_rgb_qwen_image_vae_while_refused_for_4ch_rgba() {
        let rgba_cfg = QwenImage21VaeConfig::qwen_image_21();
        let rgb_cfg = QwenImage21VaeConfig::qwen_image_rgb();
        assert!(rgba_cfg.is_rgba());
        assert!(!rgb_cfg.is_rgba());
        assert!(validate_vae_dtype_for_config(&rgba_cfg, DType::Fp16).is_err());
        assert!(validate_vae_dtype_for_config(&rgba_cfg, DType::Bf16).is_ok());
        assert!(validate_vae_dtype_for_config(&rgb_cfg, DType::Fp16).is_ok());
        assert!(validate_vae_dtype_for_config(&rgb_cfg, DType::Bf16).is_ok());
        assert!(validate_vae_dtype_for_config(&rgb_cfg, DType::F32).is_ok());

        // Build a tiny 3-channel RGB `AutoencoderKLQwenImage` (Anima / Krea-2 / Qwen-Image-1)
        // and verify end-to-end FP16 encode, pack, unpack, untiled decode, and row-strip decode.
        let tiny_rgb = QwenImage21VaeConfig {
            variant: QwenImageVaeVariant::QwenImageRgb,
            in_channels: 3,
            out_channels: 3,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true],
            is_residual: false,
            conv_weights_2d: false,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.5, 2.0, 0.8, 1.2],
        };
        assert!(!tiny_rgb.is_rgba());
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 17);
        let vae = QwenImage21Vae::load(tiny_rgb, &loader).unwrap();
        let ctx = StepCtx::new(16 * 1024 * 1024);

        let pixels_f32: Vec<f32> = (0..(3 * 8 * 8))
            .map(|i| ((i as f32) * 0.05).sin() * 0.5)
            .collect();
        let fp16_pixels = ctx
            .from_host_f32_as_fp16(&pixels_f32, [1, 3, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let moments = vae.encode_moments_nchw(&ctx, &fp16_pixels).unwrap();
        assert_eq!(moments.dtype(), DType::Fp16);
        let latents = vae.encode_nchw(&ctx, &fp16_pixels).unwrap();
        assert_eq!(latents.dtype(), DType::Fp16);
        let packed = vae.encode_and_pack(&ctx, &fp16_pixels).unwrap();
        assert_eq!(packed.dtype(), DType::Fp16);

        let dec_untiled = vae.decode_nchw(&ctx, &latents).unwrap();
        assert_eq!(dec_untiled.dtype(), DType::Fp16);
        let dec_strips = vae
            .decode_nchw_row_strips(&ctx, &latents, &RowStripConfig::default().with_max_strip_rows(1))
            .unwrap();
        assert_eq!(dec_strips.dtype(), DType::Fp16);
        let dec_unpacked = vae
            .unpack_and_decode(&ctx, &packed, 8, 8, Some(&RowStripConfig::default()))
            .unwrap();
        assert_eq!(dec_unpacked.dtype(), DType::Fp16);

        let vals = ctx.to_host_f32(&dec_unpacked).unwrap();
        assert_eq!(vals.len(), 3 * 8 * 8);
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}
