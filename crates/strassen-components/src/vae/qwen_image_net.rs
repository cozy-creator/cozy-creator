//! Pure, stateless [`Ops`] encoder & decoder for Qwen-Image VAEs (`cr-436` Phase 2):
//! 238-tensor `AutoencoderKLQwenImage21` (16× RGBA, residual `AvgDown3D` / `DupUp3D`, 4D convs —
//! `qwen-image-2`) and 194-tensor lone-frame `AutoencoderKLQwenImage` (8× RGB, flat encoder,
//! causal 5D `Conv3d` — `krea-2` / `anima` / `qwen-image`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::author::tile::log_tile_step_down;
use strassen::exec::{ExecError, PlanError, WeightEncoding};
use strassen::prelude::*;
use tensorfs::format::Component;

use crate::vae::vae_bf16_fallback_slot;
use crate::{Error, Result};

/// Spatial latent downsample factor of `AutoencoderKLQwenImage21` (`16×`).
pub const QWEN2_VAE_SCALE_FACTOR: u32 = 16;

/// Default epsilon for `QwenImage21RMS_norm` (`(1e-12)^2 = 1e-24` inside `sqrt(mean(x^2) + eps)`).
pub const QWEN2_VAE_RMS_NORM_EPS: f32 = 1e-24;

/// Alpha noise snap band on decoded RGBA8 images: `<= 4 -> 0`, `>= 251 -> 255`.
pub const QWEN2_VAE_ALPHA_NOISE_BAND: u8 = 4;

/// Fraction of pixels with `alpha < 0.5` above which a decoded 4-channel canvas is kept as RGBA8.
pub const QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD: f64 = 0.001;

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

/// Supported Qwen-Image VAE architectural variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QwenImageVaeVariant {
    QwenImage21,
    QwenImageRgb,
    Custom,
}

/// Structural configuration covering both the canonical 238-tensor `AutoencoderKLQwenImage21`
/// RGBA VAE and the 194-tensor lone-frame RGB `AutoencoderKLQwenImage`.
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
    pub is_residual: bool,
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
        Self {
            variant: QwenImageVaeVariant::QwenImage21,
            in_channels: 4,
            out_channels: 4,
            z_dim: 64,
            base_dim: 96,
            decoder_base_dim: 144,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            temperal_downsample: vec![false, true, true, true],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: QWEN2_VAE_LATENTS_MEAN.to_vec(),
            latents_std: QWEN2_VAE_LATENTS_STD.to_vec(),
        }
    }

    /// Canonical 194-tensor lone-frame RGB `AutoencoderKLQwenImage` configuration.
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

    pub fn qwen_image_2() -> Self {
        Self::qwen_image_21()
    }

    pub fn krea_2() -> Self {
        Self::qwen_image_rgb()
    }

    pub fn anima() -> Self {
        Self::qwen_image_rgb()
    }

    #[inline]
    pub fn is_rgba(&self) -> bool {
        self.variant == QwenImageVaeVariant::QwenImage21 || self.out_channels == 4
    }

    /// Validate execution [`DType`] against this VAE configuration (`Bf16`, `Fp16`, or `F32`).
    ///
    /// `vae_sweep` proved `madebyollin/texture-fix-vae@0.3.0` (`AutoencoderKLQwenImage21`) peaks
    /// at `<= 55.5` (`>1,180×` headroom below `65,504`, `0` NaN/Inf across opaque, RGBA cutout,
    /// and flat-zero inputs) with `+13.1 to +18.5 dB` PSNR over BF16. Callers running FP16 on
    /// RGBA checkpoints pair it with [`mount_qwen_image_vae_fp16`]'s lazy BF16 fallback slot so
    /// legacy `qwen-image-2.1@0.1.0` or extreme latents retry cleanly in BF16 on any non-finite.
    #[inline]
    pub fn validate_dtype(&self, dtype: DType) -> Result<()> {
        match dtype {
            DType::Bf16 | DType::Fp16 | DType::F32 => Ok(()),
            other => Err(Error::Config(format!(
                "AutoencoderKLQwenImage requires DType::Bf16, DType::Fp16, or DType::F32, got {other}"
            ))),
        }
    }

    #[inline]
    pub fn spatial_scale_factor(&self) -> u32 {
        let stages = self.dim_mult.len().saturating_sub(1);
        let patch = self.patch_size.unwrap_or(1) as u32;
        (1u32 << stages) * patch
    }

    pub fn temperal_upsample(&self) -> Vec<bool> {
        self.temperal_downsample.iter().rev().copied().collect()
    }

    pub fn encoder_dims(&self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(self.dim_mult.len() + 1);
        dims.push(self.base_dim);
        for &m in &self.dim_mult {
            dims.push(self.base_dim * m);
        }
        dims
    }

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
                let ft = if down_flag && self.temperal_downsample[i] { 2 } else { 1 };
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

    /// Parse [`QwenImage21VaeConfig`] directly from a `cozytensors/2` `"vae"` component's typed
    /// `config` map (zero tensor-shape or key-prefix heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> Result<Self> {
        let json: serde_json::Value = component.config_as().map_err(|e| {
            Error::Config(format!(
                "invalid QwenImage21VaeConfig JSON in component {:?}: {e}",
                component.name
            ))
        })?;
        let class_name = json
            .get("_class_name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(component.class.name.as_str());
        let is_21_class = class_name == "AutoencoderKLQwenImage21"
            || json.get("is_residual").and_then(serde_json::Value::as_bool) == Some(true)
            || json.get("z_dim").and_then(serde_json::Value::as_u64) == Some(64)
            || json.get("in_channels").and_then(serde_json::Value::as_u64) == Some(4);
        let mut cfg = if is_21_class {
            Self::qwen_image_21()
        } else {
            Self::qwen_image_rgb()
        };

        if let Some(v) = json.get("is_residual").and_then(serde_json::Value::as_bool) {
            cfg.is_residual = v;
        }
        if let Some(v) = json
            .get("conv_weights_2d")
            .and_then(serde_json::Value::as_bool)
        {
            cfg.conv_weights_2d = v;
        }
        if let Some(v) = json.get("in_channels").and_then(serde_json::Value::as_u64) {
            cfg.in_channels = v as usize;
        }
        if let Some(v) = json.get("out_channels").and_then(serde_json::Value::as_u64) {
            cfg.out_channels = v as usize;
        }
        if let Some(v) = json
            .get("z_dim")
            .or_else(|| json.get("latent_channels"))
            .and_then(serde_json::Value::as_u64)
        {
            cfg.z_dim = v as usize;
        }
        if let Some(v) = json.get("base_dim").and_then(serde_json::Value::as_u64) {
            cfg.base_dim = v as usize;
        }
        if let Some(v) = json
            .get("decoder_base_dim")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.decoder_base_dim = v as usize;
        }
        if let Some(v) = json
            .get("num_res_blocks")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.num_res_blocks = v as usize;
        }
        if let Some(arr) = json.get("dim_mult").and_then(serde_json::Value::as_array) {
            let mults: Vec<usize> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            if mults.len() == arr.len() && !mults.is_empty() {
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
        if let Some(v) = json.get("norm_eps").and_then(serde_json::Value::as_f64) {
            cfg.norm_eps = v as f32;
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

/// Interleaved 8-bit pixel layout emitted by [`postprocess_decoded_nchw_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    Rgb8,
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

    strassen_media::image::check_finite_rgb(pixels_chw).map_err(|e| {
        Error::Kernel(format!(
            "output_integrity: Qwen-Image 2.1 VAE decoder {e}; refusing corrupt output (verify FP16/BF16/F32 execution lane)"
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

/// Canonical configuration for stateless [`Ops`] Qwen-Image VAE encode / decode graphs.
pub type QwenImageVaeConfig = QwenImage21VaeConfig;

/// Mount a Qwen-Image VAE component into `store` in **`FP16`** (`cr-709`), paired with a zero-RAM
/// lazy **`BF16`** fallback slot under [`vae_bf16_fallback_slot`]:
/// - Primary `slot`: native `F16` weights stay zero-copy; `F32`/`BF16` weights cast lazily to `F16`
///   (`+13.1 to +18.5 dB` PSNR over BF16 on `madebyollin/texture-fix-vae@0.3.0`).
/// - Fallback [`vae_bf16_fallback_slot`]: native `BF16` weights stay zero-copy and `F32` weights
///   cast directly `F32 -> BF16` on demand (zero double rounding, `0 B` RAM/VRAM unless triggered),
///   so original `qwen/qwen-image-2.1@0.1.0` or pathological latents never emit NaNs.
pub fn mount_qwen_image_vae_fp16(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: std::sync::Arc<tensorfs::store::Checkpoint>,
    component: &str,
) -> AuthorResult<()> {
    if !ck.header().is_v2() {
        return Err(AuthorError::InvalidOp {
            op: "mount_qwen_image_vae_fp16".into(),
            detail: tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
        });
    }
    store.mount_checkpoint(slot, std::sync::Arc::clone(&ck), component)?;
    store.mount_cast_slot(
        vae_bf16_fallback_slot(slot),
        slot,
        WeightEncoding::Bf16,
        |_| true,
    )?;
    store.mount_cast_slot(slot, slot, WeightEncoding::F16, |_| true)?;
    Ok(())
}

/// Mount a Qwen-Image VAE component into `store`, converting dense F32 tensors (such as
/// `madebyollin/texture-fix-vae`) to BF16 once at session load so CUDA runs native cuDNN BF16
/// Conv2d at half VRAM while leaving already-BF16 VAE checkpoints zero-copy.
pub fn mount_qwen_image_vae_bf16(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: std::sync::Arc<tensorfs::store::Checkpoint>,
    component: &str,
) -> AuthorResult<()> {
    if !ck.header().is_v2() {
        return Err(AuthorError::InvalidOp {
            op: "mount_qwen_image_vae_bf16".into(),
            detail: tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
        });
    }
    store.mount_checkpoint(slot, std::sync::Arc::clone(&ck), component)?;
    let comp = ck
        .component(component)
        .map_err(|e| AuthorError::InvalidOp {
            op: "mount_qwen_image_vae_bf16".into(),
            detail: e.to_string(),
        })?;
    let comp_prefix = format!("{component}.");
    for t in &comp.tensors {
        if matches!(t.body, tensorfs::format::Body::Data(_))
            && t.dtype == tensorfs::format::Dtype::F32
        {
            let raw = ck
                .read(component, &t.key)
                .map_err(|e| AuthorError::InvalidOp {
                    op: format!("mount_qwen_image_vae_bf16({})", t.key),
                    detail: e.to_string(),
                })?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let mut bf16 = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(4) {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let b16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let lsb = (bits >> 16) & 1;
                    ((bits.wrapping_add(0x7fff).wrapping_add(lsb)) >> 16) as u16
                };
                bf16.extend_from_slice(&b16.to_le_bytes());
            }
            if let Some(stripped) = t.key.strip_prefix(&comp_prefix) {
                store.insert_bytes(
                    slot,
                    stripped,
                    shape.clone(),
                    strassen::exec::WeightEncoding::Bf16,
                    bf16.clone(),
                )?;
            }
            store.insert_bytes(
                slot,
                &t.key,
                shape,
                strassen::exec::WeightEncoding::Bf16,
                bf16,
            )?;
        }
    }
    Ok(())
}

#[inline]
fn qwen_slot_act_dtype<'g>(ops: &Ops<'g>, probe_keys: &[&str], fallback: DType) -> DType {
    for key in probe_keys {
        match ops.weight_encoding(key) {
            Ok(WeightEncoding::F16) => return DType::Fp16,
            Ok(WeightEncoding::Bf16) => return DType::Bf16,
            Ok(WeightEncoding::F32) => return DType::F32,
            _ => {}
        }
    }
    fallback
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into raw Gaussian posterior moments
/// `[N, 2 * z_dim, H / scale, W / scale]` (`[mean, logvar]`).
pub fn qwen_image_vae_encode_moments<'g>(
    ops: &Ops<'g>,
    rgb: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let act_dtype = qwen_slot_act_dtype(
        ops,
        &["encoder.conv_in.weight", "quant_conv.weight"],
        ops.dtype(rgb)?,
    );
    let rgb = if ops.dtype(rgb)? != act_dtype {
        ops.cast(rgb, act_dtype)?
    } else {
        rgb
    };
    validate_cfg(ops, rgb, cfg, "qwen_image_vae_encode")?;
    let [_, in_c, h, w] = shape_nchw(ops, rgb, "qwen_image_vae_encode")?;
    let scale = cfg.spatial_scale_factor() as usize;
    if in_c != cfg.in_channels
        || h == 0
        || w == 0
        || !h.is_multiple_of(scale)
        || !w.is_multiple_of(scale)
    {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_encode".to_owned(),
            detail: format!(
                "expected [N, {}, H, W] multiples of {scale}, got C={in_c}, {h}x{w}",
                cfg.in_channels
            ),
        });
    }

    let dims = cfg.encoder_dims();
    let (first_c, last_c, two_z, c2d) = (
        dims[0],
        *dims.last().unwrap(),
        cfg.z_dim * 2,
        cfg.conv_weights_2d,
    );
    let enc = ops.sub("encoder");
    let mut cur = lone_conv(&enc, "conv_in", rgb, first_c, 3, 1, c2d)?;
    let mut flat_idx = 0usize;
    for (i, pair) in dims.windows(2).enumerate() {
        let (in_d, out_d, down) = (pair[0], pair[1], i + 1 < cfg.dim_mult.len());
        let temp_down = down && cfg.temperal_downsample[i];
        if cfg.is_residual {
            cur = enc.block(i, "down_blocks", |stage| {
                let (stage_in, mut h_s, mut r_in) = (cur, cur, in_d);
                for r in 0..cfg.num_res_blocks {
                    h_s = resnet(&stage.sub(format!("resnets.{r}")), h_s, r_in, out_d, cfg)?;
                    r_in = out_d;
                }
                if down {
                    let padded = stage.pad_2d(h_s, 1, 1)?;
                    h_s = stage.sub("downsampler.resample").conv2d(
                        "1",
                        padded,
                        out_d,
                        [3, 3],
                        [2, 2],
                        [0, 0],
                    )?;
                }
                let (ft, fs) = (if temp_down { 2 } else { 1 }, if down { 2 } else { 1 });
                stage.add(h_s, avg_down_3d(stage, stage_in, in_d, out_d, ft, fs)?)
            })?;
        } else {
            let mut r_in = in_d;
            for _ in 0..cfg.num_res_blocks {
                cur = enc.block(flat_idx, "down_blocks", |b| {
                    resnet(b, cur, r_in, out_d, cfg)
                })?;
                flat_idx += 1;
                r_in = out_d;
            }
            if down {
                cur = enc.block(flat_idx, "down_blocks", |b| {
                    let padded = b.pad_2d(cur, 1, 1)?;
                    b.sub("resample")
                        .conv2d("1", padded, out_d, [3, 3], [2, 2], [0, 0])
                })?;
                flat_idx += 1;
            }
        }
    }

    cur = mid_block(&enc, cur, last_c, cfg)?;
    cur = enc.silu(rms_norm_c(&enc, "norm_out", cur, false, cfg.norm_eps)?)?;
    cur = lone_conv(&enc, "conv_out", cur, two_z, 3, 1, c2d)?;
    lone_conv(ops, "quant_conv", cur, two_z, 1, 0, c2d)
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into per-channel normalized posterior
/// mode latents `(mean - latents_mean) / latents_std` (`[N, z_dim, H / scale, W / scale]`).
pub fn qwen_image_vae_encode<'g>(
    ops: &Ops<'g>,
    rgb: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let moments = qwen_image_vae_encode_moments(ops, rgb, cfg)?;
    let mean = ops.slice(moments, 1, 0, cfg.z_dim)?;
    affine_channels(ops, mean, &cfg.latents_mean, &cfg.latents_std, true)
}

/// Decode denormalized NCHW `[N, z_dim, H_lat, W_lat]` latents directly into `[N, out_channels, H, W]`.
pub fn qwen_image_vae_decode_raw<'g>(
    ops: &Ops<'g>,
    latent: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let act_dtype = qwen_slot_act_dtype(
        ops,
        &["post_quant_conv.weight", "decoder.conv_in.weight"],
        ops.dtype(latent)?,
    );
    let latent = if ops.dtype(latent)? != act_dtype {
        ops.cast(latent, act_dtype)?
    } else {
        latent
    };
    validate_cfg(ops, latent, cfg, "qwen_image_vae_decode")?;
    let [_, z_c, h_lat, w_lat] = shape_nchw(ops, latent, "qwen_image_vae_decode")?;
    if z_c != cfg.z_dim || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode".to_owned(),
            detail: format!(
                "expected [N, {}, H>0, W>0], got C={z_c}, {h_lat}x{w_lat}",
                cfg.z_dim
            ),
        });
    }

    let dims = cfg.decoder_dims();
    let (top_c, c2d, temp_up) = (dims[0], cfg.conv_weights_2d, cfg.temperal_upsample());
    let pq = lone_conv(ops, "post_quant_conv", latent, cfg.z_dim, 1, 0, c2d)?;
    let dec = ops.sub("decoder");
    let mut cur = lone_conv(&dec, "conv_in", pq, top_c, 3, 1, c2d)?;
    cur = mid_block(&dec, cur, top_c, cfg)?;

    for (i, pair) in dims.windows(2).enumerate() {
        let in_d = if i > 0 && !cfg.is_residual {
            pair[0] / 2
        } else {
            pair[0]
        };
        let (out_d, up) = (pair[1], i + 1 < cfg.dim_mult.len());
        let ft = if up && temp_up[i] { 2 } else { 1 };
        cur = dec.block(i, "up_blocks", |stage| {
            let (stage_in, mut h_s, mut r_in) = (cur, cur, in_d);
            for r in 0..=cfg.num_res_blocks {
                h_s = resnet(&stage.sub(format!("resnets.{r}")), h_s, r_in, out_d, cfg)?;
                r_in = out_d;
            }
            if up {
                let up2x = stage.upsample_nearest_2x(h_s)?;
                if cfg.is_residual {
                    h_s = stage.sub("upsampler.resample").conv2d(
                        "1",
                        up2x,
                        out_d,
                        [3, 3],
                        [1, 1],
                        [1, 1],
                    )?;
                    h_s = stage.add(h_s, dup_up_3d(stage, stage_in, in_d, out_d, ft, 2)?)?;
                } else {
                    h_s = stage.sub("upsamplers.0.resample").conv2d(
                        "1",
                        up2x,
                        out_d / 2,
                        [3, 3],
                        [1, 1],
                        [1, 1],
                    )?;
                }
            }
            Ok(h_s)
        })?;
    }

    cur = dec.silu(rms_norm_c(&dec, "norm_out", cur, false, cfg.norm_eps)?)?;
    lone_conv(&dec, "conv_out", cur, cfg.out_channels, 3, 1, c2d)
}

/// Denormalize normalized NCHW `[N, z_dim, H_lat, W_lat]` latents (`z * latents_std + latents_mean`)
/// and decode into `[N, out_channels, H, W]` pixels.
pub fn qwen_image_vae_decode<'g>(
    ops: &Ops<'g>,
    latent: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(ops, latent, cfg, "qwen_image_vae_decode")?;
    let [_, z_c, h_lat, w_lat] = shape_nchw(ops, latent, "qwen_image_vae_decode")?;
    if z_c != cfg.z_dim || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode".to_owned(),
            detail: format!(
                "expected [N, {}, H>0, W>0], got C={z_c}, {h_lat}x{w_lat}",
                cfg.z_dim
            ),
        });
    }
    if cfg.latents_mean.len() != cfg.z_dim || cfg.latents_std.len() != cfg.z_dim {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode".to_owned(),
            detail: format!(
                "latents_mean ({}) and latents_std ({}) must match z_dim ({})",
                cfg.latents_mean.len(),
                cfg.latents_std.len(),
                cfg.z_dim
            ),
        });
    }
    let denorm = affine_channels(ops, latent, &cfg.latents_mean, &cfg.latents_std, false)?;
    qwen_image_vae_decode_raw(ops, denorm, cfg)
}

fn is_oom_or_infeasible(err: &AuthorError) -> bool {
    matches!(
        err,
        AuthorError::Exec(ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. })
            | AuthorError::Plan(
                PlanError::InfeasibleFloor { .. } | PlanError::SearchExhausted { .. }
            )
    )
}

fn build_2d_tile_plan(
    name: &'static str,
    src_h: usize,
    src_w: usize,
    tile_h: usize,
    tile_w: usize,
    overlap_h: usize,
    overlap_w: usize,
    scale_num: usize,
    scale_den: usize,
) -> TilePlan {
    let starts = |total: usize, tile: usize, ov: usize| -> Vec<(usize, usize)> {
        if tile >= total {
            return vec![(0, total)];
        }
        let stride = tile.saturating_sub(ov).max(1);
        let mut out = Vec::new();
        let mut s = 0usize;
        loop {
            if s + tile >= total {
                let last_s = total.saturating_sub(tile);
                if out.last().is_none_or(|&(ps, _)| ps != last_s) {
                    out.push((last_s, tile));
                }
                break;
            }
            out.push((s, tile));
            s += stride;
        }
        out
    };
    let ys = starts(src_h, tile_h, overlap_h);
    let xs = starts(src_w, tile_w, overlap_w);
    let mut tiles = Vec::with_capacity(ys.len() * xs.len());
    for &(y, th) in &ys {
        for &(x, tw) in &xs {
            let src = Region::rect_2d(y, x, th, tw);
            let dst = Region::rect_2d(
                y * scale_num / scale_den,
                x * scale_num / scale_den,
                th * scale_num / scale_den,
                tw * scale_num / scale_den,
            );
            tiles.push(Tile::new(src, dst, Window::Ramp));
        }
    }
    TilePlan::new(name, tiles)
}

fn apply_channel_affine_2op<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    scale_t: Value<'g>,
    bias_t: Value<'g>,
    out_dtype: DType,
) -> AuthorResult<Value<'g>> {
    let shape = ops.shape(x)?;
    let xf = if ops.dtype(x)? == DType::F32 {
        x
    } else {
        ops.cast(x, DType::F32)?
    };
    let s_exp = ops.expand(scale_t, &shape)?;
    let b_exp = ops.expand(bias_t, &shape)?;
    let out = ops.add(ops.mul(xf, s_exp)?, b_exp)?;
    if out_dtype == DType::F32 {
        Ok(out)
    } else {
        ops.cast(out, out_dtype)
    }
}

fn qwen_bf16_fallback_slot_if_fp16(
    req: &Request<'_>,
    vae_slot: &str,
    probe_key: &str,
) -> Option<String> {
    if req.weight_encoding(Some(vae_slot), probe_key) != Some(WeightEncoding::F16) {
        return None;
    }
    let fb = vae_bf16_fallback_slot(vae_slot);
    (req.weight_encoding(Some(&fb), probe_key) == Some(WeightEncoding::Bf16)).then_some(fb)
}

#[allow(clippy::too_many_arguments)]
async fn qwen_encode_packed_on_slot<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    full_dev: &Tensor<'r>,
    scale_t: &Tensor<'r>,
    bias_t: &Tensor<'r>,
    h: usize,
    w: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Tensor<'r>> {
    let scale = cfg.spatial_scale_factor() as usize;
    let (h_lat, w_lat, z_dim) = (h / scale, w / scale, cfg.z_dim);

    let full_try = req
        .compute(&(full_dev, scale_t, bias_t), |ops, (px, sc, bi)| {
            let moments = qwen_image_vae_encode_moments(&ops.slot(vae_slot)?, px, cfg)?;
            let mean = ops.slice(moments, 1, 0, z_dim)?;
            let norm = apply_channel_affine_2op(ops, mean, sc, bi, DType::Bf16)?;
            let bhwc = ops.permute(norm, &[0, 2, 3, 1])?;
            ops.reshape(bhwc, [1, h_lat * w_lat, z_dim])
        })
        .await;
    let mut lacked = match full_try {
        Ok(packed) => return Ok(packed),
        Err(err) if is_oom_or_infeasible(&err) => err,
        Err(err) => return Err(err),
    };

    // Tight-VRAM device-resident tiled fallback via `req.tile_map`, halving on OOM.
    let min_tile = (scale * 16).min(h).min(w).max(scale);
    let mut tile_px = (512usize / scale * scale).max(min_tile);
    let (rank, mut attempt, mut tried) = (req.distributed().rank().rank, 0, None);
    loop {
        log_tile_step_down(rank, false, attempt, (1, tried), (1, Some(tile_px)), &lacked);
        (attempt, tried) = (attempt + 1, Some(tile_px));
        let ov_px = (64usize / scale * scale).min(tile_px / 2);
        let plan = build_2d_tile_plan(
            "qwen_vae_encode_2d",
            h,
            w,
            tile_px.min(h),
            tile_px.min(w),
            ov_px,
            ov_px,
            1,
            scale,
        );
        let tiled_res = req
            .tile_map(full_dev, &plan, |ops, tile_px_v| {
                let moments = qwen_image_vae_encode_moments(&ops.slot(vae_slot)?, tile_px_v, cfg)?;
                ops.slice(moments, 1, 0, z_dim)
            })
            .await;
        match tiled_res {
            Ok(mean_nchw) => {
                return req
                    .compute(&(&mean_nchw, scale_t, bias_t), |ops, (m, sc, bi)| {
                        let norm = apply_channel_affine_2op(ops, m, sc, bi, DType::Bf16)?;
                        let bhwc = ops.permute(norm, &[0, 2, 3, 1])?;
                        ops.reshape(bhwc, [1, h_lat * w_lat, z_dim])
                    })
                    .await;
            }
            Err(err) if is_oom_or_infeasible(&err) && tile_px > min_tile => {
                tile_px = ((tile_px / 2) / scale * scale).max(min_tile);
                lacked = err;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Encode planar NCHW `[1, in_channels, H, W]` pixels through `vae_slot` on [`Request<'r>`]
/// into packed DiT tokens `[1, (H/scale)*(W/scale), z_dim]` BF16.
///
/// Runs full-frame on device first, falls back to device-resident feathered 2D [`Request::tile_map`]
/// under tight VRAM caps, and automatically retries in `BF16` via [`vae_bf16_fallback_slot`] if
/// an `FP16` encode ever produces non-finite latents (`cr-709`).
pub async fn qwen_image_vae_encode_packed_on_request<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    pixels_nchw: &HostTensor,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Tensor<'r>> {
    let shape = pixels_nchw.shape();
    if shape.len() != 4 || shape[0] != 1 || shape[1] != cfg.in_channels {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_encode_packed_on_request".into(),
            detail: format!("expected [1, {}, H, W], got {shape:?}", cfg.in_channels),
        });
    }
    let (h, w) = (shape[2], shape[3]);
    let scale = cfg.spatial_scale_factor() as usize;
    if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_encode_packed_on_request".into(),
            detail: format!("dims {w}x{h} must be non-zero multiples of {scale}"),
        });
    }
    let z_dim = cfg.z_dim;

    // Precompute affine `(mean - m) / s = mean * (1/s) + (-m/s)` once on host as [1, z_dim, 1, 1] F32.
    let inv_std: Vec<f32> = cfg.latents_std.iter().map(|&s| 1.0 / s).collect();
    let neg_mean_inv_std: Vec<f32> = cfg
        .latents_mean
        .iter()
        .zip(&inv_std)
        .map(|(&m, &is)| -m * is)
        .collect();
    let scale_t = req
        .import(HostTensor::from_f32(&inv_std, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw))
        .await?;
    let bias_t = req
        .import(
            HostTensor::from_f32(&neg_mean_inv_std, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw),
        )
        .await?;
    let full_dev = req.import(pixels_nchw.clone()).await?;

    let packed =
        qwen_encode_packed_on_slot(req, vae_slot, &full_dev, &scale_t, &bias_t, h, w, cfg).await?;
    if let Some(fb_slot) = qwen_bf16_fallback_slot_if_fp16(req, vae_slot, "encoder.conv_in.weight")
        && !req.readback(&packed).await?.is_finite()
    {
        drop(packed);
        tracing::warn!(
            slot = vae_slot,
            fallback_slot = %fb_slot,
            "AutoencoderKLQwenImage21 FP16 encode produced non-finite latents; retrying in BF16"
        );
        let retry =
            qwen_encode_packed_on_slot(req, &fb_slot, &full_dev, &scale_t, &bias_t, h, w, cfg)
                .await?;
        if !req.readback(&retry).await?.is_finite() {
            return Err(AuthorError::InvalidOp {
                op: "qwen_image_vae_encode_packed_on_request".into(),
                detail: "AutoencoderKLQwenImage21 encode produced non-finite latents in both FP16 and BF16".into(),
            });
        }
        return Ok(retry);
    }
    Ok(packed)
}

async fn qwen_decode_raw_on_slot<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    denorm_nchw: &Tensor<'r>,
    h_lat: usize,
    w_lat: usize,
    scale: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<HostTensor> {
    let full_try = req
        .compute(denorm_nchw, |ops, z| {
            qwen_image_vae_decode_raw(&ops.slot(vae_slot)?, z, cfg)
        })
        .await;
    let mut lacked = match full_try {
        Ok(decoded_dev) => {
            let host = req.readback(&decoded_dev).await?;
            drop(decoded_dev);
            return Ok(host);
        }
        Err(err) if is_oom_or_infeasible(&err) => err,
        Err(err) => return Err(err),
    };

    // Tight-VRAM device-resident tiled fallback via `req.tile_map`, halving on OOM.
    let min_tile_lat = 16usize.min(h_lat).min(w_lat).max(4);
    let mut tile_lat = (512usize / scale).max(min_tile_lat);
    let (rank, mut attempt, mut tried) = (req.distributed().rank().rank, 0, None);
    loop {
        let next = Some(tile_lat * scale);
        log_tile_step_down(rank, false, attempt, (1, tried), (1, next), &lacked);
        (attempt, tried) = (attempt + 1, next);
        let ov_lat = (64usize / scale).max(4).min(tile_lat / 2);
        let plan = build_2d_tile_plan(
            "qwen_vae_decode_2d",
            h_lat,
            w_lat,
            tile_lat.min(h_lat),
            tile_lat.min(w_lat),
            ov_lat,
            ov_lat,
            scale,
            1,
        );
        let tiled_res = req
            .tile_map(denorm_nchw, &plan, |ops, tile_z| {
                qwen_image_vae_decode_raw(&ops.slot(vae_slot)?, tile_z, cfg)
            })
            .await;
        match tiled_res {
            Ok(decoded_dev) => {
                let host = req.readback(&decoded_dev).await?;
                drop(decoded_dev);
                return Ok(host);
            }
            Err(err) if is_oom_or_infeasible(&err) && tile_lat > min_tile_lat => {
                tile_lat = (tile_lat / 2).max(min_tile_lat);
                lacked = err;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Decode packed DiT latents `[1, (out_h/scale)*(out_w/scale), z_dim]` (F32 or BF16) through
/// `vae_slot` on [`Request<'r>`] into NCHW `[1, out_channels, out_h, out_w]` pixels (`HostTensor`).
///
/// Denormalizes on device in 2 ops (`z * std + mean`) in exact FP32, decodes full-frame on device
/// first, falls back to device-resident feathered 2D [`Request::tile_map`] under tight VRAM caps,
/// and automatically retries in `BF16` via [`vae_bf16_fallback_slot`] if an `FP16` decode ever
/// produces non-finite pixels (`cr-709`).
pub async fn qwen_image_vae_decode_packed_on_request<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    packed_latent: &Tensor<'r>,
    out_w: u32,
    out_h: u32,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<HostTensor> {
    let scale = cfg.spatial_scale_factor() as usize;
    let (h, w) = (out_h as usize, out_w as usize);
    if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode_packed_on_request".into(),
            detail: format!("output dims {w}x{h} must be non-zero multiples of {scale}"),
        });
    }
    let (h_lat, w_lat, z_dim) = (h / scale, w / scale, cfg.z_dim);

    let std_t = req
        .import(HostTensor::from_f32(&cfg.latents_std, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw))
        .await?;
    let mean_t = req
        .import(
            HostTensor::from_f32(&cfg.latents_mean, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw),
        )
        .await?;

    // Unpack + denormalize on device into exact NCHW [1, z_dim, h_lat, w_lat] F32 so FP16 VAE
    // casts directly F32 -> Fp16 (zero BF16 mantissa crushing) and BF16 fallback reuses the exact
    // same tensor on retry.
    let denorm_nchw = req
        .compute(&(packed_latent, &std_t, &mean_t), |ops, (lat, st, mn)| {
            let bhwc = ops.reshape(lat, [1, h_lat, w_lat, z_dim])?;
            let nchw = ops.permute(bhwc, &[0, 3, 1, 2])?;
            apply_channel_affine_2op(ops, nchw, st, mn, DType::F32)
        })
        .await?;

    let decoded =
        qwen_decode_raw_on_slot(req, vae_slot, &denorm_nchw, h_lat, w_lat, scale, cfg).await?;
    if decoded.is_finite() {
        return Ok(decoded);
    }
    if let Some(fb_slot) = qwen_bf16_fallback_slot_if_fp16(req, vae_slot, "decoder.conv_in.weight")
    {
        tracing::warn!(
            slot = vae_slot,
            fallback_slot = %fb_slot,
            "AutoencoderKLQwenImage21 FP16 decode produced non-finite pixels; retrying in BF16"
        );
        let retry =
            qwen_decode_raw_on_slot(req, &fb_slot, &denorm_nchw, h_lat, w_lat, scale, cfg).await?;
        if !retry.is_finite() {
            return Err(AuthorError::InvalidOp {
                op: "qwen_image_vae_decode_packed_on_request".into(),
                detail: "AutoencoderKLQwenImage21 decode produced non-finite pixels in both FP16 and BF16".into(),
            });
        }
        return Ok(retry);
    }
    Err(AuthorError::InvalidOp {
        op: "qwen_image_vae_decode_packed_on_request".into(),
        detail: "AutoencoderKLQwenImage21 decode produced non-finite pixels".into(),
    })
}

fn validate_cfg<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cfg: &QwenImageVaeConfig,
    op: &str,
) -> AuthorResult<()> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    cfg.validate_dtype(ops.dtype(x)?)
        .map_err(AuthorError::Strassen)?;
    if cfg.patch_size.is_some_and(|p| p > 1) {
        return Err(AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: format!("unsupported patch_size={:?}", cfg.patch_size),
        });
    }
    Ok(())
}

fn shape_nchw<'g>(ops: &Ops<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let desc = ops.desc(x)?;
    if !matches!(desc.layout, Layout::Contiguous | Layout::Nchw) {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected NCHW/Contiguous, got {:?}", desc.layout),
        });
    }
    desc.shape
        .as_slice()
        .try_into()
        .map_err(|_| AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW, got {:?}", desc.shape),
        })
}

fn rms_norm_c<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    images: bool,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let [_, c, _, _] = shape_nchw(ops, x, "channel_rms_norm")?;
    let nhwc = ops.permute(x, &[0, 2, 3, 1])?;
    let key = format!("{name}.gamma");
    let normed = if images {
        ops.rms_norm_with_weight(name, &key, &[c, 1, 1], nhwc, eps, false)?
    } else {
        ops.rms_norm_with_weight(name, &key, &[c, 1, 1, 1], nhwc, eps, false)?
    };
    ops.permute(normed, &[0, 3, 1, 2])
}

fn lone_conv<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    oc: usize,
    k: usize,
    pad: usize,
    c2d: bool,
) -> AuthorResult<Value<'g>> {
    if c2d {
        return ops.conv2d(name, x, oc, [k, k], [1, 1], [pad, pad]);
    }
    let [n, ic, h, w] = shape_nchw(ops, x, name)?;
    let mut x5 = ops.reshape(x, [n, ic, 1, h, w])?;
    if k > 1 {
        let mut frames = vec![ops.scale(x5, 0.0)?; k - 1];
        frames.push(x5);
        x5 = ops.concat(&frames, 2)?;
    }
    let y5 = ops.conv3d(name, x5, oc, [k, k, k], [1, 1, 1], [0, pad, pad])?;
    ops.reshape(y5, [n, oc, h, w])
}

fn resnet<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let (eps, c2d) = (cfg.norm_eps, cfg.conv_weights_2d);
    let h = lone_conv(
        ops,
        "conv1",
        ops.silu(rms_norm_c(ops, "norm1", x, false, eps)?)?,
        oc,
        3,
        1,
        c2d,
    )?;
    let h = lone_conv(
        ops,
        "conv2",
        ops.silu(rms_norm_c(ops, "norm2", h, false, eps)?)?,
        oc,
        3,
        1,
        c2d,
    )?;
    let skip = if ic != oc {
        lone_conv(ops, "conv_shortcut", x, oc, 1, 0, c2d)?
    } else {
        x
    };
    ops.add(h, skip)
}

fn mid_block<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    ops.block_named("mid_block", |mid| {
        let h0 = resnet(&mid.sub("resnets.0"), x, c, c, cfg)?;
        let ha = mid_attn(&mid.sub("attentions.0"), h0, c, cfg.norm_eps)?;
        resnet(&mid.sub("resnets.1"), ha, c, c, cfg)
    })
}

fn mid_attn<'g>(ops: &Ops<'g>, x: Value<'g>, c: usize, eps: f32) -> AuthorResult<Value<'g>> {
    let [n, _, h, w] = shape_nchw(ops, x, "mid_attention")?;
    let seq = h * w;
    let qkv = ops.conv2d(
        "to_qkv",
        rms_norm_c(ops, "norm", x, true, eps)?,
        3 * c,
        [1, 1],
        [1, 1],
        [0, 0],
    )?;
    let flat = ops.permute(ops.reshape(qkv, [n, 3 * c, seq])?, &[0, 2, 1])?;
    let q = ops.reshape(ops.slice(flat, 2, 0, c)?, [n, seq, 1, c])?;
    let k = ops.reshape(ops.slice(flat, 2, c, c)?, [n, seq, 1, c])?;
    let v = ops.reshape(ops.slice(flat, 2, 2 * c, c)?, [n, seq, 1, c])?;
    let attn = if c > 256 {
        use strassen::exec::graph::AccumulationMask;
        let scoped = ops.with_precision(
            PrecisionReq::exact_dense().with_accumulation(
                AccumulationMask::F32
                    .union(AccumulationMask::BF16)
                    .union(AccumulationMask::F16),
            ),
        );
        let mut p = Attn::new(1, 1, c);
        p.approx = Approx::MayApproximate {
            protect_layers: false,
            protect_steps: false,
        };
        scoped.attention(q, &[(k, v)], &p)?
    } else {
        ops.attention(q, &[(k, v)], &Attn::new(1, 1, c))?
    };
    let ao = ops.reshape(
        ops.permute(ops.reshape(attn, [n, seq, c])?, &[0, 2, 1])?,
        [n, c, h, w],
    )?;
    ops.add(x, ops.conv2d("proj", ao, c, [1, 1], [1, 1], [0, 0])?)
}

/// Exact lone-frame `QwenImage21AvgDown3D` shortcut matching `qwen_image.rs`.
fn avg_down_3d<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> AuthorResult<Value<'g>> {
    if ic == oc && ft == 1 && fs == 1 {
        return Ok(x);
    }
    let [n, _, h, w] = shape_nchw(ops, x, "avg_down_3d")?;
    let (oh, ow, group_size) = (h / fs, w / fs, (ic * ft * fs * fs) / oc);
    let x5 = ops.reshape(x, [n, ic, 1, h, w])?;
    let padded = if ft > 1 {
        let mut frames = vec![ops.scale(x5, 0.0)?; ft - 1];
        frames.push(x5);
        ops.concat(&frames, 2)?
    } else {
        x5
    };
    let folded = ops.permute(
        ops.reshape(padded, [n, ic * ft, oh, fs, ow, fs])?,
        &[0, 1, 3, 5, 2, 4],
    )?;
    let grouped = ops.reshape(folded, [n, oc, group_size, oh, ow])?;
    let mut acc = ops.slice(grouped, 2, 0, 1)?;
    for g in 1..group_size {
        acc = ops.add(acc, ops.slice(grouped, 2, g, 1)?)?;
    }
    ops.reshape(ops.scale(acc, 1.0 / (group_size as f32))?, [n, oc, oh, ow])
}

/// Exact lone-frame `QwenImage21DupUp3D` shortcut matching `qwen_image.rs`.
fn dup_up_3d<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> AuthorResult<Value<'g>> {
    if ic == oc && fs == 2 {
        return ops.upsample_nearest_2x(x);
    }
    let [n, _, h, w] = shape_nchw(ops, x, "dup_up_3d")?;
    let repeats = (oc * ft * fs * fs) / ic;
    let exp = ops.reshape(x, [n, ic, 1, h, w])?;
    let rep = ops.concat(&vec![exp; repeats], 2)?;
    let last_t = ops.slice(ops.reshape(rep, [n, oc, ft, fs * fs, h, w])?, 2, ft - 1, 1)?;
    let sp = ops.permute(
        ops.reshape(last_t, [n, oc, fs, fs, h, w])?,
        &[0, 1, 4, 2, 5, 3],
    )?;
    ops.reshape(sp, [n, oc, h * fs, w * fs])
}

fn affine_channels<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    mean: &[f32],
    std: &[f32],
    norm: bool,
) -> AuthorResult<Value<'g>> {
    let [_, c, _, _] = shape_nchw(ops, x, "affine_channels")?;
    if mean.len() != c || std.len() != c {
        return Err(AuthorError::InvalidShape {
            op: "affine_channels".to_owned(),
            detail: format!(
                "channel stats mismatch: input has {c} channels, mean.len()={}, std.len()={}",
                mean.len(),
                std.len()
            ),
        });
    }
    if mean.iter().any(|v| !v.is_finite()) || std.iter().any(|&v| !v.is_finite() || v == 0.0) {
        return Err(AuthorError::InvalidOp {
            op: "affine_channels".to_owned(),
            detail: "latents_mean must be finite and latents_std must be finite and non-zero"
                .to_owned(),
        });
    }
    if mean.iter().all(|&m| m.abs() <= 1e-9) && std.iter().all(|&s| (s - 1.0).abs() <= 1e-9) {
        return Ok(x);
    }
    let orig_dt = ops.dtype(x)?;
    let xf = if orig_dt == DType::F32 {
        x
    } else {
        ops.cast(x, DType::F32)?
    };
    let ch0 = ops.slice(xf, 1, 0, 1)?;
    let ones_1 = ops.two_sigmoid(ops.scale(ch0, 0.0)?)?;
    let mut parts = Vec::with_capacity(c);
    for idx in 0..c {
        let mut ch = if idx == 0 {
            ch0
        } else {
            ops.slice(xf, 1, idx, 1)?
        };
        let (m, s) = (mean[idx], std[idx]);
        if norm {
            if m.abs() > 1e-9 {
                ch = ops.add(ch, ops.scale(ones_1, -m)?)?;
            }
            if (s - 1.0).abs() > 1e-9 {
                ch = ops.scale(ch, 1.0 / s)?;
            }
        } else {
            if (s - 1.0).abs() > 1e-9 {
                ch = ops.scale(ch, s)?;
            }
            if m.abs() > 1e-9 {
                ch = ops.add(ch, ops.scale(ones_1, m)?)?;
            }
        }
        parts.push(ch);
    }
    let out = ops.concat(&parts, 1)?;
    if orig_dt == DType::F32 {
        Ok(out)
    } else {
        ops.cast(out, orig_dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::tests::{block_on_ready, sized_weights_with};
    use std::sync::Arc;
    use strassen::SmArch;
    use strassen::author::facade::{SessionRequestHost, with_request};
    use strassen::author::{
        AuthorSession, CheckpointWeightStore, MemoryWeightResolver, OperationId,
        ProbeWeightResolver, RequestSpec, WeightResolver, derive_manifest_from_graph,
    };
    use strassen::engine::Engine;
    use strassen::exec::{
        ExecTarget, HardwareBudget, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    #[test]
    fn qwen_image_vae_encode_and_decode_bind_cleanly_on_sm120() {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let cfg_21 = QwenImageVaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true, true],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.5, 2.0, 0.8, 1.2],
        };
        let cfg_rgb = QwenImageVaeConfig {
            in_channels: 3,
            out_channels: 3,
            dim_mult: vec![1, 2, 2],
            temperal_downsample: vec![false, true],
            is_residual: false,
            conv_weights_2d: false,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
            ..cfg_21.clone()
        };
        for (enc, act_dt, expect_conv2d) in [
            (WeightEncoding::F16, DType::Fp16, "cudnn_conv2d_f16_ex"),
            (WeightEncoding::Bf16, DType::Bf16, "cudnn_conv2d_bf16_ex"),
        ] {
            let check = |g: &strassen::OpGraph, expect: &[usize], check_conv2d: bool| {
                assert_eq!(g.value_desc(g.outputs[0]).unwrap().shape, expect);
                let ladder = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget, |_, _| {
                    Ok(1 << 20)
                })
                .expect("plans on sm_120");
                if check_conv2d {
                    assert!(
                        ladder
                            .primary()
                            .unwrap()
                            .arena
                            .kernel_choices
                            .iter()
                            .any(|c| c.kernel_id == expect_conv2d),
                        "expected {expect_conv2d} in planned kernels for {act_dt}"
                    );
                }
                for plan in ladder.plans().unwrap() {
                    bind_cuda_plan(g, plan).expect("binds on sm_120");
                }
            };
            for (cfg, hp, wp) in [(&cfg_21, 16usize, 16usize), (&cfg_rgb, 8usize, 8usize)] {
                let s = cfg.spatial_scale_factor() as usize;
                let rgb = TensorDesc::new(vec![1, cfg.in_channels, hp, wp], act_dt, Layout::Nchw);
                let enc_g = |r: &dyn WeightResolver| {
                    Ops::record(&[("rgb", rgb.clone())], r, |o, xs| {
                        qwen_image_vae_encode(o, xs[0], cfg)
                    })
                    .unwrap()
                };
                let enc_g = enc_g(&sized_weights_with(&enc_g(&ProbeWeightResolver), enc));
                check(&enc_g, &[1, cfg.z_dim, hp / s, wp / s], cfg.conv_weights_2d);
                let lat = TensorDesc::new(
                    vec![1, cfg.z_dim, hp / s, wp / s],
                    act_dt,
                    Layout::Nchw,
                );
                let dec_g = |r: &dyn WeightResolver| {
                    Ops::record(&[("latent", lat.clone())], r, |o, xs| {
                        qwen_image_vae_decode(o, xs[0], cfg)
                    })
                    .unwrap()
                };
                let dec_g = dec_g(&sized_weights_with(&dec_g(&ProbeWeightResolver), enc));
                check(&dec_g, &[1, cfg.out_channels, hp, wp], cfg.conv_weights_2d);
            }
        }
    }

    #[test]
    fn postprocess_decoded_nchw_f32_snaps_alpha_and_rejects_non_finite() {
        let (h, w) = (2, 2);
        let mut opaque = vec![0.0_f32; 4 * h * w];
        opaque[3 * h * w..].fill(1.0);
        let img_rgb = postprocess_decoded_nchw_f32(&opaque, 4, h, w).unwrap();
        assert_eq!(img_rgb.format, PixelFormat::Rgb8);

        let mut trans = vec![0.0_f32; 4 * h * w];
        trans[3 * h * w] = -1.0; // a=0 -> 0
        trans[3 * h * w + 1] = -0.99; // a<=4 -> snapped to 0
        trans[3 * h * w + 2] = 0.99; // a>=251 -> snapped to 255
        trans[3 * h * w + 3] = 0.0; // mid alpha preserved
        let img_rgba = postprocess_decoded_nchw_f32(&trans, 4, h, w).unwrap();
        assert_eq!(img_rgba.format, PixelFormat::Rgba8);
        assert_eq!(img_rgba.data[3], 0);
        assert_eq!(img_rgba.data[7], 0);
        assert_eq!(img_rgba.data[11], 255);

        let mut with_nan = opaque.clone();
        with_nan[0] = f32::NAN;
        assert!(postprocess_decoded_nchw_f32(&with_nan, 4, h, w).is_err());

        let mut with_inf = opaque;
        with_inf[1] = f32::INFINITY;
        assert!(postprocess_decoded_nchw_f32(&with_inf, 4, h, w).is_err());
    }

    #[test]
    fn qwen_image_vae_denorm_validates_63_64_65_channel_bounds() {
        let r = MemoryWeightResolver::new();
        let mean_64 = vec![0.25_f32; 64];
        let std_64 = vec![1.5_f32; 64];

        let ok_64 = Ops::record(
            &[(
                "z",
                TensorDesc::new(vec![1, 64, 2, 2], DType::Bf16, Layout::Nchw),
            )],
            &r,
            |o, xs| affine_channels(o, xs[0], &mean_64, &std_64, false),
        );
        assert!(ok_64.is_ok(), "64-channel denorm must succeed");

        for bad_c in [63usize, 65] {
            let err = Ops::record(
                &[(
                    "z",
                    TensorDesc::new(vec![1, bad_c, 2, 2], DType::Bf16, Layout::Nchw),
                )],
                &r,
                |o, xs| affine_channels(o, xs[0], &mean_64, &std_64, false),
            )
            .expect_err("channel mismatch must refuse before indexing");
            assert!(
                matches!(err, AuthorError::InvalidShape { .. }),
                "bad_c={bad_c}: got {err:?}"
            );
        }

        let cfg_64 = QwenImageVaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim: 64,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false],
            is_residual: false,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: mean_64,
            latents_std: std_64,
        };
        for bad_c in [63usize, 65] {
            let err = Ops::record(
                &[(
                    "z",
                    TensorDesc::new(vec![1, bad_c, 2, 2], DType::Bf16, Layout::Nchw),
                )],
                &r,
                |o, xs| qwen_image_vae_decode(o, xs[0], &cfg_64),
            )
            .expect_err("qwen_image_vae_decode must reject mismatched z_dim before affine");
            assert!(matches!(err, AuthorError::InvalidShape { .. }));
        }
    }

    #[test]
    fn qwen_image_vae_decode_and_encode_fall_back_to_bf16_on_fp16_overflow() {
        let cfg = QwenImageVaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1],
            num_res_blocks: 1,
            temperal_downsample: vec![],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let enc_probe = Ops::record(
            &[("x", TensorDesc::new(vec![1, 4, 2, 2], DType::F32, Layout::Nchw))],
            &ProbeWeightResolver,
            |o, xs| qwen_image_vae_encode_moments(o, xs[0], &cfg),
        )
        .unwrap();
        let dec_probe = Ops::record(
            &[("z", TensorDesc::new(vec![1, 4, 2, 2], DType::F32, Layout::Nchw))],
            &ProbeWeightResolver,
            |o, xs| qwen_image_vae_decode_raw(o, xs[0], &cfg),
        )
        .unwrap();

        let store = CheckpointWeightStore::new();
        for g in [&enc_probe, &dec_probe] {
            for w in derive_manifest_from_graph(g, |_| false).unwrap().weights {
                let mut shape = w.shape.to_vec();
                if w.key.ends_with(".gamma") {
                    shape.resize(if w.key.ends_with(".norm.gamma") { 3 } else { 4 }, 1);
                }
                let n: usize = shape.iter().product();
                let val = if w.key == "encoder.conv_in.weight" || w.key == "decoder.conv_in.weight" {
                    1000.0_f32
                } else if w.key == "post_quant_conv.weight"
                    || w.key == "quant_conv.weight"
                    || w.key.ends_with(".gamma")
                {
                    1.0_f32
                } else if w.key.ends_with(".bias") {
                    0.0_f32
                } else {
                    0.05_f32
                };
                store.insert_f32("vae", &w.key, shape, &vec![val; n]).unwrap();
            }
        }
        store
            .mount_cast_slot("vae_bf16", "vae", WeightEncoding::Bf16, |_| true)
            .unwrap();
        store
            .mount_cast_slot("vae", "vae", WeightEncoding::F16, |_| true)
            .unwrap();

        let budget = HardwareBudget {
            usable_vram_bytes: 256 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 0.1,
        };
        let mut session = AuthorSession::new(
            Engine::cpu(SmArch::Sm120),
            RequestSpec::new(1, OperationId::new("test", "qwen_fb"), budget),
        );
        session.rebind_weights(Arc::new(store));
        let mut host = SessionRequestHost::new(&mut session);

        let (fp16_dec_raw_finite, fp16_enc_raw_finite, dec_host, enc_host) =
            with_request(&mut host, |req| {
                let z_nchw = block_on_ready(
                    req.import(
                        HostTensor::from_f32(&[100.0_f32; 16], [1, 4, 2, 2])?
                            .with_layout(Layout::Nchw),
                    ),
                )?;
                let raw_fp16 = block_on_ready(req.compute(&z_nchw, |ops, z| {
                    qwen_image_vae_decode_raw(&ops.slot("vae")?, z, &cfg)
                }))?;
                let raw_dec_finite = block_on_ready(req.readback(&raw_fp16))?.is_finite();

                let rgb_ht =
                    HostTensor::from_f32(&[100.0_f32; 16], [1, 4, 2, 2])?.with_layout(Layout::Nchw);
                let rgb_dev = block_on_ready(req.import(rgb_ht.clone()))?;
                let raw_enc_fp16 = block_on_ready(req.compute(&rgb_dev, |ops, x| {
                    qwen_image_vae_encode_moments(&ops.slot("vae")?, x, &cfg)
                }))?;
                let raw_enc_finite = block_on_ready(req.readback(&raw_enc_fp16))?.is_finite();

                let packed_z = block_on_ready(
                    req.import(HostTensor::from_f32(&[100.0_f32; 16], [1, 4, 4])?),
                )?;
                let dec_out = block_on_ready(qwen_image_vae_decode_packed_on_request(
                    req, "vae", &packed_z, 2, 2, &cfg,
                ))?;

                let enc_dev = block_on_ready(qwen_image_vae_encode_packed_on_request(
                    req, "vae", &rgb_ht, &cfg,
                ))?;
                let enc_out = block_on_ready(req.readback(&enc_dev))?;
                Ok::<_, AuthorError>((raw_dec_finite, raw_enc_finite, dec_out, enc_out))
            })
            .unwrap();

        assert!(
            !fp16_dec_raw_finite,
            "synthetic Qwen overflow test must genuinely overflow FP16 decode before fallback"
        );
        assert!(
            !fp16_enc_raw_finite,
            "synthetic Qwen overflow test must genuinely overflow FP16 encode before fallback"
        );
        assert_eq!(dec_host.dtype(), DType::Bf16);
        assert!(dec_host.is_finite(), "BF16 fallback decode must be finite");
        assert_eq!(enc_host.dtype(), DType::Bf16);
        assert!(enc_host.is_finite(), "BF16 fallback encode must be finite");
    }
}
