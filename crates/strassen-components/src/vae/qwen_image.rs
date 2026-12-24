//! `AutoencoderKLQwenImage21` (238-tensor RGBA 16x) and `AutoencoderKLQwenImage` (194-tensor RGB 8x)
//! configuration and decoded-pixel conversion; [`super::qwen_image_net`] is the encoder and decoder.
//!
//! The RGBA decoder's activations reach about 3.7e6, past FP16's 65504, so `Fp16` is refused for it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::DType;
use tensorfs::format::Component;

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

/// Canonical 194-tensor count of `AutoencoderKLQwenImage` (`krea-2` / `qwen-image` / `anima`).
pub const QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS: usize = 194;

/// Default epsilon for `QwenImage21RMS_norm` (`(1e-12)^2 = 1e-24` inside `sqrt(mean(x^2) + eps)`,
/// matching Diffusers `F.normalize(..., eps=1e-12)` accurately while staying safely above F32 subnormals).
pub const QWEN2_VAE_RMS_NORM_EPS: f32 = 1e-24;

/// Alpha noise snap band on decoded RGBA8 images: `<= 4 -> 0`, `>= 251 -> 255`.
pub const QWEN2_VAE_ALPHA_NOISE_BAND: u8 = 4;

/// Fraction of pixels with `alpha < 0.5` above which a decoded 4-channel canvas is kept as RGBA8.
pub const QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD: f64 = 0.001;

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

/// Structural configuration covering both the canonical 238-tensor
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
        let json: serde_json::Value = component
            .config_as()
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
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

    #[test]
    fn config_is_inferred_from_the_checkpoint_tensors() {
        let (class_name, tensors) =
            parse_family_vae_keys(include_str!("../../../tensorfs-tools/families/qwen-image-2.json"));
        let component = Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.41.0", class_name.as_str()),
            config: Config::new(),
            tensors: tensors
                .into_iter()
                .map(|(key, shape)| FsTensor {
                    key,
                    dtype: Dtype::BF16,
                    shape,
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 0 }),
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let inferred = QwenImage21VaeConfig::from_component(&component).unwrap();
        assert_eq!(inferred, QwenImage21VaeConfig::qwen_image_21());
    }

    #[test]
    fn fp16_is_refused_for_the_rgba_vae_only() {
        let err = validate_vae_dtype(DType::Fp16).unwrap_err().to_string();
        assert!(err.contains("Fp16") && err.contains("3.7e6"), "unexpected error: {err}");
        let rgba = QwenImage21VaeConfig::qwen_image_21();
        let rgb = QwenImage21VaeConfig::qwen_image_rgb();
        assert!(validate_vae_dtype_for_config(&rgba, DType::Fp16).is_err());
        assert!(validate_vae_dtype_for_config(&rgba, DType::Bf16).is_ok());
        assert!(validate_vae_dtype_for_config(&rgb, DType::Fp16).is_ok());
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
}
