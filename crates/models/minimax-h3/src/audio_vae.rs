//! Strict-FP32 MiniMax-H3 Audio VAE (`AutoencoderKLMiniMaxH3Audio`) on `strassen::v1`.
//!
//! Architecture (1,087 FP32 checkpoint tensors, exact bijection with
//! `crates/tensorfs/families/minimax-h3.json` and Diffusers `AutoencoderKLMiniMaxH3Audio`):
//! - **Waveform-in / waveform-out at 32 kHz stereo (`batch = 2`)**, `hop = 800` samples/tick
//!   (`40 Hz` latent ticks), **NO mel spectrogram, NO separate vocoder**.
//! - **STRICT FP32 THROUGHOUT (`DType::F32` enforced loudly):** BF16/FP16 downcasting causes
//!   ~20 dB quieter distorted decodes on weight-normed convolutions & Snake activations.
//! - **Weight-norm folding at load time:** `w = weight_g * weight_v / ||weight_v||_2` along
//!   `dim = 0` (per output channel for `Conv1d`, per input channel for `ConvTranspose1d`).
//! - **Encoder (`H3AudioEncoder`):**
//!   - DAC 5-stage strided `Conv1d` (`strides = [2, 4, 4, 5, 5]`, `hop = 800`) + dilated residual
//!     units (`d = 1, 3, 9`) + `Snake1d`
//!   - `pre_block` (8-head causal self-attention with head mean-pool +
//!     `adaptive_avg_pool1d(head_dim -> latent_channels)` + LayerNorm + tanh-GeGLU MLP)
//!   - `mean_proj(32 -> 32)` -> posterior **mean** (`.mode()`, NEVER sampled) ->
//!     per-channel `(z - latents_mean) / latents_std` -> stereo channel-major `[2 * N_aud, 32]`.
//! - **Decoder (`H3AudioDecoder`):**
//!   - Unpack `[2 * N_aud, 32]` -> `[2, 32, N_aud]` -> denormalize `z * latents_std + latents_mean`
//!   - `dec_in_proj(32 -> 2048)` -> BigVGAN `conv_pre` -> 7-stage `ConvTranspose1d`
//!     (`upsample_rates = [5, 5, 2, 2, 2, 2, 2]`, `kernel_sizes = [9, 9, 4, 4, 4, 4, 4]`)
//!   - Each stage runs 3 parallel `AMPBlock1` (`k = 3, 7, 11`, `d = 1, 3, 5`) with anti-aliased
//!     `Activation1d(SnakeBeta)`: 2× Kaiser-sinc replicate-padded upsample (`k = 12`) ->
//!     `SnakeBeta(exp(alpha), exp(beta))` -> 2× Kaiser-sinc replicate-padded downsample (`k = 12`)
//!   - Final `Activation1d` -> bias-free `conv_post` -> `clamp(-1.0, 1.0)` -> 32 kHz stereo F32 PCM.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, add_in_place, cat,
    clamp_in_place, copy_into, kaiser_sinc_resample1d, pad_1d_replicate, scale_in_place,
    snake_beta, snake1d,
};
use strassen::v1::tensor::{DType, DimVec, Tensor};
use strassen::v1::weights::{
    BlockGroupManifest, PinnedModule, WeightLoader, WeightManifest, WeightTensor,
};

use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_LATENTS_PER_SECOND, H3_AUDIO_SAMPLING_RATE, MinimaxH3Error, Result,
};

/// Exact canonical tensor count of `AutoencoderKLMiniMaxH3Audio` in
/// `crates/tensorfs/families/minimax-h3.json`.
pub const H3_AUDIO_VAE_CANONICAL_TENSOR_COUNT: usize = 1087;

/// Official 32-channel per-channel audio latent means (`model-config.json`).
pub const H3_AUDIO_LATENTS_MEAN: [f32; 32] = [
    -0.020_211_687,
    0.387_646_65,
    -0.043_982_798,
    -0.285_915_14,
    0.081_796_86,
    -0.357_826_4,
    0.040_623_81,
    -0.015_525_345,
    -0.223_362_48,
    0.182_100_68,
    0.294_177_86,
    -0.079_011_68,
    -0.056_815_074,
    -0.369_902_82,
    -0.316_163_15,
    0.590_595_1,
    -0.052_139_57,
    0.013_673_16,
    -0.036_916_48,
    0.097_326_61,
    -0.339_466_24,
    -0.306_856_78,
    -0.245_045_99,
    -0.034_698_524,
    0.028_680_322,
    -0.212_177_8,
    -0.167_826_31,
    0.322_128_8,
    -0.122_305_59,
    0.435_660_5,
    -0.050_259_92,
    0.397_925_82,
];

/// Official 32-channel per-channel audio latent standard deviations (`model-config.json`).
pub const H3_AUDIO_LATENTS_STD: [f32; 32] = [
    1.689_552_4,
    2.762_637_4,
    1.794_534_4,
    1.680_168_2,
    1.639_022_7,
    2.778_829_8,
    1.765_909,
    1.619_975_8,
    2.633_652_4,
    1.853_935_7,
    2.505_649_8,
    1.811_019_2,
    1.957_965_8,
    1.668_549_8,
    1.492_247,
    3.298_670_3,
    1.949_180_5,
    1.872_000_3,
    1.833_408,
    1.648_807,
    1.617_695_8,
    1.913_145,
    1.569_524_5,
    1.694_366,
    1.831_842_1,
    1.554_063_8,
    1.934_493,
    1.599_198_2,
    1.718_046,
    1.630_722,
    1.866_122_6,
    1.561_376_8,
];

const LAYER_NORM_EPS: f32 = 1e-5;

/// Complete structural hyperparameters of `AutoencoderKLMiniMaxH3Audio`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3AudioVaeConfig {
    pub sampling_rate: u32,
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub latent_channels: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub decoder_kernel_sizes: Vec<usize>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub activation_upsample_ratio: usize,
    pub activation_kernel_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl Default for H3AudioVaeConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl H3AudioVaeConfig {
    /// Canonical MiniMax-H3 Audio VAE config matching `crates/tensorfs/families/minimax-h3.json`
    /// and `model-config.json` (1,087 FP32 tensors, 32 kHz, hop = 800, 40 Hz latent rate).
    pub fn canonical() -> Self {
        Self {
            sampling_rate: H3_AUDIO_SAMPLING_RATE,
            encoder_dim: 64,
            encoder_rates: vec![2, 4, 4, 5, 5],
            latent_dim: 2048,
            latent_channels: 32,
            num_attention_heads: 8,
            mlp_ratio: 2,
            decoder_dim: 1024,
            decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
            decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            activation_upsample_ratio: 2,
            activation_kernel_size: 12,
            latents_mean: H3_AUDIO_LATENTS_MEAN.to_vec(),
            latents_std: H3_AUDIO_LATENTS_STD.to_vec(),
        }
    }

    /// Tiny-channel configuration preserving the exact 5-stage DAC (`[2, 4, 4, 5, 5]`) and
    /// 7-stage BigVGAN (`[5, 5, 2, 2, 2, 2, 2]`) `hop = 800` topology for fast CPU unit tests.
    pub fn tiny_hop800() -> Self {
        Self {
            sampling_rate: H3_AUDIO_SAMPLING_RATE,
            encoder_dim: 1,
            encoder_rates: vec![2, 4, 4, 5, 5],
            latent_dim: 16,
            latent_channels: 4,
            num_attention_heads: 2,
            mlp_ratio: 2,
            decoder_dim: 128,
            decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
            decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            activation_upsample_ratio: 2,
            activation_kernel_size: 12,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        }
    }

    /// Total waveform-to-latent hop length (`prod(encoder_rates)` = 800 for canonical).
    #[inline]
    pub fn hop_length(&self) -> usize {
        self.encoder_rates.iter().copied().product()
    }

    /// Latent frames per second (`sampling_rate / hop_length` = 40 for canonical).
    #[inline]
    pub fn latents_per_second(&self) -> u32 {
        self.sampling_rate
            .checked_div(self.hop_length() as u32)
            .unwrap_or(H3_AUDIO_LATENTS_PER_SECOND)
    }

    /// Validate structural invariants of the audio VAE configuration.
    pub fn validate(&self) -> Result<()> {
        if self.sampling_rate == 0 {
            return Err(MinimaxH3Error::Config(
                "audio VAE sampling_rate must be positive".into(),
            ));
        }
        if self.encoder_dim == 0 || self.encoder_rates.is_empty() {
            return Err(MinimaxH3Error::Config(
                "audio VAE encoder_dim and encoder_rates must be non-empty/positive".into(),
            ));
        }
        if self.decoder_dim == 0 || self.decoder_rates.is_empty() {
            return Err(MinimaxH3Error::Config(
                "audio VAE decoder_dim and decoder_rates must be non-empty/positive".into(),
            ));
        }
        if self.decoder_rates.len() != self.decoder_kernel_sizes.len() {
            return Err(MinimaxH3Error::Config(format!(
                "decoder_rates len ({}) != decoder_kernel_sizes len ({})",
                self.decoder_rates.len(),
                self.decoder_kernel_sizes.len()
            )));
        }
        let enc_hop: usize = self.encoder_rates.iter().copied().product();
        let dec_hop: usize = self.decoder_rates.iter().copied().product();
        if enc_hop == 0 || enc_hop != dec_hop {
            return Err(MinimaxH3Error::Config(format!(
                "encoder hop ({enc_hop}) must be positive and equal decoder hop ({dec_hop})"
            )));
        }
        if self.latent_dim == 0
            || self.latent_channels == 0
            || !self.latent_dim.is_multiple_of(self.latent_channels)
        {
            return Err(MinimaxH3Error::Config(format!(
                "latent_dim ({}) must be a positive multiple of latent_channels ({})",
                self.latent_dim, self.latent_channels
            )));
        }
        if self.num_attention_heads == 0 || !self.latent_dim.is_multiple_of(self.num_attention_heads)
        {
            return Err(MinimaxH3Error::Config(format!(
                "latent_dim ({}) must be divisible by num_attention_heads ({})",
                self.latent_dim, self.num_attention_heads
            )));
        }
        if self.mlp_ratio == 0 {
            return Err(MinimaxH3Error::Config(
                "audio VAE mlp_ratio must be >= 1".into(),
            ));
        }
        let min_dec_divisor = 1usize
            .checked_shl(self.decoder_rates.len() as u32)
            .ok_or_else(|| MinimaxH3Error::Config("too many decoder stages".into()))?;
        if !self.decoder_dim.is_multiple_of(min_dec_divisor) {
            return Err(MinimaxH3Error::Config(format!(
                "decoder_dim ({}) must be divisible by 2^{} ({min_dec_divisor})",
                self.decoder_dim,
                self.decoder_rates.len()
            )));
        }
        for (&r, &k) in self.decoder_rates.iter().zip(self.decoder_kernel_sizes.iter()) {
            if r == 0 || k < r || !(k - r).is_multiple_of(2) {
                return Err(MinimaxH3Error::Config(format!(
                    "decoder upsample kernel ({k}) and rate ({r}) must satisfy k >= r and even (k - r)"
                )));
            }
        }
        if self.resblock_kernel_sizes.is_empty()
            || self.resblock_kernel_sizes.len() != self.resblock_dilation_sizes.len()
        {
            return Err(MinimaxH3Error::Config(
                "resblock_kernel_sizes and resblock_dilation_sizes must have equal non-zero length"
                    .into(),
            ));
        }
        for (&rk, dils) in self
            .resblock_kernel_sizes
            .iter()
            .zip(self.resblock_dilation_sizes.iter())
        {
            if rk == 0 || rk.is_multiple_of(2) {
                return Err(MinimaxH3Error::Config(format!(
                    "resblock kernel size ({rk}) must be a positive odd integer"
                )));
            }
            if dils.is_empty() || dils.contains(&0) {
                return Err(MinimaxH3Error::Config(format!(
                    "resblock dilation sizes ({dils:?}) must be non-empty with all dilations >= 1"
                )));
            }
        }
        if self.activation_upsample_ratio == 0
            || self.activation_kernel_size < self.activation_upsample_ratio
            || !self
                .activation_kernel_size
                .is_multiple_of(self.activation_upsample_ratio)
        {
            return Err(MinimaxH3Error::Config(format!(
                "activation_kernel_size ({}) must be a positive multiple of activation_upsample_ratio ({})",
                self.activation_kernel_size, self.activation_upsample_ratio
            )));
        }
        if self.latents_mean.len() != self.latent_channels
            || self.latents_std.len() != self.latent_channels
        {
            return Err(MinimaxH3Error::Config(format!(
                "latents_mean ({}) and latents_std ({}) must match latent_channels ({})",
                self.latents_mean.len(),
                self.latents_std.len(),
                self.latent_channels
            )));
        }
        if self.latents_std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(MinimaxH3Error::Config(
                "latents_std entries must all be finite and strictly positive".into(),
            ));
        }
        Ok(())
    }

    /// Output channel width at the end of the DAC encoder stack (`encoder_dim * 2^stages`).
    pub fn encoder_final_channels(&self) -> usize {
        self.encoder_dim << self.encoder_rates.len()
    }

    /// Output channel width after the final BigVGAN upsample stage (`decoder_dim / 2^stages`).
    pub fn decoder_final_channels(&self) -> usize {
        self.decoder_dim >> self.decoder_rates.len()
    }
}

// ============================================================================
// Strict FP32 Enforcement, Weight-Norm Folding & Kaiser-Sinc Filter Math
// ============================================================================

/// Enforce strict `DType::F32` on any audio VAE tensor — refuses BF16/F16 loudly.
pub fn enforce_strict_f32(tensor: &Tensor, label: &str) -> Result<()> {
    if tensor.dtype() != DType::F32 {
        return Err(MinimaxH3Error::Config(format!(
            "MiniMax-H3 Audio VAE requires strict DType::F32 for {label} (got {}); BF16/FP16 degrades output by ~20 dB and is refused",
            tensor.dtype()
        )));
    }
    Ok(())
}

/// Fold PyTorch `torch.nn.utils.weight_norm(..., dim=0)` at load time:
/// `w[i, ...] = (weight_g[i] / ||weight_v[i, ...]||_2) * weight_v[i, ...]`.
///
/// Works identically for `Conv1d` (`dim0 = out_channels`, `inner_stride = in_channels * kernel`)
/// and `ConvTranspose1d` (`dim0 = in_channels`, `inner_stride = out_channels * kernel`).
pub fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
    inner_stride: usize,
) -> Result<Vec<f32>> {
    if weight_g.len() != dim0 {
        return Err(MinimaxH3Error::Config(format!(
            "weight_g length {} != dim0 {dim0}",
            weight_g.len()
        )));
    }
    let expected_v = dim0
        .checked_mul(inner_stride)
        .ok_or_else(|| MinimaxH3Error::Config("weight_v size overflow".into()))?;
    if weight_v.len() != expected_v {
        return Err(MinimaxH3Error::Config(format!(
            "weight_v length {} != dim0 ({dim0}) * inner_stride ({inner_stride}) = {expected_v}",
            weight_v.len()
        )));
    }
    let mut folded = vec![0.0f32; expected_v];
    for i in 0..dim0 {
        let row = &weight_v[i * inner_stride..(i + 1) * inner_stride];
        let mut sq_sum = 0.0f64;
        for &v in row {
            let vf = f64::from(v);
            sq_sum += vf * vf;
        }
        let norm = sq_sum.sqrt();
        let scale = if norm > 0.0 {
            f64::from(weight_g[i]) / norm
        } else {
            0.0
        };
        let dst = &mut folded[i * inner_stride..(i + 1) * inner_stride];
        for (o, &v) in dst.iter_mut().zip(row.iter()) {
            *o = (f64::from(v) * scale) as f32;
        }
    }
    Ok(folded)
}

/// Modified Bessel function of the first kind of order 0 (`I_0(x)`), accurate to full `f64`
/// machine precision across Kaiser window `beta` values.
fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x_sq = half_x * half_x;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..=50 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term <= 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Kaiser-windowed sinc low-pass filter (`[kernel_size]`), arithmetically identical to
/// `autoencoder_kl_minimax_h3_audio.py::kaiser_sinc_filter1d` (`alias-free-torch`).
pub fn kaiser_sinc_filter1d(cutoff: f64, half_width: f64, kernel_size: usize) -> Vec<f32> {
    if kernel_size == 0 {
        return Vec::new();
    }
    let half_size = (kernel_size / 2) as f64;
    let attenuation = 2.285 * (half_size - 1.0) * std::f64::consts::PI * (4.0 * half_width) + 7.95;
    let beta = if attenuation > 50.0 {
        0.1102 * (attenuation - 8.7)
    } else if attenuation >= 21.0 {
        0.5842 * (attenuation - 21.0).powf(0.4) + 0.07886 * (attenuation - 21.0)
    } else {
        0.0
    };
    let denom = bessel_i0(beta);
    let mut filter = Vec::with_capacity(kernel_size);
    let mut sum = 0.0f64;
    for n in 0..kernel_size {
        let w = if kernel_size == 1 {
            1.0
        } else {
            let ratio = 2.0 * (n as f64) / ((kernel_size - 1) as f64) - 1.0;
            let arg = (1.0 - ratio * ratio).max(0.0).sqrt();
            bessel_i0(beta * arg) / denom
        };
        let t = if kernel_size.is_multiple_of(2) {
            (n as f64) - half_size + 0.5
        } else {
            (n as f64) - half_size
        };
        let x = 2.0 * cutoff * t;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            let px = std::f64::consts::PI * x;
            px.sin() / px
        };
        let val = 2.0 * cutoff * w * sinc;
        filter.push(val);
        sum += val;
    }
    let inv_sum = if sum.abs() > 0.0 { 1.0 / sum } else { 1.0 };
    filter.into_iter().map(|v| (v * inv_sum) as f32).collect()
}

// ============================================================================
// Checkpoint Weight Manifest Declaration (Exact 1,087-Key Bijection)
// ============================================================================

/// Declared checkpoint weight handles for `AutoencoderKLMiniMaxH3Audio` (exact 1,087 keys in
/// canonical config, strict `DType::F32`).
#[derive(Debug, Clone)]
pub struct H3AudioVaeDeclaredWeights {
    pub total_tensors: usize,
    pub weights: Vec<WeightTensor>,
}

fn push_wn_conv1d_weights(
    loader: &WeightLoader,
    out: &mut Vec<WeightTensor>,
    prefix: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
    has_bias: bool,
) -> Result<()> {
    let p = loader.pp(prefix);
    if has_bias {
        out.push(p.tensor_dtype("bias", [out_c], DType::F32)?);
    }
    out.push(p.tensor_dtype("weight_g", [out_c, 1, 1], DType::F32)?);
    out.push(p.tensor_dtype("weight_v", [out_c, in_c, k], DType::F32)?);
    Ok(())
}

/// Declare all checkpoint weights of `AutoencoderKLMiniMaxH3Audio` onto `loader` in strict
/// `DType::F32`, matching `crates/tensorfs/families/minimax-h3.json` 1-to-1.
pub fn declare_audio_vae_weights(
    cfg: &H3AudioVaeConfig,
    loader: &WeightLoader,
) -> Result<H3AudioVaeDeclaredWeights> {
    cfg.validate()?;
    let mut out = Vec::with_capacity(H3_AUDIO_VAE_CANONICAL_TENSOR_COUNT);

    // --- 1. DAC Encoder (147 tensors in canonical config) ---
    push_wn_conv1d_weights(loader, &mut out, "encoder.block.0", cfg.encoder_dim, 1, 7, true)?;
    let mut ch = cfg.encoder_dim;
    for (stage_idx, &stride) in cfg.encoder_rates.iter().enumerate() {
        let block_idx = stage_idx + 1;
        let out_c = ch * 2;
        for res_idx in 0..3 {
            let base = format!("encoder.block.{block_idx}.block.{res_idx}.block");
            out.push(loader.tensor_dtype(&format!("{base}.0.alpha"), [1, ch, 1], DType::F32)?);
            push_wn_conv1d_weights(loader, &mut out, &format!("{base}.1"), ch, ch, 7, true)?;
            out.push(loader.tensor_dtype(&format!("{base}.2.alpha"), [1, ch, 1], DType::F32)?);
            push_wn_conv1d_weights(loader, &mut out, &format!("{base}.3"), ch, ch, 1, true)?;
        }
        out.push(loader.tensor_dtype(
            &format!("encoder.block.{block_idx}.block.3.alpha"),
            [1, ch, 1],
            DType::F32,
        )?);
        push_wn_conv1d_weights(
            loader,
            &mut out,
            &format!("encoder.block.{block_idx}.block.4"),
            out_c,
            ch,
            2 * stride,
            true,
        )?;
        ch = out_c;
    }
    let post_snake_idx = cfg.encoder_rates.len() + 1;
    let post_conv_idx = cfg.encoder_rates.len() + 2;
    out.push(loader.tensor_dtype(
        &format!("encoder.block.{post_snake_idx}.alpha"),
        [1, ch, 1],
        DType::F32,
    )?);
    push_wn_conv1d_weights(
        loader,
        &mut out,
        &format!("encoder.block.{post_conv_idx}"),
        cfg.latent_dim,
        ch,
        3,
        true,
    )?;

    // --- 2. pre_block + latent projections (28 tensors) ---
    let ld = cfg.latent_dim;
    let lc = cfg.latent_channels;
    let mlp_h = lc * cfg.mlp_ratio;

    for (name, shape) in [
        ("pre_block.norm1.weight", vec![ld]),
        ("pre_block.norm1.bias", vec![ld]),
        ("pre_block.attn.qkv.weight", vec![3 * ld, ld]),
        ("pre_block.attn.q_bias", vec![ld]),
        ("pre_block.attn.zero_k_bias", vec![ld]),
        ("pre_block.attn.v_bias", vec![ld]),
        ("pre_block.attn.proj.weight", vec![lc, lc]),
        ("pre_block.attn.proj.bias", vec![lc]),
        ("pre_block.proj.weight", vec![lc, ld]),
        ("pre_block.proj.bias", vec![lc]),
        ("pre_block.norm3.weight", vec![ld]),
        ("pre_block.norm3.bias", vec![ld]),
        ("pre_block.norm2.weight", vec![lc]),
        ("pre_block.norm2.bias", vec![lc]),
        ("pre_block.mlp.norm.weight", vec![lc]),
        ("pre_block.mlp.norm.bias", vec![lc]),
        ("pre_block.mlp.w0.weight", vec![mlp_h, lc]),
        ("pre_block.mlp.w0.bias", vec![mlp_h]),
        ("pre_block.mlp.w1.weight", vec![mlp_h, lc]),
        ("pre_block.mlp.w1.bias", vec![mlp_h]),
        ("pre_block.mlp.w2.weight", vec![lc, mlp_h]),
        ("pre_block.mlp.w2.bias", vec![lc]),
        ("mean_proj.weight", vec![lc, lc, 1]),
        ("mean_proj.bias", vec![lc]),
        ("logs_proj.weight", vec![lc, lc, 1]),
        ("logs_proj.bias", vec![lc]),
        ("dec_in_proj.weight", vec![ld, lc, 1]),
        ("dec_in_proj.bias", vec![ld]),
    ] {
        out.push(loader.tensor_dtype(name, shape.as_slice(), DType::F32)?);
    }

    // --- 3. BigVGAN Decoder (912 tensors in canonical config) ---
    push_wn_conv1d_weights(loader, &mut out, "decoder.conv_pre", cfg.decoder_dim, ld, 7, true)?;

    let act_k = cfg.activation_kernel_size;
    let num_kernels = cfg.resblock_kernel_sizes.len();
    for (i, &k_up) in cfg.decoder_kernel_sizes.iter().enumerate() {
        let in_c = cfg.decoder_dim >> i;
        let out_c = cfg.decoder_dim >> (i + 1);
        let up_p = loader.pp(format!("decoder.ups.{i}.0"));
        out.push(up_p.tensor_dtype("bias", [out_c], DType::F32)?);
        out.push(up_p.tensor_dtype("weight_g", [in_c, 1, 1], DType::F32)?);
        out.push(up_p.tensor_dtype("weight_v", [in_c, out_c, k_up], DType::F32)?);

        for j in 0..num_kernels {
            let rb_idx = i * num_kernels + j;
            let rk = cfg.resblock_kernel_sizes[j];
            let num_dil = cfg.resblock_dilation_sizes[j].len();
            for d_idx in 0..num_dil {
                push_wn_conv1d_weights(
                    loader,
                    &mut out,
                    &format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}"),
                    out_c,
                    out_c,
                    rk,
                    true,
                )?;
                push_wn_conv1d_weights(
                    loader,
                    &mut out,
                    &format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}"),
                    out_c,
                    out_c,
                    rk,
                    true,
                )?;
            }
            for a_idx in 0..(2 * num_dil) {
                let ap = loader.pp(format!("decoder.resblocks.{rb_idx}.activations.{a_idx}"));
                out.push(ap.tensor_dtype("act.alpha", [out_c], DType::F32)?);
                out.push(ap.tensor_dtype("act.beta", [out_c], DType::F32)?);
                out.push(ap.tensor_dtype("upsample.filter", [1, 1, act_k], DType::F32)?);
                out.push(ap.tensor_dtype("downsample.lowpass.filter", [1, 1, act_k], DType::F32)?);
            }
        }
    }

    let final_c = cfg.decoder_final_channels();
    let act_post = loader.pp("decoder.activation_post");
    out.push(act_post.tensor_dtype("act.alpha", [final_c], DType::F32)?);
    out.push(act_post.tensor_dtype("act.beta", [final_c], DType::F32)?);
    out.push(act_post.tensor_dtype("upsample.filter", [1, 1, act_k], DType::F32)?);
    out.push(act_post.tensor_dtype("downsample.lowpass.filter", [1, 1, act_k], DType::F32)?);

    // Note: `decoder.conv_post` has NO bias in MiniMax-H3 Audio VAE!
    push_wn_conv1d_weights(loader, &mut out, "decoder.conv_post", 1, final_c, 7, false)?;

    Ok(H3AudioVaeDeclaredWeights {
        total_tensors: out.len(),
        weights: out,
    })
}

/// Build the single-source-of-truth [`WeightManifest`] for `AutoencoderKLMiniMaxH3Audio`.
pub fn audio_vae_weight_manifest(cfg: &H3AudioVaeConfig) -> Result<WeightManifest> {
    let loader = WeightLoader::manifest();
    loader.pinned_group("audio_vae", |l| {
        declare_audio_vae_weights(cfg, l).map_err(|e| strassen::Error::Config(e.to_string()))
    })?;
    Ok(loader.finish_manifest())
}

// ============================================================================
// Executable Strict-FP32 Layers on `strassen::v1::nn`
// ============================================================================

/// Encode an `f32` slice into little-endian raw bytes for `WeightLoader::from_host_bytes_on_engine`.
fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

type FoldedHostWeightMap = BTreeMap<String, (Vec<u8>, DimVec, DType)>;

fn insert_f32_weight(
    map: &mut FoldedHostWeightMap,
    key: impl Into<String>,
    vals: &[f32],
    shape: &[usize],
) -> Result<()> {
    let dims = DimVec::from_slice(shape)?;
    let expected = dims.numel()?;
    if vals.len() != expected {
        return Err(MinimaxH3Error::Config(format!(
            "audio VAE folded weight length {} != expected {expected} for shape {shape:?}",
            vals.len()
        )));
    }
    map.insert(key.into(), (f32_to_le_bytes(vals), dims, DType::F32));
    Ok(())
}

/// Replicate-pad a 3D `[B, C, L]` strict-F32 tensor on left & right along axis 2 via native
/// `strassen::v1::nn::pad_1d_replicate` (zero host round-trips on CUDA).
pub fn pad_1d_replicate_f32(
    ctx: &StepCtx,
    x: &Tensor,
    pad_left: usize,
    pad_right: usize,
) -> Result<Tensor> {
    enforce_strict_f32(x, "pad_1d_replicate_f32 input")?;
    if x.ndim() != 3 || x.dim(2)? == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "pad_1d_replicate_f32 expects non-empty 3D [B, C, L], got {:?}",
            x.shape()
        )));
    }
    Ok(pad_1d_replicate(ctx, x, pad_left, pad_right)?)
}

/// Materialize an `f32` slice into a bump-allocated scratch `Tensor` (zero persistent handle leak).
fn scratch_from_f32(ctx: &StepCtx, vals: &[f32], shape: &[usize]) -> Result<Tensor> {
    let host = Tensor::from_host_f32(vals, shape)?;
    let mut dst = ctx.alloc(shape, DType::F32)?;
    copy_into(ctx, &host, &mut dst)?;
    Ok(dst)
}

/// Strict-FP32 elementwise add `a + b` allocated from scratch via native `nn::add_in_place`
/// (zero host round-trips on CUDA).
#[cfg(test)]
fn f32_add(ctx: &StepCtx, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    enforce_strict_f32(a, "f32_add lhs")?;
    enforce_strict_f32(b, "f32_add rhs")?;
    if a.shape() != b.shape() {
        return Err(MinimaxH3Error::Geometry(format!(
            "f32_add shape mismatch: {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    let a_c = a.contiguous(ctx)?;
    let b_c = b.contiguous(ctx)?;
    let mut out = ctx.alloc_like(&a_c)?;
    copy_into(ctx, &a_c, &mut out)?;
    add_in_place(ctx, &mut out, &b_c)?;
    Ok(out)
}

/// Strict-FP32 scalar multiply `x * scale` allocated from scratch via native `nn::scale_in_place`
/// (zero host round-trips on CUDA).
#[cfg(test)]
fn f32_scale(ctx: &StepCtx, x: &Tensor, scale: f32) -> Result<Tensor> {
    enforce_strict_f32(x, "f32_scale input")?;
    let x_c = x.contiguous(ctx)?;
    let mut out = ctx.alloc_like(&x_c)?;
    copy_into(ctx, &x_c, &mut out)?;
    scale_in_place(ctx, &mut out, scale)?;
    Ok(out)
}

/// Strict-FP32 clamp to `[min_val, max_val]` allocated from scratch via native `nn::clamp_in_place`
/// (zero host round-trips on CUDA).
#[cfg(test)]
fn f32_clamp(ctx: &StepCtx, x: &Tensor, min_val: f32, max_val: f32) -> Result<Tensor> {
    enforce_strict_f32(x, "f32_clamp input")?;
    let x_c = x.contiguous(ctx)?;
    let mut out = ctx.alloc_like(&x_c)?;
    copy_into(ctx, &x_c, &mut out)?;
    clamp_in_place(ctx, &mut out, min_val, max_val)?;
    Ok(out)
}

/// Strict-FP32 affine LayerNorm over the last dimension (`eps = 1e-5`).
fn f32_layer_norm(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    let inv_dim = 1.0f64 / (dim as f64);
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_dim;
        let var: f64 = row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_dim;
        let inv_std = 1.0f64 / (var + f64::from(LAYER_NORM_EPS)).sqrt();
        let dst = &mut out[r * dim..(r + 1) * dim];
        for c in 0..dim {
            let norm = (f64::from(row[c]) - mean) * inv_std;
            dst[c] = (norm * f64::from(weight[c]) + f64::from(bias[c])) as f32;
        }
    }
    out
}

/// Strict-FP32 dense linear projection `[rows, in_f] @ [out_f, in_f]^T + bias`.
fn f32_linear(
    x: &[f32],
    rows: usize,
    in_f: usize,
    out_f: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        let yr = &mut out[r * out_f..(r + 1) * out_f];
        for oc in 0..out_f {
            let wr = &weight[oc * in_f..(oc + 1) * in_f];
            let mut acc = f64::from(bias[oc]);
            for ic in 0..in_f {
                acc += f64::from(xr[ic]) * f64::from(wr[ic]);
            }
            yr[oc] = acc as f32;
        }
    }
    out
}

/// Exact tanh-approximate GELU (`nn.GELU(approximate="tanh")`).
#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let xf = f64::from(x);
    let inner = SQRT_2_OVER_PI * (xf + 0.044_715 * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

/// Exact PyTorch `F.adaptive_avg_pool1d` along the last dimension (`in_len -> out_len`).
fn adaptive_avg_pool1d_last(x: &[f32], rows: usize, in_len: usize, out_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_len];
    for r in 0..rows {
        let src = &x[r * in_len..(r + 1) * in_len];
        let dst = &mut out[r * out_len..(r + 1) * out_len];
        for (o, slot) in dst.iter_mut().enumerate().take(out_len) {
            let start = (o * in_len) / out_len;
            let end = ((o + 1) * in_len).div_ceil(out_len).min(in_len);
            let count = (end - start).max(1);
            let sum: f64 = src[start..end].iter().map(|&v| f64::from(v)).sum();
            *slot = (sum / (count as f64)) as f32;
        }
    }
    out
}

/// Anti-aliased `Activation1d(SnakeBeta)` module used throughout the BigVGAN decoder.
///
/// Dispatches natively to `strassen::v1::nn::kaiser_sinc_resample1d` + `nn::snake_beta` on both
/// CUDA (`strassen_audio_f32.cu`) and CPU with zero host round-trips.
#[derive(Debug, Clone)]
struct Activation1dSnakeBeta {
    ratio: usize,
    alpha: WeightTensor,
    beta: WeightTensor,
    up_filter: WeightTensor,
    down_filter: WeightTensor,
}

impl Activation1dSnakeBeta {
    fn load(
        loader: &WeightLoader,
        prefix: &str,
        channels: usize,
        ratio: usize,
        kernel_size: usize,
    ) -> strassen::Result<Self> {
        let p = loader.pp(prefix);
        let alpha = p.tensor_dtype("act.alpha", [1, channels, 1], DType::F32)?;
        let beta = p.tensor_dtype("act.beta", [1, channels, 1], DType::F32)?;
        let up_filter = p.tensor_dtype("upsample.filter", [1, 1, kernel_size], DType::F32)?;
        let down_filter =
            p.tensor_dtype("downsample.lowpass.filter", [1, 1, kernel_size], DType::F32)?;
        Ok(Self {
            ratio,
            alpha,
            beta,
            up_filter,
            down_filter,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(x, "Activation1dSnakeBeta input")?;
        let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if l == 0 {
            return Err(MinimaxH3Error::Geometry(
                "Activation1dSnakeBeta requires non-empty temporal length L >= 1".into(),
            ));
        }
        // Rewind 2x-upsampled intermediates (`up`, `act`, `down`) immediately so BigVGAN
        // activations never accumulate multi-GiB scratch across 7 upsample stages.
        Ok(ctx.scoped_out([b, c, l], DType::F32, |s, out| {
            let up = kaiser_sinc_resample1d(s, x, self.up_filter.as_tensor(), self.ratio, true)?;
            let act = snake_beta(s, &up, self.alpha.as_tensor(), self.beta.as_tensor(), true)?;
            let down =
                kaiser_sinc_resample1d(s, &act, self.down_filter.as_tensor(), self.ratio, false)?;
            copy_into(s, &down, out)
        })?)
    }
}

/// DAC dilated residual unit: `Snake1d -> Conv1d(k=7, d) -> Snake1d -> Conv1d(k=1) + shortcut`.
#[derive(Debug, Clone)]
struct EncoderResidualUnit {
    snake1: WeightTensor,
    conv1: Conv1d,
    snake2: WeightTensor,
    conv2: Conv1d,
}

impl EncoderResidualUnit {
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, x_len) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let l1 = self.conv1.output_len(x_len)?;
        let r_len = self.conv2.output_len(l1)?;
        Ok(ctx.scoped_out([b, c, r_len], DType::F32, |s, out| {
            let h = snake1d(s, x, self.snake1.as_tensor(), None)?;
            let h = self.conv1.forward(s, &h)?;
            let h = snake1d(s, &h, self.snake2.as_tensor(), None)?;
            let res = self.conv2.forward(s, &h)?;
            let shortcut = if x_len > r_len {
                let pad = (x_len - r_len) / 2;
                x.narrow(2, pad, r_len)?.contiguous(s)?
            } else {
                x.contiguous(s)?
            };
            copy_into(s, &shortcut, out)?;
            add_in_place(s, out, &res)
        })?)
    }
}

/// One DAC encoder downsampling stage: 3 residual units (`d = 1, 3, 9`) -> `Snake1d` -> strided `Conv1d`.
#[derive(Debug, Clone)]
struct EncoderStage {
    res_units: [EncoderResidualUnit; 3],
    snake: WeightTensor,
    down_conv: Conv1d,
}

impl EncoderStage {
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let mut l = x.dim(2)?;
        for unit in &self.res_units {
            l = unit.conv2.output_len(unit.conv1.output_len(l)?)?;
        }
        let out_l = self.down_conv.output_len(l)?;
        let b = x.dim(0)?;
        let out_c = self.down_conv.config.out_channels;
        Ok(ctx.scoped_out([b, out_c, out_l], DType::F32, |s, out| {
            let mut h = x.clone();
            for unit in &self.res_units {
                h = unit
                    .forward(s, &h)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
            }
            let h = snake1d(s, &h, self.snake.as_tensor(), None)?;
            let down = self.down_conv.forward(s, &h)?;
            copy_into(s, &down, out)
        })?)
    }
}

/// Strict-FP32 `pre_block` causal-attention + tanh-GeGLU projection (`latent_dim -> latent_channels`).
#[derive(Debug, Clone)]
struct AudioPreBlock {
    in_dim: usize,
    out_dim: usize,
    num_heads: usize,
    mlp_hidden: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    qkv_w: Vec<f32>,
    qkv_b: Vec<f32>, // concat(q_bias, zero_k_bias, v_bias)
    attn_proj_w: Vec<f32>,
    attn_proj_b: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    norm3_w: Vec<f32>,
    norm3_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    mlp_norm_w: Vec<f32>,
    mlp_norm_b: Vec<f32>,
    mlp_w0_w: Vec<f32>,
    mlp_w0_b: Vec<f32>,
    mlp_w1_w: Vec<f32>,
    mlp_w1_b: Vec<f32>,
    mlp_w2_w: Vec<f32>,
    mlp_w2_b: Vec<f32>,
}

impl AudioPreBlock {
    /// Forward over `[B, latent_dim, T]` -> `[B, latent_channels, T]` in strict FP32.
    fn forward(&self, ctx: &StepCtx, x_bct: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(x_bct, "pre_block input")?;
        let (batch, c_in, seq_len) = (x_bct.dim(0)?, x_bct.dim(1)?, x_bct.dim(2)?);
        if c_in != self.in_dim {
            return Err(MinimaxH3Error::Geometry(format!(
                "pre_block input channels {c_in} != expected {}",
                self.in_dim
            )));
        }

        // Transpose [B, C, T] -> [B, T, C] in host F32.
        let bct = ctx.to_host_f32(&x_bct.contiguous(ctx)?)?;
        let mut btc = vec![0.0f32; batch * seq_len * c_in];
        for b in 0..batch {
            for c in 0..c_in {
                for t in 0..seq_len {
                    btc[(b * seq_len + t) * c_in + c] = bct[(b * c_in + c) * seq_len + t];
                }
            }
        }

        let rows = batch * seq_len;
        // 1. Shortcut branch: proj(norm3(x))
        let n3 = f32_layer_norm(&btc, rows, self.in_dim, &self.norm3_w, &self.norm3_b);
        let shortcut = f32_linear(
            &n3,
            rows,
            self.in_dim,
            self.out_dim,
            &self.proj_w,
            &self.proj_b,
        );

        // 2. Causal attention branch: attn(norm1(x))
        let n1 = f32_layer_norm(&btc, rows, self.in_dim, &self.norm1_w, &self.norm1_b);
        let qkv = f32_linear(
            &n1,
            rows,
            self.in_dim,
            3 * self.in_dim,
            &self.qkv_w,
            &self.qkv_b,
        );
        let head_dim = self.in_dim / self.num_heads;
        let scale = 1.0f64 / (head_dim as f64).sqrt();

        // Compute causal SDPA and immediately mean-pool across heads -> [B, T, head_dim].
        let mut head_mean = vec![0.0f32; rows * head_dim];
        let inv_heads = 1.0f64 / (self.num_heads as f64);
        let mut scores = vec![0.0f64; seq_len];

        for b in 0..batch {
            for tq in 0..seq_len {
                let mut pooled = vec![0.0f64; head_dim];
                for h in 0..self.num_heads {
                    let q_base = ((b * seq_len + tq) * 3) * self.in_dim + h * head_dim;
                    let mut max_s = f64::NEG_INFINITY;
                    for (tk, slot) in scores.iter_mut().enumerate().take(tq + 1) {
                        let k_base = ((b * seq_len + tk) * 3 + 1) * self.in_dim + h * head_dim;
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += f64::from(qkv[q_base + d]) * f64::from(qkv[k_base + d]);
                        }
                        let s = dot * scale;
                        *slot = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for slot in scores.iter_mut().take(tq + 1) {
                        let e = (*slot - max_s).exp();
                        *slot = e;
                        sum_exp += e;
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for (tk, &w_raw) in scores.iter().enumerate().take(tq + 1) {
                        let prob = w_raw * inv_sum * inv_heads;
                        let v_base = ((b * seq_len + tk) * 3 + 2) * self.in_dim + h * head_dim;
                        for d in 0..head_dim {
                            pooled[d] += prob * f64::from(qkv[v_base + d]);
                        }
                    }
                }
                let dst = &mut head_mean[(b * seq_len + tq) * head_dim..(b * seq_len + tq + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] = pooled[d] as f32;
                }
            }
        }

        // adaptive_avg_pool1d(head_dim -> out_dim) then attn.proj(out_dim -> out_dim)
        let pooled_out = adaptive_avg_pool1d_last(&head_mean, rows, head_dim, self.out_dim);
        let attn_out = f32_linear(
            &pooled_out,
            rows,
            self.out_dim,
            self.out_dim,
            &self.attn_proj_w,
            &self.attn_proj_b,
        );

        // First residual: h1 = shortcut + attn_out
        let h1: Vec<f32> = shortcut
            .iter()
            .zip(attn_out.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        // 3. Second residual: h1 + mlp(norm2(h1)) where mlp applies mlp.norm -> gelu_tanh(w0) * w1 -> w2
        let n2 = f32_layer_norm(&h1, rows, self.out_dim, &self.norm2_w, &self.norm2_b);
        let mn = f32_layer_norm(
            &n2,
            rows,
            self.out_dim,
            &self.mlp_norm_w,
            &self.mlp_norm_b,
        );
        let gate_pre = f32_linear(
            &mn,
            rows,
            self.out_dim,
            self.mlp_hidden,
            &self.mlp_w0_w,
            &self.mlp_w0_b,
        );
        let up = f32_linear(
            &mn,
            rows,
            self.out_dim,
            self.mlp_hidden,
            &self.mlp_w1_w,
            &self.mlp_w1_b,
        );
        let gated: Vec<f32> = gate_pre
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| gelu_tanh_f32(g) * u)
            .collect();
        let mlp_out = f32_linear(
            &gated,
            rows,
            self.mlp_hidden,
            self.out_dim,
            &self.mlp_w2_w,
            &self.mlp_w2_b,
        );

        // Transpose back [B, T, out_dim] -> [B, out_dim, T].
        let mut out_bct = vec![0.0f32; batch * self.out_dim * seq_len];
        for b in 0..batch {
            for t in 0..seq_len {
                let row_base = (b * seq_len + t) * self.out_dim;
                for c in 0..self.out_dim {
                    out_bct[(b * self.out_dim + c) * seq_len + t] =
                        h1[row_base + c] + mlp_out[row_base + c];
                }
            }
        }
        scratch_from_f32(ctx, &out_bct, &[batch, self.out_dim, seq_len])
    }
}

/// Posterior output of [`H3AudioEncoder::encode_mono`] (`mean` and `logs`, both strict `DType::F32`).
///
/// MiniMax-H3 ALWAYS consumes `mode()` (`mean`) — NEVER sampled!
#[derive(Debug, Clone)]
pub struct AudioPosterior {
    pub mean: Tensor,
    pub logs: Tensor,
}

impl AudioPosterior {
    /// Deterministic posterior mode (bit-for-bit `mean_proj` output; never sampled).
    #[inline]
    pub fn mode(&self) -> &Tensor {
        &self.mean
    }
}

/// RAII guard releasing a single bound audio VAE weight group from `Engine` when the last
/// clone of [`H3AudioEncoder`] / [`H3AudioDecoder`] drops (token-guarded so dropping an older
/// instance never evicts a newer reload on the same engine).
#[derive(Debug)]
struct WeightGroupReleaseGuard {
    engine: Arc<Engine>,
    group: &'static str,
    token: u64,
}

impl Drop for WeightGroupReleaseGuard {
    fn drop(&mut self) {
        self.engine
            .release_weight_group_if_token(self.group, self.token);
    }
}

#[derive(Debug, Clone)]
struct H3AudioEncoderWeights {
    conv_in: Conv1d,
    stages: Vec<EncoderStage>,
    post_snake: WeightTensor,
    conv_out: Conv1d,
    mean_proj: Conv1d,
    logs_proj: Conv1d,
}

/// Strict-FP32 MiniMax-H3 DAC Audio Encoder (`encoder` + `pre_block` + `mean_proj` / `logs_proj`),
/// bound to an [`strassen::v1::engine::Engine`] weight region via `WeightLoader::from_host_bytes_on_engine`.
#[derive(Debug, Clone)]
pub struct H3AudioEncoder {
    hop_length: usize,
    pinned: PinnedModule<H3AudioEncoderWeights>,
    pre_block: AudioPreBlock,
    _region_guard: Arc<WeightGroupReleaseGuard>,
}

impl H3AudioEncoder {
    /// Pinned weight group manifest for the folded FP32 encoder weights.
    #[inline]
    pub fn pinned_manifest(&self) -> &BlockGroupManifest {
        &self.pinned.manifest
    }

    /// Encode a mono batch `[B, 1, samples]` (`DType::F32`, right-padded to a multiple of
    /// `hop_length`) into [`AudioPosterior`] (`[B, latent_channels, ceil(samples / hop)]`).
    pub fn encode_mono(&self, ctx: &StepCtx, sample: &Tensor) -> Result<AudioPosterior> {
        enforce_strict_f32(sample, "H3AudioEncoder::encode_mono input")?;
        if sample.ndim() != 3 || sample.dim(1)? != 1 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3AudioEncoder::encode_mono expects [B, 1, samples], got {:?}",
                sample.shape()
            )));
        }
        let samples = sample.dim(2)?;
        if samples == 0 {
            return Err(MinimaxH3Error::Geometry(
                "H3AudioEncoder::encode_mono requires non-empty waveform".into(),
            ));
        }
        let rem = samples % self.hop_length;
        let padded = if rem != 0 {
            let right_pad = self.hop_length - rem;
            let batch = sample.dim(0)?;
            let zeros =
                scratch_from_f32(ctx, &vec![0.0f32; batch * right_pad], &[batch, 1, right_pad])?;
            cat(ctx, &[sample, &zeros], 2)?
        } else {
            sample.clone()
        };

        let mut out: Option<Result<AudioPosterior>> = None;
        self.pinned.with_pinned(ctx, |w| {
            out = Some(self.encode_mono_pinned(ctx, w, &padded));
            Ok(())
        })?;
        out.expect("with_pinned executes closure exactly once")
    }

    fn encode_mono_pinned(
        &self,
        ctx: &StepCtx,
        w: &H3AudioEncoderWeights,
        padded: &Tensor,
    ) -> Result<AudioPosterior> {
        let mut h = w.conv_in.forward(ctx, padded)?;
        for stage in &w.stages {
            h = stage.forward(ctx, &h)?;
        }
        let h = snake1d(ctx, &h, w.post_snake.as_tensor(), None)?;
        let h = w.conv_out.forward(ctx, &h)?;
        let h = self.pre_block.forward(ctx, &h)?;
        let mean = w.mean_proj.forward(ctx, &h)?;
        let logs = w.logs_proj.forward(ctx, &h)?;
        Ok(AudioPosterior { mean, logs })
    }
}

/// BigVGAN anti-aliased multi-periodicity residual block (`AMPBlock1`).
#[derive(Debug, Clone)]
struct AmpBlock1 {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
    acts1: Vec<Activation1dSnakeBeta>,
    acts2: Vec<Activation1dSnakeBeta>,
}

impl AmpBlock1 {
    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(x, "AmpBlock1 input")?;
        let x_c = x.contiguous(ctx)?;
        let mut h = ctx.alloc_like(&x_c)?;
        copy_into(ctx, &x_c, &mut h)?;
        for i in 0..self.convs1.len() {
            ctx.scope(|s| {
                let r = self.acts1[i]
                    .forward(s, &h)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                let r = self.convs1[i].forward(s, &r)?;
                let r = self.acts2[i]
                    .forward(s, &r)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                let r = self.convs2[i].forward(s, &r)?;
                add_in_place(s, &mut h, &r)
            })?;
        }
        Ok(h)
    }
}

#[derive(Debug, Clone)]
struct H3AudioDecoderWeights {
    dec_in_proj: Conv1d,
    conv_pre: Conv1d,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<AmpBlock1>,
    activation_post: Activation1dSnakeBeta,
    conv_post: Conv1d,
}

/// Strict-FP32 MiniMax-H3 BigVGAN Audio Decoder (`dec_in_proj` + 7-stage upsampler + `AMPBlock1`s),
/// bound to an [`strassen::v1::engine::Engine`] weight region via `WeightLoader::from_host_bytes_on_engine`
/// with zero host round-trips during GPU decoding.
#[derive(Debug, Clone)]
pub struct H3AudioDecoder {
    hop_length: usize,
    num_kernels: usize,
    pinned: PinnedModule<H3AudioDecoderWeights>,
    _region_guard: Arc<WeightGroupReleaseGuard>,
}

impl H3AudioDecoder {
    /// Pinned weight group manifest for the folded FP32 decoder weights.
    #[inline]
    pub fn pinned_manifest(&self) -> &BlockGroupManifest {
        &self.pinned.manifest
    }

    /// Decode denormalized audio latents `[B, latent_channels, N_aud]` (`DType::F32`) into
    /// `[B, 1, N_aud * hop_length]` waveform clamped to `[-1.0, 1.0]`.
    pub fn decode_mono(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(latents, "H3AudioDecoder::decode_mono input")?;
        if latents.ndim() != 3 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3AudioDecoder::decode_mono expects [B, latent_channels, N_aud], got {:?}",
                latents.shape()
            )));
        }
        let batch = latents.dim(0)?;
        let n_aud = latents.dim(2)?;
        let out_samples = n_aud
            .checked_mul(self.hop_length)
            .ok_or_else(|| MinimaxH3Error::Geometry("decode_mono output sample count overflow".into()))?;
        let mut inner_err: Option<MinimaxH3Error> = None;
        let out = ctx.scoped_out([batch, 1, out_samples], DType::F32, |s, dst| {
            self.pinned.with_pinned(s, |w| {
                match self.decode_mono_pinned(s, w, latents) {
                    Ok(pcm) => copy_into(s, &pcm.contiguous(s)?, dst),
                    Err(e) => {
                        inner_err = Some(e);
                        Ok(())
                    }
                }
            })
        })?;
        if let Some(err) = inner_err {
            return Err(err);
        }
        Ok(out)
    }

    fn decode_mono_pinned(
        &self,
        ctx: &StepCtx,
        w: &H3AudioDecoderWeights,
        latents: &Tensor,
    ) -> Result<Tensor> {
        let b = latents.dim(0)?;
        let l0 = w
            .conv_pre
            .output_len(w.dec_in_proj.output_len(latents.dim(2)?)?)?;
        let mut h = ctx.scoped_out([b, w.conv_pre.config.out_channels, l0], DType::F32, |s, out| {
            let p = w.dec_in_proj.forward(s, latents)?;
            let c = w.conv_pre.forward(s, &p)?;
            copy_into(s, &c, out)
        })?;

        if self.num_kernels == 0 {
            return Err(MinimaxH3Error::Config(
                "BigVGAN decoder stage has zero resblocks".into(),
            ));
        }
        let inv_k = 1.0f32 / (self.num_kernels as f32);
        for (i, up) in w.ups.iter().enumerate() {
            let out_l = up.output_len(h.dim(2)?)?;
            let out_c = up.config.out_channels;
            h = ctx.scoped_out([b, out_c, out_l], DType::F32, |s, stage_out| {
                let up_h = up.forward(s, &h)?;
                for j in 0..self.num_kernels {
                    s.scope(|s2| {
                        let rb_out = w.resblocks[i * self.num_kernels + j]
                            .forward(s2, &up_h)
                            .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        if j == 0 {
                            copy_into(s2, &rb_out, stage_out)
                        } else {
                            add_in_place(s2, stage_out, &rb_out)
                        }
                    })?;
                }
                scale_in_place(s, stage_out, inv_k)
            })?;
        }

        let out_l = w.conv_post.output_len(h.dim(2)?)?;
        Ok(ctx.scoped_out([b, 1, out_l], DType::F32, |s, out| {
            let a = w
                .activation_post
                .forward(s, &h)
                .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let c = w.conv_post.forward(s, &a)?;
            copy_into(s, &c, out)?;
            clamp_in_place(s, out, -1.0, 1.0)
        })?)
    }
}

/// Complete Strict-FP32 MiniMax-H3 Audio VAE (`AutoencoderKLMiniMaxH3Audio`).
#[derive(Debug, Clone)]
pub struct H3AudioVae {
    config: H3AudioVaeConfig,
    encoder: H3AudioEncoder,
    decoder: H3AudioDecoder,
}

impl H3AudioVae {
    /// Return the underlying [`H3AudioVaeConfig`].
    #[inline]
    pub fn config(&self) -> &H3AudioVaeConfig {
        &self.config
    }

    /// Access the encoder directly.
    #[inline]
    pub fn encoder(&self) -> &H3AudioEncoder {
        &self.encoder
    }

    /// Access the decoder directly.
    #[inline]
    pub fn decoder(&self) -> &H3AudioDecoder {
        &self.decoder
    }

    /// Build the exact checkpoint [`WeightManifest`] for `config` (1,087 keys in canonical config).
    pub fn manifest(config: &H3AudioVaeConfig) -> Result<WeightManifest> {
        audio_vae_weight_manifest(config)
    }

    /// Load `H3AudioVae` from raw checkpoint FP32 tensors (`weight_g` / `weight_v` keys matching
    /// `crates/tensorfs/families/minimax-h3.json`), folding all weight-norm pairs at load time and
    /// uploading directly into `ctx.engine()` pinned weight regions via
    /// [`WeightLoader::from_host_bytes_on_engine`].
    pub fn from_f32_weights(
        config: H3AudioVaeConfig,
        weights: &BTreeMap<String, Vec<f32>>,
        ctx: &StepCtx,
    ) -> Result<Self> {
        config.validate()?;
        let manifest = audio_vae_weight_manifest(&config)?;
        for entry in &manifest.weights {
            let vals = weights.get(&entry.key).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "audio VAE checkpoint missing required FP32 tensor {:?}",
                    entry.key
                ))
            })?;
            let expected = entry.shape.numel()?;
            if vals.len() != expected {
                return Err(MinimaxH3Error::Config(format!(
                    "audio VAE tensor {:?} has {} elements, expected {} (shape {:?})",
                    entry.key,
                    vals.len(),
                    expected,
                    entry.shape.as_slice()
                )));
            }
        }

        let get = |key: &str| -> Result<&[f32]> {
            weights
                .get(key)
                .map(Vec::as_slice)
                .ok_or_else(|| MinimaxH3Error::Config(format!("missing audio VAE tensor {key:?}")))
        };

        let mut folded_map: FoldedHostWeightMap = BTreeMap::new();

        let fold_wn_conv1d = |map: &mut FoldedHostWeightMap,
                              prefix: &str,
                              out_c: usize,
                              in_c: usize,
                              k: usize,
                              has_bias: bool|
         -> Result<()> {
            let g = get(&format!("{prefix}.weight_g"))?;
            let v = get(&format!("{prefix}.weight_v"))?;
            let folded = fold_weight_norm_dim0(g, v, out_c, in_c * k)?;
            insert_f32_weight(map, format!("{prefix}.weight"), &folded, &[out_c, in_c, k])?;
            if has_bias {
                insert_f32_weight(
                    map,
                    format!("{prefix}.bias"),
                    get(&format!("{prefix}.bias"))?,
                    &[out_c],
                )?;
            }
            Ok(())
        };

        let fold_wn_conv_t1d = |map: &mut FoldedHostWeightMap,
                                prefix: &str,
                                in_c: usize,
                                out_c: usize,
                                k: usize,
                                has_bias: bool|
         -> Result<()> {
            let g = get(&format!("{prefix}.weight_g"))?;
            let v = get(&format!("{prefix}.weight_v"))?;
            let folded = fold_weight_norm_dim0(g, v, in_c, out_c * k)?;
            insert_f32_weight(map, format!("{prefix}.weight"), &folded, &[in_c, out_c, k])?;
            if has_bias {
                insert_f32_weight(
                    map,
                    format!("{prefix}.bias"),
                    get(&format!("{prefix}.bias"))?,
                    &[out_c],
                )?;
            }
            Ok(())
        };

        // --- 1. Stage all weight-norm-folded Encoder FP32 tensors ---
        fold_wn_conv1d(&mut folded_map, "encoder.block.0", config.encoder_dim, 1, 7, true)?;
        let mut ch = config.encoder_dim;
        for (stage_idx, &stride) in config.encoder_rates.iter().enumerate() {
            let block_idx = stage_idx + 1;
            let out_c = ch * 2;
            for res_idx in 0..3 {
                let base = format!("encoder.block.{block_idx}.block.{res_idx}.block");
                insert_f32_weight(
                    &mut folded_map,
                    format!("{base}.0.alpha"),
                    get(&format!("{base}.0.alpha"))?,
                    &[1, ch, 1],
                )?;
                fold_wn_conv1d(&mut folded_map, &format!("{base}.1"), ch, ch, 7, true)?;
                insert_f32_weight(
                    &mut folded_map,
                    format!("{base}.2.alpha"),
                    get(&format!("{base}.2.alpha"))?,
                    &[1, ch, 1],
                )?;
                fold_wn_conv1d(&mut folded_map, &format!("{base}.3"), ch, ch, 1, true)?;
            }
            insert_f32_weight(
                &mut folded_map,
                format!("encoder.block.{block_idx}.block.3.alpha"),
                get(&format!("encoder.block.{block_idx}.block.3.alpha"))?,
                &[1, ch, 1],
            )?;
            fold_wn_conv1d(
                &mut folded_map,
                &format!("encoder.block.{block_idx}.block.4"),
                out_c,
                ch,
                2 * stride,
                true,
            )?;
            ch = out_c;
        }
        let post_snake_idx = config.encoder_rates.len() + 1;
        let post_conv_idx = config.encoder_rates.len() + 2;
        insert_f32_weight(
            &mut folded_map,
            format!("encoder.block.{post_snake_idx}.alpha"),
            get(&format!("encoder.block.{post_snake_idx}.alpha"))?,
            &[1, ch, 1],
        )?;
        fold_wn_conv1d(
            &mut folded_map,
            &format!("encoder.block.{post_conv_idx}"),
            config.latent_dim,
            ch,
            3,
            true,
        )?;

        let lc = config.latent_channels;
        let ld = config.latent_dim;
        insert_f32_weight(&mut folded_map, "mean_proj.weight", get("mean_proj.weight")?, &[lc, lc, 1])?;
        insert_f32_weight(&mut folded_map, "mean_proj.bias", get("mean_proj.bias")?, &[lc])?;
        insert_f32_weight(&mut folded_map, "logs_proj.weight", get("logs_proj.weight")?, &[lc, lc, 1])?;
        insert_f32_weight(&mut folded_map, "logs_proj.bias", get("logs_proj.bias")?, &[lc])?;

        // --- 2. Stage all weight-norm-folded BigVGAN Decoder FP32 tensors ---
        insert_f32_weight(&mut folded_map, "dec_in_proj.weight", get("dec_in_proj.weight")?, &[ld, lc, 1])?;
        insert_f32_weight(&mut folded_map, "dec_in_proj.bias", get("dec_in_proj.bias")?, &[ld])?;
        fold_wn_conv1d(&mut folded_map, "decoder.conv_pre", config.decoder_dim, ld, 7, true)?;

        let num_kernels = config.resblock_kernel_sizes.len();
        let act_r = config.activation_upsample_ratio;
        let act_k = config.activation_kernel_size;

        let insert_act = |map: &mut FoldedHostWeightMap, prefix: &str, channels: usize| -> Result<()> {
            insert_f32_weight(
                map,
                format!("{prefix}.act.alpha"),
                get(&format!("{prefix}.act.alpha"))?,
                &[1, channels, 1],
            )?;
            insert_f32_weight(
                map,
                format!("{prefix}.act.beta"),
                get(&format!("{prefix}.act.beta"))?,
                &[1, channels, 1],
            )?;
            insert_f32_weight(
                map,
                format!("{prefix}.upsample.filter"),
                get(&format!("{prefix}.upsample.filter"))?,
                &[1, 1, act_k],
            )?;
            insert_f32_weight(
                map,
                format!("{prefix}.downsample.lowpass.filter"),
                get(&format!("{prefix}.downsample.lowpass.filter"))?,
                &[1, 1, act_k],
            )?;
            Ok(())
        };

        for (i, &k_up) in config.decoder_kernel_sizes.iter().enumerate() {
            let in_c = config.decoder_dim >> i;
            let out_c = config.decoder_dim >> (i + 1);
            fold_wn_conv_t1d(
                &mut folded_map,
                &format!("decoder.ups.{i}.0"),
                in_c,
                out_c,
                k_up,
                true,
            )?;
            for j in 0..num_kernels {
                let rb_idx = i * num_kernels + j;
                let rk = config.resblock_kernel_sizes[j];
                let num_dil = config.resblock_dilation_sizes[j].len();
                for d_idx in 0..num_dil {
                    fold_wn_conv1d(
                        &mut folded_map,
                        &format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}"),
                        out_c,
                        out_c,
                        rk,
                        true,
                    )?;
                    fold_wn_conv1d(
                        &mut folded_map,
                        &format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}"),
                        out_c,
                        out_c,
                        rk,
                        true,
                    )?;
                    insert_act(
                        &mut folded_map,
                        &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx),
                        out_c,
                    )?;
                    insert_act(
                        &mut folded_map,
                        &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx + 1),
                        out_c,
                    )?;
                }
            }
        }

        let final_c = config.decoder_final_channels();
        insert_act(&mut folded_map, "decoder.activation_post", final_c)?;
        fold_wn_conv1d(&mut folded_map, "decoder.conv_post", 1, final_c, 7, false)?;

        // --- 3. Bind directly onto `ctx.engine()` (uploads directly into GPU weight regions on CUDA) ---
        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(ctx.engine()), folded_map)?;

        let encoder_pinned = loader.pinned_group("audio_vae_encoder", |g| {
            let conv_in = g.conv1d(
                "encoder.block.0",
                Conv1dConfig::new(1, config.encoder_dim, 7)
                    .with_padding(3)
                    .with_dtype(DType::F32),
            )?;
            let mut stages = Vec::with_capacity(config.encoder_rates.len());
            let mut ch = config.encoder_dim;
            for (stage_idx, &stride) in config.encoder_rates.iter().enumerate() {
                let block_idx = stage_idx + 1;
                let out_c = ch * 2;
                let mut units = Vec::with_capacity(3);
                for (res_idx, dilation) in [1usize, 3, 9].into_iter().enumerate() {
                    let base = format!("encoder.block.{block_idx}.block.{res_idx}.block");
                    let snake1 = g.tensor_dtype(&format!("{base}.0.alpha"), [1, ch, 1], DType::F32)?;
                    let conv1 = g.conv1d(
                        &format!("{base}.1"),
                        Conv1dConfig::new(ch, ch, 7)
                            .with_dilation(dilation)
                            .with_padding(3 * dilation)
                            .with_dtype(DType::F32),
                    )?;
                    let snake2 = g.tensor_dtype(&format!("{base}.2.alpha"), [1, ch, 1], DType::F32)?;
                    let conv2 = g.conv1d(
                        &format!("{base}.3"),
                        Conv1dConfig::new(ch, ch, 1).with_dtype(DType::F32),
                    )?;
                    units.push(EncoderResidualUnit {
                        snake1,
                        conv1,
                        snake2,
                        conv2,
                    });
                }
                let res_units: [EncoderResidualUnit; 3] = units.try_into().map_err(|_| {
                    strassen::Error::Config("expected 3 encoder residual units per stage".into())
                })?;
                let snake = g.tensor_dtype(
                    &format!("encoder.block.{block_idx}.block.3.alpha"),
                    [1, ch, 1],
                    DType::F32,
                )?;
                let down_conv = g.conv1d(
                    &format!("encoder.block.{block_idx}.block.4"),
                    Conv1dConfig::new(ch, out_c, 2 * stride)
                        .with_stride(stride)
                        .with_padding(stride.div_ceil(2))
                        .with_dtype(DType::F32),
                )?;
                stages.push(EncoderStage {
                    res_units,
                    snake,
                    down_conv,
                });
                ch = out_c;
            }
            let post_snake = g.tensor_dtype(
                &format!("encoder.block.{post_snake_idx}.alpha"),
                [1, ch, 1],
                DType::F32,
            )?;
            let conv_out = g.conv1d(
                &format!("encoder.block.{post_conv_idx}"),
                Conv1dConfig::new(ch, config.latent_dim, 3)
                    .with_padding(1)
                    .with_dtype(DType::F32),
            )?;
            let mean_proj = g.conv1d("mean_proj", Conv1dConfig::new(lc, lc, 1).with_dtype(DType::F32))?;
            let logs_proj = g.conv1d("logs_proj", Conv1dConfig::new(lc, lc, 1).with_dtype(DType::F32))?;
            Ok(H3AudioEncoderWeights {
                conv_in,
                stages,
                post_snake,
                conv_out,
                mean_proj,
                logs_proj,
            })
        })?;

        let decoder_pinned = loader.pinned_group("audio_vae_decoder", |g| {
            let dec_in_proj =
                g.conv1d("dec_in_proj", Conv1dConfig::new(lc, ld, 1).with_dtype(DType::F32))?;
            let conv_pre = g.conv1d(
                "decoder.conv_pre",
                Conv1dConfig::new(ld, config.decoder_dim, 7)
                    .with_padding(3)
                    .with_dtype(DType::F32),
            )?;
            let mut ups = Vec::with_capacity(config.decoder_rates.len());
            let mut resblocks = Vec::with_capacity(config.decoder_rates.len() * num_kernels);

            for (i, (&rate, &k_up)) in config
                .decoder_rates
                .iter()
                .zip(config.decoder_kernel_sizes.iter())
                .enumerate()
            {
                let in_c = config.decoder_dim >> i;
                let out_c = config.decoder_dim >> (i + 1);
                ups.push(g.conv_transpose1d(
                    &format!("decoder.ups.{i}.0"),
                    ConvTranspose1dConfig::new(in_c, out_c, k_up)
                        .with_stride(rate)
                        .with_padding((k_up - rate) / 2)
                        .with_dtype(DType::F32),
                )?);

                for j in 0..num_kernels {
                    let rb_idx = i * num_kernels + j;
                    let rk = config.resblock_kernel_sizes[j];
                    let dils = &config.resblock_dilation_sizes[j];
                    let mut convs1 = Vec::with_capacity(dils.len());
                    let mut convs2 = Vec::with_capacity(dils.len());
                    let mut acts1 = Vec::with_capacity(dils.len());
                    let mut acts2 = Vec::with_capacity(dils.len());

                    for (d_idx, &d) in dils.iter().enumerate() {
                        convs1.push(g.conv1d(
                            &format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}"),
                            Conv1dConfig::new(out_c, out_c, rk)
                                .with_dilation(d)
                                .with_padding((rk * d - d) / 2)
                                .with_dtype(DType::F32),
                        )?);
                        convs2.push(g.conv1d(
                            &format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}"),
                            Conv1dConfig::new(out_c, out_c, rk)
                                .with_dilation(1)
                                .with_padding((rk - 1) / 2)
                                .with_dtype(DType::F32),
                        )?);
                        acts1.push(Activation1dSnakeBeta::load(
                            g,
                            &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx),
                            out_c,
                            act_r,
                            act_k,
                        )?);
                        acts2.push(Activation1dSnakeBeta::load(
                            g,
                            &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx + 1),
                            out_c,
                            act_r,
                            act_k,
                        )?);
                    }
                    resblocks.push(AmpBlock1 {
                        convs1,
                        convs2,
                        acts1,
                        acts2,
                    });
                }
            }

            let activation_post =
                Activation1dSnakeBeta::load(g, "decoder.activation_post", final_c, act_r, act_k)?;
            let conv_post = g.conv1d(
                "decoder.conv_post",
                Conv1dConfig::new(final_c, 1, 7)
                    .with_padding(3)
                    .with_bias(false)
                    .with_dtype(DType::F32),
            )?;
            Ok(H3AudioDecoderWeights {
                dec_in_proj,
                conv_pre,
                ups,
                resblocks,
                activation_post,
                conv_post,
            })
        })?;

        // --- 4. Build pre_block ---
        let mut qkv_b = Vec::with_capacity(3 * config.latent_dim);
        qkv_b.extend_from_slice(get("pre_block.attn.q_bias")?);
        qkv_b.extend_from_slice(get("pre_block.attn.zero_k_bias")?);
        qkv_b.extend_from_slice(get("pre_block.attn.v_bias")?);

        let pre_block = AudioPreBlock {
            in_dim: config.latent_dim,
            out_dim: config.latent_channels,
            num_heads: config.num_attention_heads,
            mlp_hidden: config.latent_channels * config.mlp_ratio,
            norm1_w: get("pre_block.norm1.weight")?.to_vec(),
            norm1_b: get("pre_block.norm1.bias")?.to_vec(),
            qkv_w: get("pre_block.attn.qkv.weight")?.to_vec(),
            qkv_b,
            attn_proj_w: get("pre_block.attn.proj.weight")?.to_vec(),
            attn_proj_b: get("pre_block.attn.proj.bias")?.to_vec(),
            proj_w: get("pre_block.proj.weight")?.to_vec(),
            proj_b: get("pre_block.proj.bias")?.to_vec(),
            norm3_w: get("pre_block.norm3.weight")?.to_vec(),
            norm3_b: get("pre_block.norm3.bias")?.to_vec(),
            norm2_w: get("pre_block.norm2.weight")?.to_vec(),
            norm2_b: get("pre_block.norm2.bias")?.to_vec(),
            mlp_norm_w: get("pre_block.mlp.norm.weight")?.to_vec(),
            mlp_norm_b: get("pre_block.mlp.norm.bias")?.to_vec(),
            mlp_w0_w: get("pre_block.mlp.w0.weight")?.to_vec(),
            mlp_w0_b: get("pre_block.mlp.w0.bias")?.to_vec(),
            mlp_w1_w: get("pre_block.mlp.w1.weight")?.to_vec(),
            mlp_w1_b: get("pre_block.mlp.w1.bias")?.to_vec(),
            mlp_w2_w: get("pre_block.mlp.w2.weight")?.to_vec(),
            mlp_w2_b: get("pre_block.mlp.w2.bias")?.to_vec(),
        };

        let engine = Arc::clone(ctx.engine());
        let encoder_token = engine.mark_weight_group("audio_vae_encoder");
        let decoder_token = engine.mark_weight_group("audio_vae_decoder");

        let encoder = H3AudioEncoder {
            hop_length: config.hop_length(),
            pinned: encoder_pinned,
            pre_block,
            _region_guard: Arc::new(WeightGroupReleaseGuard {
                engine: Arc::clone(&engine),
                group: "audio_vae_encoder",
                token: encoder_token,
            }),
        };
        let decoder = H3AudioDecoder {
            hop_length: config.hop_length(),
            num_kernels,
            pinned: decoder_pinned,
            _region_guard: Arc::new(WeightGroupReleaseGuard {
                engine,
                group: "audio_vae_decoder",
                token: decoder_token,
            }),
        };

        Ok(Self {
            config,
            encoder,
            decoder,
        })
    }

    /// Construct a deterministic synthetic strict-FP32 `H3AudioVae` (with authentic Kaiser-sinc
    /// filters and well-conditioned small weights) for offline unit tests and smoke checks.
    pub fn synthetic(config: H3AudioVaeConfig, seed: u64, ctx: &StepCtx) -> Result<Self> {
        let manifest = audio_vae_weight_manifest(&config)?;
        let kaiser = kaiser_sinc_filter1d(
            0.5 / (config.activation_upsample_ratio as f64),
            0.6 / (config.activation_upsample_ratio as f64),
            config.activation_kernel_size,
        );
        let mut weights = BTreeMap::new();
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_small = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.1
        };

        for entry in &manifest.weights {
            let numel = entry.shape.numel()?;
            let vals = if entry.key.ends_with(".upsample.filter")
                || entry.key.ends_with(".downsample.lowpass.filter")
            {
                kaiser.clone()
            } else if entry.key.ends_with(".weight_g")
                || entry.key.ends_with(".norm1.weight")
                || entry.key.ends_with(".norm2.weight")
                || entry.key.ends_with(".norm3.weight")
                || entry.key.ends_with(".mlp.norm.weight")
                || (entry.key.starts_with("encoder.") && entry.key.ends_with(".alpha"))
            {
                vec![1.0f32; numel]
            } else if entry.key.ends_with(".zero_k_bias")
                || entry.key.ends_with(".act.alpha")
                || entry.key.ends_with(".act.beta")
                || entry.key.ends_with(".bias")
            {
                vec![0.0f32; numel]
            } else {
                (0..numel).map(|_| next_small()).collect()
            };
            weights.insert(entry.key.clone(), vals);
        }
        Self::from_f32_weights(config, &weights, ctx)
    }

    /// Encode stereo 32 kHz FP32 PCM `[2, samples]` into normalized, channel-major packed
    /// posterior-mean latents `[2 * N_aud, latent_channels]` (left rows `0..N_aud`, then right
    /// rows `N_aud..2*N_aud`), NEVER sampling the posterior!
    ///
    /// Processes left and right channels in separate lexical scratch scopes so all intermediate
    /// activations from channel 0 rewind cleanly before channel 1 runs (halving peak GPU VRAM).
    pub fn encode_stereo(&self, ctx: &StepCtx, stereo_pcm: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(stereo_pcm, "H3AudioVae::encode_stereo input")?;
        if stereo_pcm.ndim() != 2 || stereo_pcm.dim(0)? != H3_AUDIO_CHANNELS as usize {
            return Err(MinimaxH3Error::Geometry(format!(
                "encode_stereo expects 2D [2, samples], got {:?}",
                stereo_pcm.shape()
            )));
        }
        let samples = stereo_pcm.dim(1)?;
        let lc = self.config.latent_channels;
        let mut channel_means: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut n_aud_opt: Option<usize> = None;

        for (ch, slot) in channel_means.iter_mut().enumerate() {
            let mut ch_res: Option<Result<(usize, Vec<f32>)>> = None;
            ctx.scope(|s| {
                let mono = stereo_pcm
                    .narrow(0, ch, 1)?
                    .contiguous(s)?
                    .view([1, 1, samples])?;
                let res = self.encoder.encode_mono(s, &mono).and_then(|posterior| {
                    // Always posterior mean (`.mode()`, NEVER sampled).
                    let mean = posterior.mode();
                    let n_aud = mean.dim(2)?;
                    let raw = s.to_host_f32(&mean.contiguous(s)?)?;
                    Ok((n_aud, raw))
                });
                ch_res = Some(res);
                Ok(())
            })?;
            let (n_aud, raw) = ch_res.expect("scope executes closure exactly once")?;
            if let Some(prev) = n_aud_opt {
                if prev != n_aud {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "encode_stereo channel {ch} latent length {n_aud} != channel 0 length {prev}"
                    )));
                }
            } else {
                n_aud_opt = Some(n_aud);
            }
            *slot = raw;
        }

        let n_aud = n_aud_opt.unwrap_or(0);
        // Normalize per channel and pack channel-major: [2, lc, n_aud] -> [2 * n_aud, lc].
        let mut packed = vec![0.0f32; 2 * n_aud * lc];
        for (ch, raw) in channel_means.iter().enumerate() {
            for t in 0..n_aud {
                let row = ch * n_aud + t;
                for c in 0..lc {
                    let z = raw[c * n_aud + t];
                    packed[row * lc + c] =
                        (z - self.config.latents_mean[c]) / self.config.latents_std[c];
                }
            }
        }
        scratch_from_f32(ctx, &packed, &[2 * n_aud, lc])
    }

    /// Decode channel-major packed normalized stereo latents `[2 * N_aud, latent_channels]` into
    /// 32 kHz stereo FP32 PCM `[2, N_aud * hop_length]` clamped to `[-1.0, 1.0]`.
    ///
    /// Processes left and right channels in separate lexical scratch scopes directly into the
    /// pre-allocated `[2, out_samples]` output tensor so channel 0 intermediates rewind cleanly
    /// before channel 1 runs (halving peak GPU VRAM with zero host PCM bounce).
    pub fn decode_stereo(&self, ctx: &StepCtx, packed_latents: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(packed_latents, "H3AudioVae::decode_stereo input")?;
        let lc = self.config.latent_channels;
        if packed_latents.ndim() != 2 || packed_latents.dim(1)? != lc {
            return Err(MinimaxH3Error::Geometry(format!(
                "decode_stereo expects 2D [2 * N_aud, {lc}], got {:?}",
                packed_latents.shape()
            )));
        }
        let rows = packed_latents.dim(0)?;
        if rows == 0 || !rows.is_multiple_of(H3_AUDIO_CHANNELS as usize) {
            return Err(MinimaxH3Error::Geometry(format!(
                "decode_stereo row count ({rows}) must be a positive even integer"
            )));
        }
        let n_aud = rows / 2;
        let packed = ctx.to_host_f32(&packed_latents.contiguous(ctx)?)?;
        let out_samples = n_aud
            .checked_mul(self.config.hop_length())
            .ok_or_else(|| {
                MinimaxH3Error::Geometry("decode_stereo output sample count overflow".into())
            })?;
        let out = ctx.alloc([H3_AUDIO_CHANNELS as usize, out_samples], DType::F32)?;

        for ch in 0..(H3_AUDIO_CHANNELS as usize) {
            let mut denorm = vec![0.0f32; lc * n_aud];
            for t in 0..n_aud {
                let row = ch * n_aud + t;
                for c in 0..lc {
                    let z = packed[row * lc + c];
                    denorm[c * n_aud + t] =
                        z * self.config.latents_std[c] + self.config.latents_mean[c];
                }
            }
            let mut ch_err: Option<MinimaxH3Error> = None;
            ctx.scope(|s| {
                let latents = match scratch_from_f32(s, &denorm, &[1, lc, n_aud]) {
                    Ok(t) => t,
                    Err(e) => {
                        ch_err = Some(e);
                        return Ok(());
                    }
                };
                let decoded = match self.decoder.decode_mono(s, &latents) {
                    Ok(t) => t,
                    Err(e) => {
                        ch_err = Some(e);
                        return Ok(());
                    }
                };
                let dec_samples = decoded.dim(2)?;
                if dec_samples != out_samples {
                    ch_err = Some(MinimaxH3Error::Geometry(format!(
                        "decode_stereo channel {ch} decoded {dec_samples} samples != expected {out_samples}"
                    )));
                    return Ok(());
                }
                let mut dst_ch = out.narrow(0, ch, 1)?.view([1, 1, out_samples])?;
                copy_into(s, &decoded.contiguous(s)?, &mut dst_ch)
            })?;
            if let Some(err) = ch_err {
                return Err(err);
            }
        }
        Ok(out)
    }
}

/// Verify that [`H3AudioVaeConfig::canonical`] matches the exact 1,087 tensor keys and shapes
/// expected by `AutoencoderKLMiniMaxH3Audio`.
pub fn verify_audio_vae_manifest_against_keys(
    config: &H3AudioVaeConfig,
    expected_keys_and_shapes: &[(String, Vec<usize>)],
) -> Result<()> {
    let manifest = audio_vae_weight_manifest(config)?;
    let actual: BTreeMap<String, Vec<usize>> = manifest
        .weights
        .iter()
        .map(|w| (w.key.clone(), w.shape.as_slice().to_vec()))
        .collect();
    let expected: BTreeMap<String, Vec<usize>> = expected_keys_and_shapes.iter().cloned().collect();

    let missing: Vec<&String> = expected.keys().filter(|k| !actual.contains_key(*k)).collect();
    let extra: Vec<&String> = actual.keys().filter(|k| !expected.contains_key(*k)).collect();
    let mut mismatched = Vec::new();
    for (k, exp_shape) in &expected {
        if let Some(act_shape) = actual.get(k)
            && act_shape != exp_shape
        {
            mismatched.push(format!("{k}: actual={act_shape:?} expected={exp_shape:?}"));
        }
    }
    if !missing.is_empty() || !extra.is_empty() || !mismatched.is_empty() {
        return Err(MinimaxH3Error::Config(format!(
            "Audio VAE manifest mismatch: missing={} ({:?}), extra={} ({:?}), shape_mismatch={} ({:?})",
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)],
            mismatched.len(),
            &mismatched[..mismatched.len().min(5)],
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::H3_AUDIO_HOP_LENGTH;
    use std::path::PathBuf;

    #[test]
    fn canonical_audio_vae_manifest_matches_minimax_h3_json_1087_keys() {
        let json_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tensorfs/families/minimax-h3.json");
        let raw = std::fs::read_to_string(&json_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", json_path.display()));
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
        let keys_arr = parsed["components"]["audio_vae"]["keys"]
            .as_array()
            .expect("audio_vae.keys array");
        assert_eq!(keys_arr.len(), H3_AUDIO_VAE_CANONICAL_TENSOR_COUNT);

        let expected: Vec<(String, Vec<usize>)> = keys_arr
            .iter()
            .map(|entry| {
                let pair = entry.as_array().expect("[key, shape]");
                let key = pair[0].as_str().expect("key str").to_owned();
                let shape: Vec<usize> = pair[1]
                    .as_array()
                    .expect("shape array")
                    .iter()
                    .map(|d| d.as_u64().expect("dim u64") as usize)
                    .collect();
                (key, shape)
            })
            .collect();

        let cfg = H3AudioVaeConfig::canonical();
        let manifest = H3AudioVae::manifest(&cfg).expect("canonical manifest");
        assert_eq!(manifest.weights.len(), H3_AUDIO_VAE_CANONICAL_TENSOR_COUNT);
        assert!(
            manifest.weights.iter().all(|w| w.dtype == DType::F32),
            "all 1,087 audio VAE weights must be declared DType::F32"
        );
        verify_audio_vae_manifest_against_keys(&cfg, &expected)
            .expect("exact 1,087-key bijection with minimax-h3.json");
    }

    #[test]
    fn strict_fp32_enforcement_refuses_bf16_and_f16_loudly() {
        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();
        let cfg = H3AudioVaeConfig::tiny_hop800();
        let vae = H3AudioVae::synthetic(cfg, 42, &ctx).expect("synthetic tiny audio VAE");

        let bf16_pcm = ctx
            .from_host_f32_as_bf16(&vec![0.0f32; 2 * 800], [2, 800])
            .expect("bf16 tensor");
        let err = vae
            .encode_stereo(&ctx, &bf16_pcm)
            .expect_err("BF16 input to encode_stereo must be refused");
        assert!(
            err.to_string().contains("DType::F32"),
            "unexpected error: {err}"
        );

        let bf16_lat = ctx
            .from_host_f32_as_bf16(&[0.0f32; 2 * 4], [2, 4])
            .expect("bf16 latents");
        let err = vae
            .decode_stereo(&ctx, &bf16_lat)
            .expect_err("BF16 input to decode_stereo must be refused");
        assert!(
            err.to_string().contains("DType::F32"),
            "unexpected error: {err}"
        );

        let f16_t = Tensor::from_host_bytes(vec![0u8; 2 * 8], [2, 4], DType::Fp16).unwrap();
        let err = enforce_strict_f32(&f16_t, "test_f16").expect_err("FP16 must be refused");
        assert!(err.to_string().contains("DType::F32"));
    }

    #[test]
    fn weight_norm_folding_dim0_is_exact() {
        // 2 output channels, inner_stride = 3:
        // ch 0: v = [3, 4, 0], ||v|| = 5, g = 10 -> w = [6, 8, 0]
        // ch 1: v = [0, 0, 2], ||v|| = 2, g = -3 -> w = [0, 0, -3]
        let g = [10.0f32, -3.0];
        let v = [3.0f32, 4.0, 0.0, 0.0, 0.0, 2.0];
        let folded = fold_weight_norm_dim0(&g, &v, 2, 3).expect("fold weight_norm");
        let expected = [6.0f32, 8.0, 0.0, 0.0, 0.0, -3.0];
        for (a, b) in folded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a}, expected {b}");
        }
    }

    #[test]
    fn kaiser_sinc_filter1d_matches_pytorch_alias_free_reference() {
        // Exact reference from Diffusers `kaiser_sinc_filter1d(0.25, 0.3, 12)`.
        let expected = [
            0.002_028_96f32,
            0.009_389_47,
            -0.025_543_46,
            -0.057_657_38,
            0.128_572_58,
            0.443_209_8,
            0.443_209_8,
            0.128_572_58,
            -0.057_657_38,
            -0.025_543_46,
            0.009_389_47,
            0.002_028_96,
        ];
        let actual = kaiser_sinc_filter1d(0.25, 0.3, 12);
        assert_eq!(actual.len(), expected.len());
        let sum: f32 = actual.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "filter sum {sum} != 1.0");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < 1e-6,
                "kaiser_sinc tap {i}: got {a}, expected {e}"
            );
        }
    }

    #[test]
    fn tiny_hop800_audio_vae_encode_decode_roundtrip_and_clamping() {
        let ctx = StepCtx::new(8 * 1024 * 1024);
        ctx.begin_step();
        let cfg = H3AudioVaeConfig::tiny_hop800();
        assert_eq!(cfg.hop_length(), H3_AUDIO_HOP_LENGTH as usize);
        let lc = cfg.latent_channels;
        let vae = H3AudioVae::synthetic(cfg, 1337, &ctx).expect("build tiny hop=800 audio VAE");

        // Stereo 2 ticks = 1,600 samples per channel (left = 440 Hz sine, right = 660 Hz cosine).
        let n_ticks = 2usize;
        let samples = n_ticks * (H3_AUDIO_HOP_LENGTH as usize);
        let mut pcm = Vec::with_capacity(2 * samples);
        for t in 0..samples {
            let phase = 2.0 * std::f32::consts::PI * 440.0 * (t as f32) / 32_000.0;
            pcm.push(0.5 * phase.sin());
        }
        for t in 0..samples {
            let phase = 2.0 * std::f32::consts::PI * 660.0 * (t as f32) / 32_000.0;
            pcm.push(0.5 * phase.cos());
        }
        let pcm_t = ctx.from_host_f32(&pcm, [2, samples]).expect("upload pcm");

        // Encode: [2, 1600] -> [2 * 2, 4] = [4, 4]
        let latents = vae.encode_stereo(&ctx, &pcm_t).expect("encode_stereo");
        assert_eq!(latents.dtype(), DType::F32);
        assert_eq!(latents.shape(), &[2 * n_ticks, lc]);
        let lat_vals = ctx.to_host_f32(&latents).expect("download latents");
        assert!(lat_vals.iter().all(|v| v.is_finite()));

        // Determinism check: posterior mean (`.mode()`) must be bit-identical across calls.
        let latents_2 = vae.encode_stereo(&ctx, &pcm_t).expect("encode_stereo 2");
        assert_eq!(lat_vals, ctx.to_host_f32(&latents_2).unwrap());

        // Decode: [4, 4] -> [2, 1600]
        let decoded = vae.decode_stereo(&ctx, &latents).expect("decode_stereo");
        assert_eq!(decoded.dtype(), DType::F32);
        assert_eq!(decoded.shape(), &[2, samples]);
        let dec_vals = ctx.to_host_f32(&decoded).expect("download decoded");
        assert!(dec_vals.iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)));

        // Non-multiple-of-800 input is right-padded to ceil(samples / 800) ticks.
        let short_pcm = ctx
            .from_host_f32(&pcm[..2 * 850], [2, 850])
            .expect("upload 850-sample stereo");
        let short_lat = vae.encode_stereo(&ctx, &short_pcm).expect("encode 850");
        assert_eq!(short_lat.shape(), &[2 * 2, lc]);
    }

    #[test]
    fn config_validation_rejects_zero_mlp_ratio_even_kernel_and_zero_dilation() {
        let mut bad_mlp = H3AudioVaeConfig::tiny_hop800();
        bad_mlp.mlp_ratio = 0;
        assert!(bad_mlp.validate().is_err());

        let mut bad_even_k = H3AudioVaeConfig::tiny_hop800();
        bad_even_k.resblock_kernel_sizes[0] = 4;
        assert!(bad_even_k.validate().is_err());

        let mut bad_zero_k = H3AudioVaeConfig::tiny_hop800();
        bad_zero_k.resblock_kernel_sizes[0] = 0;
        assert!(bad_zero_k.validate().is_err());

        let mut bad_dil = H3AudioVaeConfig::tiny_hop800();
        bad_dil.resblock_dilation_sizes[0] = vec![1, 0, 5];
        assert!(bad_dil.validate().is_err());
    }

    #[test]
    fn audio_vae_uses_engine_pinned_weight_regions_and_native_ops_with_exact_parity() {
        let ctx = StepCtx::new(8 * 1024 * 1024);
        ctx.begin_step();
        let cfg = H3AudioVaeConfig::tiny_hop800();
        let vae = H3AudioVae::synthetic(cfg.clone(), 2026, &ctx).expect("build synthetic VAE");

        // Both encoder and decoder folded FP32 weights are bound into engine-backed pinned groups.
        let enc_m = vae.encoder().pinned_manifest();
        let dec_m = vae.decoder().pinned_manifest();
        assert_eq!(enc_m.name, "audio_vae_encoder");
        assert_eq!(dec_m.name, "audio_vae_decoder");
        assert!(enc_m.logical_bytes > 0 && !enc_m.weights.is_empty());
        assert!(dec_m.logical_bytes > 0 && !dec_m.weights.is_empty());
        assert!(enc_m.weights.iter().any(|k| k == "encoder.block.0.weight"));
        assert!(dec_m.weights.iter().any(|k| k == "decoder.conv_pre.weight"));
        assert!(dec_m.weights.iter().any(|k| k == "decoder.conv_post.weight"));
        assert!(dec_m
            .weights
            .iter()
            .any(|k| k == "decoder.activation_post.upsample.filter"));

        // Verify native ops (`pad_1d_replicate_f32`, `f32_add`, `f32_scale`, `f32_clamp`) stay
        // strictly in scratch storage (zero persistent allocations / zero host bounce).
        let x = scratch_from_f32(&ctx, &[-2.5, -0.25, 0.5, 3.25], &[1, 1, 4]).unwrap();
        let padded = pad_1d_replicate_f32(&ctx, &x, 2, 1).unwrap();
        assert_eq!(padded.shape(), &[1, 1, 7]);
        assert!(matches!(
            padded.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));
        assert_eq!(
            ctx.to_host_f32(&padded).unwrap(),
            vec![-2.5, -2.5, -2.5, -0.25, 0.5, 3.25, 3.25]
        );

        let y = scratch_from_f32(&ctx, &[1.0, 0.5, -0.5, -1.0], &[1, 1, 4]).unwrap();
        let added = f32_add(&ctx, &x, &y).unwrap();
        assert!(matches!(
            added.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));
        assert_eq!(ctx.to_host_f32(&added).unwrap(), vec![-1.5, 0.25, 0.0, 2.25]);

        let scaled = f32_scale(&ctx, &added, 2.0).unwrap();
        assert!(matches!(
            scaled.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));
        assert_eq!(
            ctx.to_host_f32(&scaled).unwrap(),
            vec![-3.0, 0.5, 0.0, 4.5]
        );

        let clamped = f32_clamp(&ctx, &scaled, -1.0, 1.0).unwrap();
        assert!(matches!(
            clamped.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));
        assert_eq!(
            ctx.to_host_f32(&clamped).unwrap(),
            vec![-1.0, 0.5, 0.0, 1.0]
        );

        // Verify native `kaiser_sinc_resample1d` DC preservation (constant signal stays constant!).
        let kaiser = kaiser_sinc_filter1d(0.25, 0.3, 12);
        let filter_t = scratch_from_f32(&ctx, &kaiser, &[1, 1, 12]).unwrap();
        let dc = scratch_from_f32(&ctx, &[0.75; 16], &[1, 2, 8]).unwrap();
        let up = kaiser_sinc_resample1d(&ctx, &dc, &filter_t, 2, true).unwrap();
        assert_eq!(up.shape(), &[1, 2, 16]);
        let down = kaiser_sinc_resample1d(&ctx, &up, &filter_t, 2, false).unwrap();
        assert_eq!(down.shape(), &[1, 2, 8]);
        for &v in &ctx.to_host_f32(&down).unwrap() {
            assert!((v - 0.75).abs() < 1e-4, "expected DC 0.75, got {v}");
        }

        // Verify decode_mono output lives strictly in scratch storage (zero persistent leak).
        let lat = scratch_from_f32(&ctx, &vec![0.1; 2 * cfg.latent_channels], &[2, cfg.latent_channels, 1])
            .unwrap();
        let dec = vae.decoder().decode_mono(&ctx, &lat).expect("decode_mono");
        assert!(matches!(
            dec.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));
        assert_eq!(dec.shape(), &[2, 1, H3_AUDIO_HOP_LENGTH as usize]);
    }

    #[test]
    fn audio_pre_block_enforces_strict_f32_causality_and_returns_scratch_tensor() {
        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();
        let cfg = H3AudioVaeConfig::tiny_hop800();
        let vae = H3AudioVae::synthetic(cfg.clone(), 9001, &ctx).expect("synthetic tiny VAE");
        let pre = &vae.encoder().pre_block;

        // BF16 / F16 rejected loudly.
        let bf16_in = ctx
            .from_host_f32_as_bf16(&vec![0.1; cfg.latent_dim * 3], [1, cfg.latent_dim, 3])
            .unwrap();
        let err = pre
            .forward(&ctx, &bf16_in)
            .expect_err("AudioPreBlock must reject BF16");
        assert!(err.to_string().contains("DType::F32"), "got: {err}");

        let f16_in = Tensor::from_host_bytes(
            vec![0u8; 2 * cfg.latent_dim * 3],
            [1, cfg.latent_dim, 3],
            DType::Fp16,
        )
        .unwrap();
        let err = pre
            .forward(&ctx, &f16_in)
            .expect_err("AudioPreBlock must reject FP16");
        assert!(err.to_string().contains("DType::F32"), "got: {err}");

        // Build two sequences identical at t=0,1 and differing only at t=2 (causal check).
        let seq_len = 3usize;
        let mut x1 = vec![0.0f32; cfg.latent_dim * seq_len];
        for c in 0..cfg.latent_dim {
            for t in 0..seq_len {
                x1[c * seq_len + t] = ((c as f32) * 0.13 + (t as f32) * 0.37).sin();
            }
        }
        let mut x2 = x1.clone();
        for c in 0..cfg.latent_dim {
            x2[c * seq_len + 2] += if c.is_multiple_of(2) { 1.5 } else { -1.5 };
        }
        let t1 = scratch_from_f32(&ctx, &x1, &[1, cfg.latent_dim, seq_len]).unwrap();
        let t2 = scratch_from_f32(&ctx, &x2, &[1, cfg.latent_dim, seq_len]).unwrap();

        let y1 = pre.forward(&ctx, &t1).expect("pre_block forward 1");
        let y2 = pre.forward(&ctx, &t2).expect("pre_block forward 2");
        assert_eq!(y1.dtype(), DType::F32);
        assert_eq!(y1.shape(), &[1, cfg.latent_channels, seq_len]);
        assert!(matches!(
            y1.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));

        let v1 = ctx.to_host_f32(&y1).unwrap();
        let v2 = ctx.to_host_f32(&y2).unwrap();
        // Causal SDPA invariant: t=0 and t=1 must be bit-identical despite mutating t=2.
        for c in 0..cfg.latent_channels {
            for t in 0..2 {
                assert_eq!(
                    v1[c * seq_len + t],
                    v2[c * seq_len + t],
                    "causal leak at c={c}, t={t}"
                );
            }
        }
        // t=2 must actually change.
        let mut diff_t2 = 0.0f32;
        for c in 0..cfg.latent_channels {
            diff_t2 = diff_t2.max((v1[c * seq_len + 2] - v2[c * seq_len + 2]).abs());
        }
        assert!(diff_t2 > 1e-4, "expected t=2 output to differ, max diff={diff_t2}");
    }

    #[test]
    fn stereo_channel_scoped_encode_decode_matches_batched_mono_and_rewinds_scratch() {
        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();
        let cfg = H3AudioVaeConfig::tiny_hop800();
        let lc = cfg.latent_channels;
        let vae = H3AudioVae::synthetic(cfg.clone(), 4242, &ctx).expect("synthetic tiny VAE");

        let n_ticks = 2usize;
        let samples = n_ticks * cfg.hop_length();
        let mut pcm = Vec::with_capacity(2 * samples);
        for t in 0..samples {
            pcm.push(0.4 * (2.0 * std::f32::consts::PI * 330.0 * (t as f32) / 32_000.0).sin());
        }
        for t in 0..samples {
            pcm.push(0.35 * (2.0 * std::f32::consts::PI * 550.0 * (t as f32) / 32_000.0).cos());
        }
        let pcm_t = ctx.from_host_f32(&pcm, [2, samples]).unwrap();

        // 1. Compare channel-scoped encode_stereo against batched B=2 encode_mono.
        let stereo_lat = vae.encode_stereo(&ctx, &pcm_t).expect("encode_stereo");
        let stereo_vals = ctx.to_host_f32(&stereo_lat).unwrap();

        let mono_batch = pcm_t.view([2, 1, samples]).unwrap();
        let batched_post = vae.encoder().encode_mono(&ctx, &mono_batch).expect("encode_mono B=2");
        let batched_raw = ctx.to_host_f32(&batched_post.mode().contiguous(&ctx).unwrap()).unwrap();
        for ch in 0..2 {
            for t in 0..n_ticks {
                for c in 0..lc {
                    let expected = (batched_raw[(ch * lc + c) * n_ticks + t]
                        - cfg.latents_mean[c])
                        / cfg.latents_std[c];
                    let actual = stereo_vals[(ch * n_ticks + t) * lc + c];
                    assert!(
                        (actual - expected).abs() < 1e-6,
                        "encode_stereo mismatch ch={ch} t={t} c={c}: actual={actual} expected={expected}"
                    );
                }
            }
        }

        // 2. Compare channel-scoped decode_stereo against batched B=2 decode_mono.
        let stereo_dec = vae.decode_stereo(&ctx, &stereo_lat).expect("decode_stereo");
        let stereo_pcm = ctx.to_host_f32(&stereo_dec).unwrap();

        let mut denorm = vec![0.0f32; 2 * lc * n_ticks];
        for ch in 0..2 {
            for t in 0..n_ticks {
                for c in 0..lc {
                    denorm[(ch * lc + c) * n_ticks + t] =
                        stereo_vals[(ch * n_ticks + t) * lc + c] * cfg.latents_std[c]
                            + cfg.latents_mean[c];
                }
            }
        }
        let denorm_t = ctx.from_host_f32(&denorm, [2, lc, n_ticks]).unwrap();
        let batched_dec = vae.decoder().decode_mono(&ctx, &denorm_t).expect("decode_mono B=2");
        let batched_pcm = ctx.to_host_f32(&batched_dec).unwrap();
        assert_eq!(stereo_pcm.len(), batched_pcm.len());
        for (i, (&a, &b)) in stereo_pcm.iter().zip(batched_pcm.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "decode_stereo mismatch at sample {i}: actual={a} expected={b}"
            );
        }

        // 3. Verify scratch cursor rewinds cleanly inside scopes across repeated decode calls.
        ctx.begin_step();
        let cursor_start = ctx.scratch().cursor();
        assert_eq!(cursor_start, 0);
        let lat_persist = ctx.from_host_f32(&stereo_vals, [2 * n_ticks, lc]).unwrap();
        let hw_after_first = ctx
            .scope(|s| {
                let _ = vae
                    .decode_stereo(s, &lat_persist)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                Ok(s.scratch().high_water_bytes())
            })
            .unwrap();
        assert_eq!(ctx.scratch().cursor(), 0, "scope must rewind scratch cursor to 0");
        let hw_after_second = ctx
            .scope(|s| {
                let _ = vae
                    .decode_stereo(s, &lat_persist)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                Ok(s.scratch().high_water_bytes())
            })
            .unwrap();
        assert_eq!(ctx.scratch().cursor(), 0);
        assert_eq!(
            hw_after_first, hw_after_second,
            "repeated scoped decode_stereo must reuse identical scratch high-water without growth"
        );
    }

    #[test]
    fn dropping_and_reloading_audio_vae_releases_engine_weights_without_breaking_subsequent_calls() {
        let engine = Engine::cpu(strassen::kernels::SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        ctx.begin_step();
        let cfg = H3AudioVaeConfig::tiny_hop800();
        let lc = cfg.latent_channels;
        assert_eq!(engine.weight_region_count(), 0);

        // 1. Load -> use -> drop must return engine weight region count to 0.
        {
            let vae = H3AudioVae::synthetic(cfg.clone(), 11, &ctx).unwrap();
            assert!(engine.weight_region_count() > 0);
            let lat = ctx.from_host_f32(&vec![0.05; 2 * lc], [2, lc]).unwrap();
            let pcm = vae.decode_stereo(&ctx, &lat).unwrap();
            assert_eq!(pcm.shape(), &[2, cfg.hop_length()]);
        }
        assert_eq!(
            engine.weight_region_count(),
            0,
            "dropping H3AudioVae must release all encoder/decoder weight groups from engine"
        );

        // 2. Overlapping reload on the same engine: dropping vae1 must NOT break vae2.
        let vae1 = H3AudioVae::synthetic(cfg.clone(), 12, &ctx).unwrap();
        let vae2 = H3AudioVae::synthetic(cfg.clone(), 13, &ctx).unwrap();
        let count_while_both = engine.weight_region_count();
        assert!(count_while_both > 0);
        drop(vae1);
        assert_eq!(
            engine.weight_region_count(),
            count_while_both,
            "dropping superseded vae1 must not evict vae2's weight bindings"
        );

        let lat = ctx.from_host_f32(&vec![0.05; 2 * lc], [2, lc]).unwrap();
        let pcm2 = vae2.decode_stereo(&ctx, &lat).expect("vae2 still works after vae1 drop");
        assert_eq!(pcm2.shape(), &[2, cfg.hop_length()]);
        drop(vae2);
        assert_eq!(
            engine.weight_region_count(),
            0,
            "dropping vae2 must release all remaining audio VAE weight bindings"
        );
    }
}
