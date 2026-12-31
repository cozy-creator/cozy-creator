//! Native Rust 44.1 kHz stereo audio VAEs for MAGI-2:
//! 1. **`EAR_VAE`** (Flagship 482B): `64` latent channels, `44100 / 1024 = 43.06640625`
//!    latents/sec, Oobleck 1D Conv + shared-`SnakeBeta` + 2-layer RoPE `ContinuousTransformer`,
//!    128-latent chunked decode with `halo = 16`, per-channel `AudioLatentStats`.
//! 2. **`StableAudioOpenDecoder`** (Apache-2.0 Preview 114B): `stable-audio-open-1.0` Oobleck
//!    1D Conv + distinct-`SnakeBeta` decoder (`sample_rate = 44100`, `channels = 128`,
//!    `c_mults = [1, 2, 4, 8, 16]`, `strides = [2, 4, 4, 8, 8]`, `latent_dim = 64`,
//!    `downsampling_ratio = 2048`, `use_snake = true`, `final_tanh = false`, `io_channels = 2`),
//!    PyTorch `weight_norm` (`weight_g` + `weight_v`) fusion, and verbatim `441 / 512` Kaiser-sinc
//!    resampling for Preview's `25.0` fps audio latents (`25 * 2048 = 51200 -> 44100` Hz).
//!
//! Reuses Strassen's existing `ops.snake_beta`, `ops.conv1d`, `ops.conv_transpose1d`, `ops.rope`,
//! and `ops.attention` primitives — zero Python!
//!
//! Verified verbatim against:
//! - `SandAI-org/MAGI-2/inference/model/ear_vae.py`
//! - `SandAI-org/MAGI-2-preview/inference/model/sa_audio_vae.py`
//! - `SandAI-org/MAGI-2-preview/inference/pipeline/audio_decoder.py`
//! - `sand-ai/MAGI-2-preview/stable-audio-open-1.0/{model_config.json,model.safetensors}`
//! - `mesmerlord/ComfyUI-MAGI2Wrapper/backend/ear_vae.py`

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::Engine;
use strassen::adapter::SafetensorsArchive;
use strassen::author::{CheckpointMount, CheckpointWeightStore};
use strassen::prelude::*;
use strassen_media::{KAISER_DEFAULT_BETA, ResampleWindow, resample_waveform};
use strassen_model::{HostAuthorSession, LocalRunHarness};

use crate::config::{Magi2Error, Result};
use crate::sampler::{EAR_VAE_HOP_SAMPLES, EAR_VAE_SAMPLE_RATE};

/// Default chunk size (128 audio latent frames) and halo (16 latent frames on each side)
/// verbatim from `comfy/ear_vae.py::AudioDecoder::forward` & `AudioEncoder::forward`.
pub const EAR_VAE_DEFAULT_CHUNK_LATENTS: usize = 128;
pub const EAR_VAE_DEFAULT_HALO_LATENTS: usize = 16;

/// Canonical `stable-audio-open-1.0` sample rate (44.1 kHz).
pub const STABLE_AUDIO_OPEN_SAMPLE_RATE: usize = 44_100;

/// Canonical `stable-audio-open-1.0` Oobleck temporal hop (`2 * 4 * 4 * 8 * 8 = 2048` samples/latent).
pub const STABLE_AUDIO_OPEN_HOP_SAMPLES: usize = 2048;

/// Preview 114B audio latent rate (`25.0` latents/sec -> `51200` raw samples/sec before
/// `441 / 512` resampling to `44100` Hz, verbatim from `MAGI-2-preview/inference/pipeline/inference_engine.py`).
pub const STABLE_AUDIO_OPEN_PREVIEW_LATENT_FPS: f64 = 25.0;

/// Default bounded-VRAM chunk/halo sizes for `StableAudioOpenDecoder` (`64` latents × `2048` = 131k samples).
pub const STABLE_AUDIO_OPEN_DEFAULT_CHUNK_LATENTS: usize = 64;
pub const STABLE_AUDIO_OPEN_DEFAULT_HALO_LATENTS: usize = 8;

/// Complete structural hyperparameters of `EAR_VAE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EarVaeConfig {
    pub sample_rate: usize,
    pub stereo_channels: usize,
    pub base_channels: usize,
    pub latent_dim: usize,
    pub c_mults: Vec<usize>,
    pub strides: Vec<usize>,
    pub transformer_depth: usize,
    pub transformer_dim_heads: usize,
    pub rotary_dim: usize,
    pub chunk_latents: usize,
    pub halo_latents: usize,
}

impl EarVaeConfig {
    /// Canonical 44.1 kHz stereo `EAR_VAE` configuration (`SandAI-org/MAGI-2/inference/model/ear_vae.py`).
    pub fn canonical() -> Self {
        Self {
            sample_rate: EAR_VAE_SAMPLE_RATE,
            stereo_channels: 2,
            base_channels: 128,
            latent_dim: 64,
            c_mults: vec![1, 2, 4, 8, 16],
            strides: vec![2, 4, 4, 4, 8],
            transformer_depth: 2,
            transformer_dim_heads: 32,
            rotary_dim: 32,
            chunk_latents: EAR_VAE_DEFAULT_CHUNK_LATENTS,
            halo_latents: EAR_VAE_DEFAULT_HALO_LATENTS,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0
            || self.stereo_channels != 2
            || self.base_channels == 0
            || self.latent_dim == 0
            || self.c_mults.len() != self.strides.len()
            || self.strides.is_empty()
            || self.transformer_dim_heads == 0
            || !self.latent_dim.is_multiple_of(self.transformer_dim_heads)
            || self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.transformer_dim_heads
            || self.chunk_latents == 0
        {
            return Err(Magi2Error::Config("invalid EarVaeConfig".into()));
        }
        Ok(())
    }

    /// Total temporal hop in audio samples (`prod(strides) = 1024`).
    #[inline]
    pub fn hop_samples(&self) -> usize {
        self.strides.iter().copied().product()
    }

    /// Audio latent frames per second (`44100.0 / 1024.0 = 43.06640625`).
    #[inline]
    pub fn latents_per_second(&self) -> f64 {
        (self.sample_rate as f64) / (self.hop_samples() as f64)
    }

    /// Exact stereo waveform sample count decoded from `num_latents` audio latent rows.
    #[inline]
    pub fn decoded_samples(&self, num_latents: usize) -> usize {
        num_latents * self.hop_samples()
    }

    /// Number of attention heads in the latent `ContinuousTransformer`.
    #[inline]
    pub fn transformer_heads(&self) -> usize {
        self.latent_dim / self.transformer_dim_heads
    }

    /// Channel widths `[base_channels * 1, base_channels * c_mults[0], ...]`.
    pub fn widths(&self) -> Vec<usize> {
        let mut w = Vec::with_capacity(self.c_mults.len() + 1);
        w.push(self.base_channels);
        for &m in &self.c_mults {
            w.push(self.base_channels * m);
        }
        w
    }
}

/// Per-channel mean and std `[64]` loaded from `audio_latent_stats.safetensors`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioLatentStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl AudioLatentStats {
    pub fn new(mean: Vec<f32>, std: Vec<f32>) -> Result<Self> {
        if mean.is_empty()
            || mean.len() != std.len()
            || std.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(Magi2Error::Config(
                "AudioLatentStats requires matching non-empty mean/std with positive finite std"
                    .into(),
            ));
        }
        Ok(Self { mean, std })
    }

    /// Normalize encoder output `[A, C]` into MAGI-2 DiT space: `(z - mean) / std`.
    pub fn normalize(&self, latents: &[f32]) -> Result<Vec<f32>> {
        let c = self.mean.len();
        if !latents.len().is_multiple_of(c) {
            return Err(Magi2Error::Shape(format!(
                "normalize latents len {} not divisible by channels {c}",
                latents.len()
            )));
        }
        Ok(latents
            .chunks_exact(c)
            .flat_map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| (v - self.mean[j]) / self.std[j])
            })
            .collect())
    }

    /// Denormalize DiT output `[A, C]` back into EAR_VAE decoder space: `z * std + mean`.
    pub fn denormalize(&self, latents: &[f32]) -> Result<Vec<f32>> {
        let c = self.mean.len();
        if !latents.len().is_multiple_of(c) {
            return Err(Magi2Error::Shape(format!(
                "denormalize latents len {} not divisible by channels {c}",
                latents.len()
            )));
        }
        Ok(latents
            .chunks_exact(c)
            .flat_map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| v * self.std[j] + self.mean[j])
            })
            .collect())
    }
}

/// One halo-padded decode chunk verbatim from `comfy/ear_vae.py::AudioDecoder::forward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EarVaeDecodeChunk {
    /// Latent start index including left halo (`max(0, out_latent_start - halo)`).
    pub input_latent_start: usize,
    /// Exclusive latent end index including right halo (`min(total, out_latent_end + halo)`).
    pub input_latent_end: usize,
    /// First output sample index inside the decoded chunk (`(out_latent_start - input_latent_start) * hop`).
    pub chunk_sample_start: usize,
    /// Exclusive output sample index inside the decoded chunk.
    pub chunk_sample_end: usize,
    /// Destination sample offset in the full `[2, total * hop]` output waveform.
    pub dst_sample_start: usize,
    /// Exclusive destination sample offset in the full waveform.
    pub dst_sample_end: usize,
}

/// Plan bounded-VRAM Oobleck decode chunks (default `128` latents, `halo = 16`).
pub fn plan_ear_vae_decode_chunks(
    cfg: &EarVaeConfig,
    num_latents: usize,
) -> Result<Vec<EarVaeDecodeChunk>> {
    cfg.validate()?;
    if num_latents == 0 {
        return Err(Magi2Error::Shape(
            "EAR_VAE decode requires num_latents >= 1".into(),
        ));
    }
    let hop = cfg.hop_samples();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < num_latents {
        let end = (start + cfg.chunk_latents).min(num_latents);
        let left = start.saturating_sub(cfg.halo_latents);
        let right = (end + cfg.halo_latents).min(num_latents);
        chunks.push(EarVaeDecodeChunk {
            input_latent_start: left,
            input_latent_end: right,
            chunk_sample_start: (start - left) * hop,
            chunk_sample_end: (end - left) * hop,
            dst_sample_start: start * hop,
            dst_sample_end: end * hop,
        });
        start = end;
    }
    Ok(chunks)
}

/// Compute 1D rotary `(cos, sin)` tables `[seq_len, rotary_dim / 2]` matching
/// `ear_vae.py::RotaryEmbedding` (`inv_freq = 1 / 10000^(2i / dim)`).
pub fn ear_vae_rotary_cos_sin(seq_len: usize, rotary_dim: usize) -> Result<(HostTensor, HostTensor)> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(Magi2Error::Shape(format!(
            "EAR_VAE rotary_dim ({rotary_dim}) must be positive and even"
        )));
    }
    let half = rotary_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0_f32 / 10_000.0_f32.powf((2 * i) as f32 / (rotary_dim as f32)))
        .collect();
    let mut cos = Vec::with_capacity(seq_len * half);
    let mut sin = Vec::with_capacity(seq_len * half);
    for t in 0..seq_len {
        for &f in &inv_freq {
            let ang = (t as f32) * f;
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
    }
    Ok((
        HostTensor::from_f32(&cos, [seq_len, half])?,
        HostTensor::from_f32(&sin, [seq_len, half])?,
    ))
}

/// Record the 2-layer 64-dim RoPE `ContinuousTransformer` preceding `OobleckDecoder` inside
/// Strassen [`Ops<'g>`] (`z: [1, A, latent_dim]` F32, `cos/sin: [A, rotary_dim/2]` F32).
pub fn record_ear_vae_transformer_ops<'g>(
    ops: &Ops<'g>,
    cfg: &EarVaeConfig,
    z: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let shape = ops.shape(z)?;
    let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
    let heads = cfg.transformer_heads();
    let dh = cfg.transformer_dim_heads;
    let inner_dim = dim * 4;

    let mut x = z;
    let tr = ops.sub("transformers");
    for layer in 0..cfg.transformer_depth {
        x = tr.block(layer, "layers", |b| {
            // Self-attention branch
            let n = b.layer_norm("pre_norm", x, 1e-5, true)?;
            let attn = b.sub("self_attn");
            let qkv = attn.linear("to_qkv", n, dim * 3)?;
            let q = b.reshape(b.slice(qkv, 2, 0, dim)?, [batch, seq_len, heads, dh])?;
            let k = b.reshape(b.slice(qkv, 2, dim, dim)?, [batch, seq_len, heads, dh])?;
            let v = b.reshape(b.slice(qkv, 2, 2 * dim, dim)?, [batch, seq_len, heads, dh])?;
            let q = b.rope(q, cos, sin, false, 10_000.0)?;
            let k = b.rope(k, cos, sin, false, 10_000.0)?;
            // In half precision, as the original does: no card kernel takes more here.
            let [q, k, v] = [b.cast(q, DType::Fp16)?, b.cast(k, DType::Fp16)?, b.cast(v, DType::Fp16)?];
            let a = b.attention(q, &[(k, v)], &Attn::new(heads, heads, dh))?;
            let a = b.cast(a, DType::F32)?;
            let a = attn.linear("to_out", b.reshape(a, [batch, seq_len, dim])?, dim)?;
            let x1 = b.add(x, a)?;

            // SwiGLU feed-forward branch (`x, gate = proj(x).chunk(2); x * silu(gate)` -> gate_first=false!)
            let fn_out = b.layer_norm("ff_norm", x1, 1e-5, true)?;
            let ff = b.sub("ff.ff");
            let proj = ff.linear_bias("0.proj", fn_out, inner_dim * 2)?;
            let gated = ff.swiglu_packed(proj, false)?;
            let ff_out = ff.linear_bias("2", gated, dim)?;
            b.add(x1, ff_out)
        })?;
    }
    Ok(x)
}

fn oobleck_residual_unit<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    channels: usize,
    dilation: usize,
) -> strassen::prelude::Result<Value<'g>> {
    let pad = (dilation * (7 - 1)) / 2;
    let l = ops.sub("layers");
    // Verbatim `ear_vae.py:66-76`: layers.0 and layers.2 share the same `SnakeBeta` parameters (`layers.0.{alpha,beta}`).
    let h = l.snake_beta("0", x, "0.alpha", "0.beta", &[channels], true)?;
    let h = l.conv1d("1", h, channels, 7, 1, pad, pad, dilation, 1, 0, BiasMode::Required)?;
    let h = l.snake_beta("2", h, "0.alpha", "0.beta", &[channels], true)?;
    let h = l.conv1d("3", h, channels, 1, 1, 0, 0, 1, 1, 0, BiasMode::Required)?;
    ops.add(x, h)
}

/// Record the `OobleckDecoder` 1D Conv + `SnakeBeta` upsampling stack inside Strassen [`Ops<'g>`].
///
/// Input: `h_chunk` `[1, latent_dim, chunk_latents]` F32 (post-`ContinuousTransformer`, transposed).
/// Output: `[1, 2, chunk_latents * hop_samples]` F32 stereo waveform.
pub fn record_ear_vae_oobleck_decoder_ops<'g>(
    ops: &Ops<'g>,
    cfg: &EarVaeConfig,
    h_chunk: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let widths = cfg.widths();
    let dec = ops.sub("decoder.layers");
    let mut x = dec.conv1d("0", h_chunk, *widths.last().unwrap(), 7, 1, 3, 3, 1, 1, 0, BiasMode::Required)?;

    let num_stages = cfg.strides.len();
    for stage in 0..num_stages {
        let rev_idx = num_stages - stage;
        let in_c = widths[rev_idx];
        let out_c = widths[rev_idx - 1];
        let stride = cfg.strides[rev_idx - 1];
        let blk = dec.sub(format!("{}.layers", stage + 1));
        x = blk.snake_beta("0", x, "0.alpha", "0.beta", &[in_c], true)?;
        x = blk.conv_transpose1d(
            "1",
            x,
            out_c,
            2 * stride,
            stride,
            stride.div_ceil(2),
            0,
            1,
            1,
            BiasMode::Required,
        )?;
        for (r_idx, dilation) in [1usize, 3, 9].into_iter().enumerate() {
            x = oobleck_residual_unit(&blk.sub(format!("{}", r_idx + 2)), x, out_c, dilation)?;
        }
    }

    let post_act_idx = num_stages + 1;
    let post_conv_idx = num_stages + 2;
    x = dec.snake_beta(
        &format!("{post_act_idx}"),
        x,
        &format!("{post_act_idx}.alpha"),
        &format!("{post_act_idx}.beta"),
        &[widths[0]],
        true,
    )?;
    dec.conv1d(
        &format!("{post_conv_idx}"),
        x,
        cfg.stereo_channels,
        7,
        1,
        3,
        3,
        1,
        1,
        0,
        BiasMode::None,
    )
}

/// Record the `OobleckEncoder` 1D Conv + `SnakeBeta` downsampling stack inside Strassen [`Ops<'g>`],
/// returning the posterior mean `[1, latent_dim, samples / hop_samples]`.
pub fn record_ear_vae_oobleck_encoder_ops<'g>(
    ops: &Ops<'g>,
    cfg: &EarVaeConfig,
    wav_chunk: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let widths = cfg.widths();
    let enc = ops.sub("encoder.layers");
    let mut x = enc.conv1d("0", wav_chunk, widths[0], 7, 1, 3, 3, 1, 1, 0, BiasMode::Required)?;

    for (stage, &stride) in cfg.strides.iter().enumerate() {
        let in_c = widths[stage];
        let out_c = widths[stage + 1];
        let blk = enc.sub(format!("{}.layers", stage + 1));
        for (r_idx, dilation) in [1usize, 3, 9].into_iter().enumerate() {
            x = oobleck_residual_unit(&blk.sub(format!("{r_idx}")), x, in_c, dilation)?;
        }
        x = blk.snake_beta("3", x, "3.alpha", "3.beta", &[in_c], true)?;
        let pad = stride.div_ceil(2);
        x = blk.conv1d("4", x, out_c, 2 * stride, stride, pad, pad, 1, 1, 0, BiasMode::Required)?;
    }

    let post_act_idx = cfg.strides.len() + 1;
    let post_conv_idx = cfg.strides.len() + 2;
    let last_w = *widths.last().unwrap();
    x = enc.snake_beta(
        &format!("{post_act_idx}"),
        x,
        &format!("{post_act_idx}.alpha"),
        &format!("{post_act_idx}.beta"),
        &[last_w],
        true,
    )?;
    let moments = enc.conv1d(
        &format!("{post_conv_idx}"),
        x,
        2 * cfg.latent_dim,
        3,
        1,
        1,
        1,
        1,
        1,
        0,
        BiasMode::Required,
    )?;
    ops.slice(moments, 1, 0, cfg.latent_dim)
}

// ============================================================================
// Stable Audio Open 1.0 Oobleck Decoder (Apache-2.0 Preview 114B)
// ============================================================================

/// Complete structural hyperparameters of `stable-audio-open-1.0` Oobleck audio decoder used by
/// `sand-ai/MAGI-2-preview` (`model_config.json` & `sa_audio_vae.py`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StableAudioOpenConfig {
    pub sample_rate: usize,
    pub io_channels: usize,
    pub channels: usize,
    pub c_mults: Vec<usize>,
    pub strides: Vec<usize>,
    pub latent_dim: usize,
    pub use_snake: bool,
    pub final_tanh: bool,
    pub downsampling_ratio: usize,
    pub chunk_latents: usize,
    pub halo_latents: usize,
}

impl StableAudioOpenConfig {
    /// Canonical `sand-ai/MAGI-2-preview/stable-audio-open-1.0/model_config.json` decoder config.
    pub fn canonical() -> Self {
        Self {
            sample_rate: STABLE_AUDIO_OPEN_SAMPLE_RATE,
            io_channels: 2,
            channels: 128,
            c_mults: vec![1, 2, 4, 8, 16],
            strides: vec![2, 4, 4, 8, 8],
            latent_dim: 64,
            use_snake: true,
            final_tanh: false,
            downsampling_ratio: STABLE_AUDIO_OPEN_HOP_SAMPLES,
            chunk_latents: STABLE_AUDIO_OPEN_DEFAULT_CHUNK_LATENTS,
            halo_latents: STABLE_AUDIO_OPEN_DEFAULT_HALO_LATENTS,
        }
    }

    /// Parse either full `stable-audio-open-1.0/model_config.json` (nested under
    /// `model.pretransform.config.decoder.config`) or a standalone decoder JSON object.
    pub fn from_model_config_json(root: &Json) -> Result<Self> {
        let mut cfg = Self::canonical();
        if let Some(sr) = root.get("sample_rate").and_then(Json::as_u64) {
            cfg.sample_rate = sr as usize;
        }
        let pre = root
            .get("model")
            .and_then(|m| m.get("pretransform"))
            .and_then(|p| p.get("config"))
            .or_else(|| root.get("model"))
            .unwrap_or(root);
        if let Some(ds) = pre.get("downsampling_ratio").and_then(Json::as_u64) {
            cfg.downsampling_ratio = ds as usize;
        }
        if let Some(io) = pre.get("io_channels").and_then(Json::as_u64) {
            cfg.io_channels = io as usize;
        }
        if let Some(ld) = pre.get("latent_dim").and_then(Json::as_u64) {
            cfg.latent_dim = ld as usize;
        }
        let dec = pre
            .get("decoder")
            .and_then(|d| d.get("config"))
            .or_else(|| pre.get("decoder"))
            .unwrap_or(pre);
        if let Some(ch) = dec.get("channels").and_then(Json::as_u64) {
            cfg.channels = ch as usize;
        }
        if let Some(out_c) = dec.get("out_channels").and_then(Json::as_u64) {
            cfg.io_channels = out_c as usize;
        }
        if let Some(ld) = dec.get("latent_dim").and_then(Json::as_u64) {
            cfg.latent_dim = ld as usize;
        }
        if let Some(arr) = dec.get("c_mults").and_then(Json::as_array) {
            cfg.c_mults = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| Magi2Error::Config("invalid c_mults entry".into()))
                })
                .collect::<Result<Vec<_>>>()?;
        }
        if let Some(arr) = dec.get("strides").and_then(Json::as_array) {
            cfg.strides = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| Magi2Error::Config("invalid strides entry".into()))
                })
                .collect::<Result<Vec<_>>>()?;
        }
        if let Some(sn) = dec.get("use_snake").and_then(Json::as_bool) {
            cfg.use_snake = sn;
        }
        if let Some(ft) = dec.get("final_tanh").and_then(Json::as_bool) {
            cfg.final_tanh = ft;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let hop: usize = self.strides.iter().copied().product();
        if self.sample_rate == 0
            || self.io_channels != 2
            || self.channels == 0
            || self.latent_dim == 0
            || self.c_mults.is_empty()
            || self.c_mults.len() != self.strides.len()
            || !self.use_snake
            || hop == 0
            || self.downsampling_ratio != hop
            || self.chunk_latents == 0
        {
            return Err(Magi2Error::Config(format!(
                "invalid StableAudioOpenConfig (strides={:?}, downsampling_ratio={}, hop={hop})",
                self.strides, self.downsampling_ratio
            )));
        }
        Ok(())
    }

    /// Total temporal hop in raw Oobleck samples (`prod(strides) = 2048`).
    #[inline]
    pub fn hop_samples(&self) -> usize {
        self.strides.iter().copied().product()
    }

    /// Channel widths `[channels * 1, channels * c_mults[0], ...]`.
    pub fn widths(&self) -> Vec<usize> {
        let mut w = Vec::with_capacity(self.c_mults.len() + 1);
        w.push(self.channels);
        for &m in &self.c_mults {
            w.push(self.channels * m);
        }
        w
    }

    /// Exact raw Oobleck sample count decoded before optional Preview `441 / 512` resampling.
    #[inline]
    pub fn decoded_raw_samples(&self, num_latents: usize) -> usize {
        num_latents * self.hop_samples()
    }
}

/// Active audio decoder selected for a MAGI-2 pipeline run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Magi2AudioDecoderKind {
    /// Apache-2.0 Preview 114B (`stable-audio-open-1.0` Oobleck, `hop = 2048`, `441/512` resample).
    StableAudioOpen(StableAudioOpenConfig),
    /// Flagship 482B (`EAR_VAE` 2-layer RoPE transformer + Oobleck, `hop = 1024`, `AudioLatentStats`).
    EarVae(EarVaeConfig, Option<AudioLatentStats>),
}

/// Reconstruct a PyTorch `nn.utils.weight_norm(..., dim=0)` convolution weight tensor from
/// `(weight_g, weight_v)`:
/// `weight[i, ...] = weight_g[i] * weight_v[i, ...] / ||weight_v[i, ...]||_2`.
pub fn fuse_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    v_shape: &[usize],
) -> Result<Vec<f32>> {
    if v_shape.is_empty() || v_shape[0] == 0 {
        return Err(Magi2Error::Shape(format!(
            "weight_norm weight_v shape {v_shape:?} must be non-empty"
        )));
    }
    let outer = v_shape[0];
    let inner: usize = v_shape[1..].iter().copied().product();
    if weight_g.len() != outer {
        return Err(Magi2Error::Shape(format!(
            "weight_norm weight_g len {} != dim0 {outer} (v_shape={v_shape:?})",
            weight_g.len()
        )));
    }
    if weight_v.len() != outer * inner {
        return Err(Magi2Error::Shape(format!(
            "weight_norm weight_v len {} != {outer}*{inner}",
            weight_v.len()
        )));
    }
    let mut fused = vec![0.0_f32; weight_v.len()];
    for i in 0..outer {
        let src = &weight_v[i * inner..(i + 1) * inner];
        let dst = &mut fused[i * inner..(i + 1) * inner];
        let norm_sq: f64 = src.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let norm = norm_sq.sqrt();
        let scale = if norm > 0.0 {
            f64::from(weight_g[i]) / norm
        } else {
            0.0
        };
        for (o, &v) in dst.iter_mut().zip(src.iter()) {
            *o = (f64::from(v) * scale) as f32;
        }
    }
    Ok(fused)
}

/// ResidualUnit for `stable-audio-open-1.0` verbatim from `sa_audio_vae.py:94-106`:
/// unlike `EAR_VAE`, `layers.0` and `layers.2` have **distinct** `SnakeBeta` parameters
/// (`layers.0.{alpha,beta}` and `layers.2.{alpha,beta}`).
fn stable_audio_residual_unit<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    channels: usize,
    dilation: usize,
) -> strassen::prelude::Result<Value<'g>> {
    let pad = (dilation * (7 - 1)) / 2;
    let l = ops.sub("layers");
    let h = l.snake_beta("0", x, "0.alpha", "0.beta", &[channels], true)?;
    let h = l.conv1d("1", h, channels, 7, 1, pad, pad, dilation, 1, 0, BiasMode::Required)?;
    let h = l.snake_beta("2", h, "2.alpha", "2.beta", &[channels], true)?;
    let h = l.conv1d("3", h, channels, 1, 1, 0, 0, 1, 1, 0, BiasMode::Required)?;
    ops.add(x, h)
}

/// Record the `stable-audio-open-1.0` `OobleckDecoder` 1D Conv + `SnakeBeta` upsampling stack
/// inside Strassen [`Ops<'g>`], reusing the exact Oobleck building blocks from `EAR_VAE` while
/// matching `sa_audio_vae.py`'s distinct per-sublayer `SnakeBeta` keys.
///
/// Input: `z_chunk` `[1, latent_dim, chunk_latents]` F32.
/// Output: `[1, io_channels, chunk_latents * downsampling_ratio]` F32 stereo waveform.
pub fn record_stable_audio_oobleck_decoder_ops<'g>(
    ops: &Ops<'g>,
    cfg: &StableAudioOpenConfig,
    z_chunk: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let widths = cfg.widths();
    let dec = ops.sub("decoder.layers");
    let mut x = dec.conv1d(
        "0",
        z_chunk,
        *widths.last().unwrap(),
        7,
        1,
        3,
        3,
        1,
        1,
        0,
        BiasMode::Required,
    )?;

    let num_stages = cfg.strides.len();
    for stage in 0..num_stages {
        let rev_idx = num_stages - stage;
        let in_c = widths[rev_idx];
        let out_c = widths[rev_idx - 1];
        let stride = cfg.strides[rev_idx - 1];
        let blk = dec.sub(format!("{}.layers", stage + 1));
        x = blk.snake_beta("0", x, "0.alpha", "0.beta", &[in_c], true)?;
        x = blk.conv_transpose1d(
            "1",
            x,
            out_c,
            2 * stride,
            stride,
            stride.div_ceil(2),
            0,
            1,
            1,
            BiasMode::Required,
        )?;
        for (r_idx, dilation) in [1usize, 3, 9].into_iter().enumerate() {
            x = stable_audio_residual_unit(&blk.sub(format!("{}", r_idx + 2)), x, out_c, dilation)?;
        }
    }

    let post_act_idx = num_stages + 1;
    let post_conv_idx = num_stages + 2;
    x = dec.snake_beta(
        &format!("{post_act_idx}"),
        x,
        &format!("{post_act_idx}.alpha"),
        &format!("{post_act_idx}.beta"),
        &[widths[0]],
        true,
    )?;
    dec.conv1d(
        &format!("{post_conv_idx}"),
        x,
        cfg.io_channels,
        7,
        1,
        3,
        3,
        1,
        1,
        0,
        BiasMode::None,
    )
}

/// Plan bounded-VRAM halo-padded decode chunks for `StableAudioOpenDecoder`.
pub fn plan_stable_audio_decode_chunks(
    cfg: &StableAudioOpenConfig,
    num_latents: usize,
) -> Result<Vec<EarVaeDecodeChunk>> {
    cfg.validate()?;
    if num_latents == 0 {
        return Err(Magi2Error::Shape(
            "StableAudioOpen decode requires num_latents >= 1".into(),
        ));
    }
    let hop = cfg.hop_samples();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < num_latents {
        let end = (start + cfg.chunk_latents).min(num_latents);
        let left = start.saturating_sub(cfg.halo_latents);
        let right = (end + cfg.halo_latents).min(num_latents);
        chunks.push(EarVaeDecodeChunk {
            input_latent_start: left,
            input_latent_end: right,
            chunk_sample_start: (start - left) * hop,
            chunk_sample_end: (end - left) * hop,
            dst_sample_start: start * hop,
            dst_sample_end: end * hop,
        });
        start = end;
    }
    Ok(chunks)
}

/// Load `stable-audio-open-1.0` Oobleck decoder weights into a [`CheckpointWeightStore`] under
/// `slot`, accepting either:
/// - a HuggingFace directory (`model.safetensors` + optional `model_config.json`),
/// - a single `.safetensors` file (e.g. `stable-audio-open-1.0/model.safetensors`), or
/// - a `cozytensors/2` checkpoint path.
///
/// Strips `pretransform.model.` prefixes and fuses any PyTorch `weight_norm` (`weight_g` +
/// `weight_v`) pairs into standard `.weight` tensors automatically.
pub fn load_stable_audio_open_decoder_weights(
    path: &Path,
    slot: &str,
) -> Result<(Arc<CheckpointWeightStore>, StableAudioOpenConfig)> {
    let mut cfg = StableAudioOpenConfig::canonical();
    if path.is_dir() {
        let cfg_path = path.join("model_config.json");
        if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path)?;
            let json: Json = serde_json::from_str(&raw)
                .map_err(|e| Magi2Error::Config(format!("parse {}: {e}", cfg_path.display())))?;
            cfg = StableAudioOpenConfig::from_model_config_json(&json)?;
        }
    }

    if is_cozytensors_path(path) {
        let ck = Arc::new(
            tensorfs::store::Checkpoint::folder(path, None)
                .map_err(|e| Magi2Error::Runtime(format!("open audio VAE cozytensors: {e}")))?,
        );
        let comp_name = select_audio_component_name(&ck)?;
        let store = Arc::new(CheckpointWeightStore::new());
        let mount = CheckpointMount::new(slot, Arc::clone(&ck), &comp_name).with_key_map(|k| {
            k.strip_prefix("pretransform.model.")
                .map(str::to_owned)
        });
        store.mount(mount)?;
        return Ok((store, cfg));
    }

    let sf_path = if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    };
    let archive = SafetensorsArchive::from_file(&sf_path)
        .map_err(|e| Magi2Error::Runtime(format!("read {}: {e}", sf_path.display())))?;
    let store = insert_oobleck_safetensors_with_weight_norm(
        &archive,
        slot,
        &["pretransform.model."],
        Some("decoder."),
    )?;
    Ok((store, cfg))
}

/// Load `EAR_VAE` weights from a `.safetensors` file, directory (`model.safetensors` /
/// `ear_vae.safetensors`), or `cozytensors/2` checkpoint into `slot`, fusing any `weight_norm`
/// (`weight_g` / `weight_v`) pairs if present.
pub fn load_ear_vae_weights(path: &Path, slot: &str) -> Result<Arc<CheckpointWeightStore>> {
    if is_cozytensors_path(path) {
        let ck = Arc::new(
            tensorfs::store::Checkpoint::folder(path, None)
                .map_err(|e| Magi2Error::Runtime(format!("open EAR_VAE cozytensors: {e}")))?,
        );
        let comp_name = select_audio_component_name(&ck)?;
        let store = Arc::new(CheckpointWeightStore::new());
        store.mount_checkpoint(slot, ck, comp_name)?;
        return Ok(store);
    }

    let sf_path = if path.is_dir() {
        let cand_a = path.join("model.safetensors");
        if cand_a.is_file() {
            cand_a
        } else {
            path.join("ear_vae.safetensors")
        }
    } else {
        path.to_path_buf()
    };
    let archive = SafetensorsArchive::from_file(&sf_path)
        .map_err(|e| Magi2Error::Runtime(format!("read {}: {e}", sf_path.display())))?;
    insert_oobleck_safetensors_with_weight_norm(&archive, slot, &["module."], None)
}

/// Load `[64]` `AudioLatentStats` `(mean, std)` from `audio_latent_stats.safetensors`.
pub fn load_audio_latent_stats(path: &Path) -> Result<AudioLatentStats> {
    let archive = SafetensorsArchive::from_file(path)
        .map_err(|e| Magi2Error::Runtime(format!("read {}: {e}", path.display())))?;
    let mean = archive
        .read_f32("mean")
        .or_else(|_| archive.read_f32("audio_mean"))
        .map_err(|e| Magi2Error::Config(format!("missing mean in {}: {e}", path.display())))?
        .1;
    let std = archive
        .read_f32("std")
        .or_else(|_| archive.read_f32("audio_std"))
        .map_err(|e| Magi2Error::Config(format!("missing std in {}: {e}", path.display())))?
        .1;
    AudioLatentStats::new(mean, std)
}

fn is_cozytensors_path(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cozytensors"));
    }
    if path.is_dir()
        && let Ok(rd) = std::fs::read_dir(path)
    {
        for entry in rd.flatten() {
            if entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("cozytensors"))
            {
                return true;
            }
        }
    }
    false
}

fn select_audio_component_name(ck: &tensorfs::store::Checkpoint) -> Result<String> {
    for preferred in ["audio_vae", "audio_decoder", "vae", "model"] {
        if ck.header().component(preferred).is_some() {
            return Ok(preferred.to_owned());
        }
    }
    ck.components()
        .first()
        .map(|c| c.name.clone())
        .ok_or_else(|| Magi2Error::Config("audio VAE cozytensors has no components".into()))
}

fn insert_oobleck_safetensors_with_weight_norm(
    archive: &SafetensorsArchive<'_>,
    slot: &str,
    strip_prefixes: &[&str],
    required_prefix: Option<&str>,
) -> Result<Arc<CheckpointWeightStore>> {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut weight_gs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut weight_vs: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();

    for view in archive.iter() {
        let mut key = view.name;
        for pfx in strip_prefixes {
            if let Some(rest) = key.strip_prefix(pfx) {
                key = rest;
            }
        }
        if let Some(req) = required_prefix
            && !key.starts_with(req)
        {
            continue;
        }
        let vals = view
            .to_f32_vec()
            .map_err(|e| Magi2Error::Runtime(format!("decode tensor {key}: {e}")))?;
        if let Some(stem) = key.strip_suffix(".weight_g") {
            weight_gs.insert(stem.to_owned(), vals);
        } else if let Some(stem) = key.strip_suffix(".weight_v") {
            weight_vs.insert(stem.to_owned(), (view.shape.to_vec(), vals));
        } else if let Some(stem) = key.strip_suffix("_norm.gamma") {
            store.insert_f32(slot, format!("{stem}_norm.weight"), view.shape.to_vec(), &vals)?;
        } else if let Some(stem) = key.strip_suffix("_norm.beta") {
            store.insert_f32(slot, format!("{stem}_norm.bias"), view.shape.to_vec(), &vals)?;
        } else {
            store.insert_f32(slot, key, view.shape.to_vec(), &vals)?;
        }
    }

    for (stem, (v_shape, v_vals)) in weight_vs {
        let Some(g_vals) = weight_gs.remove(&stem) else {
            return Err(Magi2Error::Config(format!(
                "safetensors audio VAE tensor '{stem}.weight_v' missing paired '{stem}.weight_g'"
            )));
        };
        let fused = fuse_weight_norm_dim0(&g_vals, &v_vals, &v_shape)?;
        store.insert_f32(slot, format!("{stem}.weight"), v_shape, &fused)?;
    }
    Ok(store)
}

fn open_audio_session(
    engine: Arc<Engine>,
    store: Arc<CheckpointWeightStore>,
    vram_cap_bytes: Option<u64>,
) -> Result<HostAuthorSession> {
    if engine.is_cuda() {
        Ok(HostAuthorSession::open_for_engine(engine, vram_cap_bytes, store)?)
    } else {
        Ok(HostAuthorSession::open_cpu(engine, store)?)
    }
}

/// Decode Preview 114B audio latents `[num_latents, 64]` into planar stereo 44.1 kHz `f32`
/// waveforms `(left, right)` using `StableAudioOpenDecoder` on CPU or CUDA via Strassen.
///
/// When `resample_preview_25fps` is `true` (canonical for `MAGI-2-preview` where
/// `audio_latent_fps = 25.0` and `hop = 2048` -> `51200` raw samples/sec), applies the exact
/// upstream `441 / 512` (`51200 Hz -> 44100 Hz`) Kaiser-sinc resampling via `strassen-media`.
pub fn decode_stable_audio_open_latents(
    engine: Arc<Engine>,
    store: Arc<CheckpointWeightStore>,
    cfg: &StableAudioOpenConfig,
    latents_ac: &[f32],
    num_latents: usize,
    resample_preview_25fps: bool,
    vram_cap_bytes: Option<u64>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    cfg.validate()?;
    let c = cfg.latent_dim;
    if num_latents == 0 || latents_ac.len() != num_latents * c {
        return Err(Magi2Error::Shape(format!(
            "decode_stable_audio_open_latents len {} != {num_latents} * {c}",
            latents_ac.len()
        )));
    }
    let chunks = plan_stable_audio_decode_chunks(cfg, num_latents)?;
    let total_raw = cfg.decoded_raw_samples(num_latents);
    let mut left = vec![0.0_f32; total_raw];
    let mut right = vec![0.0_f32; total_raw];

    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut host = open_audio_session(engine, store, vram_cap_bytes)?;

    for chunk in chunks {
        let chunk_t = chunk.input_latent_end - chunk.input_latent_start;
        // Transpose [chunk_t, C] -> [1, C, chunk_t]
        let mut z_ct = vec![0.0_f32; c * chunk_t];
        for t in 0..chunk_t {
            let src_row = &latents_ac[(chunk.input_latent_start + t) * c
                ..(chunk.input_latent_start + t + 1) * c];
            for ch in 0..c {
                z_ct[ch * chunk_t + t] = src_row[ch];
            }
        }
        let cfg_c = cfg.clone();
        let (shape, wav) = {
            let mut env = harness.env();
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let z = req
                        .import(HostTensor::from_f32(&z_ct, [1, c, chunk_t])?)
                        .await?;
                    let y = req
                        .compute(&z, |ops, z_in| {
                            record_stable_audio_oobleck_decoder_ops(ops, &cfg_c, z_in)
                        })
                        .await?;
                    let ht = req.readback(&y).await?;
                    Ok((ht.shape().to_vec(), ht.to_f32()?))
                })
            })?
        };
        if shape.len() != 3 || shape[0] != 1 || shape[1] != 2 {
            return Err(Magi2Error::Shape(format!(
                "StableAudioOpen chunk output shape {shape:?} expected [1, 2, S]"
            )));
        }
        let chunk_samples = shape[2];
        let keep = chunk.chunk_sample_end - chunk.chunk_sample_start;
        let l_slice = &wav[chunk.chunk_sample_start..chunk.chunk_sample_start + keep];
        let r_slice = &wav[chunk_samples + chunk.chunk_sample_start
            ..chunk_samples + chunk.chunk_sample_start + keep];
        left[chunk.dst_sample_start..chunk.dst_sample_end].copy_from_slice(l_slice);
        right[chunk.dst_sample_start..chunk.dst_sample_end].copy_from_slice(r_slice);
    }

    if cfg.final_tanh {
        for v in left.iter_mut().chain(right.iter_mut()) {
            *v = v.tanh();
        }
    }

    if resample_preview_25fps {
        // Preview latents run at 25.0 fps * 2048 hop = 51200 Hz -> resample by 441/512 to 44100 Hz.
        let mut planar = Vec::with_capacity(total_raw * 2);
        planar.extend_from_slice(&left);
        planar.extend_from_slice(&right);
        let (res, out_len) = resample_waveform(
            &planar,
            2,
            51_200,
            cfg.sample_rate as u32,
            ResampleWindow::Kaiser {
                beta: KAISER_DEFAULT_BETA,
            },
        )?;
        Ok((res[..out_len].to_vec(), res[out_len..2 * out_len].to_vec()))
    } else {
        Ok((left, right))
    }
}

/// Decode Flagship 482B `EAR_VAE` audio latents `[num_latents, 64]` into planar stereo 44.1 kHz
/// `f32` waveforms `(left, right)` on CPU or CUDA via Strassen (2-layer RoPE transformer +
/// halo-chunked `OobleckDecoder`).
pub fn decode_ear_vae_latents(
    engine: Arc<Engine>,
    store: Arc<CheckpointWeightStore>,
    cfg: &EarVaeConfig,
    stats: Option<&AudioLatentStats>,
    latents_ac: &[f32],
    num_latents: usize,
    vram_cap_bytes: Option<u64>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    cfg.validate()?;
    let c = cfg.latent_dim;
    if num_latents == 0 || latents_ac.len() != num_latents * c {
        return Err(Magi2Error::Shape(format!(
            "decode_ear_vae_latents len {} != {num_latents} * {c}",
            latents_ac.len()
        )));
    }
    let denorm = match stats {
        Some(st) => st.denormalize(latents_ac)?,
        None => latents_ac.to_vec(),
    };
    let (cos_ht, sin_ht) = ear_vae_rotary_cos_sin(num_latents, cfg.rotary_dim)?;
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut host = open_audio_session(engine, store, vram_cap_bytes)?;

    // 1. Run 2-layer RoPE ContinuousTransformer over full audio sequence [1, A, C].
    let cfg_tr = cfg.clone();
    let h_ac = {
        let mut env = harness.env();
        host.run_request(&mut env, 1, move |req| {
            Box::pin(async move {
                let z = req
                    .import(HostTensor::from_f32(&denorm, [1, num_latents, c])?)
                    .await?;
                let c_t = req.import(cos_ht).await?;
                let s_t = req.import(sin_ht).await?;
                let inputs = vec![z, c_t, s_t];
                let h = req
                    .compute(&inputs, |ops, xs| {
                        record_ear_vae_transformer_ops(ops, &cfg_tr, xs[0], xs[1], xs[2])
                    })
                    .await?;
                let ht = req.readback(&h).await?;
                ht.to_f32()
            })
        })?
    };

    // 2. Halo-chunked OobleckDecoder [1, C, chunk_t] -> [1, 2, chunk_t * 1024].
    let chunks = plan_ear_vae_decode_chunks(cfg, num_latents)?;
    let total_samples = cfg.decoded_samples(num_latents);
    let mut left = vec![0.0_f32; total_samples];
    let mut right = vec![0.0_f32; total_samples];

    for chunk in chunks {
        let chunk_t = chunk.input_latent_end - chunk.input_latent_start;
        let mut h_ct = vec![0.0_f32; c * chunk_t];
        for t in 0..chunk_t {
            let src_row = &h_ac[(chunk.input_latent_start + t) * c
                ..(chunk.input_latent_start + t + 1) * c];
            for ch in 0..c {
                h_ct[ch * chunk_t + t] = src_row[ch];
            }
        }
        let cfg_dec = cfg.clone();
        let (shape, wav) = {
            let mut env = harness.env();
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let h_in = req
                        .import(HostTensor::from_f32(&h_ct, [1, c, chunk_t])?)
                        .await?;
                    let y = req
                        .compute(&h_in, |ops, x| {
                            record_ear_vae_oobleck_decoder_ops(ops, &cfg_dec, x)
                        })
                        .await?;
                    let ht = req.readback(&y).await?;
                    Ok((ht.shape().to_vec(), ht.to_f32()?))
                })
            })?
        };
        if shape.len() != 3 || shape[0] != 1 || shape[1] != 2 {
            return Err(Magi2Error::Shape(format!(
                "EAR_VAE chunk output shape {shape:?} expected [1, 2, S]"
            )));
        }
        let chunk_samples = shape[2];
        let keep = chunk.chunk_sample_end - chunk.chunk_sample_start;
        let l_slice = &wav[chunk.chunk_sample_start..chunk.chunk_sample_start + keep];
        let r_slice = &wav[chunk_samples + chunk.chunk_sample_start
            ..chunk_samples + chunk.chunk_sample_start + keep];
        left[chunk.dst_sample_start..chunk.dst_sample_end].copy_from_slice(l_slice);
        right[chunk.dst_sample_start..chunk.dst_sample_end].copy_from_slice(r_slice);
    }

    Ok((left, right))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::author::CheckpointWeightStore;
    use strassen_model::{HostAuthorSession, LocalRunHarness};

    use super::*;
    use crate::sampler::latent_lengths;

    #[test]
    fn ear_vae_44_1khz_stereo_sample_counts_and_halo_chunk_stitching() {
        let cfg = EarVaeConfig::canonical();
        cfg.validate().unwrap();
        assert_eq!(cfg.hop_samples(), 1024);
        assert!((cfg.latents_per_second() - 43.066_406_25).abs() < 1e-6);

        // 5s @ 12.5 fps -> 224 audio latents -> 229,376 stereo samples @ 44.1 kHz
        let (v5, a5) = latent_lengths(5.0, 12.5, 4).unwrap();
        assert_eq!((v5, a5), (17, 224));
        assert_eq!(cfg.decoded_samples(a5), 229_376);

        // 10s @ 12.5 fps -> 431 audio latents -> 441,344 stereo samples (4 chunks of 128/128/128/47)
        let (_v10, a10) = latent_lengths(10.0, 12.5, 4).unwrap();
        assert_eq!(a10, 431);
        assert_eq!(cfg.decoded_samples(a10), 441_344);

        let chunks = plan_ear_vae_decode_chunks(&cfg, a10).unwrap();
        assert_eq!(chunks.len(), 4);
        // Verify contiguous zero-gap, zero-overlap coverage of [0..441_344]
        let mut cursor = 0usize;
        for c in &chunks {
            assert_eq!(c.dst_sample_start, cursor);
            assert_eq!(
                c.dst_sample_end - c.dst_sample_start,
                c.chunk_sample_end - c.chunk_sample_start
            );
            cursor = c.dst_sample_end;
        }
        assert_eq!(cursor, 441_344);
        // Middle chunk 1 carries exact 16-latent halo on both left and right sides!
        assert_eq!(chunks[1].input_latent_start, 128 - 16);
        assert_eq!(chunks[1].input_latent_end, 256 + 16);

        // Audio latent normalization roundtrip
        let stats = AudioLatentStats::new(vec![0.5; 64], vec![2.0; 64]).unwrap();
        let raw: Vec<f32> = (0..128).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let norm = stats.normalize(&raw).unwrap();
        let denorm = stats.denormalize(&norm).unwrap();
        for (a, b) in raw.iter().zip(denorm.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn tiny_ear_vae_decoder_runs_transformer_snake_beta_and_oobleck_on_cpu() {
        let cfg = EarVaeConfig {
            sample_rate: 44_100,
            stereo_channels: 2,
            base_channels: 4,
            latent_dim: 8,
            c_mults: vec![1, 2],
            strides: vec![2, 4], // hop = 8 samples/latent
            transformer_depth: 1,
            transformer_dim_heads: 4,
            rotary_dim: 4,
            chunk_latents: 4,
            halo_latents: 1,
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.hop_samples(), 8);

        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "model";
        // Transformer layer 0 weights
        let p = "transformers.layers.0";
        store.insert_f32(slot, format!("{p}.pre_norm.weight"), [8], &[1.0; 8]).unwrap();
        store.insert_f32(slot, format!("{p}.pre_norm.bias"), [8], &[0.0; 8]).unwrap();
        store.insert_f32(slot, format!("{p}.self_attn.to_qkv.weight"), [24, 8], &vec![0.02; 24 * 8]).unwrap();
        store.insert_f32(slot, format!("{p}.self_attn.to_out.weight"), [8, 8], &vec![0.02; 64]).unwrap();
        store.insert_f32(slot, format!("{p}.ff_norm.weight"), [8], &[1.0; 8]).unwrap();
        store.insert_f32(slot, format!("{p}.ff_norm.bias"), [8], &[0.0; 8]).unwrap();
        store.insert_f32(slot, format!("{p}.ff.ff.0.proj.weight"), [64, 8], &vec![0.02; 64 * 8]).unwrap();
        store.insert_f32(slot, format!("{p}.ff.ff.0.proj.bias"), [64], &vec![0.0; 64]).unwrap();
        store.insert_f32(slot, format!("{p}.ff.ff.2.weight"), [8, 32], &vec![0.02; 8 * 32]).unwrap();
        store.insert_f32(slot, format!("{p}.ff.ff.2.bias"), [8], &vec![0.0; 8]).unwrap();

        // Oobleck decoder weights (widths = [4, 4, 8], strides reversed = [4, 2])
        let add_snake = |k: &str, c: usize| {
            store.insert_f32(slot, format!("{k}.alpha"), [c], &vec![0.0; c]).unwrap();
            store.insert_f32(slot, format!("{k}.beta"), [c], &vec![0.0; c]).unwrap();
        };
        let add_c1 = |k: &str, cout: usize, cin: usize, ks: usize, bias: bool| {
            store.insert_f32(slot, format!("{k}.weight"), [cout, cin, ks], &vec![0.01; cout * cin * ks]).unwrap();
            if bias {
                store.insert_f32(slot, format!("{k}.bias"), [cout], &vec![0.0; cout]).unwrap();
            }
        };
        let add_ct1 = |k: &str, cin: usize, cout: usize, ks: usize| {
            store.insert_f32(slot, format!("{k}.weight"), [cin, cout, ks], &vec![0.01; cin * cout * ks]).unwrap();
            store.insert_f32(slot, format!("{k}.bias"), [cout], &vec![0.0; cout]).unwrap();
        };
        let add_ru = |pfx: &str, c: usize| {
            add_snake(&format!("{pfx}.layers.0"), c);
            add_c1(&format!("{pfx}.layers.1"), c, c, 7, true);
            add_c1(&format!("{pfx}.layers.3"), c, c, 1, true);
        };

        add_c1("decoder.layers.0", 8, 8, 7, true);
        // Stage 0: 8 -> 4, stride=4, k=8
        add_snake("decoder.layers.1.layers.0", 8);
        add_ct1("decoder.layers.1.layers.1", 8, 4, 8);
        for r in 2..5 {
            add_ru(&format!("decoder.layers.1.layers.{r}"), 4);
        }
        // Stage 1: 4 -> 4, stride=2, k=4
        add_snake("decoder.layers.2.layers.0", 4);
        add_ct1("decoder.layers.2.layers.1", 4, 4, 4);
        for r in 2..5 {
            add_ru(&format!("decoder.layers.2.layers.{r}"), 4);
        }
        add_snake("decoder.layers.3", 4);
        add_c1("decoder.layers.4", 2, 4, 7, false);

        let num_latents = 6;
        let (cos_ht, sin_ht) = ear_vae_rotary_cos_sin(num_latents, cfg.rotary_dim).unwrap();
        let mut harness = LocalRunHarness::new();
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
        let (shape, samples) = {
            let mut env = harness.env();
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let z = req
                        .import(HostTensor::from_f32(&vec![0.1; num_latents * 8], [1, num_latents, 8])?)
                        .await?;
                    let c_t = req.import(cos_ht).await?;
                    let s_t = req.import(sin_ht).await?;
                    let inputs = vec![z, c_t, s_t];
                    let y = req
                        .compute(&inputs, |ops, xs| {
                            let h = record_ear_vae_transformer_ops(ops, &cfg, xs[0], xs[1], xs[2])?;
                            let h_t = ops.permute(h, &[0, 2, 1])?;
                            record_ear_vae_oobleck_decoder_ops(ops, &cfg, h_t)
                        })
                        .await?;
                    let ht = req.readback(&y).await?;
                    Ok((ht.shape().to_vec(), ht.to_f32()?))
                })
            })
            .unwrap()
        };

        assert_eq!(shape, vec![1, 2, num_latents * 8]);
        assert_eq!(samples.len(), 2 * num_latents * 8);
        assert!(samples.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn stable_audio_open_config_weight_norm_and_cpu_decode() {
        let model_cfg_json = serde_json::json!({
            "sample_rate": 44100,
            "model": {
                "pretransform": {
                    "type": "autoencoder",
                    "config": {
                        "decoder": {
                            "type": "oobleck",
                            "config": {
                                "out_channels": 2,
                                "channels": 128,
                                "c_mults": [1, 2, 4, 8, 16],
                                "strides": [2, 4, 4, 8, 8],
                                "latent_dim": 64,
                                "use_snake": true,
                                "final_tanh": false
                            }
                        },
                        "latent_dim": 64,
                        "downsampling_ratio": 2048,
                        "io_channels": 2
                    }
                }
            }
        });
        let parsed = StableAudioOpenConfig::from_model_config_json(&model_cfg_json).unwrap();
        assert_eq!(parsed, StableAudioOpenConfig::canonical());
        assert_eq!(parsed.hop_samples(), 2048);

        // Verify PyTorch weight_norm(dim=0) reconstruction
        let g = [2.0_f32, 5.0];
        let v = [3.0_f32, 4.0, 0.0, 1.0]; // row0 norm=5, row1 norm=1
        let w = fuse_weight_norm_dim0(&g, &v, &[2, 1, 2]).unwrap();
        assert!((w[0] - 1.2).abs() < 1e-6);
        assert!((w[1] - 1.6).abs() < 1e-6);
        assert!((w[2] - 0.0).abs() < 1e-6);
        assert!((w[3] - 5.0).abs() < 1e-6);

        // Tiny StableAudioOpenDecoder end-to-end CPU execution with distinct ResidualUnit SnakeBeta keys
        let tiny_cfg = StableAudioOpenConfig {
            sample_rate: 44_100,
            io_channels: 2,
            channels: 4,
            c_mults: vec![1, 2],
            strides: vec![2, 4], // hop = 8
            latent_dim: 8,
            use_snake: true,
            final_tanh: false,
            downsampling_ratio: 8,
            chunk_latents: 4,
            halo_latents: 1,
        };
        tiny_cfg.validate().unwrap();
        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "model";
        let add_snake = |k: &str, c: usize| {
            store.insert_f32(slot, format!("{k}.alpha"), [c], &vec![0.0; c]).unwrap();
            store.insert_f32(slot, format!("{k}.beta"), [c], &vec![0.0; c]).unwrap();
        };
        let add_c1 = |k: &str, cout: usize, cin: usize, ks: usize, bias: bool| {
            store.insert_f32(slot, format!("{k}.weight"), [cout, cin, ks], &vec![0.01; cout * cin * ks]).unwrap();
            if bias {
                store.insert_f32(slot, format!("{k}.bias"), [cout], &vec![0.0; cout]).unwrap();
            }
        };
        let add_ct1 = |k: &str, cin: usize, cout: usize, ks: usize| {
            store.insert_f32(slot, format!("{k}.weight"), [cin, cout, ks], &vec![0.01; cin * cout * ks]).unwrap();
            store.insert_f32(slot, format!("{k}.bias"), [cout], &vec![0.0; cout]).unwrap();
        };
        let add_sa_ru = |pfx: &str, c: usize| {
            add_snake(&format!("{pfx}.layers.0"), c);
            add_c1(&format!("{pfx}.layers.1"), c, c, 7, true);
            add_snake(&format!("{pfx}.layers.2"), c);
            add_c1(&format!("{pfx}.layers.3"), c, c, 1, true);
        };
        add_c1("decoder.layers.0", 8, 8, 7, true);
        add_snake("decoder.layers.1.layers.0", 8);
        add_ct1("decoder.layers.1.layers.1", 8, 4, 8);
        for r in 2..5 {
            add_sa_ru(&format!("decoder.layers.1.layers.{r}"), 4);
        }
        add_snake("decoder.layers.2.layers.0", 4);
        add_ct1("decoder.layers.2.layers.1", 4, 4, 4);
        for r in 2..5 {
            add_sa_ru(&format!("decoder.layers.2.layers.{r}"), 4);
        }
        add_snake("decoder.layers.3", 4);
        add_c1("decoder.layers.4", 2, 4, 7, false);

        let engine = Engine::cpu(strassen::SmArch::Sm89);
        let (l, r) = decode_stable_audio_open_latents(
            engine,
            store,
            &tiny_cfg,
            &vec![0.1_f32; 6 * 8],
            6,
            false,
            None,
        )
        .unwrap();
        assert_eq!(l.len(), 48);
        assert_eq!(r.len(), 48);
        assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
    }
}
