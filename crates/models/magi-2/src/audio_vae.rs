//! Native Rust `EAR_VAE` 44.1 kHz stereo audio VAE for MAGI-2 (`64` latent channels,
//! `44100 / 1024 = 43.06640625` latents/sec, Oobleck 1D Conv + `SnakeBeta` + 2-layer RoPE
//! `ContinuousTransformer`, 128-latent chunked decode with `halo = 16`).
//!
//! Reuses Strassen's existing `ops.snake_beta`, `ops.conv1d`, `ops.conv_transpose1d`, `ops.rope`,
//! and `ops.attention` primitives — zero Python!
//!
//! Verified verbatim against:
//! - `SandAI-org/MAGI-2/inference/model/ear_vae.py`
//! - `mesmerlord/ComfyUI-MAGI2Wrapper/backend/ear_vae.py`

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

use crate::config::{Magi2Error, Result};
use crate::sampler::{EAR_VAE_HOP_SAMPLES, EAR_VAE_SAMPLE_RATE};

/// Default chunk size (128 audio latent frames) and halo (16 latent frames on each side)
/// verbatim from `comfy/ear_vae.py::AudioDecoder::forward` & `AudioEncoder::forward`.
pub const EAR_VAE_DEFAULT_CHUNK_LATENTS: usize = 128;
pub const EAR_VAE_DEFAULT_HALO_LATENTS: usize = 16;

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
            let a = b.attention(q, &[(k, v)], &Attn::new(heads, heads, dh))?;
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
}
