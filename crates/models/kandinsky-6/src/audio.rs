//! Kandinsky 6.0 44.1 kHz Audio Codec:
//! 1. [`MmaudioVae`] — 1D EDM2 Magnitude-Preserving Mel-VAE (`128` mel bins <-> `40`-ch latent,
//!    2× temporal downsampling, `MPConv1D` with exact load-time EDM2 weight normalization,
//!    `mp_silu`, `mp_sum(t=0.3)`, channel `normalize(dim=1, eps=1e-4)`, activation clamp `[-256, 256]`).
//! 2. [`MelConverter44k`] — Pure-Rust 44.1 kHz reflect-padded Hann STFT (`n_fft=2048, hop=512,
//!    win=2048`) -> 128-bin log-mel spectrogram for A2V lip-sync audio conditioning.
//! 3. [`MmaudioBigVganVocoder`] — 667-tensor strict-FP32 BigVGAN v2 44.1 kHz mono vocoder
//!    (`upsample_rates = [8, 4, 2, 2, 2, 2]`, product `512`, `kernels = [16, 8, 4, 4, 4, 4]`,
//!    `SnakeBeta` + 2× Kaiser-sinc `k=12` `AMPBlock1`, bias-free `conv_post` `24 -> 1`, clamp `[-1, 1]`),
//!    reusing Strassen's proven CUDA/CPU `Conv1d`, `ConvTranspose1d`, `snake_beta`, and
//!    `kaiser_sinc_resample1d` kernels with zero `unsafe` code!

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::{
    self, Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, PadMode1d, add_in_place,
    clamp_in_place, copy_into, kaiser_sinc_resample1d, scale_in_place, snake_beta,
};
use strassen::v1::tensor::{DType, DimVec, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::config::{
    KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_AUDIO_VAE_SCALING_BASE,
};
use crate::{Kandinsky6Error, Result};

/// Exact tensor count of `MMAudioVocoder` (`vocoder/diffusion_pytorch_model.safetensors`).
pub const MMAUDIO_VOCODER_TENSOR_COUNT: usize = 667;
/// Exact non-vocoder VAE tensor count inside `audio_vae/diffusion_pytorch_model.safetensors`
/// (`57` `vae.*` tensors + `2` `mel_converter.*` buffers = `59`; plus `667` duplicate `vocoder.*`
/// tensors in Diffusers snapshots = `726` total).
pub const MMAUDIO_VAE_CORE_TENSOR_COUNT: usize = 57;

// ============================================================================
// EDM2 Magnitude-Preserving Helpers (`edm2_utils.py`)
// ============================================================================

const MP_SILU_DIV: f32 = 0.596;
const MP_NORM_EPS: f32 = 1e-4;

/// EDM2 weight normalization applied to raw `MPConv1D.weight` `[C_out, C_in, K]` at load time
/// (`edm2_utils.py::MPConv1D.remove_weight_norm`):
/// `w_norm[o] = w[o] / (1e-4 * sqrt(fan_in) + ||w[o]||_2)`.
pub fn remove_mpconv1d_weight_norm_f32(raw: &[f32], out_channels: usize, fan_in: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; raw.len()];
    let sqrt_fan = (fan_in as f64).sqrt();
    let eps_term = (MP_NORM_EPS as f64) * sqrt_fan;
    for o in 0..out_channels {
        let base = o * fan_in;
        let row = &raw[base..base + fan_in];
        let norm_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        let inv = (1.0 / (eps_term + norm)) as f32;
        for i in 0..fan_in {
            out[base + i] = row[i] * inv;
        }
    }
    out
}

/// Magnitude-preserving SiLU: `silu(x) / 0.596`.
fn mp_silu(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let mut y = nn::silu(ctx, x)?;
    scale_in_place(ctx, &mut y, 1.0 / MP_SILU_DIV)?;
    Ok(y)
}

/// Magnitude-preserving weighted sum: `((1 - t) * a + t * b) / sqrt((1 - t)^2 + t^2)`.
fn mp_sum(ctx: &StepCtx, a: &Tensor, b: &Tensor, t: f32) -> strassen::Result<Tensor> {
    let denom = ((1.0 - t) * (1.0 - t) + t * t).sqrt();
    let wa = (1.0 - t) / denom;
    let wb = t / denom;
    let a_vals = ctx.to_host_f32(a)?;
    let b_vals = ctx.to_host_f32(b)?;
    let out: Vec<f32> = a_vals
        .iter()
        .zip(b_vals.iter())
        .map(|(&av, &bv)| wa * av + wb * bv)
        .collect();
    ctx.from_host_f32(&out, a.dim_vec())
}

/// EDM2 channel pixel-norm (`normalize(x, dim=1, eps=1e-4)`) on `[B, C, L]`:
/// `x / (eps + ||x||_2 / sqrt(C))`.
fn normalize_channel_1d(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; vals.len()];
    let inv_sqrt_c = 1.0 / (c as f64).sqrt();
    for bi in 0..b {
        let b_off = bi * c * l;
        for ti in 0..l {
            let mut sum_sq = 0.0f64;
            for ci in 0..c {
                let v = f64::from(vals[b_off + ci * l + ti]);
                sum_sq += v * v;
            }
            let denom = (MP_NORM_EPS as f64) + sum_sq.sqrt() * inv_sqrt_c;
            let inv = (1.0 / denom) as f32;
            for ci in 0..c {
                let idx = b_off + ci * l + ti;
                out[idx] = vals[idx] * inv;
            }
        }
    }
    ctx.from_host_f32(&out, [b, c, l])
}

/// Nearest-exact 2× 1D temporal upsampling on `[B, C, L]` -> `[B, C, 2*L]`.
fn upsample_nearest_2x_1d(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; b * c * l * 2];
    for bc in 0..(b * c) {
        let src = &vals[bc * l..(bc + 1) * l];
        let dst = &mut out[bc * l * 2..(bc + 1) * l * 2];
        for i in 0..l {
            dst[2 * i] = src[i];
            dst[2 * i + 1] = src[i];
        }
    }
    ctx.from_host_f32(&out, [b, c, l * 2])
}

/// 1D average pool (`kernel=2, stride=2`) on `[B, C, L]` -> `[B, C, L/2]`.
fn avg_pool1d_2x(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    let l_out = l / 2;
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; b * c * l_out];
    for bc in 0..(b * c) {
        let src = &vals[bc * l..(bc + 1) * l];
        let dst = &mut out[bc * l_out..(bc + 1) * l_out];
        for i in 0..l_out {
            dst[i] = 0.5 * (src[2 * i] + src[2 * i + 1]);
        }
    }
    ctx.from_host_f32(&out, [b, c, l_out])
}

// ============================================================================
// MMAudio 1D EDM2 Mel-VAE (`MMAudioVAE`)
// ============================================================================

/// Configuration for `MMAudioVAE` (`VAE(data_dim=128, embed_dim=40, hidden_dim=512)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmaudioVaeConfig {
    pub data_dim: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub ch_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub down_layers: Vec<usize>,
    pub clip_act: f32,
    pub sample_rate: u32,
    pub scaling_factor: f64,
    /// Prefix inside checkpoint (`"vae."` for Diffusers `audio_vae`, `""` for standalone VAE).
    pub key_prefix: String,
    /// Whether to apply `MPConv1D.remove_weight_norm()` at runtime (`true` for upstream checkpoints).
    pub apply_weight_norm_removal: bool,
}

impl Default for MmaudioVaeConfig {
    fn default() -> Self {
        Self::canonical(KANDINSKY6_AUDIO_VAE_SCALING_BASE)
    }
}

impl MmaudioVaeConfig {
    pub fn canonical(scaling_factor: f64) -> Self {
        Self {
            data_dim: 128,
            embed_dim: 40,
            hidden_dim: 512,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 2,
            down_layers: vec![0],
            clip_act: 256.0,
            sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            scaling_factor,
            key_prefix: "vae.".into(),
            apply_weight_norm_removal: true,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            data_dim: 16,
            embed_dim: 8,
            hidden_dim: 8,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 1,
            down_layers: vec![0],
            clip_act: 256.0,
            sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            scaling_factor: 0.417,
            key_prefix: "vae.".into(),
            apply_weight_norm_removal: true,
        }
    }

    pub fn from_component(component: &Component, fallback_scaling: f64) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let scaling = json
            .get("scaling_factor")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(fallback_scaling);
        let mut cfg = Self::canonical(scaling);
        if let Some(sr) = json.get("sample_rate").and_then(serde_json::Value::as_u64) {
            cfg.sample_rate = sr as u32;
        }
        if !component.tensors.iter().any(|t| t.key.starts_with("vae.")) {
            cfg.key_prefix.clear();
        }
        Ok(cfg)
    }
}

/// Bias-free 1D convolution storing EDM2 `MPConv1D.weight` (`[out_c, in_c, k]`) in F32.
///
/// The EDM2 weight-normalized `PinnedModule<Conv1d>` is materialized once on first execution and
/// cached in `OnceLock` so warm calls never re-read or re-upload weights.
#[derive(Debug, Clone)]
struct MpConv1d {
    weight: WeightTensor,
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    apply_wn: bool,
    cached_conv: Arc<OnceLock<PinnedModule<Conv1d>>>,
}

impl MpConv1d {
    fn load(
        w: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        apply_wn: bool,
    ) -> strassen::Result<Self> {
        let weight = w.tensor_dtype("weight", [out_channels, in_channels, kernel_size], DType::F32)?;
        Ok(Self {
            weight,
            in_channels,
            out_channels,
            kernel_size,
            apply_wn,
            cached_conv: Arc::new(OnceLock::new()),
        })
    }

    fn get_or_build_conv(&self, ctx: &StepCtx) -> strassen::Result<&PinnedModule<Conv1d>> {
        if let Some(cached) = self.cached_conv.get() {
            return Ok(cached);
        }
        let raw_w = ctx.to_host_f32(self.weight.as_tensor())?;
        let fan_in = self.in_channels * self.kernel_size;
        let w_eff = if self.apply_wn {
            remove_mpconv1d_weight_norm_f32(&raw_w, self.out_channels, fan_in)
        } else {
            raw_w
        };
        let mut bytes = Vec::with_capacity(w_eff.len() * 4);
        for &v in &w_eff {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut host_map: BTreeMap<String, (Vec<u8>, DimVec, DType)> = BTreeMap::new();
        host_map.insert(
            "mp.weight".to_owned(),
            (
                bytes,
                DimVec::from_slice(&[self.out_channels, self.in_channels, self.kernel_size])?,
                DType::F32,
            ),
        );
        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(ctx.engine()), host_map)?;
        let conv = loader.pinned_group("mp_conv1d", |g| {
            g.conv1d(
                "mp",
                Conv1dConfig::new(self.in_channels, self.out_channels, self.kernel_size)
                    .with_padding(self.kernel_size / 2)
                    .with_pad_mode(PadMode1d::Zero)
                    .with_bias(false)
                    .with_dtype(DType::F32),
            )
        })?;
        let _ = self.cached_conv.set(conv);
        self.cached_conv
            .get()
            .ok_or_else(|| strassen::Error::Kernel("MpConv1d cache init failed".into()))
    }

    fn forward_with_gain(&self, ctx: &StepCtx, x: &Tensor, gain: f32) -> strassen::Result<Tensor> {
        let conv = self.get_or_build_conv(ctx)?;
        let mut out = conv.with_pinned(ctx, |c| c.forward(ctx, x))?;
        // Bias-free linear convolution: scaling output by `gain` is bit-identical to scaling weights.
        if (gain - 1.0).abs() > 1e-7 {
            scale_in_place(ctx, &mut out, gain)?;
        }
        Ok(out)
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        self.forward_with_gain(ctx, x, 1.0)
    }
}

#[derive(Debug, Clone)]
struct ResnetBlock1D {
    conv1: MpConv1d,
    conv2: MpConv1d,
    nin_shortcut: Option<MpConv1d>,
}

impl ResnetBlock1D {
    fn load(w: &WeightLoader, in_dim: usize, out_dim: usize, apply_wn: bool) -> strassen::Result<Self> {
        let conv1 = MpConv1d::load(&w.pp("conv1"), in_dim, out_dim, 3, apply_wn)?;
        let conv2 = MpConv1d::load(&w.pp("conv2"), out_dim, out_dim, 3, apply_wn)?;
        let nin_shortcut = if in_dim != out_dim {
            Some(MpConv1d::load(&w.pp("nin_shortcut"), in_dim, out_dim, 1, apply_wn)?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            nin_shortcut,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let x_norm = normalize_channel_1d(ctx, x)?;
        let h = mp_silu(ctx, &x_norm)?;
        let h = self.conv1.forward(ctx, &h)?;
        let h = mp_silu(ctx, &h)?;
        let h = self.conv2.forward(ctx, &h)?;
        let skip = if let Some(sc) = &self.nin_shortcut {
            sc.forward(ctx, &x_norm)?
        } else {
            x_norm
        };
        mp_sum(ctx, &skip, &h, 0.3)
    }
}

/// Single-head `AttnBlock1D` with channel-normalized Q/K/V (`normalize(y, dim=2)`) + `mp_sum(t=0.3)`.
#[derive(Debug, Clone)]
struct AttnBlock1D {
    qkv: MpConv1d,
    proj_out: MpConv1d,
    channels: usize,
}

impl AttnBlock1D {
    fn load(w: &WeightLoader, channels: usize, apply_wn: bool) -> strassen::Result<Self> {
        Ok(Self {
            qkv: MpConv1d::load(&w.pp("qkv"), channels, channels * 3, 1, apply_wn)?,
            proj_out: MpConv1d::load(&w.pp("proj_out"), channels, channels, 1, apply_wn)?,
            channels,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let y = self.qkv.forward(ctx, x)?; // [B, 3*C, L]
        let y_f32 = ctx.to_host_f32(&y)?;

        // Reshape to [B, C, 3, L], normalize over dim=1 (C), then split Q, K, V as [B, L, 1, C]
        let inv_sqrt_c = 1.0 / (c as f64).sqrt();
        let mut q_buf = vec![0.0f32; b * l * c];
        let mut k_buf = vec![0.0f32; b * l * c];
        let mut v_buf = vec![0.0f32; b * l * c];

        for bi in 0..b {
            for slot in 0..3 {
                for ti in 0..l {
                    let mut sum_sq = 0.0f64;
                    for ci in 0..c {
                        let v = f64::from(y_f32[((bi * c + ci) * 3 + slot) * l + ti]);
                        sum_sq += v * v;
                    }
                    let inv = (1.0 / ((MP_NORM_EPS as f64) + sum_sq.sqrt() * inv_sqrt_c)) as f32;
                    let dst = match slot {
                        0 => &mut q_buf,
                        1 => &mut k_buf,
                        _ => &mut v_buf,
                    };
                    for ci in 0..c {
                        let v = y_f32[((bi * c + ci) * 3 + slot) * l + ti];
                        dst[(bi * l + ti) * c + ci] = v * inv;
                    }
                }
            }
        }

        // Direct FP32 single-head SDPA: `softmax(Q K^T / sqrt(C)) V`.
        // Audio latent length is tiny (`L ≈ 218`, `C = 2048` -> ~97M FLOPs), and direct FP32 avoids
        // CUDA Flash-SDPA's BF16 + `head_dim <= 512` limit cleanly on both CPU and GPU.
        let scale = 1.0_f64 / (self.channels as f64).sqrt();
        let mut out_bcl_buf = vec![0.0f32; b * c * l];
        let mut scores = vec![0.0f64; l];
        for bi in 0..b {
            let q_b = bi * l * c;
            for qi in 0..l {
                let q_row = &q_buf[q_b + qi * c..q_b + (qi + 1) * c];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..l {
                    let k_row = &k_buf[q_b + ki * c..q_b + (ki + 1) * c];
                    let mut dot = 0.0f64;
                    for ci in 0..c {
                        dot += f64::from(q_row[ci]) * f64::from(k_row[ci]);
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for ki in 0..l {
                    let p = (scores[ki] * inv_denom) as f32;
                    let v_row = &v_buf[q_b + ki * c..q_b + (ki + 1) * c];
                    for ci in 0..c {
                        out_bcl_buf[(bi * c + ci) * l + qi] += p * v_row[ci];
                    }
                }
            }
        }

        let out_bcl = ctx.from_host_f32(&out_bcl_buf, [b, c, l])?;
        let h = self.proj_out.forward(ctx, &out_bcl)?;
        mp_sum(ctx, x, &h, 0.3)
    }
}

#[derive(Debug, Clone)]
struct AudioDownLevel {
    blocks: Vec<ResnetBlock1D>,
    downsample: Option<(MpConv1d, MpConv1d)>,
}

#[derive(Debug, Clone)]
struct AudioUpLevel {
    blocks: Vec<ResnetBlock1D>,
    upsample: Option<MpConv1d>,
}

#[derive(Debug, Clone)]
struct AudioEncoder1D {
    conv_in: MpConv1d,
    down: Vec<AudioDownLevel>,
    mid_block_1: ResnetBlock1D,
    mid_attn_1: AttnBlock1D,
    mid_block_2: ResnetBlock1D,
    conv_out: MpConv1d,
    learnable_gain: WeightTensor,
    clip_act: f32,
}

impl AudioEncoder1D {
    fn load(w: &WeightLoader, cfg: &MmaudioVaeConfig) -> strassen::Result<Self> {
        let wn = cfg.apply_weight_norm_removal;
        let conv_in = MpConv1d::load(&w.pp("conv_in"), cfg.data_dim, cfg.hidden_dim, 3, wn)?;
        let mut down = Vec::with_capacity(cfg.ch_mult.len());
        let mut block_in = cfg.hidden_dim;
        for (i_level, &mult) in cfg.ch_mult.iter().enumerate() {
            let block_out = cfg.hidden_dim * mult;
            let lvl_w = w.pp("down").pp(i_level.to_string());
            let mut blocks = Vec::with_capacity(cfg.num_res_blocks);
            for i_block in 0..cfg.num_res_blocks {
                blocks.push(ResnetBlock1D::load(
                    &lvl_w.pp("block").pp(i_block.to_string()),
                    block_in,
                    block_out,
                    wn,
                )?);
                block_in = block_out;
            }
            let downsample = if cfg.down_layers.contains(&i_level) {
                let ds_w = lvl_w.pp("downsample");
                Some((
                    MpConv1d::load(&ds_w.pp("conv1"), block_in, block_in, 1, wn)?,
                    MpConv1d::load(&ds_w.pp("conv2"), block_in, block_in, 1, wn)?,
                ))
            } else {
                None
            };
            down.push(AudioDownLevel { blocks, downsample });
        }
        let mid_w = w.pp("mid");
        let mid_block_1 = ResnetBlock1D::load(&mid_w.pp("block_1"), block_in, block_in, wn)?;
        let mid_attn_1 = AttnBlock1D::load(&mid_w.pp("attn_1"), block_in, wn)?;
        let mid_block_2 = ResnetBlock1D::load(&mid_w.pp("block_2"), block_in, block_in, wn)?;
        let conv_out = MpConv1d::load(&w.pp("conv_out"), block_in, 2 * cfg.embed_dim, 3, wn)?;
        let learnable_gain = w.tensor_dtype("learnable_gain", [1], DType::F32)?;
        Ok(Self {
            conv_in,
            down,
            mid_block_1,
            mid_attn_1,
            mid_block_2,
            conv_out,
            learnable_gain,
            clip_act: cfg.clip_act,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let mut h = self.conv_in.forward(ctx, x)?;
        for lvl in &self.down {
            for blk in &lvl.blocks {
                h = blk.forward(ctx, &h)?;
                clamp_in_place(ctx, &mut h, -self.clip_act, self.clip_act)?;
            }
            if let Some((c1, c2)) = &lvl.downsample {
                h = c1.forward(ctx, &h)?;
                h = avg_pool1d_2x(ctx, &h)?;
                h = c2.forward(ctx, &h)?;
            }
        }
        h = self.mid_block_1.forward(ctx, &h)?;
        h = self.mid_attn_1.forward(ctx, &h)?;
        h = self.mid_block_2.forward(ctx, &h)?;
        clamp_in_place(ctx, &mut h, -self.clip_act, self.clip_act)?;
        h = mp_silu(ctx, &h)?;
        let gain_val = ctx.to_host_f32(self.learnable_gain.as_tensor())?.first().copied().unwrap_or(0.0);
        self.conv_out.forward_with_gain(ctx, &h, gain_val + 1.0)
    }
}

#[derive(Debug, Clone)]
struct AudioDecoder1D {
    conv_in: MpConv1d,
    mid_block_1: ResnetBlock1D,
    mid_attn_1: AttnBlock1D,
    mid_block_2: ResnetBlock1D,
    /// Stored in `i_level = 0..num_layers` order; executed in reverse (`num_layers-1 ..= 0`)!
    up: Vec<AudioUpLevel>,
    conv_out: MpConv1d,
    learnable_gain: WeightTensor,
    clip_act: f32,
}

impl AudioDecoder1D {
    fn load(w: &WeightLoader, cfg: &MmaudioVaeConfig) -> strassen::Result<Self> {
        let wn = cfg.apply_weight_norm_removal;
        let num_layers = cfg.ch_mult.len();
        let up_layers: Vec<usize> = cfg.down_layers.iter().map(|&i| i + 1).collect();
        let mut block_in = cfg.hidden_dim * cfg.ch_mult[num_layers - 1];

        let conv_in = MpConv1d::load(&w.pp("conv_in"), cfg.embed_dim, block_in, 3, wn)?;
        let mid_w = w.pp("mid");
        let mid_block_1 = ResnetBlock1D::load(&mid_w.pp("block_1"), block_in, block_in, wn)?;
        let mid_attn_1 = AttnBlock1D::load(&mid_w.pp("attn_1"), block_in, wn)?;
        let mid_block_2 = ResnetBlock1D::load(&mid_w.pp("block_2"), block_in, block_in, wn)?;

        let mut up_rev = Vec::with_capacity(num_layers);
        for i_level in (0..num_layers).rev() {
            let block_out = cfg.hidden_dim * cfg.ch_mult[i_level];
            let lvl_w = w.pp("up").pp(i_level.to_string());
            let mut blocks = Vec::with_capacity(cfg.num_res_blocks + 1);
            for i_block in 0..=cfg.num_res_blocks {
                blocks.push(ResnetBlock1D::load(
                    &lvl_w.pp("block").pp(i_block.to_string()),
                    block_in,
                    block_out,
                    wn,
                )?);
                block_in = block_out;
            }
            let upsample = if up_layers.contains(&i_level) {
                Some(MpConv1d::load(&lvl_w.pp("upsample").pp("conv"), block_in, block_in, 3, wn)?)
            } else {
                None
            };
            up_rev.push(AudioUpLevel { blocks, upsample });
        }
        up_rev.reverse();

        let conv_out = MpConv1d::load(&w.pp("conv_out"), block_in, cfg.data_dim, 3, wn)?;
        let learnable_gain = w.tensor_dtype("learnable_gain", [1], DType::F32)?;
        Ok(Self {
            conv_in,
            mid_block_1,
            mid_attn_1,
            mid_block_2,
            up: up_rev,
            conv_out,
            learnable_gain,
            clip_act: cfg.clip_act,
        })
    }

    fn forward(&self, ctx: &StepCtx, z: &Tensor) -> strassen::Result<Tensor> {
        let mut h = self.conv_in.forward(ctx, z)?;
        h = self.mid_block_1.forward(ctx, &h)?;
        h = self.mid_attn_1.forward(ctx, &h)?;
        h = self.mid_block_2.forward(ctx, &h)?;
        clamp_in_place(ctx, &mut h, -self.clip_act, self.clip_act)?;
        for lvl in self.up.iter().rev() {
            for blk in &lvl.blocks {
                h = blk.forward(ctx, &h)?;
                clamp_in_place(ctx, &mut h, -self.clip_act, self.clip_act)?;
            }
            if let Some(up_conv) = &lvl.upsample {
                h = upsample_nearest_2x_1d(ctx, &h)?;
                h = up_conv.forward(ctx, &h)?;
            }
        }
        h = mp_silu(ctx, &h)?;
        let gain_val = ctx.to_host_f32(self.learnable_gain.as_tensor())?.first().copied().unwrap_or(0.0);
        self.conv_out.forward_with_gain(ctx, &h, gain_val + 1.0)
    }
}

#[derive(Debug, Clone)]
struct MmaudioVaeInner {
    data_mean: WeightTensor,
    data_std: WeightTensor,
    encoder: AudioEncoder1D,
    decoder: AudioDecoder1D,
}

/// Complete `MMAudioVAE` 1D EDM2 Mel-VAE.
pub struct MmaudioVae {
    config: MmaudioVaeConfig,
    inner: PinnedModule<MmaudioVaeInner>,
    manifest: WeightManifest,
}

impl MmaudioVae {
    pub fn load(config: &MmaudioVaeConfig, w: WeightLoader) -> Result<Self> {
        let prefix = config.key_prefix.trim_end_matches('.');
        let inner = w.pinned_group("mmaudio_vae", |g| {
            let base = if prefix.is_empty() {
                g.clone()
            } else {
                g.pp(prefix)
            };
            let data_mean = base.tensor_dtype("data_mean", [1, config.data_dim, 1], DType::F32)?;
            let data_std = base.tensor_dtype("data_std", [1, config.data_dim, 1], DType::F32)?;
            let encoder = AudioEncoder1D::load(&base.pp("encoder"), config)?;
            let decoder = AudioDecoder1D::load(&base.pp("decoder"), config)?;
            Ok(MmaudioVaeInner {
                data_mean,
                data_std,
                encoder,
                decoder,
            })
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            inner,
            manifest,
        })
    }

    pub fn config(&self) -> &MmaudioVaeConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Encode log-mel spectrogram `[B, 128, T_mel]` -> scaled audio latent `[B, A, 40]`
    /// (`dist.mean * scaling_factor`, transposed to DiT sequence layout `[B, A, 40]`).
    pub fn encode_mel(&self, ctx: &StepCtx, mel_bcl: &Tensor) -> Result<Tensor> {
        let mel_f32 = nn::to_dtype(ctx, mel_bcl, DType::F32)?;
        self.inner
            .with_pinned(ctx, |m| {
                let (b, c, l) = (mel_f32.dim(0)?, mel_f32.dim(1)?, mel_f32.dim(2)?);
                let vals = ctx.to_host_f32(&mel_f32)?;
                let mean = ctx.to_host_f32(m.data_mean.as_tensor())?;
                let std = ctx.to_host_f32(m.data_std.as_tensor())?;
                let mut norm_mel = vec![0.0f32; vals.len()];
                for bi in 0..b {
                    for ci in 0..c {
                        let mu = mean[ci];
                        let inv_s = 1.0 / std[ci].max(1e-6);
                        let base = (bi * c + ci) * l;
                        for ti in 0..l {
                            norm_mel[base + ti] = (vals[base + ti] - mu) * inv_s;
                        }
                    }
                }
                let x = ctx.from_host_f32(&norm_mel, [b, c, l])?;
                let moments = m.encoder.forward(ctx, &x)?; // [B, 2*embed_dim, A]
                let mut lat_mean = moments
                    .narrow(1, 0, self.config.embed_dim)?
                    .contiguous(ctx)?;
                scale_in_place(ctx, &mut lat_mean, self.config.scaling_factor as f32)?;
                // Transpose [B, 40, A] -> [B, A, 40] for DiT.
                lat_mean.permute(&[0, 2, 1])?.contiguous(ctx)
            })
            .map_err(Kandinsky6Error::from)
    }

    /// Decode scaled audio latents `[B, A, 40]` -> unnormalized log-mel spectrogram `[B, 128, 2*A]`.
    pub fn decode_to_mel(&self, ctx: &StepCtx, latents_bac: &Tensor) -> Result<Tensor> {
        let z_f32 = nn::to_dtype(ctx, latents_bac, DType::F32)?;
        let mut z_bcl = z_f32.permute(&[0, 2, 1])?.contiguous(ctx)?;
        scale_in_place(ctx, &mut z_bcl, (1.0 / self.config.scaling_factor) as f32)?;
        self.inner
            .with_pinned(ctx, |m| {
                let dec = m.decoder.forward(ctx, &z_bcl)?; // [B, 128, 2*A]
                let (b, c, l) = (dec.dim(0)?, dec.dim(1)?, dec.dim(2)?);
                let vals = ctx.to_host_f32(&dec)?;
                let mean = ctx.to_host_f32(m.data_mean.as_tensor())?;
                let std = ctx.to_host_f32(m.data_std.as_tensor())?;
                let mut out = vec![0.0f32; vals.len()];
                for bi in 0..b {
                    for ci in 0..c {
                        let mu = mean[ci];
                        let s = std[ci];
                        let base = (bi * c + ci) * l;
                        for ti in 0..l {
                            out[base + ti] = vals[base + ti] * s + mu;
                        }
                    }
                }
                ctx.from_host_f32(&out, [b, c, l])
            })
            .map_err(Kandinsky6Error::from)
    }
}

// ============================================================================
// Pure-Rust 44.1 kHz Mel Converter (A2V Lip-Sync Audio Conditioning)
// ============================================================================

/// Pure-Rust 44.1 kHz reflect-padded Hann STFT -> 128-bin log-mel converter matching
/// `kandinsky/core/components/mmaudio/ext/mel_converter.py`.
#[derive(Debug, Clone)]
pub struct MelConverter44k {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_size: usize,
    pub num_mels: usize,
    hann_window: Vec<f32>,
    mel_basis: Vec<f32>, // [num_mels, n_fft/2 + 1]
}

impl MelConverter44k {
    /// Construct from analytical Slaney mel filterbank + periodic Hann window.
    pub fn analytical_44k() -> Self {
        let n_fft = 2048;
        let hop_size = 512;
        let num_mels = 128;
        let sample_rate = KANDINSKY6_AUDIO_SAMPLE_RATE;
        let hann_window: Vec<f32> = (0..n_fft)
            .map(|n| (0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos())) as f32)
            .collect();
        let mel_basis = slaney_mel_filterbank(sample_rate as f64, n_fft, num_mels, 0.0, (sample_rate as f64) / 2.0);
        Self {
            sample_rate,
            n_fft,
            hop_size,
            num_mels,
            hann_window,
            mel_basis,
        }
    }

    /// Construct from precomputed checkpoint buffers (`mel_converter.hann_window`, `mel_converter.mel_basis`).
    pub fn from_buffers(hann_window: Vec<f32>, mel_basis: Vec<f32>, n_fft: usize, hop_size: usize, num_mels: usize) -> Result<Self> {
        let n_freqs = n_fft / 2 + 1;
        if hann_window.len() != n_fft || mel_basis.len() != num_mels * n_freqs {
            return Err(Kandinsky6Error::Audio(format!(
                "invalid MelConverter buffers: hann={} (want {n_fft}), mel={} (want {})",
                hann_window.len(),
                mel_basis.len(),
                num_mels * n_freqs
            )));
        }
        Ok(Self {
            sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            n_fft,
            hop_size,
            num_mels,
            hann_window,
            mel_basis,
        })
    }

    /// Convert mono 44.1 kHz waveform (`[-1, 1]`) into `[1, num_mels, T_frames]` log-mel F32 values.
    pub fn waveform_to_log_mel(&self, waveform: &[f32]) -> Result<(Vec<f32>, usize)> {
        if waveform.is_empty() {
            return Err(Kandinsky6Error::Audio("waveform cannot be empty".into()));
        }
        let pad = (self.n_fft - self.hop_size) / 2;
        let clamped: Vec<f32> = waveform.iter().map(|&v| v.clamp(-1.0, 1.0)).collect();
        let padded = reflect_pad_1d(&clamped, pad);
        if padded.len() < self.n_fft {
            return Err(Kandinsky6Error::Audio(format!(
                "padded waveform length ({}) < n_fft ({})",
                padded.len(),
                self.n_fft
            )));
        }
        let n_frames = (padded.len() - self.n_fft) / self.hop_size + 1;
        let n_freqs = self.n_fft / 2 + 1;
        let mut mag = vec![0.0f32; n_frames * n_freqs];

        // Radix-2 FFT over each windowed frame (n_fft = 2048 is a power of 2).
        let mut re = vec![0.0f64; self.n_fft];
        let mut im = vec![0.0f64; self.n_fft];
        for frame in 0..n_frames {
            let start = frame * self.hop_size;
            for i in 0..self.n_fft {
                re[i] = f64::from(padded[start + i] * self.hann_window[i]);
                im[i] = 0.0;
            }
            fft_radix2_in_place(&mut re, &mut im);
            let out_row = &mut mag[frame * n_freqs..(frame + 1) * n_freqs];
            for k in 0..n_freqs {
                out_row[k] = (re[k] * re[k] + im[k] * im[k] + 1e-9).sqrt() as f32;
            }
        }

        // Project onto mel_basis [num_mels, n_freqs] -> [num_mels, n_frames] + ln(max(x, 1e-5)).
        let mut mel = vec![0.0f32; self.num_mels * n_frames];
        for m in 0..self.num_mels {
            let basis = &self.mel_basis[m * n_freqs..(m + 1) * n_freqs];
            let dst = &mut mel[m * n_frames..(m + 1) * n_frames];
            for frame in 0..n_frames {
                let spec = &mag[frame * n_freqs..(frame + 1) * n_freqs];
                let mut acc = 0.0f64;
                for k in 0..n_freqs {
                    acc += f64::from(basis[k]) * f64::from(spec[k]);
                }
                dst[frame] = (acc.max(1e-5)).ln() as f32;
            }
        }
        Ok((mel, n_frames))
    }
}

fn reflect_pad_1d(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    let reflect_idx = |mut idx: isize| -> usize {
        if n <= 1 {
            return 0;
        }
        let period = (n - 1) as isize;
        while idx < 0 || idx >= n as isize {
            if idx < 0 {
                idx = -idx;
            } else {
                idx = 2 * period - idx;
            }
        }
        idx as usize
    };
    for i in 0..pad {
        out.push(x[reflect_idx(-((pad - i) as isize))]);
    }
    out.extend_from_slice(x);
    for i in 1..=pad {
        out.push(x[reflect_idx((n as isize - 1) + (i as isize))]);
    }
    out
}

fn fft_radix2_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = -2.0 * PI / (len as f64);
        let (w_re_step, w_im_step) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let (mut w_re, mut w_im) = (1.0, 0.0);
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * w_re_step - w_im * w_im_step;
                w_im = w_re * w_im_step + w_im * w_re_step;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        hz / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * f_sp
    }
}

fn slaney_mel_filterbank(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let mel_min = hz_to_mel_slaney(fmin);
    let mel_max = hz_to_mel_slaney(fmax);
    let mel_pts: Vec<f64> = (0..=n_mels + 1)
        .map(|i| mel_to_hz_slaney(mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (k as f64) * (sr / 2.0) / ((n_freqs - 1) as f64))
        .collect();

    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_l = mel_pts[m];
        let f_c = mel_pts[m + 1];
        let f_r = mel_pts[m + 2];
        let enorm = 2.0 / (f_r - f_l).max(1e-12);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_l) / (f_c - f_l).max(1e-12);
            let upper = (f_r - f) / (f_r - f_c).max(1e-12);
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_freqs + k] = w as f32;
        }
    }
    weights
}

// ============================================================================
// BigVGAN v2 44.1 kHz Mono Vocoder (`MMAudioVocoder`, 667 strict-FP32 tensors)
// ============================================================================

/// Configuration for `MMAudioVocoder` (BigVGAN v2 44.1 kHz mono).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmaudioVocoderConfig {
    pub num_mels: usize,
    pub upsample_initial_channel: usize,
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub antialias_ratio: usize,
    pub antialias_kernel_size: usize,
    pub snake_logscale: bool,
    pub use_bias_at_final: bool,
    pub use_tanh_at_final: bool,
    pub sample_rate: u32,
}

impl Default for MmaudioVocoderConfig {
    fn default() -> Self {
        Self::canonical_44k()
    }
}

impl MmaudioVocoderConfig {
    /// Canonical Kandinsky 6.0 `MMAudioVocoder` (667 strict-FP32 tensors, 512× upsample, 44.1 kHz mono).
    pub fn canonical_44k() -> Self {
        Self {
            num_mels: 128,
            upsample_initial_channel: 1536,
            upsample_rates: vec![8, 4, 2, 2, 2, 2],
            upsample_kernel_sizes: vec![16, 8, 4, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            antialias_ratio: 2,
            antialias_kernel_size: 12,
            snake_logscale: true,
            use_bias_at_final: false,
            use_tanh_at_final: false,
            sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
        }
    }

    /// Tiny synthetic BigVGAN v2 config for fast CPU unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            num_mels: 16,
            upsample_initial_channel: 16,
            upsample_rates: vec![2, 2],
            upsample_kernel_sizes: vec![4, 4],
            resblock_kernel_sizes: vec![3],
            resblock_dilation_sizes: vec![vec![1, 3]],
            antialias_ratio: 2,
            antialias_kernel_size: 12,
            snake_logscale: true,
            use_bias_at_final: false,
            use_tanh_at_final: false,
            sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical_44k();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("num_mels") {
            cfg.num_mels = v;
        }
        if let Some(v) = get_usize("upsample_initial_channel") {
            cfg.upsample_initial_channel = v;
        }
        if let Some(arr) = json.get("upsample_rates").and_then(serde_json::Value::as_array) {
            let v: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect();
            if !v.is_empty() {
                cfg.upsample_rates = v;
            }
        }
        if let Some(arr) = json.get("upsample_kernel_sizes").and_then(serde_json::Value::as_array) {
            let v: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect();
            if !v.is_empty() {
                cfg.upsample_kernel_sizes = v;
            }
        }
        if let Some(arr) = json.get("resblock_kernel_sizes").and_then(serde_json::Value::as_array) {
            let v: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect();
            if !v.is_empty() {
                cfg.resblock_kernel_sizes = v;
            }
        }
        if let Some(v) = json.get("use_bias_at_final").and_then(serde_json::Value::as_bool) {
            cfg.use_bias_at_final = v;
        }
        if let Some(v) = json.get("use_tanh_at_final").and_then(serde_json::Value::as_bool) {
            cfg.use_tanh_at_final = v;
        }
        Ok(cfg)
    }

    pub fn total_upsample_factor(&self) -> usize {
        self.upsample_rates.iter().product()
    }
}

/// Anti-aliased SnakeBeta activation (`upsample.filter`, `act.{alpha,beta}`, `downsample.lowpass.filter`).
#[derive(Debug, Clone)]
struct BigVganAct {
    ratio: usize,
    logscale: bool,
    alpha: WeightTensor,
    beta: WeightTensor,
    up_filter: WeightTensor,
    down_filter: WeightTensor,
}

impl BigVganAct {
    fn load(
        w: &WeightLoader,
        channels: usize,
        ratio: usize,
        kernel_size: usize,
        logscale: bool,
    ) -> strassen::Result<Self> {
        let up_filter = w.tensor_dtype("upsample.filter", [1, 1, kernel_size], DType::F32)?;
        let alpha = w.tensor_dtype("act.alpha", [channels], DType::F32)?;
        let beta = w.tensor_dtype("act.beta", [channels], DType::F32)?;
        let down_filter =
            w.tensor_dtype("downsample.lowpass.filter", [1, 1, kernel_size], DType::F32)?;
        Ok(Self {
            ratio,
            logscale,
            alpha,
            beta,
            up_filter,
            down_filter,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        ctx.scoped_out([b, c, l], DType::F32, |s, out| {
            let up = kaiser_sinc_resample1d(s, x, self.up_filter.as_tensor(), self.ratio, true)?;
            let act = snake_beta(s, &up, self.alpha.as_tensor(), self.beta.as_tensor(), self.logscale)?;
            let down = kaiser_sinc_resample1d(s, &act, self.down_filter.as_tensor(), self.ratio, false)?;
            copy_into(s, &down, out)
        })
    }
}

/// BigVGAN v2 `AMPBlock1` matching exact `resblocks.{j}` checkpoint keys (`activations.{0..5}`,
/// `convs1.{0..2}`, `convs2.{0..2}`).
#[derive(Debug, Clone)]
struct AmpBlock1 {
    activations: Vec<BigVganAct>,
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
}

impl AmpBlock1 {
    fn load(
        w: &WeightLoader,
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
        ratio: usize,
        aa_kernel: usize,
        logscale: bool,
    ) -> strassen::Result<Self> {
        let n = dilations.len();
        let mut convs1 = Vec::with_capacity(n);
        let mut convs2 = Vec::with_capacity(n);
        let mut activations = Vec::with_capacity(2 * n);

        let c1_w = w.pp("convs1");
        let c2_w = w.pp("convs2");
        let act_w = w.pp("activations");

        for (i, &d) in dilations.iter().enumerate() {
            let pad1 = (kernel_size * d - d) / 2;
            convs1.push(c1_w.conv1d(
                &i.to_string(),
                Conv1dConfig::new(channels, channels, kernel_size)
                    .with_dilation(d)
                    .with_padding(pad1)
                    .with_pad_mode(PadMode1d::Zero)
                    .with_bias(true)
                    .with_dtype(DType::F32),
            )?);
            let pad2 = (kernel_size - 1) / 2;
            convs2.push(c2_w.conv1d(
                &i.to_string(),
                Conv1dConfig::new(channels, channels, kernel_size)
                    .with_dilation(1)
                    .with_padding(pad2)
                    .with_pad_mode(PadMode1d::Zero)
                    .with_bias(true)
                    .with_dtype(DType::F32),
            )?);
        }
        for i in 0..(2 * n) {
            activations.push(BigVganAct::load(
                &act_w.pp(i.to_string()),
                channels,
                ratio,
                aa_kernel,
                logscale,
            )?);
        }

        Ok(Self {
            activations,
            convs1,
            convs2,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let shape = x.dim_vec();
        ctx.scoped_out(shape, DType::F32, |sc, final_out| {
            let mut h = sc.alloc(shape, DType::F32)?;
            copy_into(sc, x, &mut h)?;
            for i in 0..self.convs1.len() {
                sc.scope(|s| {
                    let xt = self.activations[2 * i].forward(s, &h)?;
                    let xt = self.convs1[i].forward(s, &xt)?;
                    let xt = self.activations[2 * i + 1].forward(s, &xt)?;
                    let xt = self.convs2[i].forward(s, &xt)?;
                    add_in_place(s, &mut h, &xt)
                })?;
            }
            copy_into(sc, &h, final_out)
        })
    }
}

#[derive(Debug, Clone)]
struct BigVganInner {
    conv_pre: Conv1d,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<AmpBlock1>,
    activation_post: BigVganAct,
    conv_post: Conv1d,
    num_kernels: usize,
    use_tanh_at_final: bool,
}

/// Strict-FP32 BigVGAN v2 44.1 kHz mono vocoder (`MMAudioVocoder`, 667 tensors).
pub struct MmaudioBigVganVocoder {
    config: MmaudioVocoderConfig,
    inner: PinnedModule<BigVganInner>,
    manifest: WeightManifest,
}

impl MmaudioBigVganVocoder {
    pub fn load(config: &MmaudioVocoderConfig, w: WeightLoader) -> Result<Self> {
        let inner = w.pinned_group("mmaudio_bigvgan_vocoder", |g| {
            let conv_pre = g.conv1d(
                "conv_pre",
                Conv1dConfig::new(config.num_mels, config.upsample_initial_channel, 7)
                    .with_padding(3)
                    .with_bias(true)
                    .with_dtype(DType::F32),
            )?;

            let ups_w = g.pp("ups");
            let rb_w = g.pp("resblocks");
            let mut ups = Vec::with_capacity(config.upsample_rates.len());
            let mut resblocks = Vec::with_capacity(
                config.upsample_rates.len() * config.resblock_kernel_sizes.len(),
            );
            let mut ch = config.upsample_initial_channel;
            for (stage_i, (&u, &k)) in config
                .upsample_rates
                .iter()
                .zip(config.upsample_kernel_sizes.iter())
                .enumerate()
            {
                let next_ch = ch / 2;
                ups.push(ups_w.pp(stage_i.to_string()).conv_transpose1d(
                    "0",
                    ConvTranspose1dConfig::new(ch, next_ch, k)
                        .with_stride(u)
                        .with_padding((k - u) / 2)
                        .with_bias(true)
                        .with_dtype(DType::F32),
                )?);
                for (j, (&rk, dils)) in config
                    .resblock_kernel_sizes
                    .iter()
                    .zip(config.resblock_dilation_sizes.iter())
                    .enumerate()
                {
                    let global_idx = stage_i * config.resblock_kernel_sizes.len() + j;
                    resblocks.push(AmpBlock1::load(
                        &rb_w.pp(global_idx.to_string()),
                        next_ch,
                        rk,
                        dils,
                        config.antialias_ratio,
                        config.antialias_kernel_size,
                        config.snake_logscale,
                    )?);
                }
                ch = next_ch;
            }

            let activation_post = BigVganAct::load(
                &g.pp("activation_post"),
                ch,
                config.antialias_ratio,
                config.antialias_kernel_size,
                config.snake_logscale,
            )?;
            let conv_post = g.conv1d(
                "conv_post",
                Conv1dConfig::new(ch, 1, 7)
                    .with_padding(3)
                    .with_bias(config.use_bias_at_final)
                    .with_dtype(DType::F32),
            )?;

            Ok(BigVganInner {
                conv_pre,
                ups,
                resblocks,
                activation_post,
                conv_post,
                num_kernels: config.resblock_kernel_sizes.len(),
                use_tanh_at_final: config.use_tanh_at_final,
            })
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            inner,
            manifest,
        })
    }

    pub fn config(&self) -> &MmaudioVocoderConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Synthesize mono 44.1 kHz waveform `[B, 1, T_mel * prod(upsample_rates)]` in `[-1.0, 1.0]`
    /// from log-mel spectrogram `[B, 128, T_mel]` (strict FP32).
    pub fn forward(&self, ctx: &StepCtx, mel_bcl: &Tensor) -> Result<Tensor> {
        let mel_f32 = nn::to_dtype(ctx, mel_bcl, DType::F32)?;
        self.inner
            .with_pinned(ctx, |m| {
                let mut x = m.conv_pre.forward(ctx, &mel_f32)?;
                let inv_k = 1.0 / (m.num_kernels as f32);
                for (i, up) in m.ups.iter().enumerate() {
                    x = up.forward(ctx, &x)?;
                    let mut acc: Option<Tensor> = None;
                    for j in 0..m.num_kernels {
                        let rb_out = m.resblocks[i * m.num_kernels + j].forward(ctx, &x)?;
                        match &mut acc {
                            None => acc = Some(rb_out),
                            Some(sum) => add_in_place(ctx, sum, &rb_out)?,
                        }
                    }
                    let mut summed = acc.expect("num_kernels >= 1");
                    scale_in_place(ctx, &mut summed, inv_k)?;
                    x = summed;
                }
                x = m.activation_post.forward(ctx, &x)?;
                x = m.conv_post.forward(ctx, &x)?;
                if m.use_tanh_at_final {
                    let vals = ctx.to_host_f32(&x)?;
                    let t: Vec<f32> = vals.into_iter().map(f32::tanh).collect();
                    x = ctx.from_host_f32(&t, x.dim_vec())?;
                } else {
                    clamp_in_place(ctx, &mut x, -1.0, 1.0)?;
                }
                Ok(x)
            })
            .map_err(Kandinsky6Error::from)
    }
}
