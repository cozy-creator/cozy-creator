//! Shared strict-FP32 BigVGAN v1/v2 audio vocoder building blocks (`#![forbid(unsafe_code)]`).
//!
//! Shared across `minimax-h3`, `ltx-2.5`, and `kandinsky-6`: [`fold_weight_norm_dim0`],
//! [`kaiser_sinc_filter1d`], [`SnakeBetaActivation`], [`Activation1dSnakeBeta`], [`AmpBlock1`],
//! [`BigVganConfig`], and [`BigVganVocoder`].

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, PadMode1d, UnaryOp,
    add_in_place, broadcast_channel_add_in_place, clamp_in_place, contiguous, copy_into,
    kaiser_sinc_resample1d, scale_in_place, snake_beta, unary,
};
use strassen::{DType, Layout};
use strassen::tensor::Tensor;
use strassen::manifest::WeightManifest;
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};

use crate::{Error, Result};

/// Fold PyTorch `torch.nn.utils.weight_norm(..., dim=0)` at load time:
/// `w[i, ...] = (weight_g[i] / ||weight_v[i, ...]||_2) * weight_v[i, ...]`.
pub fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
    inner_stride: usize,
) -> Result<Vec<f32>> {
    let expected_v = dim0
        .checked_mul(inner_stride)
        .ok_or_else(|| Error::Config("fold_weight_norm_dim0: size overflow".into()))?;
    if weight_g.len() != dim0 || weight_v.len() != expected_v {
        return Err(Error::Config(format!(
            "fold_weight_norm_dim0: len mismatch g={} (exp {dim0}), v={} (exp {expected_v})",
            weight_g.len(),
            weight_v.len()
        )));
    }
    let mut folded = vec![0.0f32; expected_v];
    for i in 0..dim0 {
        let row = &weight_v[i * inner_stride..(i + 1) * inner_stride];
        let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let scale = if norm > 0.0 { f64::from(weight_g[i]) / norm } else { 0.0 };
        for (o, &v) in folded[i * inner_stride..(i + 1) * inner_stride].iter_mut().zip(row) {
            *o = (f64::from(v) * scale) as f32;
        }
    }
    Ok(folded)
}

/// Kaiser-windowed sinc low-pass filter (`[kernel_size]`) matching `alias-free-torch`.
pub fn kaiser_sinc_filter1d(cutoff: f64, half_width: f64, kernel_size: usize) -> Vec<f32> {
    fn bessel_i0(x: f64) -> f64 {
        let q = (0.5 * x) * (0.5 * x);
        let (mut sum, mut term) = (1.0f64, 1.0f64);
        for k in 1..=50 {
            term *= q / ((k * k) as f64);
            sum += term;
            if term <= 1e-16 * sum { break; }
        }
        sum
    }
    if kernel_size == 0 { return Vec::new(); }
    let half = (kernel_size / 2) as f64;
    let atten = 2.285 * (half - 1.0) * std::f64::consts::PI * (4.0 * half_width) + 7.95;
    let beta = if atten > 50.0 {
        0.1102 * (atten - 8.7)
    } else if atten >= 21.0 {
        0.5842 * (atten - 21.0).powf(0.4) + 0.07886 * (atten - 21.0)
    } else {
        0.0
    };
    let denom = bessel_i0(beta);
    let mut sum = 0.0f64;
    let raw: Vec<f64> = (0..kernel_size).map(|n| {
        let w = if kernel_size == 1 { 1.0 } else {
            let r = 2.0 * (n as f64) / ((kernel_size - 1) as f64) - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom
        };
        let t = (n as f64) - half + if kernel_size.is_multiple_of(2) { 0.5 } else { 0.0 };
        let x = 2.0 * cutoff * t;
        let sinc = if x.abs() < 1e-12 { 1.0 } else { let p = std::f64::consts::PI * x; p.sin() / p };
        let v = 2.0 * cutoff * w * sinc;
        sum += v;
        v
    }).collect();
    let inv = if sum.abs() > 0.0 { 1.0 / sum } else { 1.0 };
    raw.into_iter().map(|v| (v * inv) as f32).collect()
}

/// Core nonlinearity family for BigVGAN / HiFi-GAN residual blocks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BigVganActivationKind {
    SnakeBeta,
    Snake,
    LeakyRelu { negative_slope: f32 },
}

/// Final waveform bounding nonlinearity after `conv_post` / `conv_out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BigVganFinalAct { None, Tanh, Clamp }

/// Checkpoint tensor naming convention (`BigVganV2` for H3/Kandinsky-6; `Diffusers` for LTX-2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BigVganKeyLayout { BigVganV2, Diffusers }

fn enforce_f32(x: &Tensor, label: &str) -> Result<()> {
    if x.dtype() != DType::F32 {
        return Err(Error::Config(format!("{label} requires strict F32, got {}", x.dtype())));
    }
    Ok(())
}

fn kaiser_wrap<F>(
    ctx: &StepCtx,
    x: &Tensor,
    up_f: &WeightTensor,
    down_f: &WeightTensor,
    ratio: usize,
    f: F,
) -> Result<Tensor>
where
    F: FnOnce(&StepCtx, &Tensor) -> Result<Tensor>,
{
    let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    if l == 0 {
        return Err(Error::Config("anti-aliased activation requires L >= 1".into()));
    }
    ctx.scoped_out([b, c, l], DType::F32, |s, out| {
        let up = kaiser_sinc_resample1d(s, x, up_f.as_tensor(), ratio, true)?;
        let act = f(s, &up)?;
        let down = kaiser_sinc_resample1d(s, &act, down_f.as_tensor(), ratio, false)?;
        copy_into(s, &down, out)
    })
}

/// Strict-FP32 `Snake` / `SnakeBeta` activation on `[B, C, L]` via `nn::snake_beta`.
#[derive(Debug, Clone)]
pub struct SnakeBetaActivation {
    pub alpha: WeightTensor,
    pub beta: Option<WeightTensor>,
    pub alpha_logscale: bool,
}

impl SnakeBetaActivation {
    pub fn load(w: &WeightLoader, ch: usize, has_beta: bool, alpha_logscale: bool, shape_3d: bool) -> Result<Self> {
        let get = |k: &str| if shape_3d { w.tensor_dtype(k, [1, ch, 1], DType::F32) } else { w.tensor_dtype(k, [ch], DType::F32) };
        Ok(Self { alpha: get("alpha")?, beta: if has_beta { Some(get("beta")?) } else { None }, alpha_logscale })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_f32(x, "SnakeBetaActivation")?;
        let beta = self.beta.as_ref().unwrap_or(&self.alpha).as_tensor();
        snake_beta(ctx, x, self.alpha.as_tensor(), beta, self.alpha_logscale)
    }
}

/// Anti-aliased `Activation1d(Snake | SnakeBeta)` with Kaiser-Sinc up/downsampling.
#[derive(Debug, Clone)]
pub struct Activation1dSnakeBeta {
    pub ratio: usize,
    pub act: SnakeBetaActivation,
    pub up_filter: WeightTensor,
    pub down_filter: WeightTensor,
}

impl Activation1dSnakeBeta {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        w: &WeightLoader,
        ch: usize,
        has_beta: bool,
        alpha_logscale: bool,
        ratio: usize,
        kernel_size: usize,
        layout: BigVganKeyLayout,
        shape_3d: bool,
    ) -> Result<Self> {
        let down_k = match layout { BigVganKeyLayout::BigVganV2 => "downsample.lowpass.filter", BigVganKeyLayout::Diffusers => "downsample.filter" };
        Ok(Self {
            ratio,
            act: SnakeBetaActivation::load(&w.pp("act"), ch, has_beta, alpha_logscale, shape_3d)?,
            up_filter: w.tensor_dtype("upsample.filter", [1, 1, kernel_size], DType::F32)?,
            down_filter: w.tensor_dtype(down_k, [1, 1, kernel_size], DType::F32)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_f32(x, "Activation1dSnakeBeta")?;
        kaiser_wrap(ctx, x, &self.up_filter, &self.down_filter, self.ratio, |s, u| self.act.forward(s, u))
    }
}

/// Unified BigVGAN activation supporting anti-aliased / plain Snake, SnakeBeta, and LeakyReLU.
#[derive(Debug, Clone)]
pub enum BigVganActivation {
    AntiAliasSnake(Box<Activation1dSnakeBeta>),
    PlainSnake(Box<SnakeBetaActivation>),
    LeakyRelu {
        negative_slope: f32,
        resample: Option<Box<(usize, WeightTensor, WeightTensor)>>,
    },
}

impl BigVganActivation {
    pub fn load(w: &WeightLoader, ch: usize, cfg: &BigVganConfig) -> Result<Self> {
        Self::load_with(w, ch, cfg.activation, cfg.antialias, cfg)
    }

    fn load_with(w: &WeightLoader, ch: usize, kind: BigVganActivationKind, aa: bool, cfg: &BigVganConfig) -> Result<Self> {
        match (kind, aa) {
            (BigVganActivationKind::SnakeBeta | BigVganActivationKind::Snake, true) => {
                let hb = matches!(kind, BigVganActivationKind::SnakeBeta);
                Ok(Self::AntiAliasSnake(Box::new(Activation1dSnakeBeta::load(
                    w, ch, hb, cfg.alpha_logscale, cfg.antialias_ratio, cfg.antialias_kernel_size, cfg.key_layout, cfg.alpha_shape_3d,
                )?)))
            }
            (BigVganActivationKind::SnakeBeta | BigVganActivationKind::Snake, false) => {
                let hb = matches!(kind, BigVganActivationKind::SnakeBeta);
                Ok(Self::PlainSnake(Box::new(SnakeBetaActivation::load(w, ch, hb, cfg.alpha_logscale, cfg.alpha_shape_3d)?)))
            }
            (BigVganActivationKind::LeakyRelu { negative_slope }, true) => {
                let k = cfg.antialias_kernel_size;
                let dk = match cfg.key_layout { BigVganKeyLayout::BigVganV2 => "downsample.lowpass.filter", BigVganKeyLayout::Diffusers => "downsample.filter" };
                Ok(Self::LeakyRelu {
                    negative_slope,
                    resample: Some(Box::new((
                        cfg.antialias_ratio,
                        w.tensor_dtype("upsample.filter", [1, 1, k], DType::F32)?,
                        w.tensor_dtype(dk, [1, 1, k], DType::F32)?,
                    ))),
                })
            }
            (BigVganActivationKind::LeakyRelu { negative_slope }, false) => Ok(Self::LeakyRelu { negative_slope, resample: None }),
        }
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_f32(x, "BigVganActivation")?;
        match self {
            Self::AntiAliasSnake(a) => a.forward(ctx, x),
            Self::PlainSnake(a) => a.forward(ctx, x),
            Self::LeakyRelu { negative_slope, resample: Some(res) } => {
                let (r, u, d) = res.as_ref();
                kaiser_wrap(ctx, x, u, d, *r, |s, up| unary(s, up, UnaryOp::LeakyRelu(*negative_slope)))
            }
            Self::LeakyRelu { negative_slope, resample: None } => unary(ctx, x, UnaryOp::LeakyRelu(*negative_slope)),
        }
    }
}

/// BigVGAN multi-dilation residual Conv1d block (`AMPBlock1`): `x += conv2(act2(conv1(act1(x))))`.
#[derive(Debug, Clone)]
pub struct AmpBlock1 {
    pub convs1: Vec<Conv1d>,
    pub convs2: Vec<Conv1d>,
    pub acts1: Vec<BigVganActivation>,
    pub acts2: Vec<BigVganActivation>,
}

impl AmpBlock1 {
    pub fn load(w: &WeightLoader, ch: usize, k: usize, dilations: &[usize], cfg: &BigVganConfig) -> Result<Self> {
        let same_conv = |cw: &WeightLoader, i: usize, d: usize| -> Result<Conv1d> {
            let p = d * k.saturating_sub(1);
            cw.conv1d(&i.to_string(), Conv1dConfig::new(ch, ch, k).with_dilation(d).with_asymmetric_padding(p / 2, p - p / 2).with_pad_mode(PadMode1d::Zero).with_bias(true).with_dtype(DType::F32))
        };
        let n = dilations.len();
        let (mut convs1, mut convs2) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut acts1, mut acts2) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (c1, c2) = (w.pp("convs1"), w.pp("convs2"));
        for (i, &d) in dilations.iter().enumerate() {
            convs1.push(same_conv(&c1, i, d)?);
            convs2.push(same_conv(&c2, i, 1)?);
            let (a1, a2) = match cfg.key_layout {
                BigVganKeyLayout::BigVganV2 => { let aw = w.pp("activations"); (aw.pp((2 * i).to_string()), aw.pp((2 * i + 1).to_string())) }
                BigVganKeyLayout::Diffusers => (w.pp("acts1").pp(i.to_string()), w.pp("acts2").pp(i.to_string())),
            };
            acts1.push(BigVganActivation::load(&a1, ch, cfg)?);
            acts2.push(BigVganActivation::load(&a2, ch, cfg)?);
        }
        Ok(Self { convs1, convs2, acts1, acts2 })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_f32(x, "AmpBlock1")?;
        let shape = x.dim_vec();
        ctx.scoped_out(shape, DType::F32, |sc, final_out| {
            let mut h = sc.alloc(shape, DType::F32)?;
            copy_into(sc, x, &mut h)?;
            for i in 0..self.convs1.len() {
                sc.scope(|s| {
                    let r = self.convs1[i].forward(s, &self.acts1[i].forward(s, &h)?)?;
                    let r = self.convs2[i].forward(s, &self.acts2[i].forward(s, &r)?)?;
                    add_in_place(s, &mut h, &r)
                })?;
            }
            copy_into(sc, &h, final_out)
        })
    }
}

/// Configuration for [`BigVganVocoder`] covering BigVGAN v1/v2 (H3, Kandinsky-6) & Diffusers (LTX-2.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BigVganConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub upsample_initial_channel: usize,
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub activation: BigVganActivationKind,
    pub alpha_logscale: bool,
    pub antialias: bool,
    pub antialias_ratio: usize,
    pub antialias_kernel_size: usize,
    pub final_bias: bool,
    pub final_act: BigVganFinalAct,
    pub key_layout: BigVganKeyLayout,
    pub alpha_shape_3d: bool,
}

impl BigVganConfig {
    pub fn validate(&self) -> Result<()> {
        let div = 1usize.checked_shl(self.upsample_rates.len() as u32).unwrap_or(0);
        let bad_up = self.upsample_rates.is_empty()
            || self.upsample_rates.len() != self.upsample_kernel_sizes.len()
            || div == 0
            || !self.upsample_initial_channel.is_multiple_of(div)
            || self.upsample_rates.iter().zip(&self.upsample_kernel_sizes).any(|(&u, &k)| u == 0 || k < u || !(k - u).is_multiple_of(2));
        let bad_rb = self.resblock_kernel_sizes.is_empty()
            || self.resblock_kernel_sizes.len() != self.resblock_dilation_sizes.len()
            || self.resblock_kernel_sizes.contains(&0)
            || self.resblock_dilation_sizes.iter().any(|ds| ds.is_empty() || ds.contains(&0));
        let bad_aa = self.antialias && (self.antialias_ratio == 0 || self.antialias_kernel_size < self.antialias_ratio);
        if self.in_channels == 0 || self.out_channels == 0 || self.upsample_initial_channel == 0 || bad_up || bad_rb || bad_aa {
            return Err(Error::Config(format!("invalid BigVganConfig: {self:?}")));
        }
        Ok(())
    }

    pub fn total_upsample_factor(&self) -> Result<usize> {
        self.upsample_rates.iter().try_fold(1usize, |a, &r| a.checked_mul(r))
            .ok_or_else(|| Error::Config("BigVganConfig total_upsample_factor overflow".into()))
    }
}

#[derive(Debug, Clone)]
struct BigVganInner {
    conv_pre: Conv1d,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<AmpBlock1>,
    activation_post: BigVganActivation,
    conv_post: Conv1d,
}

/// Reusable strict-FP32 BigVGAN v1/v2 audio vocoder on `strassen::v1`.
#[derive(Debug, Clone)]
pub struct BigVganVocoder {
    config: BigVganConfig,
    inner: PinnedModule<BigVganInner>,
    manifest: WeightManifest,
}

impl BigVganVocoder {
    pub fn load(config: BigVganConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let inner = w.pinned_group("bigvgan_vocoder", |g| {
            let (pre_k, post_k, ups_k, rb_k, act_k) = match config.key_layout {
                BigVganKeyLayout::BigVganV2 => ("conv_pre", "conv_post", "ups", "resblocks", "activation_post"),
                BigVganKeyLayout::Diffusers => ("conv_in", "conv_out", "upsamplers", "resnets", "act_out"),
            };
            let conv_pre = g.conv1d(pre_k, Conv1dConfig::new(config.in_channels, config.upsample_initial_channel, 7).with_padding(3).with_bias(true).with_dtype(DType::F32))?;
            let (ups_w, rb_w) = (g.pp(ups_k), g.pp(rb_k));
            let (mut ups, mut resblocks) = (Vec::new(), Vec::new());
            let mut ch = config.upsample_initial_channel;
            for (si, (&u, &k)) in config.upsample_rates.iter().zip(&config.upsample_kernel_sizes).enumerate() {
                let next_ch = ch / 2;
                let ucfg = ConvTranspose1dConfig::new(ch, next_ch, k).with_stride(u).with_padding((k - u) / 2).with_bias(true).with_dtype(DType::F32);
                ups.push(match config.key_layout {
                    BigVganKeyLayout::BigVganV2 => ups_w.pp(si.to_string()).conv_transpose1d("0", ucfg)?,
                    BigVganKeyLayout::Diffusers => ups_w.conv_transpose1d(&si.to_string(), ucfg)?,
                });
                for (j, (&rk, dils)) in config.resblock_kernel_sizes.iter().zip(&config.resblock_dilation_sizes).enumerate() {
                    resblocks.push(AmpBlock1::load(&rb_w.pp((si * config.resblock_kernel_sizes.len() + j).to_string()), next_ch, rk, dils, &config)?);
                }
                ch = next_ch;
            }
            let activation_post = match (config.key_layout, config.activation) {
                (BigVganKeyLayout::Diffusers, BigVganActivationKind::Snake | BigVganActivationKind::SnakeBeta) => {
                    BigVganActivation::load_with(&g.pp(act_k), ch, BigVganActivationKind::SnakeBeta, true, &config)?
                }
                (BigVganKeyLayout::Diffusers, BigVganActivationKind::LeakyRelu { .. }) => {
                    BigVganActivation::LeakyRelu { negative_slope: 0.01, resample: None }
                }
                _ => BigVganActivation::load(&g.pp(act_k), ch, &config)?,
            };
            let conv_post = g.conv1d(post_k, Conv1dConfig::new(ch, config.out_channels, 7).with_padding(3).with_bias(config.final_bias).with_dtype(DType::F32))?;
            Ok(BigVganInner { conv_pre, ups, resblocks, activation_post, conv_post })
        })?;
        Ok(Self { config, inner, manifest: w.finish_manifest() })
    }

    pub fn config(&self) -> &BigVganConfig { &self.config }
    pub fn manifest(&self) -> &WeightManifest { &self.manifest }

    /// Synthesize `[B, out_channels, L * total_upsample_factor]` strict-FP32 waveform from `[B, in_channels, L]`.
    pub fn forward(&self, ctx: &StepCtx, x_bcl: &Tensor) -> Result<Tensor> {
        x_bcl.validate_live()?;
        enforce_f32(x_bcl, "BigVganVocoder::forward")?;
        if x_bcl.ndim() != 3 || x_bcl.dim(1)? != self.config.in_channels || x_bcl.dim(0)? == 0 || x_bcl.dim(2)? == 0 {
            return Err(Error::Config(format!("BigVganVocoder expects [B>=1, {}, L>=1], got {:?}", self.config.in_channels, x_bcl.shape())));
        }
        let (b, l) = (x_bcl.dim(0)?, x_bcl.dim(2)?);
        let out_l = l.checked_mul(self.config.total_upsample_factor()?).ok_or_else(|| Error::Config("output length overflow".into()))?;
        let (num_k, inv_k) = (self.config.resblock_kernel_sizes.len(), 1.0f32 / (self.config.resblock_kernel_sizes.len() as f32));
        ctx.scoped_out([b, self.config.out_channels, out_l], DType::F32, |s, dst| {
            self.inner.with_pinned(s, |m| {
                let mut h = m.conv_pre.forward(s, x_bcl)?;
                for (i, up) in m.ups.iter().enumerate() {
                    if self.config.key_layout == BigVganKeyLayout::Diffusers
                        && let BigVganActivationKind::LeakyRelu { negative_slope } = self.config.activation
                    {
                        h = unary(s, &h, UnaryOp::LeakyRelu(negative_slope))?;
                    }
                    let stage_in = up.forward(s, &h)?;
                    h = s.scoped_out(stage_in.dim_vec(), DType::F32, |rs, stage_out| {
                        for j in 0..num_k {
                            rs.scope(|s2| {
                                let rb = m.resblocks[i * num_k + j].forward(s2, &stage_in)?;
                                if j == 0 { copy_into(s2, &rb, stage_out) } else { add_in_place(s2, stage_out, &rb) }
                            })?;
                        }
                        if num_k > 1 { scale_in_place(rs, stage_out, inv_k)?; }
                        Ok(())
                    })?;
                }
                let mut y = m.conv_post.forward(s, &m.activation_post.forward(s, &h)?)?;
                match self.config.final_act {
                    BigVganFinalAct::None => {}
                    BigVganFinalAct::Clamp => clamp_in_place(s, &mut y, -1.0, 1.0)?,
                    BigVganFinalAct::Tanh => y = tanh_f32(s, &y)?,
                }
                copy_into(s, &y, dst)
            })
        })
    }
}

fn tanh_f32(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    let n = x.numel();
    if n == 0 { return contiguous(ctx, x); }
    ctx.scoped_out(x.dim_vec(), DType::F32, |s, dst| {
        let mut two_x = s.alloc_like(x)?;
        copy_into(s, x, &mut two_x)?;
        scale_in_place(s, &mut two_x, 2.0)?;
        let mut flat = unary(s, &two_x, UnaryOp::TwoSigmoid)?.view([1, 1, n, 1])?.with_layout(Layout::Nhwc);
        broadcast_channel_add_in_place(s, &mut flat, &s.from_host_f32(&[-1.0_f32], [1, 1])?)?;
        copy_into(s, &flat.view(x.dim_vec())?.with_layout(x.layout()), dst)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use super::*;

    #[test]
    fn fold_weight_norm_and_bigvgan_vocoder_tiny_cpu_forward() {
        let folded = fold_weight_norm_dim0(&[2.0, 5.0], &[3.0, 4.0, 0.0, 0.0], 2, 2).unwrap();
        assert!((folded[0] - 1.2).abs() < 1e-6 && (folded[1] - 1.6).abs() < 1e-6 && folded[2] == 0.0);
        let filt = kaiser_sinc_filter1d(0.25, 0.15, 12);
        assert_eq!(filt.len(), 12);
        assert!((filt.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let x = ctx.from_host_f32(&(0..40).map(|i| (i as f32 * 0.13).sin() * 0.5).collect::<Vec<_>>(), [2, 4, 5]).unwrap();
        for (layout, act, final_act, out_c) in [
            (BigVganKeyLayout::BigVganV2, BigVganActivationKind::SnakeBeta, BigVganFinalAct::Clamp, 1),
            (BigVganKeyLayout::Diffusers, BigVganActivationKind::Snake, BigVganFinalAct::Tanh, 2),
        ] {
            let cfg = BigVganConfig {
                in_channels: 4, out_channels: out_c, upsample_initial_channel: 8,
                upsample_rates: vec![2, 2], upsample_kernel_sizes: vec![4, 4],
                resblock_kernel_sizes: vec![3, 5], resblock_dilation_sizes: vec![vec![1, 3], vec![1, 3]],
                activation: act, alpha_logscale: true, antialias: true, antialias_ratio: 2,
                antialias_kernel_size: 4, final_bias: true, final_act, key_layout: layout,
                alpha_shape_3d: layout == BigVganKeyLayout::BigVganV2,
            };
            let vocoder = BigVganVocoder::load(cfg, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42)).unwrap();
            let y = vocoder.forward(&ctx, &x).unwrap();
            assert_eq!(y.shape(), &[2, out_c, 20]);
            assert_eq!(y.dtype(), DType::F32);
            assert!(ctx.to_host_f32(&y).unwrap().iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));
        }
    }
}
