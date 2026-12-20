//! Strict-FP32 Dual Aggregation Transformer v2 (`Dat2Model`) built strictly on `strassen::v1`.
//!
//! Matches `spandrel`'s `DAT` (`architectures/DAT/__arch/DAT.py`) and `upscale-models`
//! (`packages@origin/release/0.28.0`) forward graph:
//! - `conv_first` (3×3, pad 1) + `before_RG.1` (`LayerNorm(1e-5)`)
//! - Residual Groups (`layers.{rg_idx}`): alternating even `DSTB` (`AdaptiveSpatialAttention`:
//!   dual orthogonal windows, cyclic shift & `-100.0` mask, `DynamicPosBias`, AIM) and odd
//!   `DCTB` (`AdaptiveChannelAttention`: L2-normalized channel attention scaled by `temperature`
//!   and swapped AIM), followed by `SGFN` (`fc1 -> GELU(erf) -> split -> LN -> DWConv3x3 -> mul -> fc2`)
//!   and residual tail conv (`1conv` or `3conv` with `LeakyReLU(0.2)`)
//! - `norm` + `conv_after_body` + residual skip + `PixelShuffle` / `PixelShuffleDirect` head.

use strassen::ctx::StepCtx;
use strassen::nn::{self, Conv2dConfig};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::{Dat2Config, ResiConnection, Upsampler};
use crate::tiling::{
    ALIGN, DAT_RGB_MEAN, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, UpscaleOutput,
    linear_ramp_with_overlap, nchw_f32_to_rgb8, plan_tiles_with, replicate_pad_min16,
    rgb8_to_nchw_f32, upscale_rgba_with_fn,
};

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;
const L2_NORM_EPS: f64 = 1e-12;
#[cfg(test)]
const SHIFT_MASK_VALUE: f32 = -100.0;

// ============================================================================
// Strict-FP32 Weight Construction Helpers
// ============================================================================

fn canonical_target(wl: &WeightLoader, name: &str) -> String {
    let p = wl.prefix();
    let n = name.trim_matches('.');
    if p.is_empty() {
        n.to_owned()
    } else if n.is_empty() {
        p.to_owned()
    } else {
        format!("{p}.{n}")
    }
}

fn load_conv2d_f32(wl: &WeightLoader, name: &str, cfg: Conv2dConfig) -> Result<nn::Conv2d> {
    if cfg.groups == 0
        || !cfg.in_channels.is_multiple_of(cfg.groups)
        || !cfg.out_channels.is_multiple_of(cfg.groups)
    {
        return Err(Error::Config(format!(
            "conv2d {name:?}: in_channels {} and out_channels {} must both be divisible by groups {}",
            cfg.in_channels, cfg.out_channels, cfg.groups
        )));
    }
    let sub = wl.pp(name);
    let lora_target = canonical_target(wl, name);
    let weight = sub.tensor_dtype(
        "weight",
        [
            cfg.out_channels,
            cfg.in_channels / cfg.groups,
            cfg.kernel.0,
            cfg.kernel.1,
        ],
        DType::F32,
    )?;
    let bias = if cfg.bias {
        Some(sub.tensor_dtype("bias", [cfg.out_channels], DType::F32)?)
    } else {
        None
    };
    Ok(nn::Conv2d {
        weight,
        bias,
        config: cfg,
        lora_target,
    })
}

fn load_linear_f32(
    wl: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<nn::Linear> {
    let sub = wl.pp(name);
    let lora_target = canonical_target(wl, name);
    let weight = sub.tensor_dtype("weight", [out_features, in_features], DType::F32)?;
    let bias = if has_bias {
        Some(sub.tensor_dtype("bias", [out_features], DType::F32)?)
    } else {
        None
    };
    Ok(nn::Linear {
        weight,
        bias,
        in_features,
        out_features,
        quantizable: false,
        lora_target,
    })
}

fn load_layer_norm_f32(
    wl: &WeightLoader,
    name: &str,
    dim: usize,
    eps: f32,
) -> Result<nn::LayerNorm> {
    let sub = wl.pp(name);
    let weight = sub.tensor_dtype("weight", [dim], DType::F32)?;
    let bias = sub.tensor_dtype("bias", [dim], DType::F32)?;
    Ok(nn::LayerNorm {
        weight: Some(weight),
        bias: Some(bias),
        dim,
        eps,
        affine: true,
    })
}

// ============================================================================
// Pure-Rust Exact FP32 Elementwise & Spatial Primitives
// ============================================================================

/// High-precision Gauss error function `erf(x)` (`< 1e-14` error in `f64`, exact to 0 ULP in `f32`).
#[cfg(test)]
pub(crate) fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    if ax <= 2.5 {
        // Maclaurin series: (2 / sqrt(pi)) * sum_{n=0}^N (-1)^n x^(2n+1) / (n! (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..=50 {
            term *= -x2 / (n as f64);
            let add = term / ((2 * n + 1) as f64);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        // Laplace continued fraction for erfc(x):
        // erfc(x) = (exp(-x^2) / sqrt(pi)) * (1 / (x + (1/2)/(x + (2/2)/(x + ...))))
        let mut cf = 0.0f64;
        for k in (1..=48).rev() {
            cf = (0.5 * (k as f64)) / (ax + cf);
        }
        let erfc = (-ax * ax).exp() / std::f64::consts::PI.sqrt() / (ax + cf);
        sign * (1.0 - erfc)
    }
}

/// Exact `GELU(approximate="none")` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[cfg(test)]
#[inline]
pub(crate) fn gelu_erf_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    let y = 0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2));
    y as f32
}

fn apply_relu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    nn::unary(ctx, x, nn::UnaryOp::Relu)
}

fn apply_gelu_erf(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    nn::unary(ctx, x, nn::UnaryOp::GeluErf)
}

fn apply_leaky_relu(ctx: &StepCtx, x: &Tensor, slope: f32) -> Result<Tensor> {
    nn::unary(ctx, x, nn::UnaryOp::LeakyRelu(slope))
}

fn adaptive_avg_pool2d_1x1(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    if ctx.engine().is_dry_run() {
        return ctx.alloc([x.dim(0)?, x.dim(1)?, 1, 1], x.dtype());
    }
    nn::adaptive_avg_pool2d_1x1(ctx, x)
}

/// GPU/CPU-native `[B, C, H, W]` -> `[B, H*W, C]` via strided permute + `nn::contiguous`.
fn nchw_to_blc_tensor(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    let l = h * w;
    let x_c = nn::contiguous(ctx, x)?;
    let x_3d = x_c.view([b, c, l])?;
    nn::contiguous(ctx, &x_3d.permute(&[0, 2, 1])?)
}

/// GPU/CPU-native `[B, H*W, C]` -> `[B, C, H, W]` via strided permute + `nn::contiguous`.
fn blc_to_nchw_tensor(ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
    if l != h * w {
        return Err(Error::Config(format!(
            "blc_to_nchw_tensor: sequence len {l} != H*W ({h}*{w})"
        )));
    }
    let x_c = nn::contiguous(ctx, x)?;
    nn::contiguous(ctx, &x_c.permute(&[0, 2, 1])?)?.view([b, c, h, w])
}

/// Build canonical DAT `rpe_biases` mother-set `[(2*h_sp - 1) * (2*w_sp - 1), 2]`.
pub(crate) fn build_rpe_biases(h_sp: usize, w_sp: usize) -> Vec<f32> {
    let nh = 2 * h_sp - 1;
    let nw = 2 * w_sp - 1;
    let mut out = Vec::with_capacity(nh * nw * 2);
    for dh in (1 - (h_sp as isize))..(h_sp as isize) {
        for dw in (1 - (w_sp as isize))..(w_sp as isize) {
            out.push(dh as f32);
            out.push(dw as f32);
        }
    }
    out
}

/// Build canonical DAT `relative_position_index` `[h_sp * w_sp, h_sp * w_sp]`.
#[cfg(test)]
pub(crate) fn build_relative_position_index(h_sp: usize, w_sp: usize) -> Vec<usize> {
    let n = h_sp * w_sp;
    let stride_h = 2 * w_sp - 1;
    let mut index = vec![0usize; n * n];
    for ih in 0..h_sp {
        for iw in 0..w_sp {
            let i = ih * w_sp + iw;
            for jh in 0..h_sp {
                for jw in 0..w_sp {
                    let j = jh * w_sp + jw;
                    let rh = ((ih as isize) - (jh as isize) + (h_sp as isize - 1)) as usize;
                    let rw = ((iw as isize) - (jw as isize) + (w_sp as isize - 1)) as usize;
                    index[i * n + j] = rh * stride_h + rw;
                }
            }
        }
    }
    index
}

/// Build Swin/DAT shifted-window attention mask `[nW, h_sp * w_sp, h_sp * w_sp]` with `-100.0`
/// across cyclic boundaries and `0.0` within contiguous regions.
#[cfg(test)]
pub(crate) fn calculate_shift_mask(
    h: usize,
    w: usize,
    h_sp: usize,
    w_sp: usize,
    shift_h: usize,
    shift_w: usize,
) -> Vec<f32> {
    let region_1d = |pos: usize, len: usize, sp: usize, sh: usize| -> usize {
        if pos < len - sp {
            0
        } else if pos < len - sh {
            1
        } else {
            2
        }
    };
    let n_wy = h / h_sp;
    let n_wx = w / w_sp;
    let n_w = n_wy * n_wx;
    let win_n = h_sp * w_sp;
    let mut mask = vec![0.0f32; n_w * win_n * win_n];

    let mut labels = vec![0usize; win_n];
    for wy in 0..n_wy {
        for wx in 0..n_wx {
            let w_idx = wy * n_wx + wx;
            for ly in 0..h_sp {
                let gy = wy * h_sp + ly;
                let hr = region_1d(gy, h, h_sp, shift_h);
                for lx in 0..w_sp {
                    let gx = wx * w_sp + lx;
                    let wr = region_1d(gx, w, w_sp, shift_w);
                    labels[ly * w_sp + lx] = hr * 3 + wr;
                }
            }
            let win_mask = &mut mask[w_idx * win_n * win_n..(w_idx + 1) * win_n * win_n];
            for i in 0..win_n {
                let li = labels[i];
                for j in 0..win_n {
                    if li != labels[j] {
                        win_mask[i * win_n + j] = SHIFT_MASK_VALUE;
                    }
                }
            }
        }
    }
    mask
}

// ============================================================================
// DAT2 Submodules
// ============================================================================

/// Eval-mode `BatchNorm2d` in strict FP32 (`(x - mean) / sqrt(var + eps) * gamma + beta`).
#[derive(Debug, Clone)]
pub struct BatchNorm2d {
    pub weight: WeightTensor,
    pub bias: WeightTensor,
    pub running_mean: WeightTensor,
    pub running_var: WeightTensor,
    pub channels: usize,
    pub eps: f32,
    is_synthetic: bool,
}

impl BatchNorm2d {
    pub fn from_loader(wl: &WeightLoader, name: &str, channels: usize, eps: f32) -> Result<Self> {
        let sub = wl.pp(name);
        Ok(Self {
            weight: sub.tensor_dtype("weight", [channels], DType::F32)?,
            bias: sub.tensor_dtype("bias", [channels], DType::F32)?,
            running_mean: sub.tensor_dtype("running_mean", [channels], DType::F32)?,
            running_var: sub.tensor_dtype("running_var", [channels], DType::F32)?,
            channels,
            eps,
            is_synthetic: wl.synthetic_seed().is_some(),
        })
    }

    /// Execute eval-mode BatchNorm2d on `[B, C, H, W]` FP32 tensor.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let c = x.dim(1)?;
        if c != self.channels {
            return Err(Error::Config(format!(
                "BatchNorm2d {:?}: input channels {c} != configured {}",
                self.weight.key, self.channels
            )));
        }
        if ctx.engine().is_dry_run() {
            return ctx.alloc(x.dim_vec(), x.dtype());
        }
        nn::batch_norm_eval_nchw(
            ctx,
            x,
            self.weight.as_tensor(),
            self.bias.as_tensor(),
            self.running_mean.as_tensor(),
            self.running_var.as_tensor(),
            self.eps,
            self.is_synthetic,
        )
    }
}

/// Dynamic Relative Position Bias MLP (`DynamicPosBias`, `residual = false` in DAT).
#[derive(Debug, Clone)]
pub struct DynamicPosBias {
    pub pos_proj: nn::Linear,
    pub pos1_norm: nn::LayerNorm,
    pub pos1_linear: nn::Linear,
    pub pos2_norm: nn::LayerNorm,
    pub pos2_linear: nn::Linear,
    pub pos3_norm: nn::LayerNorm,
    pub pos3_linear: nn::Linear,
    pub pos_dim: usize,
    pub num_heads: usize,
}

impl DynamicPosBias {
    pub fn from_loader(wl: &WeightLoader, pos_dim: usize, num_heads: usize) -> Result<Self> {
        Ok(Self {
            pos_proj: load_linear_f32(wl, "pos_proj", 2, pos_dim, true)?,
            pos1_norm: load_layer_norm_f32(wl, "pos1.0", pos_dim, LAYER_NORM_EPS)?,
            pos1_linear: load_linear_f32(wl, "pos1.2", pos_dim, pos_dim, true)?,
            pos2_norm: load_layer_norm_f32(wl, "pos2.0", pos_dim, LAYER_NORM_EPS)?,
            pos2_linear: load_linear_f32(wl, "pos2.2", pos_dim, pos_dim, true)?,
            pos3_norm: load_layer_norm_f32(wl, "pos3.0", pos_dim, LAYER_NORM_EPS)?,
            pos3_linear: load_linear_f32(wl, "pos3.2", pos_dim, num_heads, true)?,
            pos_dim,
            num_heads,
        })
    }

    /// Evaluate `pos3(pos2(pos1(pos_proj(biases))))` on `[M, 2]` -> `[M, num_heads]`.
    pub fn forward(&self, ctx: &StepCtx, biases: &Tensor) -> Result<Tensor> {
        let mut h = self.pos_proj.forward(ctx, biases)?;
        h = self.pos1_norm.forward(ctx, &h)?;
        h = apply_relu(ctx, &h)?;
        h = self.pos1_linear.forward(ctx, &h)?;

        h = self.pos2_norm.forward(ctx, &h)?;
        h = apply_relu(ctx, &h)?;
        h = self.pos2_linear.forward(ctx, &h)?;

        h = self.pos3_norm.forward(ctx, &h)?;
        h = apply_relu(ctx, &h)?;
        self.pos3_linear.forward(ctx, &h)
    }
}

/// One orthogonal spatial window attention branch (`attns.0` or `attns.1`).
#[derive(Debug, Clone)]
pub struct SpatialAttention {
    pub pos: DynamicPosBias,
    pub rpe_biases: WeightTensor,
    pub relative_position_index: WeightTensor,
    pub dim: usize,
    pub num_heads: usize,
    pub h_sp: usize,
    pub w_sp: usize,
    pub scale: f32,
    is_synthetic: bool,
}

impl SpatialAttention {
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        num_heads: usize,
        h_sp: usize,
        w_sp: usize,
    ) -> Result<Self> {
        let pos_dim = (dim / 4) / 4;
        let head_dim = dim / num_heads;
        let num_rpe = (2 * h_sp - 1) * (2 * w_sp - 1);
        let win_n = h_sp * w_sp;
        Ok(Self {
            pos: DynamicPosBias::from_loader(&wl.pp("pos"), pos_dim, num_heads)?,
            rpe_biases: wl.tensor_dtype("rpe_biases", [num_rpe, 2], DType::F32)?,
            relative_position_index: wl.tensor_dtype(
                "relative_position_index",
                [win_n, win_n],
                DType::I64,
            )?,
            dim,
            num_heads,
            h_sp,
            w_sp,
            scale: (head_dim as f32).powf(-0.5),
            is_synthetic: wl.synthetic_seed().is_some(),
        })
    }

    /// Execute GPU/CPU-native windowed spatial multi-head attention over `[B, H*W, 3*C_branch]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_branch(
        &self,
        ctx: &StepCtx,
        qkv_branch_blc: &Tensor,
        h: usize,
        w: usize,
        ph: usize,
        pw: usize,
        shift_h: usize,
        shift_w: usize,
    ) -> Result<Tensor> {
        let b = qkv_branch_blc.dim(0)?;
        let c = self.dim;
        let h_sp = self.h_sp;
        let w_sp = self.w_sp;
        if !ph.is_multiple_of(h_sp) || !pw.is_multiple_of(w_sp) {
            return Err(Error::Config(format!(
                "SpatialAttention: padded spatial size ({ph}, {pw}) must be divisible by window ({h_sp}, {w_sp})"
            )));
        }
        ctx.scoped_out([b, h * w, c], DType::F32, |s, dst| {
            let pos_t = if self.is_synthetic {
                let rpe_in = build_rpe_biases(h_sp, w_sp);
                let num_rpe = (2 * h_sp - 1) * (2 * w_sp - 1);
                let biases_t = s.from_host_f32(&rpe_in, [num_rpe, 2])?;
                self.pos.forward(s, &biases_t)?
            } else {
                self.pos.forward(s, self.rpe_biases.as_tensor())?
            };
            let out = if s.engine().is_dry_run() {
                let nw = (ph / h_sp) * (pw / w_sp);
                let _ = s.alloc([b * nw, h_sp * w_sp, qkv_branch_blc.dim(2)?], DType::F32)?;
                let _ = s.alloc([b * nw, h_sp * w_sp, qkv_branch_blc.dim(2)? / 3], DType::F32)?;
                s.alloc([b, h * w, qkv_branch_blc.dim(2)? / 3], DType::F32)?
            } else {
                let qkv_win = nn::window_partition_shift(
                    s,
                    qkv_branch_blc,
                    h,
                    w,
                    ph,
                    pw,
                    h_sp,
                    w_sp,
                    shift_h,
                    shift_w,
                )?;
                let attn_win = nn::window_attention(
                    s,
                    &qkv_win,
                    Some(&pos_t),
                    self.num_heads,
                    h_sp,
                    w_sp,
                    ph,
                    pw,
                    shift_h,
                    shift_w,
                    self.scale,
                )?;
                nn::window_unpartition_unshift(
                    s,
                    &attn_win,
                    b,
                    h,
                    w,
                    ph,
                    pw,
                    h_sp,
                    w_sp,
                    shift_h,
                    shift_w,
                )?
            };
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Shared AIM sub-branch (`dwconv`, `channel_interaction`, `spatial_interaction`) used in both
/// `DSTB` (`AdaptiveSpatialAttention`) and `DCTB` (`AdaptiveChannelAttention`).
#[derive(Debug, Clone)]
pub struct AimBranch {
    pub dwconv_conv: nn::Conv2d,
    pub dwconv_bn: BatchNorm2d,
    pub ci_conv1: nn::Conv2d,
    pub ci_bn: BatchNorm2d,
    pub ci_conv2: nn::Conv2d,
    pub si_conv1: nn::Conv2d,
    pub si_bn: BatchNorm2d,
    pub si_conv2: nn::Conv2d,
}

impl AimBranch {
    pub fn from_loader(wl: &WeightLoader, dim: usize) -> Result<Self> {
        let ci_mid = dim / 8;
        let si_mid = dim / 16;
        Ok(Self {
            dwconv_conv: load_conv2d_f32(
                wl,
                "dwconv.0",
                Conv2dConfig::new(dim, dim, (3, 3))
                    .with_padding((1, 1))
                    .with_groups(dim)
                    .with_bias(true),
            )?,
            dwconv_bn: BatchNorm2d::from_loader(wl, "dwconv.1", dim, BATCH_NORM_EPS)?,
            ci_conv1: load_conv2d_f32(
                wl,
                "channel_interaction.1",
                Conv2dConfig::new(dim, ci_mid, (1, 1)).with_bias(true),
            )?,
            ci_bn: BatchNorm2d::from_loader(wl, "channel_interaction.2", ci_mid, BATCH_NORM_EPS)?,
            ci_conv2: load_conv2d_f32(
                wl,
                "channel_interaction.4",
                Conv2dConfig::new(ci_mid, dim, (1, 1)).with_bias(true),
            )?,
            si_conv1: load_conv2d_f32(
                wl,
                "spatial_interaction.0",
                Conv2dConfig::new(dim, si_mid, (1, 1)).with_bias(true),
            )?,
            si_bn: BatchNorm2d::from_loader(wl, "spatial_interaction.1", si_mid, BATCH_NORM_EPS)?,
            si_conv2: load_conv2d_f32(
                wl,
                "spatial_interaction.3",
                Conv2dConfig::new(si_mid, 1, (1, 1)).with_bias(true),
            )?,
        })
    }

    fn forward_dwconv(&self, ctx: &StepCtx, v_nchw: &Tensor) -> Result<Tensor> {
        let h = self.dwconv_conv.forward(ctx, v_nchw)?;
        let h = self.dwconv_bn.forward(ctx, &h)?;
        apply_gelu_erf(ctx, &h)
    }

    fn forward_channel_interaction(&self, ctx: &StepCtx, x_nchw: &Tensor) -> Result<Tensor> {
        let h = adaptive_avg_pool2d_1x1(ctx, x_nchw)?;
        let h = self.ci_conv1.forward(ctx, &h)?;
        let h = self.ci_bn.forward(ctx, &h)?;
        let h = apply_gelu_erf(ctx, &h)?;
        self.ci_conv2.forward(ctx, &h)
    }

    fn forward_spatial_interaction(&self, ctx: &StepCtx, x_nchw: &Tensor) -> Result<Tensor> {
        let h = self.si_conv1.forward(ctx, x_nchw)?;
        let h = self.si_bn.forward(ctx, &h)?;
        let h = apply_gelu_erf(ctx, &h)?;
        self.si_conv2.forward(ctx, &h)
    }
}

/// Dual-window spatial attention block (`DSTB` / `Adaptive_Spatial_Attention`).
#[derive(Debug, Clone)]
pub struct AdaptiveSpatialAttention {
    pub qkv: nn::Linear,
    pub proj: nn::Linear,
    pub attns: [SpatialAttention; 2],
    pub aim: AimBranch,
    pub dim: usize,
    pub split_size: (usize, usize),
    pub shift_size: (usize, usize),
    pub is_shifted: bool,
}

impl AdaptiveSpatialAttention {
    pub fn from_loader(
        wl: &WeightLoader,
        cfg: &Dat2Config,
        rg_idx: usize,
        b_idx: usize,
    ) -> Result<Self> {
        let dim = cfg.embed_dim;
        let heads = cfg.num_heads[rg_idx];
        let (h_sp, w_sp) = cfg.split_size;
        let attn0 = SpatialAttention::from_loader(&wl.pp("attns.0"), dim / 2, heads / 2, h_sp, w_sp)?;
        let attn1 = SpatialAttention::from_loader(&wl.pp("attns.1"), dim / 2, heads / 2, w_sp, h_sp)?;
        Ok(Self {
            qkv: load_linear_f32(wl, "qkv", dim, dim * 3, cfg.qkv_bias)?,
            proj: load_linear_f32(wl, "proj", dim, dim, true)?,
            attns: [attn0, attn1],
            aim: AimBranch::from_loader(wl, dim)?,
            dim,
            split_size: cfg.split_size,
            shift_size: cfg.shift_size(),
            is_shifted: Dat2Config::is_shifted_dstb(rg_idx, b_idx),
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let b = x.dim(0)?;
        let l = x.dim(1)?;
        let c = self.dim;
        let half_c = c / 2;
        if l != h * w {
            return Err(Error::Config(format!(
                "AdaptiveSpatialAttention: sequence len {l} != H*W ({h}*{w})"
            )));
        }

        let max_sp = self.split_size.0.max(self.split_size.1);
        let pad_b = (max_sp - h % max_sp) % max_sp;
        let pad_r = (max_sp - w % max_sp) % max_sp;
        let ph = h + pad_b;
        let pw = w + pad_r;
        let (sh0, sw0, sh1, sw1) = if self.is_shifted {
            (self.shift_size.0, self.shift_size.1, self.shift_size.1, self.shift_size.0)
        } else {
            (0, 0, 0, 0)
        };

        ctx.scoped_out([b, l, c], DType::F32, |s, dst| {
            let qkv_t = self.qkv.forward(s, x)?;
            let qkv_4d = qkv_t.view([b, l, 3, c])?;
            let v_tensor =
                nn::contiguous(s, &qkv_4d.slice(2, 2..3)?.permute(&[0, 3, 1, 2])?)?
                    .view([b, c, h, w])?;

            let qkv_5d = qkv_t.view([b, l, 3, 2, half_c])?;
            let out0 = s.scoped_out([b, l, half_c], DType::F32, |s2, dst0| {
                let qkv0_blc = nn::contiguous(s2, &qkv_5d.slice(3, 0..1)?)?.view([b, l, 3 * half_c])?;
                let y0 = self.attns[0].forward_branch(s2, &qkv0_blc, h, w, ph, pw, sh0, sw0)?;
                nn::copy_into(s2, &y0, dst0)
            })?;
            let out1 = s.scoped_out([b, l, half_c], DType::F32, |s2, dst1| {
                let qkv1_blc = nn::contiguous(s2, &qkv_5d.slice(3, 1..2)?)?.view([b, l, 3 * half_c])?;
                let y1 = self.attns[1].forward_branch(s2, &qkv1_blc, h, w, ph, pw, sh1, sw1)?;
                nn::copy_into(s2, &y1, dst1)
            })?;
            let attened_blc = nn::cat(s, &[&out0, &out1], 2)?;

            // Convolution branch + AIM (DSTB order: C-Map from conv_x, S-Map from attened_x).
            let conv_x_t = self.aim.forward_dwconv(s, &v_tensor)?;
            let channel_map_t = self.aim.forward_channel_interaction(s, &conv_x_t)?;
            let attened_nchw_t = blc_to_nchw_tensor(s, &attened_blc, h, w)?;
            let spatial_map_t = self.aim.forward_spatial_interaction(s, &attened_nchw_t)?;
            let merged_t = if s.engine().is_dry_run() {
                let _ = (&conv_x_t, &channel_map_t, &spatial_map_t);
                s.alloc([b, l, c], DType::F32)?
            } else {
                nn::aim_gate_fuse_f32(s, &attened_blc, &conv_x_t, &channel_map_t, &spatial_map_t, false)?
            };
            let out = self.proj.forward(s, &merged_t)?;
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Channel attention block (`DCTB` / `Adaptive_Channel_Attention`).
#[derive(Debug, Clone)]
pub struct AdaptiveChannelAttention {
    pub temperature: WeightTensor,
    pub qkv: nn::Linear,
    pub proj: nn::Linear,
    pub aim: AimBranch,
    pub dim: usize,
    pub num_heads: usize,
}

impl AdaptiveChannelAttention {
    pub fn from_loader(wl: &WeightLoader, cfg: &Dat2Config, rg_idx: usize) -> Result<Self> {
        let dim = cfg.embed_dim;
        let num_heads = cfg.num_heads[rg_idx];
        Ok(Self {
            temperature: wl.tensor_dtype("temperature", [num_heads, 1, 1], DType::F32)?,
            qkv: load_linear_f32(wl, "qkv", dim, dim * 3, cfg.qkv_bias)?,
            proj: load_linear_f32(wl, "proj", dim, dim, true)?,
            aim: AimBranch::from_loader(wl, dim)?,
            dim,
            num_heads,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let b = x.dim(0)?;
        let n = x.dim(1)?;
        let c = self.dim;
        let nh = self.num_heads;
        let hd = c / nh;
        if n != h * w {
            return Err(Error::Config(format!(
                "AdaptiveChannelAttention: sequence len {n} != H*W ({h}*{w})"
            )));
        }

        ctx.scoped_out([b, n, c], DType::F32, |s, dst| {
            let qkv_t = self.qkv.forward(s, x)?;
            let qkv_4d = qkv_t.view([b, n, 3, c])?;
            let q_bnh = nn::contiguous(s, &qkv_4d.slice(2, 0..1)?.permute(&[0, 3, 1, 2])?)?
                .view([b, nh, hd, n])?;
            let k_bnh = nn::contiguous(s, &qkv_4d.slice(2, 1..2)?.permute(&[0, 3, 1, 2])?)?
                .view([b, nh, hd, n])?;
            let v_nchw = nn::contiguous(s, &qkv_4d.slice(2, 2..3)?.permute(&[0, 3, 1, 2])?)?
                .view([b, c, h, w])?;

            let attened_blc = if s.engine().is_dry_run() {
                let _ = (&q_bnh, &k_bnh);
                let _ = s.alloc([b, nh, hd, hd], DType::F32)?;
                s.alloc([b, n, c], DType::F32)?
            } else {
                let q_norm = nn::l2_normalize_rows_f32(s, &q_bnh, L2_NORM_EPS as f32)?;
                let k_norm = nn::l2_normalize_rows_f32(s, &k_bnh, L2_NORM_EPS as f32)?;
                let mut scores = nn::bmm_nt_f32(s, &q_norm, &k_norm)?;
                nn::scale_softmax_rows_in_place_f32(s, &mut scores, Some(self.temperature.as_tensor()))?;

                // V [B, nh, N, hd] @ scores[B, nh, hd, hd]^T -> [B, nh, N, hd] -> [B, N, C]
                let v_b_nh_n_hd =
                    nn::contiguous(s, &v_nchw.view([b, nh, hd, n])?.permute(&[0, 1, 3, 2])?)?;
                let att_b_nh_n_hd = nn::bmm_nt_f32(s, &v_b_nh_n_hd, &scores)?;
                nn::contiguous(s, &att_b_nh_n_hd.permute(&[0, 2, 1, 3])?)?.view([b, n, c])?
            };

            // Convolution branch + SWAPPED AIM (DCTB order: C-Map from attened_x, S-Map from conv_x).
            let conv_x_t = self.aim.forward_dwconv(s, &v_nchw)?;
            let attened_nchw_t = blc_to_nchw_tensor(s, &attened_blc, h, w)?;
            let channel_map_t = self.aim.forward_channel_interaction(s, &attened_nchw_t)?;
            let spatial_map_t = self.aim.forward_spatial_interaction(s, &conv_x_t)?;
            let merged_t = if s.engine().is_dry_run() {
                let _ = (&conv_x_t, &channel_map_t, &spatial_map_t);
                s.alloc([b, n, c], DType::F32)?
            } else {
                nn::aim_gate_fuse_f32(s, &attened_blc, &conv_x_t, &channel_map_t, &spatial_map_t, true)?
            };
            let out = self.proj.forward(s, &merged_t)?;
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Attention variant inside a [`DatBlock`] (even `b_idx` -> DSTB, odd `b_idx` -> DCTB).
#[derive(Debug, Clone)]
pub enum DatAttention {
    Spatial(Box<AdaptiveSpatialAttention>),
    Channel(Box<AdaptiveChannelAttention>),
}

impl DatAttention {
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        match self {
            Self::Spatial(a) => a.forward(ctx, x, h, w),
            Self::Channel(a) => a.forward(ctx, x, h, w),
        }
    }
}

/// Depthwise 3×3 Spatial Gate (`SpatialGate` inside `SGFN`).
#[derive(Debug, Clone)]
pub struct SpatialGate {
    pub norm: nn::LayerNorm,
    pub conv: nn::Conv2d,
    pub half_dim: usize,
}

impl SpatialGate {
    pub fn from_loader(wl: &WeightLoader, half_dim: usize) -> Result<Self> {
        Ok(Self {
            norm: load_layer_norm_f32(wl, "norm", half_dim, LAYER_NORM_EPS)?,
            conv: load_conv2d_f32(
                wl,
                "conv",
                Conv2dConfig::new(half_dim, half_dim, (3, 3))
                    .with_padding((1, 1))
                    .with_groups(half_dim)
                    .with_bias(true),
            )?,
            half_dim,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "SpatialGate expects 3D [B, H*W, 2*half_dim] input, got {:?}",
                x.shape()
            )));
        }
        let b = x.dim(0)?;
        let l = x.dim(1)?;
        let c = x.dim(2)?;
        let half = self.half_dim;
        let full = half * 2;
        if l != h * w || c != full {
            return Err(Error::Config(format!(
                "SpatialGate: input shape {:?} does not match expected [B, {}*{}, {full}]",
                x.shape(),
                h,
                w
            )));
        }
        ctx.scoped_out([b, l, half], DType::F32, |s, dst| {
            let x_c = nn::contiguous(s, x)?;
            let x1 = nn::contiguous(s, &x_c.slice(2, 0..half)?)?;
            let x2 = nn::contiguous(s, &x_c.slice(2, half..full)?)?;
            let x2_norm = self.norm.forward(s, &x2)?;
            let x2_nchw = blc_to_nchw_tensor(s, &x2_norm, h, w)?;
            let x2_conv = self.conv.forward(s, &x2_nchw)?;
            let x2_blc = nchw_to_blc_tensor(s, &x2_conv)?;
            let out = nn::mul(s, &x1, &x2_blc)?;
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Spatial-Gate Feed-Forward Network (`SGFN`).
#[derive(Debug, Clone)]
pub struct Sgfn {
    pub fc1: nn::Linear,
    pub sg: SpatialGate,
    pub fc2: nn::Linear,
}

impl Sgfn {
    pub fn from_loader(wl: &WeightLoader, dim: usize, hidden_dim: usize) -> Result<Self> {
        let half = hidden_dim / 2;
        Ok(Self {
            fc1: load_linear_f32(wl, "fc1", dim, hidden_dim, true)?,
            sg: SpatialGate::from_loader(&wl.pp("sg"), half)?,
            fc2: load_linear_f32(wl, "fc2", half, dim, true)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let h_t = self.fc1.forward(ctx, x)?;
        let h_t = apply_gelu_erf(ctx, &h_t)?;
        let h_t = self.sg.forward(ctx, &h_t, h, w)?;
        self.fc2.forward(ctx, &h_t)
    }
}

/// Single Dual Aggregation Transformer Block (`DATB`).
#[derive(Debug, Clone)]
pub struct DatBlock {
    pub norm1: nn::LayerNorm,
    pub attn: DatAttention,
    pub norm2: nn::LayerNorm,
    pub ffn: Sgfn,
}

impl DatBlock {
    pub fn from_loader(
        wl: &WeightLoader,
        cfg: &Dat2Config,
        rg_idx: usize,
        b_idx: usize,
    ) -> Result<Self> {
        let dim = cfg.embed_dim;
        let attn = if b_idx.is_multiple_of(2) {
            DatAttention::Spatial(Box::new(AdaptiveSpatialAttention::from_loader(
                &wl.pp("attn"),
                cfg,
                rg_idx,
                b_idx,
            )?))
        } else {
            DatAttention::Channel(Box::new(AdaptiveChannelAttention::from_loader(
                &wl.pp("attn"),
                cfg,
                rg_idx,
            )?))
        };
        Ok(Self {
            norm1: load_layer_norm_f32(wl, "norm1", dim, LAYER_NORM_EPS)?,
            attn,
            norm2: load_layer_norm_f32(wl, "norm2", dim, LAYER_NORM_EPS)?,
            ffn: Sgfn::from_loader(&wl.pp("ffn"), dim, cfg.ffn_hidden_dim())?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let mut out = ctx.scoped_out(x.dim_vec(), DType::F32, |s, dst| {
            let normed = self.norm1.forward(s, x)?;
            let delta = self.attn.forward(s, &normed, h, w)?;
            let mut sum = x.contiguous(s)?;
            nn::add_in_place(s, &mut sum, &delta)?;
            nn::copy_into(s, &sum, dst)
        })?;
        let ffn_delta = ctx.scoped_out(out.dim_vec(), DType::F32, |s, dst| {
            let normed = self.norm2.forward(s, &out)?;
            let delta = self.ffn.forward(s, &normed, h, w)?;
            nn::copy_into(s, &delta, dst)
        })?;
        nn::add_in_place(ctx, &mut out, &ffn_delta)?;
        Ok(out)
    }
}

/// Residual tail convolution (`1conv` or `3conv` with `LeakyReLU(0.2)`).
#[derive(Debug, Clone)]
pub enum ResiConv {
    OneConv(Box<nn::Conv2d>),
    ThreeConv {
        conv0: Box<nn::Conv2d>,
        conv2: Box<nn::Conv2d>,
        conv4: Box<nn::Conv2d>,
    },
}

impl ResiConv {
    pub fn from_loader(wl: &WeightLoader, name: &str, dim: usize, kind: ResiConnection) -> Result<Self> {
        match kind {
            ResiConnection::OneConv => Ok(Self::OneConv(Box::new(load_conv2d_f32(
                wl,
                name,
                Conv2dConfig::new(dim, dim, (3, 3))
                    .with_padding((1, 1))
                    .with_bias(true),
            )?))),
            ResiConnection::ThreeConv => {
                let sub = wl.pp(name);
                let mid = dim / 4;
                Ok(Self::ThreeConv {
                    conv0: Box::new(load_conv2d_f32(
                        &sub,
                        "0",
                        Conv2dConfig::new(dim, mid, (3, 3))
                            .with_padding((1, 1))
                            .with_bias(true),
                    )?),
                    conv2: Box::new(load_conv2d_f32(
                        &sub,
                        "2",
                        Conv2dConfig::new(mid, mid, (1, 1)).with_bias(true),
                    )?),
                    conv4: Box::new(load_conv2d_f32(
                        &sub,
                        "4",
                        Conv2dConfig::new(mid, dim, (3, 3))
                            .with_padding((1, 1))
                            .with_bias(true),
                    )?),
                })
            }
        }
    }

    pub fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> Result<Tensor> {
        match self {
            Self::OneConv(c) => c.forward(ctx, x_nchw),
            Self::ThreeConv {
                conv0,
                conv2,
                conv4,
            } => {
                let h = conv0.forward(ctx, x_nchw)?;
                let h = apply_leaky_relu(ctx, &h, 0.2)?;
                let h = conv2.forward(ctx, &h)?;
                let h = apply_leaky_relu(ctx, &h, 0.2)?;
                conv4.forward(ctx, &h)
            }
        }
    }
}

/// One Residual Group (`layers.{rg_idx}`).
#[derive(Debug, Clone)]
pub struct ResidualGroup {
    pub blocks: Vec<DatBlock>,
    pub conv: ResiConv,
    pub dim: usize,
}

impl ResidualGroup {
    pub fn from_loader(wl: &WeightLoader, cfg: &Dat2Config, rg_idx: usize) -> Result<Self> {
        let depth = cfg.depth[rg_idx];
        let mut blocks = Vec::with_capacity(depth);
        for b_idx in 0..depth {
            blocks.push(DatBlock::from_loader(
                &wl.pp(format!("blocks.{b_idx}")),
                cfg,
                rg_idx,
                b_idx,
            )?);
        }
        let conv = ResiConv::from_loader(wl, "conv", cfg.embed_dim, cfg.resi_connection)?;
        Ok(Self {
            blocks,
            conv,
            dim: cfg.embed_dim,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let b = x.dim(0)?;
        let c = self.dim;
        ctx.scoped_out([b, h * w, c], DType::F32, |s, dst| {
            let mut cur = x.clone();
            for blk in &self.blocks {
                s.check_cancelled()?;
                cur = blk.forward(s, &cur, h, w)?;
            }
            let conv_blc = s.scoped_out([b, h * w, c], DType::F32, |s2, dst_conv| {
                let nchw_t = blc_to_nchw_tensor(s2, &cur, h, w)?;
                let out_nchw = self.conv.forward(s2, &nchw_t)?;
                let blc_t = nchw_to_blc_tensor(s2, &out_nchw)?;
                nn::copy_into(s2, &blc_t, dst_conv)
            })?;
            let mut res = x.contiguous(s)?;
            nn::add_in_place(s, &mut res, &conv_blc)?;
            nn::copy_into(s, &res, dst)
        })
    }
}

/// Reconstruction head (`PixelShuffle` or `PixelShuffleDirect`).
#[derive(Debug, Clone)]
pub enum UpsampleHead {
    PixelShuffle {
        conv_before_upsample: Box<nn::Conv2d>,
        stages: Vec<(nn::Conv2d, usize)>,
        conv_last: Box<nn::Conv2d>,
    },
    PixelShuffleDirect {
        upsample_conv: Box<nn::Conv2d>,
        scale: usize,
    },
}

impl UpsampleHead {
    pub fn from_loader(wl: &WeightLoader, cfg: &Dat2Config) -> Result<Self> {
        match cfg.upsampler {
            Upsampler::PixelShuffle => {
                let nf = cfg.num_feat;
                let conv_before_upsample = Box::new(load_conv2d_f32(
                    wl,
                    "conv_before_upsample.0",
                    Conv2dConfig::new(cfg.embed_dim, nf, (3, 3))
                        .with_padding((1, 1))
                        .with_bias(true),
                )?);
                let up_wl = wl.pp("upsample");
                let mut stages = Vec::new();
                if cfg.scale.is_power_of_two() {
                    let num_stages = cfg.scale.trailing_zeros() as usize;
                    for k in 0..num_stages {
                        let conv = load_conv2d_f32(
                            &up_wl,
                            &format!("{}", k * 2),
                            Conv2dConfig::new(nf, 4 * nf, (3, 3))
                                .with_padding((1, 1))
                                .with_bias(true),
                        )?;
                        stages.push((conv, 2));
                    }
                } else if cfg.scale == 3 {
                    let conv = load_conv2d_f32(
                        &up_wl,
                        "0",
                        Conv2dConfig::new(nf, 9 * nf, (3, 3))
                            .with_padding((1, 1))
                            .with_bias(true),
                    )?;
                    stages.push((conv, 3));
                } else {
                    return Err(Error::Config(format!(
                        "DAT2 PixelShuffle unsupported scale {}",
                        cfg.scale
                    )));
                }
                let conv_last = Box::new(load_conv2d_f32(
                    wl,
                    "conv_last",
                    Conv2dConfig::new(nf, cfg.in_chans, (3, 3))
                        .with_padding((1, 1))
                        .with_bias(true),
                )?);
                Ok(Self::PixelShuffle {
                    conv_before_upsample,
                    stages,
                    conv_last,
                })
            }
            Upsampler::PixelShuffleDirect => {
                let out_c = cfg.scale * cfg.scale * cfg.in_chans;
                let upsample_conv = Box::new(load_conv2d_f32(
                    wl,
                    "upsample.0",
                    Conv2dConfig::new(cfg.embed_dim, out_c, (3, 3))
                        .with_padding((1, 1))
                        .with_bias(true),
                )?);
                Ok(Self::PixelShuffleDirect {
                    upsample_conv,
                    scale: cfg.scale,
                })
            }
        }
    }

    pub fn forward(&self, ctx: &StepCtx, x_nchw: &Tensor) -> Result<Tensor> {
        match self {
            Self::PixelShuffle {
                conv_before_upsample,
                stages,
                conv_last,
            } => {
                let [b, _, h_in, w_in] = [
                    x_nchw.dim(0)?,
                    x_nchw.dim(1)?,
                    x_nchw.dim(2)?,
                    x_nchw.dim(3)?,
                ];
                let scale: usize = stages.iter().map(|(_, f)| *f).product();
                let out_c = conv_last.config.out_channels;
                ctx.scoped_out([b, out_c, h_in * scale, w_in * scale], DType::F32, |s, dst| {
                    let mut h = conv_before_upsample.forward(s, x_nchw)?;
                    h = apply_leaky_relu(s, &h, 0.01)?;
                    for (conv, factor) in stages {
                        let sh = h.dim(2)? * *factor;
                        let sw = h.dim(3)? * *factor;
                        let out_ch = conv.config.out_channels / (*factor * *factor);
                        h = s.scoped_out([b, out_ch, sh, sw], DType::F32, |s2, dst_st| {
                            let c_out = conv.forward(s2, &h)?;
                            if s2.engine().is_dry_run() {
                                let _ = c_out;
                                return Ok(());
                            }
                            let ps = nn::pixel_shuffle_2d(s2, &c_out, *factor)?;
                            nn::copy_into(s2, &ps, dst_st)
                        })?;
                    }
                    let out = conv_last.forward(s, &h)?;
                    nn::copy_into(s, &out, dst)
                })
            }
            Self::PixelShuffleDirect {
                upsample_conv,
                scale,
            } => {
                let [b, _, h_in, w_in] = [
                    x_nchw.dim(0)?,
                    x_nchw.dim(1)?,
                    x_nchw.dim(2)?,
                    x_nchw.dim(3)?,
                ];
                let out_c = upsample_conv.config.out_channels / (*scale * *scale);
                ctx.scoped_out([b, out_c, h_in * *scale, w_in * *scale], DType::F32, |s, dst| {
                    let h = upsample_conv.forward(s, x_nchw)?;
                    if s.engine().is_dry_run() {
                        let _ = h;
                        return Ok(());
                    }
                    let ps = nn::pixel_shuffle_2d(s, &h, *scale)?;
                    nn::copy_into(s, &ps, dst)
                })
            }
        }
    }
}

// ============================================================================
// Top-Level Dat2Model
// ============================================================================

#[derive(Debug, Clone)]
struct Dat2Inner {
    conv_first: nn::Conv2d,
    before_rg_norm: nn::LayerNorm,
    layers: Vec<ResidualGroup>,
    norm: nn::LayerNorm,
    conv_after_body: ResiConv,
    upsample_head: UpsampleHead,
}

/// Complete strict-FP32 DAT2 super-resolution model on `strassen::v1`.
#[derive(Debug, Clone)]
pub struct Dat2Model {
    config: Dat2Config,
    inner: PinnedModule<Box<Dat2Inner>>,
    is_synthetic: bool,
}

impl Dat2Model {
    /// Construct and register all FP32 weights for `config` via `strassen::v1::weights::WeightLoader`.
    pub fn from_loader(wl: &WeightLoader, config: Dat2Config) -> Result<Self> {
        config.validate()?;
        let dim = config.embed_dim;
        let inner = wl.pinned_group("upscale_dat2", |g| {
            let conv_first = load_conv2d_f32(
                g,
                "conv_first",
                Conv2dConfig::new(config.in_chans, dim, (3, 3))
                    .with_padding((1, 1))
                    .with_bias(true),
            )?;
            let before_rg_norm = load_layer_norm_f32(g, "before_RG.1", dim, LAYER_NORM_EPS)?;

            let mut layers = Vec::with_capacity(config.num_layers());
            for rg_idx in 0..config.num_layers() {
                layers.push(ResidualGroup::from_loader(
                    &g.pp(format!("layers.{rg_idx}")),
                    &config,
                    rg_idx,
                )?);
            }

            let norm = load_layer_norm_f32(g, "norm", dim, LAYER_NORM_EPS)?;
            let conv_after_body =
                ResiConv::from_loader(g, "conv_after_body", dim, config.resi_connection)?;
            let upsample_head = UpsampleHead::from_loader(g, &config)?;

            Ok(Box::new(Dat2Inner {
                conv_first,
                before_rg_norm,
                layers,
                norm,
                conv_after_body,
                upsample_head,
            }))
        })?;

        Ok(Self {
            config,
            inner,
            is_synthetic: wl.synthetic_seed().is_some(),
        })
    }

    #[inline]
    pub fn config(&self) -> &Dat2Config {
        &self.config
    }

    fn verify_rpe_biases_inner(&self, m: &Dat2Inner, ctx: &StepCtx) -> Result<()> {
        if self.is_synthetic {
            return Ok(());
        }
        let first_block = m
            .layers
            .first()
            .and_then(|rg| rg.blocks.first())
            .ok_or_else(|| Error::Config("DAT2 model has no layers.0.blocks.0".into()))?;
        let DatAttention::Spatial(ref spatial) = first_block.attn else {
            return Err(Error::Config(
                "DAT2 layers.0.blocks.0 must be a DSTB spatial attention block".into(),
            ));
        };
        let vals = ctx.to_host_f32(spatial.attns[0].rpe_biases.as_tensor())?;
        if vals.len() < 2 {
            return Err(Error::Config(
                "DAT2 rpe_biases buffer has fewer than 2 elements".into(),
            ));
        }
        let last = [vals[vals.len() - 2], vals[vals.len() - 1]];
        self.config.verify_rpe_biases_last(last)
    }

    /// Strictly verify stored `layers.0.blocks.0.attn.attns.0.rpe_biases[-1] + 1 == split_size`
    /// (matching `upscale_models/model.py::UpscaleNetwork._check`).
    ///
    /// Returns `Ok(())` immediately for synthetic test models (whose buffers are RNG-synthesized).
    pub fn verify_rpe_biases(&self, ctx: &StepCtx) -> Result<()> {
        self.inner
            .with_pinned(ctx, |m| self.verify_rpe_biases_inner(m, ctx))
    }

    fn channel_mean(&self) -> Vec<f32> {
        if self.config.in_chans == 3 {
            DAT_RGB_MEAN.to_vec()
        } else {
            vec![0.0f32; self.config.in_chans]
        }
    }

    fn guard_runtime_ctx(&self, ctx: &StepCtx) -> Result<()> {
        ctx.check_cancelled()
    }

    /// Execute the core strict-FP32 network body on already mean/range-normalized `[B, C, H, W]`.
    fn forward_normalized_inner(
        &self,
        m: &Dat2Inner,
        ctx: &StepCtx,
        x_in: &Tensor,
    ) -> Result<Tensor> {
        let [b, c, h, w] = [x_in.dim(0)?, x_in.dim(1)?, x_in.dim(2)?, x_in.dim(3)?];
        let scale = self.config.scale;
        ctx.scoped_out([b, c, h * scale, w * scale], DType::F32, |s, dst| {
            // 1. Shallow feature extraction
            let feat = m.conv_first.forward(s, x_in)?;

            // 2. Deep feature extraction
            let mut deep = s.scoped_out(feat.dim_vec(), DType::F32, |s2, dst_deep| {
                let feat_blc = nchw_to_blc_tensor(s2, &feat)?;
                let mut body = m.before_rg_norm.forward(s2, &feat_blc)?;
                for rg in &m.layers {
                    s2.check_cancelled()?;
                    body = rg.forward(s2, &body, h, w)?;
                }
                body = m.norm.forward(s2, &body)?;
                let body_nchw = blc_to_nchw_tensor(s2, &body, h, w)?;
                let after = m.conv_after_body.forward(s2, &body_nchw)?;
                nn::copy_into(s2, &after, dst_deep)
            })?;
            nn::add_in_place(s, &mut deep, &feat)?;

            // 3. Reconstruction head
            let out_t = m.upsample_head.forward(s, &deep)?;
            nn::copy_into(s, &out_t, dst)
        })
    }

    /// Single-tile strict-FP32 forward pass on `[B, C, H, W]` -> `[B, C, H * scale, W * scale]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.guard_runtime_ctx(ctx)?;
        x.validate_live()?;
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "Dat2Model::forward expects 4D [B, C, H, W] input, got {:?}",
                x.shape()
            )));
        }
        if x.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "Dat2Model requires strict FP32 input tensor, got {}",
                x.dtype()
            )));
        }
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if b == 0 || c != self.config.in_chans || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "Dat2Model::forward invalid shape {:?} (expected non-empty batch/spatial and in_chans={})",
                x.shape(),
                self.config.in_chans
            )));
        }

        self.inner.with_pinned(ctx, |m| {
            if ctx.engine().is_dry_run() {
                return self.forward_normalized_inner(m, ctx, x);
            }
            self.verify_rpe_biases_inner(m, ctx)?;

            let mean = self.channel_mean();
            let img_range = self.config.img_range;
            let hw = h * w;
            let mut x_norm = ctx.to_host_f32(&nn::contiguous(ctx, x)?)?;
            for bi in 0..b {
                for ci in 0..c {
                    let m_c = mean[ci];
                    let slice = &mut x_norm[(bi * c + ci) * hw..(bi * c + ci + 1) * hw];
                    for v in slice.iter_mut() {
                        *v = (*v - m_c) * img_range;
                    }
                }
            }
            let scale = self.config.scale;
            let out_vals = ctx.scope(|s| {
                let x_in = s.from_host_f32(&x_norm, [b, c, h, w])?;
                let out_t = self.forward_normalized_inner(m, s, &x_in)?;
                s.to_host_f32(&out_t)
            })?;
            let oh = h * scale;
            let ow = w * scale;
            let ohw = oh * ow;
            let inv_range = 1.0 / img_range;
            let mut denorm = out_vals;
            for bi in 0..b {
                for ci in 0..c {
                    let m_c = mean[ci];
                    let slice = &mut denorm[(bi * c + ci) * ohw..(bi * c + ci + 1) * ohw];
                    for v in slice.iter_mut() {
                        *v = *v * inv_range + m_c;
                    }
                }
            }
            ctx.from_host_f32(&denorm, [b, c, oh, ow])
        })
    }

    /// Overlap-tiled FP32 forward pass using canonical `TILE=512, OVERLAP=32, ALIGN=32` +
    /// min-16 replicate padding (`upscale_models/model.py::_tiled`).
    pub fn forward_tiled(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_tiled_with(ctx, x, TILE, OVERLAP, ALIGN)
    }

    /// Overlap-tiled FP32 forward pass with explicit `(tile, overlap, align)` settings.
    pub fn forward_tiled_with(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        tile: usize,
        overlap: usize,
        align: usize,
    ) -> Result<Tensor> {
        self.guard_runtime_ctx(ctx)?;
        x.validate_live()?;
        if x.ndim() != 4 || x.dim(0)? != 1 {
            return Err(Error::Config(format!(
                "Dat2Model::forward_tiled expects [1, C, H, W], got {:?}",
                x.shape()
            )));
        }
        if x.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "Dat2Model::forward_tiled requires strict FP32 input, got {}",
                x.dtype()
            )));
        }
        let [_, c, orig_h, orig_w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if c != self.config.in_chans || orig_h == 0 || orig_w == 0 {
            return Err(Error::Config(format!(
                "Dat2Model::forward_tiled invalid shape {:?} (expected in_chans={})",
                x.shape(),
                self.config.in_chans
            )));
        }

        let raw = ctx.to_host_f32(&nn::contiguous(ctx, x)?)?;
        let out = self.forward_host_tiles(ctx, &raw, orig_h, orig_w, tile, overlap, align, || {})?;
        let scale = self.config.scale;
        ctx.from_host_f32(&out, [1, c, orig_h * scale, orig_w * scale])
    }

    /// Share normalization, padded geometry, overlap accumulation and final crop
    /// without uploading an entire source image for a host-driven tile request.
    #[allow(clippy::too_many_arguments)]
    fn forward_host_tiles(
        &self, ctx: &StepCtx, raw: &[f32], orig_h: usize, orig_w: usize,
        tile: usize, overlap: usize, align: usize, mut on_tile: impl FnMut(),
    ) -> Result<Vec<f32>> {
        self.guard_runtime_ctx(ctx)?;
        self.verify_rpe_biases(ctx)?;
        if tile <= overlap || align == 0 {
            return Err(Error::Config(format!(
                "Dat2Model::forward_tiled_with requires tile ({tile}) > overlap ({overlap}) and align ({align}) > 0"
            )));
        }
        let c = self.config.in_chans;
        let (padded, h, w) = replicate_pad_min16(raw, c, orig_h, orig_w)?;
        let scale = self.config.scale;
        let full_oh = h * scale;
        let full_ow = w * scale;
        let mean = self.channel_mean();
        let img_range = self.config.img_range;
        let inv_range = 1.0 / img_range;

        let run_tile = |m: &Dat2Inner,
                        s: &StepCtx,
                        mut tile_buf: Vec<f32>,
                        th: usize,
                        tw: usize|
         -> Result<Vec<f32>> {
            let thw = th * tw;
            for ci in 0..c {
                let m_c = mean[ci];
                for v in &mut tile_buf[ci * thw..(ci + 1) * thw] {
                    *v = (*v - m_c) * img_range;
                }
            }
            let mut out = s.scope(|sc| {
                let tile_t = sc.from_host_f32(&tile_buf, [1, c, th, tw])?;
                let made_t = self.forward_normalized_inner(m, sc, &tile_t)?;
                sc.to_host_f32(&made_t)
            })?;
            let tohw = (th * scale) * (tw * scale);
            for ci in 0..c {
                let m_c = mean[ci];
                for v in &mut out[ci * tohw..(ci + 1) * tohw] {
                    *v = *v * inv_range + m_c;
                }
            }
            Ok(out)
        };

        let blended = self.inner.with_pinned(ctx, |m| {
            if h <= tile && w <= tile {
                let result = run_tile(m, ctx, padded, h, w)?;
                on_tile();
                Ok(result)
            } else {
                let rows = plan_tiles_with(h, tile, overlap, align);
                let cols = plan_tiles_with(w, tile, overlap, align);
                let th = rows.tile_size;
                let tw = cols.tile_size;
                let mut acc = vec![0.0f64; c * full_oh * full_ow];
                let mut weight_sum = vec![0.0f64; full_oh * full_ow];

                for &top in &rows.origins {
                    for &left in &cols.origins {
                        ctx.check_cancelled()?;
                        let mut tile_buf = vec![0.0f32; c * th * tw];
                        for ci in 0..c {
                            let src_plane = &padded[ci * h * w..(ci + 1) * h * w];
                            let dst_plane = &mut tile_buf[ci * th * tw..(ci + 1) * th * tw];
                            for r in 0..th {
                                let s_off = (top + r) * w + left;
                                let d_off = r * tw;
                                dst_plane[d_off..d_off + tw]
                                    .copy_from_slice(&src_plane[s_off..s_off + tw]);
                            }
                        }

                        let tile_out = run_tile(m, ctx, tile_buf, th, tw)?;

                        let toh = th * scale;
                        let tow = tw * scale;
                        let ramp = linear_ramp_with_overlap(
                            toh,
                            tow,
                            top > 0,
                            left > 0,
                            top + th < h,
                            left + tw < w,
                            scale,
                            overlap,
                        );
                        let oy0 = top * scale;
                        let ox0 = left * scale;
                        for r in 0..toh {
                            for col in 0..tow {
                                let rw = f64::from(ramp[r * tow + col]);
                                let g_idx = (oy0 + r) * full_ow + (ox0 + col);
                                weight_sum[g_idx] += rw;
                                for ci in 0..c {
                                    let t_val = f64::from(tile_out[(ci * toh + r) * tow + col]);
                                    acc[ci * full_oh * full_ow + g_idx] += t_val * rw;
                                }
                            }
                        }
                        on_tile();
                    }
                }

                let mut out = vec![0.0f32; c * full_oh * full_ow];
                for ci in 0..c {
                    for idx in 0..(full_oh * full_ow) {
                        out[ci * full_oh * full_ow + idx] =
                            (acc[ci * full_oh * full_ow + idx] / weight_sum[idx]) as f32;
                    }
                }
                Ok(out)
            }
        })?;

        // Crop back to [1, C, orig_h * scale, orig_w * scale].
        let crop_oh = orig_h * scale;
        let crop_ow = orig_w * scale;
        if crop_oh == full_oh && crop_ow == full_ow {
            return Ok(blended);
        }
        let mut cropped = vec![0.0f32; c * crop_oh * crop_ow];
        for ci in 0..c {
            let src_plane = &blended[ci * full_oh * full_ow..(ci + 1) * full_oh * full_ow];
            let dst_plane = &mut cropped[ci * crop_oh * crop_ow..(ci + 1) * crop_oh * crop_ow];
            for r in 0..crop_oh {
                dst_plane[r * crop_ow..(r + 1) * crop_ow]
                    .copy_from_slice(&src_plane[r * full_ow..r * full_ow + crop_ow]);
            }
        }
        Ok(cropped)
    }

    /// Upscale a single packed RGB8 image by `config.scale` using overlap-tiled FP32 DAT2.
    pub fn upscale_rgb8_tiled(&self, ctx: &StepCtx, input: &RgbImage) -> Result<RgbImage> {
        self.upscale_with_progress(ctx, input, TILE, OVERLAP, ALIGN, || {})
    }

    pub(crate) fn upscale_with_progress(
        &self, ctx: &StepCtx, input: &RgbImage, tile: usize, overlap: usize, align: usize,
        on_tile: impl FnMut(),
    ) -> Result<RgbImage> {
        if self.config.in_chans != 3 {
            return Err(Error::Config(format!(
                "upscale_rgb8_tiled requires 3-channel DAT2 model, got in_chans={}",
                self.config.in_chans
            )));
        }
        let nchw = rgb8_to_nchw_f32(&input.data, input.width, input.height)?;
        let out_nchw = self.forward_host_tiles(
            ctx, &nchw, input.height, input.width, tile, overlap, align, on_tile,
        )?;
        let out_w = input.width * self.config.scale;
        let out_h = input.height * self.config.scale;
        let rgb = nchw_f32_to_rgb8(&out_nchw, out_w, out_h)?;
        RgbImage::new(out_w, out_h, rgb)
    }

    /// End-to-end `upscale_image` pipeline: multi-pass tiled DAT2 + Lanczos-3 final resize +
    /// alpha channel pass-through (`upscale_models/__init__.py`).
    pub fn upscale_rgba(
        &self,
        ctx: &StepCtx,
        input: &RgbaImage,
        resolution: Resolution,
    ) -> Result<UpscaleOutput> {
        upscale_rgba_with_fn(input, resolution, self.config.scale, |rgb| {
            ctx.check_cancelled()?;
            self.upscale_rgb8_tiled(ctx, rgb)
        })
    }
}
