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

use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::{self, Conv2dConfig};
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightTensor};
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
#[inline]
pub(crate) fn gelu_erf_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    let y = 0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2));
    y as f32
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    (1.0 / (1.0 + (-f64::from(x)).exp())) as f32
}

#[inline]
fn leaky_relu_f32(x: f32, slope: f32) -> f32 {
    if x >= 0.0 { x } else { x * slope }
}

fn apply_unary_f32(ctx: &StepCtx, x: &Tensor, f: impl Fn(f32) -> f32) -> Result<Tensor> {
    let vals = ctx.to_host_f32(x)?;
    let out: Vec<f32> = vals.into_iter().map(f).collect();
    ctx.from_host_f32(&out, x.dim_vec())
}

fn apply_relu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    apply_unary_f32(ctx, x, |v| v.max(0.0))
}

fn apply_gelu_erf(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    apply_unary_f32(ctx, x, gelu_erf_f32)
}

fn apply_leaky_relu(ctx: &StepCtx, x: &Tensor, slope: f32) -> Result<Tensor> {
    apply_unary_f32(ctx, x, |v| leaky_relu_f32(v, slope))
}

fn adaptive_avg_pool2d_1x1(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    let hw = h * w;
    let inv_hw = 1.0 / (hw as f64);
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; b * c];
    for bi in 0..b {
        for ci in 0..c {
            let plane = &vals[((bi * c + ci) * hw)..((bi * c + ci + 1) * hw)];
            let sum: f64 = plane.iter().map(|&v| f64::from(v)).sum();
            out[bi * c + ci] = (sum * inv_hw) as f32;
        }
    }
    ctx.from_host_f32(&out, [b, c, 1, 1])
}

/// Rearrange `[B, C, H, W]` -> `[B, H*W, C]`.
fn nchw_to_blc(vals: &[f32], b: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let l = h * w;
    let mut out = vec![0.0f32; b * l * c];
    for bi in 0..b {
        for ci in 0..c {
            let src = &vals[((bi * c + ci) * l)..((bi * c + ci + 1) * l)];
            for pos in 0..l {
                out[(bi * l + pos) * c + ci] = src[pos];
            }
        }
    }
    out
}

/// Rearrange `[B, H*W, C]` -> `[B, C, H, W]`.
fn blc_to_nchw(vals: &[f32], b: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let l = h * w;
    let mut out = vec![0.0f32; b * c * l];
    for bi in 0..b {
        for pos in 0..l {
            let src = &vals[((bi * l + pos) * c)..((bi * l + pos + 1) * c)];
            for ci in 0..c {
                out[(bi * c + ci) * l + pos] = src[ci];
            }
        }
    }
    out
}

/// Exact `nn.PixelShuffle(r)`: `[B, C * r * r, H, W]` -> `[B, C, H * r, W * r]`.
fn pixel_shuffle_2d(ctx: &StepCtx, x: &Tensor, r: usize) -> Result<Tensor> {
    if r == 1 {
        return Ok(x.clone());
    }
    let [b, c_in, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    let r2 = r * r;
    if !c_in.is_multiple_of(r2) {
        return Err(Error::Config(format!(
            "PixelShuffle({r}): input channels {c_in} not divisible by {r2}"
        )));
    }
    let c_out = c_in / r2;
    let out_h = h * r;
    let out_w = w * r;
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; b * c_out * out_h * out_w];
    for bi in 0..b {
        for oc in 0..c_out {
            for ry in 0..r {
                for rx in 0..r {
                    let ic = (oc * r + ry) * r + rx;
                    let src = &vals[((bi * c_in + ic) * h * w)..((bi * c_in + ic + 1) * h * w)];
                    let dst_base = (bi * c_out + oc) * out_h * out_w;
                    for y in 0..h {
                        let dy = y * r + ry;
                        for x_i in 0..w {
                            let dx = x_i * r + rx;
                            out[dst_base + dy * out_w + dx] = src[y * w + x_i];
                        }
                    }
                }
            }
        }
    }
    ctx.from_host_f32(&out, [b, c_out, out_h, out_w])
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
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if c != self.channels {
            return Err(Error::Config(format!(
                "BatchNorm2d {:?}: input channels {c} != configured {}",
                self.weight.key, self.channels
            )));
        }
        let gamma = ctx.to_host_f32(self.weight.as_tensor())?;
        let beta = ctx.to_host_f32(self.bias.as_tensor())?;
        let mean = ctx.to_host_f32(self.running_mean.as_tensor())?;
        let var = ctx.to_host_f32(self.running_var.as_tensor())?;

        // Algebraically fold per-channel eval affine parameters in f64 for FP32 precision.
        let mut scale = vec![0.0f64; c];
        let mut shift = vec![0.0f64; c];
        for ci in 0..c {
            let rv = var[ci];
            if !self.is_synthetic && (!rv.is_finite() || rv < 0.0) {
                return Err(Error::Weights(format!(
                    "BatchNorm2d {:?} channel {ci} has invalid negative/non-finite running_var {rv}",
                    self.running_var.key
                )));
            }
            let safe_var = if self.is_synthetic { rv.abs() } else { rv };
            let s = f64::from(gamma[ci]) / (f64::from(safe_var) + f64::from(self.eps)).sqrt();
            scale[ci] = s;
            shift[ci] = f64::from(beta[ci]) - f64::from(mean[ci]) * s;
        }

        let x_vals = ctx.to_host_f32(x)?;
        let hw = h * w;
        let mut out = vec![0.0f32; x_vals.len()];
        for bi in 0..b {
            for ci in 0..c {
                let s = scale[ci];
                let sh = shift[ci];
                let start = (bi * c + ci) * hw;
                let end = start + hw;
                for i in start..end {
                    out[i] = (f64::from(x_vals[i]) * s + sh) as f32;
                }
            }
        }
        ctx.from_host_f32(&out, [b, c, h, w])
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
        })
    }

    /// Execute windowed spatial multi-head attention over `[B, H, W, C_branch]` Q/K/V slices.
    #[allow(clippy::too_many_arguments)]
    fn forward_windows(
        &self,
        ctx: &StepCtx,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        h: usize,
        w: usize,
        shift_mask: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let c = self.dim;
        let nh = self.num_heads;
        let hd = c / nh;
        let h_sp = self.h_sp;
        let w_sp = self.w_sp;
        if !h.is_multiple_of(h_sp) || !w.is_multiple_of(w_sp) {
            return Err(Error::Config(format!(
                "SpatialAttention: padded spatial size ({h}, {w}) must be divisible by window ({h_sp}, {w_sp})"
            )));
        }
        let win_n = h_sp * w_sp;
        let n_wy = h / h_sp;
        let n_wx = w / w_sp;

        // Precompute DynamicPosBias table gathered via canonical relative_position_index -> [nh, win_n, win_n].
        let rpe_in = build_rpe_biases(h_sp, w_sp);
        let num_rpe = (2 * h_sp - 1) * (2 * w_sp - 1);
        let pos_vals = ctx.scope(|s| {
            let biases_t = s.from_host_f32(&rpe_in, [num_rpe, 2])?;
            let pos_t = self.pos.forward(s, &biases_t)?;
            s.to_host_f32(&pos_t)
        })?;
        let rel_idx = build_relative_position_index(h_sp, w_sp);
        let mut rpb = vec![0.0f32; nh * win_n * win_n];
        for i in 0..win_n {
            for j in 0..win_n {
                let r_i = rel_idx[i * win_n + j];
                for head in 0..nh {
                    rpb[(head * win_n + i) * win_n + j] = pos_vals[r_i * nh + head];
                }
            }
        }

        let mut out = vec![0.0f32; b * h * w * c];
        let mut q_win = vec![0.0f32; win_n * c];
        let mut k_win = vec![0.0f32; win_n * c];
        let mut v_win = vec![0.0f32; win_n * c];
        let mut scores = vec![0.0f64; win_n];

        for bi in 0..b {
            let b_off = bi * h * w * c;
            for wy in 0..n_wy {
                for wx in 0..n_wx {
                    let w_idx = wy * n_wx + wx;
                    for ly in 0..h_sp {
                        let gy = wy * h_sp + ly;
                        for lx in 0..w_sp {
                            let gx = wx * w_sp + lx;
                            let tok = ly * w_sp + lx;
                            let src_off = b_off + (gy * w + gx) * c;
                            let dst_off = tok * c;
                            q_win[dst_off..dst_off + c].copy_from_slice(&q[src_off..src_off + c]);
                            k_win[dst_off..dst_off + c].copy_from_slice(&k[src_off..src_off + c]);
                            v_win[dst_off..dst_off + c].copy_from_slice(&v[src_off..src_off + c]);
                        }
                    }

                    let win_mask = shift_mask.map(|m| {
                        let base = w_idx * win_n * win_n;
                        &m[base..base + win_n * win_n]
                    });

                    for head in 0..nh {
                        let h_off = head * hd;
                        let rpb_head = &rpb[head * win_n * win_n..(head + 1) * win_n * win_n];
                        for i in 0..win_n {
                            let qi = &q_win[i * c + h_off..i * c + h_off + hd];
                            let mut max_s = f64::NEG_INFINITY;
                            for j in 0..win_n {
                                let kj = &k_win[j * c + h_off..j * c + h_off + hd];
                                let mut dot = 0.0f64;
                                for d in 0..hd {
                                    dot += f64::from(qi[d]) * f64::from(kj[d]);
                                }
                                let mut s_val = dot * f64::from(self.scale)
                                    + f64::from(rpb_head[i * win_n + j]);
                                if let Some(wm) = win_mask {
                                    s_val += f64::from(wm[i * win_n + j]);
                                }
                                scores[j] = s_val;
                                if s_val > max_s {
                                    max_s = s_val;
                                }
                            }
                            let mut sum_exp = 0.0f64;
                            for s_val in &mut scores {
                                *s_val = (*s_val - max_s).exp();
                                sum_exp += *s_val;
                            }
                            let inv_sum = 1.0 / sum_exp;

                            let ly = i / w_sp;
                            let lx = i % w_sp;
                            let gy = wy * h_sp + ly;
                            let gx = wx * w_sp + lx;
                            let out_slot =
                                &mut out[b_off + (gy * w + gx) * c + h_off..b_off + (gy * w + gx) * c + h_off + hd];
                            for d in 0..hd {
                                let mut acc = 0.0f64;
                                for j in 0..win_n {
                                    acc += (scores[j] * inv_sum)
                                        * f64::from(v_win[j * c + h_off + d]);
                                }
                                out_slot[d] = acc as f32;
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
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

        let qkv_t = self.qkv.forward(ctx, x)?;
        let qkv_vals = ctx.to_host_f32(&qkv_t)?;

        // Extract unpadded V [B, C, H, W] for dwconv branch.
        let mut v_unpadded = vec![0.0f32; b * c * l];
        for bi in 0..b {
            for pos in 0..l {
                let src = &qkv_vals[((bi * l + pos) * 3 + 2) * c..((bi * l + pos) * 3 + 3) * c];
                for ci in 0..c {
                    v_unpadded[(bi * c + ci) * l + pos] = src[ci];
                }
            }
        }
        let v_tensor = ctx.from_host_f32(&v_unpadded, [b, c, h, w])?;

        // Pad Q/K/V on bottom & right to a multiple of max(split_size).
        let max_sp = self.split_size.0.max(self.split_size.1);
        let pad_b = (max_sp - h % max_sp) % max_sp;
        let pad_r = (max_sp - w % max_sp) % max_sp;
        let ph = h + pad_b;
        let pw = w + pad_r;

        let mut q0 = vec![0.0f32; b * ph * pw * half_c];
        let mut k0 = vec![0.0f32; b * ph * pw * half_c];
        let mut v0 = vec![0.0f32; b * ph * pw * half_c];
        let mut q1 = vec![0.0f32; b * ph * pw * half_c];
        let mut k1 = vec![0.0f32; b * ph * pw * half_c];
        let mut v1 = vec![0.0f32; b * ph * pw * half_c];

        for bi in 0..b {
            for y in 0..h {
                for x_i in 0..w {
                    let pos = y * w + x_i;
                    let src_base = (bi * l + pos) * 3 * c;
                    let dst_base = ((bi * ph + y) * pw + x_i) * half_c;
                    q0[dst_base..dst_base + half_c]
                        .copy_from_slice(&qkv_vals[src_base..src_base + half_c]);
                    q1[dst_base..dst_base + half_c]
                        .copy_from_slice(&qkv_vals[src_base + half_c..src_base + c]);
                    k0[dst_base..dst_base + half_c]
                        .copy_from_slice(&qkv_vals[src_base + c..src_base + c + half_c]);
                    k1[dst_base..dst_base + half_c]
                        .copy_from_slice(&qkv_vals[src_base + c + half_c..src_base + 2 * c]);
                    v0[dst_base..dst_base + half_c]
                        .copy_from_slice(&qkv_vals[src_base + 2 * c..src_base + 2 * c + half_c]);
                    v1[dst_base..dst_base + half_c]
                        .copy_from_slice(&qkv_vals[src_base + 2 * c + half_c..src_base + 3 * c]);
                }
            }
        }

        let (out0, out1) = if self.is_shifted {
            let (sh0, sw0) = self.shift_size;
            let (sh1, sw1) = (sw0, sh0);
            let q0_r = roll_bhwc(&q0, b, ph, pw, half_c, -(sh0 as isize), -(sw0 as isize));
            let k0_r = roll_bhwc(&k0, b, ph, pw, half_c, -(sh0 as isize), -(sw0 as isize));
            let v0_r = roll_bhwc(&v0, b, ph, pw, half_c, -(sh0 as isize), -(sw0 as isize));
            let q1_r = roll_bhwc(&q1, b, ph, pw, half_c, -(sh1 as isize), -(sw1 as isize));
            let k1_r = roll_bhwc(&k1, b, ph, pw, half_c, -(sh1 as isize), -(sw1 as isize));
            let v1_r = roll_bhwc(&v1, b, ph, pw, half_c, -(sh1 as isize), -(sw1 as isize));

            let mask0 = calculate_shift_mask(ph, pw, self.split_size.0, self.split_size.1, sh0, sw0);
            let mask1 = calculate_shift_mask(ph, pw, self.split_size.1, self.split_size.0, sh1, sw1);

            let y0_s = self.attns[0].forward_windows(ctx, &q0_r, &k0_r, &v0_r, b, ph, pw, Some(&mask0))?;
            let y1_s = self.attns[1].forward_windows(ctx, &q1_r, &k1_r, &v1_r, b, ph, pw, Some(&mask1))?;

            (
                roll_bhwc(&y0_s, b, ph, pw, half_c, sh0 as isize, sw0 as isize),
                roll_bhwc(&y1_s, b, ph, pw, half_c, sh1 as isize, sw1 as isize),
            )
        } else {
            let y0 = self.attns[0].forward_windows(ctx, &q0, &k0, &v0, b, ph, pw, None)?;
            let y1 = self.attns[1].forward_windows(ctx, &q1, &k1, &v1, b, ph, pw, None)?;
            (y0, y1)
        };

        // Crop to [:H, :W] and concatenate along channel axis -> [B, L, C].
        let mut attened_blc = vec![0.0f32; b * l * c];
        for bi in 0..b {
            for y in 0..h {
                for x_i in 0..w {
                    let src_off = ((bi * ph + y) * pw + x_i) * half_c;
                    let dst_off = (bi * l + y * w + x_i) * c;
                    attened_blc[dst_off..dst_off + half_c]
                        .copy_from_slice(&out0[src_off..src_off + half_c]);
                    attened_blc[dst_off + half_c..dst_off + c]
                        .copy_from_slice(&out1[src_off..src_off + half_c]);
                }
            }
        }

        // Convolution branch + AIM (DSTB order: C-Map from conv_x, S-Map from attened_x).
        let conv_x_t = self.aim.forward_dwconv(ctx, &v_tensor)?;
        let channel_map_t = self.aim.forward_channel_interaction(ctx, &conv_x_t)?;
        let attened_nchw = blc_to_nchw(&attened_blc, b, c, h, w);
        let attened_nchw_t = ctx.from_host_f32(&attened_nchw, [b, c, h, w])?;
        let spatial_map_t = self.aim.forward_spatial_interaction(ctx, &attened_nchw_t)?;

        let conv_x_vals = ctx.to_host_f32(&conv_x_t)?;
        let c_map_vals = ctx.to_host_f32(&channel_map_t)?; // [B, C, 1, 1]
        let s_map_vals = ctx.to_host_f32(&spatial_map_t)?; // [B, 1, H, W]

        let mut merged = vec![0.0f32; b * l * c];
        for bi in 0..b {
            for pos in 0..l {
                let s_gate = sigmoid_f32(s_map_vals[bi * l + pos]);
                let row_off = (bi * l + pos) * c;
                for ci in 0..c {
                    let c_gate = sigmoid_f32(c_map_vals[bi * c + ci]);
                    let a_val = attened_blc[row_off + ci] * c_gate;
                    let c_val = conv_x_vals[(bi * c + ci) * l + pos] * s_gate;
                    merged[row_off + ci] = a_val + c_val;
                }
            }
        }
        let merged_t = ctx.from_host_f32(&merged, [b, l, c])?;
        self.proj.forward(ctx, &merged_t)
    }
}

/// Cyclic 2D roll over `[B, H, W, C]` along `(H, W)`.
fn roll_bhwc(
    src: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    shift_h: isize,
    shift_w: isize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    let hi = h as isize;
    let wi = w as isize;
    for bi in 0..b {
        for y in 0..h {
            let dy = ((y as isize + shift_h).rem_euclid(hi)) as usize;
            for x in 0..w {
                let dx = ((x as isize + shift_w).rem_euclid(wi)) as usize;
                let s_off = ((bi * h + y) * w + x) * c;
                let d_off = ((bi * h + dy) * w + dx) * c;
                dst[d_off..d_off + c].copy_from_slice(&src[s_off..s_off + c]);
            }
        }
    }
    dst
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

        let qkv_t = self.qkv.forward(ctx, x)?;
        let qkv_vals = ctx.to_host_f32(&qkv_t)?;
        let temp_vals = ctx.to_host_f32(self.temperature.as_tensor())?;

        // Rearrange Q, K, V to [B, num_heads, head_dim, N] (which is identical to [B, C, N] for V!).
        let mut q = vec![0.0f32; b * c * n];
        let mut k = vec![0.0f32; b * c * n];
        let mut v = vec![0.0f32; b * c * n];
        for bi in 0..b {
            for pos in 0..n {
                let base = (bi * n + pos) * 3 * c;
                for ci in 0..c {
                    let dst = (bi * c + ci) * n + pos;
                    q[dst] = qkv_vals[base + ci];
                    k[dst] = qkv_vals[base + c + ci];
                    v[dst] = qkv_vals[base + 2 * c + ci];
                }
            }
        }
        let v_tensor = ctx.from_host_f32(&v, [b, c, h, w])?;

        // L2-normalize Q and K along N (dim=-1, eps=1e-12 matching torch.nn.functional.normalize).
        for row in q.chunks_exact_mut(n) {
            let norm = row
                .iter()
                .map(|&val| f64::from(val) * f64::from(val))
                .sum::<f64>()
                .sqrt()
                .max(L2_NORM_EPS);
            let inv = 1.0 / norm;
            for val in row.iter_mut() {
                *val = (f64::from(*val) * inv) as f32;
            }
        }
        for row in k.chunks_exact_mut(n) {
            let norm = row
                .iter()
                .map(|&val| f64::from(val) * f64::from(val))
                .sum::<f64>()
                .sqrt()
                .max(L2_NORM_EPS);
            let inv = 1.0 / norm;
            for val in row.iter_mut() {
                *val = (f64::from(*val) * inv) as f32;
            }
        }

        // Channel attention [B, num_heads, head_dim, head_dim] @ V -> [B, N, C].
        let mut attened_blc = vec![0.0f32; b * n * c];
        let mut attn_row = vec![0.0f64; hd];
        for bi in 0..b {
            for (head, &temp_val) in temp_vals.iter().enumerate().take(nh) {
                let t = f64::from(temp_val);
                let c_start = head * hd;
                for d1 in 0..hd {
                    let q_row = &q[(bi * c + c_start + d1) * n..(bi * c + c_start + d1 + 1) * n];
                    let mut max_s = f64::NEG_INFINITY;
                    for d2 in 0..hd {
                        let k_row = &k[(bi * c + c_start + d2) * n..(bi * c + c_start + d2 + 1) * n];
                        let mut dot = 0.0f64;
                        for pos in 0..n {
                            dot += f64::from(q_row[pos]) * f64::from(k_row[pos]);
                        }
                        let s = dot * t;
                        attn_row[d2] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for s in &mut attn_row {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    for s in &mut attn_row {
                        *s *= inv_sum;
                    }
                    for pos in 0..n {
                        let mut acc = 0.0f64;
                        for d2 in 0..hd {
                            acc += attn_row[d2] * f64::from(v[(bi * c + c_start + d2) * n + pos]);
                        }
                        attened_blc[(bi * n + pos) * c + c_start + d1] = acc as f32;
                    }
                }
            }
        }

        // Convolution branch + SWAPPED AIM (DCTB order: C-Map from attened_x, S-Map from conv_x).
        let conv_x_t = self.aim.forward_dwconv(ctx, &v_tensor)?;
        let attened_nchw = blc_to_nchw(&attened_blc, b, c, h, w);
        let attened_nchw_t = ctx.from_host_f32(&attened_nchw, [b, c, h, w])?;
        let channel_map_t = self.aim.forward_channel_interaction(ctx, &attened_nchw_t)?;
        let spatial_map_t = self.aim.forward_spatial_interaction(ctx, &conv_x_t)?;

        let conv_x_vals = ctx.to_host_f32(&conv_x_t)?;
        let c_map_vals = ctx.to_host_f32(&channel_map_t)?; // [B, C, 1, 1]
        let s_map_vals = ctx.to_host_f32(&spatial_map_t)?; // [B, 1, H, W]

        let mut merged = vec![0.0f32; b * n * c];
        for bi in 0..b {
            for pos in 0..n {
                let s_gate = sigmoid_f32(s_map_vals[bi * n + pos]);
                let row_off = (bi * n + pos) * c;
                for ci in 0..c {
                    let c_gate = sigmoid_f32(c_map_vals[bi * c + ci]);
                    let a_val = attened_blc[row_off + ci] * s_gate;
                    let c_val = conv_x_vals[(bi * c + ci) * n + pos] * c_gate;
                    merged[row_off + ci] = a_val + c_val;
                }
            }
        }
        let merged_t = ctx.from_host_f32(&merged, [b, n, c])?;
        self.proj.forward(ctx, &merged_t)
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
        let vals = ctx.to_host_f32(x)?;

        let mut x1 = vec![0.0f32; b * l * half];
        let mut x2 = vec![0.0f32; b * l * half];
        for row in 0..(b * l) {
            let src = &vals[row * full..(row + 1) * full];
            x1[row * half..(row + 1) * half].copy_from_slice(&src[..half]);
            x2[row * half..(row + 1) * half].copy_from_slice(&src[half..]);
        }

        let x2_t = ctx.from_host_f32(&x2, [b, l, half])?;
        let x2_norm = self.norm.forward(ctx, &x2_t)?;
        let x2_norm_vals = ctx.to_host_f32(&x2_norm)?;
        let x2_nchw = blc_to_nchw(&x2_norm_vals, b, half, h, w);
        let x2_nchw_t = ctx.from_host_f32(&x2_nchw, [b, half, h, w])?;
        let x2_conv_t = self.conv.forward(ctx, &x2_nchw_t)?;
        let x2_conv_vals = ctx.to_host_f32(&x2_conv_t)?;
        let x2_blc = nchw_to_blc(&x2_conv_vals, b, half, h, w);

        let out: Vec<f32> = x1.iter().zip(x2_blc.iter()).map(|(&a, &b)| a * b).collect();
        ctx.from_host_f32(&out, [b, l, half])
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
        let mut cur = x.clone();
        for blk in &self.blocks {
            ctx.check_cancelled()?;
            cur = blk.forward(ctx, &cur, h, w)?;
        }
        let conv_blc = ctx.scoped_out([b, h * w, c], DType::F32, |s, dst| {
            let cur_vals = s.to_host_f32(&cur)?;
            let nchw = blc_to_nchw(&cur_vals, b, c, h, w);
            let nchw_t = s.from_host_f32(&nchw, [b, c, h, w])?;
            let out_nchw = self.conv.forward(s, &nchw_t)?;
            let out_nchw_vals = s.to_host_f32(&out_nchw)?;
            let blc = nchw_to_blc(&out_nchw_vals, b, c, h, w);
            let blc_t = s.from_host_f32(&blc, [b, h * w, c])?;
            nn::copy_into(s, &blc_t, dst)
        })?;
        let mut res = x.contiguous(ctx)?;
        nn::add_in_place(ctx, &mut res, &conv_blc)?;
        Ok(res)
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
                let mut h = conv_before_upsample.forward(ctx, x_nchw)?;
                h = apply_leaky_relu(ctx, &h, 0.01)?;
                for (conv, factor) in stages {
                    h = conv.forward(ctx, &h)?;
                    h = pixel_shuffle_2d(ctx, &h, *factor)?;
                }
                conv_last.forward(ctx, &h)
            }
            Self::PixelShuffleDirect {
                upsample_conv,
                scale,
            } => {
                let h = upsample_conv.forward(ctx, x_nchw)?;
                pixel_shuffle_2d(ctx, &h, *scale)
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
        ctx.check_cancelled()?;
        if ctx.engine().is_cuda() {
            return Err(Error::Unsupported(
                "Dat2Model requires strict FP32 + depthwise Conv2d + windowed spatial/channel attention CUDA kernels that are not yet available in strassen sidecars; run on Engine::cpu until xs-238 FP32 CUDA ops land"
                    .into(),
            ));
        }
        Ok(())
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
            let x_in = ctx.from_host_f32(&x_norm, [b, c, h, w])?;

            // 1. Shallow feature extraction
            let feat = m.conv_first.forward(ctx, &x_in)?;
            let dim = self.config.embed_dim;

            // 2. Deep feature extraction
            let feat_vals = ctx.to_host_f32(&feat)?;
            let feat_blc = nchw_to_blc(&feat_vals, b, dim, h, w);
            let feat_blc_t = ctx.from_host_f32(&feat_blc, [b, hw, dim])?;
            let mut body = m.before_rg_norm.forward(ctx, &feat_blc_t)?;
            for rg in &m.layers {
                ctx.check_cancelled()?;
                body = rg.forward(ctx, &body, h, w)?;
            }
            body = m.norm.forward(ctx, &body)?;
            let body_vals = ctx.to_host_f32(&body)?;
            let body_nchw = blc_to_nchw(&body_vals, b, dim, h, w);
            let body_nchw_t = ctx.from_host_f32(&body_nchw, [b, dim, h, w])?;

            let mut deep = m.conv_after_body.forward(ctx, &body_nchw_t)?;
            nn::add_in_place(ctx, &mut deep, &feat)?;

            // 3. Reconstruction head
            let out_t = m.upsample_head.forward(ctx, &deep)?;
            let [ob, oc, oh, ow] = [out_t.dim(0)?, out_t.dim(1)?, out_t.dim(2)?, out_t.dim(3)?];
            let ohw = oh * ow;
            let inv_range = 1.0 / img_range;
            let mut out_vals = ctx.to_host_f32(&out_t)?;
            for bi in 0..ob {
                for ci in 0..oc {
                    let m_c = mean[ci];
                    let slice = &mut out_vals[(bi * oc + ci) * ohw..(bi * oc + ci + 1) * ohw];
                    for v in slice.iter_mut() {
                        *v = *v * inv_range + m_c;
                    }
                }
            }
            ctx.from_host_f32(&out_vals, [ob, oc, oh, ow])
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
        self.verify_rpe_biases(ctx)?;
        if tile <= overlap || align == 0 {
            return Err(Error::Config(format!(
                "Dat2Model::forward_tiled_with requires tile ({tile}) > overlap ({overlap}) and align ({align}) > 0"
            )));
        }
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
        let (padded, h, w) = replicate_pad_min16(&raw, c, orig_h, orig_w)?;
        let scale = self.config.scale;
        let full_oh = h * scale;
        let full_ow = w * scale;

        let blended = if h <= tile && w <= tile {
            ctx.scope(|s| {
                let pad_t = s.from_host_f32(&padded, [1, c, h, w])?;
                let out_t = self.forward(s, &pad_t)?;
                s.to_host_f32(&out_t)
            })?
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

                    let tile_out = ctx.scope(|s| {
                        let tile_t = s.from_host_f32(&tile_buf, [1, c, th, tw])?;
                        let made_t = self.forward(s, &tile_t)?;
                        s.to_host_f32(&made_t)
                    })?;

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
                }
            }

            let mut out = vec![0.0f32; c * full_oh * full_ow];
            for ci in 0..c {
                for idx in 0..(full_oh * full_ow) {
                    out[ci * full_oh * full_ow + idx] =
                        (acc[ci * full_oh * full_ow + idx] / weight_sum[idx]) as f32;
                }
            }
            out
        };

        // Crop back to [1, C, orig_h * scale, orig_w * scale].
        let crop_oh = orig_h * scale;
        let crop_ow = orig_w * scale;
        if crop_oh == full_oh && crop_ow == full_ow {
            return ctx.from_host_f32(&blended, [1, c, crop_oh, crop_ow]);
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
        ctx.from_host_f32(&cropped, [1, c, crop_oh, crop_ow])
    }

    /// Upscale a single packed RGB8 image by `config.scale` using overlap-tiled FP32 DAT2.
    pub fn upscale_rgb8_tiled(&self, ctx: &StepCtx, input: &RgbImage) -> Result<RgbImage> {
        if self.config.in_chans != 3 {
            return Err(Error::Config(format!(
                "upscale_rgb8_tiled requires 3-channel DAT2 model, got in_chans={}",
                self.config.in_chans
            )));
        }
        let nchw = rgb8_to_nchw_f32(&input.data, input.width, input.height)?;
        let out_nchw = ctx.scope(|s| {
            let x = s.from_host_f32(&nchw, [1, 3, input.height, input.width])?;
            let y = self.forward_tiled(s, &x)?;
            s.to_host_f32(&y)
        })?;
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
