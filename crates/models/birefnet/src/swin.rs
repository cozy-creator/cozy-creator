//! Swin Transformer (`swin_v1_l`) backbone and BF16/FP32 shared primitives on `strassen::v1`.
//!
//! Exact port of `SwinTransformer`, `PatchEmbed`, `BasicLayer`, `SwinTransformerBlock`,
//! `WindowAttention`, `PatchMerging`, and eval `BatchNorm2d` from
//! `packages/birefnet/birefnet/upstream/birefnet.py`.
//!
//! `Conv2d`, `Linear`, and `LayerNorm` weights use `DType::Bf16` via `strassen::v1::weights::WeightLoader`
//! so `Engine::cuda` executes end-to-end cleanly (matching `packages/birefnet/birefnet/model.py:22`
//! half-precision GPU execution), while `BatchNorm2d`, `WindowAttention`, `deform_conv2d`,
//! `bilinear_interpolate`, `GELU`, and `sigmoid` evaluate internal arithmetic in FP64/FP32.

use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::{self, Conv2dConfig};
use strassen::v1::tensor::{DType, IntoShape, Tensor};
use strassen::v1::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::BiRefNetConfig;

pub(crate) const LAYER_NORM_EPS: f32 = 1e-5;
pub(crate) const BATCH_NORM_EPS: f32 = 1e-5;
const SHIFT_MASK_VALUE: f32 = -100.0;

// ============================================================================
// CUDA-Compatible BF16 Weight Construction & Checked Arithmetic Helpers
// ============================================================================

pub(crate) fn checked_mul_many(dims: &[usize], label: &str) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::Config(format!("{label}: size overflow for dims {dims:?}")))
    })
}

pub(crate) fn upload_with_dtype(
    ctx: &StepCtx,
    data: &[f32],
    shape: impl IntoShape,
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(data, shape),
        DType::F32 => ctx.from_host_f32(data, shape),
        other => Err(Error::Config(format!(
            "BiRefNet expects Bf16 or F32 activation dtype, got {other:?}"
        ))),
    }
}

pub(crate) fn load_conv2d_bf16(
    wl: &WeightLoader,
    name: &str,
    cfg: Conv2dConfig,
) -> Result<nn::Conv2d> {
    wl.conv2d(name, cfg)
}

pub(crate) fn load_linear_bf16(
    wl: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<nn::Linear> {
    if has_bias {
        wl.linear_bias_no_quant(name, in_features, out_features)
    } else {
        wl.linear_no_quant(name, in_features, out_features)
    }
}

pub(crate) fn load_layer_norm_bf16(
    wl: &WeightLoader,
    name: &str,
    dim: usize,
    eps: f32,
) -> Result<nn::LayerNorm> {
    wl.layer_norm(name, dim, eps, true)
}

// ============================================================================
// Pure-Rust Exact FP32/FP64 Elementwise, Pooling & Spatial Primitives
// ============================================================================

/// High-precision Gauss error function `erf(x)` (`< 1e-14` error in `f64`).
pub(crate) fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    if ax <= 2.5 {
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
    (0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// Exact `sigmoid(x)` computed in `f64` for overflow safety.
#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    if xf >= 0.0 {
        (1.0 / (1.0 + (-xf).exp())) as f32
    } else {
        let ex = xf.exp();
        (ex / (1.0 + ex)) as f32
    }
}

pub(crate) fn apply_unary_f32(
    ctx: &StepCtx,
    x: &Tensor,
    f: impl Fn(f32) -> f32,
) -> Result<Tensor> {
    let vals = ctx.to_host_f32(x)?;
    let out: Vec<f32> = vals.into_iter().map(f).collect();
    upload_with_dtype(ctx, &out, x.dim_vec(), x.dtype())
}

pub(crate) fn apply_relu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    apply_unary_f32(ctx, x, |v| v.max(0.0))
}

pub(crate) fn apply_gelu_erf(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    apply_unary_f32(ctx, x, gelu_erf_f32)
}

pub(crate) fn apply_sigmoid(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    apply_unary_f32(ctx, x, sigmoid_f32)
}

pub(crate) fn apply_sigmoid_f32(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    let vals = ctx.to_host_f32(x)?;
    let out: Vec<f32> = vals.into_iter().map(sigmoid_f32).collect();
    ctx.from_host_f32(&out, x.dim_vec())
}

pub(crate) fn add_tensors_f32(ctx: &StepCtx, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape() != b.shape() {
        return Err(Error::Config(format!(
            "add_tensors_f32 shape mismatch: {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    let av = ctx.to_host_f32(a)?;
    let bv = ctx.to_host_f32(b)?;
    let out: Vec<f32> = av
        .into_iter()
        .zip(bv)
        .map(|(x, y)| (f64::from(x) + f64::from(y)) as f32)
        .collect();
    upload_with_dtype(ctx, &out, a.dim_vec(), a.dtype())
}

/// Broadcast-multiply `[B, C, H, W]` feature map by `[B, 1, H, W]` spatial gate.
pub(crate) fn mul_spatial_gate_f32(
    ctx: &StepCtx,
    x: &Tensor,
    gate: &Tensor,
) -> Result<Tensor> {
    if x.ndim() != 4 || gate.ndim() != 4 {
        return Err(Error::Config(format!(
            "mul_spatial_gate_f32 expects 4D tensors, got {:?} and {:?}",
            x.shape(),
            gate.shape()
        )));
    }
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    let [gb, gc, gh, gw] = [gate.dim(0)?, gate.dim(1)?, gate.dim(2)?, gate.dim(3)?];
    if gb != b || gc != 1 || gh != h || gw != w {
        return Err(Error::Config(format!(
            "mul_spatial_gate_f32 shape mismatch: x=[{b},{c},{h},{w}] gate=[{gb},{gc},{gh},{gw}]"
        )));
    }
    let xv = ctx.to_host_f32(x)?;
    let gv = ctx.to_host_f32(gate)?;
    let hw = checked_mul_many(&[h, w], "mul_spatial_gate_f32")?;
    let mut out = vec![0.0f32; xv.len()];
    for bi in 0..b {
        let g_plane = &gv[bi * hw..(bi + 1) * hw];
        for ci in 0..c {
            let base = (bi * c + ci) * hw;
            for i in 0..hw {
                out[base + i] = xv[base + i] * g_plane[i];
            }
        }
    }
    upload_with_dtype(ctx, &out, [b, c, h, w], x.dtype())
}

/// Global average pooling `AdaptiveAvgPool2d((1, 1))` on NCHW `[B, C, H, W]` -> `[B, C, 1, 1]`.
pub(crate) fn adaptive_avg_pool2d_1x1(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "adaptive_avg_pool2d_1x1 expects 4D tensor, got {:?}",
            x.shape()
        )));
    }
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(Error::Config(format!(
            "adaptive_avg_pool2d_1x1 requires positive dims, got [{b}, {c}, {h}, {w}]"
        )));
    }
    let hw = checked_mul_many(&[h, w], "adaptive_avg_pool2d_1x1")?;
    let bc = checked_mul_many(&[b, c], "adaptive_avg_pool2d_1x1")?;
    let inv_hw = 1.0 / (hw as f64);
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; bc];
    for bi in 0..b {
        for ci in 0..c {
            let plane = &vals[(bi * c + ci) * hw..(bi * c + ci + 1) * hw];
            let sum: f64 = plane.iter().map(|&v| f64::from(v)).sum();
            out[bi * c + ci] = (sum * inv_hw) as f32;
        }
    }
    upload_with_dtype(ctx, &out, [b, c, 1, 1], x.dtype())
}

/// Exact PyTorch `F.interpolate(..., mode='bilinear', align_corners=...)` on NCHW `[B, C, H, W]`.
pub(crate) fn bilinear_interpolate_nchw(
    ctx: &StepCtx,
    x: &Tensor,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Tensor> {
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "bilinear_interpolate_nchw expects 4D tensor, got {:?}",
            x.shape()
        )));
    }
    let [b, c, in_h, in_w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if b == 0 || c == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::Config(format!(
            "bilinear_interpolate_nchw requires positive sizes, got [{b},{c},{in_h},{in_w}] -> ({out_h},{out_w})"
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(x.clone());
    }
    let planes = checked_mul_many(&[b, c], "bilinear_interpolate_nchw")?;
    let vals = ctx.to_host_f32(x)?;
    let out =
        bilinear_interpolate_planes_f32(&vals, planes, in_h, in_w, out_h, out_w, align_corners)?;
    upload_with_dtype(ctx, &out, [b, c, out_h, out_w], x.dtype())
}

/// Bilinear resampling over `num_planes` contiguous `[in_h, in_w]` `f32` planes.
pub(crate) fn bilinear_interpolate_planes_f32(
    src: &[f32],
    num_planes: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Vec<f32>> {
    let in_hw = checked_mul_many(&[in_h, in_w], "bilinear_interpolate in_hw")?;
    let expected = checked_mul_many(&[num_planes, in_hw], "bilinear_interpolate input")?;
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || src.len() != expected {
        return Err(Error::Config(format!(
            "bilinear_interpolate invalid shape: len={} for {num_planes}x{in_h}x{in_w} -> {out_h}x{out_w}",
            src.len()
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(src.to_vec());
    }
    let out_hw = checked_mul_many(&[out_h, out_w], "bilinear_interpolate out_hw")?;
    let out_len = checked_mul_many(&[num_planes, out_hw], "bilinear_interpolate output")?;

    let mut y_coords = Vec::with_capacity(out_h);
    for oy in 0..out_h {
        let sy = if align_corners {
            if out_h == 1 {
                0.0
            } else {
                (oy as f64) * ((in_h - 1) as f64) / ((out_h - 1) as f64)
            }
        } else {
            (((oy as f64) + 0.5) * (in_h as f64) / (out_h as f64) - 0.5)
                .clamp(0.0, (in_h - 1) as f64)
        };
        let y0 = (sy.floor() as usize).min(in_h - 1);
        let y1 = (y0 + 1).min(in_h - 1);
        let wy = sy - (y0 as f64);
        y_coords.push((y0, y1, wy));
    }

    let mut x_coords = Vec::with_capacity(out_w);
    for ox in 0..out_w {
        let sx = if align_corners {
            if out_w == 1 {
                0.0
            } else {
                (ox as f64) * ((in_w - 1) as f64) / ((out_w - 1) as f64)
            }
        } else {
            (((ox as f64) + 0.5) * (in_w as f64) / (out_w as f64) - 0.5)
                .clamp(0.0, (in_w - 1) as f64)
        };
        let x0 = (sx.floor() as usize).min(in_w - 1);
        let x1 = (x0 + 1).min(in_w - 1);
        let wx = sx - (x0 as f64);
        x_coords.push((x0, x1, wx));
    }

    let mut out = vec![0.0f32; out_len];
    for p in 0..num_planes {
        let sp = &src[p * in_hw..(p + 1) * in_hw];
        let dp = &mut out[p * out_hw..(p + 1) * out_hw];
        for (oy, &(y0, y1, wy)) in y_coords.iter().enumerate() {
            let row0 = &sp[y0 * in_w..(y0 + 1) * in_w];
            let row1 = &sp[y1 * in_w..(y1 + 1) * in_w];
            let wy0 = 1.0 - wy;
            let dst_row = &mut dp[oy * out_w..(oy + 1) * out_w];
            for (ox, &(x0, x1, wx)) in x_coords.iter().enumerate() {
                let wx0 = 1.0 - wx;
                let v00 = f64::from(row0[x0]);
                let v01 = f64::from(row0[x1]);
                let v10 = f64::from(row1[x0]);
                let v11 = f64::from(row1[x1]);
                dst_row[ox] =
                    (wy0 * (wx0 * v00 + wx * v01) + wy * (wx0 * v10 + wx * v11)) as f32;
            }
        }
    }
    Ok(out)
}

/// Rearrange `[B, C, H, W]` -> `[B, H*W, C]`.
fn nchw_to_blc(vals: &[f32], b: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let l = h * w;
    let mut out = vec![0.0f32; b * l * c];
    for bi in 0..b {
        for ci in 0..c {
            let src = &vals[(bi * c + ci) * l..(bi * c + ci + 1) * l];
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
            let src = &vals[(bi * l + pos) * c..(bi * l + pos + 1) * c];
            for ci in 0..c {
                out[(bi * c + ci) * l + pos] = src[ci];
            }
        }
    }
    out
}

// ============================================================================
// Eval-Mode BatchNorm2d (FP64/FP32 Affine Fold, Preserves Activation Dtype)
// ============================================================================

/// Eval-mode `BatchNorm2d` (`(x - mean) / sqrt(var + eps) * gamma + beta` in FP64/FP32).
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
        if channels == 0 {
            return Err(Error::Config(format!(
                "BatchNorm2d {name:?}: channels must be >= 1"
            )));
        }
        let sub = if name.is_empty() {
            wl.clone()
        } else {
            wl.pp(name)
        };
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

    /// Execute eval-mode BatchNorm2d on `[B, C, H, W]` tensor, preserving `x.dtype()`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "BatchNorm2d {:?} expects 4D tensor, got {:?}",
                self.weight.key,
                x.shape()
            )));
        }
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

        let mut scale = vec![0.0f64; c];
        let mut shift = vec![0.0f64; c];
        for ci in 0..c {
            let rv = var[ci];
            if !self.is_synthetic && (!rv.is_finite() || rv < 0.0) {
                return Err(Error::Weights(format!(
                    "BatchNorm2d {:?} channel {ci} has invalid running_var {rv}",
                    self.running_var.key
                )));
            }
            let safe_var = if self.is_synthetic { rv.abs() } else { rv };
            let s = f64::from(gamma[ci]) / (f64::from(safe_var) + f64::from(self.eps)).sqrt();
            scale[ci] = s;
            shift[ci] = f64::from(beta[ci]) - f64::from(mean[ci]) * s;
        }

        let x_vals = ctx.to_host_f32(x)?;
        let hw = checked_mul_many(&[h, w], "BatchNorm2d")?;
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
        upload_with_dtype(ctx, &out, [b, c, h, w], x.dtype())
    }
}

// ============================================================================
// Swin Transformer Submodules
// ============================================================================

/// Build canonical Swin `relative_position_index` `[M*M, M*M]` for square window `M`.
pub(crate) fn build_relative_position_index(window_size: usize) -> Vec<usize> {
    let n = window_size * window_size;
    let stride_h = 2 * window_size - 1;
    let mut index = vec![0usize; n * n];
    for ih in 0..window_size {
        for iw in 0..window_size {
            let i = ih * window_size + iw;
            for jh in 0..window_size {
                for jw in 0..window_size {
                    let j = jh * window_size + jw;
                    let rh =
                        ((ih as isize) - (jh as isize) + (window_size as isize - 1)) as usize;
                    let rw =
                        ((iw as isize) - (jw as isize) + (window_size as isize - 1)) as usize;
                    index[i * n + j] = rh * stride_h + rw;
                }
            }
        }
    }
    index
}

/// Build Swin SW-MSA attention mask `[nW, M*M, M*M]` with `-100.0` across cyclic boundaries.
pub(crate) fn calculate_shift_mask(
    hp: usize,
    wp: usize,
    window_size: usize,
    shift_size: usize,
) -> Vec<f32> {
    let region_1d = |pos: usize, len: usize, win: usize, sh: usize| -> usize {
        if pos < len - win {
            0
        } else if pos < len - sh {
            1
        } else {
            2
        }
    };
    let n_wy = hp / window_size;
    let n_wx = wp / window_size;
    let n_w = n_wy * n_wx;
    let win_n = window_size * window_size;
    let mut mask = vec![0.0f32; n_w * win_n * win_n];

    let mut labels = vec![0usize; win_n];
    for wy in 0..n_wy {
        for wx in 0..n_wx {
            let w_idx = wy * n_wx + wx;
            for ly in 0..window_size {
                let gy = wy * window_size + ly;
                let hr = region_1d(gy, hp, window_size, shift_size);
                for lx in 0..window_size {
                    let gx = wx * window_size + lx;
                    let wr = region_1d(gx, wp, window_size, shift_size);
                    labels[ly * window_size + lx] = hr * 3 + wr;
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

/// Image to non-overlapping patch embedding (`Conv2d(4x4, stride=4)` + optional `LayerNorm`).
#[derive(Debug, Clone)]
pub struct PatchEmbed {
    pub proj: nn::Conv2d,
    pub norm: Option<nn::LayerNorm>,
    pub patch_size: usize,
    pub embed_dim: usize,
}

impl PatchEmbed {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        embed_dim: usize,
        patch_size: usize,
        patch_norm: bool,
    ) -> Result<Self> {
        if in_channels == 0 || embed_dim == 0 || patch_size == 0 {
            return Err(Error::Config(format!(
                "PatchEmbed requires positive in_channels ({in_channels}), embed_dim ({embed_dim}), and patch_size ({patch_size})"
            )));
        }
        let proj = load_conv2d_bf16(
            wl,
            "proj",
            Conv2dConfig::new(in_channels, embed_dim, (patch_size, patch_size))
                .with_stride((patch_size, patch_size))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm = if patch_norm {
            Some(load_layer_norm_bf16(wl, "norm", embed_dim, LAYER_NORM_EPS)?)
        } else {
            None
        };
        Ok(Self {
            proj,
            norm,
            patch_size,
            embed_dim,
        })
    }

    /// Forward `[B, C_in, H, W]` -> `(tokens [B, Wh*Ww, embed_dim], Wh, Ww)`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<(Tensor, usize, usize)> {
        if self.patch_size == 0 {
            return Err(Error::Config("PatchEmbed patch_size must be >= 1".into()));
        }
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "PatchEmbed expects 4D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if b == 0 || c == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "PatchEmbed expects non-zero dimensions, got [{b}, {c}, {h}, {w}]"
            )));
        }
        let pad_r = (self.patch_size - w % self.patch_size) % self.patch_size;
        let pad_b = (self.patch_size - h % self.patch_size) % self.patch_size;

        let x_padded = if pad_r > 0 || pad_b > 0 {
            let hp = h
                .checked_add(pad_b)
                .ok_or_else(|| Error::Config("PatchEmbed padded height overflow".into()))?;
            let wp = w
                .checked_add(pad_r)
                .ok_or_else(|| Error::Config("PatchEmbed padded width overflow".into()))?;
            let dst_len = checked_mul_many(&[b, c, hp, wp], "PatchEmbed padded buffer")?;
            let src = ctx.to_host_f32(x)?;
            let mut dst = vec![0.0f32; dst_len];
            for bi in 0..b {
                for ci in 0..c {
                    let s_base = (bi * c + ci) * h * w;
                    let d_base = (bi * c + ci) * hp * wp;
                    for y in 0..h {
                        dst[d_base + y * wp..d_base + y * wp + w]
                            .copy_from_slice(&src[s_base + y * w..s_base + (y + 1) * w]);
                    }
                }
            }
            upload_with_dtype(ctx, &dst, [b, c, hp, wp], x.dtype())?
        } else {
            x.clone()
        };

        let proj_out = self.proj.forward(ctx, &x_padded)?;
        let wh = proj_out.dim(2)?;
        let ww = proj_out.dim(3)?;
        let wh_ww = checked_mul_many(&[wh, ww], "PatchEmbed tokens")?;
        let proj_vals = ctx.to_host_f32(&proj_out)?;
        let blc = nchw_to_blc(&proj_vals, b, self.embed_dim, wh, ww);
        let mut tokens = upload_with_dtype(ctx, &blc, [b, wh_ww, self.embed_dim], proj_out.dtype())?;
        if let Some(ref norm) = self.norm {
            tokens = norm.forward(ctx, &tokens)?;
        }
        Ok((tokens, wh, ww))
    }
}

/// Window-based multi-head self-attention (`WindowAttention`) with learnable relative position bias.
#[derive(Debug, Clone)]
pub struct WindowAttention {
    pub relative_position_bias_table: WeightTensor,
    pub qkv: nn::Linear,
    pub proj: nn::Linear,
    pub dim: usize,
    pub window_size: usize,
    pub num_heads: usize,
    pub scale: f32,
    rel_pos_index: Vec<usize>,
}

impl WindowAttention {
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        window_size: usize,
        num_heads: usize,
        qkv_bias: bool,
    ) -> Result<Self> {
        if dim == 0 || window_size == 0 || num_heads == 0 || !dim.is_multiple_of(num_heads) {
            return Err(Error::Config(format!(
                "WindowAttention requires dim ({dim}) > 0, window_size ({window_size}) >= 1, num_heads ({num_heads}) >= 1 dividing dim"
            )));
        }
        let head_dim = dim / num_heads;
        let table_side = window_size
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| Error::Config("WindowAttention table side overflow".into()))?;
        let table_rows = checked_mul_many(&[table_side, table_side], "WindowAttention rpb table")?;
        let qkv_out = checked_mul_many(&[dim, 3], "WindowAttention qkv_out")?;
        let relative_position_bias_table =
            wl.tensor_dtype("relative_position_bias_table", [table_rows, num_heads], DType::F32)?;
        let qkv = load_linear_bf16(wl, "qkv", dim, qkv_out, qkv_bias)?;
        let proj = load_linear_bf16(wl, "proj", dim, dim, true)?;
        Ok(Self {
            relative_position_bias_table,
            qkv,
            proj,
            dim,
            window_size,
            num_heads,
            scale: (head_dim as f32).powf(-0.5),
            rel_pos_index: build_relative_position_index(window_size),
        })
    }

    /// Execute windowed self-attention on `x` of shape `[num_windows * B, M*M, C]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, mask: Option<(&[f32], usize)>) -> Result<Tensor> {
        if self.window_size == 0 {
            return Err(Error::Config("WindowAttention window_size must be >= 1".into()));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "WindowAttention expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b_win, n, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let win_n = checked_mul_many(&[self.window_size, self.window_size], "WindowAttention win_n")?;
        if b_win == 0 || n != win_n || c != self.dim {
            return Err(Error::Config(format!(
                "WindowAttention expects [B_ > 0, {win_n}, {}], got [{b_win}, {n}, {c}]",
                self.dim
            )));
        }
        if let Some((m, n_w)) = mask {
            if n_w == 0 {
                return Err(Error::Config(
                    "WindowAttention shift mask n_w must be >= 1".into(),
                ));
            }
            let required = checked_mul_many(&[n_w, win_n, win_n], "WindowAttention mask len")?;
            if m.len() < required {
                return Err(Error::Config(format!(
                    "WindowAttention shift mask length {} < required {required} (n_w={n_w}, win_n={win_n})",
                    m.len()
                )));
            }
        }

        let nh = self.num_heads;
        let hd = c / nh;

        let qkv_t = self.qkv.forward(ctx, x)?;
        let qkv = ctx.to_host_f32(&qkv_t)?;
        let rpb_table = ctx.to_host_f32(self.relative_position_bias_table.as_tensor())?;

        // Build [nh, N, N] relative position bias.
        let rpb_len = checked_mul_many(&[nh, win_n, win_n], "WindowAttention rpb")?;
        let mut rpb = vec![0.0f32; rpb_len];
        for i in 0..win_n {
            for j in 0..win_n {
                let idx = self.rel_pos_index[i * win_n + j];
                for head in 0..nh {
                    rpb[(head * win_n + i) * win_n + j] = rpb_table[idx * nh + head];
                }
            }
        }

        let out_len = checked_mul_many(&[b_win, win_n, c], "WindowAttention output")?;
        let mut attn_out = vec![0.0f32; out_len];
        let mut scores = vec![0.0f64; win_n];

        for bw in 0..b_win {
            let win_mask = mask.map(|(m, n_w)| {
                let w_idx = bw % n_w;
                let base = w_idx * win_n * win_n;
                &m[base..base + win_n * win_n]
            });

            for head in 0..nh {
                let h_off = head * hd;
                let rpb_head = &rpb[head * win_n * win_n..(head + 1) * win_n * win_n];

                for i in 0..win_n {
                    let q_base = ((bw * win_n + i) * 3) * c + h_off;
                    let mut max_s = f64::NEG_INFINITY;
                    for j in 0..win_n {
                        let k_base = ((bw * win_n + j) * 3 + 1) * c + h_off;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(qkv[q_base + d]) * f64::from(qkv[k_base + d]);
                        }
                        let mut s =
                            dot * f64::from(self.scale) + f64::from(rpb_head[i * win_n + j]);
                        if let Some(wm) = win_mask {
                            s += f64::from(wm[i * win_n + j]);
                        }
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = 1.0 / sum_exp;

                    let out_base = (bw * win_n + i) * c + h_off;
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (j, &prob) in scores.iter().enumerate() {
                            let v_base = ((bw * win_n + j) * 3 + 2) * c + h_off;
                            acc += (prob * inv_sum) * f64::from(qkv[v_base + d]);
                        }
                        attn_out[out_base + d] = acc as f32;
                    }
                }
            }
        }

        let attn_t = upload_with_dtype(ctx, &attn_out, [b_win, win_n, c], x.dtype())?;
        self.proj.forward(ctx, &attn_t)
    }
}

/// Swin Transformer 2-layer MLP (`fc1 -> GELU(erf) -> fc2`).
#[derive(Debug, Clone)]
pub struct SwinMlp {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}

impl SwinMlp {
    pub fn from_loader(wl: &WeightLoader, in_features: usize, hidden_features: usize) -> Result<Self> {
        Ok(Self {
            fc1: load_linear_bf16(wl, "fc1", in_features, hidden_features, true)?,
            fc2: load_linear_bf16(wl, "fc2", hidden_features, in_features, true)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(ctx, x)?;
        let h = apply_gelu_erf(ctx, &h)?;
        self.fc2.forward(ctx, &h)
    }
}

/// Single Swin Transformer block (W-MSA when `shift_size == 0`, SW-MSA when `shift_size > 0`).
#[derive(Debug, Clone)]
pub struct SwinTransformerBlock {
    pub norm1: nn::LayerNorm,
    pub attn: WindowAttention,
    pub norm2: nn::LayerNorm,
    pub mlp: SwinMlp,
    pub dim: usize,
    pub window_size: usize,
    pub shift_size: usize,
}

impl SwinTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        num_heads: usize,
        window_size: usize,
        shift_size: usize,
        mlp_ratio: f64,
        qkv_bias: bool,
    ) -> Result<Self> {
        if window_size == 0 || shift_size >= window_size {
            return Err(Error::Config(format!(
                "SwinTransformerBlock shift_size ({shift_size}) must be < window_size ({window_size}) with window_size >= 1"
            )));
        }
        let mlp_hidden_f = (dim as f64) * mlp_ratio;
        if !mlp_hidden_f.is_finite() || mlp_hidden_f < 1.0 || mlp_hidden_f > (usize::MAX as f64) {
            return Err(Error::Config(format!(
                "SwinTransformerBlock invalid mlp_hidden {mlp_hidden_f}"
            )));
        }
        let mlp_hidden = mlp_hidden_f as usize;
        Ok(Self {
            norm1: load_layer_norm_bf16(wl, "norm1", dim, LAYER_NORM_EPS)?,
            attn: WindowAttention::from_loader(
                &wl.pp("attn"),
                dim,
                window_size,
                num_heads,
                qkv_bias,
            )?,
            norm2: load_layer_norm_bf16(wl, "norm2", dim, LAYER_NORM_EPS)?,
            mlp: SwinMlp::from_loader(&wl.pp("mlp"), dim, mlp_hidden)?,
            dim,
            window_size,
            shift_size,
        })
    }

    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        h: usize,
        w: usize,
        shift_mask: &[f32],
    ) -> Result<Tensor> {
        if self.window_size == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "SwinTransformerBlock requires positive h ({h}), w ({w}), and window_size ({})",
                self.window_size
            )));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "SwinTransformerBlock expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let hw = checked_mul_many(&[h, w], "SwinTransformerBlock h*w")?;
        if b == 0 || l != hw || c != self.dim {
            return Err(Error::Config(format!(
                "SwinTransformerBlock expects [B > 0, {hw}, {}], got [{b}, {l}, {c}]",
                self.dim
            )));
        }

        let norm1_x = self.norm1.forward(ctx, x)?;
        let norm1_vals = ctx.to_host_f32(&norm1_x)?;

        // Pad [B, H, W, C] to multiples of window_size.
        let m = self.window_size;
        let pad_r = (m - w % m) % m;
        let pad_b = (m - h % m) % m;
        let hp = h
            .checked_add(pad_b)
            .ok_or_else(|| Error::Config("SwinTransformerBlock Hp overflow".into()))?;
        let wp = w
            .checked_add(pad_r)
            .ok_or_else(|| Error::Config("SwinTransformerBlock Wp overflow".into()))?;
        let n_wy = hp / m;
        let n_wx = wp / m;
        let n_w = checked_mul_many(&[n_wy, n_wx], "SwinTransformerBlock n_w")?;
        let win_n = checked_mul_many(&[m, m], "SwinTransformerBlock win_n")?;

        let padded_len = checked_mul_many(&[b, hp, wp, c], "SwinTransformerBlock padded")?;
        let mut padded = vec![0.0f32; padded_len];
        for bi in 0..b {
            for y in 0..h {
                let s_off = (bi * h * w + y * w) * c;
                let d_off = (bi * hp * wp + y * wp) * c;
                padded[d_off..d_off + w * c].copy_from_slice(&norm1_vals[s_off..s_off + w * c]);
            }
        }

        // Cyclic shift (-shift_size, -shift_size) and partition into windows [B*nW, M*M, C].
        let sh = self.shift_size;
        let b_nw = checked_mul_many(&[b, n_w], "SwinTransformerBlock b*n_w")?;
        let windows_len = checked_mul_many(&[b_nw, win_n, c], "SwinTransformerBlock windows")?;
        let mut windows = vec![0.0f32; windows_len];
        for bi in 0..b {
            let b_src = bi * hp * wp * c;
            for wy in 0..n_wy {
                for wx in 0..n_wx {
                    let w_idx = wy * n_wx + wx;
                    let win_base = (bi * n_w + w_idx) * win_n * c;
                    for ly in 0..m {
                        let gy = wy * m + ly;
                        let sy = (gy + sh) % hp;
                        for lx in 0..m {
                            let gx = wx * m + lx;
                            let sx = (gx + sh) % wp;
                            let src_off = b_src + (sy * wp + sx) * c;
                            let dst_off = win_base + (ly * m + lx) * c;
                            windows[dst_off..dst_off + c]
                                .copy_from_slice(&padded[src_off..src_off + c]);
                        }
                    }
                }
            }
        }

        let win_t = upload_with_dtype(ctx, &windows, [b_nw, win_n, c], x.dtype())?;
        let mask_opt = if sh > 0 {
            Some((shift_mask, n_w))
        } else {
            None
        };
        let attn_win_t = self.attn.forward(ctx, &win_t, mask_opt)?;
        let attn_win = ctx.to_host_f32(&attn_win_t)?;

        // Reverse window partition, reverse cyclic shift (+shift_size, +shift_size), and unpad to [B, H*W, C].
        let merged_len = checked_mul_many(&[b, hw, c], "SwinTransformerBlock merged")?;
        let mut merged = vec![0.0f32; merged_len];
        for bi in 0..b {
            let b_dst = bi * hw * c;
            for wy in 0..n_wy {
                for wx in 0..n_wx {
                    let w_idx = wy * n_wx + wx;
                    let win_base = (bi * n_w + w_idx) * win_n * c;
                    for ly in 0..m {
                        let gy = wy * m + ly;
                        let oy = (gy + sh) % hp;
                        if oy >= h {
                            continue;
                        }
                        for lx in 0..m {
                            let gx = wx * m + lx;
                            let ox = (gx + sh) % wp;
                            if ox >= w {
                                continue;
                            }
                            let src_off = win_base + (ly * m + lx) * c;
                            let dst_off = b_dst + (oy * w + ox) * c;
                            merged[dst_off..dst_off + c]
                                .copy_from_slice(&attn_win[src_off..src_off + c]);
                        }
                    }
                }
            }
        }

        let attn_x = upload_with_dtype(ctx, &merged, [b, l, c], x.dtype())?;
        let x1 = add_tensors_f32(ctx, x, &attn_x)?;
        let norm2_x = self.norm2.forward(ctx, &x1)?;
        let mlp_x = self.mlp.forward(ctx, &norm2_x)?;
        add_tensors_f32(ctx, &x1, &mlp_x)
    }
}

/// Swin 2×2 spatial `PatchMerging` (`[B, H*W, C]` -> `[B, ceil(H/2)*ceil(W/2), 2*C]`).
#[derive(Debug, Clone)]
pub struct PatchMerging {
    pub reduction: nn::Linear,
    pub norm: nn::LayerNorm,
    pub dim: usize,
}

impl PatchMerging {
    pub fn from_loader(wl: &WeightLoader, dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Config("PatchMerging dim must be >= 1".into()));
        }
        let c4 = checked_mul_many(&[4, dim], "PatchMerging 4*dim")?;
        let c2 = checked_mul_many(&[2, dim], "PatchMerging 2*dim")?;
        Ok(Self {
            reduction: load_linear_bf16(wl, "reduction", c4, c2, false)?,
            norm: load_layer_norm_bf16(wl, "norm", c4, LAYER_NORM_EPS)?,
            dim,
        })
    }

    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, usize, usize)> {
        if h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "PatchMerging requires positive h ({h}) and w ({w})"
            )));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "PatchMerging expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let hw = checked_mul_many(&[h, w], "PatchMerging h*w")?;
        if b == 0 || l != hw || c != self.dim {
            return Err(Error::Config(format!(
                "PatchMerging expects [B > 0, {hw}, {}], got [{b}, {l}, {c}]",
                self.dim
            )));
        }
        let vals = ctx.to_host_f32(x)?;
        let hp = h
            .checked_add(h % 2)
            .ok_or_else(|| Error::Config("PatchMerging Hp overflow".into()))?;
        let wp = w
            .checked_add(w % 2)
            .ok_or_else(|| Error::Config("PatchMerging Wp overflow".into()))?;
        let oh = hp / 2;
        let ow = wp / 2;
        let oh_ow = checked_mul_many(&[oh, ow], "PatchMerging oh*ow")?;
        let c4 = checked_mul_many(&[4, c], "PatchMerging 4*c")?;
        let cat_len = checked_mul_many(&[b, oh_ow, c4], "PatchMerging cat")?;
        let mut cat = vec![0.0f32; cat_len];

        for bi in 0..b {
            let src_b = bi * hw * c;
            let dst_b = bi * oh_ow * c4;
            for oy in 0..oh {
                let y0 = 2 * oy;
                let y1 = y0 + 1;
                for ox in 0..ow {
                    let x0 = 2 * ox;
                    let x1 = x0 + 1;
                    let dst_off = dst_b + (oy * ow + ox) * c4;
                    // Exact Swin order: [x0=(2y,2x), x1=(2y+1,2x), x2=(2y,2x+1), x3=(2y+1,2x+1)]
                    if y0 < h && x0 < w {
                        let s = src_b + (y0 * w + x0) * c;
                        cat[dst_off..dst_off + c].copy_from_slice(&vals[s..s + c]);
                    }
                    if y1 < h && x0 < w {
                        let s = src_b + (y1 * w + x0) * c;
                        cat[dst_off + c..dst_off + 2 * c].copy_from_slice(&vals[s..s + c]);
                    }
                    if y0 < h && x1 < w {
                        let s = src_b + (y0 * w + x1) * c;
                        cat[dst_off + 2 * c..dst_off + 3 * c].copy_from_slice(&vals[s..s + c]);
                    }
                    if y1 < h && x1 < w {
                        let s = src_b + (y1 * w + x1) * c;
                        cat[dst_off + 3 * c..dst_off + 4 * c].copy_from_slice(&vals[s..s + c]);
                    }
                }
            }
        }

        let merged = upload_with_dtype(ctx, &cat, [b, oh_ow, c4], x.dtype())?;
        let normed = self.norm.forward(ctx, &merged)?;
        let out = self.reduction.forward(ctx, &normed)?;
        Ok((out, oh, ow))
    }
}

/// One hierarchical stage of Swin Transformer (`blocks` + optional `downsample`).
#[derive(Debug, Clone)]
pub struct BasicLayer {
    pub blocks: Vec<SwinTransformerBlock>,
    pub downsample: Option<PatchMerging>,
    pub dim: usize,
    pub window_size: usize,
    pub shift_size: usize,
}

impl BasicLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        depth: usize,
        num_heads: usize,
        window_size: usize,
        mlp_ratio: f64,
        qkv_bias: bool,
        has_downsample: bool,
    ) -> Result<Self> {
        if window_size == 0 || depth == 0 {
            return Err(Error::Config(format!(
                "BasicLayer requires depth ({depth}) >= 1 and window_size ({window_size}) >= 1"
            )));
        }
        let shift_size = window_size / 2;
        let blocks_wl = wl.pp("blocks");
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let block_shift = if i.is_multiple_of(2) { 0 } else { shift_size };
            blocks.push(SwinTransformerBlock::from_loader(
                &blocks_wl.pp(i.to_string()),
                dim,
                num_heads,
                window_size,
                block_shift,
                mlp_ratio,
                qkv_bias,
            )?);
        }
        let downsample = if has_downsample {
            Some(PatchMerging::from_loader(&wl.pp("downsample"), dim)?)
        } else {
            None
        };
        Ok(Self {
            blocks,
            downsample,
            dim,
            window_size,
            shift_size,
        })
    }

    /// Returns `(stage_out, H, W, next_stage_in, next_H, next_W)`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        mut x: Tensor,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, usize, usize, Tensor, usize, usize)> {
        if h == 0 || w == 0 || self.window_size == 0 {
            return Err(Error::Config(format!(
                "BasicLayer requires positive h ({h}), w ({w}), and window_size ({})",
                self.window_size
            )));
        }
        let hp = checked_mul_many(
            &[h.div_ceil(self.window_size), self.window_size],
            "BasicLayer Hp",
        )?;
        let wp = checked_mul_many(
            &[w.div_ceil(self.window_size), self.window_size],
            "BasicLayer Wp",
        )?;
        let shift_mask = calculate_shift_mask(hp, wp, self.window_size, self.shift_size);

        for blk in &self.blocks {
            x = blk.forward(ctx, &x, h, w, &shift_mask)?;
        }

        if let Some(ref down) = self.downsample {
            let (x_down, wh, ww) = down.forward(ctx, &x, h, w)?;
            Ok((x, h, w, x_down, wh, ww))
        } else {
            Ok((x.clone(), h, w, x, h, w))
        }
    }
}

/// 4-stage `SwinTransformer` backbone (`swin_v1_l` for canonical BiRefNet).
#[derive(Debug, Clone)]
pub struct SwinTransformer {
    pub patch_embed: PatchEmbed,
    pub layers: Vec<BasicLayer>,
    pub norms: Vec<nn::LayerNorm>,
    pub num_features: [usize; 4],
}

impl SwinTransformer {
    pub fn from_loader(wl: &WeightLoader, cfg: &BiRefNetConfig) -> Result<Self> {
        cfg.validate()?;
        let num_features = cfg.backbone_stage_dims()?;
        let patch_embed = PatchEmbed::from_loader(
            &wl.pp("patch_embed"),
            cfg.in_channels,
            cfg.embed_dim,
            cfg.patch_size,
            cfg.patch_norm,
        )?;
        let layers_wl = wl.pp("layers");
        let mut layers = Vec::with_capacity(4);
        for (stage, &dim) in num_features.iter().enumerate() {
            layers.push(BasicLayer::from_loader(
                &layers_wl.pp(stage.to_string()),
                dim,
                cfg.depths[stage],
                cfg.num_heads[stage],
                cfg.window_size,
                cfg.mlp_ratio,
                cfg.qkv_bias,
                stage < 3,
            )?);
        }
        let mut norms = Vec::with_capacity(4);
        for (stage, &dim) in num_features.iter().enumerate() {
            norms.push(load_layer_norm_bf16(
                wl,
                &format!("norm{stage}"),
                dim,
                LAYER_NORM_EPS,
            )?);
        }
        Ok(Self {
            patch_embed,
            layers,
            norms,
            num_features,
        })
    }

    /// Run all 4 Swin stages and return `[x1, x2, x3, x4]` as NCHW `[B, C_i, H_i, W_i]` tensors.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<[Tensor; 4]> {
        let b = x.dim(0)?;
        let (mut cur, mut wh, mut ww) = self.patch_embed.forward(ctx, x)?;
        let mut outs = Vec::with_capacity(4);

        for (stage, layer) in self.layers.iter().enumerate() {
            let (x_out, h, w, next_x, next_h, next_w) = layer.forward(ctx, cur, wh, ww)?;
            let normed = self.norms[stage].forward(ctx, &x_out)?;
            let normed_vals = ctx.to_host_f32(&normed)?;
            let c = self.num_features[stage];
            let nchw = blc_to_nchw(&normed_vals, b, c, h, w);
            outs.push(upload_with_dtype(ctx, &nchw, [b, c, h, w], normed.dtype())?);
            cur = next_x;
            wh = next_h;
            ww = next_w;
        }

        outs.try_into()
            .map_err(|_| Error::Config("SwinTransformer expected exactly 4 stage outputs".into()))
    }
}
