//! Swin Transformer (`swin_v1_l`) backbone and strict-FP32 shared primitives on `strassen::v1`.
//!
//! Exact port of `SwinTransformer`, `PatchEmbed`, `BasicLayer`, `SwinTransformerBlock`,
//! `WindowAttention`, `PatchMerging`, and eval `BatchNorm2d` from
//! `packages/birefnet/birefnet/upstream/birefnet.py`.

use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::{self, Conv2dConfig};
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::BiRefNetConfig;

pub(crate) const LAYER_NORM_EPS: f32 = 1e-5;
pub(crate) const BATCH_NORM_EPS: f32 = 1e-5;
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

pub(crate) fn load_conv2d_f32(
    wl: &WeightLoader,
    name: &str,
    cfg: Conv2dConfig,
) -> Result<nn::Conv2d> {
    if cfg.groups == 0
        || !cfg.in_channels.is_multiple_of(cfg.groups)
        || !cfg.out_channels.is_multiple_of(cfg.groups)
    {
        return Err(Error::Config(format!(
            "conv2d {name:?}: in_channels {} and out_channels {} must both be divisible by groups {}",
            cfg.in_channels, cfg.out_channels, cfg.groups
        )));
    }
    let sub = if name.is_empty() {
        wl.clone()
    } else {
        wl.pp(name)
    };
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

pub(crate) fn load_linear_f32(
    wl: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<nn::Linear> {
    let sub = if name.is_empty() {
        wl.clone()
    } else {
        wl.pp(name)
    };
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

pub(crate) fn load_layer_norm_f32(
    wl: &WeightLoader,
    name: &str,
    dim: usize,
    eps: f32,
) -> Result<nn::LayerNorm> {
    let sub = if name.is_empty() {
        wl.clone()
    } else {
        wl.pp(name)
    };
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
// Pure-Rust Exact FP32 Elementwise, Pooling & Spatial Primitives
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
    ctx.from_host_f32(&out, x.dim_vec())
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
    ctx.from_host_f32(&out, a.dim_vec())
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
    let hw = h * w;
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
    ctx.from_host_f32(&out, [b, c, h, w])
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
    if h == 0 || w == 0 {
        return Err(Error::Config(format!(
            "adaptive_avg_pool2d_1x1 requires positive spatial dims, got ({h}, {w})"
        )));
    }
    let hw = h * w;
    let inv_hw = 1.0 / (hw as f64);
    let vals = ctx.to_host_f32(x)?;
    let mut out = vec![0.0f32; b * c];
    for bi in 0..b {
        for ci in 0..c {
            let plane = &vals[(bi * c + ci) * hw..(bi * c + ci + 1) * hw];
            let sum: f64 = plane.iter().map(|&v| f64::from(v)).sum();
            out[bi * c + ci] = (sum * inv_hw) as f32;
        }
    }
    ctx.from_host_f32(&out, [b, c, 1, 1])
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
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::Config(format!(
            "bilinear_interpolate_nchw requires positive sizes, got ({in_h},{in_w}) -> ({out_h},{out_w})"
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(x.clone());
    }
    let vals = ctx.to_host_f32(x)?;
    let out = bilinear_interpolate_planes_f32(&vals, b * c, in_h, in_w, out_h, out_w, align_corners)?;
    ctx.from_host_f32(&out, [b, c, out_h, out_w])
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
    let in_hw = in_h
        .checked_mul(in_w)
        .ok_or_else(|| Error::Config("bilinear_interpolate in_h*in_w overflow".into()))?;
    let expected = num_planes
        .checked_mul(in_hw)
        .ok_or_else(|| Error::Config("bilinear_interpolate input length overflow".into()))?;
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || src.len() != expected {
        return Err(Error::Config(format!(
            "bilinear_interpolate invalid shape: len={} for {num_planes}x{in_h}x{in_w} -> {out_h}x{out_w}",
            src.len()
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(src.to_vec());
    }
    let out_hw = out_h
        .checked_mul(out_w)
        .ok_or_else(|| Error::Config("bilinear_interpolate out_h*out_w overflow".into()))?;
    let out_len = num_planes
        .checked_mul(out_hw)
        .ok_or_else(|| Error::Config("bilinear_interpolate output length overflow".into()))?;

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
// Eval-Mode BatchNorm2d (Strict FP32)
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

    /// Execute eval-mode BatchNorm2d on `[B, C, H, W]` FP32 tensor.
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
        let proj = load_conv2d_f32(
            wl,
            "proj",
            Conv2dConfig::new(in_channels, embed_dim, (patch_size, patch_size))
                .with_stride((patch_size, patch_size))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm = if patch_norm {
            Some(load_layer_norm_f32(wl, "norm", embed_dim, LAYER_NORM_EPS)?)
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
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "PatchEmbed expects 4D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let pad_r = (self.patch_size - w % self.patch_size) % self.patch_size;
        let pad_b = (self.patch_size - h % self.patch_size) % self.patch_size;

        let x_padded = if pad_r > 0 || pad_b > 0 {
            let hp = h + pad_b;
            let wp = w + pad_r;
            let src = ctx.to_host_f32(x)?;
            let mut dst = vec![0.0f32; b * c * hp * wp];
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
            ctx.from_host_f32(&dst, [b, c, hp, wp])?
        } else {
            x.clone()
        };

        let proj_out = self.proj.forward(ctx, &x_padded)?;
        let wh = proj_out.dim(2)?;
        let ww = proj_out.dim(3)?;
        let proj_vals = ctx.to_host_f32(&proj_out)?;
        let blc = nchw_to_blc(&proj_vals, b, self.embed_dim, wh, ww);
        let mut tokens = ctx.from_host_f32(&blc, [b, wh * ww, self.embed_dim])?;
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
        if num_heads == 0 || !dim.is_multiple_of(num_heads) {
            return Err(Error::Config(format!(
                "WindowAttention dim ({dim}) must be divisible by num_heads ({num_heads})"
            )));
        }
        let head_dim = dim / num_heads;
        let table_rows = (2 * window_size - 1) * (2 * window_size - 1);
        let relative_position_bias_table =
            wl.tensor_dtype("relative_position_bias_table", [table_rows, num_heads], DType::F32)?;
        let qkv = load_linear_f32(wl, "qkv", dim, dim * 3, qkv_bias)?;
        let proj = load_linear_f32(wl, "proj", dim, dim, true)?;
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
        let [b_win, n, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let win_n = self.window_size * self.window_size;
        if n != win_n || c != self.dim {
            return Err(Error::Config(format!(
                "WindowAttention expects [B_, {win_n}, {}], got [{b_win}, {n}, {c}]",
                self.dim
            )));
        }

        let nh = self.num_heads;
        let hd = c / nh;

        let qkv_t = self.qkv.forward(ctx, x)?;
        let qkv = ctx.to_host_f32(&qkv_t)?;
        let rpb_table = ctx.to_host_f32(self.relative_position_bias_table.as_tensor())?;

        // Build [nh, N, N] relative position bias.
        let mut rpb = vec![0.0f32; nh * win_n * win_n];
        for i in 0..win_n {
            for j in 0..win_n {
                let idx = self.rel_pos_index[i * win_n + j];
                for head in 0..nh {
                    rpb[(head * win_n + i) * win_n + j] = rpb_table[idx * nh + head];
                }
            }
        }

        let mut attn_out = vec![0.0f32; b_win * win_n * c];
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

        let attn_t = ctx.from_host_f32(&attn_out, [b_win, win_n, c])?;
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
            fc1: load_linear_f32(wl, "fc1", in_features, hidden_features, true)?,
            fc2: load_linear_f32(wl, "fc2", hidden_features, in_features, true)?,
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
        if shift_size >= window_size {
            return Err(Error::Config(format!(
                "SwinTransformerBlock shift_size ({shift_size}) must be < window_size ({window_size})"
            )));
        }
        let mlp_hidden = ((dim as f64) * mlp_ratio) as usize;
        Ok(Self {
            norm1: load_layer_norm_f32(wl, "norm1", dim, LAYER_NORM_EPS)?,
            attn: WindowAttention::from_loader(
                &wl.pp("attn"),
                dim,
                window_size,
                num_heads,
                qkv_bias,
            )?,
            norm2: load_layer_norm_f32(wl, "norm2", dim, LAYER_NORM_EPS)?,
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
        let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        if l != h * w || c != self.dim {
            return Err(Error::Config(format!(
                "SwinTransformerBlock expects [{b}, {}, {}], got [{b}, {l}, {c}]",
                h * w,
                self.dim
            )));
        }

        let norm1_x = self.norm1.forward(ctx, x)?;
        let norm1_vals = ctx.to_host_f32(&norm1_x)?;

        // Pad [B, H, W, C] to multiples of window_size.
        let m = self.window_size;
        let pad_r = (m - w % m) % m;
        let pad_b = (m - h % m) % m;
        let hp = h + pad_b;
        let wp = w + pad_r;
        let n_wy = hp / m;
        let n_wx = wp / m;
        let n_w = n_wy * n_wx;
        let win_n = m * m;

        let mut padded = vec![0.0f32; b * hp * wp * c];
        for bi in 0..b {
            for y in 0..h {
                let s_off = (bi * h * w + y * w) * c;
                let d_off = (bi * hp * wp + y * wp) * c;
                padded[d_off..d_off + w * c].copy_from_slice(&norm1_vals[s_off..s_off + w * c]);
            }
        }

        // Cyclic shift (-shift_size, -shift_size) and partition into windows [B*nW, M*M, C].
        let sh = self.shift_size;
        let mut windows = vec![0.0f32; b * n_w * win_n * c];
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

        let win_t = ctx.from_host_f32(&windows, [b * n_w, win_n, c])?;
        let mask_opt = if sh > 0 {
            Some((shift_mask, n_w))
        } else {
            None
        };
        let attn_win_t = self.attn.forward(ctx, &win_t, mask_opt)?;
        let attn_win = ctx.to_host_f32(&attn_win_t)?;

        // Reverse window partition, reverse cyclic shift (+shift_size, +shift_size), and unpad to [B, H*W, C].
        let mut merged = vec![0.0f32; b * h * w * c];
        for bi in 0..b {
            let b_dst = bi * h * w * c;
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

        let attn_x = ctx.from_host_f32(&merged, [b, l, c])?;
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
        Ok(Self {
            reduction: load_linear_f32(wl, "reduction", 4 * dim, 2 * dim, false)?,
            norm: load_layer_norm_f32(wl, "norm", 4 * dim, LAYER_NORM_EPS)?,
            dim,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, h: usize, w: usize) -> Result<(Tensor, usize, usize)> {
        let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        if l != h * w || c != self.dim {
            return Err(Error::Config(format!(
                "PatchMerging expects [{b}, {}, {}], got [{b}, {l}, {c}]",
                h * w,
                self.dim
            )));
        }
        let vals = ctx.to_host_f32(x)?;
        let hp = h + (h % 2);
        let wp = w + (w % 2);
        let oh = hp / 2;
        let ow = wp / 2;
        let c4 = 4 * c;
        let mut cat = vec![0.0f32; b * oh * ow * c4];

        for bi in 0..b {
            let src_b = bi * h * w * c;
            let dst_b = bi * oh * ow * c4;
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

        let merged = ctx.from_host_f32(&cat, [b, oh * ow, c4])?;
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
        let hp = h.div_ceil(self.window_size) * self.window_size;
        let wp = w.div_ceil(self.window_size) * self.window_size;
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
            norms.push(load_layer_norm_f32(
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
            outs.push(ctx.from_host_f32(&nchw, [b, c, h, w])?);
            cur = next_x;
            wh = next_h;
            ww = next_w;
        }

        outs.try_into()
            .map_err(|_| Error::Config("SwinTransformer expected exactly 4 stage outputs".into()))
    }
}
