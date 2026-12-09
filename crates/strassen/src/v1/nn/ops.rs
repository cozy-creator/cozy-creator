//! Activations, elementwise, residual, layout, dtype, and spatial operations (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`: dispatches precompiled CUDA sidecar kernels under
//! `--features cuda` when backed by a live CUDA [`crate::v1::engine::Engine`], and executes
//! exact FP32-accumulated reference math on [`crate::v1::engine::Engine::cpu`].

#![forbid(unsafe_code)]

use crate::v1::ctx::StepCtx;
use crate::v1::tensor::{DType, DimVec, Layout, StorageRef, Tensor, normalize_axis};
use crate::{Error, Result};

/// Gate transfer function applied by [`gate_residual_in_place_with_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum GateMode {
    /// Standard AdaLN residual gate: `x += gate * y`.
    #[default]
    Linear,
    /// Tanh-bounded residual gate (e.g. Qwen-Image-2): `x += tanh(gate) * y`.
    Tanh,
}

/// Elementwise SiLU activation: `out = x * sigmoid(x)`.
pub fn silu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc_like(&x_c)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        match x_c.dtype() {
            DType::Bf16 => cuda.ops().silu_bf16(
                x_va,
                out_va,
                x_c.numel() as i64,
                cuda.compute_stream(),
            )?,
            DType::F32 => cuda.ops().silu_f32(
                x_va,
                out_va,
                x_c.numel() as i64,
                cuda.compute_stream(),
            )?,
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::silu requires BF16 or F32 (got {dt})"
                )));
            }
        }
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let res: Vec<f32> = vals.into_iter().map(|v| v / (1.0 + (-v).exp())).collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Elementwise approximate GeLU (tanh approximation):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_tanh(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc_like(&x_c)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::gelu_tanh currently requires BF16 (got {})",
                x_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        cuda.ops()
            .gelu_tanh_bf16(x_va, out_va, x_c.numel() as i64, cuda.compute_stream())?;
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let res: Vec<f32> = vals.into_iter().map(gelu_tanh_scalar).collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

#[inline]
pub(crate) fn gelu_tanh_scalar(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Pure-Rust `erf(x)` via Abramowitz & Stegun 7.1.26 (max error `< 1.5e-7`, zero external deps).
#[inline]
pub(crate) fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact `GELU(approximate="none")` (`0.5 * x * (1 + erf(x / sqrt(2)))`), matching CUDA
/// `geglu_bf16_kernel` (`strassen_conv_vae.cu`).
#[inline]
pub(crate) fn gelu_erf_scalar(x: f32) -> f32 {
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// Fused SwiGLU activation over `[..., 2 * inner_dim] -> [..., inner_dim]`.
///
/// - When `gate_first == true`: `silu(x[..., :inner]) * x[..., inner:]`.
/// - When `gate_first == false`: `x[..., :inner] * silu(x[..., inner:])`.
pub fn swiglu(ctx: &StepCtx, x: &Tensor, gate_first: bool) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config("nn::swiglu requires rank >= 1".into()));
    }
    let last = x.dim(-1)?;
    if last == 0 || !last.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "nn::swiglu requires even positive last dim, got {last} in shape {:?}",
            x.shape()
        )));
    }
    let inner = last / 2;
    let x_c = contiguous(ctx, x)?;
    let mut out_shape = x_c.dim_vec();
    out_shape.as_mut_slice()[x_c.ndim() - 1] = inner;
    let out = ctx.alloc(out_shape, x_c.dtype())?;
    let rows = x_c.numel() / last;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::swiglu currently requires BF16 (got {})",
                x_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        cuda.ops().silu_mul_bf16(
            x_va,
            None,
            out_va,
            rows as i64,
            inner as i32,
            last as i64,
            inner as i64,
            gate_first,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = Vec::with_capacity(rows * inner);
    for r in 0..rows {
        let row = &vals[r * last..(r + 1) * last];
        for c in 0..inner {
            let (g, u) = if gate_first {
                (row[c], row[inner + c])
            } else {
                (row[inner + c], row[c])
            };
            res.push((g / (1.0 + (-g).exp())) * u);
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused SwiGLU activation over separate `gate` and `up` tensors of identical shape and dtype:
/// `out = silu(gate) * up` (calls `silu_mul_bf16` directly on CUDA with zero `nn::cat` copy!).
pub fn swiglu_split(ctx: &StepCtx, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gate.validate_live()?;
    up.validate_live()?;
    if gate.ndim() == 0 {
        return Err(Error::Config("nn::swiglu_split requires rank >= 1".into()));
    }
    if gate.shape() != up.shape() {
        return Err(Error::Config(format!(
            "nn::swiglu_split shape mismatch: gate={:?}, up={:?}",
            gate.shape(),
            up.shape()
        )));
    }
    if gate.dtype() != up.dtype() {
        return Err(Error::Config(format!(
            "nn::swiglu_split dtype mismatch: gate={}, up={}",
            gate.dtype(),
            up.dtype()
        )));
    }
    let inner = gate.dim(-1)?;
    if inner == 0 {
        return Err(Error::Config(format!(
            "nn::swiglu_split requires positive last dim, got shape {:?}",
            gate.shape()
        )));
    }
    let gate_c = contiguous(ctx, gate)?;
    let up_c = contiguous(ctx, up)?;
    let out = ctx.alloc_like(&gate_c)?;
    #[cfg(feature = "cuda")]
    let rows = gate_c.numel() / inner;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if gate_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::swiglu_split currently requires BF16 (got {})",
                gate_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let gate_va = cuda.resolve_va(&gate_c)?;
        let up_va = cuda.resolve_va(&up_c)?;
        let out_va = cuda.resolve_va(&out)?;
        cuda.ops().silu_mul_bf16(
            gate_va,
            Some(up_va),
            out_va,
            rows as i64,
            inner as i32,
            inner as i64,
            inner as i64,
            true,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let g_vals = ctx.engine().read_tensor_f32_cpu(&gate_c)?;
    let u_vals = ctx.engine().read_tensor_f32_cpu(&up_c)?;
    let res: Vec<f32> = g_vals
        .iter()
        .zip(u_vals.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

#[inline]
pub(crate) fn situ_scalar(g: f32, u: f32) -> f32 {
    let sig_g = 1.0 / (1.0 + (-g).exp());
    let soft_g = 4.0 * (g * 0.25).tanh() * sig_g;
    let soft_u = 25.0 * (u / 25.0).tanh();
    soft_g * soft_u
}

/// Fused SiTU activation over `[..., 2 * inner_dim] -> [..., inner_dim]` (`moss-image` / `krea-2`):
/// `(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))`.
///
/// - When `gate_first == true`: `g = x[..., :inner]`, `u = x[..., inner:]`.
/// - When `gate_first == false`: `u = x[..., :inner]`, `g = x[..., inner:]`.
pub fn situ(ctx: &StepCtx, x: &Tensor, gate_first: bool) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config("nn::situ requires rank >= 1".into()));
    }
    let last = x.dim(-1)?;
    if last == 0 || !last.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "nn::situ requires even positive last dim, got {last} in shape {:?}",
            x.shape()
        )));
    }
    let inner = last / 2;
    let x_c = contiguous(ctx, x)?;
    let mut out_shape = x_c.dim_vec();
    out_shape.as_mut_slice()[x_c.ndim() - 1] = inner;
    let out = ctx.alloc(out_shape, x_c.dtype())?;
    let rows = x_c.numel() / last;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::situ currently requires BF16 (got {})",
                x_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().situ_bf16(
            cuda.resolve_va(&x_c)?,
            None,
            cuda.resolve_va(&out)?,
            rows as i64,
            inner as i32,
            last as i64,
            inner as i64,
            gate_first,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = Vec::with_capacity(rows * inner);
    for r in 0..rows {
        let row = &vals[r * last..(r + 1) * last];
        for c in 0..inner {
            let (g, u) = if gate_first {
                (row[c], row[inner + c])
            } else {
                (row[inner + c], row[c])
            };
            res.push(situ_scalar(g, u));
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused SiTU activation over separate `gate` and `up` tensors of identical shape and dtype:
/// `out = (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(up / 25))`.
pub fn situ_split(ctx: &StepCtx, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gate.validate_live()?;
    up.validate_live()?;
    if gate.ndim() == 0 {
        return Err(Error::Config("nn::situ_split requires rank >= 1".into()));
    }
    if gate.shape() != up.shape() {
        return Err(Error::Config(format!(
            "nn::situ_split shape mismatch: gate={:?}, up={:?}",
            gate.shape(),
            up.shape()
        )));
    }
    if gate.dtype() != up.dtype() {
        return Err(Error::Config(format!(
            "nn::situ_split dtype mismatch: gate={}, up={}",
            gate.dtype(),
            up.dtype()
        )));
    }
    let inner = gate.dim(-1)?;
    if inner == 0 {
        return Err(Error::Config(format!(
            "nn::situ_split requires positive last dim, got shape {:?}",
            gate.shape()
        )));
    }
    let gate_c = contiguous(ctx, gate)?;
    let up_c = contiguous(ctx, up)?;
    let out = ctx.alloc_like(&gate_c)?;
    #[cfg(feature = "cuda")]
    let rows = gate_c.numel() / inner;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if gate_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::situ_split currently requires BF16 (got {})",
                gate_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().situ_bf16(
            cuda.resolve_va(&gate_c)?,
            Some(cuda.resolve_va(&up_c)?),
            cuda.resolve_va(&out)?,
            rows as i64,
            inner as i32,
            inner as i64,
            inner as i64,
            true,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let g_vals = ctx.engine().read_tensor_f32_cpu(&gate_c)?;
    let u_vals = ctx.engine().read_tensor_f32_cpu(&up_c)?;
    let res: Vec<f32> = g_vals
        .iter()
        .zip(u_vals.iter())
        .map(|(&g, &u)| situ_scalar(g, u))
        .collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Elementwise sigmoid-gated multiply (`moss-image` / `krea-2`):
/// `out = x * sigmoid(gate)`.
pub fn sigmoid_mul(ctx: &StepCtx, x: &Tensor, gate: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    gate.validate_live()?;
    if x.shape() != gate.shape() {
        return Err(Error::Config(format!(
            "nn::sigmoid_mul shape mismatch: x={:?}, gate={:?}",
            x.shape(),
            gate.shape()
        )));
    }
    if x.dtype() != gate.dtype() {
        return Err(Error::Config(format!(
            "nn::sigmoid_mul dtype mismatch: x={}, gate={}",
            x.dtype(),
            gate.dtype()
        )));
    }
    let x_c = contiguous(ctx, x)?;
    let g_c = contiguous(ctx, gate)?;
    let out = ctx.alloc_like(&x_c)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::sigmoid_mul currently requires BF16 (got {})",
                x_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().sigmoid_mul_bf16(
            cuda.resolve_va(&x_c)?,
            cuda.resolve_va(&g_c)?,
            cuda.resolve_va(&out)?,
            x_c.numel() as i64,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let g_vals = ctx.engine().read_tensor_f32_cpu(&g_c)?;
    let res: Vec<f32> = x_vals
        .iter()
        .zip(g_vals.iter())
        .map(|(&xv, &gv)| xv / (1.0 + (-gv).exp()))
        .collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Pure affine AdaLN modulation without normalization:
/// `out = x * (1 + scale) + shift`.
///
/// Supports broadcast `[D]`, `[1, D]`, per-frame `[F, D]`, and per-token `[S, D]` modulation
/// shapes on both CPU and CUDA (100% CUDA Graph safe, zero host `ones` tensor required).
pub fn affine_modulate(
    ctx: &StepCtx,
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
) -> Result<Tensor> {
    x.validate_live()?;
    shift.validate_live()?;
    scale.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config(
            "nn::affine_modulate requires rank >= 1".into(),
        ));
    }
    if x.dtype() != shift.dtype() || x.dtype() != scale.dtype() {
        return Err(Error::Config(format!(
            "nn::affine_modulate dtype mismatch: x={}, shift={}, scale={}",
            x.dtype(),
            shift.dtype(),
            scale.dtype()
        )));
    }
    let cols = x.dim(-1)?;
    let x_c = contiguous(ctx, x)?;
    let rows = x_c.numel() / cols.max(1);
    let (shift_rows, rows_per_shift) =
        resolve_rows_per_mod("nn::affine_modulate(shift)", rows, cols, shift)?;
    let (scale_rows, rows_per_scale) =
        resolve_rows_per_mod("nn::affine_modulate(scale)", rows, cols, scale)?;
    let out = ctx.alloc_like(&x_c)?;
    if rows == 0 || cols == 0 {
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::affine_modulate currently requires BF16 (got {})",
                x_c.dtype()
            )));
        }
        let mut out_mut = out;
        copy_into(ctx, &x_c, &mut out_mut)?;
        gate_residual_in_place(ctx, &mut out_mut, &x_c, Some(scale))?;
        let sh_c = contiguous(ctx, shift)?;
        if shift_rows == rows {
            let sh_view = if sh_c.shape() == out_mut.shape() {
                sh_c
            } else {
                sh_c.view(out_mut.dim_vec())?
            };
            add_in_place(ctx, &mut out_mut, &sh_view)?;
        } else {
            let cuda = ctx.engine().cuda_inner()?;
            let out_va = cuda.resolve_va(&out_mut)?;
            let sh_va = cuda.resolve_va(&sh_c)?;
            let rpf = rows_per_shift.max(1) as usize;
            let row_bytes = (cols * DType::Bf16.byte_size()) as u64;
            for f in 0..shift_rows {
                let dst_va = out_va + (f * rpf) as u64 * row_bytes;
                let bias_va = sh_va + f as u64 * row_bytes;
                if cuda
                    .ops()
                    .add_bias_bf16(
                        dst_va,
                        bias_va,
                        rpf as i64,
                        cols as i32,
                        cuda.compute_stream(),
                    )
                    .is_err()
                {
                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                        Error::Kernel(
                            "CUDA sidecar missing strassen_add_bias_bf16 for nn::affine_modulate"
                                .into(),
                        )
                    })?;
                    conv_ops.add_bias_bf16(dst_va, bias_va, rpf, cols, cuda.compute_stream())?;
                }
            }
        }
        return Ok(out_mut);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let sh_vals = ctx.engine().read_tensor_f32_cpu(shift)?;
    let sc_vals = ctx.engine().read_tensor_f32_cpu(scale)?;
    let rps_sh = rows_per_shift.max(1) as usize;
    let rps_sc = rows_per_scale.max(1) as usize;
    let mut res = Vec::with_capacity(x_vals.len());
    for r in 0..rows {
        let mr_sh = (r / rps_sh).min(shift_rows - 1);
        let mr_sc = (r / rps_sc).min(scale_rows - 1);
        for c in 0..cols {
            let xv = x_vals[r * cols + c];
            let sc = sc_vals[mr_sc * cols + c];
            let sh = sh_vals[mr_sh * cols + c];
            res.push(xv * (1.0 + sc) + sh);
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused GeGLU activation over `[..., 2 * inner_dim] -> [..., inner_dim]`:
/// `x[..., :inner] * gelu_erf(x[..., inner:])` (exact `GELU(approximate="none")`, matching
/// CUDA `geglu_bf16_kernel` in `strassen_conv_vae.cu`).
pub fn geglu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config("nn::geglu requires rank >= 1".into()));
    }
    let last = x.dim(-1)?;
    if last == 0 || !last.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "nn::geglu requires even positive last dim, got {last} in shape {:?}",
            x.shape()
        )));
    }
    let inner = last / 2;
    let x_c = contiguous(ctx, x)?;
    let mut out_shape = x_c.dim_vec();
    out_shape.as_mut_slice()[x_c.ndim() - 1] = inner;
    let out = ctx.alloc(out_shape, x_c.dtype())?;
    let rows = x_c.numel() / last;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::geglu currently requires BF16 (got {})",
                x_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA sidecar missing strassen_conv_vae bundle for nn::geglu".into())
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.geglu_bf16(x_va, out_va, rows, inner, cuda.compute_stream())?;
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = Vec::with_capacity(rows * inner);
    for r in 0..rows {
        let row = &vals[r * last..(r + 1) * last];
        for c in 0..inner {
            res.push(row[c] * gelu_erf_scalar(row[inner + c]));
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Strict-FP32-capable Snake1D periodic activation for Audio VAEs / BigVGAN / LTX vocoder:
/// `out[b, c, t] = x[b, c, t] + (1 / beta[c]) * sin^2(alpha[c] * x[b, c, t])`.
///
/// Input `x` has shape `[B, C, L]`; `alpha` (and optional `beta`, defaulting to `alpha`) have
/// shape `[C]` or `[1, C, 1]`. Preserves strict FP32 precision without silent BF16 downcasting.
pub fn snake1d(
    ctx: &StepCtx,
    x: &Tensor,
    alpha: &Tensor,
    beta: Option<&Tensor>,
) -> Result<Tensor> {
    x.validate_live()?;
    alpha.validate_live()?;
    if let Some(b) = beta {
        b.validate_live()?;
    }
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::snake1d expects 3D [B, C, L] input, got shape {:?}",
            x.shape()
        )));
    }
    let (batch, channels, length) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    if alpha.numel() != channels {
        return Err(Error::Config(format!(
            "nn::snake1d alpha numel {} != channels {channels}",
            alpha.numel()
        )));
    }
    if let Some(b) = beta
        && b.numel() != channels
    {
        return Err(Error::Config(format!(
            "nn::snake1d beta numel {} != channels {channels}",
            b.numel()
        )));
    }

    let x_c = contiguous(ctx, x)?;
    let a_c = contiguous(ctx, alpha)?;
    let b_c = match beta {
        Some(b) => Some(contiguous(ctx, b)?),
        None => None,
    };
    let out = ctx.alloc_like(&x_c)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::F32
            || a_c.dtype() != DType::F32
            || b_c.as_ref().is_some_and(|b| b.dtype() != DType::F32)
        {
            return Err(Error::Unsupported(format!(
                "CUDA nn::snake1d requires strict F32 tensors (got x={}, alpha={}; never silently downcasts to BF16)",
                x_c.dtype(),
                a_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_c)?;
        let a_va = cuda.resolve_va(&a_c)?;
        let out_va = cuda.resolve_va(&out)?;
        match &b_c {
            None => cuda.ops().snake1d_f32(
                x_va,
                a_va,
                out_va,
                batch as i32,
                channels as i32,
                length as i64,
                cuda.compute_stream(),
            )?,
            Some(b) => {
                let b_va = cuda.resolve_va(b)?;
                cuda.ops().snake_beta_f32(
                    x_va,
                    a_va,
                    Some(b_va),
                    out_va,
                    batch as i32,
                    channels as i32,
                    length as i64,
                    false,
                    cuda.compute_stream(),
                )?;
            }
        }
        return Ok(out);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let a_vals = ctx.engine().read_tensor_f32_cpu(&a_c)?;
    let b_vals = match &b_c {
        Some(b) => ctx.engine().read_tensor_f32_cpu(b)?,
        None => a_vals.clone(),
    };
    let mut res = Vec::with_capacity(x_vals.len());
    for n in 0..batch {
        for c in 0..channels {
            let a = a_vals[c];
            let inv_b = 1.0 / (b_vals[c] + 1e-9);
            let base = (n * channels + c) * length;
            for t in 0..length {
                let v = x_vals[base + t];
                let s = (a * v).sin();
                res.push(v + inv_b * s * s);
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Strict-FP32 BigVGAN `SnakeBeta` activation for Audio VAEs / Vocoders on `[B, C, L]`:
/// - `alpha_logscale == true`:  `x + (1 / (exp(beta[c]) + 1e-9)) * sin^2(exp(alpha[c]) * x)`
/// - `alpha_logscale == false`: `x + (1 / (beta[c] + 1e-9)) * sin^2(alpha[c] * x)`
pub fn snake_beta(
    ctx: &StepCtx,
    x: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    alpha_logscale: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    alpha.validate_live()?;
    beta.validate_live()?;
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::snake_beta expects 3D [B, C, L] input, got shape {:?}",
            x.shape()
        )));
    }
    let (batch, channels, length) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    if alpha.numel() != channels {
        return Err(Error::Config(format!(
            "nn::snake_beta alpha numel {} != channels {channels}",
            alpha.numel()
        )));
    }
    if beta.numel() != channels {
        return Err(Error::Config(format!(
            "nn::snake_beta beta numel {} != channels {channels}",
            beta.numel()
        )));
    }

    let x_c = contiguous(ctx, x)?;
    let a_c = contiguous(ctx, alpha)?;
    let b_c = contiguous(ctx, beta)?;
    let out = ctx.alloc_like(&x_c)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::F32 || a_c.dtype() != DType::F32 || b_c.dtype() != DType::F32 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::snake_beta requires strict F32 tensors (got x={}, alpha={}, beta={}; never silently downcasts to BF16)",
                x_c.dtype(),
                a_c.dtype(),
                b_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().snake_beta_f32(
            cuda.resolve_va(&x_c)?,
            cuda.resolve_va(&a_c)?,
            Some(cuda.resolve_va(&b_c)?),
            cuda.resolve_va(&out)?,
            batch as i32,
            channels as i32,
            length as i64,
            alpha_logscale,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let a_vals = ctx.engine().read_tensor_f32_cpu(&a_c)?;
    let b_vals = ctx.engine().read_tensor_f32_cpu(&b_c)?;
    let mut res = Vec::with_capacity(x_vals.len());
    for n in 0..batch {
        for c in 0..channels {
            let a = if alpha_logscale {
                a_vals[c].exp()
            } else {
                a_vals[c]
            };
            let b = if alpha_logscale {
                b_vals[c].exp()
            } else {
                b_vals[c]
            };
            let inv_b = 1.0 / (b + 1e-9);
            let base = (n * channels + c) * length;
            for t in 0..length {
                let v = x_vals[base + t];
                let s = (a * v).sin();
                res.push(v + inv_b * s * s);
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// 4-for-1 H3 Video/Image VAE asymmetric reflect spatial pad `(pad_l, pad_r, pad_t, pad_b)` +
/// causal zero temporal prepend `pad_t_left` on 5D `[N, C, T, H, W]` (supports both BF16 & FP32).
pub fn causal_pad3d(
    ctx: &StepCtx,
    x: &Tensor,
    pad_t_left: usize,
    spatial_pad: (usize, usize, usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Error::Config(format!(
            "nn::causal_pad3d expects 5D [N, C, T, H, W] input, got shape {:?}",
            x.shape()
        )));
    }
    let (n, c, t_in, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let (pad_l, pad_r, pad_t, pad_b) = spatial_pad;
    if (pad_l > 0 && pad_l >= w_in)
        || (pad_r > 0 && pad_r >= w_in)
        || (pad_t > 0 && pad_t >= h_in)
        || (pad_b > 0 && pad_b >= h_in)
    {
        return Err(Error::Config(format!(
            "nn::causal_pad3d reflect pad {spatial_pad:?} must be strictly less than spatial dims (H={h_in}, W={w_in})"
        )));
    }
    let x_c = contiguous(ctx, x)?;
    let t_out = t_in + pad_t_left;
    let h_out = h_in + pad_t + pad_b;
    let w_out = w_in + pad_l + pad_r;
    let out = ctx.alloc([n, c, t_out, h_out, w_out], x_c.dtype())?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let is_fp32 = match x_c.dtype() {
            DType::Bf16 => false,
            DType::F32 => true,
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::causal_pad3d requires BF16 or F32 (got {dt})"
                )));
            }
        };
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().causal_pad3d_bf16_f32(
            cuda.resolve_va(&x_c)?,
            cuda.resolve_va(&out)?,
            n as i32,
            c as i32,
            t_in as i32,
            h_in as i32,
            w_in as i32,
            pad_t_left as i32,
            pad_l as i32,
            pad_r as i32,
            pad_t as i32,
            pad_b as i32,
            is_fp32,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let reflect = |idx: isize, dim: usize| -> usize {
        if idx < 0 {
            (-idx) as usize
        } else if idx >= dim as isize {
            (2 * (dim as isize - 1) - idx) as usize
        } else {
            idx as usize
        }
    };
    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; n * c * t_out * h_out * w_out];
    for bi in 0..n {
        for ci in 0..c {
            let nc = bi * c + ci;
            for ot in pad_t_left..t_out {
                let it = ot - pad_t_left;
                for oh in 0..h_out {
                    let ih = reflect(oh as isize - pad_t as isize, h_in);
                    for ow in 0..w_out {
                        let iw = reflect(ow as isize - pad_l as isize, w_in);
                        let src_idx = (((nc * t_in + it) * h_in) + ih) * w_in + iw;
                        let dst_idx = (((nc * t_out + ot) * h_out) + oh) * w_out + ow;
                        res[dst_idx] = vals[src_idx];
                    }
                }
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Resolve per-row modulation stride `rows_per_mod` for a modulation/gate tensor broadcast over
/// a flattened `[rows, cols]` activation tensor.
pub(crate) fn resolve_rows_per_mod(
    op_name: &str,
    rows: usize,
    cols: usize,
    mod_t: &Tensor,
) -> Result<(usize, i64)> {
    let n = mod_t.numel();
    if cols == 0 || !n.is_multiple_of(cols) {
        return Err(Error::Config(format!(
            "{op_name}: modulation shape {:?} (numel={n}) is not divisible by feature dim {cols}",
            mod_t.shape()
        )));
    }
    let mod_rows = n / cols;
    if mod_rows == 0 {
        return Err(Error::Config(format!(
            "{op_name}: modulation tensor cannot be empty"
        )));
    }
    if mod_rows == 1 {
        Ok((1, rows.max(1) as i64))
    } else if rows.is_multiple_of(mod_rows) {
        Ok((mod_rows, (rows / mod_rows) as i64))
    } else {
        Err(Error::Config(format!(
            "{op_name}: activation rows {rows} is not divisible by modulation rows {mod_rows} (shape {:?})",
            mod_t.shape()
        )))
    }
}

/// Fused in-place gated residual update: `x += gate? * y` (linear gate mode).
pub fn gate_residual_in_place(
    ctx: &StepCtx,
    x: &mut Tensor,
    y: &Tensor,
    gate: Option<&Tensor>,
) -> Result<()> {
    gate_residual_in_place_with_mode(ctx, x, y, gate, GateMode::Linear)
}

/// Fused in-place gated residual update with selectable [`GateMode`] (`Linear` or `Tanh`).
pub fn gate_residual_in_place_with_mode(
    ctx: &StepCtx,
    x: &mut Tensor,
    y: &Tensor,
    gate: Option<&Tensor>,
    mode: GateMode,
) -> Result<()> {
    x.validate_live()?;
    y.validate_live()?;
    if let Some(g) = gate {
        g.validate_live()?;
    }
    if x.shape() != y.shape() {
        return Err(Error::Config(format!(
            "gate_residual_in_place shape mismatch: x={:?}, y={:?}",
            x.shape(),
            y.shape()
        )));
    }
    if x.dtype() != y.dtype() {
        return Err(Error::Config(format!(
            "gate_residual_in_place dtype mismatch: x={}, y={}",
            x.dtype(),
            y.dtype()
        )));
    }
    if x.ndim() == 0 {
        return Err(Error::Config(
            "gate_residual_in_place requires rank >= 1".into(),
        ));
    }
    let cols = x.dim(-1)?;
    let rows = x.numel() / cols.max(1);
    let (gate_rows, rows_per_gate) = match gate {
        Some(g) => resolve_rows_per_mod("gate_residual_in_place", rows, cols, g)?,
        None => (0, rows.max(1) as i64),
    };

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(Error::Config(
                "CUDA gate_residual_in_place requires contiguous x and y".into(),
            ));
        }
        if x.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA gate_residual_in_place currently requires BF16 (got {})",
                x.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let g_c = match gate {
            Some(g) => {
                if g.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA gate_residual_in_place requires BF16 gate (got {})",
                        g.dtype()
                    )));
                }
                Some(contiguous(ctx, g)?)
            }
            None => None,
        };
        // Resolve `x_va` and `y_va` strictly AFTER `g_c` contiguous allocation!
        let x_va = cuda.resolve_va(x)?;
        let y_va = cuda.resolve_va(y)?;
        let g_va = match &g_c {
            Some(g) => Some(cuda.resolve_va(g)?),
            None => None,
        };
        match mode {
            GateMode::Linear => cuda.ops().fused_gate_residual_bf16(
                x_va,
                x_va,
                y_va,
                g_va,
                rows as i64,
                cols as i32,
                rows_per_gate,
                cuda.compute_stream(),
            )?,
            GateMode::Tanh => {
                if g_va.is_some() {
                    cuda.ops().fused_tanh_gate_residual_bf16(
                        x_va,
                        x_va,
                        y_va,
                        g_va,
                        rows as i64,
                        cols as i32,
                        rows_per_gate,
                        cuda.compute_stream(),
                    )?;
                } else {
                    cuda.ops().fused_gate_residual_bf16(
                        x_va,
                        x_va,
                        y_va,
                        None,
                        rows as i64,
                        cols as i32,
                        rows_per_gate,
                        cuda.compute_stream(),
                    )?;
                }
            }
        }
        return Ok(());
    }

    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let y_vals = ctx.engine().read_tensor_f32_cpu(y)?;
    let g_vals = match gate {
        Some(g) => Some(ctx.engine().read_tensor_f32_cpu(g)?),
        None => None,
    };
    let rpg = rows_per_gate as usize;
    for r in 0..rows {
        let g_row = if gate_rows > 0 { (r / rpg).min(gate_rows - 1) } else { 0 };
        for c in 0..cols {
            let idx = r * cols + c;
            let gv = match &g_vals {
                Some(g) => {
                    let raw = g[g_row * cols + c];
                    match mode {
                        GateMode::Linear => raw,
                        GateMode::Tanh => raw.tanh(),
                    }
                }
                None => 1.0,
            };
            x_vals[idx] += gv * y_vals[idx];
        }
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// In-place elementwise addition: `x += y`.
pub fn add_in_place(ctx: &StepCtx, x: &mut Tensor, y: &Tensor) -> Result<()> {
    x.validate_live()?;
    y.validate_live()?;
    if x.shape() != y.shape() {
        return Err(Error::Config(format!(
            "add_in_place shape mismatch: x={:?}, y={:?}",
            x.shape(),
            y.shape()
        )));
    }
    if x.dtype() != y.dtype() {
        return Err(Error::Config(format!(
            "add_in_place dtype mismatch: x={}, y={}",
            x.dtype(),
            y.dtype()
        )));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(Error::Config(
                "CUDA add_in_place requires contiguous tensors".into(),
            ));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        let y_va = cuda.resolve_va(y)?;
        match x.dtype() {
            DType::F32 => {
                cuda.ops()
                    .add_f32_inplace(x_va, y_va, x.numel() as i64, cuda.compute_stream())?;
                return Ok(());
            }
            DType::Bf16 => {
                if let Some(conv_ops) = cuda.conv_vae_ops() {
                    conv_ops.add_residual_bf16(
                        x_va,
                        x_va,
                        y_va,
                        x.numel(),
                        cuda.compute_stream(),
                    )?;
                    return Ok(());
                }
                let cols = x.dim(-1)?;
                let rows = x.numel() / cols.max(1);
                cuda.ops().fused_gate_residual_bf16(
                    x_va,
                    x_va,
                    y_va,
                    None,
                    rows as i64,
                    cols as i32,
                    rows.max(1) as i64,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA add_in_place requires BF16 or F32 (got {dt})"
                )));
            }
        }
    }

    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let y_vals = ctx.engine().read_tensor_f32_cpu(y)?;
    for (xv, yv) in x_vals.iter_mut().zip(y_vals.iter()) {
        *xv += *yv;
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// In-place scalar multiplication: `x *= scale`.
pub fn scale_in_place(ctx: &StepCtx, x: &mut Tensor, scale: f32) -> Result<()> {
    x.validate_live()?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() {
            return Err(Error::Unsupported(format!(
                "CUDA scale_in_place requires contiguous tensor (got contiguous=false, dtype={})",
                x.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        match x.dtype() {
            DType::F32 => {
                cuda.ops()
                    .scale_f32_inplace(x_va, scale, x.numel() as i64, cuda.compute_stream())?;
                return Ok(());
            }
            DType::Bf16 => {
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA sidecar missing strassen_conv_vae bundle for scale_in_place".into(),
                    )
                })?;
                conv_ops.scale_bf16(x_va, x_va, scale, x.numel(), cuda.compute_stream())?;
                return Ok(());
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA scale_in_place requires BF16 or F32 (got {dt})"
                )));
            }
        }
    }

    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    for v in &mut x_vals {
        *v *= scale;
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// In-place elementwise clamp: `x = clamp(x, min, max)` (CPU & CUDA for F32 and BF16).
pub fn clamp_in_place(ctx: &StepCtx, x: &mut Tensor, min: f32, max: f32) -> Result<()> {
    x.validate_live()?;
    if min.is_nan() || max.is_nan() || min > max {
        return Err(Error::Config(format!(
            "clamp_in_place invalid bounds: min={min}, max={max} (requires min <= max)"
        )));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() {
            return Err(Error::Config(
                "CUDA clamp_in_place requires a contiguous tensor".into(),
            ));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        match x.dtype() {
            DType::F32 => {
                cuda.ops().clamp_f32_inplace(
                    x_va,
                    min,
                    max,
                    x.numel() as i64,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            DType::Bf16 => {
                cuda.ops().clamp_bf16_inplace(
                    x_va,
                    min,
                    max,
                    x.numel() as i64,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA clamp_in_place requires F32 or BF16 (got {dt})"
                )));
            }
        }
    }

    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    for v in &mut x_vals {
        *v = v.clamp(min, max);
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// 2D nearest-neighbor spatial upsampling on `[N, C, H, W]` -> `[N, C, H*scale, W*scale]`.
pub fn upsample_nearest_2d(ctx: &StepCtx, x: &Tensor, scale_factor: usize) -> Result<Tensor> {
    x.validate_live()?;
    if scale_factor == 0 {
        return Err(Error::Config(
            "upsample_nearest_2d scale_factor must be >= 1".into(),
        ));
    }
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "upsample_nearest_2d expects 4D [N, C, H, W] tensor, got {:?}",
            x.shape()
        )));
    }
    if scale_factor == 1 {
        return contiguous(ctx, x);
    }
    let (n, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let x_c = contiguous(ctx, x)?;
    let out = ctx
        .alloc([n, c, h * scale_factor, w * scale_factor], x_c.dtype())?
        .with_layout(Layout::Nchw);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if scale_factor != 2 || x_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA upsample_nearest_2d currently supports scale_factor=2 BF16 (got scale={scale_factor}, dtype={})",
                x_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA sidecar missing strassen_conv_vae bundle for upsample_nearest_2d".into(),
            )
        })?;
        let src_va = cuda.resolve_va(&x_c)?;
        let dst_va = cuda.resolve_va(&out)?;
        conv_ops.upsample_nearest_2x_bf16(src_va, dst_va, n, c, h, w, cuda.compute_stream())?;
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let h_out = h * scale_factor;
    let w_out = w * scale_factor;
    let mut res = vec![0.0f32; n * c * h_out * w_out];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                let ih = oh / scale_factor;
                for ow in 0..w_out {
                    let iw = ow / scale_factor;
                    let src_idx = ((bi * c + ci) * h + ih) * w + iw;
                    let dst_idx = ((bi * c + ci) * h_out + oh) * w_out + ow;
                    res[dst_idx] = vals[src_idx];
                }
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Flow-matching Euler integration step in-place: `x += dt * pred`.
pub fn euler_step_in_place(ctx: &StepCtx, x: &mut Tensor, pred: &Tensor, dt: f32) -> Result<()> {
    x.validate_live()?;
    pred.validate_live()?;
    if x.shape() != pred.shape() {
        return Err(Error::Config(format!(
            "euler_step_in_place shape mismatch: x={:?}, pred={:?}",
            x.shape(),
            pred.shape()
        )));
    }
    if x.dtype() != pred.dtype() {
        return Err(Error::Config(format!(
            "euler_step_in_place dtype mismatch: x={}, pred={}",
            x.dtype(),
            pred.dtype()
        )));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || !pred.is_contiguous() || x.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(
                "CUDA euler_step_in_place requires contiguous BF16 tensors".into(),
            ));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        let p_va = cuda.resolve_va(pred)?;
        cuda.ops()
            .euler_step_bf16(x_va, p_va, dt, x.numel() as i64, cuda.compute_stream())?;
        return Ok(());
    }

    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let p_vals = ctx.engine().read_tensor_f32_cpu(pred)?;
    for (xv, pv) in x_vals.iter_mut().zip(p_vals.iter()) {
        *xv += dt * *pv;
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// Concatenate `tensors` along `dim` into a newly allocated contiguous scratch tensor.
pub fn cat(ctx: &StepCtx, tensors: &[&Tensor], dim: isize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(Error::Config("nn::cat requires at least one tensor".into()));
    }
    for t in tensors {
        t.validate_live()?;
    }
    let first = tensors[0];
    let ndim = first.ndim();
    let axis = normalize_axis(dim, ndim)?;
    let dtype = first.dtype();
    let mut out_shape = first.dim_vec();
    let mut total_axis = 0usize;
    for t in tensors {
        if t.ndim() != ndim {
            return Err(Error::Config(format!(
                "nn::cat rank mismatch: expected {ndim}, got {}",
                t.ndim()
            )));
        }
        if t.dtype() != dtype {
            return Err(Error::Config(format!(
                "nn::cat dtype mismatch: expected {dtype}, got {}",
                t.dtype()
            )));
        }
        for ax in 0..ndim {
            if ax != axis && t.shape()[ax] != first.shape()[ax] {
                return Err(Error::Config(format!(
                    "nn::cat shape mismatch on axis {ax}: expected {:?}, got {:?}",
                    first.shape(),
                    t.shape()
                )));
            }
        }
        total_axis = total_axis
            .checked_add(t.shape()[axis])
            .ok_or_else(|| Error::Config("nn::cat axis size overflow".into()))?;
    }
    out_shape.as_mut_slice()[axis] = total_axis;
    let out = ctx.alloc(out_shape, dtype)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        // Fast path 1: 2-tensor NCHW channel concat on dim 1 using fused `channel_concat_bf16`.
        if tensors.len() == 2
            && ndim == 4
            && axis == 1
            && dtype == DType::Bf16
            && let Some(conv_ops) = cuda.conv_vae_ops()
        {
            let a_c = contiguous(ctx, tensors[0])?;
            let b_c = contiguous(ctx, tensors[1])?;
            let a_va = cuda.resolve_va(&a_c)?;
            let b_va = cuda.resolve_va(&b_c)?;
            let out_va = cuda.resolve_va(&out)?;
            conv_ops.channel_concat_bf16(
                a_va,
                b_va,
                out_va,
                a_c.dim(0)?,
                a_c.dim(1)?,
                b_c.dim(1)?,
                a_c.dim(2)? * a_c.dim(3)?,
                cuda.compute_stream(),
            )?;
            return Ok(out);
        }
        // Fast path 2: outer-axis (axis == 0) concat via async D2D copy.
        if axis == 0 {
            let mut byte_cursor = 0u64;
            for t in tensors {
                let tc = contiguous(ctx, t)?;
                let nbytes = tc.byte_len();
                if nbytes > 0 {
                    let out_va = cuda.resolve_va(&out)?;
                    let src_va = cuda.resolve_va(&tc)?;
                    if dtype == DType::Bf16
                        && let Some(conv_ops) = cuda.conv_vae_ops()
                    {
                        conv_ops.scale_bf16(
                            src_va,
                            out_va + byte_cursor,
                            1.0,
                            tc.numel(),
                            cuda.compute_stream(),
                        )?;
                    } else {
                        cuda.dtod_async(out_va + byte_cursor, src_va, nbytes)?;
                    }
                    byte_cursor += nbytes as u64;
                }
            }
            return Ok(out);
        }
        // General CUDA inner-axis concat via lock-free 2D strided D2D copy on `compute_stream`.
        let outer: usize = out_shape.as_slice()[..axis].iter().copied().product();
        let inner_elems: usize = out_shape.as_slice()[axis + 1..].iter().copied().product();
        let elem_bytes = dtype.byte_size();
        let dst_pitch = total_axis * inner_elems * elem_bytes;
        let mut axis_offset = 0usize;
        for t in tensors {
            let tc = contiguous(ctx, t)?;
            let width_bytes = tc.shape()[axis] * inner_elems * elem_bytes;
            if width_bytes > 0 && outer > 0 {
                let out_va = cuda.resolve_va(&out)?;
                let src_va = cuda.resolve_va(&tc)?;
                cuda.memcpy_2d_dtod_async(
                    out_va,
                    dst_pitch,
                    axis_offset * inner_elems * elem_bytes,
                    src_va,
                    width_bytes,
                    0,
                    width_bytes,
                    outer,
                )?;
            }
            axis_offset += tc.shape()[axis];
        }
        return Ok(out);
    }

    let outer: usize = out_shape.as_slice()[..axis].iter().copied().product();
    let inner: usize = out_shape.as_slice()[axis + 1..].iter().copied().product();
    let mut res = vec![0.0f32; out.numel()];
    let mut axis_offset = 0usize;
    for t in tensors {
        let vals = ctx.engine().read_tensor_f32_cpu(t)?;
        let len_ax = t.shape()[axis];
        for o in 0..outer {
            let src_start = o * len_ax * inner;
            let dst_start = (o * total_axis + axis_offset) * inner;
            let count = len_ax * inner;
            res[dst_start..dst_start + count].copy_from_slice(&vals[src_start..src_start + count]);
        }
        axis_offset += len_ax;
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Materialize a contiguous scratch copy of `x` (zero-copy clone when already contiguous).
pub fn contiguous(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    if x.is_contiguous() {
        return Ok(x.clone());
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let out = ctx.alloc(x.dim_vec(), x.dtype())?;
        if x.numel() == 0 {
            return Ok(out);
        }
        let eb = x.dtype().byte_size();
        // Fast path: 2D row-strided view (e.g. inner narrow along last dim).
        if x.ndim() == 2 && x.strides()[1] == 1 {
            let width_bytes = x.shape()[1] * eb;
            let src_pitch = x.strides()[0] * eb;
            let src_va = cuda.resolve_va(x)?;
            let dst_va = cuda.resolve_va(&out)?;
            cuda.memcpy_2d_dtod_async(
                dst_va,
                width_bytes,
                0,
                src_va,
                src_pitch,
                0,
                width_bytes,
                x.shape()[0],
            )?;
            return Ok(out);
        }
        if x.ndim() > crate::v1::tensor::MAX_NDIM || !matches!(eb, 1 | 2 | 4 | 8) {
            return Err(Error::Unsupported(format!(
                "CUDA strided contiguous copy does not support rank {} or elem_bytes={eb}",
                x.ndim()
            )));
        }
        let mut shape_i64 = [0i64; crate::v1::tensor::MAX_NDIM];
        let mut strides_i64 = [0i64; crate::v1::tensor::MAX_NDIM];
        for (i, (&d, &s)) in x.shape().iter().zip(x.strides().iter()).enumerate() {
            shape_i64[i] = d as i64;
            strides_i64[i] = s as i64;
        }
        let ndim = x.ndim();
        let src_va = cuda.resolve_va(x)?;
        let dst_va = cuda.resolve_va(&out)?;
        cuda.ops().copy_strided(
            src_va,
            dst_va,
            &shape_i64[..ndim],
            &strides_i64[..ndim],
            eb as i32,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let out = ctx.alloc(x.dim_vec(), x.dtype())?;
    let vals = ctx.engine().read_tensor_f32_cpu(x)?;
    ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
    Ok(out)
}

/// Convert `x` to target memory [`Layout`] (`Nchw <-> Nhwc`, `Bshd <-> Bhsd`, or `Contiguous`).
pub fn to_layout(ctx: &StepCtx, x: &Tensor, target: Layout) -> Result<Tensor> {
    x.validate_live()?;
    if x.layout() == target && x.is_contiguous() {
        return Ok(x.clone());
    }
    match (x.layout(), target) {
        (Layout::Nchw | Layout::Contiguous, Layout::Nhwc) if x.ndim() == 4 => {
            let x_c = contiguous(ctx, x)?;
            let (n, c, h, w) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
            let out = ctx
                .alloc([n, h, w, c], x_c.dtype())?
                .with_layout(Layout::Nhwc);

            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                if x_c.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA NCHW->NHWC currently requires BF16 (got {})",
                        x_c.dtype()
                    )));
                }
                let cuda = ctx.engine().cuda_inner()?;
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA sidecar missing strassen_conv_vae bundle for to_layout(Nhwc)".into(),
                    )
                })?;
                conv_ops.nchw_to_nhwc_bf16(
                    cuda.resolve_va(&x_c)?,
                    cuda.resolve_va(&out)?,
                    n,
                    c,
                    h * w,
                    cuda.compute_stream(),
                )?;
                return Ok(out);
            }

            let permuted = x_c.permute(&[0, 2, 3, 1])?;
            let vals = ctx.engine().read_tensor_f32_cpu(&permuted)?;
            ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
            Ok(out)
        }
        (Layout::Nhwc | Layout::Contiguous, Layout::Nchw) if x.ndim() == 4 => {
            let x_c = contiguous(ctx, x)?;
            let (n, h, w, c) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
            let out = ctx
                .alloc([n, c, h, w], x_c.dtype())?
                .with_layout(Layout::Nchw);

            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                if x_c.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA NHWC->NCHW currently requires BF16 (got {})",
                        x_c.dtype()
                    )));
                }
                let cuda = ctx.engine().cuda_inner()?;
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA sidecar missing strassen_conv_vae bundle for to_layout(Nchw)".into(),
                    )
                })?;
                conv_ops.nhwc_to_nchw_bf16(
                    cuda.resolve_va(&x_c)?,
                    cuda.resolve_va(&out)?,
                    n,
                    c,
                    h * w,
                    cuda.compute_stream(),
                )?;
                return Ok(out);
            }

            let permuted = x_c.permute(&[0, 3, 1, 2])?;
            let vals = ctx.engine().read_tensor_f32_cpu(&permuted)?;
            ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
            Ok(out)
        }
        (_, Layout::Contiguous) => contiguous(ctx, x),
        (Layout::Bshd, Layout::Bhsd) if x.ndim() == 4 => {
            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                let x_c = contiguous(ctx, x)?;
                let (b, s, h, d) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
                let out = ctx.alloc([b, h, s, d], x_c.dtype())?.with_layout(Layout::Bhsd);
                let cuda = ctx.engine().cuda_inner()?;
                let eb = x_c.dtype().byte_size();
                let width_bytes = d * eb;
                let src_row_pitch = h * width_bytes;
                let src_batch_bytes = (s * h * width_bytes) as u64;
                let dst_head_bytes = (s * width_bytes) as u64;
                let dst_batch_bytes = (h * s * width_bytes) as u64;
                let src_va = cuda.resolve_va(&x_c)?;
                let dst_va = cuda.resolve_va(&out)?;
                if width_bytes > 0 && s > 0 {
                    for bi in 0..b {
                        for hi in 0..h {
                            cuda.memcpy_2d_dtod_async(
                                dst_va + bi as u64 * dst_batch_bytes + hi as u64 * dst_head_bytes,
                                width_bytes,
                                0,
                                src_va + bi as u64 * src_batch_bytes,
                                src_row_pitch,
                                hi * width_bytes,
                                width_bytes,
                                s,
                            )?;
                        }
                    }
                }
                return Ok(out);
            }
            let tr = x.transpose(1, 2)?;
            Ok(contiguous(ctx, &tr)?.with_layout(Layout::Bhsd))
        }
        (Layout::Bhsd, Layout::Bshd) if x.ndim() == 4 => {
            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                let x_c = contiguous(ctx, x)?;
                let (b, h, s, d) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
                let out = ctx.alloc([b, s, h, d], x_c.dtype())?.with_layout(Layout::Bshd);
                let cuda = ctx.engine().cuda_inner()?;
                let eb = x_c.dtype().byte_size();
                let width_bytes = d * eb;
                let dst_row_pitch = h * width_bytes;
                let src_head_bytes = (s * width_bytes) as u64;
                let src_batch_bytes = (h * s * width_bytes) as u64;
                let dst_batch_bytes = (s * h * width_bytes) as u64;
                let src_va = cuda.resolve_va(&x_c)?;
                let dst_va = cuda.resolve_va(&out)?;
                if width_bytes > 0 && s > 0 {
                    for bi in 0..b {
                        for hi in 0..h {
                            cuda.memcpy_2d_dtod_async(
                                dst_va + bi as u64 * dst_batch_bytes,
                                dst_row_pitch,
                                hi * width_bytes,
                                src_va + bi as u64 * src_batch_bytes + hi as u64 * src_head_bytes,
                                width_bytes,
                                0,
                                width_bytes,
                                s,
                            )?;
                        }
                    }
                }
                return Ok(out);
            }
            let tr = x.transpose(1, 2)?;
            Ok(contiguous(ctx, &tr)?.with_layout(Layout::Bshd))
        }
        _ => {
            let mut c = contiguous(ctx, x)?;
            c = c.with_layout(target);
            Ok(c)
        }
    }
}

/// Cast element dtype into a contiguous scratch tensor (zero-cost clone if dtype matches and
/// already contiguous).
pub fn to_dtype(ctx: &StepCtx, x: &Tensor, dtype: DType) -> Result<Tensor> {
    x.validate_live()?;
    if x.dtype() == dtype && x.is_contiguous() {
        return Ok(x.clone());
    }
    if x.dtype() == dtype {
        return contiguous(ctx, x);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let dtype_code = |dt: DType| -> Result<i32> {
            match dt {
                DType::F32 => Ok(0),
                DType::Bf16 => Ok(1),
                DType::Fp16 => Ok(2),
                other => Err(Error::Unsupported(format!(
                    "CUDA runtime dtype cast does not support {other} (supported: F32, BF16, FP16)"
                ))),
            }
        };
        let src_code = dtype_code(x.dtype())?;
        let dst_code = dtype_code(dtype)?;
        let x_c = contiguous(ctx, x)?;
        let out = ctx.alloc(x_c.dim_vec(), dtype)?.with_layout(x_c.layout());
        if x_c.numel() > 0 {
            let cuda = ctx.engine().cuda_inner()?;
            cuda.ops().cast_dtype(
                cuda.resolve_va(&x_c)?,
                cuda.resolve_va(&out)?,
                x_c.numel() as i64,
                src_code,
                dst_code,
                cuda.compute_stream(),
            )?;
        }
        return Ok(out);
    }

    let out = ctx.alloc(x.dim_vec(), dtype)?.with_layout(x.layout());
    let vals = ctx.engine().read_tensor_f32_cpu(x)?;
    ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
    Ok(out)
}

/// Helper to build a shape `DimVec` replacing the last dimension.
#[allow(dead_code)]
pub(crate) fn replace_last_dim(shape: &[usize], new_last: usize) -> Result<DimVec> {
    if shape.is_empty() {
        return Err(Error::Config("cannot replace last dim of 0-D scalar".into()));
    }
    let mut dv = DimVec::from_slice(shape)?;
    dv.as_mut_slice()[shape.len() - 1] = new_last;
    Ok(dv)
}

fn gather_contiguous_bytes_from_slice(src: &Tensor, buf: &[u8]) -> Result<Vec<u8>> {
    let eb = src.dtype().byte_size();
    let byte_len = src.byte_len();
    let base = src.view_byte_offset();
    if src.is_contiguous() {
        let end = base
            .checked_add(byte_len)
            .ok_or_else(|| Error::Config("host tensor byte slice overflow".into()))?;
        return buf
            .get(base..end)
            .map(|s| s.to_vec())
            .ok_or_else(|| {
                Error::Config(format!(
                    "host tensor slice [{base}..{end}) out of bounds for {} B buffer",
                    buf.len()
                ))
            });
    }
    let shape = src.shape();
    let strides = src.strides();
    let numel = src.numel();
    let mut out = Vec::with_capacity(byte_len);
    let mut coords = vec![0usize; shape.len()];
    for _ in 0..numel {
        let mut elem_off = 0usize;
        for ax in 0..shape.len() {
            elem_off += coords[ax] * strides[ax];
        }
        let off = base + elem_off * eb;
        let end = off + eb;
        let slice = buf.get(off..end).ok_or_else(|| {
            Error::Config(format!(
                "strided host tensor element [{off}..{end}) out of bounds for {} B buffer",
                buf.len()
            ))
        })?;
        out.extend_from_slice(slice);
        for ax in (0..shape.len()).rev() {
            coords[ax] += 1;
            if coords[ax] < shape[ax] {
                break;
            }
            coords[ax] = 0;
        }
    }
    Ok(out)
}

fn extract_host_contiguous_bytes(src: &Tensor) -> Result<Option<Vec<u8>>> {
    match src.storage() {
        StorageRef::Host(buf) => Ok(Some(gather_contiguous_bytes_from_slice(src, buf)?)),
        StorageRef::Persistent(handle) => {
            if let Some(cpu_buf) = handle.cpu_buf() {
                let guard = cpu_buf.lock().unwrap_or_else(|e| e.into_inner());
                Ok(Some(gather_contiguous_bytes_from_slice(src, &guard)?))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

/// Copy `src` into destination tensor `dst` (same shape and dtype).
///
/// - Device-to-device copies use async `cuMemcpyDtoDAsync` (`src_va == dst_va` is a no-op),
///   which is bit-exact for all dtypes and 100% CUDA Graph capture safe.
/// - Host-backed `src` (`Tensor::from_host_*` or CPU `Persistent`) copying into a CUDA `dst`
///   uploads synchronously via `StepCtx` when not capturing (and fails loudly if capturing).
pub fn copy_into(ctx: &StepCtx, src: &Tensor, dst: &mut Tensor) -> Result<()> {
    src.validate_live()?;
    dst.validate_live()?;
    if src.shape() != dst.shape() || src.dtype() != dst.dtype() {
        return Err(Error::Config(format!(
            "nn::copy_into mismatch: src={:?} ({}), dst={:?} ({})",
            src.shape(),
            src.dtype(),
            dst.shape(),
            dst.dtype()
        )));
    }
    if src.numel() == 0 {
        return Ok(());
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !dst.is_contiguous() {
            return Err(Error::Config(
                "CUDA nn::copy_into requires contiguous destination tensor".into(),
            ));
        }
        if let Some(host_bytes) = extract_host_contiguous_bytes(src)? {
            return ctx.upload_bytes_into(dst, &host_bytes);
        }
        let src_c = contiguous(ctx, src)?;
        let cuda = ctx.engine().cuda_inner()?;
        let src_va = cuda.resolve_va(&src_c)?;
        let dst_va = cuda.resolve_va(dst)?;
        if src_va == dst_va {
            return Ok(());
        }
        return cuda.dtod_async(dst_va, src_va, src_c.byte_len());
    }

    if dst.is_contiguous()
        && let Some(host_bytes) = extract_host_contiguous_bytes(src)?
        && matches!(dst.storage(), StorageRef::Persistent(_) | StorageRef::Scratch { .. })
    {
        if matches!(src.storage(), StorageRef::Host(_)) {
            return ctx.upload_bytes_into(dst, &host_bytes);
        }
        return ctx.engine().upload_into_tensor_bytes(dst, &host_bytes);
    }
    if matches!(src.storage(), StorageRef::Host(_)) && ctx.is_capturing() {
        return Err(Error::Schedule(
            "nn::copy_into cannot upload a Host tensor during graph capture; upload before capture"
                .into(),
        ));
    }
    let vals = ctx.engine().read_tensor_f32_cpu(src)?;
    ctx.engine().write_tensor_f32_cpu(dst, &vals)
}

/// Broadcast-add per-channel `[B, C]` (or `[B, C, 1, 1]`) `bias` into 4D NCHW `[B, C, H, W]`
/// tensor `x` in-place (used by SDXL / UNet ResNet `time_emb_proj` addition).
pub fn broadcast_channel_add_in_place(ctx: &StepCtx, x: &mut Tensor, bias: &Tensor) -> Result<()> {
    x.validate_live()?;
    bias.validate_live()?;
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::broadcast_channel_add_in_place expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let (batch, channels, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let valid_bias_shape =
        bias.shape() == [batch, channels] || bias.shape() == [batch, channels, 1, 1];
    if !valid_bias_shape || x.dtype() != bias.dtype() {
        return Err(Error::Config(format!(
            "nn::broadcast_channel_add_in_place mismatch: x={:?} ({}), bias={:?} ({}); expected bias shape [{batch}, {channels}] or [{batch}, {channels}, 1, 1]",
            x.shape(),
            x.dtype(),
            bias.shape(),
            bias.dtype()
        )));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || x.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(
                "CUDA broadcast_channel_add_in_place requires contiguous BF16 tensors".into(),
            ));
        }
        let bias_c = contiguous(ctx, bias)?;
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA sidecar missing strassen_conv_vae bundle for broadcast_channel_add_in_place"
                    .into(),
            )
        })?;
        return conv_ops.broadcast_time_emb_add_bf16(
            cuda.resolve_va(x)?,
            cuda.resolve_va(&bias_c)?,
            batch,
            channels,
            h * w,
            cuda.compute_stream(),
        );
    }

    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let b_vals = ctx.engine().read_tensor_f32_cpu(bias)?;
    let hw = h * w;
    for b in 0..batch {
        for c in 0..channels {
            let add = b_vals[b * channels + c];
            let base = (b * channels + c) * hw;
            for i in 0..hw {
                x_vals[base + i] += add;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// Classifier-free guidance blend: `out = uncond + guidance * (cond - uncond)`.
pub fn cfg_blend(ctx: &StepCtx, uncond: &Tensor, cond: &Tensor, guidance: f32) -> Result<Tensor> {
    uncond.validate_live()?;
    cond.validate_live()?;
    if uncond.shape() != cond.shape() || uncond.dtype() != cond.dtype() {
        return Err(Error::Config(format!(
            "nn::cfg_blend mismatch: uncond={:?} ({}), cond={:?} ({})",
            uncond.shape(),
            uncond.dtype(),
            cond.shape(),
            cond.dtype()
        )));
    }
    let u_c = contiguous(ctx, uncond)?;
    let c_c = contiguous(ctx, cond)?;
    let out = ctx.alloc_like(&u_c)?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if u_c.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::cfg_blend requires BF16 (got {})",
                u_c.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA sidecar missing strassen_conv_vae bundle for nn::cfg_blend".into())
        })?;
        conv_ops.cfg_blend_bf16(
            cuda.resolve_va(&u_c)?,
            cuda.resolve_va(&c_c)?,
            cuda.resolve_va(&out)?,
            guidance,
            u_c.numel(),
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let u_vals = ctx.engine().read_tensor_f32_cpu(&u_c)?;
    let c_vals = ctx.engine().read_tensor_f32_cpu(&c_c)?;
    let res: Vec<f32> = u_vals
        .iter()
        .zip(c_vals.iter())
        .map(|(&u, &c)| u + guidance * (c - u))
        .collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// 1D boundary-replicate padding on `[B, C, L] -> [B, C, L + pad_left + pad_right]`.
pub fn pad_1d_replicate(
    ctx: &StepCtx,
    x: &Tensor,
    pad_left: usize,
    pad_right: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::pad_1d_replicate expects 3D [B, C, L], got shape {:?}",
            x.shape()
        )));
    }
    let (b, c, l_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    if l_in == 0 {
        return Err(Error::Config(
            "nn::pad_1d_replicate requires non-empty temporal length L >= 1".into(),
        ));
    }
    if pad_left == 0 && pad_right == 0 {
        return contiguous(ctx, x);
    }
    let l_out = l_in
        .checked_add(pad_left)
        .and_then(|v| v.checked_add(pad_right))
        .ok_or_else(|| Error::Config("nn::pad_1d_replicate output length overflow".into()))?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([b, c, l_out], x_c.dtype())?;
    if out.numel() == 0 {
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let eb = x_c.dtype().byte_size();
        if !matches!(eb, 1 | 2 | 4 | 8) {
            return Err(Error::Unsupported(format!(
                "CUDA nn::pad_1d_replicate does not support dtype {} (elem_bytes={eb})",
                x_c.dtype()
            )));
        }
        let to_i32 = |v: usize, label: &str| -> Result<i32> {
            i32::try_from(v).map_err(|_| {
                Error::Config(format!("CUDA nn::pad_1d_replicate {label}={v} exceeds i32::MAX"))
            })
        };
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().pad_1d_replicate(
            cuda.resolve_va(&x_c)?,
            cuda.resolve_va(&out)?,
            to_i32(b, "batch")?,
            to_i32(c, "channels")?,
            to_i32(l_in, "l_in")?,
            to_i32(pad_left, "pad_left")?,
            to_i32(pad_right, "pad_right")?,
            eb as i32,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; b * c * l_out];
    for bi in 0..b {
        for ci in 0..c {
            let src_base = (bi * c + ci) * l_in;
            let dst_base = (bi * c + ci) * l_out;
            for ox in 0..l_out {
                let ix = (ox as isize - pad_left as isize).clamp(0, (l_in - 1) as isize) as usize;
                res[dst_base + ox] = vals[src_base + ix];
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Strict-FP32 BigVGAN / DAC Kaiser-sinc 1D upsampling (`upsample == true`) or downsampling
/// (`upsample == false`) on `[B, C, L]` using shared 1D low-pass filter `filter` (`[K]` or `[1, 1, K]`).
pub fn kaiser_sinc_resample1d(
    ctx: &StepCtx,
    x: &Tensor,
    filter: &Tensor,
    ratio: usize,
    upsample: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    filter.validate_live()?;
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::kaiser_sinc_resample1d expects 3D [B, C, L], got shape {:?}",
            x.shape()
        )));
    }
    let (b, c, l_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    let filter_len = filter.numel();
    if l_in == 0 || ratio == 0 || filter_len == 0 {
        return Err(Error::Config(format!(
            "nn::kaiser_sinc_resample1d invalid params: l_in={l_in}, ratio={ratio}, filter_len={filter_len}"
        )));
    }
    if upsample && filter_len < ratio {
        return Err(Error::Config(format!(
            "nn::kaiser_sinc_resample1d upsample requires filter_len ({filter_len}) >= ratio ({ratio})"
        )));
    }
    let l_out = if upsample {
        l_in.checked_mul(ratio)
            .ok_or_else(|| Error::Config("nn::kaiser_sinc_resample1d output length overflow".into()))?
    } else {
        (l_in - 1) / ratio + 1
    };
    let x_c = contiguous(ctx, x)?;
    let f_c = contiguous(ctx, filter)?;
    let out = ctx.alloc([b, c, l_out], x_c.dtype())?;
    if out.numel() == 0 {
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x_c.dtype() != DType::F32 || f_c.dtype() != DType::F32 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::kaiser_sinc_resample1d requires strict F32 tensors (got x={}, filter={})",
                x_c.dtype(),
                f_c.dtype()
            )));
        }
        let to_i32 = |v: usize, label: &str| -> Result<i32> {
            i32::try_from(v).map_err(|_| {
                Error::Config(format!(
                    "CUDA nn::kaiser_sinc_resample1d {label}={v} exceeds i32::MAX"
                ))
            })
        };
        let cuda = ctx.engine().cuda_inner()?;
        cuda.ops().kaiser_sinc_resample1d_f32(
            cuda.resolve_va(&x_c)?,
            cuda.resolve_va(&f_c)?,
            cuda.resolve_va(&out)?,
            to_i32(b, "batch")?,
            to_i32(c, "channels")?,
            to_i32(l_in, "l_in")?,
            to_i32(filter_len, "filter_len")?,
            to_i32(ratio, "ratio")?,
            upsample,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let f_vals = ctx.engine().read_tensor_f32_cpu(&f_c)?;
    let mut res = vec![0.0f32; b * c * l_out];
    if upsample {
        let pad = filter_len / ratio - 1;
        let trim_left = pad * ratio + (filter_len - ratio) / 2;
        let l_pad = l_in + 2 * pad;
        let scale = ratio as f32;
        for bi in 0..b {
            for ci in 0..c {
                let x_row = &x_vals[(bi * c + ci) * l_in..(bi * c + ci + 1) * l_in];
                let o_row = &mut res[(bi * c + ci) * l_out..(bi * c + ci + 1) * l_out];
                for (ox, slot) in o_row.iter_mut().enumerate() {
                    let ox_full = ox + trim_left;
                    let mut acc = 0.0f32;
                    for (ki, &fk) in f_vals.iter().enumerate() {
                        if ox_full < ki {
                            continue;
                        }
                        let num = ox_full - ki;
                        if !num.is_multiple_of(ratio) {
                            continue;
                        }
                        let ix_pad = num / ratio;
                        if ix_pad >= l_pad {
                            continue;
                        }
                        let ix = (ix_pad as isize - pad as isize).clamp(0, (l_in - 1) as isize)
                            as usize;
                        acc += x_row[ix] * fk;
                    }
                    *slot = acc * scale;
                }
            }
        }
    } else {
        let even = usize::from(filter_len.is_multiple_of(2));
        let pad_left = filter_len / 2 - even;
        for bi in 0..b {
            for ci in 0..c {
                let x_row = &x_vals[(bi * c + ci) * l_in..(bi * c + ci + 1) * l_in];
                let o_row = &mut res[(bi * c + ci) * l_out..(bi * c + ci + 1) * l_out];
                for (ox, slot) in o_row.iter_mut().enumerate() {
                    let base_ix = (ox * ratio) as isize - pad_left as isize;
                    let mut acc = 0.0f32;
                    for (ki, &fk) in f_vals.iter().enumerate() {
                        let ix = (base_ix + ki as isize).clamp(0, (l_in - 1) as isize) as usize;
                        acc += x_row[ix] * fk;
                    }
                    *slot = acc;
                }
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// 2D PixelShuffle (`F.pixel_shuffle`) over `[B, C * r * r, H, W] -> [B, C, H * r, W * r]`.
///
/// Works identically on CPU and CUDA (100% CUDA Graph safe via 6D view + permute + `copy_strided`).
pub fn pixel_shuffle_2d(
    ctx: &StepCtx,
    x: &Tensor,
    upscale_factor: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if upscale_factor == 0 {
        return Err(Error::Config(
            "nn::pixel_shuffle_2d upscale_factor must be >= 1".into(),
        ));
    }
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::pixel_shuffle_2d expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    if upscale_factor == 1 {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }
    let (b, c_in, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let r2 = upscale_factor
        .checked_mul(upscale_factor)
        .ok_or_else(|| Error::Config("nn::pixel_shuffle_2d upscale_factor^2 overflow".into()))?;
    if !c_in.is_multiple_of(r2) {
        return Err(Error::Config(format!(
            "nn::pixel_shuffle_2d channels {c_in} must be divisible by upscale_factor^2 ({r2})"
        )));
    }
    let c_out = c_in / r2;
    let h_out = h
        .checked_mul(upscale_factor)
        .ok_or_else(|| Error::Config("nn::pixel_shuffle_2d output height overflow".into()))?;
    let w_out = w
        .checked_mul(upscale_factor)
        .ok_or_else(|| Error::Config("nn::pixel_shuffle_2d output width overflow".into()))?;

    ctx.scoped_out([b, c_out, h_out, w_out], x.dtype(), |s, out| {
        let x_c = contiguous(s, x)?;
        let reshaped = x_c.view([b, c_out, upscale_factor, upscale_factor, h, w])?;
        let permuted = reshaped.permute(&[0, 1, 4, 2, 5, 3])?;
        let mut out_6d = out.view([b, c_out, h, upscale_factor, w, upscale_factor])?;
        copy_into(s, &permuted, &mut out_6d)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

/// 2D PixelUnshuffle (`F.pixel_unshuffle`) over `[B, C, H, W] -> [B, C * r * r, H / r, W / r]`.
///
/// Exact inverse of [`pixel_shuffle_2d`]. Works identically on CPU and CUDA (100% CUDA Graph safe
/// via 6D view + permute + `copy_strided`).
pub fn pixel_unshuffle_2d(
    ctx: &StepCtx,
    x: &Tensor,
    downscale_factor: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if downscale_factor == 0 {
        return Err(Error::Config(
            "nn::pixel_unshuffle_2d downscale_factor must be >= 1".into(),
        ));
    }
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::pixel_unshuffle_2d expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    if downscale_factor == 1 {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }
    let (b, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if !h.is_multiple_of(downscale_factor) || !w.is_multiple_of(downscale_factor) {
        return Err(Error::Config(format!(
            "nn::pixel_unshuffle_2d spatial dims ({h}, {w}) must be divisible by downscale_factor {downscale_factor}"
        )));
    }
    let r2 = downscale_factor
        .checked_mul(downscale_factor)
        .ok_or_else(|| Error::Config("nn::pixel_unshuffle_2d downscale_factor^2 overflow".into()))?;
    let c_out = c
        .checked_mul(r2)
        .ok_or_else(|| Error::Config("nn::pixel_unshuffle_2d output channels overflow".into()))?;
    let h_out = h / downscale_factor;
    let w_out = w / downscale_factor;

    ctx.scoped_out([b, c_out, h_out, w_out], x.dtype(), |s, out| {
        let x_c = contiguous(s, x)?;
        let reshaped = x_c.view([b, c, h_out, downscale_factor, w_out, downscale_factor])?;
        let permuted = reshaped.permute(&[0, 1, 3, 5, 2, 4])?;
        let mut out_6d = out.view([b, c, downscale_factor, downscale_factor, h_out, w_out])?;
        copy_into(s, &permuted, &mut out_6d)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

#[inline]
fn bicubic_keys_weight(d: f64) -> f64 {
    // PyTorch `F.interpolate(..., mode="bicubic")` uses Keys cubic kernel with a = -0.75.
    const A: f64 = -0.75;
    let ad = d.abs();
    if ad <= 1.0 {
        ((A + 2.0) * ad - (A + 3.0)) * ad * ad + 1.0
    } else if ad < 2.0 {
        ((A * ad - 5.0 * A) * ad + 8.0 * A) * ad - 4.0 * A
    } else {
        0.0
    }
}

/// 2D bicubic spatial interpolation (`F.interpolate(..., mode="bicubic")`) over 4D NCHW
/// `[B, C, H_in, W_in] -> [B, C, out_h, out_w]`.
///
/// Matches PyTorch's Keys cubic kernel (`a = -0.75`) for both `align_corners = false` and
/// `align_corners = true`. On CUDA, executes safely outside graph capture (and fails loudly with
/// `Error::Schedule` if invoked inside CUDA graph capture).
pub fn interpolate_2d_bicubic(
    ctx: &StepCtx,
    x: &Tensor,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::interpolate_2d_bicubic expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    if out_h == 0 || out_w == 0 {
        return Err(Error::Config(format!(
            "nn::interpolate_2d_bicubic requires positive output size, got ({out_h}, {out_w})"
        )));
    }
    let (b, c, in_h, in_w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if in_h == 0 || in_w == 0 {
        return Err(Error::Config(format!(
            "nn::interpolate_2d_bicubic requires positive input spatial dims, got ({in_h}, {in_w})"
        )));
    }
    if ctx.is_capturing() {
        return Err(Error::Schedule(
            "nn::interpolate_2d_bicubic cannot execute inside a CUDA graph capture segment; wrap it in ctx.no_graph(...)"
                .into(),
        ));
    }
    if out_h == in_h && out_w == in_w {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }

    ctx.scoped_out([b, c, out_h, out_w], x.dtype(), |s, out| {
        if out.numel() == 0 {
            return Ok(());
        }
        let x_c = contiguous(s, x)?;
        let x_vals = {
            #[cfg(feature = "cuda")]
            if s.engine().is_cuda() {
                s.to_host_f32(&x_c)?
            } else {
                s.engine().read_tensor_f32_cpu(&x_c)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                s.engine().read_tensor_f32_cpu(&x_c)?
            }
        };

        let build_taps = |in_len: usize, out_len: usize| -> Vec<([usize; 4], [f64; 4])> {
            let max_i = (in_len - 1) as isize;
            (0..out_len)
                .map(|o| {
                    let src = if align_corners {
                        if out_len > 1 {
                            (o as f64) * ((in_len - 1) as f64) / ((out_len - 1) as f64)
                        } else {
                            0.0
                        }
                    } else {
                        ((o as f64) + 0.5) * (in_len as f64) / (out_len as f64) - 0.5
                    };
                    let base = src.floor() as isize;
                    let t = src - (base as f64);
                    let idx = [
                        (base - 1).clamp(0, max_i) as usize,
                        base.clamp(0, max_i) as usize,
                        (base + 1).clamp(0, max_i) as usize,
                        (base + 2).clamp(0, max_i) as usize,
                    ];
                    let w = [
                        bicubic_keys_weight(t + 1.0),
                        bicubic_keys_weight(t),
                        bicubic_keys_weight(1.0 - t),
                        bicubic_keys_weight(2.0 - t),
                    ];
                    (idx, w)
                })
                .collect()
        };

        let y_taps = build_taps(in_h, out_h);
        let x_taps = build_taps(in_w, out_w);

        let mut res = vec![0.0f32; b * c * out_h * out_w];
        let in_hw = in_h * in_w;
        let out_hw = out_h * out_w;
        for bi in 0..b {
            for ci in 0..c {
                let src_plane = &x_vals[(bi * c + ci) * in_hw..(bi * c + ci + 1) * in_hw];
                let dst_plane = &mut res[(bi * c + ci) * out_hw..(bi * c + ci + 1) * out_hw];
                for (oy, (ys, wy)) in y_taps.iter().enumerate() {
                    let dst_row = &mut dst_plane[oy * out_w..(oy + 1) * out_w];
                    for (ox, (xs, wx)) in x_taps.iter().enumerate() {
                        let mut acc = 0.0f64;
                        for ky in 0..4 {
                            let row_off = ys[ky] * in_w;
                            let row_val = wx[0] * f64::from(src_plane[row_off + xs[0]])
                                + wx[1] * f64::from(src_plane[row_off + xs[1]])
                                + wx[2] * f64::from(src_plane[row_off + xs[2]])
                                + wx[3] * f64::from(src_plane[row_off + xs[3]]);
                            acc += wy[ky] * row_val;
                        }
                        dst_row[ox] = acc as f32;
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        if s.engine().is_cuda() {
            let bytes = crate::v1::engine::encode_f32_to_bytes(&res, out.dtype())?;
            return s.upload_bytes_into(out, &bytes);
        }

        s.engine().write_tensor_f32_cpu(out, &res)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

/// In-place row-wise softmax over the last dimension of a contiguous tensor `[..., cols]`.
///
/// On CUDA (`DType::Bf16`), dispatches `strassen_row_softmax_bf16` (exact FP32 max-subtract +
/// `expf` + sum reduction per row). On CPU, computes exact FP32 row-wise softmax.
pub fn row_softmax_in_place(ctx: &StepCtx, x: &mut Tensor) -> Result<()> {
    x.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config(
            "nn::row_softmax_in_place requires rank >= 1".into(),
        ));
    }
    if !x.is_contiguous() {
        return Err(Error::Config(
            "nn::row_softmax_in_place requires a contiguous tensor".into(),
        ));
    }
    let cols = x.dim(-1)?;
    if cols == 0 || x.numel() == 0 {
        return Ok(());
    }
    let rows = x.numel() / cols;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::row_softmax_in_place currently requires BF16 (got {})",
                x.dtype()
            )));
        }
        let cols_i32 = i32::try_from(cols)
            .map_err(|_| Error::Config(format!("row_softmax cols {cols} overflows i32")))?;
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        return cuda
            .ops()
            .row_softmax_bf16(x_va, rows as i64, cols_i32, cuda.compute_stream());
    }

    let mut vals = ctx.engine().read_tensor_f32_cpu(x)?;
    for r in 0..rows {
        let row = &mut vals[r * cols..(r + 1) * cols];
        let mut max_v = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        if !max_v.is_finite() {
            row.fill(0.0);
            continue;
        }
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            let e = (*v - max_v).exp();
            *v = e;
            sum += e;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for v in row.iter_mut() {
            *v *= inv_sum;
        }
    }
    ctx.engine().write_tensor_f32_cpu(x, &vals)
}

/// Tiled single-head BF16/F32 SDPA for `[N, S, 1, D]` tensors with arbitrary `D` (including
/// `D > 512`, such as Qwen-Image-2 VAE mid-block attention at `D = 768` and `D = 1152`).
///
/// Processes queries in chunks of `tile_q` rows (`2048` when `tile_q == 0`), executing:
/// 1. `S_chunk = (Q_chunk @ K^T) * (1 / sqrt(D))` via `cuBLASLt`
/// 2. `P_chunk = row_softmax(S_chunk)` via `strassen_row_softmax_bf16`
/// 3. `O_chunk = P_chunk @ V` via `cuBLASLt`
///
/// Writes directly into `out` (`[N, S, 1, D]`) without materializing the full `[S, S]` score
/// matrix or round-tripping activations to host memory on CUDA.
pub fn tiled_single_head_sdpa_bf16(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
    tile_q: usize,
) -> Result<()> {
    q.validate_live()?;
    k.validate_live()?;
    v.validate_live()?;
    out.validate_live()?;
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 {
        return Err(Error::Config(format!(
            "tiled_single_head_sdpa_bf16 expects 4D [N, S, 1, D] tensors, got q={:?}, k={:?}, v={:?}, out={:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            out.shape()
        )));
    }
    if q.shape() != k.shape() || q.shape() != v.shape() || q.shape() != out.shape() {
        return Err(Error::Config(format!(
            "tiled_single_head_sdpa_bf16 shape mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            out.shape()
        )));
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() || q.dtype() != out.dtype() {
        return Err(Error::Config(format!(
            "tiled_single_head_sdpa_bf16 dtype mismatch: q={}, k={}, v={}, out={}",
            q.dtype(),
            k.dtype(),
            v.dtype(),
            out.dtype()
        )));
    }
    let (n, seq, heads, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    if heads != 1 {
        return Err(Error::Config(format!(
            "tiled_single_head_sdpa_bf16 requires single-head [N, S, 1, D], got heads={heads}"
        )));
    }
    if n == 0 || seq == 0 || d == 0 {
        return Ok(());
    }
    let bq = if tile_q == 0 { 2048 } else { tile_q }.min(seq);
    let scale = 1.0_f32 / (d as f32).sqrt();

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if q.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA tiled_single_head_sdpa_bf16 requires BF16 (got {})",
                q.dtype()
            )));
        }
        let seq_i32 = i32::try_from(seq)
            .map_err(|_| Error::Config(format!("tiled_single_head_sdpa seq {seq} overflows i32")))?;
        return ctx.scope(|s| {
            // Allocate all contiguous inputs/outputs and reusable `[bq, seq]` score tile BEFORE
            // resolving any CUDA VAs so scratch slab growth cannot invalidate resolved pointers.
            let q_c = contiguous(s, q)?;
            let k_c = contiguous(s, k)?;
            let v_c = contiguous(s, v)?;
            let (out_target, needs_copy_back) = if out.is_contiguous() {
                (out.clone(), false)
            } else {
                (s.alloc([n, seq, 1, d], DType::Bf16)?, true)
            };
            let scores = s.alloc([bq, seq], DType::Bf16)?;

            let cuda = s.engine().cuda_inner()?;
            let q_va = cuda.resolve_va(&q_c)?;
            let k_va = cuda.resolve_va(&k_c)?;
            let v_va = cuda.resolve_va(&v_c)?;
            let o_va = cuda.resolve_va(&out_target)?;
            let scores_va = cuda.resolve_va(&scores)?;
            let ws = cuda.cublas_workspace();
            let stream = cuda.compute_stream();
            let batch_bytes = (seq * d * 2) as u64;

            for bi in 0..n {
                let batch_off = (bi as u64) * batch_bytes;
                let q_b = q_va + batch_off;
                let k_b = k_va + batch_off;
                let v_b = v_va + batch_off;
                let o_b = o_va + batch_off;

                let mut q_start = 0usize;
                while q_start < seq {
                    let chunk = (seq - q_start).min(bq);
                    let chunk_off = (q_start * d * 2) as u64;
                    let q_chunk = q_b + chunk_off;
                    let o_chunk = o_b + chunk_off;

                    cuda.cublas().linear_bf16_scaled(
                        q_chunk, k_b, scores_va, chunk, seq, d, scale, ws, stream,
                    )?;
                    cuda.ops()
                        .row_softmax_bf16(scores_va, chunk as i64, seq_i32, stream)?;
                    cuda.cublas()
                        .matmul_nn_bf16(scores_va, v_b, o_chunk, chunk, d, seq, ws, stream)?;

                    q_start += chunk;
                }
            }

            if needs_copy_back {
                copy_into(s, &out_target, out)?;
            }
            Ok(())
        });
    }

    // Exact FP32 tiled reference on CPU mirroring the GPU `[bq, seq]` chunk schedule.
    let q_vals = ctx.engine().read_tensor_f32_cpu(q)?;
    let k_vals = ctx.engine().read_tensor_f32_cpu(k)?;
    let v_vals = ctx.engine().read_tensor_f32_cpu(v)?;
    let mut out_vals = vec![0.0_f32; n * seq * d];
    let mut scores = vec![0.0_f32; bq * seq];

    for bi in 0..n {
        let batch_base = bi * seq * d;
        let mut q_start = 0usize;
        while q_start < seq {
            let chunk = (seq - q_start).min(bq);
            // 1. S_chunk = (Q_chunk @ K^T) * scale
            for r in 0..chunk {
                let q_row = &q_vals[batch_base + (q_start + r) * d..batch_base + (q_start + r + 1) * d];
                let s_row = &mut scores[r * seq..(r + 1) * seq];
                for ki in 0..seq {
                    let k_row = &k_vals[batch_base + ki * d..batch_base + (ki + 1) * d];
                    let mut dot = 0.0_f32;
                    for di in 0..d {
                        dot += q_row[di] * k_row[di];
                    }
                    s_row[ki] = dot * scale;
                }
            }
            // 2. Row softmax in-place over `scores[0..chunk, 0..seq]`
            for r in 0..chunk {
                let s_row = &mut scores[r * seq..(r + 1) * seq];
                let mut max_v = f32::NEG_INFINITY;
                for &v in s_row.iter() {
                    if v > max_v {
                        max_v = v;
                    }
                }
                if !max_v.is_finite() {
                    s_row.fill(0.0);
                    continue;
                }
                let mut sum = 0.0_f32;
                for v in s_row.iter_mut() {
                    let e = (*v - max_v).exp();
                    *v = e;
                    sum += e;
                }
                let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for v in s_row.iter_mut() {
                    *v *= inv_sum;
                }
            }
            // 3. O_chunk = P_chunk @ V
            for r in 0..chunk {
                let p_row = &scores[r * seq..(r + 1) * seq];
                let o_row = &mut out_vals[batch_base + (q_start + r) * d..batch_base + (q_start + r + 1) * d];
                for (ki, &p) in p_row.iter().enumerate() {
                    let v_row = &v_vals[batch_base + ki * d..batch_base + (ki + 1) * d];
                    for di in 0..d {
                        o_row[di] += p * v_row[di];
                    }
                }
            }
            q_start += chunk;
        }
    }

    ctx.engine().write_tensor_f32_cpu(out, &out_vals)
}
