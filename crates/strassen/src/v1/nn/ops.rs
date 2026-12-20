//! Activations, elementwise, residual, layout, dtype, and spatial operations (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`: dispatches precompiled CUDA sidecar kernels under
//! `--features cuda` when backed by a live CUDA [`crate::v1::engine::Engine`], and executes
//! exact FP32-accumulated reference math on [`crate::v1::engine::Engine::cpu`].

#![forbid(unsafe_code)]

use crate::v1::ctx::StepCtx;
use crate::v1::tensor::{DType, DimVec, Layout, StorageRef, Tensor, normalize_axis};
use crate::{Error, Result};
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalBufSlice, MetalDType};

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

/// Returns `true`: the Rule-17-verified CUDA C++20 fused block kernels (`cr-369` packed
/// QKV+QK-Norm+RoPE and `cr-370` Residual+RMSNorm+AdaLN) are enabled unconditionally whenever the
/// loaded CUDA sidecar exports their symbols (zero runtime env-var gates).
#[inline]
pub const fn fused_blocks_enabled() -> bool {
    true
}

/// Elementwise SiLU activation: `out = x * sigmoid(x)`.
pub fn silu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc_like(&x_c)?.with_layout(x_c.layout());
    let _verify = ctx.enter_verified_op("silu", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().silu(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&o_buf, o_off),
            x_c.numel(),
            dt,
        )?;
        return Ok(out);
    }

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
            DType::Fp16 => cuda.ops().silu_f16(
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
                    "CUDA nn::silu requires BF16, FP16, or F32 (got {dt})"
                )));
            }
        }
        return Ok(out);
    }

    if ctx.record_dry_run_op("silu", &[&x_c], &[&out], None) { return Ok(out); }
    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let res: Vec<f32> = vals.into_iter().map(|v| v / (1.0 + (-v).exp())).collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Elementwise exact `GELU(approximate="none")` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
///
/// Works identically on CPU and CUDA for both `DType::Bf16` and `DType::F32` via [`UnaryOp::GeluErf`].
pub fn gelu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    unary(ctx, x, UnaryOp::GeluErf)
}

/// Elementwise approximate GeLU (tanh approximation):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_tanh(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc_like(&x_c)?;
    let _verify = ctx.enter_verified_op("gelu_tanh", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().gelu(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&o_buf, o_off),
            x_c.numel(),
            true,
            dt,
        )?;
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        match x_c.dtype() {
            DType::Bf16 => {
                cuda.ops()
                    .gelu_tanh_bf16(x_va, out_va, x_c.numel() as i64, cuda.compute_stream())?;
            }
            DType::F32 | DType::Fp16 => {
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA nn::gelu_tanh (F32/FP16) requires strassen_conv_vae bundle".into(),
                    )
                })?;
                conv_ops.unary(
                    x_c.dtype(),
                    x_va,
                    out_va,
                    6,
                    0.0,
                    x_c.numel(),
                    cuda.compute_stream(),
                )?;
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::gelu_tanh requires BF16, FP16, or F32 (got {dt})"
                )));
            }
        }
        return Ok(out);
    }

    if ctx.record_dry_run_op("gelu_tanh", &[&x_c], &[&out], None) { return Ok(out); }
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

/// Fused SwiGLU activation along the last dimension (`2 * inner -> inner`).
///
/// - When `gate_first == true`: `silu(x[..., :inner]) * x[..., inner:]`.
/// - When `gate_first == false`: `x[..., :inner] * silu(x[..., inner:])`.
///
/// Supports zero-copy 2D row-strided inputs (e.g. `qkv_mlp.narrow(1, 3*d, 2*ff)` in FLUX.2
/// single-stream blocks).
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
    let mut out_shape = x.dim_vec();
    out_shape.as_mut_slice()[x.ndim() - 1] = inner;
    let mut out = ctx.alloc(out_shape, x.dtype())?;
    swiglu_into(ctx, x, gate_first, &mut out)?;
    Ok(out)
}

/// Fused SwiGLU activation writing directly into caller-provided `out` (`[..., inner]`).
///
/// On CUDA (`DType::Bf16`), accepts both contiguous and 2D row-strided `x` (`strides()[1] == 1`)
/// and `out` (`strides()[1] == 1`) with zero intermediate copies (enabling zero-copy FLUX.2
/// single-stream `[S, 3*D + 2*FF] -> [S, D + FF]` fusion).
pub fn swiglu_into(ctx: &StepCtx, x: &Tensor, gate_first: bool, out: &mut Tensor) -> Result<()> {
    x.validate_live()?;
    out.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config("nn::swiglu_into requires rank >= 1".into()));
    }
    let last = x.dim(-1)?;
    if last == 0 || !last.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "nn::swiglu_into requires even positive last dim, got {last} in shape {:?}",
            x.shape()
        )));
    }
    let inner = last / 2;
    let mut expected_out = x.dim_vec();
    expected_out.as_mut_slice()[x.ndim() - 1] = inner;
    if out.shape() != expected_out.as_slice() || out.dtype() != x.dtype() {
        return Err(Error::Config(format!(
            "nn::swiglu_into output mismatch: expected {:?} ({}), got {:?} ({})",
            expected_out.as_slice(),
            x.dtype(),
            out.shape(),
            out.dtype()
        )));
    }
    let rows = x.numel() / last;
    let _verify = ctx.enter_verified_op("swiglu", &[out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let x_c = contiguous(ctx, x)?;
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        let out_is_contig = out.is_contiguous();
        let out_scratch = if out_is_contig {
            None
        } else {
            Some(ctx.alloc(out.dim_vec(), out.dtype())?)
        };
        let out_target = out_scratch.as_ref().unwrap_or(out);
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(out_target)?;
        metal.ctx().swiglu(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&o_buf, o_off),
            rows,
            inner,
            gate_first,
            dt,
        )?;
        if let Some(ref tmp) = out_scratch {
            copy_into(ctx, tmp, out)?;
        }
        return Ok(());
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if x.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::swiglu currently requires BF16 (got {})",
                x.dtype()
            )));
        }
        let x_row_strided = x.ndim() == 2 && x.strides()[1] == 1 && x.strides()[0] >= last;
        let out_row_strided =
            out.ndim() == 2 && out.strides()[1] == 1 && out.strides()[0] >= inner;
        if !out.is_contiguous() && !out_row_strided {
            return Err(Error::Config(format!(
                "CUDA nn::swiglu_into requires contiguous or 2D row-strided output, got shape {:?} strides {:?}",
                out.shape(),
                out.strides()
            )));
        }
        let out_row_stride = if out.is_contiguous() {
            inner as i64
        } else {
            out.strides()[0] as i64
        };
        let (x_src, in_row_stride) = if x.is_contiguous() {
            (x.clone(), last as i64)
        } else if x_row_strided {
            (x.clone(), x.strides()[0] as i64)
        } else {
            (contiguous(ctx, x)?, last as i64)
        };
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(&x_src)?;
        let out_va = cuda.resolve_va(out)?;
        return cuda.ops().silu_mul_bf16(
            x_va,
            None,
            out_va,
            rows as i64,
            inner as i32,
            in_row_stride,
            out_row_stride,
            gate_first,
            cuda.compute_stream(),
        );
    }

    if ctx.record_dry_run_op("swiglu", &[x], &[out], None) { return Ok(()); }
    let vals = ctx.engine().read_tensor_f32_cpu(x)?;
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
    ctx.engine().write_tensor_f32_cpu(out, &res)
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
    let _verify = ctx.enter_verified_op("swiglu_split", &[&out]);
    #[cfg(feature = "cuda")]
    let rows = gate_c.numel() / inner;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let dt = MetalDType::from_dtype(gate_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (g_buf, g_off) = metal.resolve_tensor(&gate_c)?;
        let (u_buf, u_off) = metal.resolve_tensor(&up_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().swiglu_split(
            MetalBufSlice::new(&g_buf, g_off),
            MetalBufSlice::new(&u_buf, u_off),
            MetalBufSlice::new(&o_buf, o_off),
            gate_c.numel(),
            dt,
        )?;
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        match gate_c.dtype() {
            DType::Bf16 => {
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
            DType::F32 | DType::Fp16 => {
                let gate_silu = silu(ctx, &gate_c)?;
                let prod = mul(ctx, &gate_silu, &up_c)?;
                let mut out_mut = out;
                copy_into(ctx, &prod, &mut out_mut)?;
                return Ok(out_mut);
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::swiglu_split requires BF16, FP16, or F32 (got {dt})"
                )));
            }
        }
    }

    if ctx.record_dry_run_op("swiglu_split", &[&gate_c, &up_c], &[&out], None) { return Ok(out); }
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
    let _verify = ctx.enter_verified_op("sigmoid_mul", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (g_buf, g_off) = metal.resolve_tensor(&g_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().sigmoid_mul(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&g_buf, g_off),
            MetalBufSlice::new(&o_buf, o_off),
            x_c.numel(),
            dt,
        )?;
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        match x_c.dtype() {
            DType::Bf16 => {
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
            DType::F32 | DType::Fp16 => {
                let sig = unary(ctx, &g_c, UnaryOp::Sigmoid)?;
                let prod = mul(ctx, &x_c, &sig)?;
                let mut out_mut = out;
                copy_into(ctx, &prod, &mut out_mut)?;
                return Ok(out_mut);
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::sigmoid_mul requires BF16, FP16, or F32 (got {dt})"
                )));
            }
        }
    }

    if ctx.record_dry_run_op("sigmoid_mul", &[&x_c, &g_c], &[&out], None) { return Ok(out); }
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
    let _verify = ctx.enter_verified_op("affine_modulate", &[&out]);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let dt = x_c.dtype();
        if dt != DType::Bf16 && dt != DType::Fp16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::affine_modulate currently requires BF16 or FP16 (got {dt})"
            )));
        }
        let dim_i32 = i32::try_from(cols)
            .map_err(|_| Error::Config(format!("nn::affine_modulate cols {cols} overflows i32")))?;
        // Materialize contiguous modulation inputs strictly BEFORE resolving CUDA VAs so scratch
        // slab growth cannot invalidate previously resolved device pointers.
        let sh_c = contiguous(ctx, shift)?;
        let sc_c = contiguous(ctx, scale)?;
        let rpf_sh = if shift_rows == 1 { 0 } else { rows_per_shift };
        let rpf_sc = if scale_rows == 1 { 0 } else { rows_per_scale };
        if rpf_sh == rpf_sc {
            let cuda = ctx.engine().cuda_inner()?;
            let x_va = cuda.resolve_va(&x_c)?;
            let sh_va = cuda.resolve_va(&sh_c)?;
            let sc_va = cuda.resolve_va(&sc_c)?;
            let out_va = cuda.resolve_va(&out)?;
            if dt == DType::Fp16 {
                cuda.ops().affine_modulate_f16(
                    x_va,
                    Some(sh_va),
                    Some(sc_va),
                    out_va,
                    rows as i64,
                    dim_i32,
                    rpf_sh,
                    cuda.compute_stream(),
                )?;
            } else {
                cuda.ops().affine_modulate_bf16(
                    x_va,
                    Some(sh_va),
                    Some(sc_va),
                    out_va,
                    rows as i64,
                    dim_i32,
                    rpf_sh,
                    cuda.compute_stream(),
                )?;
            }
        } else {
            // Use a non-aliasing temporary buffer so `affine_modulate_kernel`'s `__restrict__`
            // `x` and `out` pointers never alias across the two passes.
            ctx.scope(|s| {
                let tmp = s.alloc_like(&x_c)?;
                let cuda = s.engine().cuda_inner()?;
                let x_va = cuda.resolve_va(&x_c)?;
                let sh_va = cuda.resolve_va(&sh_c)?;
                let sc_va = cuda.resolve_va(&sc_c)?;
                let tmp_va = cuda.resolve_va(&tmp)?;
                let out_va = cuda.resolve_va(&out)?;
                let stream = cuda.compute_stream();
                if dt == DType::Fp16 {
                    cuda.ops().affine_modulate_f16(
                        x_va,
                        None,
                        Some(sc_va),
                        tmp_va,
                        rows as i64,
                        dim_i32,
                        rpf_sc,
                        stream,
                    )?;
                    cuda.ops().affine_modulate_f16(
                        tmp_va,
                        Some(sh_va),
                        None,
                        out_va,
                        rows as i64,
                        dim_i32,
                        rpf_sh,
                        stream,
                    )
                } else {
                    cuda.ops().affine_modulate_bf16(
                        x_va,
                        None,
                        Some(sc_va),
                        tmp_va,
                        rows as i64,
                        dim_i32,
                        rpf_sc,
                        stream,
                    )?;
                    cuda.ops().affine_modulate_bf16(
                        tmp_va,
                        Some(sh_va),
                        None,
                        out_va,
                        rows as i64,
                        dim_i32,
                        rpf_sh,
                        stream,
                    )
                }
            })?;
        }
        return Ok(out);
    }

    if ctx.record_dry_run_op("affine_modulate", &[&x_c, shift, scale], &[&out], None) { return Ok(out); }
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
    let _verify = ctx.enter_verified_op("geglu", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().geglu(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&o_buf, o_off),
            rows,
            inner,
            dt,
        )?;
        return Ok(out);
    }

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

    if ctx.record_dry_run_op("geglu", &[&x_c], &[&out], None) { return Ok(out); }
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
/// causal zero temporal prepend `pad_t_left` on 5D `[N, C, T, H, W]` (NCDHW) or
/// `[N, T, H, W, C]` (`Layout::Nhwc`, using `comfy-kitchen` pad-only `ck_group_norm_pad3d` on CUDA).
pub fn causal_pad3d(
    ctx: &StepCtx,
    x: &Tensor,
    pad_t_left: usize,
    spatial_pad: (usize, usize, usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 5 {
        return Err(Error::Config(format!(
            "nn::causal_pad3d expects 5D [N, C, T, H, W] or NDHWC [N, T, H, W, C] input, got shape {:?}",
            x.shape()
        )));
    }
    let is_ndhwc = x.layout() == Layout::Nhwc;
    let (n, c, t_in, h_in, w_in) = if is_ndhwc {
        (x.dim(0)?, x.dim(4)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
    } else {
        (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?)
    };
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
    let t_out = t_in + pad_t_left;
    let h_out = h_in + pad_t + pad_b;
    let w_out = w_in + pad_l + pad_r;

    if is_ndhwc {
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() && matches!(x.dtype(), DType::Fp16 | DType::Bf16) {
            let cuda = ctx.engine().cuda_inner()?;
            if cuda.ops().has_ck_group_norm_pad3d()
                && n > 0
                && c > 0
                && t_in > 0
                && h_in > 0
                && w_in > 0
                && c.is_multiple_of(8)
                && c <= 2048
                && (n as i64) * (t_out as i64) <= 65_535
                && let (
                    Ok(n_i),
                    Ok(c_i),
                    Ok(t_i),
                    Ok(h_i),
                    Ok(w_i),
                    Ok(pl_i),
                    Ok(pr_i),
                    Ok(pt_i),
                    Ok(pb_i),
                    Ok(pf_i),
                ) = (
                    i32::try_from(n),
                    i32::try_from(c),
                    i32::try_from(t_in),
                    i32::try_from(h_in),
                    i32::try_from(w_in),
                    i32::try_from(pad_l),
                    i32::try_from(pad_r),
                    i32::try_from(pad_t),
                    i32::try_from(pad_b),
                    i32::try_from(pad_t_left),
                )
            {
                let dtype_code = if x.dtype() == DType::Fp16 { 1 } else { 2 };
                return ctx
                    .scoped_out([n, t_out, h_out, w_out, c], x.dtype(), |s, out| {
                        let x_c = contiguous(s, x)?;
                        // Resolve all VAs strictly AFTER all scratch allocations!
                        let x_va = cuda.resolve_va(&x_c)?;
                        let out_va = cuda.resolve_va(out)?;
                        cuda.ops().ck_group_norm_pad3d(
                            x_va,
                            None,
                            None,
                            out_va,
                            None,
                            0,
                            None,
                            n_i,
                            c_i,
                            t_i,
                            h_i,
                            w_i,
                            1,
                            0.0,
                            pl_i,
                            pr_i,
                            pt_i,
                            pb_i,
                            pf_i,
                            false,
                            false,
                            (w_in * c) as i64,
                            dtype_code,
                            cuda.compute_stream(),
                        )
                    })
                    .map(|t| t.with_layout(Layout::Nhwc));
            }
        }
        return ctx
            .scoped_out([n, t_out, h_out, w_out, c], x.dtype(), |s, out| {
                let x_ncdhw = to_layout(s, x, Layout::Nchw)?;
                let padded_ncdhw = causal_pad3d(s, &x_ncdhw, pad_t_left, spatial_pad)?;
                let padded_ndhwc = to_layout(s, &padded_ncdhw, Layout::Nhwc)?;
                copy_into(s, &padded_ndhwc, out)
            })
            .map(|t| t.with_layout(Layout::Nhwc));
    }

    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([n, c, t_out, h_out, w_out], x_c.dtype())?;
    let _verify = ctx.enter_verified_op("causal_pad3d", &[&out]);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let is_fp32 = match x_c.dtype() {
            // `causal_pad3d_bf16_f32(is_fp32=false)` is a pure 16-bit reflect copy + `0x0000`
            // zero-fill (`+0.0` in both BF16 and FP16).
            DType::Bf16 | DType::Fp16 => false,
            DType::F32 => true,
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA nn::causal_pad3d requires BF16, FP16, or F32 (got {dt})"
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
    if ctx.record_dry_run_op("causal_pad3d", &[&x_c], &[&out], None) { return Ok(out); }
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
    let _verify = ctx.enter_verified_op("gate_residual_in_place", &[x]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(Error::Config(
                "Metal gate_residual_in_place requires contiguous x and y".into(),
            ));
        }
        let dt = MetalDType::from_dtype(x.dtype())?;
        let g_c = match gate {
            Some(g) => {
                if g.dtype() != x.dtype() {
                    return Err(Error::Config(format!(
                        "Metal gate_residual_in_place gate dtype {} != x dtype {}",
                        g.dtype(),
                        x.dtype()
                    )));
                }
                Some(contiguous(ctx, g)?)
            }
            None => None,
        };
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor_mut(x)?;
        let (y_buf, y_off) = metal.resolve_tensor(y)?;
        let g_res = match &g_c {
            Some(g) => Some(metal.resolve_tensor(g)?),
            None => None,
        };
        metal.ctx().gate_residual_in_place(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&y_buf, y_off),
            g_res.as_ref().map(|(b, o)| MetalBufSlice::new(b, *o)),
            rows,
            cols,
            gate_rows,
            rows_per_gate.max(1) as usize,
            mode == GateMode::Tanh,
            dt,
        )?;
        return Ok(());
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(Error::Config(
                "CUDA gate_residual_in_place requires contiguous x and y".into(),
            ));
        }
        let dt = x.dtype();
        if dt != DType::Bf16 && dt != DType::Fp16 {
            return Err(Error::Unsupported(format!(
                "CUDA gate_residual_in_place currently requires BF16 or FP16 (got {dt})"
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let g_c = match gate {
            Some(g) => {
                if g.dtype() != dt {
                    return Err(Error::Unsupported(format!(
                        "CUDA gate_residual_in_place requires matching {dt} gate (got {})",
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
        match (dt, mode) {
            (DType::Fp16, GateMode::Linear) => cuda.ops().fused_gate_residual_f16(
                x_va,
                x_va,
                y_va,
                g_va,
                rows as i64,
                cols as i32,
                rows_per_gate,
                cuda.compute_stream(),
            )?,
            (DType::Fp16, GateMode::Tanh) => {
                if g_va.is_some() {
                    cuda.ops().fused_tanh_gate_residual_f16(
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
                    cuda.ops().fused_gate_residual_f16(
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
            (_, GateMode::Linear) => cuda.ops().fused_gate_residual_bf16(
                x_va,
                x_va,
                y_va,
                g_va,
                rows as i64,
                cols as i32,
                rows_per_gate,
                cuda.compute_stream(),
            )?,
            (_, GateMode::Tanh) => {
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

    if ctx.engine().is_dry_run() {
        let ins: &[&Tensor] = match gate { Some(g) => &[x, y, g], None => &[x, y] };
        ctx.record_dry_run_op("gate_residual_in_place", ins, &[x], None);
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
    let _verify = ctx.enter_verified_op("add_in_place", &[x]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(Error::Config(
                "Metal add_in_place requires contiguous tensors".into(),
            ));
        }
        let mdt = MetalDType::from_dtype(x.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor_mut(x)?;
        let (y_buf, y_off) = metal.resolve_tensor(y)?;
        return metal.ctx().add_in_place(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&y_buf, y_off),
            x.numel(),
            mdt,
        );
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
            DType::Fp16 => {
                if let Some(conv_ops) = cuda.conv_vae_ops() {
                    conv_ops.add_residual_f16(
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
                cuda.ops().fused_gate_residual_f16(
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
                    "CUDA add_in_place requires BF16, FP16, or F32 (got {dt})"
                )));
            }
        }
    }

    if ctx.record_dry_run_op("add_in_place", &[x, y], &[x], None) { return Ok(()); }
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
    let _verify = ctx.enter_verified_op("scale_in_place", &[x]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if !x.is_contiguous() {
            return Err(Error::Unsupported(format!(
                "Metal scale_in_place requires contiguous tensor (got contiguous=false, dtype={})",
                x.dtype()
            )));
        }
        let mdt = MetalDType::from_dtype(x.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor_mut(x)?;
        return metal
            .ctx()
            .scale_in_place(MetalBufSlice::new(&x_buf, x_off), scale, x.numel(), mdt);
    }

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
            DType::Fp16 => {
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA sidecar missing strassen_conv_vae bundle for scale_in_place".into(),
                    )
                })?;
                conv_ops.scale_f16(x_va, x_va, scale, x.numel(), cuda.compute_stream())?;
                return Ok(());
            }
            dt => {
                return Err(Error::Unsupported(format!(
                    "CUDA scale_in_place requires BF16, FP16, or F32 (got {dt})"
                )));
            }
        }
    }

    if ctx.record_dry_run_op("scale_in_place", &[x], &[x], None) { return Ok(()); }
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
    let _verify = ctx.enter_verified_op("clamp_in_place", &[x]);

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
            DType::Fp16 => {
                cuda.ops().clamp_f16_inplace(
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
                    "CUDA clamp_in_place requires F32, BF16, or FP16 (got {dt})"
                )));
            }
        }
    }

    if ctx.record_dry_run_op("clamp_in_place", &[x], &[x], None) { return Ok(()); }
    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    for v in &mut x_vals {
        *v = v.clamp(min, max);
    }
    ctx.engine().write_tensor_f32_cpu(x, &x_vals)
}

/// 2D nearest-neighbor spatial upsampling with independent `(scale_h, scale_w)` factors.
///
/// Supports both `Layout::Nchw` (`[N, C, H, W] -> [N, C, H*scale_h, W*scale_w]`) and
/// `Layout::Nhwc` (`[N, H, W, C] -> [N, H*scale_h, W*scale_w, C]`).
pub fn upsample_nearest_2d_hw(
    ctx: &StepCtx,
    x: &Tensor,
    scale_h: usize,
    scale_w: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if scale_h == 0 || scale_w == 0 {
        return Err(Error::Config(
            "upsample_nearest_2d_hw scale factors must be >= 1".into(),
        ));
    }
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "upsample_nearest_2d expects 4D tensor, got {:?}",
            x.shape()
        )));
    }
    if scale_h == 1 && scale_w == 1 {
        return contiguous(ctx, x);
    }
    let is_nhwc = x.layout() == Layout::Nhwc;
    let x_c = contiguous(ctx, x)?;

    if is_nhwc {
        let (n, h, w, c) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
        let h_out = h * scale_h;
        let w_out = w * scale_w;
        let out = ctx
            .alloc([n, h_out, w_out, c], x_c.dtype())?
            .with_layout(Layout::Nhwc);
        if out.numel() == 0 {
            return Ok(out);
        }
        let _verify = ctx.enter_verified_op("upsample_nearest_2d", &[&out]);

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            let mdt = MetalDType::from_dtype(x_c.dtype())?;
            let metal = ctx.engine().metal_inner()?;
            let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
            let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
            metal.ctx().upsample_nearest_2d(
                MetalBufSlice::new(&x_buf, x_off),
                MetalBufSlice::new(&o_buf, o_off),
                n,
                c,
                h,
                w,
                h_out,
                w_out,
                true,
                mdt,
            )?;
            return Ok(out);
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let eb = x_c.dtype().byte_size();
            if !matches!(eb, 1 | 2 | 4 | 8) {
                return Err(Error::Unsupported(format!(
                    "CUDA NHWC upsample_nearest_2d requires 1/2/4/8-byte dtype (got {})",
                    x_c.dtype()
                )));
            }
            let cuda = ctx.engine().cuda_inner()?;
            // Resolve VAs strictly AFTER `ctx.alloc` in case scratch slab grew.
            let src_va = cuda.resolve_va(&x_c)?;
            let dst_va = cuda.resolve_va(&out)?;
            let shape_i64 = [
                (n * h) as i64,
                scale_h as i64,
                w as i64,
                scale_w as i64,
                c as i64,
            ];
            let strides_i64 = [(w * c) as i64, 0, c as i64, 0, 1];
            cuda.ops().copy_strided(
                src_va,
                dst_va,
                &shape_i64,
                &strides_i64,
                eb as i32,
                cuda.compute_stream(),
            )?;
            return Ok(out);
        }

        if ctx.record_dry_run_op("upsample_nearest_2d", &[&x_c], &[&out], None) { return Ok(out); }
        let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
        let mut res = vec![0.0f32; n * h_out * w_out * c];
        for bi in 0..n {
            for oh in 0..h_out {
                let ih = oh / scale_h;
                for ow in 0..w_out {
                    let iw = ow / scale_w;
                    let src_base = ((bi * h + ih) * w + iw) * c;
                    let dst_base = ((bi * h_out + oh) * w_out + ow) * c;
                    res[dst_base..dst_base + c].copy_from_slice(&vals[src_base..src_base + c]);
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(&out, &res)?;
        return Ok(out);
    }

    let (n, c, h, w) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
    let h_out = h * scale_h;
    let w_out = w * scale_w;
    let out = ctx
        .alloc([n, c, h_out, w_out], x_c.dtype())?
        .with_layout(Layout::Nchw);
    if out.numel() == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("upsample_nearest_2d", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let mdt = MetalDType::from_dtype(x_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().upsample_nearest_2d(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&o_buf, o_off),
            n,
            c,
            h,
            w,
            h_out,
            w_out,
            false,
            mdt,
        )?;
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        // Resolve VAs strictly AFTER `ctx.alloc`.
        let src_va = cuda.resolve_va(&x_c)?;
        let dst_va = cuda.resolve_va(&out)?;
        if scale_h == 2 && scale_w == 2 && matches!(x_c.dtype(), DType::Bf16 | DType::Fp16) {
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA sidecar missing strassen_conv_vae bundle for upsample_nearest_2d".into(),
                )
            })?;
            // Pure 2-byte nearest-neighbor copy (identical bit movement for BF16/FP16).
            conv_ops.upsample_nearest_2x_bf16(src_va, dst_va, n, c, h, w, cuda.compute_stream())?;
            return Ok(out);
        }
        let eb = x_c.dtype().byte_size();
        if !matches!(eb, 1 | 2 | 4 | 8) {
            return Err(Error::Unsupported(format!(
                "CUDA NCHW upsample_nearest_2d requires 1/2/4/8-byte dtype (got {})",
                x_c.dtype()
            )));
        }
        let shape_i64 = [
            (n * c) as i64,
            h as i64,
            scale_h as i64,
            w as i64,
            scale_w as i64,
        ];
        let strides_i64 = [(h * w) as i64, w as i64, 0, 1, 0];
        cuda.ops().copy_strided(
            src_va,
            dst_va,
            &shape_i64,
            &strides_i64,
            eb as i32,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    if ctx.record_dry_run_op("upsample_nearest_2d", &[&x_c], &[&out], None) { return Ok(out); }
    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; n * c * h_out * w_out];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                let ih = oh / scale_h;
                for ow in 0..w_out {
                    let iw = ow / scale_w;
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

/// 2D nearest-neighbor spatial upsampling on `[N, C, H, W]` (NCHW) or `[N, H, W, C]` (NHWC).
pub fn upsample_nearest_2d(ctx: &StepCtx, x: &Tensor, scale_factor: usize) -> Result<Tensor> {
    if scale_factor == 0 {
        return Err(Error::Config(
            "upsample_nearest_2d scale_factor must be >= 1".into(),
        ));
    }
    upsample_nearest_2d_hw(ctx, x, scale_factor, scale_factor)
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
    let _verify = ctx.enter_verified_op("euler_step_in_place", &[x]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if !x.is_contiguous() || !pred.is_contiguous() {
            return Err(Error::Unsupported(
                "Metal euler_step_in_place requires contiguous tensors".into(),
            ));
        }
        let mdt = MetalDType::from_dtype(x.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor_mut(x)?;
        let (p_buf, p_off) = metal.resolve_tensor(pred)?;
        return metal.ctx().euler_step_in_place(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&p_buf, p_off),
            dt,
            x.numel(),
            mdt,
        );
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || !pred.is_contiguous() {
            return Err(Error::Unsupported(
                "CUDA euler_step_in_place requires contiguous tensors".into(),
            ));
        }
        match x.dtype() {
            DType::Bf16 => {
                let cuda = ctx.engine().cuda_inner()?;
                let x_va = cuda.resolve_va(x)?;
                let p_va = cuda.resolve_va(pred)?;
                cuda.ops()
                    .euler_step_bf16(x_va, p_va, dt, x.numel() as i64, cuda.compute_stream())?;
                return Ok(());
            }
            DType::F32 => {
                ctx.scope(|s| {
                    let mut scaled = s.alloc(pred.shape(), DType::F32)?;
                    copy_into(s, pred, &mut scaled)?;
                    let cuda = s.engine().cuda_inner()?;
                    let scaled_va = cuda.resolve_va(&scaled)?;
                    let x_va = cuda.resolve_va(x)?;
                    let stream = cuda.compute_stream();
                    let n = x.numel() as i64;
                    cuda.ops().scale_f32_inplace(scaled_va, dt, n, stream)?;
                    cuda.ops().add_f32_inplace(x_va, scaled_va, n, stream)?;
                    Ok(())
                })?;
                return Ok(());
            }
            DType::Fp16 => {
                ctx.scope(|s| {
                    let mut scaled = s.alloc(pred.shape(), DType::Fp16)?;
                    copy_into(s, pred, &mut scaled)?;
                    let cuda = s.engine().cuda_inner()?;
                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                        Error::Kernel(
                            "CUDA FP16 euler_step_in_place requires strassen_conv_vae bundle"
                                .into(),
                        )
                    })?;
                    let scaled_va = cuda.resolve_va(&scaled)?;
                    let x_va = cuda.resolve_va(x)?;
                    let stream = cuda.compute_stream();
                    let n = x.numel();
                    conv_ops.scale_f16(scaled_va, scaled_va, dt, n, stream)?;
                    conv_ops.add_residual_f16(x_va, x_va, scaled_va, n, stream)
                })?;
                return Ok(());
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA euler_step_in_place requires contiguous BF16, FP16, or F32 tensors (got {other})"
                )));
            }
        }
    }

    if ctx.record_dry_run_op("euler_step_in_place", &[x, pred], &[x], None) { return Ok(()); }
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
    let _verify = ctx.enter_verified_op("cat", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let mut cursor = 0usize;
        for t in tensors {
            let len = t.shape()[axis];
            if len > 0 {
                let mut dst_slice = out.narrow(axis as isize, cursor, len)?;
                copy_into(ctx, t, &mut dst_slice)?;
                cursor += len;
            }
        }
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        // Fast path 1: 2-tensor NCHW channel concat on dim 1 using fused 2-byte `channel_concat_bf16`.
        if tensors.len() == 2
            && ndim == 4
            && axis == 1
            && matches!(dtype, DType::Bf16 | DType::Fp16)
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

    if ctx.record_dry_run_op("cat", tensors, &[&out], None) { return Ok(out); }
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
    let _verify = ctx.enter_verified_op_bytes("contiguous", x.byte_len() as u64, false);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let out = ctx.alloc(x.dim_vec(), x.dtype())?;
        if x.numel() == 0 {
            return Ok(out);
        }
        let mdt = MetalDType::from_dtype(x.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (src_buf, src_off) = metal.resolve_tensor(x)?;
        let (dst_buf, dst_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().copy_strided(
            MetalBufSlice::new(&src_buf, src_off),
            MetalBufSlice::new(&dst_buf, dst_off),
            x.shape(),
            x.strides(),
            out.strides(),
            mdt,
        )?;
        return Ok(out);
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
    if ctx.record_dry_run_op("contiguous", &[x], &[&out], None) { return Ok(out); }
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
            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() && !matches!(x_c.dtype(), DType::Bf16 | DType::Fp16) {
                return Ok(contiguous(ctx, &x_c.permute(&[0, 2, 3, 1])?)?.with_layout(Layout::Nhwc));
            }
            let (n, c, h, w) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
            let out = ctx
                .alloc([n, h, w, c], x_c.dtype())?
                .with_layout(Layout::Nhwc);
            let _verify = ctx.enter_verified_op("to_layout", &[&out]);

            #[cfg(feature = "metal")]
            if ctx.engine().is_metal() {
                let mdt = MetalDType::from_dtype(x_c.dtype())?;
                let metal = ctx.engine().metal_inner()?;
                let (src_buf, src_off) = metal.resolve_tensor(&x_c)?;
                let (dst_buf, dst_off) = metal.resolve_tensor_mut(&out)?;
                metal.ctx().nchw_to_nhwc(
                    MetalBufSlice::new(&src_buf, src_off),
                    MetalBufSlice::new(&dst_buf, dst_off),
                    n,
                    c,
                    h,
                    w,
                    mdt,
                )?;
                return Ok(out);
            }

            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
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

            if ctx.record_dry_run_op("to_layout", &[&x_c], &[&out], None) { return Ok(out); }
            let permuted = x_c.permute(&[0, 2, 3, 1])?;
            let vals = ctx.engine().read_tensor_f32_cpu(&permuted)?;
            ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
            Ok(out)
        }
        (Layout::Nhwc | Layout::Contiguous, Layout::Nchw) if x.ndim() == 4 => {
            let x_c = contiguous(ctx, x)?;
            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() && !matches!(x_c.dtype(), DType::Bf16 | DType::Fp16) {
                return Ok(contiguous(ctx, &x_c.permute(&[0, 3, 1, 2])?)?.with_layout(Layout::Nchw));
            }
            let (n, h, w, c) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?);
            let out = ctx
                .alloc([n, c, h, w], x_c.dtype())?
                .with_layout(Layout::Nchw);
            let _verify = ctx.enter_verified_op("to_layout", &[&out]);

            #[cfg(feature = "metal")]
            if ctx.engine().is_metal() {
                let mdt = MetalDType::from_dtype(x_c.dtype())?;
                let metal = ctx.engine().metal_inner()?;
                let (src_buf, src_off) = metal.resolve_tensor(&x_c)?;
                let (dst_buf, dst_off) = metal.resolve_tensor_mut(&out)?;
                metal.ctx().nhwc_to_nchw(
                    MetalBufSlice::new(&src_buf, src_off),
                    MetalBufSlice::new(&dst_buf, dst_off),
                    n,
                    c,
                    h,
                    w,
                    mdt,
                )?;
                return Ok(out);
            }

            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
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

            if ctx.record_dry_run_op("to_layout", &[&x_c], &[&out], None) { return Ok(out); }
            let permuted = x_c.permute(&[0, 3, 1, 2])?;
            let vals = ctx.engine().read_tensor_f32_cpu(&permuted)?;
            ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
            Ok(out)
        }
        (Layout::Nchw | Layout::Contiguous, Layout::Nhwc) if x.ndim() == 5 => {
            let x_c = contiguous(ctx, x)?;
            let (n, c, t, h, w) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?, x_c.dim(4)?);
            let _verify = ctx.enter_verified_op_bytes("to_layout", x_c.byte_len() as u64, false);
            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                let cuda = ctx.engine().cuda_inner()?;
                if matches!(x_c.dtype(), DType::Bf16 | DType::Fp16)
                    && let Some(conv_ops) = cuda.conv_vae_ops()
                {
                    let out = ctx
                        .alloc([n, t, h, w, c], x_c.dtype())?
                        .with_layout(Layout::Nhwc);
                    conv_ops.nchw_to_nhwc_bf16(
                        cuda.resolve_va(&x_c)?,
                        cuda.resolve_va(&out)?,
                        n,
                        c,
                        t * h * w,
                        cuda.compute_stream(),
                    )?;
                    return Ok(out);
                }
                return Ok(
                    contiguous(ctx, &x_c.permute(&[0, 2, 3, 4, 1])?)?.with_layout(Layout::Nhwc),
                );
            }
            let permuted = x_c.permute(&[0, 2, 3, 4, 1])?;
            #[cfg(feature = "metal")]
            if ctx.engine().is_metal() {
                return Ok(contiguous(ctx, &permuted)?.with_layout(Layout::Nhwc));
            }
            let out = ctx
                .alloc([n, t, h, w, c], x_c.dtype())?
                .with_layout(Layout::Nhwc);
            if ctx.record_dry_run_op("to_layout", &[&x_c], &[&out], None) { return Ok(out); }
            let vals = ctx.engine().read_tensor_f32_cpu(&permuted)?;
            ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
            Ok(out)
        }
        (Layout::Nhwc | Layout::Contiguous, Layout::Nchw) if x.ndim() == 5 => {
            let x_c = contiguous(ctx, x)?;
            let (n, t, h, w, c) = (x_c.dim(0)?, x_c.dim(1)?, x_c.dim(2)?, x_c.dim(3)?, x_c.dim(4)?);
            let _verify = ctx.enter_verified_op_bytes("to_layout", x_c.byte_len() as u64, false);
            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                let cuda = ctx.engine().cuda_inner()?;
                if matches!(x_c.dtype(), DType::Bf16 | DType::Fp16)
                    && let Some(conv_ops) = cuda.conv_vae_ops()
                {
                    let out = ctx
                        .alloc([n, c, t, h, w], x_c.dtype())?
                        .with_layout(Layout::Nchw);
                    conv_ops.nhwc_to_nchw_bf16(
                        cuda.resolve_va(&x_c)?,
                        cuda.resolve_va(&out)?,
                        n,
                        c,
                        t * h * w,
                        cuda.compute_stream(),
                    )?;
                    return Ok(out);
                }
                return Ok(
                    contiguous(ctx, &x_c.permute(&[0, 4, 1, 2, 3])?)?.with_layout(Layout::Nchw),
                );
            }
            let permuted = x_c.permute(&[0, 4, 1, 2, 3])?;
            #[cfg(feature = "metal")]
            if ctx.engine().is_metal() {
                return Ok(contiguous(ctx, &permuted)?.with_layout(Layout::Nchw));
            }
            let out = ctx
                .alloc([n, c, t, h, w], x_c.dtype())?
                .with_layout(Layout::Nchw);
            if ctx.record_dry_run_op("to_layout", &[&x_c], &[&out], None) { return Ok(out); }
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
    let _verify = ctx.enter_verified_op_bytes("to_dtype", (x.numel() * dtype.byte_size()) as u64, false);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let src_dt = MetalDType::from_dtype(x.dtype())?;
        let dst_dt = MetalDType::from_dtype(dtype)?;
        let x_c = contiguous(ctx, x)?;
        let out = ctx.alloc(x_c.dim_vec(), dtype)?.with_layout(x_c.layout());
        if x_c.numel() > 0 {
            let metal = ctx.engine().metal_inner()?;
            let (src_buf, src_off) = metal.resolve_tensor(&x_c)?;
            let (dst_buf, dst_off) = metal.resolve_tensor_mut(&out)?;
            metal.ctx().cast_dtype(
                MetalBufSlice::new(&src_buf, src_off),
                MetalBufSlice::new(&dst_buf, dst_off),
                x_c.numel(),
                src_dt,
                dst_dt,
            )?;
        }
        return Ok(out);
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
    if ctx.record_dry_run_op("to_dtype", &[x], &[&out], None) { return Ok(out); }
    let vals = ctx.engine().read_tensor_f32_cpu(x)?;
    ctx.engine().write_tensor_f32_cpu(&out, &vals)?;
    Ok(out)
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
    let _verify = ctx.enter_verified_op("copy_into", &[dst]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if dst.is_contiguous()
            && let Some(host_bytes) = extract_host_contiguous_bytes(src)?
        {
            return ctx.upload_bytes_into(dst, &host_bytes);
        }
        let Ok(mdt) = MetalDType::from_dtype(src.dtype()) else { return crate::metal_ggml::copy_strided_u8_tensor(ctx, src, dst); };
        let metal = ctx.engine().metal_inner()?;
        let (src_buf, src_off) = metal.resolve_tensor(src)?;
        let (dst_buf, dst_off) = metal.resolve_tensor_mut(dst)?;
        if std::sync::Arc::ptr_eq(&src_buf, &dst_buf)
            && src_off == dst_off
            && src.strides() == dst.strides()
        {
            return Ok(());
        }
        return metal.ctx().copy_strided(
            MetalBufSlice::new(&src_buf, src_off),
            MetalBufSlice::new(&dst_buf, dst_off),
            src.shape(),
            src.strides(),
            dst.strides(),
            mdt,
        );
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let dst_row_strided = dst.ndim() == 2
            && dst.strides()[1] == 1
            && dst.strides()[0] >= dst.dim(1)?;
        if !dst.is_contiguous() {
            if !dst_row_strided {
                return Err(Error::Config(
                    "CUDA nn::copy_into requires contiguous or 2D row-strided destination tensor"
                        .into(),
                ));
            }
            let eb = dst.dtype().byte_size();
            let width_bytes = dst.shape()[1] * eb;
            let height = dst.shape()[0];
            let dst_pitch = dst.strides()[0] * eb;
            let src_row_strided = src.ndim() == 2
                && !matches!(src.storage(), StorageRef::Host(_))
                && src.strides()[1] == 1
                && src.strides()[0] >= src.dim(1)?;
            let (src_dev, src_pitch) = if let Some(host_bytes) = extract_host_contiguous_bytes(src)? {
                let mut tmp = ctx.alloc(src.dim_vec(), src.dtype())?;
                ctx.upload_bytes_into(&mut tmp, &host_bytes)?;
                (tmp, width_bytes)
            } else if src_row_strided {
                (src.clone(), src.strides()[0] * eb)
            } else {
                (contiguous(ctx, src)?, width_bytes)
            };
            let cuda = ctx.engine().cuda_inner()?;
            let src_va = cuda.resolve_va(&src_dev)?;
            let dst_va = cuda.resolve_va(dst)?;
            if src_va == dst_va && src_pitch == dst_pitch {
                return Ok(());
            }
            return cuda.memcpy_2d_dtod_async(
                dst_va,
                dst_pitch,
                0,
                src_va,
                src_pitch,
                0,
                width_bytes,
                height,
            );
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

    if ctx.record_dry_run_op("copy_into", &[src], &[dst], None) { return Ok(()); }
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

/// Broadcast-add per-channel `[B, C]` (or `[B, C, 1, 1]` / `[B, 1, 1, C]`) `bias` into 4D NCHW
/// `[B, C, H, W]` or NHWC `[B, H, W, C]` tensor `x` in-place (used by SDXL / UNet ResNet
/// `time_emb_proj` addition).
pub fn broadcast_channel_add_in_place(ctx: &StepCtx, x: &mut Tensor, bias: &Tensor) -> Result<()> {
    x.validate_live()?;
    bias.validate_live()?;
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::broadcast_channel_add_in_place expects 4D [B, C, H, W] or NHWC [B, H, W, C], got {:?}",
            x.shape()
        )));
    }
    let is_nhwc = x.layout() == Layout::Nhwc;
    let (batch, channels, h, w) = if is_nhwc {
        (x.dim(0)?, x.dim(3)?, x.dim(1)?, x.dim(2)?)
    } else {
        (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
    };
    let valid_bias_shape = bias.shape() == [batch, channels]
        || bias.shape() == [batch, channels, 1, 1]
        || (is_nhwc && bias.shape() == [batch, 1, 1, channels]);
    if !valid_bias_shape || x.dtype() != bias.dtype() {
        return Err(Error::Config(format!(
            "nn::broadcast_channel_add_in_place mismatch: x={:?} ({}), bias={:?} ({}); expected bias shape [{batch}, {channels}] or [{batch}, {channels}, 1, 1]",
            x.shape(),
            x.dtype(),
            bias.shape(),
            bias.dtype()
        )));
    }

    if x.numel() == 0 {
        return Ok(());
    }
    let _verify = ctx.enter_verified_op("broadcast_channel_add_in_place", &[x]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        if !x.is_contiguous() {
            return Err(Error::Unsupported(
                "Metal broadcast_channel_add_in_place requires contiguous x tensor".into(),
            ));
        }
        let mdt = MetalDType::from_dtype(x.dtype())?;
        let bias_c = contiguous(ctx, bias)?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor_mut(x)?;
        let (b_buf, b_off) = metal.resolve_tensor(&bias_c)?;
        return metal.ctx().broadcast_channel_add_in_place(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&b_buf, b_off),
            batch,
            channels,
            h * w,
            is_nhwc,
            mdt,
        );
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        if !x.is_contiguous() || !matches!(x.dtype(), DType::Bf16 | DType::Fp16 | DType::F32) {
            return Err(Error::Unsupported(format!(
                "CUDA broadcast_channel_add_in_place requires contiguous BF16, FP16, or F32 tensors (got {})",
                x.dtype()
            )));
        }
        let bias_c = contiguous(ctx, bias)?;
        let cuda = ctx.engine().cuda_inner()?;
        if x.dtype() == DType::Fp16 {
            let hw = h * w;
            let batch_x_bytes = (hw * channels * 2) as u64;
            let batch_b_bytes = (channels * 2) as u64;
            let x_va = cuda.resolve_va(x)?;
            let bias_va = cuda.resolve_va(&bias_c)?;
            if is_nhwc {
                for bi in 0..batch {
                    cuda.ops().add_bias_f16(
                        x_va + (bi as u64) * batch_x_bytes,
                        bias_va + (bi as u64) * batch_b_bytes,
                        hw as i64,
                        channels as i32,
                        cuda.compute_stream(),
                    )?;
                }
                return Ok(());
            }
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA sidecar missing strassen_conv_vae bundle for FP16 broadcast_channel_add_in_place"
                        .into(),
                )
            })?;
            for bi in 0..batch {
                conv_ops.add_nchw_bias_f16(
                    x_va + (bi as u64) * batch_x_bytes,
                    bias_va + (bi as u64) * batch_b_bytes,
                    1,
                    channels,
                    hw,
                    cuda.compute_stream(),
                )?;
            }
            return Ok(());
        }
        if x.dtype() == DType::F32 {
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA sidecar missing strassen_conv_vae bundle for F32 broadcast_channel_add_in_place"
                        .into(),
                )
            })?;
            let hw = h * w;
            let batch_x_bytes = (hw * channels * 4) as u64;
            let batch_b_bytes = (channels * 4) as u64;
            if is_nhwc || channels == 1 {
                let x_va = cuda.resolve_va(x)?;
                let bias_va = cuda.resolve_va(&bias_c)?;
                for bi in 0..batch {
                    conv_ops.add_bias_f32(
                        x_va + (bi as u64) * batch_x_bytes,
                        bias_va + (bi as u64) * batch_b_bytes,
                        hw,
                        channels,
                        cuda.compute_stream(),
                    )?;
                }
                return Ok(());
            }
            return ctx.scope(|s| {
                let x_hwc =
                    contiguous(s, &x.view([batch, channels, hw])?.permute(&[0, 2, 1])?)?;
                let x_va = cuda.resolve_va(&x_hwc)?;
                let bias_va = cuda.resolve_va(&bias_c)?;
                for bi in 0..batch {
                    conv_ops.add_bias_f32(
                        x_va + (bi as u64) * batch_x_bytes,
                        bias_va + (bi as u64) * batch_b_bytes,
                        hw,
                        channels,
                        cuda.compute_stream(),
                    )?;
                }
                let x_chw = contiguous(s, &x_hwc.permute(&[0, 2, 1])?)?
                    .view([batch, channels, h, w])?;
                copy_into(s, &x_chw, x)
            });
        }
        if is_nhwc {
            let x_va = cuda.resolve_va(x)?;
            let bias_va = cuda.resolve_va(&bias_c)?;
            let hw = h * w;
            let batch_x_bytes = (hw * channels * 2) as u64;
            let batch_b_bytes = (channels * 2) as u64;
            for bi in 0..batch {
                cuda.ops().add_bias_bf16(
                    x_va + (bi as u64) * batch_x_bytes,
                    bias_va + (bi as u64) * batch_b_bytes,
                    hw as i64,
                    channels as i32,
                    cuda.compute_stream(),
                )?;
            }
            return Ok(());
        }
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

    if ctx.record_dry_run_op("broadcast_channel_add_in_place", &[x, bias], &[x], None) { return Ok(()); }
    let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let b_vals = ctx.engine().read_tensor_f32_cpu(bias)?;
    let hw = h * w;
    if is_nhwc {
        for b in 0..batch {
            let b_off = b * channels;
            for i in 0..hw {
                let px = (b * hw + i) * channels;
                for c in 0..channels {
                    x_vals[px + c] += b_vals[b_off + c];
                }
            }
        }
    } else {
        for b in 0..batch {
            for c in 0..channels {
                let add = b_vals[b * channels + c];
                let base = (b * channels + c) * hw;
                for i in 0..hw {
                    x_vals[base + i] += add;
                }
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
    let _verify = ctx.enter_verified_op("cfg_blend", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let mdt = MetalDType::from_dtype(u_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (u_buf, u_off) = metal.resolve_tensor(&u_c)?;
        let (c_buf, c_off) = metal.resolve_tensor(&c_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().cfg_blend(
            MetalBufSlice::new(&u_buf, u_off),
            MetalBufSlice::new(&c_buf, c_off),
            MetalBufSlice::new(&o_buf, o_off),
            guidance,
            u_c.numel(),
            mdt,
        )?;
        return Ok(out);
    }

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

    if ctx.record_dry_run_op("cfg_blend", &[&u_c, &c_c], &[&out], None) { return Ok(out); }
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

/// Whether the native CUDA compact 4-tap bicubic kernel is active for `dtype` on `ctx`.
pub fn has_cuda_compact_bicubic(ctx: &StepCtx, dtype: DType) -> bool {
    #[cfg(feature = "cuda")]
    {
        if ctx.engine().is_cuda()
            && matches!(dtype, DType::Bf16 | DType::Fp16 | DType::F32)
            && let Ok(cuda) = ctx.engine().cuda_inner()
        {
            return cuda
                .conv_vae_ops()
                .is_some_and(|cv| cv.has_bicubic_interpolate(dtype));
        }
    }
    let _ = (ctx, dtype);
    false
}

/// Convert a 4D NCHW `[B, 3, H, W]` BF16/F32 tensor in `[-1, 1]` directly to interleaved RGB8
/// `[B, H, W, 3]` (`DType::U8`, `Layout::Nhwc`) on CUDA when the sidecar exports
/// `strassen_nchw_to_rgb8_{bf16,f32}` (exact match to `((v + 1.0) * 127.5).round().clamp(0, 255)`).
///
/// Returns `Ok(None)` on non-CUDA engines or older sidecars lacking the symbol.
pub fn nchw_to_rgb8_neg1_pos1_cuda_if_supported(
    ctx: &StepCtx,
    x: &Tensor,
) -> Result<Option<Tensor>> {
    x.validate_live()?;
    if x.ndim() != 4 || x.dim(1)? != 3 {
        return Err(Error::Config(format!(
            "nn::nchw_to_rgb8_neg1_pos1_cuda_if_supported expects [B, 3, H, W], got {:?}",
            x.shape()
        )));
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() && matches!(x.dtype(), DType::Bf16 | DType::Fp16 | DType::F32) {
        let cuda = ctx.engine().cuda_inner()?;
        if let Some(conv_ops) = cuda.conv_vae_ops()
            && conv_ops.has_nchw_to_rgb8(x.dtype())
        {
            let (b, h, w) = (x.dim(0)?, x.dim(2)?, x.dim(3)?);
            let x_c = contiguous(ctx, x)?;
            let out = ctx
                .alloc([b, h, w, 3], DType::U8)?
                .with_layout(Layout::Nhwc);
            let x_va = cuda.resolve_va(&x_c)?;
            let out_va = cuda.resolve_va(&out)?;
            conv_ops.nchw_to_rgb8(
                x_c.dtype(),
                x_va,
                out_va,
                b,
                h * w,
                cuda.compute_stream(),
            )?;
            return Ok(Some(out));
        }
    }
    Ok(None)
}

/// 2D bicubic spatial interpolation (`F.interpolate(..., mode="bicubic")`) over 4D NCHW
/// `[B, C, H_in, W_in] -> [B, C, out_h, out_w]`.
///
/// Matches PyTorch's Keys cubic kernel (`a = -0.75`) for both `align_corners = false` and
/// `align_corners = true`. On CUDA, uses the compact 4-tap Keys bicubic kernel (zero scratch,
/// 100% CUDA Graph safe) when exported by the sidecar, falling back to dense cuBLASLt separable
/// matrices only on older sidecars that do not export the symbol.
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
    if out_h == in_h && out_w == in_w {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }

    // Fast GPU path 1: compact single-pass 4x4 Keys bicubic kernel (318x fewer FLOPs than dense
    // matmul on RelayVSR 1080p, zero intermediate scratch, zero H2D weight tables, CUDA Graph safe).
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda()
        && b > 0
        && c > 0
        && matches!(x.dtype(), DType::Bf16 | DType::Fp16 | DType::F32)
    {
        let cuda = ctx.engine().cuda_inner()?;
        if let Some(conv_ops) = cuda.conv_vae_ops()
            && conv_ops.has_bicubic_interpolate(x.dtype())
        {
            let x_c = contiguous(ctx, x)?;
            let out = ctx
                .alloc([b, c, out_h, out_w], x_c.dtype())?
                .with_layout(Layout::Nchw);
            let x_va = cuda.resolve_va(&x_c)?;
            let out_va = cuda.resolve_va(&out)?;
            conv_ops.bicubic_interpolate_nchw(
                x_c.dtype(),
                x_va,
                out_va,
                b,
                c,
                in_h,
                in_w,
                out_h,
                out_w,
                align_corners,
                cuda.compute_stream(),
            )?;
            return Ok(out);
        }
    }

    // Fast GPU path 2 (fallback on older sidecars without compact bicubic): exact FP32
    // separable bicubic via cached 1D Keys weight matrices + cuBLASLt `linear_f32`.
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda()
        && b > 0
        && c > 0
        && matches!(x.dtype(), DType::Bf16 | DType::Fp16 | DType::F32)
        && in_w.saturating_mul(out_w) <= 16_000_000
        && in_h.saturating_mul(out_h) <= 16_000_000
    {
        let cuda = ctx.engine().cuda_inner()?;
        let build_1d_matrix = |in_len: usize, out_len: usize| -> Vec<f32> {
            let max_i = (in_len - 1) as isize;
            let mut mat = vec![0.0f32; out_len * in_len];
            for o in 0..out_len {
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
                let row = &mut mat[o * in_len..(o + 1) * in_len];
                for k in 0..4 {
                    row[idx[k]] = (f64::from(row[idx[k]]) + w[k]) as f32;
                }
            }
            mat
        };
        let wx_opt = cuda.get_or_upload_bicubic_weights_f32(
            in_w,
            out_w,
            align_corners,
            ctx.is_capturing(),
            || build_1d_matrix(in_w, out_w),
        )?;
        let wy_opt = cuda.get_or_upload_bicubic_weights_f32(
            in_h,
            out_h,
            align_corners,
            ctx.is_capturing(),
            || build_1d_matrix(in_h, out_h),
        )?;
        if let (Some(wx_buf), Some(wy_buf)) = (wx_opt, wy_opt) {
            return ctx
                .scoped_out([b, c, out_h, out_w], x.dtype(), |s, out| {
                    let bc = b * c;
                    let x_c = contiguous(s, x)?;
                    let x_f32 = to_dtype(s, &x_c, DType::F32)?;
                    let tmp = s.alloc([bc * in_h, out_w], DType::F32)?;
                    // Resolve VAs strictly AFTER scratch allocations.
                    let x_view = crate::raw_tensor::TensorView::new(
                        cuda.resolve_va(&x_f32)?,
                        DType::F32,
                        vec![bc * in_h, in_w],
                    )?;
                    let wx_view = crate::raw_tensor::TensorView::new(
                        wx_buf.ptr(),
                        DType::F32,
                        vec![out_w, in_w],
                    )?;
                    let tmp_view = crate::raw_tensor::TensorView::new(
                        cuda.resolve_va(&tmp)?,
                        DType::F32,
                        vec![bc * in_h, out_w],
                    )?;
                    crate::ops::gpu::linear_f32(
                        cuda.cublas(),
                        cuda.conv_vae_ops(),
                        &x_view,
                        &wx_view,
                        None,
                        &tmp_view,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                    let tmp_t = contiguous(s, &tmp.view([bc, in_h, out_w])?.transpose(1, 2)?)?;
                    let out_t = s.alloc([bc * out_w, out_h], DType::F32)?;
                    let tmp_t_view = crate::raw_tensor::TensorView::new(
                        cuda.resolve_va(&tmp_t)?,
                        DType::F32,
                        vec![bc * out_w, in_h],
                    )?;
                    let wy_view = crate::raw_tensor::TensorView::new(
                        wy_buf.ptr(),
                        DType::F32,
                        vec![out_h, in_h],
                    )?;
                    let out_t_view = crate::raw_tensor::TensorView::new(
                        cuda.resolve_va(&out_t)?,
                        DType::F32,
                        vec![bc * out_w, out_h],
                    )?;
                    crate::ops::gpu::linear_f32(
                        cuda.cublas(),
                        cuda.conv_vae_ops(),
                        &tmp_t_view,
                        &wy_view,
                        None,
                        &out_t_view,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                    let out_f32 =
                        contiguous(s, &out_t.view([bc, out_w, out_h])?.transpose(1, 2)?)?
                            .view([b, c, out_h, out_w])?;
                    let out_cast = to_dtype(s, &out_f32, out.dtype())?;
                    copy_into(s, &out_cast, out)
                })
                .map(|t| t.with_layout(Layout::Nchw));
        }
    }

    if ctx.is_capturing() {
        return Err(Error::Schedule(
            "nn::interpolate_2d_bicubic cannot execute host fallback inside a CUDA graph capture segment; warm up before capture or wrap in ctx.no_graph(...)"
                .into(),
        ));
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
        // Separable 2-pass FP64 bicubic (horizontal `in_h x out_w`, then vertical `out_h x out_w`):
        // mathematically identical to the 16-tap 2D loop while cutting horizontal work by `4 * out_h / in_h`
        // (16x fewer horizontal 4-tap evaluations on 4x video upscaling such as RelayVSR 270p -> 1080p).
        let mut tmp = vec![0.0f64; in_h * out_w];
        let in_hw = in_h * in_w;
        let out_hw = out_h * out_w;
        for bi in 0..b {
            for ci in 0..c {
                let src_plane = &x_vals[(bi * c + ci) * in_hw..(bi * c + ci + 1) * in_hw];
                let dst_plane = &mut res[(bi * c + ci) * out_hw..(bi * c + ci + 1) * out_hw];
                for iy in 0..in_h {
                    let src_row = &src_plane[iy * in_w..(iy + 1) * in_w];
                    let tmp_row = &mut tmp[iy * out_w..(iy + 1) * out_w];
                    for (ox, (xs, wx)) in x_taps.iter().enumerate() {
                        tmp_row[ox] = wx[0] * f64::from(src_row[xs[0]])
                            + wx[1] * f64::from(src_row[xs[1]])
                            + wx[2] * f64::from(src_row[xs[2]])
                            + wx[3] * f64::from(src_row[xs[3]]);
                    }
                }
                for (oy, (ys, wy)) in y_taps.iter().enumerate() {
                    let dst_row = &mut dst_plane[oy * out_w..(oy + 1) * out_w];
                    let r0 = &tmp[ys[0] * out_w..(ys[0] + 1) * out_w];
                    let r1 = &tmp[ys[1] * out_w..(ys[1] + 1) * out_w];
                    let r2 = &tmp[ys[2] * out_w..(ys[2] + 1) * out_w];
                    let r3 = &tmp[ys[3] * out_w..(ys[3] + 1) * out_w];
                    let (w0, w1, w2, w3) = (wy[0], wy[1], wy[2], wy[3]);
                    for ox in 0..out_w {
                        dst_row[ox] = (w0 * r0[ox] + w1 * r1[ox] + w2 * r2[ox] + w3 * r3[ox]) as f32;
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
    let _verify = ctx.enter_verified_op("row_softmax_in_place", &[x]);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let dt = x.dtype();
        if dt != DType::Bf16 && dt != DType::Fp16 {
            return Err(Error::Unsupported(format!(
                "CUDA nn::row_softmax_in_place currently requires BF16 or FP16 (got {dt})"
            )));
        }
        let cols_i32 = i32::try_from(cols)
            .map_err(|_| Error::Config(format!("row_softmax cols {cols} overflows i32")))?;
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        if dt == DType::Fp16 {
            return cuda
                .ops()
                .row_softmax_f16(x_va, rows as i64, cols_i32, cuda.compute_stream());
        }
        return cuda
            .ops()
            .row_softmax_bf16(x_va, rows as i64, cols_i32, cuda.compute_stream());
    }

    if ctx.record_dry_run_op("row_softmax_in_place", &[x], &[x], None) { return Ok(()); }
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
/// Writes directly into `out` (`[N, S_q, 1, D]`) without materializing the full `[S_q, S_kv]`
/// score matrix or round-tripping activations to host memory on CUDA. Supports both self-attention
/// (`S_q == S_kv`) and rectangular cross/frame-causal attention (`S_q != S_kv`).
pub fn tiled_single_head_sdpa_bf16(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
    tile_q: usize,
) -> Result<()> {
    let scale = if q.ndim() == 4 {
        let d = q.dim(3)?;
        if d > 0 {
            1.0_f32 / (d as f32).sqrt()
        } else {
            1.0
        }
    } else {
        1.0
    };
    tiled_single_head_sdpa_bf16_scaled(ctx, q, k, v, out, tile_q, scale)
}

/// Internal explicit-scale entrypoint backing [`tiled_single_head_sdpa_bf16`] and
/// [`crate::v1::nn::attention::Attention`] auto-routing for single-head `d > 256` VAE attention.
pub(crate) fn tiled_single_head_sdpa_bf16_scaled(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
    tile_q: usize,
    scale: f32,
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
    if q.shape() != out.shape()
        || k.shape() != v.shape()
        || q.dim(0)? != k.dim(0)?
        || q.dim(2)? != k.dim(2)?
        || q.dim(3)? != k.dim(3)?
    {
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
    let (n, seq_q, heads, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    let seq_kv = k.dim(1)?;
    if heads != 1 {
        return Err(Error::Config(format!(
            "tiled_single_head_sdpa_bf16 requires single-head [N, S, 1, D], got heads={heads}"
        )));
    }
    if n == 0 || seq_q == 0 || d == 0 {
        return Ok(());
    }
    if seq_kv == 0 {
        return Err(Error::Config(
            "tiled_single_head_sdpa_bf16 requires seq_kv > 0 when seq_q > 0".into(),
        ));
    }
    let bq = if tile_q == 0 { 2048 } else { tile_q }.min(seq_q);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let dt = q.dtype();
        if dt != DType::Bf16 && dt != DType::Fp16 {
            return Err(Error::Unsupported(format!(
                "CUDA tiled_single_head_sdpa_bf16 requires BF16 or FP16 (got {dt})"
            )));
        }
        let seq_kv_i32 = i32::try_from(seq_kv).map_err(|_| {
            Error::Config(format!("tiled_single_head_sdpa seq_kv {seq_kv} overflows i32"))
        })?;
        return ctx.scope(|s| {
            // Allocate all contiguous inputs/outputs and reusable `[bq, seq_kv]` score tile BEFORE
            // resolving any CUDA VAs so scratch slab growth cannot invalidate resolved pointers.
            let q_c = contiguous(s, q)?;
            let k_c = contiguous(s, k)?;
            let v_c = contiguous(s, v)?;
            let (out_target, needs_copy_back) = if out.is_contiguous() {
                (out.clone(), false)
            } else {
                (s.alloc([n, seq_q, 1, d], dt)?, true)
            };
            let scores = s.alloc([bq, seq_kv], dt)?;

            let cuda = s.engine().cuda_inner()?;
            let q_va = cuda.resolve_va(&q_c)?;
            let k_va = cuda.resolve_va(&k_c)?;
            let v_va = cuda.resolve_va(&v_c)?;
            let o_va = cuda.resolve_va(&out_target)?;
            let scores_va = cuda.resolve_va(&scores)?;
            let ws = cuda.cublas_workspace();
            let stream = cuda.compute_stream();
            let q_batch_bytes = (seq_q * d * 2) as u64;
            let kv_batch_bytes = (seq_kv * d * 2) as u64;

            for bi in 0..n {
                let q_off = (bi as u64) * q_batch_bytes;
                let kv_off = (bi as u64) * kv_batch_bytes;
                let q_b = q_va + q_off;
                let k_b = k_va + kv_off;
                let v_b = v_va + kv_off;
                let o_b = o_va + q_off;

                let mut q_start = 0usize;
                while q_start < seq_q {
                    let chunk = (seq_q - q_start).min(bq);
                    let chunk_off = (q_start * d * 2) as u64;
                    let q_chunk = q_b + chunk_off;
                    let o_chunk = o_b + chunk_off;

                    if dt == DType::Fp16 {
                        cuda.cublas().linear_fp16_scaled(
                            q_chunk, k_b, scores_va, chunk, seq_kv, d, scale, ws, stream,
                        )?;
                        cuda.ops()
                            .row_softmax_f16(scores_va, chunk as i64, seq_kv_i32, stream)?;
                        cuda.cublas()
                            .matmul_nn_fp16(scores_va, v_b, o_chunk, chunk, d, seq_kv, ws, stream)?;
                    } else {
                        cuda.cublas().linear_bf16_scaled(
                            q_chunk, k_b, scores_va, chunk, seq_kv, d, scale, ws, stream,
                        )?;
                        cuda.ops()
                            .row_softmax_bf16(scores_va, chunk as i64, seq_kv_i32, stream)?;
                        cuda.cublas()
                            .matmul_nn_bf16(scores_va, v_b, o_chunk, chunk, d, seq_kv, ws, stream)?;
                    }

                    q_start += chunk;
                }
            }

            if needs_copy_back {
                copy_into(s, &out_target, out)?;
            }
            Ok(())
        });
    }

    // Exact FP32 tiled reference on CPU mirroring the GPU `[bq, seq_kv]` chunk schedule.
    let q_vals = ctx.engine().read_tensor_f32_cpu(q)?;
    let k_vals = ctx.engine().read_tensor_f32_cpu(k)?;
    let v_vals = ctx.engine().read_tensor_f32_cpu(v)?;
    let mut out_vals = vec![0.0_f32; n * seq_q * d];
    let mut scores = vec![0.0_f32; bq * seq_kv];

    for bi in 0..n {
        let q_batch_base = bi * seq_q * d;
        let kv_batch_base = bi * seq_kv * d;
        let mut q_start = 0usize;
        while q_start < seq_q {
            let chunk = (seq_q - q_start).min(bq);
            // 1. S_chunk = (Q_chunk @ K^T) * scale
            for r in 0..chunk {
                let q_row =
                    &q_vals[q_batch_base + (q_start + r) * d..q_batch_base + (q_start + r + 1) * d];
                let s_row = &mut scores[r * seq_kv..(r + 1) * seq_kv];
                for ki in 0..seq_kv {
                    let k_row = &k_vals[kv_batch_base + ki * d..kv_batch_base + (ki + 1) * d];
                    let mut dot = 0.0_f32;
                    for di in 0..d {
                        dot += q_row[di] * k_row[di];
                    }
                    s_row[ki] = dot * scale;
                }
            }
            // 2. Row softmax in-place over `scores[0..chunk, 0..seq_kv]`
            for r in 0..chunk {
                let s_row = &mut scores[r * seq_kv..(r + 1) * seq_kv];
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
                let p_row = &scores[r * seq_kv..(r + 1) * seq_kv];
                let o_row = &mut out_vals
                    [q_batch_base + (q_start + r) * d..q_batch_base + (q_start + r + 1) * d];
                for (ki, &p) in p_row.iter().enumerate() {
                    let v_row = &v_vals[kv_batch_base + ki * d..kv_batch_base + (ki + 1) * d];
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

// ============================================================================
// Shared Vision & Strict-FP32 Ops (BiRefNet BF16 + DAT2 FP32)
// ============================================================================

/// Elementwise unary activation opcode shared across BF16 and strict-FP32 vision models.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum UnaryOp {
    Relu,
    GeluErf,
    Sigmoid,
    TwoSigmoid,
    LeakyRelu(f32),
    Softplus,
}

#[inline]
fn softplus_f32_exact(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

fn erf_f64_exact(x: f64) -> f64 {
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

#[inline]
fn sigmoid_f64_exact(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Apply an elementwise unary activation (`ReLU`, `GELU(erf)`, `Sigmoid`, `2*Sigmoid`, `LeakyReLU`).
///
/// Works identically on CPU and CUDA for both `DType::Bf16` and `DType::F32`.
pub fn unary(ctx: &StepCtx, x: &Tensor, op: UnaryOp) -> Result<Tensor> {
    x.validate_live()?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc(x_c.dim_vec(), x_c.dtype())?.with_layout(x_c.layout());
    if out.numel() == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("unary", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { crate::metal_ggml::unary(ctx, &x_c, &out, op)?; return Ok(out); }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let (code, param) = match op {
            UnaryOp::Relu => (0, 0.0),
            UnaryOp::GeluErf => (1, 0.0),
            UnaryOp::Sigmoid => (2, 0.0),
            UnaryOp::TwoSigmoid => (3, 0.0),
            UnaryOp::LeakyRelu(slope) => (4, slope),
            UnaryOp::Softplus => (5, 0.0),
        };
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA nn::unary requires strassen_conv_vae bundle".into())
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.unary(x_c.dtype(), x_va, out_va, code, param, out.numel(), cuda.compute_stream())?;
        return Ok(out);
    }

    if ctx.record_dry_run_op("unary", &[&x_c], &[&out], None) { return Ok(out); }
    let vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let res: Vec<f32> = match op {
        UnaryOp::Relu => vals.into_iter().map(|v| v.max(0.0)).collect(),
        UnaryOp::GeluErf => vals
            .into_iter()
            .map(|v| {
                let xf = f64::from(v);
                (0.5 * xf * (1.0 + erf_f64_exact(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
            })
            .collect(),
        UnaryOp::Sigmoid => vals
            .into_iter()
            .map(|v| sigmoid_f64_exact(f64::from(v)) as f32)
            .collect(),
        UnaryOp::TwoSigmoid => vals
            .into_iter()
            .map(|v| (2.0 * sigmoid_f64_exact(f64::from(v))) as f32)
            .collect(),
        UnaryOp::LeakyRelu(slope) => vals
            .into_iter()
            .map(|v| if v >= 0.0 { v } else { v * slope })
            .collect(),
        UnaryOp::Softplus => vals.into_iter().map(softplus_f32_exact).collect(),
    };
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Elementwise multiplication `out = a * b` on CPU and CUDA (`DType::Bf16` and `DType::F32`).
pub fn mul(ctx: &StepCtx, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    a.validate_live()?;
    b.validate_live()?;
    if a.shape() != b.shape() {
        return Err(Error::Config(format!(
            "nn::mul shape mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    if a.dtype() != b.dtype() {
        return Err(Error::Config(format!(
            "nn::mul dtype mismatch: a={}, b={}",
            a.dtype(),
            b.dtype()
        )));
    }
    let a_c = contiguous(ctx, a)?;
    let b_c = contiguous(ctx, b)?;
    let out = ctx.alloc(a_c.dim_vec(), a_c.dtype())?.with_layout(a_c.layout());
    if out.numel() == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("mul", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { crate::metal_ggml::mul(ctx, &a_c, &b_c, &out)?; return Ok(out); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA nn::mul requires strassen_conv_vae bundle".into())
        })?;
        let a_va = cuda.resolve_va(&a_c)?;
        let b_va = cuda.resolve_va(&b_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.mul_elementwise(a_c.dtype(), a_va, b_va, out_va, out.numel(), cuda.compute_stream())?;
        return Ok(out);
    }

    if ctx.record_dry_run_op("mul", &[&a_c, &b_c], &[&out], None) { return Ok(out); }
    let av = ctx.engine().read_tensor_f32_cpu(&a_c)?;
    let bv = ctx.engine().read_tensor_f32_cpu(&b_c)?;
    let res: Vec<f32> = av.iter().zip(bv.iter()).map(|(&x, &y)| x * y).collect();
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Eval-mode `BatchNorm2d` on NCHW `[B, C, H, W]` with FP32 `[C]` weight/bias/mean/var parameters.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_eval_nchw(
    ctx: &StepCtx,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    eps: f32,
    abs_var: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    weight.validate_live()?;
    bias.validate_live()?;
    running_mean.validate_live()?;
    running_var.validate_live()?;
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::batch_norm_eval_nchw expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    for (label, t) in [
        ("weight", weight),
        ("bias", bias),
        ("running_mean", running_mean),
        ("running_var", running_var),
    ] {
        if t.dtype() != DType::F32 || t.numel() != c {
            return Err(Error::Config(format!(
                "nn::batch_norm_eval_nchw {label} expects {c} F32 elements, got {:?} ({})",
                t.shape(),
                t.dtype()
            )));
        }
    }
    let hw = h
        .checked_mul(w)
        .ok_or_else(|| Error::Config("nn::batch_norm_eval_nchw h*w overflow".into()))?;
    let x_c = contiguous(ctx, x)?;
    let w_c = contiguous(ctx, weight)?;
    let b_c = contiguous(ctx, bias)?;
    let m_c = contiguous(ctx, running_mean)?;
    let v_c = contiguous(ctx, running_var)?;
    let out = ctx.alloc([b, c, h, w], x_c.dtype())?.with_layout(Layout::Nchw);
    if out.numel() == 0 {
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA nn::batch_norm_eval_nchw requires strassen_conv_vae bundle".into())
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let w_va = cuda.resolve_va(&w_c)?;
        let b_va = cuda.resolve_va(&b_c)?;
        let m_va = cuda.resolve_va(&m_c)?;
        let v_va = cuda.resolve_va(&v_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.batch_norm_eval_nchw(
            x_c.dtype(),
            x_va,
            w_va,
            b_va,
            m_va,
            v_va,
            out_va,
            b,
            c,
            hw,
            eps,
            abs_var,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let gamma = ctx.engine().read_tensor_f32_cpu(&w_c)?;
    let beta = ctx.engine().read_tensor_f32_cpu(&b_c)?;
    let mean = ctx.engine().read_tensor_f32_cpu(&m_c)?;
    let var = ctx.engine().read_tensor_f32_cpu(&v_c)?;
    let mut scale = vec![0.0f64; c];
    let mut shift = vec![0.0f64; c];
    for ci in 0..c {
        let rv = var[ci];
        if !abs_var && (!rv.is_finite() || rv < 0.0) {
            return Err(Error::Weights(format!(
                "batch_norm_eval_nchw channel {ci} has invalid running_var {rv}"
            )));
        }
        let safe_var = if abs_var { rv.abs() } else { rv };
        let s = f64::from(gamma[ci]) / (f64::from(safe_var) + f64::from(eps)).sqrt();
        scale[ci] = s;
        shift[ci] = f64::from(beta[ci]) - f64::from(mean[ci]) * s;
    }
    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; xv.len()];
    for bi in 0..b {
        for ci in 0..c {
            let s = scale[ci];
            let sh = shift[ci];
            let start = (bi * c + ci) * hw;
            for i in start..start + hw {
                res[i] = (f64::from(xv[i]) * s + sh) as f32;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// PyTorch-exact 2D bilinear spatial interpolation on NCHW `[B, C, H_in, W_in] -> [B, C, out_h, out_w]`.
///
/// Works natively on GPU (`DType::Bf16` and `DType::F32`) and CPU.
pub fn interpolate_2d_bilinear(
    ctx: &StepCtx,
    x: &Tensor,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::interpolate_2d_bilinear expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let [b, c, in_h, in_w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if b == 0 || c == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::Config(format!(
            "nn::interpolate_2d_bilinear requires positive sizes, got [{b},{c},{in_h},{in_w}] -> ({out_h},{out_w})"
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([b, c, out_h, out_w], x_c.dtype())?.with_layout(Layout::Nchw);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::interpolate_2d_bilinear requires strassen_conv_vae bundle".into(),
            )
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.bilinear_interpolate_nchw(
            x_c.dtype(),
            x_va,
            out_va,
            b,
            c,
            in_h,
            in_w,
            out_h,
            out_w,
            align_corners,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let planes = b * c;
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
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
    let mut res = vec![0.0f32; planes * out_hw];
    for p in 0..planes {
        let s_base = p * in_hw;
        let o_base = p * out_hw;
        for (oy, &(y0, y1, wy)) in y_coords.iter().enumerate() {
            let r0 = s_base + y0 * in_w;
            let r1 = s_base + y1 * in_w;
            let dst_row = o_base + oy * out_w;
            for (ox, &(x0, x1, wx)) in x_coords.iter().enumerate() {
                let top = f64::from(xv[r0 + x0]) * (1.0 - wx) + f64::from(xv[r0 + x1]) * wx;
                let bot = f64::from(xv[r1 + x0]) * (1.0 - wx) + f64::from(xv[r1 + x1]) * wx;
                res[dst_row + ox] = (top * (1.0 - wy) + bot * wy) as f32;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Broadcast-multiply NCHW `[B, C, H, W]` feature map by `[B, 1, H, W]` spatial gate.
pub fn mul_spatial_gate_nchw(ctx: &StepCtx, x: &Tensor, gate: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    gate.validate_live()?;
    if x.ndim() != 4 || gate.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::mul_spatial_gate_nchw expects 4D tensors, got {:?} and {:?}",
            x.shape(),
            gate.shape()
        )));
    }
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    let [gb, gc, gh, gw] = [gate.dim(0)?, gate.dim(1)?, gate.dim(2)?, gate.dim(3)?];
    if gb != b || gc != 1 || gh != h || gw != w {
        return Err(Error::Config(format!(
            "nn::mul_spatial_gate_nchw shape mismatch: x=[{b},{c},{h},{w}] gate=[{gb},{gc},{gh},{gw}]"
        )));
    }
    if x.dtype() != gate.dtype() {
        return Err(Error::Config(format!(
            "nn::mul_spatial_gate_nchw dtype mismatch: x={}, gate={}",
            x.dtype(),
            gate.dtype()
        )));
    }
    let hw = h
        .checked_mul(w)
        .ok_or_else(|| Error::Config("nn::mul_spatial_gate_nchw h*w overflow".into()))?;
    let x_c = contiguous(ctx, x)?;
    let g_c = contiguous(ctx, gate)?;
    let out = ctx.alloc([b, c, h, w], x_c.dtype())?.with_layout(Layout::Nchw);
    if out.numel() == 0 {
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::mul_spatial_gate_nchw requires strassen_conv_vae bundle".into(),
            )
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let g_va = cuda.resolve_va(&g_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.mul_spatial_gate_nchw(
            x_c.dtype(),
            x_va,
            g_va,
            out_va,
            b,
            c,
            hw,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let gv = ctx.engine().read_tensor_f32_cpu(&g_c)?;
    let mut res = vec![0.0f32; xv.len()];
    for bi in 0..b {
        let g_plane = &gv[bi * hw..(bi + 1) * hw];
        for ci in 0..c {
            let base = (bi * c + ci) * hw;
            for i in 0..hw {
                res[base + i] = xv[base + i] * g_plane[i];
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Global average pooling `AdaptiveAvgPool2d((1, 1))` on NCHW `[B, C, H, W]` -> `[B, C, 1, 1]`.
pub fn adaptive_avg_pool2d_1x1(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::adaptive_avg_pool2d_1x1 expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(Error::Config(format!(
            "nn::adaptive_avg_pool2d_1x1 requires positive dims, got [{b},{c},{h},{w}]"
        )));
    }
    let hw = h
        .checked_mul(w)
        .ok_or_else(|| Error::Config("nn::adaptive_avg_pool2d_1x1 h*w overflow".into()))?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([b, c, 1, 1], x_c.dtype())?.with_layout(Layout::Nchw);

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::adaptive_avg_pool2d_1x1 requires strassen_conv_vae bundle".into(),
            )
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.adaptive_avg_pool2d_1x1(
            x_c.dtype(),
            x_va,
            out_va,
            b,
            c,
            hw,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let inv_hw = 1.0 / (hw as f64);
    let mut res = vec![0.0f32; b * c];
    for bi in 0..b {
        for ci in 0..c {
            let plane = &xv[(bi * c + ci) * hw..(bi * c + ci + 1) * hw];
            let sum: f64 = plane.iter().map(|&v| f64::from(v)).sum();
            res[bi * c + ci] = (sum * inv_hw) as f32;
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused zero-pad to `(hp, wp)`, cyclic roll `(-shift_h, -shift_w)`, and window partition:
/// `[B, H*W, C]` -> `[B * (hp/h_sp) * (wp/w_sp), h_sp * w_sp, C]`.
#[allow(clippy::too_many_arguments)]
pub fn window_partition_shift(
    ctx: &StepCtx,
    x: &Tensor,
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    h_sp: usize,
    w_sp: usize,
    shift_h: usize,
    shift_w: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::window_partition_shift expects 3D [B, H*W, C], got {:?}",
            x.shape()
        )));
    }
    let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
    if h == 0 || w == 0 || l != h * w || hp < h || wp < w || h_sp == 0 || w_sp == 0
        || !hp.is_multiple_of(h_sp) || !wp.is_multiple_of(w_sp)
    {
        return Err(Error::Config(format!(
            "nn::window_partition_shift invalid geometry: x=[{b},{l},{c}], hw=({h},{w}), padded=({hp},{wp}), win=({h_sp},{w_sp})"
        )));
    }
    let n_wy = hp / h_sp;
    let n_wx = wp / w_sp;
    let n_w = n_wy * n_wx;
    let win_n = h_sp * w_sp;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([b * n_w, win_n, c], x_c.dtype())?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::window_partition_shift requires strassen_conv_vae bundle".into(),
            )
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.window_partition_shift(
            x_c.dtype(),
            x_va,
            out_va,
            b,
            h,
            w,
            hp,
            wp,
            c,
            h_sp,
            w_sp,
            shift_h,
            shift_w,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; b * n_w * win_n * c];
    for bi in 0..b {
        for wy in 0..n_wy {
            for wx in 0..n_wx {
                let w_idx = wy * n_wx + wx;
                let win_base = (bi * n_w + w_idx) * win_n * c;
                for ly in 0..h_sp {
                    let sy = (wy * h_sp + ly + shift_h) % hp;
                    if sy >= h {
                        continue;
                    }
                    for lx in 0..w_sp {
                        let sx = (wx * w_sp + lx + shift_w) % wp;
                        if sx >= w {
                            continue;
                        }
                        let src_off = ((bi * h + sy) * w + sx) * c;
                        let dst_off = win_base + (ly * w_sp + lx) * c;
                        res[dst_off..dst_off + c].copy_from_slice(&xv[src_off..src_off + c]);
                    }
                }
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused window unpartition, reverse cyclic roll `(+shift_h, +shift_w)`, and crop to `(h, w)`:
/// `[B * (hp/h_sp) * (wp/w_sp), h_sp * w_sp, C]` -> `[B, H*W, C]`.
#[allow(clippy::too_many_arguments)]
pub fn window_unpartition_unshift(
    ctx: &StepCtx,
    x: &Tensor,
    batch: usize,
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    h_sp: usize,
    w_sp: usize,
    shift_h: usize,
    shift_w: usize,
) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::window_unpartition_unshift expects 3D [B*nW, win_n, C], got {:?}",
            x.shape()
        )));
    }
    let [b_nw, win_n, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
    if batch == 0 || h == 0 || w == 0 || hp < h || wp < w || h_sp == 0 || w_sp == 0
        || !hp.is_multiple_of(h_sp) || !wp.is_multiple_of(w_sp)
    {
        return Err(Error::Config(format!(
            "nn::window_unpartition_unshift invalid geometry: x=[{b_nw},{win_n},{c}], batch={batch}, hw=({h},{w}), padded=({hp},{wp}), win=({h_sp},{w_sp})"
        )));
    }
    let n_wy = hp / h_sp;
    let n_wx = wp / w_sp;
    let n_w = n_wy * n_wx;
    if b_nw != batch * n_w || win_n != h_sp * w_sp {
        return Err(Error::Config(format!(
            "nn::window_unpartition_unshift shape mismatch: got [{b_nw},{win_n},{c}], expected [{},{},{c}]",
            batch * n_w,
            h_sp * w_sp
        )));
    }
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc([batch, h * w, c], x_c.dtype())?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::window_unpartition_unshift requires strassen_conv_vae bundle".into(),
            )
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.window_unpartition_unshift(
            x_c.dtype(),
            x_va,
            out_va,
            batch,
            h,
            w,
            hp,
            wp,
            c,
            h_sp,
            w_sp,
            shift_h,
            shift_w,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; batch * h * w * c];
    let sh_mod = shift_h % hp;
    let sw_mod = shift_w % wp;
    for bi in 0..batch {
        for oy in 0..h {
            let gy = (oy + hp - sh_mod) % hp;
            let wy = gy / h_sp;
            let ly = gy % h_sp;
            for ox in 0..w {
                let gx = (ox + wp - sw_mod) % wp;
                let wx = gx / w_sp;
                let lx = gx % w_sp;
                let w_idx = wy * n_wx + wx;
                let tok = ly * w_sp + lx;
                let src_off = ((bi * n_w + w_idx) * win_n + tok) * c;
                let dst_off = ((bi * h + oy) * w + ox) * c;
                res[dst_off..dst_off + c].copy_from_slice(&xv[src_off..src_off + c]);
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

#[inline]
fn shift_region_1d_cpu(pos: usize, len: usize, sp: usize, sh: usize) -> usize {
    if pos < len - sp {
        0
    } else if pos < len - sh {
        1
    } else {
        2
    }
}

/// Fused windowed multi-head self-attention on packed QKV `[b_win, h_sp*w_sp, 3*C]` -> `[b_win, h_sp*w_sp, C]`
/// with on-the-fly relative position bias lookup (`rpb_table` `[(2*h_sp-1)*(2*w_sp-1), num_heads]` F32)
/// and cyclic shift attention mask (`-100.0` across shifted window boundaries when `shift_h > 0 || shift_w > 0`).
#[allow(clippy::too_many_arguments)]
pub fn window_attention(
    ctx: &StepCtx,
    qkv: &Tensor,
    rpb_table: Option<&Tensor>,
    num_heads: usize,
    h_sp: usize,
    w_sp: usize,
    hp: usize,
    wp: usize,
    shift_h: usize,
    shift_w: usize,
    scale: f32,
) -> Result<Tensor> {
    qkv.validate_live()?;
    if qkv.ndim() != 3 {
        return Err(Error::Config(format!(
            "nn::window_attention expects 3D [b_win, win_n, 3*C], got {:?}",
            qkv.shape()
        )));
    }
    let [b_win, win_n, c3] = [qkv.dim(0)?, qkv.dim(1)?, qkv.dim(2)?];
    if b_win == 0 || h_sp == 0 || w_sp == 0 || win_n != h_sp * w_sp || num_heads == 0
        || !c3.is_multiple_of(3)
    {
        return Err(Error::Config(format!(
            "nn::window_attention invalid shape [{b_win},{win_n},{c3}] for win=({h_sp},{w_sp}), heads={num_heads}"
        )));
    }
    let c = c3 / 3;
    if c == 0 || !c.is_multiple_of(num_heads) {
        return Err(Error::Config(format!(
            "nn::window_attention channels {c} must be a positive multiple of num_heads {num_heads}"
        )));
    }
    if hp == 0 || wp == 0 || !hp.is_multiple_of(h_sp) || !wp.is_multiple_of(w_sp) {
        return Err(Error::Config(format!(
            "nn::window_attention padded ({hp},{wp}) must be positive multiples of ({h_sp},{w_sp})"
        )));
    }
    let head_dim = c / num_heads;
    let rpb_rows = (2 * h_sp - 1) * (2 * w_sp - 1);
    if let Some(rpb) = rpb_table {
        rpb.validate_live()?;
        if rpb.dtype() != DType::F32 || rpb.numel() != rpb_rows * num_heads {
            return Err(Error::Config(format!(
                "nn::window_attention rpb_table expects [{rpb_rows}, {num_heads}] F32, got {:?} ({})",
                rpb.shape(),
                rpb.dtype()
            )));
        }
    }

    let qkv_c = contiguous(ctx, qkv)?;
    let rpb_c = match rpb_table {
        Some(r) => Some(contiguous(ctx, r)?),
        None => None,
    };
    let out = ctx.alloc([b_win, win_n, c], qkv_c.dtype())?;

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA nn::window_attention requires strassen_conv_vae bundle".into())
        })?;
        let qkv_va = cuda.resolve_va(&qkv_c)?;
        let rpb_va = match &rpb_c {
            Some(r) => Some(cuda.resolve_va(r)?),
            None => None,
        };
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.window_attn(
            qkv_c.dtype(),
            qkv_va,
            rpb_va,
            out_va,
            b_win,
            num_heads,
            head_dim,
            h_sp,
            w_sp,
            hp,
            wp,
            shift_h,
            shift_w,
            scale,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let qkv_vals = ctx.engine().read_tensor_f32_cpu(&qkv_c)?;
    let rpb_vals = match &rpb_c {
        Some(r) => Some(ctx.engine().read_tensor_f32_cpu(r)?),
        None => None,
    };
    let has_shift = shift_h > 0 || shift_w > 0;
    let n_wy = hp / h_sp;
    let n_wx = wp / w_sp;
    let n_w = n_wy * n_wx;
    let rpb_stride = 2 * w_sp - 1;
    let eff_scale = if scale > 0.0 {
        f64::from(scale)
    } else {
        1.0 / (head_dim as f64).sqrt()
    };

    let mut res = vec![0.0f32; b_win * win_n * c];
    let mut scores = vec![0.0f64; win_n];
    for bw in 0..b_win {
        let w_idx = bw % n_w;
        let wy = w_idx / n_wx;
        let wx = w_idx % n_wx;
        for head in 0..num_heads {
            let h_off = head * head_dim;
            for i in 0..win_n {
                let ih = i / w_sp;
                let iw = i % w_sp;
                let label_i = if has_shift {
                    shift_region_1d_cpu(wy * h_sp + ih, hp, h_sp, shift_h) * 3
                        + shift_region_1d_cpu(wx * w_sp + iw, wp, w_sp, shift_w)
                } else {
                    0
                };
                let q_base = ((bw * win_n + i) * 3) * c + h_off;
                let mut max_s = f64::NEG_INFINITY;
                for (j, score_slot) in scores.iter_mut().enumerate().take(win_n) {
                    let k_base = ((bw * win_n + j) * 3 + 1) * c + h_off;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(qkv_vals[q_base + d]) * f64::from(qkv_vals[k_base + d]);
                    }
                    let mut s = dot * eff_scale;
                    if let Some(ref rv) = rpb_vals {
                        let jh = j / w_sp;
                        let jw = j % w_sp;
                        let rh = ih + h_sp - 1 - jh;
                        let rw = iw + w_sp - 1 - jw;
                        s += f64::from(rv[(rh * rpb_stride + rw) * num_heads + head]);
                    }
                    if has_shift {
                        let jh = j / w_sp;
                        let jw = j % w_sp;
                        let label_j = shift_region_1d_cpu(wy * h_sp + jh, hp, h_sp, shift_h) * 3
                            + shift_region_1d_cpu(wx * w_sp + jw, wp, w_sp, shift_w);
                        if label_i != label_j {
                            s += -100.0;
                        }
                    }
                    *score_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let out_base = (bw * win_n + i) * c + h_off;
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (j, &prob) in scores.iter().enumerate() {
                        let v_base = ((bw * win_n + j) * 3 + 2) * c + h_off;
                        acc += (prob * inv_sum) * f64::from(qkv_vals[v_base + d]);
                    }
                    res[out_base + d] = acc as f32;
                }
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Strip-tiled modulated deformable 2D convolution (`DCNv2`, `groups == 1` on CUDA) on NCHW tensors.
///
/// On CUDA (`DType::Bf16` or `DType::F32` with `groups == 1`), executes `strassen_deform_im2col_*`
/// plus `cuBLASLt` GEMM and fused bias/transpose scatter in cached strip-tiled scratch. Returns
/// `Ok(None)` when `groups > 1` on CUDA so callers can handle grouped CPU fallback if needed.
#[allow(clippy::too_many_arguments)]
pub fn deform_conv2d_cuda_if_supported(
    ctx: &StepCtx,
    input: &Tensor,
    offset: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    mask: Option<&Tensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
) -> Result<Option<Tensor>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ctx, input, offset, weight, bias, mask, stride, padding, dilation, groups);
        Ok(None)
    }
    #[cfg(feature = "cuda")]
    {
        if !ctx.engine().is_cuda() || groups != 1 {
            return Ok(None);
        }
        input.validate_live()?;
        offset.validate_live()?;
        weight.validate_live()?;
        if input.ndim() != 4 || offset.ndim() != 4 || weight.ndim() != 4 {
            return Err(Error::Config(format!(
                "nn::deform_conv2d expects 4D input/offset/weight, got {:?}, {:?}, {:?}",
                input.shape(),
                offset.shape(),
                weight.shape()
            )));
        }
        let dtype = input.dtype();
        if dtype != DType::Bf16 && dtype != DType::F32 {
            return Ok(None);
        }
        if offset.dtype() != dtype || weight.dtype() != dtype {
            return Err(Error::Config(format!(
                "nn::deform_conv2d dtype mismatch: input={dtype}, offset={}, weight={}",
                offset.dtype(),
                weight.dtype()
            )));
        }
        let [b, c_in, h_in, w_in] = [input.dim(0)?, input.dim(1)?, input.dim(2)?, input.dim(3)?];
        let [off_b, off_c, off_h, off_w] =
            [offset.dim(0)?, offset.dim(1)?, offset.dim(2)?, offset.dim(3)?];
        let [c_out, w_cin, kh, kw] =
            [weight.dim(0)?, weight.dim(1)?, weight.dim(2)?, weight.dim(3)?];
        if b == 0 || c_in == 0 || h_in == 0 || w_in == 0 || c_out == 0 || kh == 0 || kw == 0
            || stride.0 == 0 || stride.1 == 0 || dilation.0 == 0 || dilation.1 == 0
            || w_cin != c_in
        {
            return Err(Error::Config(format!(
                "nn::deform_conv2d invalid dims: input=[{b},{c_in},{h_in},{w_in}], weight=[{c_out},{w_cin},{kh},{kw}]"
            )));
        }
        let eff_kh = dilation.0 * (kh - 1) + 1;
        let eff_kw = dilation.1 * (kw - 1) + 1;
        let pad_h2 = h_in + 2 * padding.0;
        let pad_w2 = w_in + 2 * padding.1;
        if pad_h2 < eff_kh || pad_w2 < eff_kw {
            return Err(Error::Config("nn::deform_conv2d kernel exceeds padded input".into()));
        }
        let h_out = (pad_h2 - eff_kh) / stride.0 + 1;
        let w_out = (pad_w2 - eff_kw) / stride.1 + 1;
        let two_k = 2 * kh * kw;
        if off_b != b || off_h != h_out || off_w != w_out || off_c == 0 || !off_c.is_multiple_of(two_k)
        {
            return Err(Error::Config(format!(
                "nn::deform_conv2d offset shape [{off_b},{off_c},{off_h},{off_w}] incompatible with out=({h_out},{w_out}), k=({kh},{kw})"
            )));
        }
        let offset_groups = off_c / two_k;
        if !c_in.is_multiple_of(offset_groups) {
            return Err(Error::Config(format!(
                "nn::deform_conv2d c_in ({c_in}) not divisible by offset_groups ({offset_groups})"
            )));
        }
        if let Some(bs) = bias
            && (bs.ndim() != 1 || bs.dim(0)? != c_out || bs.dtype() != dtype)
        {
            return Err(Error::Config(format!(
                "nn::deform_conv2d bias mismatch: got {:?} ({}), expected [{c_out}] ({dtype})",
                bs.shape(),
                bs.dtype()
            )));
        }
        if let Some(ms) = mask
            && (ms.ndim() != 4
                || ms.shape() != [b, offset_groups * kh * kw, h_out, w_out]
                || ms.dtype() != dtype)
        {
            return Err(Error::Config(format!(
                "nn::deform_conv2d mask mismatch: got {:?} ({}), expected [{b},{},{h_out},{w_out}] ({dtype})",
                ms.shape(),
                ms.dtype(),
                offset_groups * kh * kw
            )));
        }

        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA nn::deform_conv2d requires strassen_conv_vae bundle".into())
        })?;
        let in_c = contiguous(ctx, input)?;
        let off_c_t = contiguous(ctx, offset)?;
        let w_c = contiguous(ctx, weight)?;
        let b_c = match bias {
            Some(bt) => Some(contiguous(ctx, bt)?),
            None => None,
        };
        let m_c = match mask {
            Some(mt) => Some(contiguous(ctx, mt)?),
            None => None,
        };
        let out = ctx.alloc([b, c_out, h_out, w_out], dtype)?.with_layout(Layout::Nchw);

        // Resolve all VAs strictly after allocations.
        let in_va = cuda.resolve_va(&in_c)?;
        let off_va = cuda.resolve_va(&off_c_t)?;
        let w_va = cuda.resolve_va(&w_c)?;
        let b_va = match &b_c {
            Some(bt) => Some(cuda.resolve_va(bt)?),
            None => None,
        };
        let m_va = match &m_c {
            Some(mt) => Some(cuda.resolve_va(mt)?),
            None => None,
        };
        let out_va = cuda.resolve_va(&out)?;

        let (min_col, min_out) = match dtype {
            DType::Bf16 => crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                b, c_in, c_out, kh, kw, w_out,
            )?,
            DType::F32 => crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(
                b, c_in, c_out, kh, kw, w_out,
            )?,
            _ => unreachable!(),
        };
        cuda.with_conv2d_scratch(min_col, min_out, ctx.is_capturing(), |im2col, conv_out| {
            conv_ops.deform_conv2d(
                cuda.cublas(),
                dtype,
                in_va,
                off_va,
                w_va,
                b_va,
                m_va,
                out_va,
                b,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                padding.0,
                padding.1,
                stride.0,
                stride.1,
                dilation.0,
                dilation.1,
                offset_groups,
                h_out,
                w_out,
                im2col,
                conv_out,
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )
        })?;
        Ok(Some(out))
    }
}

/// Fused 3D windowed / local grouped-query attention over stacked key planes (`comfy-kitchen`
/// `ops/na3d.cu` via `strassen_window_attention_na3d`), returning `Ok(None)` on CPU/Metal, when
/// the loaded sidecar lacks `strassen_window_attention_na3d`, or when dtype/head_dim/window
/// parameters fall outside the kernel's native support.
///
/// Layout:
/// - `q`: `[B, Tq * H * W, NH, D]` (viewed as contiguous `[B, Tq, H, W, NH, D]`)
/// - `k`, `v`: `[B, Tk * H * W, KVH, D]` (viewed as contiguous `[B, Tk, H, W, KVH, D]`)
/// - `windows`: either 1 `[kh, kw]` pair shared across all planes or `tk` per-plane pairs (`<= 8`)
/// - `clamp`: `true` = shifted-inward window (WanVSR), `false` = half-open truncated window (FlashVSR)
/// - `scale`: defaults to `1 / sqrt(D)` when `None`
#[allow(clippy::too_many_arguments)]
pub fn window_attention_na3d_cuda_if_supported(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    height: usize,
    width: usize,
    tq: usize,
    tk: usize,
    windows: &[[usize; 2]],
    temporal_window: usize,
    clamp: bool,
    scale: Option<f32>,
) -> Result<Option<Tensor>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            ctx,
            q,
            k,
            v,
            height,
            width,
            tq,
            tk,
            windows,
            temporal_window,
            clamp,
            scale,
        );
        Ok(None)
    }
    #[cfg(feature = "cuda")]
    {
        if !ctx.engine().is_cuda() {
            return Ok(None);
        }
        q.validate_live()?;
        k.validate_live()?;
        v.validate_live()?;
        if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
            return Ok(None);
        }
        let dtype = q.dtype();
        let dtype_code = match dtype {
            DType::Fp16 => 1i32,
            DType::Bf16 => 2i32,
            _ => return Ok(None),
        };
        if k.dtype() != dtype || v.dtype() != dtype {
            return Ok(None);
        }
        let (batch, s_q, num_heads, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (bk, s_k, kv_heads, dk) = (k.dim(0)?, k.dim(1)?, k.dim(2)?, k.dim(3)?);
        let (bv, s_v, vh, dv) = (v.dim(0)?, v.dim(1)?, v.dim(2)?, v.dim(3)?);
        if bk != batch
            || bv != batch
            || s_v != s_k
            || vh != kv_heads
            || dk != head_dim
            || dv != head_dim
            || batch == 0
            || tq == 0
            || tk < tq
            || height == 0
            || width == 0
            || num_heads == 0
            || kv_heads == 0
            || !num_heads.is_multiple_of(kv_heads)
            || temporal_window == 0
            || !matches!(head_dim, 16 | 32 | 48 | 64 | 128)
            || windows.is_empty()
            || windows.len() > 8
            || (windows.len() != 1 && windows.len() != tk)
        {
            return Ok(None);
        }
        let Some(hw) = height.checked_mul(width) else {
            return Ok(None);
        };
        if tq.checked_mul(hw) != Some(s_q) || tk.checked_mul(hw) != Some(s_k) {
            return Ok(None);
        }
        let (
            Ok(batch_i32),
            Ok(tq_i32),
            Ok(tk_i32),
            Ok(h_i32),
            Ok(w_i32),
            Ok(nh_i32),
            Ok(kvh_i32),
            Ok(hd_i32),
            Ok(tw_i32),
        ) = (
            i32::try_from(batch),
            i32::try_from(tq),
            i32::try_from(tk),
            i32::try_from(height),
            i32::try_from(width),
            i32::try_from(num_heads),
            i32::try_from(kv_heads),
            i32::try_from(head_dim),
            i32::try_from(temporal_window),
        )
        else {
            return Ok(None);
        };

        let mut kh = [0i32; 8];
        let mut kw = [0i32; 8];
        for (i, &[wh, ww]) in windows.iter().enumerate() {
            if wh == 0 || ww == 0 {
                return Ok(None);
            }
            let (Ok(wh_i32), Ok(ww_i32)) = (i32::try_from(wh), i32::try_from(ww)) else {
                return Ok(None);
            };
            kh[i] = wh_i32;
            kw[i] = ww_i32;
        }

        let cuda = ctx.engine().cuda_inner()?;
        if !cuda.ops().has_window_attention_na3d() {
            return Ok(None);
        }
        let eff_scale = scale.unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
        let n_win = windows.len();
        let out = ctx.scoped_out([batch, s_q, num_heads, head_dim], dtype, |s, out| {
            let q_c = contiguous(s, q)?;
            let k_c = contiguous(s, k)?;
            let v_c = contiguous(s, v)?;
            // Resolve all device VAs strictly after all scratch allocations.
            let q_va = cuda.resolve_va(&q_c)?;
            let k_va = cuda.resolve_va(&k_c)?;
            let v_va = cuda.resolve_va(&v_c)?;
            let out_va = cuda.resolve_va(out)?;
            s.engine().bind_current_thread_context()?;
            cuda.ops().window_attention_na3d(
                q_va,
                k_va,
                v_va,
                out_va,
                batch_i32,
                tq_i32,
                tk_i32,
                h_i32,
                w_i32,
                nh_i32,
                kvh_i32,
                hd_i32,
                &kh[..n_win],
                &kw[..n_win],
                tw_i32,
                clamp,
                eff_scale,
                dtype_code,
                cuda.compute_stream(),
            )
        })?;
        Ok(Some(out.with_layout(Layout::Bshd)))
    }
}

/// Strict-FP32 row-wise L2 normalization along the last dimension (`x / max(||x||_2, eps)`).
pub fn l2_normalize_rows_f32(ctx: &StepCtx, x: &Tensor, eps: f32) -> Result<Tensor> {
    x.validate_live()?;
    if x.ndim() == 0 {
        return Err(Error::Config(
            "nn::l2_normalize_rows_f32 requires rank >= 1".into(),
        ));
    }
    if x.dtype() != DType::F32 {
        return Err(Error::Config(format!(
            "nn::l2_normalize_rows_f32 requires F32 tensor, got {}",
            x.dtype()
        )));
    }
    let cols = x.dim(-1)?;
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc(x_c.dim_vec(), DType::F32)?;
    if out.numel() == 0 || cols == 0 {
        return Ok(out);
    }
    let rows = out.numel() / cols;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { crate::metal_ggml::l2_normalize_rows_f32(ctx, &x_c, &out, rows, cols, eps)?; return Ok(out); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::l2_normalize_rows_f32 requires strassen_conv_vae bundle".into(),
            )
        })?;
        let x_va = cuda.resolve_va(&x_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.l2_normalize_rows_f32(x_va, out_va, rows, cols, eps, cuda.compute_stream())?;
        return Ok(out);
    }

    let xv = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let mut res = vec![0.0f32; xv.len()];
    let eps64 = f64::from(eps);
    for r in 0..rows {
        let src = &xv[r * cols..(r + 1) * cols];
        let dst = &mut res[r * cols..(r + 1) * cols];
        let norm = src
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(eps64);
        let inv = 1.0 / norm;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = (f64::from(s) * inv) as f32;
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// In-place strict-FP32 per-head temperature scaling + row-wise softmax over
/// `[batch, num_heads, rows_per_head, cols]` (`scales` optional `[num_heads]` F32).
pub fn scale_softmax_rows_in_place_f32(
    ctx: &StepCtx,
    x: &mut Tensor,
    scales: Option<&Tensor>,
) -> Result<()> {
    x.validate_live()?;
    if x.ndim() != 4 || x.dtype() != DType::F32 || !x.is_contiguous() {
        return Err(Error::Config(format!(
            "nn::scale_softmax_rows_in_place_f32 expects contiguous 4D F32 tensor, got {:?} ({})",
            x.shape(),
            x.dtype()
        )));
    }
    let [batch, num_heads, rows_per_head, cols] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if let Some(s) = scales {
        s.validate_live()?;
        if s.dtype() != DType::F32 || s.numel() != num_heads {
            return Err(Error::Config(format!(
                "nn::scale_softmax_rows_in_place_f32 scales expects {num_heads} F32 elements, got {:?} ({})",
                s.shape(),
                s.dtype()
            )));
        }
    }
    if x.numel() == 0 {
        return Ok(());
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel(
                "CUDA nn::scale_softmax_rows_in_place_f32 requires strassen_conv_vae bundle".into(),
            )
        })?;
        let s_c = match scales {
            Some(s) => Some(contiguous(ctx, s)?),
            None => None,
        };
        let x_va = cuda.resolve_va(x)?;
        let s_va = match &s_c {
            Some(s) => Some(cuda.resolve_va(s)?),
            None => None,
        };
        conv_ops.scale_softmax_rows_f32(
            x_va,
            s_va,
            batch,
            num_heads,
            rows_per_head,
            cols,
            cuda.compute_stream(),
        )?;
        return Ok(());
    }

    let mut vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let s_vals = match scales {
        Some(s) => Some(ctx.engine().read_tensor_f32_cpu(&contiguous(ctx, s)?)?),
        None => None,
    };
    let total_rows = batch * num_heads * rows_per_head;
    for r in 0..total_rows {
        let head = (r / rows_per_head) % num_heads;
        let sc = s_vals.as_ref().map_or(1.0f64, |sv| f64::from(sv[head]));
        let row = &mut vals[r * cols..(r + 1) * cols];
        let mut max_v = f64::NEG_INFINITY;
        let mut buf = vec![0.0f64; cols];
        for (i, &v) in row.iter().enumerate() {
            let scaled = f64::from(v) * sc;
            buf[i] = scaled;
            if scaled > max_v {
                max_v = scaled;
            }
        }
        let mut sum_e = 0.0f64;
        for b in &mut buf {
            *b = (*b - max_v).exp();
            sum_e += *b;
        }
        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        for (dst, &b) in row.iter_mut().zip(buf.iter()) {
            *dst = (b * inv) as f32;
        }
    }
    ctx.engine().write_tensor_f32_cpu(x, &vals)
}

/// Batched strict-FP32 matrix multiply `out[..., m, n] = a[..., m, k] @ b[..., n, k]^T`.
pub fn bmm_nt_f32(ctx: &StepCtx, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    a.validate_live()?;
    b.validate_live()?;
    if a.dtype() != DType::F32 || b.dtype() != DType::F32 {
        return Err(Error::Config(format!(
            "nn::bmm_nt_f32 requires F32 tensors, got a={}, b={}",
            a.dtype(),
            b.dtype()
        )));
    }
    if a.ndim() < 2 || a.ndim() != b.ndim() {
        return Err(Error::Config(format!(
            "nn::bmm_nt_f32 expects matching rank >= 2, got a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let rank = a.ndim();
    if a.shape()[..rank - 2] != b.shape()[..rank - 2] {
        return Err(Error::Config(format!(
            "nn::bmm_nt_f32 batch dims mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let m = a.dim(-2)?;
    let k = a.dim(-1)?;
    let n = b.dim(-2)?;
    let bk = b.dim(-1)?;
    if k != bk {
        return Err(Error::Config(format!(
            "nn::bmm_nt_f32 inner dim mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let mut out_dims = a.shape().to_vec();
    out_dims[rank - 1] = n;
    let batches: usize = a.shape()[..rank - 2].iter().product();
    let a_c = contiguous(ctx, a)?;
    let b_c = contiguous(ctx, b)?;
    let out = ctx.alloc(out_dims, DType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    let _verify = ctx.enter_verified_op("bmm_nt_f32", &[&out]);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { crate::metal_ggml::bmm_nt_f32(ctx, &a_c, &b_c, &out, batches, m, n, k)?; return Ok(out); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let a_base = cuda.resolve_va(&a_c)?;
        let b_base = cuda.resolve_va(&b_c)?;
        let out_base = cuda.resolve_va(&out)?;
        let a_stride_bytes = (m * k * 4) as u64;
        let b_stride_bytes = (n * k * 4) as u64;
        let out_stride_bytes = (m * n * 4) as u64;
        for bi in 0..batches {
            let bi64 = bi as u64;
            cuda.cublas().linear_f32(
                a_base + bi64 * a_stride_bytes,
                b_base + bi64 * b_stride_bytes,
                out_base + bi64 * out_stride_bytes,
                m,
                n,
                k,
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
        }
        return Ok(out);
    }

    if ctx.record_dry_run_op("bmm_nt_f32", &[&a_c, &b_c], &[&out], None) { return Ok(out); }
    let av = ctx.engine().read_tensor_f32_cpu(&a_c)?;
    let bv = ctx.engine().read_tensor_f32_cpu(&b_c)?;
    let mut res = vec![0.0f32; batches * m * n];
    for bi in 0..batches {
        let a_b = &av[bi * m * k..(bi + 1) * m * k];
        let b_b = &bv[bi * n * k..(bi + 1) * n * k];
        let o_b = &mut res[bi * m * n..(bi + 1) * m * n];
        for r in 0..m {
            let a_row = &a_b[r * k..(r + 1) * k];
            for col in 0..n {
                let b_row = &b_b[col * k..(col + 1) * k];
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += f64::from(a_row[i]) * f64::from(b_row[i]);
                }
                o_b[r * n + col] = acc as f32;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused DAT2 AIM dual-gate merge (strict FP32):
/// - `swapped == false` (DSTB): `attened_blc * sigmoid(c_map) + conv_nchw * sigmoid(s_map)`
/// - `swapped == true`  (DCTB): `attened_blc * sigmoid(s_map) + conv_nchw * sigmoid(c_map)`
pub fn aim_gate_fuse_f32(
    ctx: &StepCtx,
    attened_blc: &Tensor,
    conv_nchw: &Tensor,
    c_map: &Tensor,
    s_map: &Tensor,
    swapped: bool,
) -> Result<Tensor> {
    attened_blc.validate_live()?;
    conv_nchw.validate_live()?;
    c_map.validate_live()?;
    s_map.validate_live()?;
    if attened_blc.ndim() != 3 || conv_nchw.ndim() != 4 || c_map.ndim() != 4 || s_map.ndim() != 4 {
        return Err(Error::Config(format!(
            "nn::aim_gate_fuse_f32 rank mismatch: att={:?}, conv={:?}, c_map={:?}, s_map={:?}",
            attened_blc.shape(),
            conv_nchw.shape(),
            c_map.shape(),
            s_map.shape()
        )));
    }
    let [b, l, c] = [attened_blc.dim(0)?, attened_blc.dim(1)?, attened_blc.dim(2)?];
    let [cb, cc, ch, cw] = [
        conv_nchw.dim(0)?,
        conv_nchw.dim(1)?,
        conv_nchw.dim(2)?,
        conv_nchw.dim(3)?,
    ];
    if cb != b || cc != c || ch * cw != l
        || c_map.shape() != [b, c, 1, 1]
        || s_map.shape() != [b, 1, ch, cw]
    {
        return Err(Error::Config(format!(
            "nn::aim_gate_fuse_f32 shape mismatch: att=[{b},{l},{c}], conv=[{cb},{cc},{ch},{cw}], c_map={:?}, s_map={:?}",
            c_map.shape(),
            s_map.shape()
        )));
    }
    if attened_blc.dtype() != DType::F32
        || conv_nchw.dtype() != DType::F32
        || c_map.dtype() != DType::F32
        || s_map.dtype() != DType::F32
    {
        return Err(Error::Config("nn::aim_gate_fuse_f32 requires F32 tensors".into()));
    }

    let att_c = contiguous(ctx, attened_blc)?;
    let conv_c = contiguous(ctx, conv_nchw)?;
    let cmap_c = contiguous(ctx, c_map)?;
    let smap_c = contiguous(ctx, s_map)?;
    let out = ctx.alloc([b, l, c], DType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
            Error::Kernel("CUDA nn::aim_gate_fuse_f32 requires strassen_conv_vae bundle".into())
        })?;
        let att_va = cuda.resolve_va(&att_c)?;
        let conv_va = cuda.resolve_va(&conv_c)?;
        let cmap_va = cuda.resolve_va(&cmap_c)?;
        let smap_va = cuda.resolve_va(&smap_c)?;
        let out_va = cuda.resolve_va(&out)?;
        conv_ops.aim_gate_fuse_f32(
            att_va,
            conv_va,
            cmap_va,
            smap_va,
            out_va,
            b,
            c,
            l,
            swapped,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let av = ctx.engine().read_tensor_f32_cpu(&att_c)?;
    let cv = ctx.engine().read_tensor_f32_cpu(&conv_c)?;
    let cmv = ctx.engine().read_tensor_f32_cpu(&cmap_c)?;
    let smv = ctx.engine().read_tensor_f32_cpu(&smap_c)?;
    let mut res = vec![0.0f32; b * l * c];
    for bi in 0..b {
        for pos in 0..l {
            let s_gate = sigmoid_f64_exact(f64::from(smv[bi * l + pos])) as f32;
            let row_off = (bi * l + pos) * c;
            for ci in 0..c {
                let c_gate = sigmoid_f64_exact(f64::from(cmv[bi * c + ci])) as f32;
                let a_val = av[row_off + ci];
                let c_val = cv[(bi * c + ci) * l + pos];
                res[row_off + ci] = if !swapped {
                    a_val * c_gate + c_val * s_gate
                } else {
                    a_val * s_gate + c_val * c_gate
                };
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

#[inline]
fn scalar_dtype_tag(dt: DType, name: &str) -> Result<i32> {
    match dt {
        DType::F32 => Ok(0),
        DType::Fp16 => Ok(1),
        DType::Bf16 => Ok(2),
        other => Err(Error::Unsupported(format!(
            "{name} expects F32, FP16, or BF16 (got {other})"
        ))),
    }
}

/// Graph-capturable Gated DeltaNet (GDN) log-decay & optional beta sigmoid
/// (`strassen_gdn_decay_gate`, `cr-401` M2C):
/// - `g_out[r, h] = -exp(clamp(a_log[h], -20, 20)) * softplus(a[r, h] + dt_bias[h])`
/// - if `b_opt` & `beta_out_opt` are `Some`, also writes `beta_out[r, h] = sigmoid(b[r, h])`.
///
/// Supports `a_log` and `dt_bias` in `F32`, `Fp16`, or `Bf16` directly on GPU with zero host
/// round-trips and zero graph breaks.
pub fn gdn_decay_gate(
    ctx: &StepCtx,
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    b_opt: Option<&Tensor>,
    g_out: &mut Tensor,
    beta_out_opt: Option<&mut Tensor>,
) -> Result<()> {
    a.validate_live()?;
    a_log.validate_live()?;
    dt_bias.validate_live()?;
    g_out.validate_live()?;
    if a.dtype() != DType::F32 || g_out.dtype() != DType::F32 {
        return Err(Error::Config(
            "nn::gdn_decay_gate requires F32 `a` and `g_out`".into(),
        ));
    }
    if b_opt.is_some() != beta_out_opt.is_some() {
        return Err(Error::Config(
            "nn::gdn_decay_gate requires `b_opt` and `beta_out_opt` to be both Some or both None"
                .into(),
        ));
    }
    let a_log_tag = scalar_dtype_tag(a_log.dtype(), "nn::gdn_decay_gate a_log")?;
    let dt_bias_tag = scalar_dtype_tag(dt_bias.dtype(), "nn::gdn_decay_gate dt_bias")?;
    let num_v_heads = a_log.numel();
    if num_v_heads == 0 || dt_bias.numel() != num_v_heads {
        return Err(Error::Config(format!(
            "nn::gdn_decay_gate head count mismatch: a_log={}, dt_bias={}",
            num_v_heads,
            dt_bias.numel()
        )));
    }
    let total = a.numel();
    if !total.is_multiple_of(num_v_heads) || g_out.numel() != total {
        return Err(Error::Config(format!(
            "nn::gdn_decay_gate shape mismatch: a.numel={total}, g_out.numel={}, num_v_heads={num_v_heads}",
            g_out.numel()
        )));
    }
    if !g_out.is_contiguous() {
        return Err(Error::Config(
            "nn::gdn_decay_gate requires contiguous `g_out`".into(),
        ));
    }
    if let (Some(b), Some(beta_out)) = (b_opt, beta_out_opt.as_ref()) {
        b.validate_live()?;
        beta_out.validate_live()?;
        if b.dtype() != DType::F32
            || beta_out.dtype() != DType::F32
            || b.numel() != total
            || beta_out.numel() != total
            || !beta_out.is_contiguous()
        {
            return Err(Error::Config(
                "nn::gdn_decay_gate requires contiguous F32 `b` and `beta_out` matching `a.numel()`"
                    .into(),
            ));
        }
    }
    if total == 0 {
        return Ok(());
    }
    let rows = total / num_v_heads;
    let a_c = contiguous(ctx, a)?;
    let a_log_c = contiguous(ctx, a_log)?;
    let dt_bias_c = contiguous(ctx, dt_bias)?;
    let b_c = match b_opt {
        Some(b) => Some(contiguous(ctx, b)?),
        None => None,
    };

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::gdn_decay_gate(ctx, &a_c, &a_log_c, &dt_bias_c, b_c.as_ref(), g_out, beta_out_opt, rows, num_v_heads); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let b_va = match b_c.as_ref() {
            Some(b) => Some(cuda.resolve_va(b)?),
            None => None,
        };
        let beta_va = match beta_out_opt.as_ref() {
            Some(bo) => Some(cuda.resolve_va(bo)?),
            None => None,
        };
        return cuda.ops().gdn_decay_gate(
            cuda.resolve_va(&a_c)?,
            cuda.resolve_va(&a_log_c)?,
            cuda.resolve_va(&dt_bias_c)?,
            b_va,
            cuda.resolve_va(g_out)?,
            beta_va,
            rows as i64,
            i32::try_from(num_v_heads)
                .map_err(|_| Error::Config("num_v_heads overflows i32".into()))?,
            a_log_tag,
            dt_bias_tag,
            cuda.compute_stream(),
        );
    }

    let _ = (a_log_tag, dt_bias_tag);
    let a_vals = ctx.engine().read_tensor_f32_cpu(&a_c)?;
    let a_log_vals = ctx.engine().read_tensor_f32_cpu(&a_log_c)?;
    let dt_bias_vals = ctx.engine().read_tensor_f32_cpu(&dt_bias_c)?;
    let mut g_vals = vec![0.0_f32; total];
    for r in 0..rows {
        for h in 0..num_v_heads {
            let decay_rate = a_log_vals[h].clamp(-20.0, 20.0).exp();
            g_vals[r * num_v_heads + h] =
                -decay_rate * softplus_f32_exact(a_vals[r * num_v_heads + h] + dt_bias_vals[h]);
        }
    }
    ctx.engine().write_tensor_f32_cpu(g_out, &g_vals)?;
    if let (Some(b), Some(beta_out)) = (b_c.as_ref(), beta_out_opt) {
        let b_vals = ctx.engine().read_tensor_f32_cpu(b)?;
        let beta_vals: Vec<f32> = b_vals
            .into_iter()
            .map(|v| sigmoid_f64_exact(f64::from(v)) as f32)
            .collect();
        ctx.engine().write_tensor_f32_cpu(beta_out, &beta_vals)?;
    }
    Ok(())
}

/// Graph-capturable weighted MoE combine (`strassen_moe_weighted_sum_f32`, `cr-401` M2C):
/// `dst[t, c] (+)= sum_{k=0..top_k} expert_out[t, k, c] * weights[t, k]`.
pub fn moe_weighted_sum_f32(
    ctx: &StepCtx,
    expert_out: &Tensor,
    weights: &Tensor,
    dst: &mut Tensor,
    accumulate: bool,
) -> Result<()> {
    expert_out.validate_live()?;
    weights.validate_live()?;
    dst.validate_live()?;
    if expert_out.dtype() != DType::F32
        || weights.dtype() != DType::F32
        || dst.dtype() != DType::F32
    {
        return Err(Error::Config(
            "nn::moe_weighted_sum_f32 requires F32 tensors".into(),
        ));
    }
    if expert_out.ndim() != 3 || weights.ndim() != 2 || dst.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::moe_weighted_sum_f32 expects [m, top_k, hidden], [m, top_k], [m, hidden]; got {:?}, {:?}, {:?}",
            expert_out.shape(),
            weights.shape(),
            dst.shape()
        )));
    }
    let m = expert_out.dim(0)?;
    let top_k = expert_out.dim(1)?;
    let hidden = expert_out.dim(2)?;
    if weights.dim(0)? != m
        || weights.dim(1)? != top_k
        || dst.dim(0)? != m
        || dst.dim(1)? != hidden
        || !dst.is_contiguous()
    {
        return Err(Error::Config(format!(
            "nn::moe_weighted_sum_f32 shape mismatch: expert_out={:?}, weights={:?}, dst={:?}",
            expert_out.shape(),
            weights.shape(),
            dst.shape()
        )));
    }
    if m == 0 || top_k == 0 || hidden == 0 {
        return Ok(());
    }
    let exp_c = contiguous(ctx, expert_out)?;
    let w_c = contiguous(ctx, weights)?;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::moe_weighted_sum_f32(ctx, &exp_c, &w_c, dst, m, top_k, hidden, accumulate); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().moe_weighted_sum_f32(
            cuda.resolve_va(&exp_c)?,
            cuda.resolve_va(&w_c)?,
            cuda.resolve_va(dst)?,
            i32::try_from(m).map_err(|_| Error::Config("m overflows i32".into()))?,
            i32::try_from(top_k).map_err(|_| Error::Config("top_k overflows i32".into()))?,
            i32::try_from(hidden).map_err(|_| Error::Config("hidden overflows i32".into()))?,
            accumulate,
            cuda.compute_stream(),
        );
    }

    let exp_vals = ctx.engine().read_tensor_f32_cpu(&exp_c)?;
    let w_vals = ctx.engine().read_tensor_f32_cpu(&w_c)?;
    let mut out_vals = if accumulate {
        ctx.engine().read_tensor_f32_cpu(dst)?
    } else {
        vec![0.0_f32; m * hidden]
    };
    for t in 0..m {
        for k in 0..top_k {
            let wk = w_vals[t * top_k + k];
            let src_base = (t * top_k + k) * hidden;
            let dst_base = t * hidden;
            for c in 0..hidden {
                out_vals[dst_base + c] += exp_vals[src_base + c] * wk;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(dst, &out_vals)
}

/// Graph-capturable Qwen4Exp PLE multi-head table gather + dilated causal Conv1d
/// (`strassen_ple_gather_conv_f32`, `cr-401` M2C).
///
/// - `table`: `[table_rows, d_ple]` (`F32`, `Fp16`, or `Bf16`)
/// - `hash_rows`: `[m, num_heads]` (`I32`)
/// - `conv_w`: `[d_ple, kernel_size]` (`F32`, `Fp16`, or `Bf16`)
/// - `hist_in`: optional `[d_ple, hist_w]` (`F32`, required when `hist_w > 0`)
/// - `conved_out`: `[m, d_ple]` (`F32`)
/// - `hist_out`: optional non-aliasing `[d_ple, hist_w]` (`F32`) receiving shifted history
#[allow(clippy::too_many_arguments)]
pub fn ple_gather_conv_f32(
    ctx: &StepCtx,
    table: &Tensor,
    hash_rows: &Tensor,
    conv_w: &Tensor,
    hist_in: Option<&Tensor>,
    conved_out: &mut Tensor,
    hist_out: Option<&mut Tensor>,
    kernel_size: usize,
    dilation: usize,
) -> Result<()> {
    table.validate_live()?;
    hash_rows.validate_live()?;
    conv_w.validate_live()?;
    conved_out.validate_live()?;
    let table_tag = scalar_dtype_tag(table.dtype(), "nn::ple_gather_conv_f32 table")?;
    let conv_w_tag = scalar_dtype_tag(conv_w.dtype(), "nn::ple_gather_conv_f32 conv_w")?;
    if hash_rows.dtype() != DType::I32 || conved_out.dtype() != DType::F32 {
        return Err(Error::Config(
            "nn::ple_gather_conv_f32 expects I32 hash_rows and F32 conved_out".into(),
        ));
    }
    if table.ndim() != 2 || hash_rows.ndim() != 2 || conved_out.ndim() != 2 {
        return Err(Error::Config(format!(
            "nn::ple_gather_conv_f32 expects 2D table/hash_rows/conved_out, got {:?}/{:?}/{:?}",
            table.shape(),
            hash_rows.shape(),
            conved_out.shape()
        )));
    }
    let table_rows = table.dim(0)?;
    let d_ple = table.dim(1)?;
    let m = hash_rows.dim(0)?;
    let num_heads = hash_rows.dim(1)?;
    if table_rows == 0
        || num_heads == 0
        || kernel_size == 0
        || dilation == 0
        || conv_w.numel() != d_ple * kernel_size
        || conved_out.dim(0)? != m
        || conved_out.dim(1)? != d_ple
        || !conved_out.is_contiguous()
    {
        return Err(Error::Config(format!(
            "nn::ple_gather_conv_f32 invalid geometry: table={:?}, hash_rows={:?}, conv_w={:?}, conved_out={:?}, k={kernel_size}, dil={dilation}",
            table.shape(),
            hash_rows.shape(),
            conv_w.shape(),
            conved_out.shape()
        )));
    }
    let hist_w = match hist_in {
        Some(h) => {
            h.validate_live()?;
            if h.dtype() != DType::F32 || h.ndim() != 2 || h.dim(0)? != d_ple {
                return Err(Error::Config(format!(
                    "nn::ple_gather_conv_f32 hist_in must be F32 [{d_ple}, hist_w], got {:?} ({})",
                    h.shape(),
                    h.dtype()
                )));
            }
            h.dim(1)?
        }
        None => 0,
    };
    if let Some(ref ho) = hist_out {
        ho.validate_live()?;
        if ho.dtype() != DType::F32
            || ho.ndim() != 2
            || ho.dim(0)? != d_ple
            || ho.dim(1)? != hist_w
            || !ho.is_contiguous()
        {
            return Err(Error::Config(format!(
                "nn::ple_gather_conv_f32 hist_out must be contiguous F32 [{d_ple}, {hist_w}], got {:?} ({})",
                ho.shape(),
                ho.dtype()
            )));
        }
    }
    if m == 0 || d_ple == 0 {
        return Ok(());
    }
    let table_c = contiguous(ctx, table)?;
    let hash_c = contiguous(ctx, hash_rows)?;
    let conv_w_c = contiguous(ctx, conv_w)?;
    let hist_in_c = match hist_in {
        Some(h) if hist_w > 0 => Some(contiguous(ctx, h)?),
        _ => None,
    };

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::ple_gather_conv_f32(ctx, &table_c, &hash_c, &conv_w_c, hist_in_c.as_ref(), conved_out, hist_out, table_rows, m, num_heads, d_ple, kernel_size, dilation, hist_w); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let hist_in_va = match hist_in_c.as_ref() {
            Some(h) => Some(cuda.resolve_va(h)?),
            None => None,
        };
        let hist_out_va = match hist_out.as_ref() {
            Some(ho) if hist_w > 0 => Some(cuda.resolve_va(ho)?),
            _ => None,
        };
        return cuda.ops().ple_gather_conv_f32(
            cuda.resolve_va(&table_c)?,
            cuda.resolve_va(&hash_c)?,
            cuda.resolve_va(&conv_w_c)?,
            hist_in_va,
            cuda.resolve_va(conved_out)?,
            hist_out_va,
            i32::try_from(table_rows).map_err(|_| Error::Config("table_rows overflows i32".into()))?,
            table_tag,
            conv_w_tag,
            i32::try_from(m).map_err(|_| Error::Config("m overflows i32".into()))?,
            i32::try_from(num_heads).map_err(|_| Error::Config("num_heads overflows i32".into()))?,
            i32::try_from(d_ple).map_err(|_| Error::Config("d_ple overflows i32".into()))?,
            i32::try_from(kernel_size).map_err(|_| Error::Config("kernel_size overflows i32".into()))?,
            i32::try_from(dilation).map_err(|_| Error::Config("dilation overflows i32".into()))?,
            i32::try_from(hist_w).map_err(|_| Error::Config("hist_w overflows i32".into()))?,
            cuda.compute_stream(),
        );
    }

    let _ = (table_tag, conv_w_tag);
    let table_vals = ctx.engine().read_tensor_f32_cpu(&table_c)?;
    let hash_bytes = ctx.engine().download_tensor_bytes(&hash_c)?;
    let conv_w_vals = ctx.engine().read_tensor_f32_cpu(&conv_w_c)?;
    let hist_in_vals = match hist_in_c.as_ref() {
        Some(h) => ctx.engine().read_tensor_f32_cpu(h)?,
        None => Vec::new(),
    };
    let inv_heads = 1.0_f32 / (num_heads as f32);
    let gather_col = |t: usize, c: usize| -> f32 {
        let mut acc = 0.0_f32;
        let row_base = t * num_heads;
        for h in 0..num_heads {
            let off = (row_base + h) * 4;
            let row = i32::from_le_bytes([
                hash_bytes[off],
                hash_bytes[off + 1],
                hash_bytes[off + 2],
                hash_bytes[off + 3],
            ]);
            if row >= 0 && (row as usize) < table_rows {
                acc += table_vals[(row as usize) * d_ple + c] * inv_heads;
            }
        }
        acc
    };

    let mut out_vals = vec![0.0_f32; m * d_ple];
    for t in 0..m {
        for c in 0..d_ple {
            let mut acc = 0.0_f32;
            for tap in 0..kernel_size {
                let lag = (kernel_size - 1 - tap) * dilation;
                let sample = if lag <= t {
                    gather_col(t - lag, c)
                } else if hist_w > 0 && (lag - t) <= hist_w {
                    hist_in_vals[c * hist_w + (hist_w - (lag - t))]
                } else {
                    0.0_f32
                };
                acc += sample * conv_w_vals[c * kernel_size + tap];
            }
            out_vals[t * d_ple + c] = acc;
        }
    }
    ctx.engine().write_tensor_f32_cpu(conved_out, &out_vals)?;

    if let Some(ho) = hist_out
        && hist_w > 0
    {
        let mut next_hist = vec![0.0_f32; d_ple * hist_w];
        for c in 0..d_ple {
            for j in 0..hist_w {
                let offset_from_end = hist_w - 1 - j;
                next_hist[c * hist_w + j] = if offset_from_end < m {
                    gather_col(m - 1 - offset_from_end, c)
                } else {
                    hist_in_vals[c * hist_w + (j + m)]
                };
            }
        }
        ctx.engine().write_tensor_f32_cpu(ho, &next_hist)?;
    }
    Ok(())
}

/// Graph-capturable device-side greedy argmax (`strassen_argmax_f32`, `cr-401` M2D):
/// scans contiguous FP32 `logits` (`vocab_size = logits.numel()`) and writes the winning
/// lowest-index `i32` token ID into `dst_token_id` (a contiguous `I32` tensor of length `>= 1`).
///
/// Deterministic tie-breaking: strictly greater wins (`v > best_val`), exact ties pick the
/// lowest index (`v == best_val && idx < best_idx`), NaNs are ignored (falling back to `0` if
/// all entries are NaN).
pub fn argmax_f32_into(
    ctx: &StepCtx,
    logits: &Tensor,
    dst_token_id: &mut Tensor,
) -> Result<()> {
    logits.validate_live()?;
    dst_token_id.validate_live()?;
    if logits.dtype() != DType::F32 {
        return Err(Error::Config(format!(
            "nn::argmax_f32_into expects F32 logits, got {}",
            logits.dtype()
        )));
    }
    if dst_token_id.dtype() != DType::I32 || !dst_token_id.is_contiguous() || dst_token_id.numel() < 1 {
        return Err(Error::Config(format!(
            "nn::argmax_f32_into expects contiguous I32 dst_token_id with numel >= 1, got {:?} ({})",
            dst_token_id.shape(),
            dst_token_id.dtype()
        )));
    }
    let vocab_size = logits.numel();
    if vocab_size == 0 {
        return Err(Error::Config(
            "nn::argmax_f32_into requires non-empty logits".into(),
        ));
    }
    let logits_c = contiguous(ctx, logits)?;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::argmax_f32(ctx, &logits_c, dst_token_id, vocab_size); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        const ARGMAX_MAX_BLOCKS: usize = 128;
        const ARGMAX_ELEMS_PER_BLOCK: usize = 256 * 8;
        let cuda = ctx.engine().cuda_inner()?;
        let vocab_i32 = i32::try_from(vocab_size)
            .map_err(|_| Error::Config(format!("argmax vocab_size={vocab_size} overflows i32")))?;
        let needed_blocks = vocab_size
            .div_ceil(ARGMAX_ELEMS_PER_BLOCK)
            .clamp(1, ARGMAX_MAX_BLOCKS);
        let (scratch_vals_va, scratch_idxs_va, max_blocks_i32) = if needed_blocks > 1 {
            let s_vals = ctx.alloc([needed_blocks], DType::F32)?;
            let s_idxs = ctx.alloc([needed_blocks], DType::I32)?;
            (
                Some(cuda.resolve_va(&s_vals)?),
                Some(cuda.resolve_va(&s_idxs)?),
                needed_blocks as i32,
            )
        } else {
            (None, None, 1i32)
        };
        return cuda.ops().argmax_f32(
            cuda.resolve_va(&logits_c)?,
            vocab_i32,
            cuda.resolve_va(dst_token_id)?,
            scratch_vals_va,
            scratch_idxs_va,
            max_blocks_i32,
            cuda.compute_stream(),
        );
    }

    let vals = ctx.engine().read_tensor_f32_cpu(&logits_c)?;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = i32::MAX;
    for (idx, &v) in vals.iter().enumerate() {
        let i = idx as i32;
        if v > best_val || (v == best_val && i < best_idx) {
            best_val = v;
            best_idx = i;
        }
    }
    let winner = if best_idx == i32::MAX { 0i32 } else { best_idx };
    let mut raw = ctx.engine().download_tensor_bytes(dst_token_id)?;
    raw[0..4].copy_from_slice(&winner.to_le_bytes());
    ctx.engine().upload_into_tensor_bytes(dst_token_id, &raw)
}

/// Qwen4Exp PLE signed-sqrt dot gate applied to broadcast value (`strassen_ple_gate_value_f32`).
pub fn ple_gate_value_f32(ctx: &StepCtx, key: &Tensor, query: &Tensor, value: &Tensor, gated_out: &mut Tensor) -> Result<()> {
    for (t, n) in [(key, "key"), (query, "query"), (value, "value"), (gated_out, "gated_out")] {
        t.validate_live()?;
        if t.dtype() != DType::F32 || !t.is_contiguous() { return Err(Error::Config(format!("ple_gate_value_f32 `{n}` must be contiguous F32"))); }
    }
    if key.ndim() != 3 || query.shape() != key.shape() || gated_out.shape() != key.shape() || value.ndim() != 2 {
        return Err(Error::Config("ple_gate_value_f32 expects [T, hc, d] key/query/out and [T, d] value".into()));
    }
    let (nt, hc, d) = (key.dim(0)?, key.dim(1)?, key.dim(2)?);
    if value.dim(0)? != nt || value.dim(1)? != d { return Err(Error::Config("ple_gate_value_f32 value mismatch".into())); }
    if nt == 0 || hc == 0 || d == 0 { return Ok(()); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ple_gate_value_f32(
            cuda.resolve_va(key)?, cuda.resolve_va(query)?, cuda.resolve_va(value)?, cuda.resolve_va(gated_out)?,
            i32::try_from(nt).map_err(|_| Error::Config("n_tokens overflows i32".into()))?,
            i32::try_from(hc).map_err(|_| Error::Config("hc overflows i32".into()))?,
            i32::try_from(d).map_err(|_| Error::Config("d overflows i32".into()))?, cuda.compute_stream(),
        );
    }
    let (kv, qv, vv) = (ctx.engine().read_tensor_f32_cpu(key)?, ctx.engine().read_tensor_f32_cpu(query)?, ctx.engine().read_tensor_f32_cpu(value)?);
    let inv_sd = 1.0_f32 / (d as f32).sqrt();
    let mut out = vec![0.0_f32; nt * hc * d];
    for t in 0..nt {
        for h in 0..hc {
            let b = (t * hc + h) * d;
            let s = kv[b..b + d].iter().zip(&qv[b..b + d]).fold(0.0_f32, |a, (&k, &q)| k.mul_add(q, a)) * inv_sd;
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let gate = 1.0_f32 / (1.0_f32 + (-(sgn * s.abs().max(1e-6_f32).sqrt())).exp());
            for c in 0..d { out[b + c] = vv[t * d + c] * gate; }
        }
    }
    ctx.engine().write_tensor_f32_cpu(gated_out, &out)
}

/// Causal dilated depthwise Conv1d + SiLU + optional history ring shift `[channels, (K-1)*dilation]`.
#[allow(clippy::too_many_arguments)]
pub fn dilated_causal_conv1d_silu_f32(
    ctx: &StepCtx, x: &Tensor, conv_w: &Tensor, hist_in: Option<&Tensor>,
    out: &mut Tensor, hist_out: Option<&mut Tensor>, kernel_size: usize, dilation: usize,
) -> Result<()> {
    x.validate_live()?; conv_w.validate_live()?; out.validate_live()?;
    let w_tag = scalar_dtype_tag(conv_w.dtype(), "dilated_causal_conv1d_silu_f32 conv_w")?;
    if x.dtype() != DType::F32 || out.dtype() != DType::F32 || !out.is_contiguous()
        || x.ndim() < 2 || x.shape() != out.shape() || kernel_size == 0 || dilation == 0
    { return Err(Error::Config("dilated_causal_conv1d_silu_f32 invalid inputs".into())); }
    let (nt, ch) = (x.dim(0)?, x.numel().checked_div(x.dim(0)?.max(1)).unwrap_or(0));
    let hw = (kernel_size - 1).checked_mul(dilation).ok_or_else(|| Error::Config("hist_w overflow".into()))?;
    if conv_w.numel() != ch * kernel_size { return Err(Error::Config("conv_w numel != channels*k".into())); }
    if let Some(h) = hist_in {
        h.validate_live()?;
        if h.dtype() != DType::F32 || h.ndim() != 2 || h.dim(0)? != ch || h.dim(1)? != hw { return Err(Error::Config("hist_in mismatch".into())); }
    }
    if let Some(ref ho) = hist_out {
        ho.validate_live()?;
        if ho.dtype() != DType::F32 || !ho.is_contiguous() || ho.ndim() != 2 || ho.dim(0)? != ch || ho.dim(1)? != hw { return Err(Error::Config("hist_out mismatch".into())); }
    }
    if nt == 0 || ch == 0 { return Ok(()); }
    let (x_c, w_c) = (contiguous(ctx, x)?, contiguous(ctx, conv_w)?);
    let hi_c = match hist_in { Some(h) if hw > 0 => Some(contiguous(ctx, h)?), _ => None };
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().dilated_causal_conv1d_silu_f32(
            cuda.resolve_va(&x_c)?, cuda.resolve_va(&w_c)?, w_tag, hi_c.as_ref().map(|h| cuda.resolve_va(h)).transpose()?,
            cuda.resolve_va(out)?, hist_out.as_ref().filter(|_| hw > 0).map(|h| cuda.resolve_va(h)).transpose()?,
            i32::try_from(nt).map_err(|_| Error::Config("n_tokens overflows i32".into()))?,
            i32::try_from(ch).map_err(|_| Error::Config("channels overflows i32".into()))?,
            i32::try_from(kernel_size).map_err(|_| Error::Config("kernel_size overflows i32".into()))?,
            i32::try_from(dilation).map_err(|_| Error::Config("dilation overflows i32".into()))?, cuda.compute_stream(),
        );
    }
    let _ = w_tag;
    let (xv, wv) = (ctx.engine().read_tensor_f32_cpu(&x_c)?, ctx.engine().read_tensor_f32_cpu(&w_c)?);
    let hiv = match hi_c.as_ref() { Some(h) => ctx.engine().read_tensor_f32_cpu(h)?, None => Vec::new() };
    let mut ov = vec![0.0_f32; nt * ch];
    for t in 0..nt {
        for c in 0..ch {
            let mut acc = 0.0_f32;
            for tap in 0..kernel_size {
                let lag = (kernel_size - 1 - tap) * dilation;
                let s = if lag <= t { xv[(t - lag) * ch + c] }
                    else if !hiv.is_empty() && (lag - t) <= hw { hiv[c * hw + (hw - (lag - t))] } else { 0.0 };
                acc = s.mul_add(wv[c * kernel_size + tap], acc);
            }
            ov[t * ch + c] = acc / (1.0_f32 + (-acc).exp());
        }
    }
    ctx.engine().write_tensor_f32_cpu(out, &ov)?;
    if let Some(ho) = hist_out && hw > 0 {
        let mut nh = vec![0.0_f32; ch * hw];
        for c in 0..ch {
            for j in 0..hw {
                let off = hw - 1 - j;
                nh[c * hw + j] = if off < nt { xv[(nt - 1 - off) * ch + c] }
                    else if !hiv.is_empty() { hiv[c * hw + (j + nt)] } else { 0.0 };
            }
        }
        ctx.engine().write_tensor_f32_cpu(ho, &nh)?;
    }
    Ok(())
}

#[cfg(test)]
mod qwen4_ple_conv_tests {
    use super::*;

    #[test]
    fn qwen4_ple_gate_value_f32_math_and_sgn_zero() {
        let ctx = StepCtx::with_engine(crate::v1::engine::Engine::cpu(crate::SmArch::Sm89), 2 << 20).unwrap();
        let (nt, hc, d) = (1, 4, 4);
        let k_d = [1.0, -1.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, -1.0, -1.0, 0.0, 0.0, 1e-8, 0.0, 0.0, 0.0];
        let q_d = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let v_d = [2.0, -4.0, 6.0, 8.0];
        let (key, query, value) = (ctx.alloc([nt, hc, d], DType::F32).unwrap(), ctx.alloc([nt, hc, d], DType::F32).unwrap(), ctx.alloc([nt, d], DType::F32).unwrap());
        ctx.engine().write_tensor_f32_cpu(&key, &k_d).unwrap();
        ctx.engine().write_tensor_f32_cpu(&query, &q_d).unwrap();
        ctx.engine().write_tensor_f32_cpu(&value, &v_d).unwrap();
        let mut out = ctx.alloc([nt, hc, d], DType::F32).unwrap();
        ple_gate_value_f32(&ctx, &key, &query, &value, &mut out).unwrap();
        let got = ctx.engine().read_tensor_f32_cpu(&out).unwrap();
        let gates = [0.5_f32, 1.0 / (1.0 + (-2.0_f32).exp()), 1.0 / (1.0 + 1.0_f32.exp()), 1.0 / (1.0 + (-(1e-6_f32.sqrt())).exp())];
        for h in 0..hc { for c in 0..d { assert!((got[h * d + c] - v_d[c] * gates[h]).abs() < 1e-6); } }
    }

    #[test]
    fn qwen4_dilated_causal_conv1d_silu_f32_chunked_history_parity() {
        let ctx = StepCtx::with_engine(crate::v1::engine::Engine::cpu(crate::SmArch::Sm89), 2 << 20).unwrap();
        let (total_t, ch, k, dil) = (7, 4, 3, 2);
        let hw = (k - 1) * dil;
        let x_d: Vec<f32> = (0..total_t * ch).map(|i| (i as f32 - 10.0) * 0.2).collect();
        let w_d: Vec<f32> = (0..ch * k).map(|i| 0.3 * ((i % 5) as f32 - 2.0)).collect();
        let (x_all, w) = (ctx.alloc([total_t, ch], DType::F32).unwrap(), ctx.alloc([ch, k], DType::Bf16).unwrap());
        ctx.engine().write_tensor_f32_cpu(&x_all, &x_d).unwrap();
        ctx.engine().write_tensor_f32_cpu(&w, &w_d).unwrap();
        let mut out_full = ctx.alloc([total_t, ch], DType::F32).unwrap();
        dilated_causal_conv1d_silu_f32(&ctx, &x_all, &w, None, &mut out_full, None, k, dil).unwrap();
        let want = ctx.engine().read_tensor_f32_cpu(&out_full).unwrap();
        let (mut hist, mut collected, mut pos) = (ctx.alloc([ch, hw], DType::F32).unwrap(), Vec::new(), 0usize);
        for cl in [3usize, 3, 1] {
            let (xc, mut oc, mut nh) = (ctx.alloc([cl, ch], DType::F32).unwrap(), ctx.alloc([cl, ch], DType::F32).unwrap(), ctx.alloc([ch, hw], DType::F32).unwrap());
            ctx.engine().write_tensor_f32_cpu(&xc, &x_d[pos * ch..(pos + cl) * ch]).unwrap();
            dilated_causal_conv1d_silu_f32(&ctx, &xc, &w, (pos > 0).then_some(&hist), &mut oc, Some(&mut nh), k, dil).unwrap();
            collected.extend(ctx.engine().read_tensor_f32_cpu(&oc).unwrap());
            hist = nh; pos += cl;
        }
        assert_eq!(collected.len(), want.len());
        for (a, b) in collected.iter().zip(&want) { assert!((a - b).abs() < 1e-6); }
    }
}
