//! Normalization, LayerScale, and pre-baked AdaLN table modules (`strassen::nn`).
//!
//! Includes [`RMSNorm`], [`RMSNorm2d`], [`LayerNorm`], [`GroupNorm`] (with fused SiLU &
//! time-isolated 5D video mode), [`LayerScale`], and [`AdalnTable`], all strictly
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

#[cfg(feature = "cuda")]
use crate::ops::gpu as gpu_ops;
#[cfg(feature = "cuda")]
use crate::raw_tensor::TensorView;
use crate::v1::ctx::StepCtx;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::{
    add_in_place, affine_modulate, fused_blocks_enabled,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::v1::nn::ops::to_dtype;
use crate::v1::nn::ops::{
    GateMode, causal_pad3d, contiguous, copy_into, gate_residual_in_place_with_mode,
    resolve_rows_per_mod, to_layout,
};
use crate::shape::Layout;
use crate::v1::tensor::{DType, Tensor};
use crate::v1::weights::WeightTensor;
use crate::{Error, Result};
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalBufSlice, MetalDType};

/// Root-Mean-Square normalization (`[... , dim] -> [..., dim]`), supporting optional affine
/// `weight`, Gemma/Qwen-style `zero_center` (`1 + weight`), and fused AdaLN modulation
/// (`forward_adaln`) in both BF16 and FP32.
#[derive(Debug, Clone)]
pub struct RMSNorm {
    pub weight: Option<WeightTensor>,
    pub dim: usize,
    pub eps: f32,
    /// When `true`, scales normalized output by `(1.0 + weight)` instead of `weight`
    /// (zero-centered RMSNorm used by Qwen-Image-2 / Gemma).
    pub zero_center: bool,
}

impl RMSNorm {
    /// Construct a weight-free (non-affine) `RMSNorm`.
    pub fn no_affine(dim: usize, eps: f32) -> Self {
        Self {
            weight: None,
            dim,
            eps,
            zero_center: false,
        }
    }

    /// Construct a zero-centered (`1 + weight`) `RMSNorm` from an existing weight tensor.
    pub fn zero_center(weight: WeightTensor, dim: usize, eps: f32) -> Self {
        Self {
            weight: Some(weight),
            dim,
            eps,
            zero_center: true,
        }
    }

    /// Enable or disable zero-centered `(1 + weight)` scaling mode.
    pub fn with_zero_center(mut self, zero_center: bool) -> Self {
        self.zero_center = zero_center;
        self
    }

    /// Standard RMSNorm: `out = (x / sqrt(mean(x^2) + eps)) * weight?`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_impl(ctx, x, None, None)
    }

    /// Standard RMSNorm written directly into contiguous caller-supplied `out`.
    pub fn forward_into(&self, ctx: &StepCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        self.forward_impl_into(ctx, x, None, None, out)
    }

    /// Fused RMSNorm + AdaLN modulation:
    /// `out = (RMSNorm(x, eps) * weight?) * (1 + scale) + shift`.
    ///
    /// Supports `[D]`, `[1, D]`, per-frame `[F, D]`, and per-token `[S, D]` modulation shapes.
    pub fn forward_adaln(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
    ) -> Result<Tensor> {
        self.forward_impl(ctx, x, Some(shift), Some(scale))
    }

    /// Fused RMSNorm + AdaLN modulation written directly into contiguous caller-supplied `out`:
    /// `out = (RMSNorm(x, eps) * weight?) * (1 + scale) + shift`.
    ///
    /// Eliminates intermediate scratch allocation and D2D `copy_into` when writing into
    /// contiguous token spans (e.g. Fibo-2 `SplitSlices`).
    pub fn forward_adaln_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_impl_into(ctx, x, Some(shift), Some(scale), out)
    }

    /// Fused in-place gated residual + RMSNorm + optional AdaLN modulation (`cr-370`):
    /// 1. `residual = bf16(residual + gate_fn(gate) * x)` (or `residual + x` when `gate` is `None`),
    /// 2. `out = (RMSNorm(residual, eps) * weight?) * (1 + scale?) + shift?`.
    ///
    /// On CUDA whenever the loaded sidecar exports `strassen_fused_residual_rmsnorm_adaln_bf16`,
    /// executes in a single HBM pass & single launch. Otherwise transparently falls back to
    /// `gate_residual_in_place_with_mode` + `RMSNorm`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_residual_adaln(
        &self,
        ctx: &StepCtx,
        residual: &mut Tensor,
        x: &Tensor,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
    ) -> Result<Tensor> {
        residual.validate_live()?;
        if residual.ndim() == 0 {
            return Err(Error::Config(
                "RMSNorm::forward_residual_adaln requires rank >= 1".into(),
            ));
        }
        let mut out = ctx.alloc(residual.dim_vec(), residual.dtype())?;
        self.forward_residual_adaln_into(ctx, residual, x, gate, gate_mode, shift, scale, &mut out)?;
        Ok(out)
    }

    /// Fused in-place gated residual + RMSNorm + optional AdaLN modulation (`cr-370`) written
    /// directly into contiguous caller-supplied `out` (zero intermediate allocation or D2D copy
    /// for multi-segment / batched slices in Fibo-2, Ideogram 4.6, and MiniMax-H3).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_residual_adaln_into(
        &self,
        ctx: &StepCtx,
        residual: &mut Tensor,
        x: &Tensor,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        residual.validate_live()?;
        x.validate_live()?;
        out.validate_live()?;
        if residual.ndim() == 0 {
            return Err(Error::Config(
                "RMSNorm::forward_residual_adaln requires rank >= 1".into(),
            ));
        }
        if residual.shape() != x.shape() {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln residual shape {:?} != x shape {:?}",
                residual.shape(),
                x.shape()
            )));
        }
        if residual.dtype() != x.dtype() {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln residual dtype {} != x dtype {}",
                residual.dtype(),
                x.dtype()
            )));
        }
        if out.shape() != residual.shape() {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln output shape {:?} != residual shape {:?}",
                out.shape(),
                residual.shape()
            )));
        }
        if out.dtype() != residual.dtype() {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln output dtype {} != residual dtype {}",
                out.dtype(),
                residual.dtype()
            )));
        }
        if !out.is_contiguous() {
            return Err(Error::Config(
                "RMSNorm::forward_residual_adaln output tensor must be contiguous".into(),
            ));
        }
        let cols = residual.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln last dim {cols} != configured dim {}",
                self.dim
            )));
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda()
            && fused_blocks_enabled()
            && residual.dtype() == DType::Bf16
            && residual.is_contiguous()
        {
            let cuda = ctx.engine().cuda_inner()?;
            let weight_ok = self.weight.as_ref().is_none_or(|w| w.dtype == DType::Bf16);
            let gate_ok = gate.is_none_or(|g| g.dtype() == DType::Bf16);
            let shift_ok = shift.is_none_or(|sh| sh.dtype() == DType::Bf16);
            let scale_ok = scale.is_none_or(|sc| sc.dtype() == DType::Bf16);
            if cuda.ops().has_fused_blocks() && weight_ok && gate_ok && shift_ok && scale_ok {
                let rows = residual.numel() / cols;
                let (_g_rows, rows_per_gate) = match gate {
                    Some(g) => {
                        g.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln(gate)",
                            rows,
                            cols,
                            g,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (shift_rows, rows_per_shift) = match shift {
                    Some(sh) => {
                        sh.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln(shift)",
                            rows,
                            cols,
                            sh,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (scale_rows, rows_per_scale) = match scale {
                    Some(sc) => {
                        sc.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln(scale)",
                            rows,
                            cols,
                            sc,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                if shift.is_some() && scale.is_some() && rows_per_shift != rows_per_scale {
                    return Err(Error::Config(format!(
                        "RMSNorm::forward_residual_adaln shift rows ({shift_rows}) != scale rows ({scale_rows})"
                    )));
                }
                let rows_per_mod = if shift.is_some() {
                    rows_per_shift
                } else {
                    rows_per_scale
                };
                return ctx.scope(|s| {
                    let x_c = contiguous(s, x)?;
                    let g_c = match gate {
                        Some(g) => Some(contiguous(s, g)?),
                        None => None,
                    };
                    let sh_c = match shift {
                        Some(sh) => Some(contiguous(s, sh)?),
                        None => None,
                    };
                    let sc_c = match scale {
                        Some(sc) => Some(contiguous(s, sc)?),
                        None => None,
                    };
                    // Resolve VAs strictly AFTER all scratch allocations.
                    let res_va = cuda.resolve_va(residual)?;
                    let out_va = cuda.resolve_va(out)?;
                    let x_va = cuda.resolve_va(&x_c)?;
                    let g_va = match &g_c {
                        Some(g) => Some(cuda.resolve_va(g)?),
                        None => None,
                    };
                    let w_va = match &self.weight {
                        Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                        None => None,
                    };
                    let sh_va = match &sh_c {
                        Some(sh) => Some(cuda.resolve_va(sh)?),
                        None => None,
                    };
                    let sc_va = match &sc_c {
                        Some(sc) => Some(cuda.resolve_va(sc)?),
                        None => None,
                    };
                    let g_mode = match gate_mode {
                        GateMode::Linear => 0i32,
                        GateMode::Tanh => 1i32,
                    };
                    cuda.ops().fused_residual_rmsnorm_adaln_bf16(
                        Some(res_va),
                        out_va,
                        res_va,
                        x_va,
                        g_va,
                        w_va,
                        sh_va,
                        sc_va,
                        rows as i64,
                        cols as i32,
                        rows_per_gate,
                        rows_per_mod,
                        g_mode,
                        self.zero_center,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                    s.note_op_writes(&[residual, out]);
                    Ok(())
                });
            }
        }

        // Unfused fallback: in-place gated residual followed by RMSNorm (+ optional AdaLN).
        gate_residual_in_place_with_mode(ctx, residual, x, gate, gate_mode)?;
        self.forward_impl_into(ctx, residual, shift, scale, out)
    }

    /// Fused in-place gated residual + RMSNorm + optional AdaLN modulation + rowwise FP8 E4M3fn
    /// quantization (`cr-370` FP8): returns `(fp8_out [..., dim] Fp8E4m3, row_scales [rows] F32)`.
    ///
    /// On CUDA uses `strassen_fused_residual_rmsnorm_adaln` when exported by the sidecar.
    /// `strassen_fused_residual_rmsnorm_adaln_fp8`, executes in a single pass with zero intermediate
    /// BF16 HBM write. Otherwise falls back to [`Self::forward_residual_adaln`] + FP8 quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_residual_adaln_fp8(
        &self,
        ctx: &StepCtx,
        residual: &mut Tensor,
        x: &Tensor,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        residual.validate_live()?;
        x.validate_live()?;
        if residual.ndim() == 0 {
            return Err(Error::Config(
                "RMSNorm::forward_residual_adaln_fp8 requires rank >= 1".into(),
            ));
        }
        if residual.shape() != x.shape() {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln_fp8 residual shape {:?} != x shape {:?}",
                residual.shape(),
                x.shape()
            )));
        }
        let cols = residual.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln_fp8 last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        let rows = residual.numel() / cols;
        ctx.note_op_writes_untracked("rms_norm_fp8");

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let cuda = ctx.engine().cuda_inner()?;
            let weight_ok = self.weight.as_ref().is_none_or(|w| w.dtype == DType::Bf16);
            let gate_ok = gate.is_none_or(|g| g.dtype() == DType::Bf16);
            let shift_ok = shift.is_none_or(|sh| sh.dtype() == DType::Bf16);
            let scale_ok = scale.is_none_or(|sc| sc.dtype() == DType::Bf16);
            if fused_blocks_enabled()
                && residual.dtype() == DType::Bf16
                && x.dtype() == DType::Bf16
                && residual.is_contiguous()
                && cuda.ops().has_fused_blocks()
                && weight_ok
                && gate_ok
                && shift_ok
                && scale_ok
            {
                let (_g_rows, rows_per_gate) = match gate {
                    Some(g) => {
                        g.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln_fp8(gate)",
                            rows,
                            cols,
                            g,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (shift_rows, rows_per_shift) = match shift {
                    Some(sh) => {
                        sh.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln_fp8(shift)",
                            rows,
                            cols,
                            sh,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (scale_rows, rows_per_scale) = match scale {
                    Some(sc) => {
                        sc.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln_fp8(scale)",
                            rows,
                            cols,
                            sc,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                if shift.is_some() && scale.is_some() && rows_per_shift != rows_per_scale {
                    return Err(Error::Config(format!(
                        "RMSNorm::forward_residual_adaln_fp8 shift rows ({shift_rows}) != scale rows ({scale_rows})"
                    )));
                }
                let rows_per_mod = if shift.is_some() {
                    rows_per_shift
                } else {
                    rows_per_scale
                };
                let fp8_out = ctx.alloc(residual.dim_vec(), DType::Fp8E4m3)?;
                let row_scales = ctx.alloc([rows], DType::F32)?;
                ctx.scope(|s| {
                    let x_c = contiguous(s, x)?;
                    let g_c = match gate {
                        Some(g) => Some(contiguous(s, g)?),
                        None => None,
                    };
                    let sh_c = match shift {
                        Some(sh) => Some(contiguous(s, sh)?),
                        None => None,
                    };
                    let sc_c = match scale {
                        Some(sc) => Some(contiguous(s, sc)?),
                        None => None,
                    };
                    let res_va = cuda.resolve_va(residual)?;
                    let fp8_va = cuda.resolve_va(&fp8_out)?;
                    let scales_va = cuda.resolve_va(&row_scales)?;
                    let x_va = cuda.resolve_va(&x_c)?;
                    let g_va = match &g_c {
                        Some(g) => Some(cuda.resolve_va(g)?),
                        None => None,
                    };
                    let w_va = match &self.weight {
                        Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                        None => None,
                    };
                    let sh_va = match &sh_c {
                        Some(sh) => Some(cuda.resolve_va(sh)?),
                        None => None,
                    };
                    let sc_va = match &sc_c {
                        Some(sc) => Some(cuda.resolve_va(sc)?),
                        None => None,
                    };
                    let g_mode = match gate_mode {
                        GateMode::Linear => 0i32,
                        GateMode::Tanh => 1i32,
                    };
                    cuda.ops().fused_residual_rmsnorm_adaln_fp8(
                        Some(res_va),
                        fp8_va,
                        scales_va,
                        None,
                        res_va,
                        x_va,
                        g_va,
                        w_va,
                        sh_va,
                        sc_va,
                        rows as i64,
                        cols as i32,
                        rows_per_gate,
                        rows_per_mod,
                        g_mode,
                        self.zero_center,
                        self.eps,
                        cuda.compute_stream(),
                    )
                })?;
                return Ok((fp8_out, row_scales));
            }
            if !cuda.ops().has_fp8_quantize() || !cols.is_multiple_of(16) || cols > 32_768 {
                return Err(Error::Unsupported(
                    "CUDA forward_residual_adaln_fp8 fallback requires strassen_fp8_quantize or strassen_fused_residual_rmsnorm_adaln_fp8"
                        .into(),
                ));
            }
            let fp8_out = ctx.alloc(residual.dim_vec(), DType::Fp8E4m3)?;
            let row_scales = ctx.alloc([rows], DType::F32)?;
            ctx.scope(|s| {
                let y = self.forward_residual_adaln(s, residual, x, gate, gate_mode, shift, scale)?;
                let y_c = contiguous(s, &y)?;
                let m_i32 = i32::try_from(rows).map_err(|_| {
                    Error::Config(format!("forward_residual_adaln_fp8 rows={rows} exceeds i32::MAX"))
                })?;
                let k_i32 = i32::try_from(cols).map_err(|_| {
                    Error::Config(format!("forward_residual_adaln_fp8 cols={cols} exceeds i32::MAX"))
                })?;
                cuda.ops().fp8_quantize(
                    cuda.resolve_va(&y_c)?,
                    y_c.dtype() == DType::Fp16,
                    cuda.resolve_va(&fp8_out)?,
                    cuda.resolve_va(&row_scales)?,
                    m_i32,
                    k_i32,
                    None,
                    cuda.compute_stream(),
                )
            })?;
            return Ok((fp8_out, row_scales));
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            return Err(Error::Unsupported(
                "Metal backend does not support fused FP8 E4M3 residual+RMSNorm+AdaLN; use forward_residual_adaln"
                    .into(),
            ));
        }

        // Exact CPU reference path.
        let y = self.forward_residual_adaln(ctx, residual, x, gate, gate_mode, shift, scale)?;
        let y_vals = ctx.engine().read_tensor_f32_cpu(&y)?;
        let mut fp8_bytes = vec![0u8; rows * cols];
        let mut scales = vec![1e-12f32; rows];
        for r in 0..rows {
            let row = &y_vals[r * cols..(r + 1) * cols];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let row_scale = (amax / 448.0f32).max(1e-12f32);
            let inv_scale = if amax > 0.0f32 { 448.0f32 / amax } else { 0.0f32 };
            scales[r] = row_scale;
            for c in 0..cols {
                fp8_bytes[r * cols + c] = f32_to_fp8_e4m3fn_cpu(row[c] * inv_scale);
            }
        }
        let fp8_out = ctx.alloc(residual.dim_vec(), DType::Fp8E4m3)?;
        let row_scales = ctx.alloc([rows], DType::F32)?;
        ctx.engine().upload_into_tensor_bytes(&fp8_out, &fp8_bytes)?;
        ctx.engine().write_tensor_f32_cpu(&row_scales, &scales)?;
        Ok((fp8_out, row_scales))
    }

    /// Fused in-place gated residual + RMSNorm + optional AdaLN modulation + regular Hadamard-256
    /// rotation + per-row INT8 quantization (`#5260` GQ-2 / `cr-389`): returns
    /// `(int8_out [..., dim] I8, row_scales [rows] F32)` directly consumable by
    /// [`crate::v1::nn::Linear::forward_prequantized_int8_into`].
    ///
    /// On CUDA uses `residual_rms_norm_adaln_quantize_int8` when exported by the sidecar,
    /// executing in a single pass with zero intermediate BF16 HBM write. Otherwise transparently
    /// falls back to [`Self::forward_residual_adaln`] + `quantize_int8_convrot`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_residual_adaln_int8(
        &self,
        ctx: &StepCtx,
        residual: &mut Tensor,
        x: &Tensor,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        residual.validate_live()?;
        x.validate_live()?;
        if residual.ndim() == 0 {
            return Err(Error::Config(
                "RMSNorm::forward_residual_adaln_int8 requires rank >= 1".into(),
            ));
        }
        if residual.shape() != x.shape() {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln_int8 residual shape {:?} != x shape {:?}",
                residual.shape(),
                x.shape()
            )));
        }
        let cols = residual.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln_int8 last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        if cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::Config(format!(
                "RMSNorm::forward_residual_adaln_int8 requires last dim divisible by 256 (got {cols})"
            )));
        }
        let rows = residual.numel() / cols;
        if rows == 0 {
            let int8_out = ctx.alloc(residual.dim_vec(), DType::I8)?;
            let row_scales = ctx.alloc([0], DType::F32)?;
            return Ok((int8_out, row_scales));
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let cuda = ctx.engine().cuda_inner()?;
            let int8_out = ctx.alloc(residual.dim_vec(), DType::I8)?;
            let row_scales = ctx.alloc([rows], DType::F32)?;
            let weight_ok = self.weight.as_ref().is_none_or(|w| w.dtype == DType::Bf16);
            let gate_ok = gate.is_none_or(|g| g.dtype() == DType::Bf16);
            let shift_ok = shift.is_none_or(|sh| sh.dtype() == DType::Bf16);
            let scale_ok = scale.is_none_or(|sc| sc.dtype() == DType::Bf16);
            if fused_blocks_enabled()
                && residual.dtype() == DType::Bf16
                && x.dtype() == DType::Bf16
                && residual.is_contiguous()
                && cuda.ops().has_fused_residual_rmsnorm_adaln_int8()
                && weight_ok
                && gate_ok
                && shift_ok
                && scale_ok
                && rows <= i32::MAX as usize
                && cols <= i32::MAX as usize
            {
                let (_g_rows, rows_per_gate) = match gate {
                    Some(g) => {
                        g.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln_int8(gate)",
                            rows,
                            cols,
                            g,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (shift_rows, rows_per_shift) = match shift {
                    Some(sh) => {
                        sh.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln_int8(shift)",
                            rows,
                            cols,
                            sh,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (scale_rows, rows_per_scale) = match scale {
                    Some(sc) => {
                        sc.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_residual_adaln_int8(scale)",
                            rows,
                            cols,
                            sc,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                if shift.is_some() && scale.is_some() && rows_per_shift != rows_per_scale {
                    return Err(Error::Config(format!(
                        "RMSNorm::forward_residual_adaln_int8 shift rows ({shift_rows}) != scale rows ({scale_rows})"
                    )));
                }
                let rows_per_mod = if shift.is_some() {
                    rows_per_shift
                } else {
                    rows_per_scale
                };
                let launched = ctx.scope(|s| -> Result<bool> {
                    let x_c = contiguous(s, x)?;
                    let g_c = match gate {
                        Some(g) => Some(contiguous(s, g)?),
                        None => None,
                    };
                    let sh_c = match shift {
                        Some(sh) => Some(contiguous(s, sh)?),
                        None => None,
                    };
                    let sc_c = match scale {
                        Some(sc) => Some(contiguous(s, sc)?),
                        None => None,
                    };
                    let res_va = cuda.resolve_va(residual)?;
                    let int8_va = cuda.resolve_va(&int8_out)?;
                    let scales_va = cuda.resolve_va(&row_scales)?;
                    let x_va = cuda.resolve_va(&x_c)?;
                    let g_va = match &g_c {
                        Some(g) => Some(cuda.resolve_va(g)?),
                        None => None,
                    };
                    let w_va = match &self.weight {
                        Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                        None => None,
                    };
                    let sh_va = match &sh_c {
                        Some(sh) => Some(cuda.resolve_va(sh)?),
                        None => None,
                    };
                    let sc_va = match &sc_c {
                        Some(sc) => Some(cuda.resolve_va(sc)?),
                        None => None,
                    };
                    let aligned_ok = res_va.is_multiple_of(16)
                        && x_va.is_multiple_of(16)
                        && g_va.is_none_or(|p| p.is_multiple_of(16))
                        && w_va.is_none_or(|p| p.is_multiple_of(16))
                        && sh_va.is_none_or(|p| p.is_multiple_of(16))
                        && sc_va.is_none_or(|p| p.is_multiple_of(16))
                        && int8_va.is_multiple_of(8);
                    if !aligned_ok {
                        return Ok(false);
                    }
                    let g_mode = match gate_mode {
                        GateMode::Linear => 0i32,
                        GateMode::Tanh => 1i32,
                    };
                    cuda.ops().fused_residual_rmsnorm_adaln_int8(
                        Some(res_va),
                        int8_va,
                        scales_va,
                        None,
                        res_va,
                        x_va,
                        g_va,
                        w_va,
                        sh_va,
                        sc_va,
                        rows as i64,
                        cols as i32,
                        rows_per_gate,
                        rows_per_mod,
                        g_mode,
                        self.zero_center,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                    s.note_op_writes(&[&*residual, &int8_out, &row_scales]);
                    Ok(true)
                })?;
                if launched {
                    return Ok((int8_out, row_scales));
                }
            }
            if !cuda.ops().has_int8_convrot() || cols > 32_768 {
                return Err(Error::Unsupported(
                    "CUDA forward_residual_adaln_int8 fallback requires quantize_int8_hadamard or residual_rms_norm_adaln_quantize_int8"
                        .into(),
                ));
            }
            ctx.scope(|s| {
                let y = self.forward_residual_adaln(s, residual, x, gate, gate_mode, shift, scale)?;
                let y_c = contiguous(s, &y)?;
                let y_view = TensorView::new(cuda.resolve_va(&y_c)?, y_c.dtype(), vec![rows, cols])?;
                let q_view = TensorView::new(cuda.resolve_va(&int8_out)?, DType::I8, vec![rows, cols])?;
                let as_view = TensorView::new(cuda.resolve_va(&row_scales)?, DType::F32, vec![rows])?;
                gpu_ops::quantize_int8_convrot(
                    cuda.ops(),
                    s.engine().arch(),
                    &y_view,
                    &q_view,
                    &as_view,
                    None,
                    cuda.compute_stream(),
                )?;
                s.note_op_writes(&[&int8_out, &row_scales]);
                Ok(())
            })?;
            return Ok((int8_out, row_scales));
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            return Err(Error::Unsupported(
                "Metal backend does not support fused INT8 residual+RMSNorm+AdaLN; use forward_residual_adaln"
                    .into(),
            ));
        }

        // Exact CPU reference path matching `residual_rms_norm_adaln_quantize_int8`.
        let y = self.forward_residual_adaln(ctx, residual, x, gate, gate_mode, shift, scale)?;
        let y_vals = ctx.engine().read_tensor_f32_cpu(&y)?;
        let (int8_bytes, scales) = quantize_int8_h256_cpu(&y_vals, rows, cols);
        let int8_out = ctx.alloc(residual.dim_vec(), DType::I8)?;
        let row_scales = ctx.alloc([rows], DType::F32)?;
        ctx.engine().upload_into_tensor_bytes(&int8_out, &int8_bytes)?;
        ctx.engine().write_tensor_f32_cpu(&row_scales, &scales)?;
        ctx.note_op_writes(&[&int8_out, &row_scales]);
        Ok((int8_out, row_scales))
    }

    /// Fused RMSNorm + optional AdaLN modulation + regular Hadamard-256 rotation + per-row INT8
    /// quantization (`#5260` GQ-2 / `cr-389`): returns
    /// `(int8_out [..., dim] I8, row_scales [rows] F32)` directly consumable by
    /// [`crate::v1::nn::Linear::forward_prequantized_int8`] / `forward_prequantized_int8_into`
    /// (e.g. shared across Q, K, V projections with zero intermediate BF16 write).
    pub fn forward_adaln_int8(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config(
                "RMSNorm::forward_adaln_int8 requires rank >= 1".into(),
            ));
        }
        let cols = x.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "RMSNorm::forward_adaln_int8 last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        if cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::Config(format!(
                "RMSNorm::forward_adaln_int8 requires last dim divisible by 256 (got {cols})"
            )));
        }
        let rows = x.numel() / cols;
        if rows == 0 {
            let int8_out = ctx.alloc(x.dim_vec(), DType::I8)?;
            let row_scales = ctx.alloc([0], DType::F32)?;
            return Ok((int8_out, row_scales));
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let cuda = ctx.engine().cuda_inner()?;
            let int8_out = ctx.alloc(x.dim_vec(), DType::I8)?;
            let row_scales = ctx.alloc([rows], DType::F32)?;
            let weight_ok = self.weight.as_ref().is_none_or(|w| w.dtype == DType::Bf16);
            let shift_ok = shift.is_none_or(|sh| sh.dtype() == DType::Bf16);
            let scale_ok = scale.is_none_or(|sc| sc.dtype() == DType::Bf16);
            if fused_blocks_enabled()
                && x.dtype() == DType::Bf16
                && cuda.ops().has_fused_rmsnorm_adaln_int8()
                && weight_ok
                && shift_ok
                && scale_ok
                && rows <= i32::MAX as usize
                && cols <= i32::MAX as usize
            {
                let (shift_rows, rows_per_shift) = match shift {
                    Some(sh) => {
                        sh.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_adaln_int8(shift)",
                            rows,
                            cols,
                            sh,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                let (scale_rows, rows_per_scale) = match scale {
                    Some(sc) => {
                        sc.validate_live()?;
                        resolve_rows_per_mod(
                            "RMSNorm::forward_adaln_int8(scale)",
                            rows,
                            cols,
                            sc,
                        )?
                    }
                    None => (0, rows.max(1) as i64),
                };
                if shift.is_some() && scale.is_some() && rows_per_shift != rows_per_scale {
                    return Err(Error::Config(format!(
                        "RMSNorm::forward_adaln_int8 shift rows ({shift_rows}) != scale rows ({scale_rows})"
                    )));
                }
                let rows_per_mod = if shift.is_some() {
                    rows_per_shift
                } else {
                    rows_per_scale
                };
                let launched = ctx.scope(|s| -> Result<bool> {
                    let x_c = contiguous(s, x)?;
                    let sh_c = match shift {
                        Some(sh) => Some(contiguous(s, sh)?),
                        None => None,
                    };
                    let sc_c = match scale {
                        Some(sc) => Some(contiguous(s, sc)?),
                        None => None,
                    };
                    let int8_va = cuda.resolve_va(&int8_out)?;
                    let scales_va = cuda.resolve_va(&row_scales)?;
                    let x_va = cuda.resolve_va(&x_c)?;
                    let w_va = match &self.weight {
                        Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                        None => None,
                    };
                    let sh_va = match &sh_c {
                        Some(sh) => Some(cuda.resolve_va(sh)?),
                        None => None,
                    };
                    let sc_va = match &sc_c {
                        Some(sc) => Some(cuda.resolve_va(sc)?),
                        None => None,
                    };
                    let aligned_ok = x_va.is_multiple_of(16)
                        && w_va.is_none_or(|p| p.is_multiple_of(16))
                        && sh_va.is_none_or(|p| p.is_multiple_of(16))
                        && sc_va.is_none_or(|p| p.is_multiple_of(16))
                        && int8_va.is_multiple_of(8);
                    if !aligned_ok {
                        return Ok(false);
                    }
                    cuda.ops().fused_rmsnorm_adaln_int8(
                        int8_va,
                        scales_va,
                        None,
                        x_va,
                        w_va,
                        sh_va,
                        sc_va,
                        rows as i64,
                        cols as i32,
                        rows_per_mod,
                        self.zero_center,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                    s.note_op_writes(&[&int8_out, &row_scales]);
                    Ok(true)
                })?;
                if launched {
                    return Ok((int8_out, row_scales));
                }
            }
            if !cuda.ops().has_int8_convrot() || cols > 32_768 {
                return Err(Error::Unsupported(
                    "CUDA forward_adaln_int8 fallback requires quantize_int8_hadamard or rms_norm_adaln_quantize_int8"
                        .into(),
                ));
            }
            ctx.scope(|s| {
                let y = self.forward_impl(s, x, shift, scale)?;
                let y_c = contiguous(s, &y)?;
                let y_view = TensorView::new(cuda.resolve_va(&y_c)?, y_c.dtype(), vec![rows, cols])?;
                let q_view = TensorView::new(cuda.resolve_va(&int8_out)?, DType::I8, vec![rows, cols])?;
                let as_view = TensorView::new(cuda.resolve_va(&row_scales)?, DType::F32, vec![rows])?;
                gpu_ops::quantize_int8_convrot(
                    cuda.ops(),
                    s.engine().arch(),
                    &y_view,
                    &q_view,
                    &as_view,
                    None,
                    cuda.compute_stream(),
                )?;
                s.note_op_writes(&[&int8_out, &row_scales]);
                Ok(())
            })?;
            return Ok((int8_out, row_scales));
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            return Err(Error::Unsupported(
                "Metal backend does not support fused INT8 RMSNorm+AdaLN; use forward_adaln".into(),
            ));
        }

        // Exact CPU reference path matching `rms_norm_adaln_quantize_int8`.
        let y = self.forward_impl(ctx, x, shift, scale)?;
        let y_vals = ctx.engine().read_tensor_f32_cpu(&y)?;
        let (int8_bytes, scales) = quantize_int8_h256_cpu(&y_vals, rows, cols);
        let int8_out = ctx.alloc(x.dim_vec(), DType::I8)?;
        let row_scales = ctx.alloc([rows], DType::F32)?;
        ctx.engine().upload_into_tensor_bytes(&int8_out, &int8_bytes)?;
        ctx.engine().write_tensor_f32_cpu(&row_scales, &scales)?;
        ctx.note_op_writes(&[&int8_out, &row_scales]);
        Ok((int8_out, row_scales))
    }

    fn forward_impl(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config("RMSNorm requires rank >= 1".into()));
        }
        let cols = x.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "RMSNorm last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        let mut out = ctx.alloc(x.dim_vec(), x.dtype())?;
        self.forward_impl_into(ctx, x, shift, scale, &mut out)?;
        Ok(out)
    }

    fn forward_impl_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        x.validate_live()?;
        out.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config("RMSNorm requires rank >= 1".into()));
        }
        let cols = x.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "RMSNorm last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        if out.shape() != x.shape() {
            return Err(Error::Config(format!(
                "RMSNorm output shape {:?} != input shape {:?}",
                out.shape(),
                x.shape()
            )));
        }
        if out.dtype() != x.dtype() {
            return Err(Error::Config(format!(
                "RMSNorm output dtype {} != input dtype {}",
                out.dtype(),
                x.dtype()
            )));
        }
        if !out.is_contiguous() {
            return Err(Error::Config(
                "RMSNorm output tensor must be contiguous".into(),
            ));
        }

        ctx.scope(|s| {
            let x_c = contiguous(s, x)?;
            let rows = x_c.numel() / cols;

            let (shift_rows, rows_per_shift) = match shift {
                Some(sh) => {
                    sh.validate_live()?;
                    resolve_rows_per_mod("RMSNorm::forward_adaln(shift)", rows, cols, sh)?
                }
                None => (0, rows.max(1) as i64),
            };
            let (scale_rows, rows_per_scale) = match scale {
                Some(sc) => {
                    sc.validate_live()?;
                    resolve_rows_per_mod("RMSNorm::forward_adaln(scale)", rows, cols, sc)?
                }
                None => (0, rows.max(1) as i64),
            };
            if shift.is_some() && scale.is_some() && rows_per_shift != rows_per_scale {
                return Err(Error::Config(format!(
                    "RMSNorm::forward_adaln shift rows ({shift_rows}) != scale rows ({scale_rows})"
                )));
            }
            let rows_per_mod = if shift.is_some() {
                rows_per_shift
            } else {
                rows_per_scale
            };
            s.note_op_writes(&[out]);

            #[cfg(feature = "metal")]
            if s.engine().is_metal() {
                let dt = MetalDType::from_dtype(x_c.dtype())?;
                let sh_c = match shift {
                    Some(sh) => Some(to_dtype(s, sh, x_c.dtype())?),
                    None => None,
                };
                let sc_c = match scale {
                    Some(sc) => Some(to_dtype(s, sc, x_c.dtype())?),
                    None => None,
                };
                let metal = s.engine().metal_inner()?;
                let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
                let (o_buf, o_off) = metal.resolve_tensor_mut(out)?;
                let w_res = match &self.weight {
                    Some(w) => {
                        let w_dt = MetalDType::from_dtype(w.dtype)?;
                        let (b, o) = metal.resolve_tensor(w.as_tensor())?;
                        Some((b, o, w_dt))
                    }
                    None => None,
                };
                let sh_res = match &sh_c {
                    Some(sh) => Some(metal.resolve_tensor(sh)?),
                    None => None,
                };
                let sc_res = match &sc_c {
                    Some(sc) => Some(metal.resolve_tensor(sc)?),
                    None => None,
                };
                let mod_rows = if shift.is_some() { shift_rows } else { scale_rows };
                metal.ctx().rms_norm(
                    MetalBufSlice::new(&x_buf, x_off),
                    w_res
                        .as_ref()
                        .map(|(b, o, w_dt)| (MetalBufSlice::new(b, *o), *w_dt)),
                    sh_res.as_ref().map(|(b, o)| MetalBufSlice::new(b, *o)),
                    sc_res.as_ref().map(|(b, o)| MetalBufSlice::new(b, *o)),
                    MetalBufSlice::new(&o_buf, o_off),
                    rows,
                    cols,
                    self.zero_center,
                    mod_rows,
                    rows_per_mod.max(1) as usize,
                    self.eps,
                    dt,
                )?;
                return Ok(());
            }

            #[cfg(feature = "cuda")]
            if s.engine().is_cuda() {
                let cuda = s.engine().cuda_inner()?;
                if x_c.dtype() == DType::F32 {
                    if shift.is_some() || scale.is_some() {
                        return Err(Error::Unsupported(
                            "CUDA FP32 RMSNorm::forward_adaln is not yet exported by sidecar; use non-AdaLN FP32 RMSNorm or BF16".into(),
                        ));
                    }
                    let x_va = cuda.resolve_va(&x_c)?;
                    let out_va = cuda.resolve_va(out)?;
                    let w_va = match &self.weight {
                        Some(w) => {
                            if w.dtype != DType::F32 {
                                return Err(Error::Config(format!(
                                    "CUDA FP32 RMSNorm requires F32 weight (got {})",
                                    w.dtype
                                )));
                            }
                            Some(cuda.resolve_va(w.as_tensor())?)
                        }
                        None => None,
                    };
                    if self.zero_center && w_va.is_some() {
                        cuda.ops().zero_center_rms_norm_f32(
                            x_va,
                            w_va,
                            out_va,
                            rows as i64,
                            cols as i32,
                            self.eps,
                            cuda.compute_stream(),
                        )?;
                    } else {
                        cuda.ops().rmsnorm_fp32(
                            x_va,
                            w_va,
                            out_va,
                            rows as i64,
                            cols as i32,
                            self.eps,
                            cuda.compute_stream(),
                        )?;
                    }
                    return Ok(());
                }
                if x_c.dtype() == DType::Fp16 {
                    let w_f16 = match &self.weight {
                        Some(w) if w.dtype == DType::Fp16 => Some(w.as_tensor().clone()),
                        Some(w) => Some(to_dtype(s, w.as_tensor(), DType::Fp16)?),
                        None => None,
                    };
                    let sh_c = match shift {
                        Some(sh) => {
                            let c = contiguous(s, sh)?;
                            if c.dtype() == DType::Fp16 {
                                Some(c)
                            } else {
                                Some(to_dtype(s, &c, DType::Fp16)?)
                            }
                        }
                        None => None,
                    };
                    let sc_c = match scale {
                        Some(sc) => {
                            let c = contiguous(s, sc)?;
                            if c.dtype() == DType::Fp16 {
                                Some(c)
                            } else {
                                Some(to_dtype(s, &c, DType::Fp16)?)
                            }
                        }
                        None => None,
                    };
                    // Resolve all VAs strictly AFTER `w_f16`/`sh_c`/`sc_c` allocations!
                    let x_va = cuda.resolve_va(&x_c)?;
                    let out_va = cuda.resolve_va(out)?;
                    let w_va = match &w_f16 {
                        Some(w) => Some(cuda.resolve_va(w)?),
                        None => None,
                    };
                    let sh_va = match &sh_c {
                        Some(sh) => Some(cuda.resolve_va(sh)?),
                        None => None,
                    };
                    let sc_va = match &sc_c {
                        Some(sc) => Some(cuda.resolve_va(sc)?),
                        None => None,
                    };
                    if self.zero_center && w_va.is_some() {
                        if cuda.ops().has_zero_center_rms_norm_f16() {
                            cuda.ops().zero_center_rms_norm_f16(
                                x_va,
                                w_va,
                                out_va,
                                rows as i64,
                                cols as i32,
                                self.eps,
                                cuda.compute_stream(),
                            )?;
                        } else {
                            s.scope(|inner| {
                                let unit = inner.alloc_like(&x_c)?;
                                let x_va = cuda.resolve_va(&x_c)?;
                                let out_va = cuda.resolve_va(out)?;
                                let unit_va = cuda.resolve_va(&unit)?;
                                let w_cur_va = match &w_f16 {
                                    Some(w) => Some(cuda.resolve_va(w)?),
                                    None => None,
                                };
                                cuda.ops().rms_norm_f16(
                                    x_va,
                                    None,
                                    unit_va,
                                    rows as i64,
                                    cols as i32,
                                    self.eps,
                                    cuda.compute_stream(),
                                )?;
                                cuda.ops().rms_norm_f16(
                                    x_va,
                                    w_cur_va,
                                    out_va,
                                    rows as i64,
                                    cols as i32,
                                    self.eps,
                                    cuda.compute_stream(),
                                )?;
                                add_in_place(inner, out, &unit)
                            })?;
                        }
                        if let (Some(sh), Some(sc)) = (sh_c.as_ref(), sc_c.as_ref()) {
                            return s.scope(|inner| {
                                let modulated = affine_modulate(inner, out, sh, sc)?;
                                copy_into(inner, &modulated, out)
                            });
                        }
                        return Ok(());
                    }
                    if sh_va.is_none() && sc_va.is_none() {
                        cuda.ops().rms_norm_f16(
                            x_va,
                            w_va,
                            out_va,
                            rows as i64,
                            cols as i32,
                            self.eps,
                            cuda.compute_stream(),
                        )?;
                    } else {
                        cuda.ops().fused_adaln_rmsnorm_f16(
                            out_va,
                            x_va,
                            w_va,
                            sh_va,
                            sc_va,
                            rows as i64,
                            cols as i32,
                            rows_per_mod,
                            self.eps,
                            cuda.compute_stream(),
                        )?;
                    }
                    return Ok(());
                }
                if x_c.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA RMSNorm requires BF16, FP16, or F32 (got {})",
                        x_c.dtype()
                    )));
                }
                let w_va = match &self.weight {
                    Some(w) => {
                        if w.dtype != DType::Bf16 {
                            return Err(Error::Config(format!(
                                "CUDA BF16 RMSNorm requires BF16 weight (got {})",
                                w.dtype
                            )));
                        }
                        Some(cuda.resolve_va(w.as_tensor())?)
                    }
                    None => None,
                };
                let sh_c = match shift {
                    Some(sh) => {
                        if sh.dtype() != DType::Bf16 {
                            return Err(Error::Config(format!(
                                "CUDA BF16 RMSNorm::forward_adaln requires BF16 shift (got {})",
                                sh.dtype()
                            )));
                        }
                        Some(contiguous(s, sh)?)
                    }
                    None => None,
                };
                let sc_c = match scale {
                    Some(sc) => {
                        if sc.dtype() != DType::Bf16 {
                            return Err(Error::Config(format!(
                                "CUDA BF16 RMSNorm::forward_adaln requires BF16 scale (got {})",
                                sc.dtype()
                            )));
                        }
                        Some(contiguous(s, sc)?)
                    }
                    None => None,
                };
                // Resolve `x_va` and `out_va` strictly AFTER `sh_c`/`sc_c` contiguous allocations!
                let x_va = cuda.resolve_va(&x_c)?;
                let out_va = cuda.resolve_va(out)?;
                let sh_va = match &sh_c {
                    Some(sh) => Some(cuda.resolve_va(sh)?),
                    None => None,
                };
                let sc_va = match &sc_c {
                    Some(sc) => Some(cuda.resolve_va(sc)?),
                    None => None,
                };
                if self.zero_center && w_va.is_some() {
                    // Prefer single-pass `strassen_zero_center_rms_norm_bf16` (1 launch, zero scratch);
                    // gracefully fall back to 2-pass `rms_norm(1)` + `rms_norm(w)` on older sidecars.
                    if cuda.ops().has_zero_center_rms_norm_bf16() {
                        cuda.ops().zero_center_rms_norm_bf16(
                            x_va,
                            w_va,
                            out_va,
                            rows as i64,
                            cols as i32,
                            self.eps,
                            cuda.compute_stream(),
                        )?;
                    } else {
                        s.scope(|inner| {
                            let unit = inner.alloc_like(&x_c)?;
                            let x_va = cuda.resolve_va(&x_c)?;
                            let out_va = cuda.resolve_va(out)?;
                            let unit_va = cuda.resolve_va(&unit)?;
                            cuda.ops().rms_norm_bf16(
                                x_va,
                                None,
                                unit_va,
                                rows as i64,
                                cols as i32,
                                self.eps,
                                cuda.compute_stream(),
                            )?;
                            cuda.ops().rms_norm_bf16(
                                x_va,
                                w_va,
                                out_va,
                                rows as i64,
                                cols as i32,
                                self.eps,
                                cuda.compute_stream(),
                            )?;
                            add_in_place(inner, out, &unit)
                        })?;
                    }
                    if let (Some(sh), Some(sc)) = (shift, scale) {
                        return s.scope(|inner| {
                            let modulated = affine_modulate(inner, out, sh, sc)?;
                            copy_into(inner, &modulated, out)
                        });
                    }
                    return Ok(());
                }
                if sh_va.is_none() && sc_va.is_none() {
                    cuda.ops().rms_norm_bf16(
                        x_va,
                        w_va,
                        out_va,
                        rows as i64,
                        cols as i32,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                } else {
                    // Always use Cozy's canonical exact IEEE-754 AdaLN kernel (`cr-414`).
                    cuda.ops().fused_adaln_rmsnorm_bf16(
                        out_va,
                        x_va,
                        w_va,
                        sh_va,
                        sc_va,
                        rows as i64,
                        cols as i32,
                        rows_per_mod,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                }
                return Ok(());
            }

            let x_vals = s.engine().read_tensor_f32_cpu(&x_c)?;
            let w_vals = match &self.weight {
                Some(w) => Some(s.engine().read_weight_f32_cpu(w)?),
                None => None,
            };
            let sh_vals = match shift {
                Some(sh) => Some(s.engine().read_tensor_f32_cpu(sh)?),
                None => None,
            };
            let sc_vals = match scale {
                Some(sc) => Some(s.engine().read_tensor_f32_cpu(sc)?),
                None => None,
            };
            let rpm = rows_per_mod.max(1) as usize;
            let mut res = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row = &x_vals[r * cols..(r + 1) * cols];
                let mut sum_sq = 0.0f32;
                for &v in row {
                    sum_sq += v * v;
                }
                let inv_rms = 1.0f32 / (sum_sq / (cols as f32) + self.eps).sqrt();
                let mr_sh = if shift_rows > 0 {
                    (r / rpm).min(shift_rows - 1)
                } else {
                    0
                };
                let mr_sc = if scale_rows > 0 {
                    (r / rpm).min(scale_rows - 1)
                } else {
                    0
                };
                for c in 0..cols {
                    let mut v = row[c] * inv_rms;
                    if let Some(ref w) = w_vals {
                        v *= if self.zero_center { 1.0 + w[c] } else { w[c] };
                    }
                    if let Some(ref sc) = sc_vals {
                        v *= 1.0 + sc[mr_sc * cols + c];
                    }
                    if let Some(ref sh) = sh_vals {
                        v += sh[mr_sh * cols + c];
                    }
                    res[r * cols + c] = v;
                }
            }
            s.engine().write_tensor_f32_cpu(out, &res)
        })
    }
}

/// Spatial channel-wise RMS Normalization over 4D NCHW `[B, C, H, W]` tensors with optional
/// per-channel affine `weight` (`[C]` or `[C, 1, 1]`) and optional `bias` (`[C]` or `[C, 1, 1]`):
///
/// `out[b, c, h, w] = (x[b, c, h, w] / sqrt(mean_c(x[b, :, h, w]^2) + eps)) * weight[c]? + bias[c]?`
///
/// Used by `WanVSR` (`lq_proj`) and `AutoencoderKLQwenImage` (`QwenImageRMS_norm`). Executes in
/// exact FP32 accumulation on CPU and composes existing NCHW<->NHWC + fused `RMSNorm` primitives
/// on CUDA.
#[derive(Debug, Clone)]
pub struct RMSNorm2d {
    pub weight: Option<WeightTensor>,
    pub bias: Option<WeightTensor>,
    pub channels: usize,
    pub eps: f32,
}

impl RMSNorm2d {
    /// Construct a weight-free (non-affine) `RMSNorm2d`.
    pub fn no_affine(channels: usize, eps: f32) -> Self {
        Self {
            weight: None,
            bias: None,
            channels,
            eps,
        }
    }

    /// Construct an affine `RMSNorm2d` from a per-channel weight tensor (`[C]` or `[C, 1, 1]`).
    pub fn from_weight(weight: WeightTensor, channels: usize, eps: f32) -> Result<Self> {
        let w_numel = weight.shape.numel()?;
        if w_numel != channels {
            return Err(Error::Config(format!(
                "RMSNorm2d weight numel {w_numel} != channels {channels} (shape {:?})",
                weight.shape.as_slice()
            )));
        }
        Ok(Self {
            weight: Some(weight),
            bias: None,
            channels,
            eps,
        })
    }

    /// Attach an optional per-channel bias tensor (`[C]` or `[C, 1, 1]`).
    pub fn with_bias(mut self, bias: WeightTensor) -> Result<Self> {
        let b_numel = bias.shape.numel()?;
        if b_numel != self.channels {
            return Err(Error::Config(format!(
                "RMSNorm2d bias numel {b_numel} != channels {} (shape {:?})",
                self.channels,
                bias.shape.as_slice()
            )));
        }
        self.bias = Some(bias);
        Ok(self)
    }

    /// Normalize `[B, C, H, W]` along channel axis `1` with exact FP32 RMS reduction.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "RMSNorm2d expects 4D [B, C, H, W] input, got {:?}",
                x.shape()
            )));
        }
        let (batch, channels, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        if channels == 0 || channels != self.channels {
            return Err(Error::Config(format!(
                "RMSNorm2d channels {channels} != configured {}",
                self.channels
            )));
        }
        if let Some(ref wt) = self.weight {
            let w_numel = wt.shape.numel()?;
            if w_numel != channels {
                return Err(Error::Config(format!(
                    "RMSNorm2d weight numel {w_numel} != channels {channels}"
                )));
            }
        }
        if let Some(ref bt) = self.bias {
            let b_numel = bt.shape.numel()?;
            if b_numel != channels {
                return Err(Error::Config(format!(
                    "RMSNorm2d bias numel {b_numel} != channels {channels}"
                )));
            }
        }

        if x.numel() == 0 {
            return Ok(ctx
                .alloc([batch, channels, h, w], x.dtype())?
                .with_layout(Layout::Nchw));
        }
        ctx.note_op_writes_untracked("rms_norm_2d");

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            match x.dtype() {
                DType::Bf16 => {
                    if let Some(ref wt) = self.weight
                        && wt.dtype != DType::Bf16
                    {
                        return Err(Error::Config(format!(
                            "CUDA BF16 RMSNorm2d requires BF16 weight (got {})",
                            wt.dtype
                        )));
                    }
                    if let Some(ref bt) = self.bias
                        && bt.dtype != DType::Bf16
                    {
                        return Err(Error::Config(format!(
                            "CUDA BF16 RMSNorm2d requires BF16 bias (got {})",
                            bt.dtype
                        )));
                    }
                }
                DType::F32 => {
                    if self.bias.is_some() {
                        return Err(Error::Unsupported(
                            "CUDA F32 RMSNorm2d with bias is not yet exported by sidecar; use BF16 or weight-only F32"
                                .into(),
                        ));
                    }
                    if let Some(ref wt) = self.weight
                        && wt.dtype != DType::F32
                    {
                        return Err(Error::Config(format!(
                            "CUDA F32 RMSNorm2d requires F32 weight (got {})",
                            wt.dtype
                        )));
                    }
                }
                DType::Fp16 => {}
                dt => {
                    return Err(Error::Unsupported(format!(
                        "CUDA RMSNorm2d requires BF16, FP16, or F32 (got {dt})"
                    )));
                }
            }
            let rms = RMSNorm {
                weight: self.weight.clone(),
                dim: self.channels,
                eps: self.eps,
                zero_center: false,
            };
            return ctx
                .scoped_out([batch, channels, h, w], x.dtype(), |s, out| {
                    let x_c = contiguous(s, x)?;
                    match x_c.dtype() {
                        DType::Bf16 => {
                            let x_nchw = x_c.with_layout(Layout::Nchw);
                            let nhwc = to_layout(s, &x_nchw, Layout::Nhwc)?;
                            let normed = rms.forward(s, &nhwc)?;
                            if let Some(ref b) = self.bias {
                                let cuda = s.engine().cuda_inner()?;
                                let dst_va = cuda.resolve_va(&normed)?;
                                let bias_va = cuda.resolve_va(b.as_tensor())?;
                                let rows = batch * h * w;
                                if cuda
                                    .ops()
                                    .add_bias_bf16(
                                        dst_va,
                                        bias_va,
                                        rows as i64,
                                        channels as i32,
                                        cuda.compute_stream(),
                                    )
                                    .is_err()
                                {
                                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                        Error::Kernel(
                                            "CUDA sidecar missing strassen_add_bias_bf16 for RMSNorm2d"
                                                .into(),
                                        )
                                    })?;
                                    conv_ops.add_bias_bf16(
                                        dst_va,
                                        bias_va,
                                        rows,
                                        channels,
                                        cuda.compute_stream(),
                                    )?;
                                }
                            }
                            let cuda = s.engine().cuda_inner()?;
                            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                Error::Kernel(
                                    "CUDA sidecar missing strassen_conv_vae bundle for RMSNorm2d"
                                        .into(),
                                )
                            })?;
                            conv_ops.nhwc_to_nchw_bf16(
                                cuda.resolve_va(&normed)?,
                                cuda.resolve_va(out)?,
                                batch,
                                channels,
                                h * w,
                                cuda.compute_stream(),
                            )
                        }
                        DType::Fp16 => {
                            let x_nchw = x_c.with_layout(Layout::Nchw);
                            let nhwc = to_layout(s, &x_nchw, Layout::Nhwc)?;
                            let normed = rms.forward(s, &nhwc)?;
                            if let Some(ref b) = self.bias {
                                let b_f16 = if b.dtype == DType::Fp16 {
                                    b.as_tensor().clone()
                                } else {
                                    to_dtype(s, b.as_tensor(), DType::Fp16)?
                                };
                                let cuda = s.engine().cuda_inner()?;
                                let dst_va = cuda.resolve_va(&normed)?;
                                let bias_va = cuda.resolve_va(&b_f16)?;
                                let rows = batch * h * w;
                                if cuda
                                    .ops()
                                    .add_bias_f16(
                                        dst_va,
                                        bias_va,
                                        rows as i64,
                                        channels as i32,
                                        cuda.compute_stream(),
                                    )
                                    .is_err()
                                {
                                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                        Error::Kernel(
                                            "CUDA sidecar missing strassen_add_bias_f16 for RMSNorm2d"
                                                .into(),
                                        )
                                    })?;
                                    conv_ops.add_bias_f16(
                                        dst_va,
                                        bias_va,
                                        rows,
                                        channels,
                                        cuda.compute_stream(),
                                    )?;
                                }
                            }
                            let cuda = s.engine().cuda_inner()?;
                            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                Error::Kernel(
                                    "CUDA sidecar missing strassen_conv_vae bundle for RMSNorm2d"
                                        .into(),
                                )
                            })?;
                            // Pure 2-byte layout transpose (identical bit movement for BF16/FP16).
                            conv_ops.nhwc_to_nchw_bf16(
                                cuda.resolve_va(&normed)?,
                                cuda.resolve_va(out)?,
                                batch,
                                channels,
                                h * w,
                                cuda.compute_stream(),
                            )
                        }
                        DType::F32 => {
                            let nhwc = contiguous(s, &x_c.permute(&[0, 2, 3, 1])?)?;
                            let normed = rms.forward(s, &nhwc)?;
                            let nchw = contiguous(s, &normed.permute(&[0, 3, 1, 2])?)?;
                            copy_into(s, &nchw, out)
                        }
                        dt => Err(Error::Unsupported(format!(
                            "CUDA RMSNorm2d requires BF16, FP16, or F32 (got {dt})"
                        ))),
                    }
                })
                .map(|t| t.with_layout(Layout::Nchw));
        }

        ctx.scoped_out([batch, channels, h, w], x.dtype(), |s, out| {
            let x_c = contiguous(s, x)?;
            let x_vals = s.engine().read_tensor_f32_cpu(&x_c)?;
            let w_vals = match &self.weight {
                Some(wt) => Some(s.engine().read_weight_f32_cpu(wt)?),
                None => None,
            };
            let b_vals = match &self.bias {
                Some(bt) => Some(s.engine().read_weight_f32_cpu(bt)?),
                None => None,
            };
            let hw = h * w;
            let mut res = vec![0.0f32; x_vals.len()];
            for bi in 0..batch {
                let b_base = bi * channels * hw;
                for sp in 0..hw {
                    let mut sum_sq = 0.0f32;
                    for ci in 0..channels {
                        let v = x_vals[b_base + ci * hw + sp];
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0f32 / (sum_sq / (channels as f32) + self.eps).sqrt();
                    for ci in 0..channels {
                        let idx = b_base + ci * hw + sp;
                        let mut v = x_vals[idx] * inv_rms;
                        if let Some(ref wv) = w_vals {
                            v *= wv[ci];
                        }
                        if let Some(ref bv) = b_vals {
                            v += bv[ci];
                        }
                        res[idx] = v;
                    }
                }
            }
            s.engine().write_tensor_f32_cpu(out, &res)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }
}

/// Layer Normalization (`[..., dim] -> [..., dim]`), supporting optional affine parameters and
/// fused AdaLN modulation (`forward_adaln`).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Option<WeightTensor>,
    pub bias: Option<WeightTensor>,
    pub dim: usize,
    pub eps: f32,
    pub affine: bool,
}

impl LayerNorm {
    /// Construct a weight-free (non-affine) `LayerNorm` (used in FLUX.2 / Qwen / DiT AdaLN).
    pub fn no_affine(dim: usize, eps: f32) -> Self {
        Self {
            weight: None,
            bias: None,
            dim,
            eps,
            affine: false,
        }
    }

    /// Standard LayerNorm: `out = LayerNorm(x, eps) * weight? + bias?`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_impl(ctx, x, None, None)
    }

    /// Standard LayerNorm written directly into contiguous caller-supplied `out`.
    pub fn forward_into(&self, ctx: &StepCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        self.forward_impl_into(ctx, x, None, None, out)
    }

    /// Fused LayerNorm + AdaLN modulation:
    /// `out = (LayerNorm(x, eps) * weight? + bias?) * (1 + scale) + shift`.
    ///
    /// Supports broadcast `[D]`, `[1, D]`, per-frame `[F, D]`, and per-token `[S, D]`.
    pub fn forward_adaln(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
    ) -> Result<Tensor> {
        self.forward_impl(ctx, x, Some(shift), Some(scale))
    }

    /// Fused LayerNorm + AdaLN modulation written directly into contiguous caller-supplied `out`.
    pub fn forward_adaln_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_impl_into(ctx, x, Some(shift), Some(scale), out)
    }

    /// Fused LayerNorm + AdaLN modulation with optional `shift` (zero-shift scale-only AdaLN
    /// such as Qwen-Image-2 `LayerNorm(x) * (1 + scale)` avoids allocating a dummy zero buffer).
    pub fn forward_adaln_opt(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: &Tensor,
    ) -> Result<Tensor> {
        self.forward_impl(ctx, x, shift, Some(scale))
    }

    /// Fused LayerNorm + AdaLN modulation with optional `shift`, written directly into
    /// contiguous caller-supplied `out`.
    pub fn forward_adaln_opt_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_impl_into(ctx, x, shift, Some(scale), out)
    }

    fn forward_impl(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config("LayerNorm requires rank >= 1".into()));
        }
        let cols = x.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "LayerNorm last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        let mut out = ctx.alloc(x.dim_vec(), x.dtype())?;
        self.forward_impl_into(ctx, x, shift, scale, &mut out)?;
        Ok(out)
    }

    fn forward_impl_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: Option<&Tensor>,
        scale: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        x.validate_live()?;
        out.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config("LayerNorm requires rank >= 1".into()));
        }
        let cols = x.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "LayerNorm last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        if out.shape() != x.shape() {
            return Err(Error::Config(format!(
                "LayerNorm output shape {:?} != input shape {:?}",
                out.shape(),
                x.shape()
            )));
        }
        if out.dtype() != x.dtype() {
            return Err(Error::Config(format!(
                "LayerNorm output dtype {} != input dtype {}",
                out.dtype(),
                x.dtype()
            )));
        }
        if !out.is_contiguous() {
            return Err(Error::Config(
                "LayerNorm output tensor must be contiguous".into(),
            ));
        }

        ctx.scope(|s| {
            let x_c = contiguous(s, x)?;
            let rows = x_c.numel() / cols;

            let (shift_rows, rows_per_shift) = match shift {
                Some(sh) => {
                    sh.validate_live()?;
                    resolve_rows_per_mod("LayerNorm::forward_adaln(shift)", rows, cols, sh)?
                }
                None => (0, rows.max(1) as i64),
            };
            let (scale_rows, rows_per_scale) = match scale {
                Some(sc) => {
                    sc.validate_live()?;
                    resolve_rows_per_mod("LayerNorm::forward_adaln(scale)", rows, cols, sc)?
                }
                None => (0, rows.max(1) as i64),
            };
            if shift.is_some() && scale.is_some() && rows_per_shift != rows_per_scale {
                return Err(Error::Config(format!(
                    "LayerNorm::forward_adaln shift rows ({shift_rows}) != scale rows ({scale_rows})"
                )));
            }
            let rows_per_mod = if shift.is_some() {
                rows_per_shift
            } else {
                rows_per_scale
            };
            s.note_op_writes(&[out]);

            #[cfg(feature = "metal")]
            if s.engine().is_metal() {
                let dt = MetalDType::from_dtype(x_c.dtype())?;
                let sh_c = match shift {
                    Some(sh) => Some(to_dtype(s, sh, x_c.dtype())?),
                    None => None,
                };
                let sc_c = match scale {
                    Some(sc) => Some(to_dtype(s, sc, x_c.dtype())?),
                    None => None,
                };
                let metal = s.engine().metal_inner()?;
                let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
                let (o_buf, o_off) = metal.resolve_tensor_mut(out)?;
                let w_res = match &self.weight {
                    Some(w) => {
                        let w_dt = MetalDType::from_dtype(w.dtype)?;
                        let (b, o) = metal.resolve_tensor(w.as_tensor())?;
                        Some((b, o, w_dt))
                    }
                    None => None,
                };
                let b_res = match &self.bias {
                    Some(b) => {
                        let b_dt = MetalDType::from_dtype(b.dtype)?;
                        let (buf, o) = metal.resolve_tensor(b.as_tensor())?;
                        Some((buf, o, b_dt))
                    }
                    None => None,
                };
                let sh_res = match &sh_c {
                    Some(sh) => Some(metal.resolve_tensor(sh)?),
                    None => None,
                };
                let sc_res = match &sc_c {
                    Some(sc) => Some(metal.resolve_tensor(sc)?),
                    None => None,
                };
                let mod_rows = if shift.is_some() { shift_rows } else { scale_rows };
                metal.ctx().layer_norm(
                    MetalBufSlice::new(&x_buf, x_off),
                    w_res
                        .as_ref()
                        .map(|(b, o, w_dt)| (MetalBufSlice::new(b, *o), *w_dt)),
                    b_res
                        .as_ref()
                        .map(|(b, o, b_dt)| (MetalBufSlice::new(b, *o), *b_dt)),
                    sh_res.as_ref().map(|(b, o)| MetalBufSlice::new(b, *o)),
                    sc_res.as_ref().map(|(b, o)| MetalBufSlice::new(b, *o)),
                    MetalBufSlice::new(&o_buf, o_off),
                    rows,
                    cols,
                    mod_rows,
                    rows_per_mod.max(1) as usize,
                    self.eps,
                    dt,
                )?;
                return Ok(());
            }

            #[cfg(feature = "cuda")]
            if s.engine().is_cuda() {
                if x_c.dtype() == DType::F32 {
                    if shift.is_some() || scale.is_some() {
                        return Err(Error::Unsupported(
                            "CUDA LayerNorm with AdaLN shift/scale currently requires BF16".into(),
                        ));
                    }
                    let cuda = s.engine().cuda_inner()?;
                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                        Error::Kernel(
                            "CUDA sidecar missing strassen_conv_vae bundle for FP32 LayerNorm"
                                .into(),
                        )
                    })?;
                    let x_va = cuda.resolve_va(&x_c)?;
                    let out_va = cuda.resolve_va(out)?;
                    let w_va = match &self.weight {
                        Some(w) => {
                            if w.dtype != DType::F32 {
                                return Err(Error::Config(format!(
                                    "CUDA FP32 LayerNorm weight dtype mismatch: expected F32, got {}",
                                    w.dtype
                                )));
                            }
                            Some(cuda.resolve_va(w.as_tensor())?)
                        }
                        None => None,
                    };
                    let b_va = match &self.bias {
                        Some(b) => {
                            if b.dtype != DType::F32 {
                                return Err(Error::Config(format!(
                                    "CUDA FP32 LayerNorm bias dtype mismatch: expected F32, got {}",
                                    b.dtype
                                )));
                            }
                            Some(cuda.resolve_va(b.as_tensor())?)
                        }
                        None => None,
                    };
                    conv_ops.layer_norm_affine_f32(
                        x_va,
                        w_va,
                        b_va,
                        out_va,
                        rows,
                        cols,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                    return Ok(());
                }
                if x_c.dtype() == DType::Fp16 {
                    let cuda = s.engine().cuda_inner()?;
                    let w_f16 = match &self.weight {
                        Some(w) if w.dtype == DType::Fp16 => Some(w.as_tensor().clone()),
                        Some(w) => Some(to_dtype(s, w.as_tensor(), DType::Fp16)?),
                        None => None,
                    };
                    let b_f16 = match &self.bias {
                        Some(b) if b.dtype == DType::Fp16 => Some(b.as_tensor().clone()),
                        Some(b) => Some(to_dtype(s, b.as_tensor(), DType::Fp16)?),
                        None => None,
                    };
                    let sh_c = match shift {
                        Some(sh) => {
                            let c = contiguous(s, sh)?;
                            if c.dtype() == DType::Fp16 {
                                Some(c)
                            } else {
                                Some(to_dtype(s, &c, DType::Fp16)?)
                            }
                        }
                        None => None,
                    };
                    let sc_c = match scale {
                        Some(sc) => {
                            let c = contiguous(s, sc)?;
                            if c.dtype() == DType::Fp16 {
                                Some(c)
                            } else {
                                Some(to_dtype(s, &c, DType::Fp16)?)
                            }
                        }
                        None => None,
                    };
                    // Resolve all VAs strictly AFTER `w_f16`/`b_f16`/`sh_c`/`sc_c` allocations!
                    let x_va = cuda.resolve_va(&x_c)?;
                    let out_va = cuda.resolve_va(out)?;
                    let w_va = match &w_f16 {
                        Some(w) => Some(cuda.resolve_va(w)?),
                        None => None,
                    };
                    let b_va = match &b_f16 {
                        Some(b) => Some(cuda.resolve_va(b)?),
                        None => None,
                    };
                    let sh_va = match &sh_c {
                        Some(sh) => Some(cuda.resolve_va(sh)?),
                        None => None,
                    };
                    let sc_va = match &sc_c {
                        Some(sc) => Some(cuda.resolve_va(sc)?),
                        None => None,
                    };
                    if sh_va.is_none()
                        && sc_va.is_none()
                        && !cuda.ops().has_fused_adaln_layernorm_f16()
                        && let Some(conv_ops) = cuda.conv_vae_ops()
                    {
                        conv_ops.layer_norm_affine_f16(
                            x_va,
                            w_va,
                            b_va,
                            out_va,
                            rows,
                            cols,
                            self.eps,
                            cuda.compute_stream(),
                        )?;
                        return Ok(());
                    }
                    cuda.ops().fused_adaln_layernorm_f16(
                        out_va,
                        x_va,
                        w_va,
                        b_va,
                        sh_va,
                        sc_va,
                        rows as i64,
                        cols as i32,
                        rows_per_mod,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                    return Ok(());
                }
                if x_c.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA LayerNorm currently requires BF16, FP16, or F32 (got {})",
                        x_c.dtype()
                    )));
                }
                let cuda = s.engine().cuda_inner()?;
                let sh_c = match shift {
                    Some(sh) => Some(contiguous(s, sh)?),
                    None => None,
                };
                let sc_c = match scale {
                    Some(sc) => Some(contiguous(s, sc)?),
                    None => None,
                };
                // Resolve `x_va` and `out_va` strictly AFTER `sh_c`/`sc_c` contiguous allocations!
                let x_va = cuda.resolve_va(&x_c)?;
                let out_va = cuda.resolve_va(out)?;
                let w_va = match &self.weight {
                    Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                    None => None,
                };
                let b_va = match &self.bias {
                    Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
                    None => None,
                };
                let sh_va = match &sh_c {
                    Some(sh) => Some(cuda.resolve_va(sh)?),
                    None => None,
                };
                let sc_va = match &sc_c {
                    Some(sc) => Some(cuda.resolve_va(sc)?),
                    None => None,
                };
                if sh_va.is_none()
                    && sc_va.is_none()
                    && !cuda.ops().has_fused_adaln_layernorm()
                    && let Some(conv_ops) = cuda.conv_vae_ops()
                {
                    conv_ops.layer_norm_affine_bf16(
                        x_va,
                        w_va,
                        b_va,
                        out_va,
                        rows,
                        cols,
                        self.eps,
                        cuda.compute_stream(),
                    )?;
                    return Ok(());
                }
                // Always use Cozy's canonical exact IEEE-754 AdaLN LayerNorm kernel (`cr-414`).
                cuda.ops().fused_adaln_layernorm_bf16(
                    out_va,
                    x_va,
                    w_va,
                    b_va,
                    sh_va,
                    sc_va,
                    rows as i64,
                    cols as i32,
                    rows_per_mod,
                    self.eps,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }

            let x_vals = s.engine().read_tensor_f32_cpu(&x_c)?;
            let w_vals = match &self.weight {
                Some(w) => Some(s.engine().read_weight_f32_cpu(w)?),
                None => None,
            };
            let b_vals = match &self.bias {
                Some(b) => Some(s.engine().read_weight_f32_cpu(b)?),
                None => None,
            };
            let sh_vals = match shift {
                Some(sh) => Some(s.engine().read_tensor_f32_cpu(sh)?),
                None => None,
            };
            let sc_vals = match scale {
                Some(sc) => Some(s.engine().read_tensor_f32_cpu(sc)?),
                None => None,
            };
            let rpm = rows_per_mod.max(1) as usize;
            let mut res = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row = &x_vals[r * cols..(r + 1) * cols];
                let mean = row.iter().copied().sum::<f32>() / (cols as f32);
                let var = row
                    .iter()
                    .map(|&v| {
                        let d = v - mean;
                        d * d
                    })
                    .sum::<f32>()
                    / (cols as f32);
                let inv_std = 1.0f32 / (var + self.eps).sqrt();
                let mr_sh = if shift_rows > 0 {
                    (r / rpm).min(shift_rows - 1)
                } else {
                    0
                };
                let mr_sc = if scale_rows > 0 {
                    (r / rpm).min(scale_rows - 1)
                } else {
                    0
                };
                for c in 0..cols {
                    let mut v = (row[c] - mean) * inv_std;
                    if let Some(ref w) = w_vals {
                        v *= w[c];
                    }
                    if let Some(ref b) = b_vals {
                        v += b[c];
                    }
                    if let Some(ref sc) = sc_vals {
                        v *= 1.0 + sc[mr_sc * cols + c];
                    }
                    if let Some(ref sh) = sh_vals {
                        v += sh[mr_sh * cols + c];
                    }
                    res[r * cols + c] = v;
                }
            }
            s.engine().write_tensor_f32_cpu(out, &res)
        })
    }
}

/// Group Normalization over `[N, C, H, W]` or `[N, C, L]` with fused SiLU (`forward_silu`) and
/// time-isolated 5D video VAE support (`forward_time_isolated`).
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub weight: WeightTensor,
    pub bias: WeightTensor,
    pub groups: usize,
    pub channels: usize,
    pub eps: f32,
}

impl GroupNorm {
    /// Standard GroupNorm on `[N, C, ...]` (rank >= 3).
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_inner(ctx, x, false)
    }

    /// Fused GroupNorm + SiLU activation (SDXL / FLUX.2 VAE ResNet blocks).
    pub fn forward_silu(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_inner(ctx, x, true)
    }

    /// Whether the active CUDA sidecar can serve `comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`
    /// (`strassen_ck_group_norm_pad3d`) for this [`GroupNorm`] layer and activation `dtype`.
    #[inline]
    pub fn can_use_ck_group_norm_pad3d(&self, ctx: &StepCtx, dtype: DType) -> bool {
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda()
            && matches!(dtype, DType::Fp16 | DType::Bf16)
            && self.channels > 0
            && self.channels.is_multiple_of(8)
            && self.channels <= 2048
            && self.groups > 0
            && self.groups <= 1024
            && self.channels.is_multiple_of(self.groups)
            && let Ok(cuda) = ctx.engine().cuda_inner()
        {
            return cuda.ops().has_ck_group_norm_pad3d();
        }
        let _ = (ctx, dtype);
        false
    }

    /// Fused per-frame (time-isolated) 3D GroupNorm + optional SiLU + causal 3D padding
    /// (`comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu` on CUDA, with exact fallback).
    ///
    /// Accepts 5D input `x` in EITHER NCDHW (`[B, C, T, H, W]`, `Layout::Contiguous | Layout::Nchw`)
    /// OR NDHWC (`[B, T, H, W, C]`, `Layout::Nhwc`).
    ///
    /// - Temporal front padding `pad_t_left` is always zero-filled (matching `H3CausalConv3d` and
    ///   `comfy-kitchen` #167).
    /// - Spatial padding `spatial_pad = (pad_l, pad_r, pad_t, pad_b)` uses zero fill when
    ///   `zero_pad == true`, or reflect fill when `zero_pad == false`.
    /// - When the CUDA `ck_group_norm_pad3d` fast path fires, returns **NDHWC** (`Layout::Nhwc`)
    ///   `[B, T + pad_t_left, H + pad_t + pad_b, W + pad_l + pad_r, C]` ready for direct zero-copy
    ///   NDHWC `Conv3d` / `conv8_3d`. On fallback (CPU / Metal / F32 / older sidecar / unsupported
    ///   dims), returns NCDHW (`Layout::Contiguous`) `[B, C, T + pad_t_left, H + pad_t + pad_b, W + pad_l + pad_r]`.
    pub fn forward_silu_causal_pad3d(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        pad_t_left: usize,
        spatial_pad: (usize, usize, usize, usize),
        apply_silu: bool,
        zero_pad: bool,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 5 {
            return Err(Error::Config(format!(
                "GroupNorm::forward_silu_causal_pad3d expects 5D [B, C, T, H, W] or NDHWC [B, T, H, W, C], got {:?}",
                x.shape()
            )));
        }
        let is_ndhwc = x.layout() == Layout::Nhwc;
        let (b, c, t, h, w) = if is_ndhwc {
            (x.dim(0)?, x.dim(4)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        } else {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?)
        };
        if c != self.channels {
            return Err(Error::Config(format!(
                "GroupNorm channels {c} != configured {}",
                self.channels
            )));
        }
        if self.groups == 0 || !c.is_multiple_of(self.groups) {
            return Err(Error::Config(format!(
                "GroupNorm channels {c} not divisible by groups {}",
                self.groups
            )));
        }
        let (pad_l, pad_r, pad_t, pad_b) = spatial_pad;
        if !zero_pad && (pad_l >= w || pad_r >= w || pad_t >= h || pad_b >= h) {
            return Err(Error::Config(format!(
                "GroupNorm::forward_silu_causal_pad3d reflect pad {spatial_pad:?} must be strictly less than spatial dims (H={h}, W={w})"
            )));
        }
        let t_out = t + pad_t_left;
        let h_out = h + pad_t + pad_b;
        let w_out = w + pad_l + pad_r;

        #[cfg(feature = "cuda")]
        if self.can_use_ck_group_norm_pad3d(ctx, x.dtype())
            && b > 0
            && t > 0
            && h > 0
            && w > 0
            && (b as i64) * (t_out as i64) <= 65_535
            && let (
                Ok(b_i),
                Ok(c_i),
                Ok(t_i),
                Ok(h_i),
                Ok(w_i),
                Ok(g_i),
                Ok(pl_i),
                Ok(pr_i),
                Ok(pt_i),
                Ok(pb_i),
                Ok(pf_i),
            ) = (
                i32::try_from(b),
                i32::try_from(c),
                i32::try_from(t),
                i32::try_from(h),
                i32::try_from(w),
                i32::try_from(self.groups),
                i32::try_from(pad_l),
                i32::try_from(pad_r),
                i32::try_from(pad_t),
                i32::try_from(pad_b),
                i32::try_from(pad_t_left),
            )
        {
            let cuda = ctx.engine().cuda_inner()?;
            let ws_bytes =
                cuda.ops()
                    .ck_group_norm_pad3d_workspace_bytes(b_i, c_i, t_i, h_i, w_i, g_i)?;
            let row_stride: i64 = if is_ndhwc { (w * c) as i64 } else { -(t as i64) };
            let dtype_code: i32 = if x.dtype() == DType::Fp16 { 1 } else { 2 };

            return ctx
                .scoped_out([b, t_out, h_out, w_out, c], x.dtype(), |s, out| {
                    // Allocate every scratch buffer strictly BEFORE resolving any CUDA VA.
                    let x_c = contiguous(s, x)?;
                    let ws = s.alloc([ws_bytes.max(128)], DType::U8)?;
                    let gamma = if self.weight.dtype == x_c.dtype() {
                        self.weight.as_tensor().clone()
                    } else {
                        to_dtype(s, self.weight.as_tensor(), x_c.dtype())?
                    };
                    let beta = if self.bias.dtype == x_c.dtype() {
                        self.bias.as_tensor().clone()
                    } else {
                        to_dtype(s, self.bias.as_tensor(), x_c.dtype())?
                    };

                    let x_va = cuda.resolve_va(&x_c)?;
                    let gamma_va = cuda.resolve_va(&gamma)?;
                    let beta_va = cuda.resolve_va(&beta)?;
                    let out_va = cuda.resolve_va(out)?;
                    let ws_va = cuda.resolve_va(&ws)?;
                    cuda.ops().ck_group_norm_pad3d(
                        x_va,
                        Some(gamma_va),
                        Some(beta_va),
                        out_va,
                        Some(ws_va),
                        ws_bytes,
                        None,
                        b_i,
                        c_i,
                        t_i,
                        h_i,
                        w_i,
                        g_i,
                        self.eps,
                        pl_i,
                        pr_i,
                        pt_i,
                        pb_i,
                        pf_i,
                        apply_silu,
                        zero_pad,
                        row_stride,
                        dtype_code,
                        cuda.compute_stream(),
                    )
                })
                .map(|t| t.with_layout(Layout::Nhwc));
        }

        // Exact fallback: time-isolated GroupNorm (+ optional SiLU) + causal 3D pad in NCDHW.
        ctx.scoped_out([b, c, t_out, h_out, w_out], x.dtype(), |s, out| {
            let x_ncdhw = if is_ndhwc {
                to_layout(s, x, Layout::Nchw)?.with_layout(Layout::Contiguous)
            } else {
                x.clone()
            };
            let normed = self.forward_time_isolated(s, &x_ncdhw, apply_silu)?;
            let needs_pad =
                pad_t_left > 0 || pad_l > 0 || pad_r > 0 || pad_t > 0 || pad_b > 0;
            if !needs_pad {
                return copy_into(s, &normed, out);
            }
            if !zero_pad {
                let padded = causal_pad3d(s, &normed, pad_t_left, spatial_pad)?;
                return copy_into(s, &padded, out);
            }
            // Exact zero-fill causal + spatial padding fallback.
            #[cfg(feature = "cuda")]
            if s.engine().is_cuda() {
                let cuda = s.engine().cuda_inner()?;
                let normed_c = contiguous(s, &normed)?;
                let out_va = cuda.resolve_va(out)?;
                let src_va = cuda.resolve_va(&normed_c)?;
                cuda.memset_d8_async(out_va, 0, out.byte_len())?;
                let eb = out.dtype().byte_size();
                let row_bytes = w * eb;
                let dst_row_pitch = w_out * eb;
                let src_plane_bytes = h * row_bytes;
                let dst_plane_bytes = h_out * dst_row_pitch;
                let src_ct_stride = t * src_plane_bytes;
                let dst_ct_stride = t_out * dst_plane_bytes;
                for bi in 0..b {
                    for ci in 0..c {
                        let bc = bi * c + ci;
                        for ti in 0..t {
                            let s_off = (bc * src_ct_stride + ti * src_plane_bytes) as u64;
                            let d_off = (bc * dst_ct_stride
                                + (ti + pad_t_left) * dst_plane_bytes
                                + pad_t * dst_row_pitch) as u64;
                            cuda.memcpy_2d_dtod_async(
                                out_va + d_off,
                                dst_row_pitch,
                                pad_l * eb,
                                src_va + s_off,
                                row_bytes,
                                0,
                                row_bytes,
                                h,
                            )?;
                        }
                    }
                }
                return Ok(());
            }
            let normed_c = contiguous(s, &normed)?;
            let vals = s.engine().read_tensor_f32_cpu(&normed_c)?;
            let mut res = vec![0.0f32; b * c * t_out * h_out * w_out];
            for bi in 0..b {
                for ci in 0..c {
                    let bc = bi * c + ci;
                    for ti in 0..t {
                        let ot = ti + pad_t_left;
                        for hi in 0..h {
                            let oh = hi + pad_t;
                            let src_row = ((bc * t + ti) * h + hi) * w;
                            let dst_row = ((bc * t_out + ot) * h_out + oh) * w_out + pad_l;
                            res[dst_row..dst_row + w].copy_from_slice(&vals[src_row..src_row + w]);
                        }
                    }
                }
            }
            s.engine().write_tensor_f32_cpu(out, &res)
        })
    }

    /// Time-isolated GroupNorm on 5D video latents `[B, C, T, H, W]`:
    /// folds `T` into `B` (`[B*T, C, H, W]`) so normalization statistics are computed strictly
    /// per-frame with zero temporal leakage across frames (critical for causal 3D Video VAEs!).
    pub fn forward_time_isolated(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        apply_silu: bool,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 5 {
            return Err(Error::Config(format!(
                "GroupNorm::forward_time_isolated expects 5D [B, C, T, H, W], got {:?}",
                x.shape()
            )));
        }
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        if c != self.channels {
            return Err(Error::Config(format!(
                "GroupNorm channels {c} != configured {}",
                self.channels
            )));
        }
        ctx.scoped_out([b, c, t, h, w], x.dtype(), |s, out| {
            #[cfg(feature = "cuda")]
            if s.engine().is_cuda() {
                let x_c = contiguous(s, x)?;
                let cuda = s.engine().cuda_inner()?;
                let eb = x_c.dtype().byte_size();
                let hw_bytes = h * w * eb;
                let thw_bytes = t * hw_bytes;
                let c_thw_bytes = c * thw_bytes;
                let c_hw_bytes = c * hw_bytes;

                let folded = s.alloc([b * t, c, h, w], x_c.dtype())?;
                let x_va = cuda.resolve_va(&x_c)?;
                let folded_va = cuda.resolve_va(&folded)?;

                // Transpose [B, C, T, H, W] -> [B*T, C, H, W] via lock-free 2D D2D copies!
                for bi in 0..b {
                    let b_src = x_va + (bi * c_thw_bytes) as u64;
                    for ti in 0..t {
                        let dst_frame = folded_va + ((bi * t + ti) * c_hw_bytes) as u64;
                        cuda.memcpy_2d_dtod_async(
                            dst_frame,
                            hw_bytes,
                            0,
                            b_src,
                            thw_bytes,
                            ti * hw_bytes,
                            hw_bytes,
                            c,
                        )?;
                    }
                }

                let normed = self.forward_inner(s, &folded, apply_silu)?;
                let normed_va = cuda.resolve_va(&normed)?;
                let out_va = cuda.resolve_va(out)?;

                // Transpose back [B*T, C, H, W] -> [B, C, T, H, W] via lock-free 2D D2D copies!
                for bi in 0..b {
                    let b_dst = out_va + (bi * c_thw_bytes) as u64;
                    for ti in 0..t {
                        let src_frame = normed_va + ((bi * t + ti) * c_hw_bytes) as u64;
                        cuda.memcpy_2d_dtod_async(
                            b_dst,
                            thw_bytes,
                            ti * hw_bytes,
                            src_frame,
                            hw_bytes,
                            0,
                            hw_bytes,
                            c,
                        )?;
                    }
                }
                return Ok(());
            }

            // CPU path: [B, C, T, H, W] -> [B, T, C, H, W] -> [B*T, C, H, W]
            let btchw = x.permute(&[0, 2, 1, 3, 4])?.contiguous(s)?;
            let folded = btchw.view([b * t, c, h, w])?;
            let normed = self.forward_inner(s, &folded, apply_silu)?;
            let restored = normed.view([b, t, c, h, w])?.permute(&[0, 2, 1, 3, 4])?;
            let restored_c = contiguous(s, &restored)?;
            let vals = s.engine().read_tensor_f32_cpu(&restored_c)?;
            s.engine().write_tensor_f32_cpu(out, &vals)
        })
    }

    fn forward_inner(&self, ctx: &StepCtx, x: &Tensor, apply_silu: bool) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() < 3 {
            return Err(Error::Config(format!(
                "GroupNorm expects rank >= 3 [N, C, ...] or 4D NHWC [N, H, W, C], got {:?}",
                x.shape()
            )));
        }
        let is_nhwc = x.layout() == Layout::Nhwc;
        if is_nhwc && x.ndim() != 4 {
            return Err(Error::Config(format!(
                "GroupNorm NHWC expects 4D [N, H, W, C], got {:?}",
                x.shape()
            )));
        }
        let batch = x.dim(0)?;
        let channels = if is_nhwc { x.dim(3)? } else { x.dim(1)? };
        if channels != self.channels {
            return Err(Error::Config(format!(
                "GroupNorm channels {channels} != configured {}",
                self.channels
            )));
        }
        if self.groups == 0 || !channels.is_multiple_of(self.groups) {
            return Err(Error::Config(format!(
                "GroupNorm channels {channels} not divisible by groups {}",
                self.groups
            )));
        }
        let hw: usize = if is_nhwc {
            x.dim(1)? * x.dim(2)?
        } else {
            x.shape()[2..].iter().copied().product()
        };
        ctx.note_op_writes_untracked("group_norm");

        if is_nhwc {
            #[cfg(feature = "metal")]
            if ctx.engine().is_metal() {
                let (h, w) = (x.dim(1)?, x.dim(2)?);
                let dt = MetalDType::from_dtype(x.dtype())?;
                let w_dt = MetalDType::from_dtype(self.weight.dtype)?;
                let b_dt = MetalDType::from_dtype(self.bias.dtype)?;
                return ctx
                    .scoped_out([batch, h, w, channels], x.dtype(), |s, out| {
                        let x_c = contiguous(s, x)?;
                        let tmp_nchw = s.alloc([batch, channels, h, w], x.dtype())?;
                        let tmp_norm = s.alloc([batch, channels, h, w], x.dtype())?;
                        let metal = s.engine().metal_inner()?;
                        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
                        let (nchw_buf, nchw_off) = metal.resolve_tensor_mut(&tmp_nchw)?;
                        let (norm_buf, norm_off) = metal.resolve_tensor_mut(&tmp_norm)?;
                        let (w_buf, w_off) = metal.resolve_tensor(self.weight.as_tensor())?;
                        let (b_buf, b_off) = metal.resolve_tensor(self.bias.as_tensor())?;
                        let (o_buf, o_off) = metal.resolve_tensor_mut(out)?;
                        metal.ctx().nhwc_to_nchw(
                            MetalBufSlice::new(&x_buf, x_off),
                            MetalBufSlice::new(&nchw_buf, nchw_off),
                            batch,
                            channels,
                            h,
                            w,
                            dt,
                        )?;
                        metal.ctx().group_norm(
                            MetalBufSlice::new(&nchw_buf, nchw_off),
                            Some((MetalBufSlice::new(&w_buf, w_off), w_dt)),
                            Some((MetalBufSlice::new(&b_buf, b_off), b_dt)),
                            MetalBufSlice::new(&norm_buf, norm_off),
                            batch,
                            channels,
                            self.groups,
                            hw,
                            apply_silu,
                            self.eps,
                            dt,
                        )?;
                        metal.ctx().nchw_to_nhwc(
                            MetalBufSlice::new(&norm_buf, norm_off),
                            MetalBufSlice::new(&o_buf, o_off),
                            batch,
                            channels,
                            h,
                            w,
                            dt,
                        )
                    })
                    .map(|t| t.with_layout(Layout::Nhwc));
            }

            #[cfg(feature = "cuda")]
            if ctx.engine().is_cuda() {
                let (h, w) = (x.dim(1)?, x.dim(2)?);
                let dt = x.dtype();
                if dt != DType::Bf16 && dt != DType::Fp16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA GroupNorm currently requires BF16 or FP16 (got {dt})"
                    )));
                }
                if self.can_use_ck_group_norm_pad3d(ctx, dt)
                    && batch > 0
                    && h > 0
                    && w > 0
                    && (batch as i64) <= 65_535
                    && let (Ok(b_i), Ok(c_i), Ok(h_i), Ok(w_i), Ok(g_i)) = (
                        i32::try_from(batch),
                        i32::try_from(channels),
                        i32::try_from(h),
                        i32::try_from(w),
                        i32::try_from(self.groups),
                    )
                {
                    let cuda = ctx.engine().cuda_inner()?;
                    let ws_bytes = cuda
                        .ops()
                        .ck_group_norm_pad3d_workspace_bytes(b_i, c_i, 1, h_i, w_i, g_i)?;
                    let row_stride = i64::from(w_i) * i64::from(c_i);
                    let dtype_code: i32 = if dt == DType::Fp16 { 1 } else { 2 };
                    return ctx
                        .scoped_out([batch, h, w, channels], dt, |s, out| {
                            // Allocate every scratch buffer strictly BEFORE resolving any CUDA VA.
                            let x_c = contiguous(s, x)?;
                            let ws = s.alloc([ws_bytes.max(128)], DType::U8)?;
                            let gamma = if self.weight.dtype == dt {
                                self.weight.as_tensor().clone()
                            } else {
                                to_dtype(s, self.weight.as_tensor(), dt)?
                            };
                            let beta = if self.bias.dtype == dt {
                                self.bias.as_tensor().clone()
                            } else {
                                to_dtype(s, self.bias.as_tensor(), dt)?
                            };
                            let x_va = cuda.resolve_va(&x_c)?;
                            let gamma_va = cuda.resolve_va(&gamma)?;
                            let beta_va = cuda.resolve_va(&beta)?;
                            let out_va = cuda.resolve_va(out)?;
                            let ws_va = cuda.resolve_va(&ws)?;
                            cuda.ops().ck_group_norm_pad3d(
                                x_va,
                                Some(gamma_va),
                                Some(beta_va),
                                out_va,
                                Some(ws_va),
                                ws_bytes,
                                None,
                                b_i,
                                c_i,
                                1,
                                h_i,
                                w_i,
                                g_i,
                                self.eps,
                                0,
                                0,
                                0,
                                0,
                                0,
                                apply_silu,
                                true,
                                row_stride,
                                dtype_code,
                                cuda.compute_stream(),
                            )
                        })
                        .map(|t| t.with_layout(Layout::Nhwc));
                }
                return ctx
                    .scoped_out([batch, h, w, channels], dt, |s, out| {
                        let x_c = contiguous(s, x)?;
                        let tmp_nchw = s.alloc([batch, channels, h, w], dt)?;
                        let tmp_norm = s.alloc([batch, channels, h, w], dt)?;
                        let w_t = if self.weight.dtype == dt {
                            self.weight.as_tensor().clone()
                        } else {
                            to_dtype(s, self.weight.as_tensor(), dt)?
                        };
                        let b_t = if self.bias.dtype == dt {
                            self.bias.as_tensor().clone()
                        } else {
                            to_dtype(s, self.bias.as_tensor(), dt)?
                        };
                        let cuda = s.engine().cuda_inner()?;
                        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                            Error::Kernel(
                                "CUDA sidecar missing strassen_conv_vae bundle for GroupNorm"
                                    .into(),
                            )
                        })?;
                        // Resolve all VAs strictly AFTER scratch allocations!
                        let x_va = cuda.resolve_va(&x_c)?;
                        let nchw_va = cuda.resolve_va(&tmp_nchw)?;
                        let norm_va = cuda.resolve_va(&tmp_norm)?;
                        let w_va = cuda.resolve_va(&w_t)?;
                        let b_va = cuda.resolve_va(&b_t)?;
                        let out_va = cuda.resolve_va(out)?;
                        let stream = cuda.compute_stream();
                        // Pure 2-byte layout transpose (identical bit movement for BF16/FP16).
                        conv_ops.nhwc_to_nchw_bf16(x_va, nchw_va, batch, channels, hw, stream)?;
                        if dt == DType::Fp16 {
                            conv_ops.group_norm_f16(
                                nchw_va,
                                Some(w_va),
                                Some(b_va),
                                norm_va,
                                batch,
                                channels,
                                hw,
                                self.groups,
                                self.eps,
                                apply_silu,
                                stream,
                            )?;
                        } else {
                            conv_ops.group_norm_bf16(
                                nchw_va,
                                Some(w_va),
                                Some(b_va),
                                norm_va,
                                batch,
                                channels,
                                hw,
                                self.groups,
                                self.eps,
                                apply_silu,
                                stream,
                            )?;
                        }
                        conv_ops.nchw_to_nhwc_bf16(norm_va, out_va, batch, channels, hw, stream)
                    })
                    .map(|t| t.with_layout(Layout::Nhwc));
            }

            let x_c = contiguous(ctx, x)?;
            let out = ctx.alloc_like(&x_c)?.with_layout(Layout::Nhwc);
            let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
            let w_vals = ctx.engine().read_weight_f32_cpu(&self.weight)?;
            let b_vals = ctx.engine().read_weight_f32_cpu(&self.bias)?;
            let c_per_g = channels / self.groups;
            let group_size = c_per_g * hw;
            let mut res = vec![0.0f32; x_vals.len()];
            for n in 0..batch {
                let n_base = n * hw * channels;
                for g in 0..self.groups {
                    let c_start = g * c_per_g;
                    let mut sum = 0.0f32;
                    for i in 0..hw {
                        let px = n_base + i * channels + c_start;
                        for dc in 0..c_per_g {
                            sum += x_vals[px + dc];
                        }
                    }
                    let mean = sum / (group_size.max(1) as f32);
                    let mut var_sum = 0.0f32;
                    for i in 0..hw {
                        let px = n_base + i * channels + c_start;
                        for dc in 0..c_per_g {
                            let d = x_vals[px + dc] - mean;
                            var_sum += d * d;
                        }
                    }
                    let inv_std = 1.0f32 / (var_sum / (group_size.max(1) as f32) + self.eps).sqrt();
                    for i in 0..hw {
                        let px = n_base + i * channels + c_start;
                        for dc in 0..c_per_g {
                            let c = c_start + dc;
                            let mut v = (x_vals[px + dc] - mean) * inv_std * w_vals[c] + b_vals[c];
                            if apply_silu {
                                v = v / (1.0 + (-v).exp());
                            }
                            res[px + dc] = v;
                        }
                    }
                }
            }
            ctx.engine().write_tensor_f32_cpu(&out, &res)?;
            return Ok(out);
        }

        let x_c = contiguous(ctx, x)?;
        let out = ctx.alloc_like(&x_c)?;

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            let dt = MetalDType::from_dtype(x_c.dtype())?;
            let w_dt = MetalDType::from_dtype(self.weight.dtype)?;
            let b_dt = MetalDType::from_dtype(self.bias.dtype)?;
            let metal = ctx.engine().metal_inner()?;
            let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
            let (w_buf, w_off) = metal.resolve_tensor(self.weight.as_tensor())?;
            let (b_buf, b_off) = metal.resolve_tensor(self.bias.as_tensor())?;
            let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
            metal.ctx().group_norm(
                MetalBufSlice::new(&x_buf, x_off),
                Some((MetalBufSlice::new(&w_buf, w_off), w_dt)),
                Some((MetalBufSlice::new(&b_buf, b_off), b_dt)),
                MetalBufSlice::new(&o_buf, o_off),
                batch,
                channels,
                self.groups,
                hw,
                apply_silu,
                self.eps,
                dt,
            )?;
            return Ok(out);
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let dt = x_c.dtype();
            if dt != DType::Bf16 && dt != DType::Fp16 {
                return Err(Error::Unsupported(format!(
                    "CUDA GroupNorm currently requires BF16 or FP16 (got {dt})"
                )));
            }
            let cuda = ctx.engine().cuda_inner()?;
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel("CUDA sidecar missing strassen_conv_vae bundle for GroupNorm".into())
            })?;
            if dt == DType::Fp16 {
                ctx.scope(|s| {
                    let w_f16 = if self.weight.dtype == DType::Fp16 {
                        self.weight.as_tensor().clone()
                    } else {
                        to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
                    };
                    let b_f16 = if self.bias.dtype == DType::Fp16 {
                        self.bias.as_tensor().clone()
                    } else {
                        to_dtype(s, self.bias.as_tensor(), DType::Fp16)?
                    };
                    let x_va = cuda.resolve_va(&x_c)?;
                    let w_va = cuda.resolve_va(&w_f16)?;
                    let b_va = cuda.resolve_va(&b_f16)?;
                    let out_va = cuda.resolve_va(&out)?;
                    conv_ops.group_norm_f16(
                        x_va,
                        Some(w_va),
                        Some(b_va),
                        out_va,
                        batch,
                        channels,
                        hw,
                        self.groups,
                        self.eps,
                        apply_silu,
                        cuda.compute_stream(),
                    )
                })?;
                return Ok(out);
            }
            let x_va = cuda.resolve_va(&x_c)?;
            let w_va = cuda.resolve_va(self.weight.as_tensor())?;
            let b_va = cuda.resolve_va(self.bias.as_tensor())?;
            let out_va = cuda.resolve_va(&out)?;
            conv_ops.group_norm_bf16(
                x_va,
                Some(w_va),
                Some(b_va),
                out_va,
                batch,
                channels,
                hw,
                self.groups,
                self.eps,
                apply_silu,
                cuda.compute_stream(),
            )?;
            return Ok(out);
        }

        let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
        let w_vals = ctx.engine().read_weight_f32_cpu(&self.weight)?;
        let b_vals = ctx.engine().read_weight_f32_cpu(&self.bias)?;
        let c_per_g = channels / self.groups;
        let group_size = c_per_g * hw;
        let mut res = vec![0.0f32; x_vals.len()];
        for n in 0..batch {
            for g in 0..self.groups {
                let c_start = g * c_per_g;
                let mut sum = 0.0f32;
                for c in c_start..c_start + c_per_g {
                    let base = (n * channels + c) * hw;
                    for i in 0..hw {
                        sum += x_vals[base + i];
                    }
                }
                let mean = sum / (group_size.max(1) as f32);
                let mut var_sum = 0.0f32;
                for c in c_start..c_start + c_per_g {
                    let base = (n * channels + c) * hw;
                    for i in 0..hw {
                        let d = x_vals[base + i] - mean;
                        var_sum += d * d;
                    }
                }
                let inv_std = 1.0f32 / (var_sum / (group_size.max(1) as f32) + self.eps).sqrt();
                for c in c_start..c_start + c_per_g {
                    let base = (n * channels + c) * hw;
                    let w = w_vals[c];
                    let b = b_vals[c];
                    for i in 0..hw {
                        let mut v = (x_vals[base + i] - mean) * inv_std * w + b;
                        if apply_silu {
                            v = v / (1.0 + (-v).exp());
                        }
                        res[base + i] = v;
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(&out, &res)?;
        Ok(out)
    }
}

/// Learnable per-channel residual scale (`x += scale * y`).
#[derive(Debug, Clone)]
pub struct LayerScale {
    pub scale: WeightTensor,
    pub dim: usize,
}

impl LayerScale {
    /// Apply `x += self.scale * y` in-place over `[..., dim]`.
    pub fn apply_residual_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        y: &Tensor,
    ) -> Result<()> {
        x.validate_live()?;
        y.validate_live()?;
        if x.shape() != y.shape() {
            return Err(Error::Config(format!(
                "LayerScale::apply_residual_in_place shape mismatch: x={:?}, y={:?}",
                x.shape(),
                y.shape()
            )));
        }
        if x.dtype() != y.dtype() {
            return Err(Error::Config(format!(
                "LayerScale::apply_residual_in_place dtype mismatch: x={}, y={}",
                x.dtype(),
                y.dtype()
            )));
        }
        let cols = x.dim(-1)?;
        if cols != self.dim {
            return Err(Error::Config(format!(
                "LayerScale last dim {cols} != configured dim {}",
                self.dim
            )));
        }
        let rows = x.numel() / cols;
        ctx.note_op_writes(&[x]);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if !x.is_contiguous() || !y.is_contiguous() {
                return Err(Error::Unsupported(
                    "CUDA LayerScale requires contiguous x and y tensors".into(),
                ));
            }
            let cuda = ctx.engine().cuda_inner()?;
            let x_va = cuda.resolve_va(x)?;
            let y_va = cuda.resolve_va(y)?;
            let s_va = cuda.resolve_va(self.scale.as_tensor())?;
            if (x.dtype() == DType::F32 || x.dtype() == DType::Bf16)
                && self.scale.dtype == DType::F32
            {
                cuda.ops().layerscale_residual_bf16_f32(
                    x_va,
                    y_va,
                    s_va,
                    rows as i64,
                    cols as i32,
                    x.dtype() == DType::F32,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            if x.dtype() == DType::Fp16 && self.scale.dtype == DType::F32 {
                cuda.ops().layerscale_residual_f16_f32(
                    x_va,
                    y_va,
                    s_va,
                    rows as i64,
                    cols as i32,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            if x.dtype() == DType::Fp16 && self.scale.dtype == DType::Fp16 {
                cuda.ops().fused_gate_residual_f16(
                    x_va,
                    x_va,
                    y_va,
                    Some(s_va),
                    rows as i64,
                    cols as i32,
                    rows.max(1) as i64,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            if x.dtype() == DType::Bf16 && self.scale.dtype == DType::Bf16 {
                cuda.ops().fused_gate_residual_bf16(
                    x_va,
                    x_va,
                    y_va,
                    Some(s_va),
                    rows as i64,
                    cols as i32,
                    rows.max(1) as i64,
                    cuda.compute_stream(),
                )?;
                return Ok(());
            }
            return Err(Error::Unsupported(format!(
                "CUDA LayerScale requires BF16/FP16/F32 activations with F32 scale (or matching BF16/FP16 scale); got act={}, scale={}",
                x.dtype(),
                self.scale.dtype
            )));
        }

        let mut x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
        let y_vals = ctx.engine().read_tensor_f32_cpu(y)?;
        let s_vals = ctx.engine().read_weight_f32_cpu(&self.scale)?;
        for r in 0..rows {
            for (c, &sv) in s_vals.iter().enumerate().take(cols) {
                let idx = r * cols + c;
                x_vals[idx] += sv * y_vals[idx];
            }
        }
        ctx.engine().write_tensor_f32_cpu(x, &x_vals)
    }
}

/// Pre-baked AdaLN modulation parameter table of shape `[num_rows, num_params, dim]`
/// (used by MiniMax-H3 Turbo / Regen-2K / LTX-2.5 `scale_shift_table`).
#[derive(Debug, Clone)]
pub struct AdalnTable {
    pub table: WeightTensor,
    pub num_rows: usize,
    pub num_params: usize,
    pub dim: usize,
}

impl AdalnTable {
    /// Look up row `row_idx` (e.g. timestep/step slot) and return `num_params` `[dim]` modulation
    /// tensors in scratch memory.
    pub fn lookup(&self, ctx: &StepCtx, row_idx: usize) -> Result<Vec<Tensor>> {
        if row_idx >= self.num_rows {
            return Err(Error::Config(format!(
                "AdalnTable::lookup row {row_idx} out of bounds for num_rows={}",
                self.num_rows
            )));
        }
        ctx.note_op_writes_untracked("adaln_lookup");
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let row = if self.table.as_tensor().ndim() == 2 {
                self.table.as_tensor().clone()
            } else {
                self.table
                    .as_tensor()
                    .narrow(0, row_idx, 1)?
                    .squeeze(0)?
            };
            let mut out = Vec::with_capacity(self.num_params);
            for p in 0..self.num_params {
                out.push(row.narrow(0, p, 1)?.squeeze(0)?);
            }
            return Ok(out);
        }

        let all = ctx.engine().read_weight_f32_cpu(&self.table)?;
        let row_stride = self.num_params * self.dim;
        let row_slice = &all[row_idx * row_stride..(row_idx + 1) * row_stride];
        let mut out = Vec::with_capacity(self.num_params);
        for p in 0..self.num_params {
            let t = ctx.alloc([self.dim], self.table.dtype)?;
            ctx.engine()
                .write_tensor_f32_cpu(&t, &row_slice[p * self.dim..(p + 1) * self.dim])?;
            out.push(t);
        }
        Ok(out)
    }

    /// Add table row 0 (`[num_params, dim]`) to an optional timestep embedding `temb` across
    /// `frames`, returning param-major `[num_params, frames, dim]` so each parameter slice `p` is
    /// a contiguous `[frames, dim]` modulation tensor (matches `strassen_add_table_mod_bf16` bit-for-bit).
    ///
    /// Accepted `temb` layouts:
    /// - `[frames, dim]` (`broadcast_temb = true`: broadcast across all `num_params`)
    /// - `[frames, num_params, dim]` (`broadcast_temb = false`: per-parameter timestep embedding)
    pub fn add_to_temb(
        &self,
        ctx: &StepCtx,
        temb: Option<&Tensor>,
        frames: usize,
    ) -> Result<Tensor> {
        if frames == 0 {
            return Err(Error::Config(
                "AdalnTable::add_to_temb requires frames >= 1".into(),
            ));
        }
        let broadcast_temb = match temb {
            Some(te) => {
                te.validate_live()?;
                let n = te.numel();
                let bcast_elems = frames * self.dim;
                let full_elems = frames * self.num_params * self.dim;
                if n == bcast_elems {
                    true
                } else if n == full_elems {
                    false
                } else {
                    return Err(Error::Config(format!(
                        "AdalnTable::add_to_temb temb shape {:?} (numel={n}) must be [frames={frames}, dim={}] ({bcast_elems}) or [frames={frames}, num_params={}, dim={}] ({full_elems})",
                        te.shape(),
                        self.dim,
                        self.num_params,
                        self.dim
                    )));
                }
            }
            None => false,
        };
        let out = ctx.alloc([self.num_params, frames, self.dim], self.table.dtype)?;
        ctx.note_op_writes(&[&out]);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if self.table.dtype != DType::Bf16 {
                return Err(Error::Unsupported(format!(
                    "CUDA AdalnTable::add_to_temb currently requires BF16 table (got {})",
                    self.table.dtype
                )));
            }
            if let Some(t) = temb
                && t.dtype() != DType::Bf16
            {
                return Err(Error::Unsupported(format!(
                    "CUDA AdalnTable::add_to_temb currently requires BF16 temb (got {})",
                    t.dtype()
                )));
            }
            let cuda = ctx.engine().cuda_inner()?;
            let te_c = match temb {
                Some(t) => Some(contiguous(ctx, t)?),
                None => None,
            };
            let te_va = match &te_c {
                Some(t) => Some(cuda.resolve_va(t)?),
                None => None,
            };
            let tbl_va = cuda.resolve_va(self.table.as_tensor())?;
            let out_va = cuda.resolve_va(&out)?;
            cuda.ops().add_table_mod_bf16(
                te_va,
                tbl_va,
                out_va,
                frames as i64,
                self.num_params as i32,
                self.dim as i32,
                broadcast_temb,
                cuda.compute_stream(),
            )?;
            return Ok(out);
        }

        let tbl = ctx.engine().read_weight_f32_cpu(&self.table)?;
        let te_vals = match temb {
            Some(t) => Some(ctx.engine().read_tensor_f32_cpu(t)?),
            None => None,
        };
        let mut res = vec![0.0f32; self.num_params * frames * self.dim];
        // Matches `add_table_mod_bf16_kernel`: output is param-major `[num_params, frames, dim]`
        // and reads row 0 of `table` (`table[p * dim + d]`).
        for p in 0..self.num_params {
            for f in 0..frames {
                for d in 0..self.dim {
                    let mut v = tbl[p * self.dim + d];
                    if let Some(ref te) = te_vals {
                        let te_idx = if broadcast_temb {
                            f * self.dim + d
                        } else {
                            (f * self.num_params + p) * self.dim + d
                        };
                        v += te[te_idx];
                    }
                    res[(p * frames + f) * self.dim + d] = v;
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(&out, &res)?;
        Ok(out)
    }
}

/// IEEE-754 float32 -> FP8 E4M3fn (saturating finite, range `[-448, 448]`, bias 7),
/// matching `float_to_fp8_e4m3fn` in `crates/strassen/csrc/strassen_fused_blocks.cu`.
fn f32_to_fp8_e4m3fn_cpu(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let ax = x.abs();
    if ax.is_nan() {
        return sign | 0x7f;
    }
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    if ax < 0.015625 {
        let mant = (ax * 512.0).round_ties_even() as i32;
        if mant >= 8 {
            return sign | 0x08;
        }
        return sign | (mant.max(0) as u8);
    }
    let abits = ax.to_bits();
    let mut exp = ((abits >> 23) & 0xff) as i32 - 127 + 7;
    let frac = abits & 0x7f_ffff;
    let mut mant = frac >> 20;
    let rem = frac & 0x0f_ffff;
    if rem > 0x08_0000 || (rem == 0x08_0000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 8 {
            mant = 0;
            exp += 1;
        }
    }
    if exp >= 15 && mant >= 7 {
        return sign | 0x7e;
    }
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u8) << 3) | ((mant & 7) as u8)
}

/// Unnormalized regular Hadamard-256 transform (`H4^4`), symmetric & self-inverse up to `1 / 16`,
/// matching `residual_rms_norm_adaln_quantize.cu` (`h256_rotate_values`) and
/// `tensorfs-tools`'s `int8.convrot` weight encoder bit-for-bit.
pub(crate) fn hadamard256_f64(block: &mut [f64; 256]) {
    for stride in [64, 16, 4, 1] {
        for group in block.chunks_exact_mut(stride * 4) {
            for offset in 0..stride {
                let a = group[offset];
                let b = group[offset + stride];
                let c = group[offset + 2 * stride];
                let d = group[offset + 3 * stride];
                group[offset] = a + b + c - d;
                group[offset + stride] = a + b - c + d;
                group[offset + 2 * stride] = a - b + c + d;
                group[offset + 3 * stride] = b + c + d - a;
            }
        }
    }
}

/// CPU reference regular Hadamard-256 rotation + symmetric per-row INT8 quantization
/// (`row_scale = (amax / 127.0).max(1e-12)`), matching `quantize_int8_hadamard` / `#5260`.
fn quantize_int8_h256_cpu(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    debug_assert_eq!(vals.len(), rows * cols);
    debug_assert!(cols.is_multiple_of(256));
    let mut int8_bytes = vec![0u8; rows * cols];
    let mut scales = vec![1e-12f32; rows];
    let mut rotated = vec![0.0f64; cols];
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        for (dst, &src) in rotated.iter_mut().zip(row.iter()) {
            *dst = f64::from(src);
        }
        for block in rotated.as_chunks_mut::<256>().0 {
            hadamard256_f64(block);
        }
        let mut amax = 0.0f64;
        for v in &mut rotated {
            *v *= 0.0625;
            amax = amax.max(v.abs());
        }
        let row_scale = ((amax / 127.0) as f32).max(1e-12f32);
        scales[r] = row_scale;
        let inv_scale = 1.0f64 / f64::from(row_scale);
        let out_row = &mut int8_bytes[r * cols..(r + 1) * cols];
        for (dst, &v) in out_row.iter_mut().zip(rotated.iter()) {
            let q = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            *dst = q as u8;
        }
    }
    (int8_bytes, scales)
}

#[cfg(test)]
mod tests {
    use super::{LayerNorm, RMSNorm};
    use crate::kernels::QuantLane;
    use crate::v1::ctx::StepCtx;
    use crate::v1::tensor::DType;
    use crate::v1::weights::WeightLoader;

    #[test]
    fn rmsnorm_forward_adaln_into_matches_forward_adaln_bit_for_bit() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 17);
        let norm_w = loader.rms_norm("norm_w", 16, 1e-6).unwrap();
        let norm_zc = loader.rms_norm_zero_center("norm_zc", 16, 1e-6).unwrap();
        let norm_plain = RMSNorm::no_affine(16, 1e-6);

        let ctx = StepCtx::new(2 * 1024 * 1024);
        ctx.begin_step();

        let x_f32: Vec<f32> = (0..(2 * 7 * 16))
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.08)
            .collect();
        let shift_f32: Vec<f32> = (0..16)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.05)
            .collect();
        let scale_f32: Vec<f32> = (0..16)
            .map(|i| (((i * 7 + 2) % 11) as f32 - 5.0) * 0.04)
            .collect();

        for (label, use_bf16) in [("f32", false), ("bf16", true)] {
            let (x, shift, scale) = if use_bf16 {
                (
                    ctx.from_host_f32_as_bf16(&x_f32, [2, 7, 16]).unwrap(),
                    ctx.from_host_f32_as_bf16(&shift_f32, [1, 16]).unwrap(),
                    ctx.from_host_f32_as_bf16(&scale_f32, [1, 16]).unwrap(),
                )
            } else {
                (
                    ctx.from_host_f32(&x_f32, [2, 7, 16]).unwrap(),
                    ctx.from_host_f32(&shift_f32, [1, 16]).unwrap(),
                    ctx.from_host_f32(&scale_f32, [1, 16]).unwrap(),
                )
            };

            for (name, norm) in [
                ("affine", &norm_w),
                ("zero_center", &norm_zc),
                ("no_affine", &norm_plain),
            ] {
                let expected = norm.forward_adaln(&ctx, &x, &shift, &scale).unwrap();
                let mut got = ctx.alloc([2, 7, 16], x.dtype()).unwrap();
                norm.forward_adaln_into(&ctx, &x, &shift, &scale, &mut got)
                    .unwrap();
                assert_eq!(
                    ctx.to_host_f32(&expected).unwrap(),
                    ctx.to_host_f32(&got).unwrap(),
                    "RMSNorm::forward_adaln_into mismatch for {label}/{name}"
                );
            }

            // Writing directly into contiguous token slices of a larger [2, 7, 16] buffer (SplitSlices pattern)
            let out_sliced = ctx.alloc([2, 7, 16], x.dtype()).unwrap();
            let mut ref_all = Vec::new();
            for bi in 0..2 {
                let xb = x.narrow(0, bi, 1).unwrap().view([7, 16]).unwrap();
                let ob = out_sliced.narrow(0, bi, 1).unwrap().view([7, 16]).unwrap();
                for (start, end) in [(0, 2), (2, 5), (5, 7)] {
                    let seg = xb.slice(0, start..end).unwrap();
                    let expected_seg = norm_w.forward_adaln(&ctx, &seg, &shift, &scale).unwrap();
                    ref_all.extend(ctx.to_host_f32(&expected_seg).unwrap());
                    let mut dst = ob.slice(0, start..end).unwrap();
                    norm_w
                        .forward_adaln_into(&ctx, &seg, &shift, &scale, &mut dst)
                        .unwrap();
                }
            }
            assert_eq!(
                ref_all,
                ctx.to_host_f32(&out_sliced).unwrap(),
                "RMSNorm::forward_adaln_into sliced write mismatch for {label}"
            );
        }

        // Validation guards: shape mismatch, dtype mismatch, non-contiguous destination.
        let x = ctx.from_host_f32(&x_f32[..32], [2, 16]).unwrap();
        let shift = ctx.from_host_f32(&shift_f32, [1, 16]).unwrap();
        let scale = ctx.from_host_f32(&scale_f32, [1, 16]).unwrap();
        let mut bad_shape = ctx.alloc([3, 16], DType::F32).unwrap();
        assert!(norm_w
            .forward_adaln_into(&ctx, &x, &shift, &scale, &mut bad_shape)
            .is_err());
        let mut bad_dtype = ctx.alloc([2, 16], DType::Bf16).unwrap();
        assert!(norm_w
            .forward_adaln_into(&ctx, &x, &shift, &scale, &mut bad_dtype)
            .is_err());
        let wide = ctx.alloc([2, 24], DType::F32).unwrap();
        let mut non_contig = wide.narrow(1, 0, 16).unwrap();
        assert!(!non_contig.is_contiguous());
        assert!(norm_w
            .forward_adaln_into(&ctx, &x, &shift, &scale, &mut non_contig)
            .is_err());
    }

    #[test]
    fn layernorm_forward_adaln_opt_into_matches_forward_adaln_opt_bit_for_bit() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 23);
        let ln_affine = loader.layer_norm("ln_aff", 16, 1e-6, true).unwrap();
        let ln_plain = LayerNorm::no_affine(16, 1e-6);

        let ctx = StepCtx::new(2 * 1024 * 1024);
        ctx.begin_step();

        let x_f32: Vec<f32> = (0..(2 * 5 * 16))
            .map(|i| (((i * 11 + 5) % 27) as f32 - 13.0) * 0.07)
            .collect();
        let shift_f32: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.03).collect();
        let scale_f32: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.02).collect();

        let x = ctx.from_host_f32_as_bf16(&x_f32, [2, 5, 16]).unwrap();
        let shift = ctx.from_host_f32_as_bf16(&shift_f32, [1, 16]).unwrap();
        let scale = ctx.from_host_f32_as_bf16(&scale_f32, [1, 16]).unwrap();

        for (name, ln) in [("affine", &ln_affine), ("no_affine", &ln_plain)] {
            let exp_opt = ln.forward_adaln_opt(&ctx, &x, None, &scale).unwrap();
            let mut got_opt = ctx.alloc([2, 5, 16], DType::Bf16).unwrap();
            ln.forward_adaln_opt_into(&ctx, &x, None, &scale, &mut got_opt)
                .unwrap();
            assert_eq!(
                ctx.to_host_f32(&exp_opt).unwrap(),
                ctx.to_host_f32(&got_opt).unwrap(),
                "LayerNorm::forward_adaln_opt_into mismatch for {name}"
            );

            let exp_full = ln.forward_adaln(&ctx, &x, &shift, &scale).unwrap();
            let mut got_full = ctx.alloc([2, 5, 16], DType::Bf16).unwrap();
            ln.forward_adaln_into(&ctx, &x, &shift, &scale, &mut got_full)
                .unwrap();
            assert_eq!(
                ctx.to_host_f32(&exp_full).unwrap(),
                ctx.to_host_f32(&got_full).unwrap(),
                "LayerNorm::forward_adaln_into mismatch for {name}"
            );
        }

        // Non-contiguous inputs to `forward_adaln_into` must rewind internal `contiguous()`
        // temporaries cleanly and leave ZERO leaked scratch bytes in the caller's `StepCtx`.
        let wide_f32: Vec<f32> = (0..(4 * 24))
            .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let wide = ctx.from_host_f32_as_bf16(&wide_f32, [4, 24]).unwrap();
        let non_contig_x = wide.narrow(1, 4, 16).unwrap();
        assert!(!non_contig_x.is_contiguous());

        let rms = loader.rms_norm("rms_noleak", 16, 1e-6).unwrap();
        let mut out_rms = ctx.alloc([4, 16], DType::Bf16).unwrap();
        let mut out_ln = ctx.alloc([4, 16], DType::Bf16).unwrap();

        let cursor_before_rms = ctx.scratch().cursor();
        rms.forward_adaln_into(&ctx, &non_contig_x, &shift, &scale, &mut out_rms)
            .unwrap();
        assert_eq!(
            ctx.scratch().cursor(),
            cursor_before_rms,
            "RMSNorm::forward_adaln_into leaked scratch bytes for non-contiguous input"
        );

        let cursor_before_ln = ctx.scratch().cursor();
        ln_affine
            .forward_adaln_opt_into(&ctx, &non_contig_x, Some(&shift), &scale, &mut out_ln)
            .unwrap();
        assert_eq!(
            ctx.scratch().cursor(),
            cursor_before_ln,
            "LayerNorm::forward_adaln_opt_into leaked scratch bytes for non-contiguous input"
        );
    }

    #[test]
    fn rmsnorm_forward_residual_and_plain_adaln_int8_match_unfused_reference() {
        use super::{GateMode, hadamard256_f64};

        let cols = 512usize;
        let rows = 6usize;
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 31);
        let norm_w = loader.rms_norm("norm_w", cols, 1e-6).unwrap();
        let norm_zc = loader.rms_norm_zero_center("norm_zc", cols, 1e-6).unwrap();
        let norm_plain = RMSNorm::no_affine(cols, 1e-6);

        let ctx = StepCtx::new(8 * 1024 * 1024);
        ctx.begin_step();

        let r_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.06)
            .collect();
        let x_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let gate_f32: Vec<f32> = (0..cols)
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.08)
            .collect();
        let shift_f32: Vec<f32> = (0..cols)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.04)
            .collect();
        let scale_f32: Vec<f32> = (0..cols)
            .map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.03)
            .collect();

        let x = ctx.from_host_f32_as_bf16(&x_f32, [rows, cols]).unwrap();
        let gate = ctx.from_host_f32_as_bf16(&gate_f32, [1, cols]).unwrap();
        let shift = ctx.from_host_f32_as_bf16(&shift_f32, [1, cols]).unwrap();
        let scale = ctx.from_host_f32_as_bf16(&scale_f32, [1, cols]).unwrap();

        let dequant_h256 = |q_bytes: &[u8], scales: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let mut row_f64: Vec<f64> = q_bytes[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|&b| f64::from(b as i8) * f64::from(scales[r]))
                    .collect();
                for block in row_f64.as_chunks_mut::<256>().0 {
                    hadamard256_f64(block);
                }
                for c in 0..cols {
                    out[r * cols + c] = (row_f64[c] * 0.0625) as f32;
                }
            }
            out
        };

        let cos_sim_and_rms = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut sq_err = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let xf = f64::from(x);
                let yf = f64::from(y);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
                let d = xf - yf;
                sq_err += d * d;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let rms = (sq_err / (a.len().max(1) as f64)).sqrt();
            (cos, rms)
        };

        for (name, norm) in [
            ("affine", &norm_w),
            ("zero_center", &norm_zc),
            ("no_affine", &norm_plain),
        ] {
            // 1. Plain `forward_adaln_int8` vs `forward_adaln` (bit-exact H256 INT8 + tight reconstruction).
            let expected_plain = ctx
                .to_host_f32(&norm.forward_adaln(&ctx, &x, &shift, &scale).unwrap())
                .unwrap();
            let (exp_q_plain, exp_s_plain) =
                super::quantize_int8_h256_cpu(&expected_plain, rows, cols);
            let (q_plain, s_plain) = norm
                .forward_adaln_int8(&ctx, &x, Some(&shift), Some(&scale))
                .unwrap();
            assert_eq!(q_plain.shape(), &[rows, cols]);
            assert_eq!(q_plain.dtype(), DType::I8);
            assert_eq!(s_plain.shape(), &[rows]);
            assert_eq!(s_plain.dtype(), DType::F32);
            let got_q_plain = ctx.to_host_bytes(&q_plain).unwrap();
            let got_s_plain = ctx.to_host_f32(&s_plain).unwrap();
            assert_eq!(got_q_plain, exp_q_plain, "forward_adaln_int8 I8 codes mismatch for {name}");
            assert_eq!(got_s_plain, exp_s_plain, "forward_adaln_int8 scales mismatch for {name}");
            let got_plain = dequant_h256(&got_q_plain, &got_s_plain);
            let (cos_plain, rms_plain) = cos_sim_and_rms(&expected_plain, &got_plain);
            assert!(
                cos_plain > 0.999 && rms_plain < 0.025,
                "forward_adaln_int8 reconstruction cos={cos_plain}, rms={rms_plain} for {name}"
            );

            // 2. Residual `forward_residual_adaln_int8` vs `forward_residual_adaln` (Linear & Tanh gates).
            for gmode in [GateMode::Linear, GateMode::Tanh] {
                let mut res_ref = ctx.from_host_f32_as_bf16(&r_f32, [rows, cols]).unwrap();
                let mut res_got = ctx.from_host_f32_as_bf16(&r_f32, [rows, cols]).unwrap();
                let expected_res_y = ctx
                    .to_host_f32(
                        &norm
                            .forward_residual_adaln(
                                &ctx,
                                &mut res_ref,
                                &x,
                                Some(&gate),
                                gmode,
                                Some(&shift),
                                Some(&scale),
                            )
                            .unwrap(),
                    )
                    .unwrap();
                let (exp_q_res, exp_s_res) =
                    super::quantize_int8_h256_cpu(&expected_res_y, rows, cols);
                let (q_res, s_res) = norm
                    .forward_residual_adaln_int8(
                        &ctx,
                        &mut res_got,
                        &x,
                        Some(&gate),
                        gmode,
                        Some(&shift),
                        Some(&scale),
                    )
                    .unwrap();
                // Updated residual must match bit-for-bit.
                assert_eq!(
                    ctx.to_host_f32(&res_ref).unwrap(),
                    ctx.to_host_f32(&res_got).unwrap(),
                    "updated residual mismatch for {name}/{gmode:?}"
                );
                let got_q_res = ctx.to_host_bytes(&q_res).unwrap();
                let got_s_res = ctx.to_host_f32(&s_res).unwrap();
                assert_eq!(got_q_res, exp_q_res, "forward_residual_adaln_int8 I8 codes mismatch for {name}/{gmode:?}");
                assert_eq!(got_s_res, exp_s_res, "forward_residual_adaln_int8 scales mismatch for {name}/{gmode:?}");
                let got_res_y = dequant_h256(&got_q_res, &got_s_res);
                let (cos_res, rms_res) = cos_sim_and_rms(&expected_res_y, &got_res_y);
                assert!(
                    cos_res > 0.999 && rms_res < 0.025,
                    "forward_residual_adaln_int8 reconstruction cos={cos_res}, rms={rms_res} for {name}/{gmode:?}"
                );
            }
        }

        // Validation guard: cols not divisible by 256 must fail loudly.
        let bad_norm = RMSNorm::no_affine(128, 1e-6);
        let bad_x = ctx.alloc([2, 128], DType::Bf16).unwrap();
        let mut bad_r = ctx.alloc([2, 128], DType::Bf16).unwrap();
        assert!(bad_norm.forward_adaln_int8(&ctx, &bad_x, None, None).is_err());
        assert!(bad_norm
            .forward_residual_adaln_int8(&ctx, &mut bad_r, &bad_x, None, GateMode::Linear, None, None)
            .is_err());
    }
}
