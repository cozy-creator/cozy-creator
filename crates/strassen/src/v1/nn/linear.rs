//! Unified dense + quantized + fused-prologue + runtime-LoRA [`Linear`] layer (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`: transparently dispatches `cuBLASLt` (BF16/FP16),
//! `int8.convrot` (`linear_int8_best` + fused `CozyInt8Prologue`), `fp8.rowwise` (`linear_fp8`),
//! `w4a8.convrot` (`linear_w4a8` + fused `CozyInt8Prologue`), `nvfp4` (`linear_nvfp4`),
//! `svdq.nvfp4` (`linear_svdq`), bias addition, and active runtime [`crate::v1::adapter::LoraSet`]
//! low-rank deltas without any model-side branching.

#![forbid(unsafe_code)]

use crate::v1::ctx::StepCtx;
use crate::v1::nn::norm::{LayerNorm, RMSNorm};
use crate::v1::nn::ops::{contiguous, gelu_tanh, silu, situ, swiglu};
#[cfg(feature = "cuda")]
use crate::v1::tensor::DType;
use crate::v1::tensor::Tensor;
use crate::v1::weights::WeightTensor;
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::CozyInt8Prologue;
#[cfg(feature = "cuda")]
use crate::kernels::QuantLane;
#[cfg(feature = "cuda")]
use crate::ops::gpu as gpu_ops;
#[cfg(feature = "cuda")]
use crate::tensor::TensorView;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::resolve_rows_per_mod;

/// Default GEMM tile/cluster config sentinel (`-1`) passed to Cozy's quantized GEMM launchers
/// (`linear_int8_best`, `linear_fp8`, `linear_w4a8`) so each per-SM kernel invokes its shape-aware
/// `choose(M, N, K[, sms])` selector instead of pinning config `0`.
pub const DEFAULT_AUTO_GEMM_CONFIG: i32 = -1;

/// Optional fused activation/normalization prologue applied immediately before [`Linear`] GEMM.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LinearPrologue<'a> {
    None,
    AdaLnLayerNorm {
        shift: &'a Tensor,
        scale: &'a Tensor,
        eps: f32,
    },
    AdaLnRmsNorm {
        weight: Option<&'a Tensor>,
        shift: &'a Tensor,
        scale: &'a Tensor,
        eps: f32,
    },
    SwiGlu {
        gate_first: bool,
    },
    /// Gated SiTU (`(4 * tanh(g/4) * sig(g)) * (25 * tanh(u/25))`) over packed `[..., 2 * K]`
    /// laid out as `[up | gate]` (`up = x[..., :K]`, `gate = x[..., K:]`), matching
    /// `CozyInt8Prologue::ACT_SITU`.
    SiTU,
    GeluTanh,
    Silu,
}

/// Unified linear projection `[..., in_features] -> [..., out_features]` supporting dense BF16/FP16,
/// quantized INT8 ConvRot / FP8 rowwise / NVFP4 SVDQ, fused [`LinearPrologue`], and runtime LoRAs.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub in_features: usize,
    pub out_features: usize,
    pub quantizable: bool,
    pub lora_target: String,
}

impl Linear {
    /// Canonical module name used for [`crate::v1::adapter::LoraSet`] lookup.
    #[inline]
    pub fn name(&self) -> &str {
        &self.lora_target
    }

    /// Full checkpoint weight key (e.g. `"transformer_blocks.0.attn.to_q.weight"`).
    #[inline]
    pub fn weight_key(&self) -> &str {
        &self.weight.key
    }

    /// Execute `[..., in_features] -> [..., out_features]` into a newly allocated scratch tensor.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_with_prologue(ctx, x, LinearPrologue::None)
    }

    /// Execute `[..., in_features] -> [..., out_features]` directly into caller-provided `out`.
    pub fn forward_into(&self, ctx: &StepCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        self.forward_with_prologue_into(ctx, x, LinearPrologue::None, out)
    }

    /// Execute fused prologue + linear projection into a newly allocated scratch tensor.
    pub fn forward_with_prologue(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
    ) -> Result<Tensor> {
        x.validate_live()?;
        let out_shape = self.validated_out_shape(x, &prologue)?;
        ctx.scoped_out(out_shape, x.dtype(), |s, out| {
            self.forward_with_prologue_into(s, x, prologue, out)
        })
    }

    /// Execute fused prologue + linear projection directly into `out`.
    pub fn forward_with_prologue_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        x.validate_live()?;
        out.validate_live()?;
        let expected_out = self.validated_out_shape(x, &prologue)?;
        if out.shape() != expected_out.as_slice() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_into output shape mismatch: expected {:?}, got {:?}",
                self.name(),
                expected_out.as_slice(),
                out.shape()
            )));
        }
        if out.dtype() != x.dtype() {
            return Err(Error::Config(format!(
                "Linear {:?} dtype mismatch: x={}, out={}",
                self.name(),
                x.dtype(),
                out.dtype()
            )));
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            return self.forward_cuda_into(ctx, x, prologue, out);
        }

        self.forward_cpu_into(ctx, x, prologue, out)
    }

    fn validated_out_shape(
        &self,
        x: &Tensor,
        prologue: &LinearPrologue<'_>,
    ) -> Result<crate::v1::tensor::DimVec> {
        if x.ndim() == 0 {
            return Err(Error::Config(format!(
                "Linear {:?} requires rank >= 1 input",
                self.name()
            )));
        }
        let expected_in = match prologue {
            LinearPrologue::SwiGlu { .. } | LinearPrologue::SiTU => {
                self.in_features.checked_mul(2).ok_or_else(|| {
                    Error::Config(format!(
                        "Linear {:?} gated prologue in_features overflow",
                        self.name()
                    ))
                })?
            }
            _ => self.in_features,
        };
        let actual_in = x.dim(-1)?;
        if actual_in != expected_in {
            return Err(Error::Config(format!(
                "Linear {:?} input last dim {actual_in} != expected {expected_in} (shape {:?})",
                self.name(),
                x.shape()
            )));
        }
        let mut out_shape = x.dim_vec();
        out_shape.as_mut_slice()[x.ndim() - 1] = self.out_features;
        Ok(out_shape)
    }

    fn forward_cpu_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        ctx.scope(|s| {
            let x_post = apply_prologue_tensor(s, x, prologue)?;
            let x_vals = s.engine().read_tensor_f32_cpu(&x_post)?;
            let w_vals = s.engine().read_weight_f32_cpu(&self.weight)?;
            let b_vals = match &self.bias {
                Some(b) => Some(s.engine().read_weight_f32_cpu(b)?),
                None => None,
            };

            let k = self.in_features;
            let n = self.out_features;
            let m = x_post.numel() / k;

            let mut y = vec![0.0f32; m * n];
            for row in 0..m {
                let x_row = &x_vals[row * k..(row + 1) * k];
                let y_row = &mut y[row * n..(row + 1) * n];
                for col in 0..n {
                    let w_row = &w_vals[col * k..(col + 1) * k];
                    let mut acc = b_vals.as_ref().map_or(0.0f64, |b| f64::from(b[col]));
                    for i in 0..k {
                        acc += f64::from(x_row[i]) * f64::from(w_row[i]);
                    }
                    y_row[col] = acc as f32;
                }
            }

            // Apply active runtime LoRA low-rank deltas (if any match `self.name()`).
            let deltas = s.loras().deltas_for(self.name());
            for delta in deltas {
                if delta.dora_magnitude.is_some() {
                    return Err(Error::Unsupported(format!(
                        "runtime DoRA delta on {:?} requires eager weight baking via LoraSet::bake_*_weight",
                        self.name()
                    )));
                }
                if delta.in_features != k || delta.out_features != n {
                    return Err(Error::Weights(format!(
                        "runtime LoRA {:?} shape [{}, {}] does not match Linear {:?} [{n}, {k}]",
                        delta.adapter_name,
                        delta.out_features,
                        delta.in_features,
                        self.name()
                    )));
                }
                let r = delta.rank;
                let scale = f64::from(delta.effective_scale);
                let mut h = vec![0.0f64; r];
                for row in 0..m {
                    let x_row = &x_vals[row * k..(row + 1) * k];
                    for (ri, h_slot) in h.iter_mut().enumerate().take(r) {
                        let a_row = &delta.down[ri * k..(ri + 1) * k];
                        let mut sum = 0.0f64;
                        for i in 0..k {
                            sum += f64::from(x_row[i]) * f64::from(a_row[i]);
                        }
                        *h_slot = sum * scale;
                    }
                    let y_row = &mut y[row * n..(row + 1) * n];
                    for (col, y_slot) in y_row.iter_mut().enumerate().take(n) {
                        let b_row = &delta.up[col * r..(col + 1) * r];
                        let mut sum = 0.0f64;
                        for (ri, &hv) in h.iter().enumerate().take(r) {
                            sum += f64::from(b_row[ri]) * hv;
                        }
                        *y_slot = (f64::from(*y_slot) + sum) as f32;
                    }
                }
            }

            s.engine().write_tensor_f32_cpu(out, &y)
        })
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        if !out.is_contiguous() {
            return Err(Error::Config(format!(
                "CUDA Linear {:?} requires contiguous output tensor",
                self.name()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let arch = ctx.engine().arch();
        let effective_lane = if self.quantizable {
            ctx.quant_policy()
                .resolve_lane(self.weight_key(), self.weight.lane, arch)
        } else {
            QuantLane::Bf16
        };

        let k = self.in_features;
        let n = self.out_features;
        let m = out.numel() / n;
        let bias_view = match &self.bias {
            Some(b) => Some(TensorView::new(
                cuda.resolve_va(b.as_tensor())?,
                b.dtype,
                vec![n],
            )?),
            None => None,
        };

        ctx.scope(|s| {
            // Check whether prologue can be fused directly inside `CozyInt8Prologue` (INT8/FP8)
            // or must be materialized first as a BF16 scratch activation.
            // Note: `CozyInt8Prologue::ACT_SITU` is MOSS-Image's gated 2*K SiTU (`LinearPrologue::SiTU`),
            // NOT plain SiLU, so `LinearPrologue::Silu` always materializes cleanly via `nn::silu`.
            let can_fuse_quant_prologue = matches!(
                effective_lane,
                QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::W4A8ConvRot
            ) && matches!(
                &prologue,
                LinearPrologue::None
                    | LinearPrologue::AdaLnLayerNorm { .. }
                    | LinearPrologue::AdaLnRmsNorm { weight: None, .. }
                    | LinearPrologue::GeluTanh
                    | LinearPrologue::SiTU
            );

            let x_for_gemm: Tensor = if can_fuse_quant_prologue {
                contiguous(s, x)?
            } else {
                apply_prologue_tensor(s, x, prologue.clone())?
            };
            let has_fused_quant_prologue =
                can_fuse_quant_prologue && !matches!(prologue, LinearPrologue::None);
            let x_cols = x_for_gemm.dim(-1)?;

            // Resolve every scratch-backed VA strictly AFTER all `s.alloc(...)` and `contiguous(...)`
            // calls in each arm so geometric scratch-slab growth can never leave a stale `CuDevicePtr`.
            match effective_lane {
                QuantLane::Int8ConvRot => {
                    let q_act = s.alloc([m, k], DType::I8)?;
                    let act_scales = s.alloc([m], DType::F32)?;
                    let quant_prologue_opt = if can_fuse_quant_prologue {
                        build_cozy_int8_prologue(s, cuda, &prologue, m, k)?
                    } else {
                        None
                    };
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let q_view = TensorView::new(cuda.resolve_va(&q_act)?, DType::I8, vec![m, k])?;
                    let as_view =
                        TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let w_view = TensorView::new(w_va, DType::I8, vec![n, k])?;
                    let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                    gpu_ops::linear_int8_best(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &q_view,
                        &as_view,
                        &w_view,
                        &ws_view,
                        bias_view.as_ref(),
                        &out_view,
                        quant_prologue_opt.as_ref().map(|p| &p.c),
                        s.engine().sm_count(),
                        DEFAULT_AUTO_GEMM_CONFIG,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::Fp8Rowwise => {
                    let q_act = s.alloc([m, k], DType::Fp8E4m3)?;
                    let act_scales = s.alloc([m], DType::F32)?;
                    let quant_prologue_opt = if can_fuse_quant_prologue {
                        build_cozy_int8_prologue(s, cuda, &prologue, m, k)?
                    } else {
                        None
                    };
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let q_view =
                        TensorView::new(cuda.resolve_va(&q_act)?, DType::Fp8E4m3, vec![m, k])?;
                    let as_view =
                        TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let w_view = TensorView::new(w_va, DType::Fp8E4m3, vec![n, k])?;
                    let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                    gpu_ops::linear_fp8(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &q_view,
                        &as_view,
                        &w_view,
                        &ws_view,
                        bias_view.as_ref(),
                        &out_view,
                        quant_prologue_opt.as_ref().map(|p| &p.c),
                        s.engine().sm_count(),
                        DEFAULT_AUTO_GEMM_CONFIG,
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::SvdqNvfp4 => {
                    let rank = derive_svdq_rank(cuda, &self.weight, k, n)?;
                    let act_packed = s.alloc([m, k / 2], DType::U8)?;
                    let ascales = s.alloc([m, k / 16], DType::U8)?;
                    let la = s.alloc([m, rank], DType::Bf16)?;
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let p_va = cuda.resolve_weight_part_va(&self.weight, "p")?;
                    let gx_va = cuda.resolve_weight_part_va(&self.weight, "gx")?;
                    let down_va = cuda.resolve_weight_part_va(&self.weight, "down")?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "wscales")?;
                    let gw_va = cuda.resolve_weight_part_va(&self.weight, "gw")?;
                    let up_va = cuda.resolve_weight_part_va(&self.weight, "up")?;
                    let c_view = match cuda.resolve_weight_part_va(&self.weight, "c") {
                        Ok(va) => Some(TensorView::new(va, DType::F32, vec![n])?),
                        Err(_) => None,
                    };
                    gpu_ops::linear_svdq(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &TensorView::new(p_va, DType::F32, vec![k])?,
                        &TensorView::new(gx_va, DType::F32, vec![1])?,
                        &TensorView::new(down_va, DType::Bf16, vec![rank, k])?,
                        &TensorView::new(cuda.resolve_va(&act_packed)?, DType::U8, vec![m, k / 2])?,
                        &TensorView::new(cuda.resolve_va(&ascales)?, DType::U8, vec![m, k / 16])?,
                        &TensorView::new(cuda.resolve_va(&la)?, DType::Bf16, vec![m, rank])?,
                        &TensorView::new(w_va, DType::U8, vec![n, k / 2])?,
                        &TensorView::new(ws_va, DType::U8, vec![n, k / 16])?,
                        &TensorView::new(gw_va, DType::F32, vec![1])?,
                        c_view.as_ref(),
                        &TensorView::new(up_va, DType::Bf16, vec![n, rank])?,
                        bias_view.as_ref(),
                        &out_view,
                        rank,
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::W4A8ConvRot => {
                    if !k.is_multiple_of(256) {
                        return Err(Error::Config(format!(
                            "Linear {:?} W4A8ConvRot requires in_features ({k}) divisible by 256",
                            self.name()
                        )));
                    }
                    if n < 8 || !n.is_multiple_of(8) {
                        return Err(Error::Config(format!(
                            "Linear {:?} W4A8ConvRot requires out_features ({n}) >= 8 and divisible by 8",
                            self.name()
                        )));
                    }
                    let q_act = s.alloc([m, k], DType::I8)?;
                    let act_scales = s.alloc([m], DType::F32)?;
                    let quant_prologue_opt = if can_fuse_quant_prologue {
                        build_cozy_int8_prologue(s, cuda, &prologue, m, k)?
                    } else {
                        None
                    };
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let q_view = TensorView::new(cuda.resolve_va(&q_act)?, DType::I8, vec![m, k])?;
                    let as_view =
                        TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let gs_va = cuda.resolve_weight_part_va(&self.weight, "group_scale")?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let cb_view = match cuda.resolve_weight_part_va(&self.weight, "codebook") {
                        Ok(va) => Some(TensorView::new(va, DType::F32, vec![16])?),
                        Err(_) => None,
                    };
                    gpu_ops::linear_w4a8(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &q_view,
                        &as_view,
                        &TensorView::new(w_va, DType::U8, vec![n, k / 2])?,
                        &TensorView::new(gs_va, DType::U8, vec![n, k / 16])?,
                        &TensorView::new(ws_va, DType::F32, vec![n])?,
                        cb_view.as_ref(),
                        bias_view.as_ref(),
                        &out_view,
                        quant_prologue_opt.as_ref().map(|p| &p.c),
                        DEFAULT_AUTO_GEMM_CONFIG,
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::Nvfp4 => {
                    if !k.is_multiple_of(16) {
                        return Err(Error::Config(format!(
                            "Linear {:?} Nvfp4 requires in_features ({k}) divisible by 16",
                            self.name()
                        )));
                    }
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let ws2_va = cuda.resolve_weight_part_va(&self.weight, "scale_2")?;
                    gpu_ops::linear_nvfp4(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &TensorView::new(w_va, DType::U8, vec![n, k / 2])?,
                        &TensorView::new(ws_va, DType::U8, vec![n, k / 16])?,
                        &TensorView::new(ws2_va, DType::F32, vec![1])?,
                        bias_view.as_ref(),
                        &out_view,
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::Bf16 | QuantLane::Fp16 => {
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let w_view = TensorView::new(w_va, self.weight.dtype, vec![n, k])?;
                    if x_for_gemm.dtype() == DType::F32
                        && self.weight.dtype == DType::F32
                        && out.dtype() == DType::F32
                    {
                        gpu_ops::linear_f32(
                            cuda.cublas(),
                            cuda.conv_vae_ops(),
                            &x_view,
                            &w_view,
                            bias_view.as_ref(),
                            &out_view,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    } else {
                        gpu_ops::linear_bf16(
                            cuda.cublas(),
                            cuda.ops(),
                            &x_view,
                            &w_view,
                            bias_view.as_ref(),
                            &out_view,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "CUDA Linear {:?} lane {other:?} is not yet wired for native quantized execution on {arch:?}; use QuantPolicy::force_bf16() or a supported quantized lane",
                        self.name()
                    )));
                }
            }

            // Runtime LoRA deltas on CUDA (for instant hot-swapped LoRAs without re-baking).
            let deltas = s.loras().deltas_for(self.name());
            if !deltas.is_empty() {
                if out.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA runtime LoRA deltas currently require BF16 outputs (got {})",
                        out.dtype()
                    )));
                }
                let x_lora = if has_fused_quant_prologue {
                    // When prologue was fused inside quantized GEMM, materialize post-prologue input for LoRA branch.
                    apply_prologue_tensor(s, x, prologue)?
                } else {
                    x_for_gemm
                };
                for delta in deltas {
                    if delta.dora_magnitude.is_some() {
                        return Err(Error::Unsupported(format!(
                            "CUDA runtime DoRA on {:?} requires eager weight baking via LoraSet::bake_bf16_weight",
                            self.name()
                        )));
                    }
                    if delta.in_features != k || delta.out_features != n {
                        return Err(Error::Weights(format!(
                            "CUDA runtime LoRA {:?} shape [{}, {}] does not match Linear {:?} [{n}, {k}]",
                            delta.adapter_name,
                            delta.out_features,
                            delta.in_features,
                            self.name()
                        )));
                    }
                    let cache_key = format!("{}::{}", delta.adapter_name, delta.target_module);
                    let (a_buf, b_buf) = cuda.get_or_upload_lora_bf16(
                        &cache_key,
                        delta.down,
                        delta.up,
                        s.is_capturing(),
                    )?;
                    let r = delta.rank;
                    let tmp_h = s.alloc([m, r], DType::Bf16)?;
                    let tmp_out = s.alloc([m, n], DType::Bf16)?;
                    // Resolve `xl_va` and `out_va` strictly AFTER `tmp_h`/`tmp_out` allocations!
                    let xl_va = cuda.resolve_va(&x_lora)?;
                    let out_va = cuda.resolve_va(out)?;
                    let th_va = cuda.resolve_va(&tmp_h)?;
                    let to_va = cuda.resolve_va(&tmp_out)?;
                    cuda.cublas().linear_bf16(
                        xl_va,
                        a_buf.ptr(),
                        th_va,
                        m,
                        r,
                        k,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                    if (delta.effective_scale - 1.0).abs() > f32::EPSILON {
                        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                            Error::Kernel(
                                "CUDA runtime LoRA scaling requires strassen_conv_vae bundle".into(),
                            )
                        })?;
                        conv_ops.scale_bf16(
                            th_va,
                            th_va,
                            delta.effective_scale,
                            m * r,
                            cuda.compute_stream(),
                        )?;
                    }
                    cuda.cublas().linear_bf16(
                        th_va,
                        b_buf.ptr(),
                        to_va,
                        m,
                        n,
                        r,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                    cuda.ops().fused_gate_residual_bf16(
                        out_va,
                        out_va,
                        to_va,
                        None,
                        m as i64,
                        n as i32,
                        m.max(1) as i64,
                        cuda.compute_stream(),
                    )?;
                }
            }

            Ok(())
        })
    }
}

/// Materialize `prologue(x)` into a contiguous scratch tensor (zero-copy when `None` + contiguous).
fn apply_prologue_tensor(
    ctx: &StepCtx,
    x: &Tensor,
    prologue: LinearPrologue<'_>,
) -> Result<Tensor> {
    match prologue {
        LinearPrologue::None => contiguous(ctx, x),
        LinearPrologue::AdaLnLayerNorm { shift, scale, eps } => {
            let ln = LayerNorm::no_affine(x.dim(-1)?, eps);
            ln.forward_adaln(ctx, x, shift, scale)
        }
        LinearPrologue::AdaLnRmsNorm {
            weight,
            shift,
            scale,
            eps,
        } => {
            let dim = x.dim(-1)?;
            let normed = if let Some(w) = weight {
                // Apply RMSNorm with arbitrary runtime weight tensor + AdaLN modulation.
                apply_adaln_rmsnorm_with_tensor_weight(ctx, x, w, shift, scale, eps)?
            } else {
                let rms = RMSNorm::no_affine(dim, eps);
                rms.forward_adaln(ctx, x, shift, scale)?
            };
            Ok(normed)
        }
        LinearPrologue::SwiGlu { gate_first } => swiglu(ctx, x, gate_first),
        LinearPrologue::SiTU => situ(ctx, x, false),
        LinearPrologue::GeluTanh => gelu_tanh(ctx, x),
        LinearPrologue::Silu => silu(ctx, x),
    }
}

fn apply_adaln_rmsnorm_with_tensor_weight(
    ctx: &StepCtx,
    x: &Tensor,
    weight: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    x.validate_live()?;
    weight.validate_live()?;
    shift.validate_live()?;
    scale.validate_live()?;
    let cols = x.dim(-1)?;
    if weight.numel() != cols {
        return Err(Error::Config(format!(
            "AdaLnRmsNorm weight numel {} != dim {cols}",
            weight.numel()
        )));
    }
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc_like(&x_c)?;
    let rows = x_c.numel() / cols;
    let (shift_rows, rows_per_mod) =
        crate::v1::nn::ops::resolve_rows_per_mod("AdaLnRmsNorm", rows, cols, shift)?;
    let (scale_rows, rows_per_scale) =
        crate::v1::nn::ops::resolve_rows_per_mod("AdaLnRmsNorm", rows, cols, scale)?;
    if rows_per_mod != rows_per_scale {
        return Err(Error::Config(format!(
            "AdaLnRmsNorm shift rows ({shift_rows}) != scale rows ({scale_rows})"
        )));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let w_c = contiguous(ctx, weight)?;
        let sh_c = contiguous(ctx, shift)?;
        let sc_c = contiguous(ctx, scale)?;
        cuda.ops().fused_adaln_rmsnorm_bf16(
            cuda.resolve_va(&out)?,
            cuda.resolve_va(&x_c)?,
            Some(cuda.resolve_va(&w_c)?),
            Some(cuda.resolve_va(&sh_c)?),
            Some(cuda.resolve_va(&sc_c)?),
            rows as i64,
            cols as i32,
            rows_per_mod,
            eps,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let w_vals = ctx.engine().read_tensor_f32_cpu(weight)?;
    let sh_vals = ctx.engine().read_tensor_f32_cpu(shift)?;
    let sc_vals = ctx.engine().read_tensor_f32_cpu(scale)?;
    let rpm = rows_per_mod.max(1) as usize;
    let mut res = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x_vals[r * cols..(r + 1) * cols];
        let mut sq = 0.0f32;
        for &v in row {
            sq += v * v;
        }
        let inv_rms = 1.0f32 / (sq / (cols as f32) + eps).sqrt();
        let mr = (r / rpm).min(shift_rows - 1);
        for c in 0..cols {
            let v = row[c] * inv_rms * w_vals[c];
            res[r * cols + c] = v * (1.0 + sc_vals[mr * cols + c]) + sh_vals[mr * cols + c];
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused C-ABI prologue descriptor paired with its materialized scratch `shift`/`scale` tensors
/// so their lifetime stays explicitly bound until after the quantized GEMM kernel launch.
#[cfg(feature = "cuda")]
struct PreparedPrologue {
    c: CozyInt8Prologue,
    _keep_alive: [Option<Tensor>; 2],
}

#[cfg(feature = "cuda")]
fn build_cozy_int8_prologue(
    ctx: &StepCtx,
    cuda: &crate::v1::engine::CudaEngineInner,
    prologue: &LinearPrologue<'_>,
    rows: usize,
    cols: usize,
) -> Result<Option<PreparedPrologue>> {
    match prologue {
        LinearPrologue::None => Ok(None),
        LinearPrologue::AdaLnLayerNorm { shift, scale, eps } => {
            let (sh_rows, rpm) = resolve_rows_per_mod("CozyInt8Prologue(shift)", rows, cols, shift)?;
            let (sc_rows, rpm2) = resolve_rows_per_mod("CozyInt8Prologue(scale)", rows, cols, scale)?;
            if rpm != rpm2 {
                return Err(Error::Config(format!(
                    "CozyInt8Prologue shift rows ({sh_rows}) != scale rows ({sc_rows})"
                )));
            }
            let sh_c = contiguous(ctx, shift)?;
            let sc_c = contiguous(ctx, scale)?;
            let sh_va = cuda.resolve_va(&sh_c)?;
            let sc_va = cuda.resolve_va(&sc_c)?;
            let stride = if sh_rows > 1 { cols as i64 } else { 0 };
            Ok(Some(PreparedPrologue {
                c: CozyInt8Prologue {
                    scale: sc_va as *const std::ffi::c_void,
                    shift: sh_va as *const std::ffi::c_void,
                    scale_stride: stride,
                    shift_stride: stride,
                    rows_per_entry: rpm as std::ffi::c_int,
                    norm: CozyInt8Prologue::NORM_LAYER,
                    eps: *eps,
                    activation: CozyInt8Prologue::ACT_NONE,
                    up: std::ptr::null(),
                },
                _keep_alive: [Some(sh_c), Some(sc_c)],
            }))
        }
        LinearPrologue::AdaLnRmsNorm {
            weight: None,
            shift,
            scale,
            eps,
        } => {
            let (sh_rows, rpm) = resolve_rows_per_mod("CozyInt8Prologue(shift)", rows, cols, shift)?;
            let (sc_rows, rpm2) = resolve_rows_per_mod("CozyInt8Prologue(scale)", rows, cols, scale)?;
            if rpm != rpm2 {
                return Err(Error::Config(format!(
                    "CozyInt8Prologue shift rows ({sh_rows}) != scale rows ({sc_rows})"
                )));
            }
            let sh_c = contiguous(ctx, shift)?;
            let sc_c = contiguous(ctx, scale)?;
            let sh_va = cuda.resolve_va(&sh_c)?;
            let sc_va = cuda.resolve_va(&sc_c)?;
            let stride = if sh_rows > 1 { cols as i64 } else { 0 };
            Ok(Some(PreparedPrologue {
                c: CozyInt8Prologue {
                    scale: sc_va as *const std::ffi::c_void,
                    shift: sh_va as *const std::ffi::c_void,
                    scale_stride: stride,
                    shift_stride: stride,
                    rows_per_entry: rpm as std::ffi::c_int,
                    norm: CozyInt8Prologue::NORM_RMS,
                    eps: *eps,
                    activation: CozyInt8Prologue::ACT_NONE,
                    up: std::ptr::null(),
                },
                _keep_alive: [Some(sh_c), Some(sc_c)],
            }))
        }
        LinearPrologue::GeluTanh => Ok(Some(PreparedPrologue {
            c: CozyInt8Prologue {
                activation: CozyInt8Prologue::ACT_GELU_TANH,
                ..CozyInt8Prologue::default()
            },
            _keep_alive: [None, None],
        })),
        LinearPrologue::SiTU => Ok(Some(PreparedPrologue {
            c: CozyInt8Prologue {
                activation: CozyInt8Prologue::ACT_SITU,
                ..CozyInt8Prologue::default()
            },
            _keep_alive: [None, None],
        })),
        _ => Ok(None),
    }
}

#[cfg(feature = "cuda")]
fn derive_svdq_rank(
    cuda: &crate::v1::engine::CudaEngineInner,
    weight: &WeightTensor,
    k: usize,
    n: usize,
) -> Result<usize> {
    if let Ok(down_shape) = cuda.resolve_weight_part_shape(weight, "down")
        && down_shape.len() == 2
        && down_shape[1] as usize == k
        && down_shape[0] > 0
    {
        return Ok(down_shape[0] as usize);
    }
    if let Ok(up_shape) = cuda.resolve_weight_part_shape(weight, "up")
        && up_shape.len() == 2
        && up_shape[0] as usize == n
        && up_shape[1] > 0
    {
        return Ok(up_shape[1] as usize);
    }
    Err(Error::Weights(format!(
        "SVDQ weight {:?} missing valid 2D \"down\" ([rank, {k}]) or \"up\" ([{n}, rank]) part metadata",
        weight.key
    )))
}

#[cfg(test)]
mod tests {
    use super::DEFAULT_AUTO_GEMM_CONFIG;

    #[test]
    fn default_auto_gemm_config_enables_per_sm_shape_selection() {
        assert_eq!(
            DEFAULT_AUTO_GEMM_CONFIG, -1,
            "quantized GEMM launchers must pass -1 (auto choose(M, N, K)) rather than hardcoded 0"
        );
    }
}
