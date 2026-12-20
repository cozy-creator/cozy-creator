//! Rotary Positional Embeddings ([`RopeTable`], [`RopeLayout`]) with fused per-head
//! QK-RMSNorm + RoPE dispatch (`strassen::nn`).
//!
//! Supports 1D and N-D multi-axis RoPE (FLUX.2 4-axis, Qwen/H3 3-axis, LTX-2.5 split-half
//! per-head), O(1) zero-copy `slice(range)`, and automatic fused CUDA kernel dispatch
//! (`fused_qk_rmsnorm_rope_bf16` / `fused_rmsnorm_rope_split_per_head_bf16`).

#![forbid(unsafe_code)]

use std::ops::Range;

use crate::v1::ctx::StepCtx;
use crate::v1::nn::norm::RMSNorm;
use crate::v1::nn::ops::contiguous;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::fused_blocks_enabled;
use crate::v1::tensor::{DType, Tensor};
use crate::{Error, Result};
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalBufSlice, MetalDType, RopeParams, to_u32};

/// Pairing convention for rotary positional embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RopeLayout {
    /// Adjacent even/odd pairs `(2i, 2i+1)` (FLUX.2, Qwen-Image-2, MiniMax-H3).
    Interleaved,
    /// Split-half pairs `(i, i + rotary_dim / 2)` (LTX-2.5, Llama, Wan).
    SplitHalf,
}

/// Output bundle of [`RopeTable::split_qkv_norm_rope_quant_int8`] (`cr-369` INT8 variant),
/// matching Strassen Class-A INT8 attention layouts (`crates/strassen/csrc/attn/quant_prep.cu`).
#[derive(Debug, Clone)]
pub struct QuantizedQkvInt8 {
    /// Quantized queries of shape `[B, H_q, seq_q_pad, D]` (`DType::I8`, `seq_q_pad = ceil_div(S, 128) * 128`).
    pub q_i8: Tensor,
    /// Per-16-row query scales of shape `[B * H_q, ceil_div(S, 128) * 8]` (`DType::F32`).
    pub q_scale: Tensor,
    /// Quantized keys of shape `[B, H_kv, seq_k_pad, D]` (`DType::I8`, `seq_k_pad = ceil_div(S, 64) * 64`).
    pub k_i8: Tensor,
    /// Per-64-row key scales of shape `[B * H_kv, ceil_div(S, 64)]` (`DType::F32`).
    pub k_scale: Tensor,
    /// Contiguous values of shape `[B, S, H_kv, D]` (`DType::Bf16`).
    pub v: Tensor,
}

/// Precomputed FP32 cosine/sine RoPE table with zero-copy slicing and fused QK-RMSNorm + RoPE.
#[derive(Debug, Clone)]
pub struct RopeTable {
    cos: Tensor,
    sin: Tensor,
    seq_len: usize,
    rotary_dim: usize,
    layout: RopeLayout,
    per_head: bool,
}

impl RopeTable {
    /// Build a 1D RoPE table for positions `0..seq_len` and even `rotary_dim`.
    pub fn from_1d(
        ctx: &StepCtx,
        seq_len: usize,
        rotary_dim: usize,
        theta: f64,
        layout: RopeLayout,
    ) -> Result<Self> {
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "RopeTable::from_1d requires even positive rotary_dim, got {rotary_dim}"
            )));
        }
        let half = rotary_dim / 2;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / (rotary_dim as f64)))
            .collect();
        let mut cos_vals = Vec::with_capacity(seq_len * half);
        let mut sin_vals = Vec::with_capacity(seq_len * half);
        for pos in 0..seq_len {
            let p = pos as f64;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
        }
        let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
        let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
        Ok(Self {
            cos,
            sin,
            seq_len,
            rotary_dim,
            layout,
            per_head: false,
        })
    }

    /// Build an N-D multi-axis RoPE table (e.g. FLUX.2 4-axis `[32, 32, 32, 32]`, MiniMax-H3
    /// / Qwen 3-axis `[t, h, w]`) from per-token coordinate vectors `positions[token][axis]`.
    pub fn from_nd_axes(
        ctx: &StepCtx,
        positions: &[Vec<f32>],
        axes_dims: &[usize],
        theta: f64,
        layout: RopeLayout,
    ) -> Result<Self> {
        if axes_dims.is_empty() {
            return Err(Error::Config(
                "RopeTable::from_nd_axes requires at least one axis".into(),
            ));
        }
        for (ax, &d) in axes_dims.iter().enumerate() {
            if d == 0 || !d.is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "RopeTable::from_nd_axes axis {ax} dim {d} must be even and positive"
                )));
            }
        }
        let seq_len = positions.len();
        let rotary_dim: usize = axes_dims.iter().sum();
        let half = rotary_dim / 2;
        let axis_inv_freqs: Vec<Vec<f64>> = axes_dims
            .iter()
            .map(|&d| {
                (0..d / 2)
                    .map(|i| 1.0 / theta.powf((2 * i) as f64 / (d as f64)))
                    .collect()
            })
            .collect();

        let mut cos_vals = Vec::with_capacity(seq_len * half);
        let mut sin_vals = Vec::with_capacity(seq_len * half);
        for (tok_idx, pos_vec) in positions.iter().enumerate() {
            if pos_vec.len() != axes_dims.len() {
                return Err(Error::Config(format!(
                    "RopeTable::from_nd_axes token {tok_idx} has {} coordinates != {} axes",
                    pos_vec.len(),
                    axes_dims.len()
                )));
            }
            for (ax, &coord) in pos_vec.iter().enumerate() {
                let p = f64::from(coord);
                for &freq in &axis_inv_freqs[ax] {
                    let angle = p * freq;
                    cos_vals.push(angle.cos() as f32);
                    sin_vals.push(angle.sin() as f32);
                }
            }
        }
        let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
        let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
        Ok(Self {
            cos,
            sin,
            seq_len,
            rotary_dim,
            layout,
            per_head: false,
        })
    }

    /// Wrap precomputed FP32 `cos` / `sin` tables (`[seq, half]` or per-head `[seq, heads, half]`).
    pub fn from_cos_sin(
        cos: Tensor,
        sin: Tensor,
        rotary_dim: usize,
        layout: RopeLayout,
    ) -> Result<Self> {
        cos.validate_live()?;
        sin.validate_live()?;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "RopeTable::from_cos_sin requires even positive rotary_dim, got {rotary_dim}"
            )));
        }
        if cos.shape() != sin.shape() {
            return Err(Error::Config(format!(
                "RopeTable::from_cos_sin shape mismatch: cos={:?}, sin={:?}",
                cos.shape(),
                sin.shape()
            )));
        }
        if cos.dtype() != DType::F32 || sin.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "RopeTable requires F32 cos/sin tables (got cos={}, sin={})",
                cos.dtype(),
                sin.dtype()
            )));
        }
        if !cos.is_contiguous() || !sin.is_contiguous() {
            return Err(Error::Config(
                "RopeTable::from_cos_sin requires contiguous cos and sin tables".into(),
            ));
        }
        let per_head = match cos.ndim() {
            2 => false,
            3 => true,
            r => {
                return Err(Error::Config(format!(
                    "RopeTable expects 2D [seq, half] or 3D [seq, heads, half], got rank {r}"
                )));
            }
        };
        let expected_half = rotary_dim / 2;
        if cos.dim(-1)? != expected_half {
            return Err(Error::Config(format!(
                "RopeTable::from_cos_sin last dim {} != rotary_dim / 2 ({expected_half})",
                cos.dim(-1)?
            )));
        }
        let seq_len = cos.dim(0)?;
        Ok(Self {
            cos,
            sin,
            seq_len,
            rotary_dim,
            layout,
            per_head,
        })
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    #[inline]
    pub fn layout(&self) -> RopeLayout {
        self.layout
    }

    #[inline]
    pub fn cos(&self) -> &Tensor {
        &self.cos
    }

    #[inline]
    pub fn sin(&self) -> &Tensor {
        &self.sin
    }

    /// Copy `cos` and `sin` tables from `src` into `self` in-place (preserving fixed device VAs
    /// across CUDA graph captures when RoPE positions change between calls with identical shape).
    pub fn copy_from(&mut self, ctx: &StepCtx, src: &Self) -> Result<()> {
        if self.seq_len != src.seq_len
            || self.rotary_dim != src.rotary_dim
            || self.layout != src.layout
            || self.per_head != src.per_head
            || self.cos.shape() != src.cos.shape()
        {
            return Err(Error::Config(format!(
                "RopeTable::copy_from mismatch: dst=(seq={}, dim={}, layout={:?}, shape={:?}) vs src=(seq={}, dim={}, layout={:?}, shape={:?})",
                self.seq_len,
                self.rotary_dim,
                self.layout,
                self.cos.shape(),
                src.seq_len,
                src.rotary_dim,
                src.layout,
                src.cos.shape(),
            )));
        }
        crate::v1::nn::ops::copy_into(ctx, &src.cos, &mut self.cos)?;
        crate::v1::nn::ops::copy_into(ctx, &src.sin, &mut self.sin)
    }

    /// Zero-copy O(1) sequence slice of this RoPE table.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let cos = self.cos.slice(0, range.clone())?;
        let sin = self.sin.slice(0, range.clone())?;
        Ok(Self {
            cos,
            sin,
            seq_len: range.end - range.start,
            rotary_dim: self.rotary_dim,
            layout: self.layout,
            per_head: self.per_head,
        })
    }

    /// Fused in-place optional Q/K RMSNorm + RoPE on 4D `[B, S, H, D]` tensors.
    ///
    /// Dispatches `fused_qk_rmsnorm_rope_bf16` (or `fused_rmsnorm_rope_split_per_head_bf16` for
    /// per-head LTX-2.5 tables) in a single kernel launch on CUDA.
    pub fn apply_qk_in_place(
        &self,
        ctx: &StepCtx,
        q: &mut Tensor,
        k: &mut Tensor,
        norm_q: Option<&RMSNorm>,
        norm_k: Option<&RMSNorm>,
    ) -> Result<()> {
        self.apply_inner(ctx, q, Some(k), norm_q, norm_k)
    }

    /// Fused in-place optional RMSNorm + RoPE on a single 4D `[B, S, H, D]` tensor.
    pub fn apply_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        norm: Option<&RMSNorm>,
    ) -> Result<()> {
        self.apply_inner(ctx, x, None, norm, None)
    }

    /// Split a packed QKV projection (`[B, S, total]` or `[S, total]` with
    /// `total >= (heads_q + 2 * heads_kv) * head_dim`) into contiguous `[B, S, H_q, D]` /
    /// `[B, S, H_kv, D]` Q, K, V tensors while applying optional per-head QK-RMSNorm and RoPE.
    ///
    /// On CUDA uses `strassen_fused_qkv_norm_rope` when exported by the sidecar.
    /// `strassen_fused_qkv_norm_rope_bf16` (`cr-369`), reads `qkv` ONCE and executes split +
    /// QK-RMSNorm + RoPE in a single kernel launch. Otherwise falls back transparently to
    /// unfused contiguous split + [`Self::apply_qk_in_place`].
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_norm_rope(
        &self,
        ctx: &StepCtx,
        qkv: &Tensor,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        norm_q: Option<&RMSNorm>,
        norm_k: Option<&RMSNorm>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        qkv.validate_live()?;
        self.cos.validate_live()?;
        self.sin.validate_live()?;
        if heads_q == 0 || heads_kv == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "RopeTable::split_qkv_norm_rope invalid geometry: heads_q={heads_q}, heads_kv={heads_kv}, head_dim={head_dim}"
            )));
        }
        let (batch, seq, qkv_cols, is_2d) = match qkv.ndim() {
            2 => (1usize, qkv.dim(0)?, qkv.dim(1)?, true),
            3 => (qkv.dim(0)?, qkv.dim(1)?, qkv.dim(2)?, false),
            r => {
                return Err(Error::Config(format!(
                    "RopeTable::split_qkv_norm_rope expects 2D [S, C] or 3D [B, S, C] qkv, got rank {r}"
                )));
            }
        };
        let min_cols = (heads_q + 2 * heads_kv) * head_dim;
        if qkv_cols < min_cols {
            return Err(Error::Config(format!(
                "RopeTable::split_qkv_norm_rope qkv last dim {qkv_cols} < (heads_q + 2*heads_kv)*head_dim ({min_cols})"
            )));
        }
        if seq > self.seq_len {
            return Err(Error::Config(format!(
                "RopeTable seq length {} < input seq {seq}",
                self.seq_len
            )));
        }
        if self.rotary_dim > head_dim {
            return Err(Error::Config(format!(
                "RopeTable rotary_dim {} > head_dim {head_dim}",
                self.rotary_dim
            )));
        }
        validate_rope_norm_dim("norm_q", norm_q, heads_q, head_dim)?;
        validate_rope_norm_dim("norm_k", norm_k, heads_kv, head_dim)?;

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() && fused_blocks_enabled() && !self.per_head && qkv.dtype() == DType::Bf16 && head_dim <= 256 {
            let norm_spec = match (norm_q, norm_k) {
                (None, None) => Some((0i32, None, None, 1e-6f32)),
                (Some(nq), Some(nk))
                    if nq.dim == head_dim
                        && nk.dim == head_dim
                        && nq.zero_center == nk.zero_center
                        && (nq.eps - nk.eps).abs() <= f32::EPSILON
                        && nq.weight.as_ref().is_none_or(|w| w.dtype == DType::Bf16)
                        && nk.weight.as_ref().is_none_or(|w| w.dtype == DType::Bf16) =>
                {
                    let mode = if nq.zero_center { 2 } else { 1 };
                    Some((mode, nq.weight.as_ref(), nk.weight.as_ref(), nq.eps))
                }
                _ => None,
            };
            let cuda = ctx.engine().cuda_inner()?;
            if let Some((norm_mode, qw, kw, eps)) = norm_spec
                && cuda.ops().has_fused_blocks()
            {
                let inner_packed = if is_2d {
                    qkv.strides()[1] == 1
                } else {
                    qkv.strides()[2] == 1
                        && (batch == 1 || qkv.strides()[0] == seq * qkv.strides()[1])
                };
                let qkv_src = if inner_packed {
                    qkv.clone()
                } else {
                    let _suppress = ctx.suppress_verified_ops();
                    contiguous(ctx, qkv)?
                };
                let qkv_seq_stride = if is_2d {
                    qkv_src.strides()[0] as i64
                } else {
                    qkv_src.strides()[1] as i64
                };
                let q_out = ctx.alloc([batch, seq, heads_q, head_dim], DType::Bf16)?;
                let k_out = ctx.alloc([batch, seq, heads_kv, head_dim], DType::Bf16)?;
                let v_out = ctx.alloc([batch, seq, heads_kv, head_dim], DType::Bf16)?;
                // Resolve VAs strictly AFTER all scratch allocations.
                let qkv_va = cuda.resolve_va(&qkv_src)?;
                let qw_va = match qw {
                    Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                    None => None,
                };
                let kw_va = match kw {
                    Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                    None => None,
                };
                let cos_va = cuda.resolve_va(&self.cos)?;
                let sin_va = cuda.resolve_va(&self.sin)?;
                let q_va = cuda.resolve_va(&q_out)?;
                let k_va = cuda.resolve_va(&k_out)?;
                let v_va = cuda.resolve_va(&v_out)?;
                cuda.ops().fused_qkv_norm_rope_bf16(
                    qkv_va,
                    qw_va,
                    kw_va,
                    Some(cos_va),
                    Some(sin_va),
                    q_va,
                    k_va,
                    Some(v_va),
                    batch as i32,
                    seq as i32,
                    heads_q as i32,
                    heads_kv as i32,
                    head_dim as i32,
                    self.rotary_dim as i32,
                    qkv_seq_stride,
                    norm_mode,
                    self.layout == RopeLayout::Interleaved,
                    eps,
                    cuda.compute_stream(),
                )?;
                let axis = if is_2d { 1 } else { 2 };
                let (q_dim, kv_dim) = (heads_q * head_dim, heads_kv * head_dim);
                if !qkv.narrow(axis, 0, q_dim)?.is_contiguous() { ctx.record_verified_op("contiguous", &[&q_out]); }
                if !qkv.narrow(axis, q_dim, kv_dim)?.is_contiguous() { ctx.record_verified_op("contiguous", &[&k_out]); }
                if !qkv.narrow(axis, q_dim + kv_dim, kv_dim)?.is_contiguous() { ctx.record_verified_op("contiguous", &[&v_out]); }
                if norm_mode == 2 {
                    ctx.record_verified_op("rms_norm", &[&q_out]);
                    ctx.record_verified_op("rms_norm", &[&k_out]);
                }
                ctx.record_verified_op("rope", &[&q_out, &k_out]);
                return Ok((q_out, k_out, v_out));
            }
        }

        // Unfused fallback: narrow -> contiguous -> view -> QK-RMSNorm + RoPE.
        let axis = if is_2d { 1 } else { 2 };
        let q_dim = heads_q * head_dim;
        let kv_dim = heads_kv * head_dim;
        let mut q = contiguous(ctx, &qkv.narrow(axis, 0, q_dim)?)?
            .view([batch, seq, heads_q, head_dim])?;
        let mut k = contiguous(ctx, &qkv.narrow(axis, q_dim, kv_dim)?)?
            .view([batch, seq, heads_kv, head_dim])?;
        let v = contiguous(ctx, &qkv.narrow(axis, q_dim + kv_dim, kv_dim)?)?
            .view([batch, seq, heads_kv, head_dim])?;

        let has_zero_center =
            norm_q.is_some_and(|n| n.zero_center) || norm_k.is_some_and(|n| n.zero_center);
        if has_zero_center {
            if let Some(nq) = norm_q {
                q = nq.forward(ctx, &q)?;
            }
            if let Some(nk) = norm_k {
                k = nk.forward(ctx, &k)?;
            }
            self.apply_qk_in_place(ctx, &mut q, &mut k, None, None)?;
        } else {
            self.apply_qk_in_place(ctx, &mut q, &mut k, norm_q, norm_k)?;
        }
        Ok((q, k, v))
    }

    /// Split a packed QKV projection, apply optional per-head QK-RMSNorm + RoPE, and quantize Q/K
    /// into Class-A INT8 attention blocks (`Q`: 16-row blocks padded to 128, `K`: 64-row blocks
    /// padded to 64) alongside contiguous BF16 `V` in a single CUDA launch (`cr-369` INT8).
    ///
    /// On CUDA requires a sidecar exporting `strassen_fused_qkv_norm_rope_quant_int8`.
    /// On CPU executes the exact matching reference.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_norm_rope_quant_int8(
        &self,
        ctx: &StepCtx,
        qkv: &Tensor,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        norm_q: Option<&RMSNorm>,
        norm_k: Option<&RMSNorm>,
        k_mean: Option<&Tensor>,
    ) -> Result<QuantizedQkvInt8> {
        qkv.validate_live()?;
        self.cos.validate_live()?;
        self.sin.validate_live()?;
        if !matches!(head_dim, 64 | 128 | 256) {
            return Err(Error::Unsupported(format!(
                "RopeTable::split_qkv_norm_rope_quant_int8 requires head_dim in {{64, 128, 256}}, got {head_dim}"
            )));
        }
        if heads_q == 0 || heads_kv == 0 {
            return Err(Error::Config(format!(
                "RopeTable::split_qkv_norm_rope_quant_int8 requires positive heads_q ({heads_q}) and heads_kv ({heads_kv})"
            )));
        }
        if self.per_head {
            return Err(Error::Unsupported(
                "RopeTable::split_qkv_norm_rope_quant_int8 requires a shared 2D [seq, half_rot] RoPE table"
                    .into(),
            ));
        }
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let (batch, seq, qkv_cols, is_2d) = match qkv.ndim() {
            2 => (1usize, qkv.dim(0)?, qkv.dim(1)?, true),
            3 => (qkv.dim(0)?, qkv.dim(1)?, qkv.dim(2)?, false),
            r => {
                return Err(Error::Config(format!(
                    "RopeTable::split_qkv_norm_rope_quant_int8 expects 2D or 3D qkv, got rank {r}"
                )));
            }
        };
        let min_cols = (heads_q + 2 * heads_kv) * head_dim;
        if qkv_cols < min_cols {
            return Err(Error::Config(format!(
                "RopeTable::split_qkv_norm_rope_quant_int8 qkv last dim {qkv_cols} < {min_cols}"
            )));
        }
        if seq > self.seq_len {
            return Err(Error::Config(format!(
                "RopeTable seq length {} < input seq {seq}",
                self.seq_len
            )));
        }
        if self.rotary_dim > head_dim {
            return Err(Error::Config(format!(
                "RopeTable rotary_dim {} > head_dim {head_dim}",
                self.rotary_dim
            )));
        }
        if let Some(km) = k_mean {
            km.validate_live()?;
            if km.dtype() != DType::F32 || km.numel() != batch * heads_kv * head_dim {
                return Err(Error::Config(format!(
                    "RopeTable::split_qkv_norm_rope_quant_int8 k_mean must be F32 with {} elements (got dtype={}, shape={:?})",
                    batch * heads_kv * head_dim,
                    km.dtype(),
                    km.shape()
                )));
            }
        }

        let num_q_cta = seq.div_ceil(128);
        let seq_q_pad = num_q_cta * 128;
        let num_q_scales = num_q_cta * 8;
        let num_k_blk = seq.div_ceil(64);
        let seq_k_pad = num_k_blk * 64;

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if !fused_blocks_enabled() {
                return Err(Error::Unsupported(
                    "CUDA split_qkv_norm_rope_quant_int8 is unavailable".into(),
                ));
            }
            if qkv.dtype() != DType::Bf16 {
                return Err(Error::Unsupported(format!(
                    "CUDA split_qkv_norm_rope_quant_int8 requires BF16 qkv (got {})",
                    qkv.dtype()
                )));
            }
            let (norm_mode, qw, kw, eps) = match (norm_q, norm_k) {
                (None, None) => (0i32, None, None, 1e-6f32),
                (Some(nq), Some(nk))
                    if nq.dim == head_dim
                        && nk.dim == head_dim
                        && nq.zero_center == nk.zero_center
                        && (nq.eps - nk.eps).abs() <= f32::EPSILON =>
                {
                    let mode = if nq.zero_center { 2 } else { 1 };
                    (mode, nq.weight.as_ref(), nk.weight.as_ref(), nq.eps)
                }
                _ => {
                    return Err(Error::Unsupported(
                        "CUDA split_qkv_norm_rope_quant_int8 requires matching per-head norm_q/norm_k (or both None)"
                            .into(),
                    ));
                }
            };
            let cuda = ctx.engine().cuda_inner()?;
            if !cuda.ops().has_fused_blocks() {
                return Err(Error::Kernel(
                    "loaded sidecar does not export strassen_fused_qkv_norm_rope_quant_int8; rebuild sidecar"
                        .into(),
                ));
            }
            let inner_packed = if is_2d {
                qkv.strides()[1] == 1
            } else {
                qkv.strides()[2] == 1
                    && (batch == 1 || qkv.strides()[0] == seq * qkv.strides()[1])
            };
            let qkv_src = if inner_packed {
                qkv.clone()
            } else {
                contiguous(ctx, qkv)?
            };
            let qkv_seq_stride = if is_2d {
                qkv_src.strides()[0] as i64
            } else {
                qkv_src.strides()[1] as i64
            };
            let km_c = match k_mean {
                Some(km) => Some(contiguous(ctx, km)?),
                None => None,
            };
            let q_i8 = ctx.alloc([batch, heads_q, seq_q_pad, head_dim], DType::I8)?;
            let q_scale = ctx.alloc([batch * heads_q, num_q_scales], DType::F32)?;
            let k_i8 = ctx.alloc([batch, heads_kv, seq_k_pad, head_dim], DType::I8)?;
            let k_scale = ctx.alloc([batch * heads_kv, num_k_blk], DType::F32)?;
            let v = ctx.alloc([batch, seq, heads_kv, head_dim], DType::Bf16)?;

            let qkv_va = cuda.resolve_va(&qkv_src)?;
            let qw_va = match qw {
                Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                None => None,
            };
            let kw_va = match kw {
                Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
                None => None,
            };
            let cos_va = cuda.resolve_va(&self.cos)?;
            let sin_va = cuda.resolve_va(&self.sin)?;
            let km_va = match &km_c {
                Some(km) => Some(cuda.resolve_va(km)?),
                None => None,
            };
            let qi8_va = cuda.resolve_va(&q_i8)?;
            let qs_va = cuda.resolve_va(&q_scale)?;
            let ki8_va = cuda.resolve_va(&k_i8)?;
            let ks_va = cuda.resolve_va(&k_scale)?;
            let v_va = cuda.resolve_va(&v)?;

            cuda.ops().fused_qkv_norm_rope_quant_int8(
                qkv_va,
                qw_va,
                kw_va,
                Some(cos_va),
                Some(sin_va),
                km_va,
                qi8_va,
                qs_va,
                ki8_va,
                ks_va,
                Some(v_va),
                batch as i32,
                seq as i32,
                heads_q as i32,
                heads_kv as i32,
                head_dim as i32,
                self.rotary_dim as i32,
                qkv_seq_stride,
                norm_mode,
                self.layout == RopeLayout::Interleaved,
                eps,
                cuda.compute_stream(),
            )?;
            return Ok(QuantizedQkvInt8 {
                q_i8,
                q_scale,
                k_i8,
                k_scale,
                v,
            });
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            return Err(Error::Unsupported(
                "Metal backend does not support fused INT8 QKV quantization; use split_qkv_norm_rope"
                    .into(),
            ));
        }

        // Exact CPU reference path.
        let (q_bf, k_bf, v) =
            self.split_qkv_norm_rope(ctx, qkv, heads_q, heads_kv, head_dim, norm_q, norm_k)?;
        let q_vals = ctx.engine().read_tensor_f32_cpu(&q_bf)?;
        let k_vals = ctx.engine().read_tensor_f32_cpu(&k_bf)?;
        let km_vals = match k_mean {
            Some(km) => Some(ctx.engine().read_tensor_f32_cpu(km)?),
            None => None,
        };

        let mut q_i8_bytes = vec![0u8; batch * heads_q * seq_q_pad * head_dim];
        let mut q_scales = vec![1e-8f32; batch * heads_q * num_q_scales];
        for b in 0..batch {
            for h in 0..heads_q {
                let bh = b * heads_q + h;
                for blk in 0..num_q_scales {
                    let r0 = blk * 16;
                    let mut amax = 0.0f32;
                    for dr in 0..16 {
                        let r = r0 + dr;
                        if r < seq {
                            let src_base = ((b * seq + r) * heads_q + h) * head_dim;
                            for d in 0..head_dim {
                                amax = amax.max(q_vals[src_base + d].abs());
                            }
                        }
                    }
                    let scale = (amax / 127.0f32).max(1e-8f32);
                    let inv = 1.0f32 / scale;
                    q_scales[bh * num_q_scales + blk] = scale;
                    for dr in 0..16 {
                        let r = r0 + dr;
                        if r < seq {
                            let src_base = ((b * seq + r) * heads_q + h) * head_dim;
                            let dst_base = (bh * seq_q_pad + r) * head_dim;
                            for d in 0..head_dim {
                                let qv = (q_vals[src_base + d] * inv)
                                    .round_ties_even()
                                    .clamp(-127.0, 127.0) as i8;
                                q_i8_bytes[dst_base + d] = qv as u8;
                            }
                        }
                    }
                }
            }
        }

        let mut k_i8_bytes = vec![0u8; batch * heads_kv * seq_k_pad * head_dim];
        let mut k_scales = vec![1e-8f32; batch * heads_kv * num_k_blk];
        for b in 0..batch {
            for h in 0..heads_kv {
                let bh = b * heads_kv + h;
                for blk in 0..num_k_blk {
                    let r0 = blk * 64;
                    let mut amax = 0.0f32;
                    for dr in 0..64 {
                        let r = r0 + dr;
                        if r < seq {
                            let src_base = ((b * seq + r) * heads_kv + h) * head_dim;
                            for d in 0..head_dim {
                                let km = km_vals
                                    .as_ref()
                                    .map_or(0.0f32, |m| m[bh * head_dim + d]);
                                amax = amax.max((k_vals[src_base + d] - km).abs());
                            }
                        }
                    }
                    let scale = (amax / 127.0f32).max(1e-8f32);
                    let inv = 1.0f32 / scale;
                    k_scales[bh * num_k_blk + blk] = scale;
                    for dr in 0..64 {
                        let r = r0 + dr;
                        if r < seq {
                            let src_base = ((b * seq + r) * heads_kv + h) * head_dim;
                            let dst_base = (bh * seq_k_pad + r) * head_dim;
                            for d in 0..head_dim {
                                let km = km_vals
                                    .as_ref()
                                    .map_or(0.0f32, |m| m[bh * head_dim + d]);
                                let kv = ((k_vals[src_base + d] - km) * inv)
                                    .round_ties_even()
                                    .clamp(-127.0, 127.0) as i8;
                                k_i8_bytes[dst_base + d] = kv as u8;
                            }
                        }
                    }
                }
            }
        }

        let q_i8 = ctx.alloc([batch, heads_q, seq_q_pad, head_dim], DType::I8)?;
        let q_scale = ctx.alloc([batch * heads_q, num_q_scales], DType::F32)?;
        let k_i8 = ctx.alloc([batch, heads_kv, seq_k_pad, head_dim], DType::I8)?;
        let k_scale = ctx.alloc([batch * heads_kv, num_k_blk], DType::F32)?;
        ctx.engine().upload_into_tensor_bytes(&q_i8, &q_i8_bytes)?;
        ctx.engine().write_tensor_f32_cpu(&q_scale, &q_scales)?;
        ctx.engine().upload_into_tensor_bytes(&k_i8, &k_i8_bytes)?;
        ctx.engine().write_tensor_f32_cpu(&k_scale, &k_scales)?;

        Ok(QuantizedQkvInt8 {
            q_i8,
            q_scale,
            k_i8,
            k_scale,
            v,
        })
    }

    /// Apply 2D/3D ViT partial RoPE in-place on 4D `[B, S, H, D]` Q (and optional K) tensors,
    /// leaving the trailing `num_suffix_tokens` (e.g. 4 register + 1 cls = 5) unrotated and
    /// channels `rotary_dim..head_dim` untouched. Supports both FP32 and BF16 activations.
    pub fn apply_qk_with_suffix_in_place(
        &self,
        ctx: &StepCtx,
        q: &mut Tensor,
        k: Option<&mut Tensor>,
        num_suffix_tokens: usize,
    ) -> Result<()> {
        q.validate_live()?;
        self.cos.validate_live()?;
        self.sin.validate_live()?;
        if self.per_head {
            return Err(Error::Unsupported(
                "RopeTable::apply_qk_with_suffix_in_place requires a shared 2D [rot_seq, half_rot] table".into(),
            ));
        }
        if q.ndim() != 4 {
            return Err(Error::Config(format!(
                "RopeTable expects 4D [B, S, H, D] q tensor, got {:?}",
                q.shape()
            )));
        }
        #[allow(unused_variables)]
        let (batch, seq, heads, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        if num_suffix_tokens > seq {
            return Err(Error::Config(format!(
                "RopeTable num_suffix_tokens {num_suffix_tokens} > seq {seq}"
            )));
        }
        let rot_seq = seq - num_suffix_tokens;
        if rot_seq > self.seq_len {
            return Err(Error::Config(format!(
                "RopeTable seq length {} < rotated prefix length {rot_seq} (seq={seq}, suffix={num_suffix_tokens})",
                self.seq_len
            )));
        }
        if self.rotary_dim > head_dim {
            return Err(Error::Config(format!(
                "RopeTable rotary_dim {} > head_dim {head_dim}",
                self.rotary_dim
            )));
        }
        validate_rope_inner_strides("q", q, head_dim)?;
        if let Some(ref kt) = k {
            kt.validate_live()?;
            if kt.ndim() != 4
                || kt.dim(0)? != batch
                || kt.dim(1)? != seq
                || kt.dim(3)? != head_dim
            {
                return Err(Error::Config(format!(
                    "RopeTable k shape {:?} incompatible with q shape {:?}",
                    kt.shape(),
                    q.shape()
                )));
            }
            if kt.dtype() != q.dtype() {
                return Err(Error::Config(format!(
                    "RopeTable q/k dtype mismatch: q={}, k={}",
                    q.dtype(),
                    kt.dtype()
                )));
            }
            validate_rope_inner_strides("k", kt, head_dim)?;
        }
        if rot_seq == 0 {
            return Ok(());
        }
        let _verify = match k.as_deref() {
            Some(kt) => ctx.enter_verified_op("rope", &[q, kt]),
            None => ctx.enter_verified_op("rope", &[q]),
        };

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            let dt = MetalDType::from_dtype(q.dtype())?;
            let metal = ctx.engine().metal_inner()?;
            let (cos_buf, cos_off) = metal.resolve_tensor(&self.cos)?;
            let (sin_buf, sin_off) = metal.resolve_tensor(&self.sin)?;
            let interleaved = self.layout == RopeLayout::Interleaved;
            let (q_buf, q_off) = metal.resolve_tensor_mut(q)?;
            let q_params = RopeParams {
                batch: to_u32(batch, "rope.batch")?,
                rot_seq: to_u32(rot_seq, "rope.rot_seq")?,
                heads: to_u32(heads, "rope.heads")?,
                head_dim: to_u32(head_dim, "rope.head_dim")?,
                rotary_dim: to_u32(self.rotary_dim, "rope.rotary_dim")?,
                seq_stride: to_u32(q.strides()[1], "rope.q_seq_stride")?,
                batch_stride: to_u32(q.strides()[0], "rope.q_batch_stride")?,
                per_head: 0,
                cos_seq_stride: to_u32(self.cos.strides()[0], "rope.cos_seq_stride")?,
                cos_head_stride: 0,
                _p0: 0,
                _p1: 0,
            };
            metal.ctx().rope_in_place(
                MetalBufSlice::new(&q_buf, q_off),
                MetalBufSlice::new(&cos_buf, cos_off),
                MetalBufSlice::new(&sin_buf, sin_off),
                q_params,
                interleaved,
                dt,
            )?;
            if let Some(kt) = k {
                let (k_buf, k_off) = metal.resolve_tensor_mut(kt)?;
                let k_params = RopeParams {
                    heads: to_u32(kt.dim(2)?, "rope.k_heads")?,
                    seq_stride: to_u32(kt.strides()[1], "rope.k_seq_stride")?,
                    batch_stride: to_u32(kt.strides()[0], "rope.k_batch_stride")?,
                    ..q_params
                };
                metal.ctx().rope_in_place(
                    MetalBufSlice::new(&k_buf, k_off),
                    MetalBufSlice::new(&cos_buf, cos_off),
                    MetalBufSlice::new(&sin_buf, sin_off),
                    k_params,
                    interleaved,
                    dt,
                )?;
            }
            return Ok(());
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let is_fp32 = match q.dtype() {
                DType::Bf16 => false,
                DType::F32 => true,
                dt => {
                    return Err(Error::Unsupported(format!(
                        "CUDA RopeTable::apply_qk_with_suffix_in_place requires BF16 or F32 (got {dt})"
                    )));
                }
            };
            let cuda = ctx.engine().cuda_inner()?;
            let cos_va = cuda.resolve_va(&self.cos)?;
            let sin_va = cuda.resolve_va(&self.sin)?;
            let q_va = cuda.resolve_va(q)?;
            let q_seq_stride = q.strides()[1] as i64;
            let interleaved = self.layout == RopeLayout::Interleaved;
            let can_pair = k.as_ref().is_some_and(|kt| kt.dim(2).ok() == Some(heads));
            if can_pair && let Some(kt) = k {
                let k_va = cuda.resolve_va(kt)?;
                let k_seq_stride = kt.strides()[1] as i64;
                return cuda.ops().vit_rope_nd_f32_bf16(
                    q_va,
                    Some(k_va),
                    cos_va,
                    sin_va,
                    batch as i32,
                    seq as i32,
                    num_suffix_tokens as i32,
                    heads as i32,
                    head_dim as i32,
                    self.rotary_dim as i32,
                    q_seq_stride,
                    k_seq_stride,
                    interleaved,
                    is_fp32,
                    cuda.compute_stream(),
                );
            }
            cuda.ops().vit_rope_nd_f32_bf16(
                q_va,
                None,
                cos_va,
                sin_va,
                batch as i32,
                seq as i32,
                num_suffix_tokens as i32,
                heads as i32,
                head_dim as i32,
                self.rotary_dim as i32,
                q_seq_stride,
                q_seq_stride,
                interleaved,
                is_fp32,
                cuda.compute_stream(),
            )?;
            if let Some(kt) = k {
                let k_heads = kt.dim(2)?;
                let k_va = cuda.resolve_va(kt)?;
                let k_seq_stride = kt.strides()[1] as i64;
                cuda.ops().vit_rope_nd_f32_bf16(
                    k_va,
                    None,
                    cos_va,
                    sin_va,
                    batch as i32,
                    seq as i32,
                    num_suffix_tokens as i32,
                    k_heads as i32,
                    head_dim as i32,
                    self.rotary_dim as i32,
                    k_seq_stride,
                    k_seq_stride,
                    interleaved,
                    is_fp32,
                    cuda.compute_stream(),
                )?;
            }
            return Ok(());
        }

        if ctx.engine().is_dry_run() {
            let outs: &[&Tensor] = match k { Some(kt) => &[q, kt], None => &[q] };
            ctx.record_dry_run_op("rope", outs, outs, None);
            return Ok(());
        }

        let cos_vals = ctx.engine().read_tensor_f32_cpu(&self.cos)?;
        let sin_vals = ctx.engine().read_tensor_f32_cpu(&self.sin)?;
        let half = self.rotary_dim / 2;
        let apply_one = |tensor: &mut Tensor| -> Result<()> {
            let t_heads = tensor.dim(2)?;
            let mut vals = ctx.engine().read_tensor_f32_cpu(tensor)?;
            for b in 0..batch {
                for s in 0..rot_seq {
                    let cs_base = s * half;
                    for h in 0..t_heads {
                        let base = ((b * seq + s) * t_heads + h) * head_dim;
                        match self.layout {
                            RopeLayout::Interleaved => {
                                for i in 0..half {
                                    let x0 = vals[base + 2 * i];
                                    let x1 = vals[base + 2 * i + 1];
                                    let c = cos_vals[cs_base + i];
                                    let sn = sin_vals[cs_base + i];
                                    vals[base + 2 * i] = x0 * c - x1 * sn;
                                    vals[base + 2 * i + 1] = x0 * sn + x1 * c;
                                }
                            }
                            RopeLayout::SplitHalf => {
                                for i in 0..half {
                                    let x0 = vals[base + i];
                                    let x1 = vals[base + half + i];
                                    let c = cos_vals[cs_base + i];
                                    let sn = sin_vals[cs_base + i];
                                    vals[base + i] = x0 * c - x1 * sn;
                                    vals[base + half + i] = x0 * sn + x1 * c;
                                }
                            }
                        }
                    }
                }
            }
            ctx.engine().write_tensor_f32_cpu(tensor, &vals)
        };
        apply_one(q)?;
        if let Some(kt) = k {
            apply_one(kt)?;
        }
        Ok(())
    }

    fn apply_inner(
        &self,
        ctx: &StepCtx,
        q: &mut Tensor,
        #[cfg_attr(not(feature = "metal"), allow(unused_mut))] mut k: Option<&mut Tensor>,
        norm_q: Option<&RMSNorm>,
        norm_k: Option<&RMSNorm>,
    ) -> Result<()> {
        q.validate_live()?;
        self.cos.validate_live()?;
        self.sin.validate_live()?;
        if q.ndim() != 4 {
            return Err(Error::Config(format!(
                "RopeTable expects 4D [B, S, H, D] q tensor, got {:?}",
                q.shape()
            )));
        }
        #[allow(unused_variables)]
        let (batch, seq, heads, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        if seq > self.seq_len {
            return Err(Error::Config(format!(
                "RopeTable seq length {} < input seq {seq}",
                self.seq_len
            )));
        }
        if self.rotary_dim > head_dim {
            return Err(Error::Config(format!(
                "RopeTable rotary_dim {} > head_dim {head_dim}",
                self.rotary_dim
            )));
        }
        validate_rope_inner_strides("q", q, head_dim)?;
        validate_rope_norm_dim("norm_q", norm_q, heads, head_dim)?;

        if let Some(ref kt) = k {
            kt.validate_live()?;
            if kt.ndim() != 4
                || kt.dim(0)? != batch
                || kt.dim(1)? != seq
                || kt.dim(3)? != head_dim
            {
                return Err(Error::Config(format!(
                    "RopeTable k shape {:?} incompatible with q shape {:?}",
                    kt.shape(),
                    q.shape()
                )));
            }
            if kt.dtype() != q.dtype() {
                return Err(Error::Config(format!(
                    "RopeTable q/k dtype mismatch: q={}, k={}",
                    q.dtype(),
                    kt.dtype()
                )));
            }
            validate_rope_inner_strides("k", kt, head_dim)?;
            validate_rope_norm_dim("norm_k", norm_k, kt.dim(2)?, head_dim)?;
        }
        if self.per_head {
            let tbl_heads = self.cos.dim(1)?;
            if tbl_heads != heads {
                return Err(Error::Config(format!(
                    "per-head RopeTable heads {tbl_heads} != q heads {heads}"
                )));
            }
            if let Some(ref kt) = k
                && tbl_heads != kt.dim(2)?
            {
                return Err(Error::Config(format!(
                    "per-head RopeTable heads {tbl_heads} != k heads {}",
                    kt.dim(2)?
                )));
            }
        }
        let eps = norm_q
            .map(|n| n.eps)
            .or_else(|| norm_k.map(|n| n.eps))
            .unwrap_or(1e-6);
        let _verify = match k.as_deref() {
            Some(kt) => ctx.enter_verified_op("rope", &[q, kt]),
            None => ctx.enter_verified_op("rope", &[q]),
        };

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            if let Some(nq) = norm_q {
                ctx.scope(|s| {
                    let normed = if nq.dim == head_dim {
                        nq.forward(s, q)?
                    } else {
                        let flat = q.contiguous(s)?.view([batch, seq, heads * head_dim])?;
                        nq.forward(s, &flat)?.view([batch, seq, heads, head_dim])?
                    };
                    crate::v1::nn::ops::copy_into(s, &normed, q)
                })?;
            }
            if let (Some(kt), Some(nk)) = (k.as_deref_mut(), norm_k) {
                let k_heads = kt.dim(2)?;
                ctx.scope(|s| {
                    let normed = if nk.dim == head_dim {
                        nk.forward(s, kt)?
                    } else {
                        let flat = kt.contiguous(s)?.view([batch, seq, k_heads * head_dim])?;
                        nk.forward(s, &flat)?.view([batch, seq, k_heads, head_dim])?
                    };
                    crate::v1::nn::ops::copy_into(s, &normed, kt)
                })?;
            }
            let dt = MetalDType::from_dtype(q.dtype())?;
            let metal = ctx.engine().metal_inner()?;
            let (cos_buf, cos_off) = metal.resolve_tensor(&self.cos)?;
            let (sin_buf, sin_off) = metal.resolve_tensor(&self.sin)?;
            let interleaved = self.layout == RopeLayout::Interleaved;
            let cos_head_stride = if self.per_head {
                to_u32(self.cos.strides()[1], "rope.cos_head_stride")?
            } else {
                0
            };
            let (q_buf, q_off) = metal.resolve_tensor_mut(q)?;
            let q_params = RopeParams {
                batch: to_u32(batch, "rope.batch")?,
                rot_seq: to_u32(seq, "rope.rot_seq")?,
                heads: to_u32(heads, "rope.heads")?,
                head_dim: to_u32(head_dim, "rope.head_dim")?,
                rotary_dim: to_u32(self.rotary_dim, "rope.rotary_dim")?,
                seq_stride: to_u32(q.strides()[1], "rope.q_seq_stride")?,
                batch_stride: to_u32(q.strides()[0], "rope.q_batch_stride")?,
                per_head: u32::from(self.per_head),
                cos_seq_stride: to_u32(self.cos.strides()[0], "rope.cos_seq_stride")?,
                cos_head_stride,
                _p0: 0,
                _p1: 0,
            };
            metal.ctx().rope_in_place(
                MetalBufSlice::new(&q_buf, q_off),
                MetalBufSlice::new(&cos_buf, cos_off),
                MetalBufSlice::new(&sin_buf, sin_off),
                q_params,
                interleaved,
                dt,
            )?;
            if let Some(kt) = k {
                let (k_buf, k_off) = metal.resolve_tensor_mut(kt)?;
                let k_params = RopeParams {
                    heads: to_u32(kt.dim(2)?, "rope.k_heads")?,
                    seq_stride: to_u32(kt.strides()[1], "rope.k_seq_stride")?,
                    batch_stride: to_u32(kt.strides()[0], "rope.k_batch_stride")?,
                    ..q_params
                };
                metal.ctx().rope_in_place(
                    MetalBufSlice::new(&k_buf, k_off),
                    MetalBufSlice::new(&cos_buf, cos_off),
                    MetalBufSlice::new(&sin_buf, sin_off),
                    k_params,
                    interleaved,
                    dt,
                )?;
            }
            return Ok(());
        }

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if norm_q.is_some_and(|n| n.zero_center) || norm_k.is_some_and(|n| n.zero_center) {
                return Err(Error::Unsupported(
                    "CUDA fused QK-RMSNorm+RoPE does not support zero_center RMSNorm; apply norm.forward() before RopeTable::apply_qk_in_place(..., None, None)"
                        .into(),
                ));
            }
            if q.dtype() != DType::Bf16 && q.dtype() != DType::F32 {
                return Err(Error::Unsupported(format!(
                    "CUDA RopeTable requires BF16 or F32 (got {})",
                    q.dtype()
                )));
            }
            if self.per_head {
                if q.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA per-head RopeTable currently requires BF16 (got {})",
                        q.dtype()
                    )));
                }
                if self.layout != RopeLayout::SplitHalf {
                    return Err(Error::Unsupported(
                        "CUDA per-head RopeTable requires RopeLayout::SplitHalf".into(),
                    ));
                }
                if self.rotary_dim != head_dim {
                    return Err(Error::Unsupported(format!(
                        "CUDA per-head RopeTable requires rotary_dim ({}) == head_dim ({head_dim})",
                        self.rotary_dim
                    )));
                }
            }
            let cuda = ctx.engine().cuda_inner()?;
            let cos_va = cuda.resolve_va(&self.cos)?;
            let sin_va = cuda.resolve_va(&self.sin)?;

            // Check whether Q and K can be fused in a single paired kernel launch:
            // requires matching head count, matching norm presence, matching norm width mode, and matching eps.
            let can_pair = match &k {
                Some(kt) => {
                    let k_heads = kt.dim(2)?;
                    let same_heads = k_heads == heads;
                    let same_norm_kind = match (norm_q, norm_k) {
                        (None, None) => true,
                        (Some(nq), Some(nk)) => {
                            nq.dim == nk.dim && (nq.eps - nk.eps).abs() <= f32::EPSILON
                        }
                        _ => false,
                    };
                    same_heads && same_norm_kind
                }
                None => false,
            };

            if can_pair && let Some(kt) = k {
                return self.apply_cuda_dispatch(
                    cuda,
                    q,
                    Some(kt),
                    norm_q,
                    norm_k,
                    cos_va,
                    sin_va,
                    batch,
                    seq,
                    heads,
                    head_dim,
                );
            }

            self.apply_cuda_dispatch(
                cuda,
                q,
                None,
                norm_q,
                None,
                cos_va,
                sin_va,
                batch,
                seq,
                heads,
                head_dim,
            )?;
            if let Some(kt) = k {
                let k_heads = kt.dim(2)?;
                self.apply_cuda_dispatch(
                    cuda,
                    kt,
                    None,
                    norm_k,
                    None,
                    cos_va,
                    sin_va,
                    batch,
                    seq,
                    k_heads,
                    head_dim,
                )?;
            }
            return Ok(());
        }

        if ctx.engine().is_dry_run() {
            let outs: &[&Tensor] = match k { Some(kt) => &[q, kt], None => &[q] };
            ctx.record_dry_run_op("rope", outs, outs, None);
            return Ok(());
        }

        // CPU exact FP32 reference path
        let cos_vals = ctx.engine().read_tensor_f32_cpu(&self.cos)?;
        let sin_vals = ctx.engine().read_tensor_f32_cpu(&self.sin)?;
        let half = self.rotary_dim / 2;

        let apply_one = |tensor: &mut Tensor, norm: Option<&RMSNorm>| -> Result<()> {
            let t_heads = tensor.dim(2)?;
            let mut vals = ctx.engine().read_tensor_f32_cpu(tensor)?;
            let norm_w = match norm.and_then(|n| n.weight.as_ref()) {
                Some(w) => Some(ctx.engine().read_weight_f32_cpu(w)?),
                None => None,
            };
            let full_width_norm = norm.is_some_and(|n| n.dim == t_heads * head_dim);
            let zero_center = norm.is_some_and(|n| n.zero_center);
            let norm_eps = norm.map_or(eps, |n| n.eps);

            for b in 0..batch {
                for s in 0..seq {
                    if full_width_norm {
                        let tok_base = (b * seq + s) * t_heads * head_dim;
                        let width = t_heads * head_dim;
                        let mut sq = 0.0f32;
                        for i in 0..width {
                            sq += vals[tok_base + i] * vals[tok_base + i];
                        }
                        let inv = 1.0f32 / (sq / (width as f32) + norm_eps).sqrt();
                        for i in 0..width {
                            let w = norm_w
                                .as_ref()
                                .map_or(1.0, |v| if zero_center { 1.0 + v[i] } else { v[i] });
                            vals[tok_base + i] = vals[tok_base + i] * inv * w;
                        }
                    }
                    for h in 0..t_heads {
                        let base = ((b * seq + s) * t_heads + h) * head_dim;
                        if norm.is_some() && !full_width_norm {
                            let mut sq = 0.0f32;
                            for d in 0..head_dim {
                                sq += vals[base + d] * vals[base + d];
                            }
                            let inv = 1.0f32 / (sq / (head_dim as f32) + norm_eps).sqrt();
                            for d in 0..head_dim {
                                let w = norm_w
                                    .as_ref()
                                    .map_or(1.0, |v| if zero_center { 1.0 + v[d] } else { v[d] });
                                vals[base + d] = vals[base + d] * inv * w;
                            }
                        }
                        let cs_base = if self.per_head {
                            (s * t_heads + h) * half
                        } else {
                            s * half
                        };
                        match self.layout {
                            RopeLayout::Interleaved => {
                                for i in 0..half {
                                    let x0 = vals[base + 2 * i];
                                    let x1 = vals[base + 2 * i + 1];
                                    let c = cos_vals[cs_base + i];
                                    let sn = sin_vals[cs_base + i];
                                    vals[base + 2 * i] = x0 * c - x1 * sn;
                                    vals[base + 2 * i + 1] = x0 * sn + x1 * c;
                                }
                            }
                            RopeLayout::SplitHalf => {
                                for i in 0..half {
                                    let x0 = vals[base + i];
                                    let x1 = vals[base + half + i];
                                    let c = cos_vals[cs_base + i];
                                    let sn = sin_vals[cs_base + i];
                                    vals[base + i] = x0 * c - x1 * sn;
                                    vals[base + half + i] = x0 * sn + x1 * c;
                                }
                            }
                        }
                    }
                }
            }
            ctx.engine().write_tensor_f32_cpu(tensor, &vals)
        };

        apply_one(q, norm_q)?;
        if let Some(kt) = k {
            apply_one(kt, norm_k)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn apply_cuda_dispatch(
        &self,
        cuda: &crate::v1::engine::CudaEngineInner,
        q: &Tensor,
        k: Option<&Tensor>,
        norm_q: Option<&RMSNorm>,
        norm_k: Option<&RMSNorm>,
        cos_va: crate::cuda_ffi::CuDevicePtr,
        sin_va: crate::cuda_ffi::CuDevicePtr,
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let q_va = cuda.resolve_va(q)?;
        let k_va = match k {
            Some(kt) => Some(cuda.resolve_va(kt)?),
            None => None,
        };
        let q_seq_stride = q.strides()[1] as i64;
        let k_seq_stride = k.map_or(q_seq_stride, |kt| kt.strides()[1] as i64);
        let interleaved = self.layout == RopeLayout::Interleaved;
        let full_width = heads * head_dim;
        let is_fp32 = q.dtype() == DType::F32;

        // Case 0: Strict-FP32 Q/K optional RMSNorm + full/partial RoPE via `strassen_vae_3d.cu`.
        if is_fp32 {
            if let Some(nq) = norm_q {
                if !q.is_contiguous() || k.is_some_and(|kt| !kt.is_contiguous()) {
                    return Err(Error::Config(
                        "CUDA FP32 RMSNorm + RoPE requires contiguous Q/K tensors".into(),
                    ));
                }
                let qw_va = match &nq.weight {
                    Some(w) => {
                        if w.dtype != DType::F32 {
                            return Err(Error::Config(format!(
                                "CUDA FP32 RMSNorm + RoPE requires F32 q weight (got {})",
                                w.dtype
                            )));
                        }
                        Some(cuda.resolve_va(w.as_tensor())?)
                    }
                    None => None,
                };
                let kw_va = match norm_k.and_then(|nk| nk.weight.as_ref()) {
                    Some(w) => {
                        if w.dtype != DType::F32 {
                            return Err(Error::Config(format!(
                                "CUDA FP32 RMSNorm + RoPE requires F32 k weight (got {})",
                                w.dtype
                            )));
                        }
                        Some(cuda.resolve_va(w.as_tensor())?)
                    }
                    None => None,
                };
                let (norm_rows, norm_dim) = if nq.dim == full_width && full_width != head_dim {
                    ((batch * seq) as i64, full_width as i32)
                } else {
                    ((batch * seq * heads) as i64, head_dim as i32)
                };
                cuda.ops().rmsnorm_fp32(
                    q_va,
                    qw_va,
                    q_va,
                    norm_rows,
                    norm_dim,
                    nq.eps,
                    cuda.compute_stream(),
                )?;
                if let Some(kv) = k_va {
                    cuda.ops().rmsnorm_fp32(
                        kv,
                        kw_va,
                        kv,
                        norm_rows,
                        norm_dim,
                        nq.eps,
                        cuda.compute_stream(),
                    )?;
                }
            }
            return cuda.ops().vit_rope_nd_f32_bf16(
                q_va,
                k_va,
                cos_va,
                sin_va,
                batch as i32,
                seq as i32,
                0,
                heads as i32,
                head_dim as i32,
                self.rotary_dim as i32,
                q_seq_stride,
                k_seq_stride,
                interleaved,
                true,
                cuda.compute_stream(),
            );
        }

        // Case 1: Pure RoPE (no RMSNorm requested). Never route through fused RMSNorm+RoPE!
        let Some(nq) = norm_q else {
            if self.per_head {
                return cuda.ops().rope_split_per_head_bf16(
                    q_va,
                    k_va,
                    cos_va,
                    sin_va,
                    batch as i32,
                    seq as i32,
                    heads as i32,
                    head_dim as i32,
                    q_seq_stride,
                    k_seq_stride,
                    cuda.compute_stream(),
                );
            }
            if self.rotary_dim != head_dim {
                return cuda.ops().vit_rope_nd_f32_bf16(
                    q_va,
                    k_va,
                    cos_va,
                    sin_va,
                    batch as i32,
                    seq as i32,
                    0,
                    heads as i32,
                    head_dim as i32,
                    self.rotary_dim as i32,
                    q_seq_stride,
                    k_seq_stride,
                    interleaved,
                    false,
                    cuda.compute_stream(),
                );
            }
            return cuda.ops().rope_4d_bf16(
                q_va,
                k_va,
                cos_va,
                sin_va,
                batch as i32,
                seq as i32,
                heads as i32,
                head_dim as i32,
                q_seq_stride,
                k_seq_stride,
                interleaved,
                cuda.compute_stream(),
            );
        };

        let qw_va = match &nq.weight {
            Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
            None => None,
        };
        let kw_va = match norm_k.and_then(|nk| nk.weight.as_ref()) {
            Some(w) => Some(cuda.resolve_va(w.as_tensor())?),
            None => None,
        };
        let is_full_width_norm = nq.dim == full_width && full_width != head_dim;

        // Case 2: Per-head split-half table (LTX-2.5).
        if self.per_head {
            if is_full_width_norm || heads == 1 {
                return cuda.ops().fused_rmsnorm_rope_split_per_head_bf16(
                    q_va,
                    k_va,
                    qw_va,
                    kw_va,
                    cos_va,
                    sin_va,
                    batch as i32,
                    seq as i32,
                    heads as i32,
                    head_dim as i32,
                    q_seq_stride,
                    k_seq_stride,
                    nq.eps,
                    cuda.compute_stream(),
                );
            }
            // Per-head RMSNorm + per-head split-half RoPE (unfused so norm width matches `head_dim`).
            let tokens = (batch * seq) as i64;
            cuda.ops().qk_rms_norm_bf16(
                q_va,
                qw_va.unwrap_or(0),
                q_va,
                tokens,
                heads as i32,
                head_dim as i32,
                q_seq_stride,
                nq.eps,
                cuda.compute_stream(),
            )?;
            if let Some(kv) = k_va {
                cuda.ops().qk_rms_norm_bf16(
                    kv,
                    kw_va.unwrap_or(0),
                    kv,
                    tokens,
                    heads as i32,
                    head_dim as i32,
                    k_seq_stride,
                    nq.eps,
                    cuda.compute_stream(),
                )?;
            }
            return cuda.ops().rope_split_per_head_bf16(
                q_va,
                k_va,
                cos_va,
                sin_va,
                batch as i32,
                seq as i32,
                heads as i32,
                head_dim as i32,
                q_seq_stride,
                k_seq_stride,
                cuda.compute_stream(),
            );
        }

        // Case 3: Shared 2D RoPE table with full-width RMSNorm (`dim == heads * head_dim`).
        if is_full_width_norm {
            if !q.is_contiguous() || k.is_some_and(|kt| !kt.is_contiguous()) {
                return Err(Error::Config(
                    "CUDA full-width RMSNorm + RoPE requires contiguous Q/K tensors".into(),
                ));
            }
            if self.rotary_dim != head_dim {
                return Err(Error::Unsupported(format!(
                    "CUDA full-width RMSNorm + partial RoPE (rotary_dim={} < head_dim={head_dim}) is not supported",
                    self.rotary_dim
                )));
            }
            let tokens = (batch * seq) as i64;
            cuda.ops().rms_norm_bf16(
                q_va,
                qw_va,
                q_va,
                tokens,
                full_width as i32,
                nq.eps,
                cuda.compute_stream(),
            )?;
            if let Some(kv) = k_va {
                cuda.ops().rms_norm_bf16(
                    kv,
                    kw_va,
                    kv,
                    tokens,
                    full_width as i32,
                    nq.eps,
                    cuda.compute_stream(),
                )?;
            }
            return cuda.ops().rope_4d_bf16(
                q_va,
                k_va,
                cos_va,
                sin_va,
                batch as i32,
                seq as i32,
                heads as i32,
                head_dim as i32,
                q_seq_stride,
                k_seq_stride,
                interleaved,
                cuda.compute_stream(),
            );
        }

        // Case 4: Shared 2D RoPE table with per-head RMSNorm (`dim == head_dim`) — single fused kernel!
        cuda.ops().fused_qk_rmsnorm_rope_bf16(
            q_va,
            k_va,
            qw_va,
            kw_va,
            cos_va,
            sin_va,
            batch as i32,
            seq as i32,
            heads as i32,
            head_dim as i32,
            self.rotary_dim as i32,
            q_seq_stride,
            k_seq_stride,
            interleaved,
            nq.eps,
            cuda.compute_stream(),
        )
    }
}

fn validate_rope_inner_strides(name: &str, t: &Tensor, head_dim: usize) -> Result<()> {
    let strides = t.strides();
    if strides[3] != 1
        || (t.shape()[2] > 1 && strides[2] != head_dim)
        || (t.shape()[0] > 1 && strides[0] != t.shape()[1] * strides[1])
    {
        return Err(Error::Config(format!(
            "RopeTable {name} requires packed [H, D] inner strides and contiguous batch stride (got shape={:?}, strides={:?}); call contiguous(ctx) first",
            t.shape(),
            strides
        )));
    }
    Ok(())
}

fn validate_rope_norm_dim(
    name: &str,
    norm: Option<&RMSNorm>,
    heads: usize,
    head_dim: usize,
) -> Result<()> {
    if let Some(n) = norm
        && n.dim != head_dim
        && n.dim != heads * head_dim
    {
        return Err(Error::Config(format!(
            "RopeTable {name} dim {} must equal either head_dim ({head_dim}) or heads*head_dim ({})",
            n.dim,
            heads * head_dim
        )));
    }
    Ok(())
}
