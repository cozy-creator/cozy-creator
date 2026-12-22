//! Safe, zero-unsafe Rust wrappers over Cozy's vendored MIT `ggml-cuda` LLM kernel subset
//! (`cr-401` M2A, pinned by `strassen-kernels/UPSTREAM-PINS.toml [pins.llama_cpp]`).
//!
//! All FFI pointer marshaling lives exclusively inside `crates/strassen/src/cuda_ffi.rs`;
//! this module is strictly `#![forbid(unsafe_code)]` and allocates all transient scratch
//! exclusively through Strassen's `StepCtx` (`varena`).

#![forbid(unsafe_code)]

use crate::tensor::DType;
use crate::v1::ctx::StepCtx;
use crate::v1::tensor::Tensor;
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    GgmlFattnVecLaunch, GgmlGdnLaunch, GgmlMmqLaunch, GgmlMmvqLaunch, GgmlRopeLaunch,
    GgmlSsmConvLaunch, GgmlSsmConvStateLaunch, GgmlTopkMoeLaunch,
};

/// Upstream `MATRIX_ROW_PADDING` required by `ggml-cuda` Q8_1 / MMQ activation quantization
/// and as trailing zero-padding at the end of quantized weight slabs.
pub const GGML_MATRIX_ROW_PADDING: usize = 512;

/// Elements per `block_q8_1` activation block (`QK8_1`).
pub const GGML_QK8_1: usize = 32;

/// Byte size of one `block_q8_1` (`half2 ds` + `int8_t qs[32]`).
pub const GGML_BLOCK_Q8_1_BYTES: usize = 36;

/// Byte size of one `ggml_cuda_mm_id_tile_spec` struct (`mmid.cuh`).
pub const GGML_MMID_TILE_SPEC_BYTES: usize = 16;

/// Maximum dense or MoE batch size accepted by `mmvq` (`MMVQ_MAX_BATCH_SIZE`).
pub const GGML_MMVQ_MAX_BATCH_SIZE: usize = 8;

/// Exact `enum ggml_type` discriminants locked to `llama.cpp` `b13235`
/// (`6790357d4f99d81e3ead72b4e7f64e33467d6066`, verified by compile-time `static_assert`s
/// in `crates/strassen-kernels/csrc/shims/ggml_cuda_stubs.cpp`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    I32 = 26,
    Bf16 = 30,
    F8E4m3 = 43,
}

impl GgmlType {
    /// Raw `enum ggml_type` discriminant passed across the C-ABI boundary.
    #[inline]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }

    /// Decode a raw `enum ggml_type` discriminant.
    #[inline]
    pub const fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            26 => Some(Self::I32),
            30 => Some(Self::Bf16),
            43 => Some(Self::F8E4m3),
            _ => None,
        }
    }

    /// Map a dense Strassen [`DType`] to its matching [`GgmlType`].
    #[inline]
    pub const fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F32 => Some(Self::F32),
            DType::Fp16 => Some(Self::F16),
            DType::Bf16 => Some(Self::Bf16),
            DType::I32 => Some(Self::I32),
            DType::Fp8E4m3 => Some(Self::F8E4m3),
            _ => None,
        }
    }

    /// Elements per quantization block (`ggml_blck_size`).
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::I32 | Self::Bf16 | Self::F8E4m3 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    /// Bytes per quantization block (`ggml_type_size`).
    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F8E4m3 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    /// Whether this type is a block-quantized GGUF format.
    #[inline]
    pub const fn is_quantized(self) -> bool {
        self.block_size() > 1
    }

    /// Whether this type is instantiated in vendored `mmvq` / `mmq`.
    #[inline]
    pub const fn is_mmvq_mmq_weight(self) -> bool {
        matches!(
            self,
            Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q8_0
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
        )
    }

    /// Whether fused gate/up/GLU MMQ is supported for this weight type (`!fallback`).
    #[inline]
    pub const fn is_mmq_fusion_supported(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8_0)
    }

    /// Whether this type is instantiated as a KV cache type in vendored `fattn-vec`.
    #[inline]
    pub const fn is_fattn_kv(self) -> bool {
        matches!(
            self,
            Self::F16 | Self::Bf16 | Self::Q8_0 | Self::Q4_0 | Self::F8E4m3
        )
    }

    /// Exact byte size of one contiguous row of `cols` elements.
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let blck = self.block_size();
        if cols == 0 || !cols.is_multiple_of(blck) {
            return Err(Error::Config(format!(
                "ggml {:?}: row length {cols} must be a positive multiple of block_size {blck}",
                self
            )));
        }
        (cols / blck)
            .checked_mul(self.type_size())
            .ok_or_else(|| Error::Config(format!("ggml {:?}: row_bytes overflow for cols={cols}", self)))
    }

    /// Pad inner dimension `cols` up to `GGML_MATRIX_ROW_PADDING` (`512`) for Q8_1 / MMQ activations.
    #[inline]
    pub const fn padded_k(cols: usize) -> usize {
        cols.div_ceil(GGML_MATRIX_ROW_PADDING) * GGML_MATRIX_ROW_PADDING
    }

    /// Exact byte size of one padded `block_q8_1` activation row for `mmvq`.
    #[inline]
    pub const fn q8_1_row_bytes(cols: usize) -> usize {
        (Self::padded_k(cols) / GGML_QK8_1) * GGML_BLOCK_Q8_1_BYTES
    }

    /// Exact byte size of an MMQ `block_q8_1_mmq` activation buffer for `rows` rows of `cols`
    /// elements plus `src1_pad_bytes` from [`ggml_mmq_workspace_bytes`].
    #[inline]
    pub const fn mmq_q8_1_bytes(cols: usize, rows: usize, src1_pad_bytes: usize) -> usize {
        Self::q8_1_row_bytes(cols) * rows + src1_pad_bytes
    }

    /// Trailing zero-padding bytes recommended at the tail of packed quantized weight slabs
    /// so vectorized `ggml-cuda` loads never touch unmapped pages.
    #[inline]
    pub const fn weight_tail_bytes() -> usize {
        GGML_MATRIX_ROW_PADDING
    }
}

/// Exact `enum ggml_glu_op` discriminants (`llama.cpp` `b13235`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlGluOp {
    Reglu = 0,
    Geglu = 1,
    Swiglu = 2,
    SwigluOai = 3,
    GegluErf = 4,
    GegluQuick = 5,
    SwigluClamp = 6,
}

/// Exact `GGML_ROPE_TYPE_*` mode bitmask values (`llama.cpp` `b13235`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlRopeMode {
    Normal = 0,
    Neox = 2,
    MRope = 8,
    Vision = 24,
    IMRope = 40,
}

/// Optional fused gate/bias/GLU arguments for [`ggml_mmvq`] and [`ggml_moe_mmvq`].
#[derive(Debug, Clone, Copy)]
pub struct GgmlMmvqFusion<'a> {
    pub gate: Option<&'a Tensor>,
    pub x_bias: Option<&'a Tensor>,
    pub gate_bias: Option<&'a Tensor>,
    pub glu_op: GgmlGluOp,
    pub glu_limit: f32,
}

/// Workspace sizing & optimal tile width returned by [`ggml_mmq_workspace_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlMmqPlan {
    pub fixup_bytes: usize,
    pub j_best: i32,
    pub src1_pad_bytes: usize,
}

/// Decode FlashAttention (`fattn-vec`) geometry, KV cache format, and CUDA-graph parameters.
#[derive(Debug, Clone, Copy)]
pub struct GgmlFattnVecConfig {
    pub head_dim: usize,
    pub kv_type: GgmlType,
    pub n_q: usize,
    pub n_head_q: usize,
    pub n_head_kv: usize,
    pub n_seqs: usize,
    pub kv_capacity: usize,
    pub scale: f32,
    pub max_bias: f32,
    pub logit_softcap: f32,
    /// `0` selects optimal split-K `parallel_blocks` dynamically; pass the value returned by
    /// [`ggml_fattn_vec_workspace_bytes`] to pin the grid for CUDA graph capture.
    pub parallel_blocks: i32,
}

/// Gated Delta Net (`gated_delta_net`) step configuration (recurrent decode or chunked MMA prefill).
#[derive(Debug, Clone, Copy)]
pub struct GgmlGdnConfig {
    pub s_v: usize,
    pub h_v: usize,
    pub h_qk: usize,
    pub n_tokens: usize,
    pub n_seqs: usize,
    pub rq3: usize,
    /// `0.0` defaults to `1.0 / sqrt(s_v)`.
    pub scale: f32,
    pub kda: bool,
    pub allow_mma_prefill: bool,
    pub sq1: i64,
    pub sq2: i64,
    pub sq3: i64,
    pub sv1: i64,
    pub sv2: i64,
    pub sv3: i64,
    pub sb1: i64,
    pub sb2: i64,
    pub sb3: i64,
}

impl GgmlGdnConfig {
    /// Construct a contiguous `[n_seqs, n_tokens, H, S_v]` / `[n_seqs, n_tokens, H_qk, S_v]`
    /// / `[n_seqs, n_tokens, H]` GDN configuration with default `1 / sqrt(s_v)` scale.
    pub fn contiguous(s_v: usize, h_v: usize, h_qk: usize, n_tokens: usize, n_seqs: usize) -> Self {
        let sq1 = s_v as i64;
        let sq2 = (h_qk * s_v) as i64;
        let sq3 = (n_tokens * h_qk * s_v) as i64;
        let sv1 = s_v as i64;
        let sv2 = (h_v * s_v) as i64;
        let sv3 = (n_tokens * h_v * s_v) as i64;
        let sb1 = 1i64;
        let sb2 = h_v as i64;
        let sb3 = (n_tokens * h_v) as i64;
        Self {
            s_v,
            h_v,
            h_qk,
            n_tokens,
            n_seqs,
            rq3: 1,
            scale: 0.0,
            kda: false,
            allow_mma_prefill: true,
            sq1,
            sq2,
            sq3,
            sv1,
            sv2,
            sv3,
            sb1,
            sb2,
            sb3,
        }
    }
}

/// Depthwise causal `ssm_conv` configuration (with optional fused bias + SiLU).
#[derive(Debug, Clone, Copy)]
pub struct GgmlSsmConvConfig {
    pub nc: usize,
    pub nr: usize,
    pub n_t: usize,
    pub n_s: usize,
    pub apply_silu: bool,
}

/// Fused recurrent-state `ssm_conv_state` (`d_conv == 4` + SiLU + state ring update) configuration.
#[derive(Debug, Clone, Copy)]
pub struct GgmlSsmConvStateConfig {
    pub state_sc: i64,
    pub state_sj: i64,
    pub state_ss: i64,
    pub cols_ss: i64,
    pub x_st: i64,
    pub x_ss: i64,
    pub store_sc: i64,
    pub store_sj: i64,
    pub store_ss: i64,
    pub n_dst: i64,
    pub conv_w_nb1: i32,
    pub silu_dst_nb1: i32,
    pub silu_dst_nb2: i32,
    pub nr: usize,
    pub n_t: usize,
    pub n_s: usize,
    pub d_conv: usize,
}

/// RoPE / NeoX / M-RoPE / IM-RoPE / Vision RoPE configuration.
#[derive(Debug, Clone, Copy)]
pub struct GgmlRopeParams {
    pub mode: GgmlRopeMode,
    pub ne00: usize,
    pub ne01: usize,
    pub ne02: usize,
    pub ne03: usize,
    pub s01: usize,
    pub s02: usize,
    pub s03: usize,
    pub s1: usize,
    pub s2: usize,
    pub s3: usize,
    pub n_dims: usize,
    pub n_ctx_orig: usize,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub truncate: bool,
    pub sections: [i32; 4],
    pub inplace: bool,
}

impl GgmlRopeParams {
    /// Contiguous `[ne03, ne02, ne01, ne00]` RoPE parameters with standard YaRN defaults.
    pub fn contiguous(
        mode: GgmlRopeMode,
        head_dim: usize,
        n_heads: usize,
        n_tokens: usize,
        n_seqs: usize,
        n_dims: usize,
        n_ctx_orig: usize,
        freq_base: f32,
    ) -> Self {
        let s1 = head_dim;
        let s2 = head_dim * n_heads;
        let s3 = s2 * n_tokens;
        Self {
            mode,
            ne00: head_dim,
            ne01: n_heads,
            ne02: n_tokens,
            ne03: n_seqs,
            s01: s1,
            s02: s2,
            s03: s3,
            s1,
            s2,
            s3,
            n_dims,
            n_ctx_orig,
            freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            sections: [0; 4],
            inplace: false,
        }
    }
}

/// Fused Top-K MoE router (`topk-moe`) configuration.
#[derive(Debug, Clone, Copy)]
pub struct GgmlTopkMoeConfig {
    pub n_rows: usize,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub use_sigmoid: bool,
    pub use_sqrt_softplus: bool,
    pub with_norm: bool,
    pub delayed_softmax: bool,
    pub n_groups: i32,
    pub n_group_used: i32,
    pub clamp_val: f32,
    pub norm_bias: f32,
    pub scale_val: f32,
}

impl GgmlTopkMoeConfig {
    /// Standard normalized softmax top-K routing configuration.
    pub fn softmax_topk(n_rows: usize, n_experts: usize, n_expert_used: usize) -> Self {
        Self {
            n_rows,
            n_experts,
            n_expert_used,
            use_sigmoid: false,
            use_sqrt_softplus: false,
            with_norm: true,
            delayed_softmax: false,
            n_groups: 0,
            n_group_used: 0,
            clamp_val: f32::NEG_INFINITY,
            norm_bias: 0.0,
            scale_val: 1.0,
        }
    }
}

#[cfg(feature = "cuda")]
fn to_i32(val: usize, name: &str) -> Result<i32> {
    i32::try_from(val).map_err(|_| Error::Config(format!("nn::ggml {name}={val} overflows i32")))
}

#[cfg(feature = "cuda")]
fn to_i64(val: usize, name: &str) -> Result<i64> {
    i64::try_from(val).map_err(|_| Error::Config(format!("nn::ggml {name}={val} overflows i64")))
}

fn require_contiguous(t: &Tensor, name: &str) -> Result<()> {
    t.validate_live()?;
    if !t.is_contiguous() {
        return Err(Error::Config(format!(
            "nn::ggml requires contiguous `{name}` tensor"
        )));
    }
    Ok(())
}

/// Return `true` iff `ctx` is running on CUDA and the loaded sidecar exports the vendored
/// `ggml-cuda` LLM kernel bundle.
pub fn has_ggml_ops(ctx: &StepCtx) -> bool {
    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() && let Ok(m) = ctx.engine().metal_inner() { return m.ctx().has_ggml_kernels(); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda()
        && let Ok(cuda) = ctx.engine().cuda_inner()
    {
        return cuda.ops().has_ggml();
    }
    let _ = ctx;
    false
}

/// Quantize contiguous F32 or BF16 activations (`[..., K]`) into a newly allocated padded
/// `block_q8_1` `U8` tensor suitable for [`ggml_mmvq`] / [`ggml_moe_mmvq`].
pub fn ggml_quantize_q8_1(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    require_contiguous(x, "x")?;
    if x.ndim() < 1 {
        return Err(Error::Config(
            "nn::ggml_quantize_q8_1 expects rank >= 1".into(),
        ));
    }
    let k = x.dim(-1)?;
    let nrows = x.numel() / k.max(1);
    if k == 0 || nrows == 0 {
        return Err(Error::Config(
            "nn::ggml_quantize_q8_1 expects non-empty input".into(),
        ));
    }
    let out_bytes = nrows * GgmlType::q8_1_row_bytes(k);
    let mut out = ctx.alloc([out_bytes], DType::U8)?;
    ggml_quantize_q8_1_into(ctx, x, &mut out)?;
    Ok(out)
}

/// Quantize contiguous F32 or BF16 activations (`[..., K]`) into preallocated padded `block_q8_1`
/// `U8` buffer `vy_out` (CUDA-graph-safe zero allocation).
pub fn ggml_quantize_q8_1_into(ctx: &StepCtx, x: &Tensor, vy_out: &mut Tensor) -> Result<()> {
    require_contiguous(x, "x")?;
    require_contiguous(vy_out, "vy_out")?;
    let x_type = match x.dtype() {
        DType::F32 => GgmlType::F32,
        DType::Bf16 => GgmlType::Bf16,
        dt => {
            return Err(Error::Unsupported(format!(
                "nn::ggml_quantize_q8_1 expects F32 or BF16 input, got {dt}"
            )));
        }
    };
    if vy_out.dtype() != DType::U8 {
        return Err(Error::Config(format!(
            "nn::ggml_quantize_q8_1 expects U8 vy_out buffer, got {}",
            vy_out.dtype()
        )));
    }
    let k = x.dim(-1)?;
    let nrows = x.numel() / k.max(1);
    let need_bytes = nrows * GgmlType::q8_1_row_bytes(k);
    if vy_out.numel() < need_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_quantize_q8_1 vy_out bytes {} < required {need_bytes}",
            vy_out.numel()
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::quantize_q8_1(ctx, x, vy_out, nrows, k); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        let vy_va = cuda.resolve_va(vy_out)?;
        let ne00 = to_i64(k, "ne00")?;
        let ne0_padded = to_i64(GgmlType::padded_k(k), "ne0_padded")?;
        let ne1 = to_i64(nrows, "ne1")?;
        return cuda.ops().ggml_quantize_q8_1(
            x_va,
            x_type.as_raw(),
            vy_va,
            ne00,
            ne00,
            ne00 * ne1,
            ne00 * ne1,
            ne0_padded,
            ne1,
            1,
            1,
            cuda.compute_stream(),
        );
    }

    let _ = (ctx, x_type);
    Err(Error::Unsupported(
        "nn::ggml_quantize_q8_1 requires CUDA backend".into(),
    ))
}

/// Fused RMSNorm (`F32` input, optional `F32`/`Fp16`/`Bf16` weight, optional Gemma/Qwen3.5 `+1.0`
/// zero-center offset) + padded `block_q8_1` activation quantization into preallocated `dst_q8_1`
/// (`strassen_ggml_rms_norm_q8_1`, `cr-401` M2D, CUDA-graph-safe zero allocation).
///
/// When `dst_norm_opt` is `Some`, also writes the FP32 normalized activations (`[nrows, ncols]`)
/// in the same pass (e.g. for MoE router logits or plain BF16 projections); when `None`, skips
/// the global FP32 store entirely!
///
/// On CPU, executes an exact bit-faithful reference mirror (`d = amax / 127`, `s = d * sum(q)`,
/// zeroed `MATRIX_ROW_PADDING` tail blocks) for host-side parity verification.
#[allow(clippy::too_many_arguments)]
pub fn ggml_rms_norm_q8_1_into(
    ctx: &StepCtx,
    x: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    add_one_offset: bool,
    dst_q8_1: &mut Tensor,
    mut dst_norm_opt: Option<&mut Tensor>,
) -> Result<()> {
    require_contiguous(x, "x")?;
    require_contiguous(dst_q8_1, "dst_q8_1")?;
    if x.dtype() != DType::F32 {
        return Err(Error::Unsupported(format!(
            "nn::ggml_rms_norm_q8_1_into expects F32 input, got {}",
            x.dtype()
        )));
    }
    if x.ndim() < 1 {
        return Err(Error::Config(
            "nn::ggml_rms_norm_q8_1_into expects rank >= 1".into(),
        ));
    }
    if dst_q8_1.dtype() != DType::U8 {
        return Err(Error::Config(format!(
            "nn::ggml_rms_norm_q8_1_into expects U8 dst_q8_1 buffer, got {}",
            dst_q8_1.dtype()
        )));
    }
    let ncols = x.dim(-1)?;
    let nrows = x.numel() / ncols.max(1);
    if ncols == 0 || nrows == 0 {
        return Err(Error::Config(
            "nn::ggml_rms_norm_q8_1_into expects non-empty input".into(),
        ));
    }
    let need_bytes = nrows * GgmlType::q8_1_row_bytes(ncols);
    if dst_q8_1.numel() < need_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_rms_norm_q8_1_into dst_q8_1 bytes {} < required {need_bytes}",
            dst_q8_1.numel()
        )));
    }
    let weight_type = if let Some(w) = weight {
        require_contiguous(w, "weight")?;
        if w.numel() != ncols {
            return Err(Error::Config(format!(
                "nn::ggml_rms_norm_q8_1_into weight numel {} != ncols {ncols}",
                w.numel()
            )));
        }
        match w.dtype() {
            DType::F32 => GgmlType::F32,
            DType::Fp16 => GgmlType::F16,
            DType::Bf16 => GgmlType::Bf16,
            dt => {
                return Err(Error::Unsupported(format!(
                    "nn::ggml_rms_norm_q8_1_into weight must be F32/Fp16/Bf16, got {dt}"
                )));
            }
        }
    } else {
        GgmlType::F32
    };
    if let Some(ref norm_dst) = dst_norm_opt {
        require_contiguous(norm_dst, "dst_norm_opt")?;
        if norm_dst.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "nn::ggml_rms_norm_q8_1_into dst_norm_opt must be F32, got {}",
                norm_dst.dtype()
            )));
        }
        if norm_dst.numel() < nrows * ncols {
            return Err(Error::Config(format!(
                "nn::ggml_rms_norm_q8_1_into dst_norm_opt numel {} < required {}",
                norm_dst.numel(),
                nrows * ncols
            )));
        }
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::rms_norm_q8_1(ctx, x, None, weight, eps, add_one_offset, dst_q8_1, dst_norm_opt, nrows, ncols); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        let w_va = match weight {
            Some(w) => Some(cuda.resolve_va(w)?),
            None => None,
        };
        let q8_va = cuda.resolve_va(dst_q8_1)?;
        let norm_va = match dst_norm_opt {
            Some(ref n) => Some(cuda.resolve_va(n)?),
            None => None,
        };
        return cuda.ops().ggml_rms_norm_q8_1(
            x_va,
            w_va,
            weight_type.as_raw(),
            eps,
            add_one_offset,
            to_i32(nrows, "nrows")?,
            to_i32(ncols, "ncols")?,
            q8_va,
            norm_va,
            cuda.compute_stream(),
        );
    }

    let _ = weight_type;
    // Exact CPU reference mirror matching `strassen_ggml_rms_norm_q8_1_kernel`.
    let x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
    let w_vals = match weight {
        Some(w) => Some(ctx.engine().read_tensor_f32_cpu(w)?),
        None => None,
    };
    let padded_k = GgmlType::padded_k(ncols);
    let nblocks_padded = padded_k / GGML_QK8_1;
    let row_bytes = nblocks_padded * GGML_BLOCK_Q8_1_BYTES;
    let mut q8_bytes = vec![0u8; dst_q8_1.byte_len()];
    let mut norm_vals = dst_norm_opt
        .as_ref()
        .map(|n| vec![0.0_f32; n.numel()]);

    for row in 0..nrows {
        let x_row = &x_vals[row * ncols..(row + 1) * ncols];
        let mut sum_sq = 0.0_f32;
        for &v in x_row {
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv_rms = 1.0_f32 / (sum_sq / (ncols as f32) + eps).sqrt();

        let row_q8 = &mut q8_bytes[row * row_bytes..(row + 1) * row_bytes];
        for b in 0..nblocks_padded {
            let mut y_blk = [0.0_f32; GGML_QK8_1];
            let mut amax = 0.0_f32;
            for (lane, y_slot) in y_blk.iter_mut().enumerate() {
                let c = b * GGML_QK8_1 + lane;
                if c < ncols {
                    let w = match w_vals.as_deref() {
                        Some(wv) => {
                            if add_one_offset {
                                wv[c] + 1.0_f32
                            } else {
                                wv[c]
                            }
                        }
                        None => 1.0_f32,
                    };
                    let y = x_row[c] * inv_rms * w;
                    *y_slot = y;
                    if let Some(ref mut nbuf) = norm_vals {
                        nbuf[row * ncols + c] = y;
                    }
                    amax = amax.max(y.abs());
                }
            }
            let d = amax / 127.0_f32;
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0_f32 };
            let blk = &mut row_q8[b * GGML_BLOCK_Q8_1_BYTES..(b + 1) * GGML_BLOCK_Q8_1_BYTES];
            let mut q_sum: i32 = 0;
            for (lane, &y) in y_blk.iter().enumerate() {
                let q = if d > 0.0 {
                    (y * inv_d).round().clamp(-127.0, 127.0) as i32
                } else {
                    0
                };
                q_sum += q;
                blk[4 + lane] = (q as i8) as u8;
            }
            let s = d * (q_sum as f32);
            blk[0..2].copy_from_slice(&f32_to_f16_bits_cpu(d).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_bits_cpu(s).to_le_bytes());
        }
    }

    ctx.engine().upload_into_tensor_bytes(dst_q8_1, &q8_bytes)?;
    if let (Some(norm_dst), Some(nbuf)) = (dst_norm_opt.as_deref_mut(), norm_vals) {
        ctx.engine().write_tensor_f32_cpu(norm_dst, &nbuf)?;
    }
    Ok(())
}

/// Fused in-place residual add (`hidden_inout += residual`) + RMSNorm (`F32`/`Fp16`/`Bf16` weight,
/// optional `+1.0` zero-center offset) + padded `block_q8_1` activation quantization into
/// preallocated `dst_q8_1` (`strassen_ggml_add_rms_norm_q8_1`, `cr-401` M2E, CUDA-graph-safe zero
/// allocation).
///
/// Updates `hidden_inout` in-place AND computes the RMSNorm + `block_q8_1` quantization in a
/// single kernel launch, saving one launch and one global read/write pass of `hidden_inout`.
/// When `dst_norm_opt` is `Some`, also writes the FP32 normalized activations (`[nrows, ncols]`).
#[allow(clippy::too_many_arguments)]
pub fn ggml_add_rms_norm_q8_1_into(
    ctx: &StepCtx,
    hidden_inout: &mut Tensor,
    residual: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    add_one_offset: bool,
    dst_q8_1: &mut Tensor,
    mut dst_norm_opt: Option<&mut Tensor>,
) -> Result<()> {
    require_contiguous(hidden_inout, "hidden_inout")?;
    require_contiguous(residual, "residual")?;
    require_contiguous(dst_q8_1, "dst_q8_1")?;
    if hidden_inout.dtype() != DType::F32 || residual.dtype() != DType::F32 {
        return Err(Error::Unsupported(format!(
            "nn::ggml_add_rms_norm_q8_1_into expects F32 hidden_inout & residual, got {} and {}",
            hidden_inout.dtype(),
            residual.dtype()
        )));
    }
    if hidden_inout.ndim() < 1 || hidden_inout.shape() != residual.shape() {
        return Err(Error::Config(format!(
            "nn::ggml_add_rms_norm_q8_1_into shape mismatch: hidden_inout={:?}, residual={:?}",
            hidden_inout.shape(),
            residual.shape()
        )));
    }
    if dst_q8_1.dtype() != DType::U8 {
        return Err(Error::Config(format!(
            "nn::ggml_add_rms_norm_q8_1_into expects U8 dst_q8_1 buffer, got {}",
            dst_q8_1.dtype()
        )));
    }
    let ncols = hidden_inout.dim(-1)?;
    let nrows = hidden_inout.numel() / ncols.max(1);
    if ncols == 0 || nrows == 0 {
        return Err(Error::Config(
            "nn::ggml_add_rms_norm_q8_1_into expects non-empty input".into(),
        ));
    }
    let need_bytes = nrows * GgmlType::q8_1_row_bytes(ncols);
    if dst_q8_1.numel() < need_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_add_rms_norm_q8_1_into dst_q8_1 bytes {} < required {need_bytes}",
            dst_q8_1.numel()
        )));
    }
    let weight_type = if let Some(w) = weight {
        require_contiguous(w, "weight")?;
        if w.numel() != ncols {
            return Err(Error::Config(format!(
                "nn::ggml_add_rms_norm_q8_1_into weight numel {} != ncols {ncols}",
                w.numel()
            )));
        }
        match w.dtype() {
            DType::F32 => GgmlType::F32,
            DType::Fp16 => GgmlType::F16,
            DType::Bf16 => GgmlType::Bf16,
            dt => {
                return Err(Error::Unsupported(format!(
                    "nn::ggml_add_rms_norm_q8_1_into weight must be F32/Fp16/Bf16, got {dt}"
                )));
            }
        }
    } else {
        GgmlType::F32
    };
    if let Some(ref norm_dst) = dst_norm_opt {
        require_contiguous(norm_dst, "dst_norm_opt")?;
        if norm_dst.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "nn::ggml_add_rms_norm_q8_1_into dst_norm_opt must be F32, got {}",
                norm_dst.dtype()
            )));
        }
        if norm_dst.numel() < nrows * ncols {
            return Err(Error::Config(format!(
                "nn::ggml_add_rms_norm_q8_1_into dst_norm_opt numel {} < required {}",
                norm_dst.numel(),
                nrows * ncols
            )));
        }
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::rms_norm_q8_1(ctx, hidden_inout, Some(residual), weight, eps, add_one_offset, dst_q8_1, dst_norm_opt, nrows, ncols); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let h_va = cuda.resolve_va(hidden_inout)?;
        let r_va = cuda.resolve_va(residual)?;
        let w_va = match weight {
            Some(w) => Some(cuda.resolve_va(w)?),
            None => None,
        };
        let q8_va = cuda.resolve_va(dst_q8_1)?;
        let norm_va = match dst_norm_opt {
            Some(ref n) => Some(cuda.resolve_va(n)?),
            None => None,
        };
        return cuda.ops().ggml_add_rms_norm_q8_1(
            h_va,
            r_va,
            w_va,
            weight_type.as_raw(),
            eps,
            add_one_offset,
            to_i32(nrows, "nrows")?,
            to_i32(ncols, "ncols")?,
            q8_va,
            norm_va,
            cuda.compute_stream(),
        );
    }

    let _ = weight_type;
    // Exact CPU reference mirror matching `strassen_ggml_add_rms_norm_q8_1_kernel`.
    let mut h_vals = ctx.engine().read_tensor_f32_cpu(hidden_inout)?;
    let r_vals = ctx.engine().read_tensor_f32_cpu(residual)?;
    for (h, &r) in h_vals.iter_mut().zip(r_vals.iter()) {
        *h += r;
    }
    ctx.engine().write_tensor_f32_cpu(hidden_inout, &h_vals)?;

    let w_vals = match weight {
        Some(w) => Some(ctx.engine().read_tensor_f32_cpu(w)?),
        None => None,
    };
    let padded_k = GgmlType::padded_k(ncols);
    let nblocks_padded = padded_k / GGML_QK8_1;
    let row_bytes = nblocks_padded * GGML_BLOCK_Q8_1_BYTES;
    let mut q8_bytes = vec![0u8; dst_q8_1.byte_len()];
    let mut norm_vals = dst_norm_opt
        .as_ref()
        .map(|n| vec![0.0_f32; n.numel()]);

    for row in 0..nrows {
        let h_row = &h_vals[row * ncols..(row + 1) * ncols];
        let mut sum_sq = 0.0_f32;
        for &v in h_row {
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv_rms = 1.0_f32 / (sum_sq / (ncols as f32) + eps).sqrt();

        let row_q8 = &mut q8_bytes[row * row_bytes..(row + 1) * row_bytes];
        for b in 0..nblocks_padded {
            let mut y_blk = [0.0_f32; GGML_QK8_1];
            let mut amax = 0.0_f32;
            for (lane, y_slot) in y_blk.iter_mut().enumerate() {
                let c = b * GGML_QK8_1 + lane;
                if c < ncols {
                    let w = match w_vals.as_deref() {
                        Some(wv) => {
                            if add_one_offset {
                                wv[c] + 1.0_f32
                            } else {
                                wv[c]
                            }
                        }
                        None => 1.0_f32,
                    };
                    let y = h_row[c] * inv_rms * w;
                    *y_slot = y;
                    if let Some(ref mut nbuf) = norm_vals {
                        nbuf[row * ncols + c] = y;
                    }
                    amax = amax.max(y.abs());
                }
            }
            let d = amax / 127.0_f32;
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0_f32 };
            let blk = &mut row_q8[b * GGML_BLOCK_Q8_1_BYTES..(b + 1) * GGML_BLOCK_Q8_1_BYTES];
            let mut q_sum: i32 = 0;
            for (lane, &y) in y_blk.iter().enumerate() {
                let q = if d > 0.0 {
                    (y * inv_d).round().clamp(-127.0, 127.0) as i32
                } else {
                    0
                };
                q_sum += q;
                blk[4 + lane] = (q as i8) as u8;
            }
            let s = d * (q_sum as f32);
            blk[0..2].copy_from_slice(&f32_to_f16_bits_cpu(d).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_bits_cpu(s).to_le_bytes());
        }
    }

    ctx.engine().upload_into_tensor_bytes(dst_q8_1, &q8_bytes)?;
    if let (Some(norm_dst), Some(nbuf)) = (dst_norm_opt.as_deref_mut(), norm_vals) {
        ctx.engine().write_tensor_f32_cpu(norm_dst, &nbuf)?;
    }
    Ok(())
}

/// Quantize contiguous F32 or BF16 activations (`[M, K]`) into MMQ `block_q8_1_mmq` layout
/// with `src1_pad_bytes` tail padding (returned by [`ggml_mmq_workspace_bytes`]).
pub fn ggml_quantize_mmq_q8_1(
    ctx: &StepCtx,
    x: &Tensor,
    weight_type: GgmlType,
    src1_pad_bytes: usize,
) -> Result<Tensor> {
    require_contiguous(x, "x")?;
    if !weight_type.is_mmvq_mmq_weight() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_quantize_mmq_q8_1 unsupported weight_type {weight_type:?}"
        )));
    }
    let x_type = match x.dtype() {
        DType::F32 => GgmlType::F32,
        DType::Bf16 => GgmlType::Bf16,
        dt => {
            return Err(Error::Unsupported(format!(
                "nn::ggml_quantize_mmq_q8_1 expects F32 or BF16 input, got {dt}"
            )));
        }
    };
    let k = x.dim(-1)?;
    let nrows = x.numel() / k.max(1);
    if k == 0 || nrows == 0 {
        return Err(Error::Config(
            "nn::ggml_quantize_mmq_q8_1 expects non-empty input".into(),
        ));
    }
    let out_bytes = GgmlType::mmq_q8_1_bytes(k, nrows, src1_pad_bytes);
    let out = ctx.alloc([out_bytes], DType::U8)?;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { let mut out = out; crate::metal_ggml::quantize_q8_1(ctx, x, &mut out, nrows, k)?; return Ok(out); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let x_va = cuda.resolve_va(x)?;
        let vy_va = cuda.resolve_va(&out)?;
        let ne00 = to_i64(k, "ne00")?;
        let ne0_padded = to_i64(GgmlType::padded_k(k), "ne0_padded")?;
        let ne1 = to_i64(nrows, "ne1")?;
        cuda.ops().ggml_quantize_mmq_q8_1(
            x_va,
            x_type.as_raw(),
            None,
            vy_va,
            weight_type.as_raw(),
            ne00,
            ne00,
            ne00 * ne1,
            ne00 * ne1,
            ne0_padded,
            ne1,
            1,
            1,
            false,
            0,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    let _ = (x_type, out);
    Err(Error::Unsupported(
        "nn::ggml_quantize_mmq_q8_1 requires CUDA backend".into(),
    ))
}

/// Dense quantized matrix-vector decode (`mmvq`) writing FP32 output `[ncols_dst, nrows_x]`
/// into a newly allocated tensor.
#[allow(clippy::too_many_arguments)]
pub fn ggml_mmvq(
    ctx: &StepCtx,
    weight: &Tensor,
    weight_type: GgmlType,
    x_q8_1: &Tensor,
    nrows_x: usize,
    ncols_x: usize,
    ncols_dst: usize,
    fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<Tensor> {
    let mut dst = ctx.alloc([ncols_dst, nrows_x], DType::F32)?;
    ggml_mmvq_into(
        ctx,
        weight,
        weight_type,
        x_q8_1,
        &mut dst,
        nrows_x,
        ncols_x,
        ncols_dst,
        fusion,
    )?;
    Ok(dst)
}

/// Dense quantized matrix-vector decode (`mmvq`) writing into preallocated FP32 `dst`
/// (`[ncols_dst, nrows_x]`, CUDA-graph-safe zero allocation).
#[allow(clippy::too_many_arguments)]
pub fn ggml_mmvq_into(
    ctx: &StepCtx,
    weight: &Tensor,
    weight_type: GgmlType,
    x_q8_1: &Tensor,
    dst: &mut Tensor,
    nrows_x: usize,
    ncols_x: usize,
    ncols_dst: usize,
    fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<()> {
    launch_mmvq(ctx, weight, weight_type, x_q8_1, dst, nrows_x, ncols_x, ncols_dst, fusion, false)
}

/// Run the single-column dense gate/up kernel on independent Q8_1 rows in
/// one launch. The weights broadcast along the sample axis. This preserves
/// the single-column reduction order, fused activation and rounding.
#[allow(clippy::too_many_arguments)]
pub fn ggml_mmvq_glu_rows_into(
    ctx: &StepCtx,
    up: &Tensor,
    gate: &Tensor,
    weight_type: GgmlType,
    x_q8_1: &Tensor,
    dst: &mut Tensor,
    out_features: usize,
    in_features: usize,
    rows: usize,
    op: GgmlGluOp,
) -> Result<()> {
    require_contiguous(gate, "gate")?;
    let bytes = weight_type.row_bytes(in_features)?.checked_mul(out_features)
        .ok_or_else(|| Error::Config("GLU weights too large".into()))?;
    if gate.dtype() != DType::U8 || gate.numel() < bytes {
        return Err(Error::Config("invalid quantized gate matrix".into()));
    }
    let fusion = GgmlMmvqFusion { gate: Some(gate), x_bias: None, gate_bias: None, glu_op: op, glu_limit: 0.0 };
    launch_mmvq(ctx, up, weight_type, x_q8_1, dst, out_features, in_features, rows, Some(fusion), true)
}

#[allow(clippy::too_many_arguments)]
fn launch_mmvq(
    ctx: &StepCtx,
    weight: &Tensor,
    weight_type: GgmlType,
    x_q8_1: &Tensor,
    dst: &mut Tensor,
    nrows_x: usize,
    ncols_x: usize,
    ncols_dst: usize,
    fusion: Option<GgmlMmvqFusion<'_>>,
    samples: bool,
) -> Result<()> {
    require_contiguous(weight, "weight")?;
    require_contiguous(x_q8_1, "x_q8_1")?;
    require_contiguous(dst, "dst")?;
    if !weight_type.is_mmvq_mmq_weight() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_mmvq unsupported weight_type {weight_type:?}"
        )));
    }
    if weight.dtype() != DType::U8 || x_q8_1.dtype() != DType::U8 || dst.dtype() != DType::F32 {
        return Err(Error::Config(format!(
            "nn::ggml_mmvq expects U8 weight/x_q8_1 and F32 dst, got weight={}, x_q8_1={}, dst={}",
            weight.dtype(),
            x_q8_1.dtype(),
            dst.dtype()
        )));
    }
    if ncols_dst == 0 || ncols_dst > GGML_MMVQ_MAX_BATCH_SIZE || nrows_x == 0 {
        return Err(Error::Config(format!(
            "nn::ggml_mmvq invalid shape nrows_x={nrows_x}, ncols_dst={ncols_dst} (max {GGML_MMVQ_MAX_BATCH_SIZE})"
        )));
    }
    let row_bytes = weight_type.row_bytes(ncols_x)?;
    if weight.numel() < nrows_x * row_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_mmvq weight bytes {} < required {}",
            weight.numel(),
            nrows_x * row_bytes
        )));
    }
    if x_q8_1.numel() < ncols_dst * GgmlType::q8_1_row_bytes(ncols_x) {
        return Err(Error::Config(format!(
            "nn::ggml_mmvq x_q8_1 bytes {} < required {}",
            x_q8_1.numel(),
            ncols_dst * GgmlType::q8_1_row_bytes(ncols_x)
        )));
    }
    if dst.numel() < ncols_dst * nrows_x {
        return Err(Error::Config(format!(
            "nn::ggml_mmvq dst numel {} < required {}",
            dst.numel(),
            ncols_dst * nrows_x
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::mmvq(ctx, weight, weight_type, x_q8_1, dst, nrows_x, ncols_x, ncols_dst, fusion); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let gate_va = match fusion.and_then(|f| f.gate) {
            Some(g) => {
                require_contiguous(g, "gate")?;
                Some(cuda.resolve_va(g)?)
            }
            None => None,
        };
        let x_bias_va = match fusion.and_then(|f| f.x_bias) {
            Some(b) => {
                require_contiguous(b, "x_bias")?;
                Some(cuda.resolve_va(b)?)
            }
            None => None,
        };
        let gate_bias_va = match fusion.and_then(|f| f.gate_bias) {
            Some(b) => {
                require_contiguous(b, "gate_bias")?;
                Some(cuda.resolve_va(b)?)
            }
            None => None,
        };
        let stride_row_x = to_i32(ncols_x / weight_type.block_size(), "stride_row_x")?;
        let stride_col_y = to_i32(GgmlType::padded_k(ncols_x) / GGML_QK8_1, "stride_col_y")?;
        let nrows_i32 = to_i32(nrows_x, "nrows_x")?;
        let launch = GgmlMmvqLaunch {
            vx: cuda.resolve_va(weight)?,
            vy_q8_1: cuda.resolve_va(x_q8_1)?,
            ids: None,
            dst: cuda.resolve_va(dst)?,
            gate: gate_va,
            x_bias: x_bias_va,
            gate_bias: gate_bias_va,
            weight_type: weight_type.as_raw(),
            glu_op: fusion.map_or(GgmlGluOp::Swiglu as i32, |f| f.glu_op as i32),
            glu_limit: fusion.map_or(0.0, |f| f.glu_limit),
            ncols_x: to_i32(ncols_x, "ncols_x")?,
            nrows_x: nrows_i32,
            ncols_dst: if samples { 1 } else { to_i32(ncols_dst, "ncols_dst")? },
            stride_row_x,
            stride_col_y,
            stride_col_dst: nrows_i32,
            nchannels_x: 1,
            nchannels_y: 1,
            nchannels_dst: 1,
            stride_channel_x: 0,
            stride_channel_y: 0,
            stride_channel_dst: 0,
            nsamples_x: 1,
            nsamples_dst: if samples { to_i32(ncols_dst, "samples")? } else { 1 },
            stride_sample_x: 0,
            stride_sample_y: if samples { stride_col_y } else { 0 },
            stride_sample_dst: if samples { nrows_i32 } else { 0 },
            ids_stride: 0,
        };
        return cuda.ops().ggml_mmvq(&launch, cuda.compute_stream());
    }

    let _ = (ctx, fusion, samples);
    Err(Error::Unsupported(
        "nn::ggml_mmvq requires CUDA backend".into(),
    ))
}

/// MoE expert-indexed quantized decode (`mul_mat_id` via `mmvq`) writing FP32 output
/// `[n_tokens, top_k, nrows_x]` into a newly allocated tensor.
#[allow(clippy::too_many_arguments)]
pub fn ggml_moe_mmvq(
    ctx: &StepCtx,
    expert_weights: &Tensor,
    weight_type: GgmlType,
    x_q8_1: &Tensor,
    expert_ids: &Tensor,
    n_experts: usize,
    nrows_x: usize,
    ncols_x: usize,
    n_tokens: usize,
    top_k: usize,
    nchannels_y: usize,
    fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<Tensor> {
    let mut dst = ctx.alloc([n_tokens, top_k, nrows_x], DType::F32)?;
    ggml_moe_mmvq_into(
        ctx,
        expert_weights,
        weight_type,
        x_q8_1,
        expert_ids,
        &mut dst,
        n_experts,
        nrows_x,
        ncols_x,
        n_tokens,
        top_k,
        nchannels_y,
        fusion,
    )?;
    Ok(dst)
}

/// MoE expert-indexed quantized decode (`mul_mat_id` via `mmvq`) writing into preallocated
/// FP32 `dst` (`[n_tokens, top_k, nrows_x]`, CUDA-graph-safe zero allocation).
#[allow(clippy::too_many_arguments)]
pub fn ggml_moe_mmvq_into(
    ctx: &StepCtx,
    expert_weights: &Tensor,
    weight_type: GgmlType,
    x_q8_1: &Tensor,
    expert_ids: &Tensor,
    dst: &mut Tensor,
    n_experts: usize,
    nrows_x: usize,
    ncols_x: usize,
    n_tokens: usize,
    top_k: usize,
    nchannels_y: usize,
    fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<()> {
    require_contiguous(expert_weights, "expert_weights")?;
    require_contiguous(x_q8_1, "x_q8_1")?;
    require_contiguous(expert_ids, "expert_ids")?;
    require_contiguous(dst, "dst")?;
    if !weight_type.is_mmvq_mmq_weight() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_moe_mmvq unsupported weight_type {weight_type:?}"
        )));
    }
    if expert_weights.dtype() != DType::U8
        || x_q8_1.dtype() != DType::U8
        || expert_ids.dtype() != DType::I32
        || dst.dtype() != DType::F32
    {
        return Err(Error::Config(
            "nn::ggml_moe_mmvq expects U8 weights/x_q8_1, I32 expert_ids, F32 dst".into(),
        ));
    }
    if n_experts == 0
        || nrows_x == 0
        || n_tokens == 0
        || n_tokens > GGML_MMVQ_MAX_BATCH_SIZE
        || top_k == 0
        || nchannels_y == 0
    {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmvq invalid dims n_experts={n_experts}, nrows_x={nrows_x}, n_tokens={n_tokens}, top_k={top_k}, nchannels_y={nchannels_y}"
        )));
    }
    let row_bytes = weight_type.row_bytes(ncols_x)?;
    let total_weight_bytes = n_experts.checked_mul(nrows_x).and_then(|v| v.checked_mul(row_bytes))
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmvq weight byte size overflow".into()))?;
    if expert_weights.numel() < total_weight_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmvq expert_weights bytes {} < required {total_weight_bytes}",
            expert_weights.numel()
        )));
    }
    if let Some(g) = fusion.and_then(|f| f.gate) {
        require_contiguous(g, "gate")?;
        if g.dtype() != DType::U8 || g.numel() < total_weight_bytes {
            return Err(Error::Config(format!(
                "nn::ggml_moe_mmvq gate must be U8 with >= {total_weight_bytes} bytes, got {} ({})",
                g.dtype(), g.numel()
            )));
        }
    }
    if expert_ids.numel() < n_tokens * top_k {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmvq expert_ids numel {} < required {}",
            expert_ids.numel(),
            n_tokens * top_k
        )));
    }
    if dst.numel() < n_tokens * top_k * nrows_x {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmvq dst numel {} < required {}",
            dst.numel(),
            n_tokens * top_k * nrows_x
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::moe_mmvq(ctx, expert_weights, weight_type, x_q8_1, expert_ids, dst, n_experts, nrows_x, ncols_x, n_tokens, top_k, nchannels_y, fusion); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let gate_va = match fusion.and_then(|f| f.gate) {
            Some(g) => {
                require_contiguous(g, "gate")?;
                Some(cuda.resolve_va(g)?)
            }
            None => None,
        };
        let x_bias_va = match fusion.and_then(|f| f.x_bias) {
            Some(b) => {
                require_contiguous(b, "x_bias")?;
                Some(cuda.resolve_va(b)?)
            }
            None => None,
        };
        let gate_bias_va = match fusion.and_then(|f| f.gate_bias) {
            Some(b) => {
                require_contiguous(b, "gate_bias")?;
                Some(cuda.resolve_va(b)?)
            }
            None => None,
        };
        let stride_row_x = ncols_x / weight_type.block_size();
        let stride_channel_x = nrows_x * stride_row_x;
        let q8_row_blocks = GgmlType::padded_k(ncols_x) / GGML_QK8_1;
        let stride_channel_y = q8_row_blocks;
        let stride_col_y = nchannels_y * q8_row_blocks;
        let stride_channel_dst = nrows_x;
        let stride_col_dst = top_k * nrows_x;
        let launch = GgmlMmvqLaunch {
            vx: cuda.resolve_va(expert_weights)?,
            vy_q8_1: cuda.resolve_va(x_q8_1)?,
            ids: Some(cuda.resolve_va(expert_ids)?),
            dst: cuda.resolve_va(dst)?,
            gate: gate_va,
            x_bias: x_bias_va,
            gate_bias: gate_bias_va,
            weight_type: weight_type.as_raw(),
            glu_op: fusion.map_or(GgmlGluOp::Swiglu as i32, |f| f.glu_op as i32),
            glu_limit: fusion.map_or(0.0, |f| f.glu_limit),
            ncols_x: to_i32(ncols_x, "ncols_x")?,
            nrows_x: to_i32(nrows_x, "nrows_x")?,
            ncols_dst: to_i32(n_tokens, "n_tokens")?,
            stride_row_x: to_i32(stride_row_x, "stride_row_x")?,
            stride_col_y: to_i32(stride_col_y, "stride_col_y")?,
            stride_col_dst: to_i32(stride_col_dst, "stride_col_dst")?,
            nchannels_x: to_i32(n_experts, "n_experts")?,
            nchannels_y: to_i32(nchannels_y, "nchannels_y")?,
            nchannels_dst: to_i32(top_k, "top_k")?,
            stride_channel_x: to_i32(stride_channel_x, "stride_channel_x")?,
            stride_channel_y: to_i32(stride_channel_y, "stride_channel_y")?,
            stride_channel_dst: to_i32(stride_channel_dst, "stride_channel_dst")?,
            nsamples_x: 1,
            nsamples_dst: 1,
            stride_sample_x: 0,
            stride_sample_y: 0,
            stride_sample_dst: 0,
            ids_stride: to_i32(top_k, "top_k")?,
        };
        return cuda.ops().ggml_mmvq(&launch, cuda.compute_stream());
    }

    let _ = (ctx, fusion);
    Err(Error::Unsupported(
        "nn::ggml_moe_mmvq requires CUDA backend".into(),
    ))
}

/// Query Stream-K fixup workspace bytes, optimal tile width `j_best`, and MMQ activation tail
/// padding for prefill [`ggml_mmq`].
pub fn ggml_mmq_workspace_bytes(
    ctx: &StepCtx,
    weight_type: GgmlType,
    ncols_x: usize,
    nrows_x: usize,
    ncols_opt: usize,
    has_fusion: bool,
) -> Result<GgmlMmqPlan> {
    if !weight_type.is_mmvq_mmq_weight() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_mmq_workspace_bytes unsupported weight_type {weight_type:?}"
        )));
    }
    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return Ok(GgmlMmqPlan { fixup_bytes: 0, j_best: 64, src1_pad_bytes: 0 }); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let ws = cuda.ops().ggml_mmq_workspace_bytes(
            weight_type.as_raw(),
            to_i32(ncols_x, "ncols_x")?,
            to_i32(nrows_x, "nrows_x")?,
            to_i32(ncols_opt, "ncols_opt")?,
            0,
            1,
            1,
            has_fusion,
        )?;
        return Ok(GgmlMmqPlan {
            fixup_bytes: ws.fixup_bytes,
            j_best: ws.j_best,
            src1_pad_bytes: ws.src1_pad_bytes,
        });
    }

    let _ = (ctx, ncols_x, nrows_x, ncols_opt, has_fusion);
    Err(Error::Unsupported(
        "nn::ggml_mmq_workspace_bytes requires CUDA backend".into(),
    ))
}

/// Prefill quantized GEMM (`mmq`): quantizes F32/BF16 `x` (`[M, K]`) to MMQ Q8_1 layout,
/// allocates Stream-K fixup scratch in `varena` via `StepCtx`, and returns FP32 `[M, N]`.
pub fn ggml_mmq(
    ctx: &StepCtx,
    weight: &Tensor,
    weight_type: GgmlType,
    x: &Tensor,
    nrows_x: usize,
    ncols_x: usize,
    gate: Option<(&Tensor, GgmlGluOp, f32)>,
) -> Result<Tensor> {
    require_contiguous(weight, "weight")?;
    require_contiguous(x, "x")?;
    if !weight_type.is_mmvq_mmq_weight() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_mmq unsupported weight_type {weight_type:?}"
        )));
    }
    let m = x.numel() / ncols_x.max(1);
    if ncols_x == 0 || nrows_x == 0 || m == 0 || x.dim(-1)? != ncols_x {
        return Err(Error::Config(format!(
            "nn::ggml_mmq invalid shape x={:?}, nrows_x={nrows_x}, ncols_x={ncols_x}",
            x.shape()
        )));
    }
    let row_bytes = weight_type.row_bytes(ncols_x)?;
    if weight.numel() < nrows_x * row_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_mmq weight bytes {} < required {}",
            weight.numel(),
            nrows_x * row_bytes
        )));
    }

    ctx.scoped_out([m, nrows_x], DType::F32, |s, out| {
        #[cfg(feature = "metal")]
        if s.engine().is_metal() { return crate::metal_ggml::mmq(s, weight, weight_type, x, out, nrows_x, ncols_x, m, gate); }
        let plan = ggml_mmq_workspace_bytes(s, weight_type, ncols_x, nrows_x, m, gate.is_some())?;
        let vy = ggml_quantize_mmq_q8_1(s, x, weight_type, plan.src1_pad_bytes)?;
        let fixup_buf = if plan.fixup_bytes > 0 {
            Some(s.alloc([plan.fixup_bytes], DType::U8)?)
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        if s.engine().is_cuda() {
            let cuda = s.engine().cuda_inner()?;
            let gate_va = match gate {
                Some((g, _, _)) => {
                    require_contiguous(g, "gate")?;
                    Some(cuda.resolve_va(g)?)
                }
                None => None,
            };
            let fixup_va = match &fixup_buf {
                Some(buf) => Some(cuda.resolve_va(buf)?),
                None => None,
            };
            let stride_row_x = to_i32(ncols_x / weight_type.block_size(), "stride_row_x")?;
            let nrows_i32 = to_i32(nrows_x, "nrows_x")?;
            let m_i32 = to_i32(m, "m")?;
            let padded_k = GgmlType::padded_k(ncols_x);
            let s12 = to_i32((m * padded_k * GGML_BLOCK_Q8_1_BYTES) / (GGML_QK8_1 * 4), "s12")?;
            let launch = GgmlMmqLaunch {
                vx: cuda.resolve_va(weight)?,
                vy_mmq_q8_1: cuda.resolve_va(&vy)?,
                ids_dst: None,
                tile_spec: None,
                dst: cuda.resolve_va(out)?,
                tmp_fixup: fixup_va,
                tmp_fixup_bytes: plan.fixup_bytes,
                gate: gate_va,
                weight_type: weight_type.as_raw(),
                glu_op: gate.map_or(GgmlGluOp::Swiglu as i32, |(_, op, _)| op as i32),
                glu_limit: gate.map_or(0.0, |(_, _, lim)| lim),
                ncols_x: to_i32(ncols_x, "ncols_x")?,
                nrows_x: nrows_i32,
                ncols_dst: m_i32,
                stride_row_x,
                ncols_y: m_i32,
                nrows_dst: nrows_i32,
                nchannels_x: 1,
                nchannels_y: 1,
                stride_channel_x: 0,
                stride_channel_y: s12,
                stride_channel_dst: m_i32 * nrows_i32,
                nsamples_x: 1,
                nsamples_y: 1,
                stride_sample_x: 0,
                stride_sample_y: s12,
                stride_sample_dst: m_i32 * nrows_i32,
                ntj: 0,
                j_best: plan.j_best,
            };
            return cuda.ops().ggml_mmq(&launch, cuda.compute_stream());
        }

        let _ = (vy, fixup_buf, out);
        Err(Error::Unsupported(
            "nn::ggml_mmq requires CUDA backend".into(),
        ))
    })
}

/// Derived scratch buffer sizes for batched MoE `mul_mat_id` MMQ dispatch (`mmid.cu` + `mmq.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlMoeMmqPlanDims {
    pub ne_get_rows: usize,
    pub ids_src1_len: usize,
    pub ids_dst_len: usize,
    pub ntj: usize,
    pub tile_spec_bytes: usize,
    pub ncols_opt: usize,
    pub dedup_bcast: bool,
}

/// Compute and validate device scratch dimensions for `strassen_ggml_mmid_plan` + `strassen_ggml_mmq`.
pub fn ggml_moe_mmq_plan_dims(
    n_experts: usize,
    n_tokens: usize,
    top_k: usize,
    nchannels_y: usize,
    tile_width: usize,
) -> Result<GgmlMoeMmqPlanDims> {
    if n_experts == 0 || n_tokens == 0 || top_k == 0 || top_k > n_experts
        || nchannels_y == 0 || nchannels_y > top_k
        || tile_width == 0 || !tile_width.is_multiple_of(8) || tile_width > 128
    {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmq_plan_dims invalid args n_experts={n_experts}, n_tokens={n_tokens}, top_k={top_k}, nchannels_y={nchannels_y}, tile_width={tile_width}"
        )));
    }
    // Matches `mm_ids_helper_store` 22-bit token / 10-bit slot bit-packing (`mmid.cu`).
    if n_tokens >= (1 << 22) || top_k >= (1 << 10) {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmq_plan_dims exceeds mmid packing bounds: n_tokens={n_tokens}, top_k={top_k}"
        )));
    }
    let ne_get_rows = n_tokens.checked_mul(top_k)
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq_plan_dims ne_get_rows overflow".into()))?;
    let ids_dst_len = ne_get_rows.checked_add(tile_width - 1)
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq_plan_dims ids_dst_len overflow".into()))?;
    let ntj = ne_get_rows.div_ceil(tile_width).checked_add(n_experts)
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq_plan_dims ntj overflow".into()))?;
    let tile_spec_bytes = ntj.checked_mul(GGML_MMID_TILE_SPEC_BYTES)
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq_plan_dims tile_spec_bytes overflow".into()))?;
    Ok(GgmlMoeMmqPlanDims {
        ne_get_rows,
        ids_src1_len: ne_get_rows,
        ids_dst_len,
        ntj,
        tile_spec_bytes,
        ncols_opt: ne_get_rows.div_ceil(n_experts),
        dedup_bcast: nchannels_y == 1 && top_k > 1,
    })
}

/// Batched MoE expert-indexed prefill GEMM (`mul_mat_id` via `mmq`): plans expert tiles on
/// device (`mmid.cu`), quantizes F32/BF16 `x` into expert-sorted MMQ `block_q8_1_mmq` layout
/// (with scatter-dedup when `nchannels_y == 1 && top_k > 1`), allocates Stream-K fixup scratch
/// in `varena` via `StepCtx`, and returns FP32 `[n_tokens, top_k, nrows_x]`.
///
/// - `expert_weights` (`U8`): `[n_experts, nrows_x, row_bytes(ncols_x)]` (+ zero tail padding).
///   When `gate` is `Some`, `expert_weights` is **up** and `gate.0` is **gate** of identical
///   layout (`weight_type.is_mmq_fusion_supported()` and `nrows_x % 128 == 0`).
/// - `x` (`F32`/`Bf16`): `[n_tokens, ncols_x]` or `[n_tokens, 1, ncols_x]` when `nchannels_y == 1`,
///   or `[n_tokens, nchannels_y, ncols_x]` (e.g. `nchannels_y == top_k` for `down_proj`).
/// - `expert_ids` (`I32`): `[n_tokens, ids_stride]` (`ids_stride >= top_k`, accepting both
///   `[n_tokens, top_k]` and `ggml_topk_moe`'s `[n_tokens, n_experts]` zero-copy) or 1D.
#[allow(clippy::too_many_arguments)]
pub fn ggml_moe_mmq(
    ctx: &StepCtx,
    expert_weights: &Tensor,
    weight_type: GgmlType,
    x: &Tensor,
    expert_ids: &Tensor,
    n_experts: usize,
    nrows_x: usize,
    ncols_x: usize,
    n_tokens: usize,
    top_k: usize,
    nchannels_y: usize,
    gate: Option<(&Tensor, GgmlGluOp, f32)>,
) -> Result<Tensor> {
    require_contiguous(expert_weights, "expert_weights")?;
    require_contiguous(x, "x")?;
    require_contiguous(expert_ids, "expert_ids")?;
    if !weight_type.is_mmvq_mmq_weight() {
        return Err(Error::Unsupported(format!("nn::ggml_moe_mmq unsupported weight_type {weight_type:?}")));
    }
    if expert_weights.dtype() != DType::U8 || expert_ids.dtype() != DType::I32 {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmq expects U8 expert_weights and I32 expert_ids, got {} and {}",
            expert_weights.dtype(), expert_ids.dtype()
        )));
    }
    let x_type = match x.dtype() {
        DType::F32 => GgmlType::F32,
        DType::Bf16 => GgmlType::Bf16,
        dt => return Err(Error::Unsupported(format!("nn::ggml_moe_mmq expects F32 or BF16 x, got {dt}"))),
    };
    if nrows_x == 0 || ncols_x == 0 {
        return Err(Error::Config(format!("nn::ggml_moe_mmq invalid nrows_x={nrows_x}, ncols_x={ncols_x}")));
    }
    let _ = ggml_moe_mmq_plan_dims(n_experts, n_tokens, top_k, nchannels_y, 8)?;
    let row_bytes = weight_type.row_bytes(ncols_x)?;
    let total_weight_bytes = n_experts.checked_mul(nrows_x).and_then(|v| v.checked_mul(row_bytes))
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq weight byte size overflow".into()))?;
    if expert_weights.numel() < total_weight_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmq expert_weights bytes {} < required {total_weight_bytes}",
            expert_weights.numel()
        )));
    }
    let x_shape_ok = match x.ndim() {
        2 => nchannels_y == 1 && x.dim(0)? == n_tokens && x.dim(1)? == ncols_x,
        3 => x.dim(0)? == n_tokens && x.dim(1)? == nchannels_y && x.dim(2)? == ncols_x,
        _ => false,
    };
    if !x_shape_ok {
        return Err(Error::Config(format!(
            "nn::ggml_moe_mmq invalid x shape {:?} for n_tokens={n_tokens}, nchannels_y={nchannels_y}, ncols_x={ncols_x}",
            x.shape()
        )));
    }
    let ids_stride = match expert_ids.ndim() {
        2 if expert_ids.dim(0)? == n_tokens && expert_ids.dim(1)? >= top_k => expert_ids.dim(1)?,
        1 if expert_ids.numel() >= n_tokens * top_k => top_k,
        _ => {
            return Err(Error::Config(format!(
                "nn::ggml_moe_mmq invalid expert_ids shape {:?} for n_tokens={n_tokens}, top_k={top_k}",
                expert_ids.shape()
            )));
        }
    };
    if let Some((g, _, _)) = gate {
        require_contiguous(g, "gate")?;
        if !weight_type.is_mmq_fusion_supported() {
            return Err(Error::Unsupported(format!("nn::ggml_moe_mmq fused GLU unsupported for {weight_type:?}")));
        }
        if !nrows_x.is_multiple_of(128) {
            return Err(Error::Unsupported(format!("nn::ggml_moe_mmq fused GLU requires nrows_x % 128 == 0, got {nrows_x}")));
        }
        if g.dtype() != DType::U8 || g.numel() < total_weight_bytes {
            return Err(Error::Config(format!(
                "nn::ggml_moe_mmq gate must be U8 with >= {total_weight_bytes} bytes, got {} ({})",
                g.dtype(), g.numel()
            )));
        }
    }
    let stride_row_x = ncols_x / weight_type.block_size();
    let stride_channel_x = nrows_x.checked_mul(stride_row_x)
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq stride_channel_x overflow".into()))?;
    let total_blocks = n_experts.checked_mul(stride_channel_x)
        .ok_or_else(|| Error::Config("nn::ggml_moe_mmq total_blocks overflow".into()))?;
    if i32::try_from(total_blocks).is_err() {
        return Err(Error::Config(format!("nn::ggml_moe_mmq total weight blocks {total_blocks} exceeds i32")));
    }

    ctx.scoped_out([n_tokens, top_k, nrows_x], DType::F32, |s, out| {
        #[cfg(feature = "metal")]
        if s.engine().is_metal() { return crate::metal_ggml::moe_mmq(s, expert_weights, weight_type, x, expert_ids, out, n_experts, nrows_x, ncols_x, n_tokens, top_k, nchannels_y, ids_stride, gate); }
        #[cfg(feature = "cuda")]
        if s.engine().is_cuda() {
            let cuda = s.engine().cuda_inner()?;
            let ncols_opt = (n_tokens * top_k).div_ceil(n_experts);
            let (ncols_x_i32, nrows_x_i32, ncols_opt_i32) = (
                to_i32(ncols_x, "ncols_x")?, to_i32(nrows_x, "nrows_x")?, to_i32(ncols_opt, "ncols_opt")?,
            );
            let ws0 = cuda.ops().ggml_mmq_workspace_bytes(
                weight_type.as_raw(), ncols_x_i32, nrows_x_i32, ncols_opt_i32, 0, 1, 1, gate.is_some(),
            )?;
            let tile_width = usize::try_from(ws0.j_best)
                .map_err(|_| Error::Config(format!("nn::ggml_moe_mmq invalid j_best={}", ws0.j_best)))?;
            let dims = ggml_moe_mmq_plan_dims(n_experts, n_tokens, top_k, nchannels_y, tile_width)?;
            let ntj_i32 = to_i32(dims.ntj, "ntj")?;
            // Re-query exact Stream-K fixup bytes using the actual MoE `ntj` tile count.
            let fixup_bytes = if gate.is_none() {
                cuda.ops().ggml_mmq_workspace_bytes(
                    weight_type.as_raw(), ncols_x_i32, nrows_x_i32, ncols_opt_i32, ntj_i32, 1, 1, false,
                )?.fixup_bytes
            } else {
                0
            };
            let ids_src1 = s.alloc([dims.ids_src1_len], DType::I32)?;
            let ids_dst = s.alloc([dims.ids_dst_len], DType::I32)?;
            let tile_spec = s.alloc([dims.tile_spec_bytes], DType::U8)?;
            let vy = s.alloc([GgmlType::mmq_q8_1_bytes(ncols_x, dims.ne_get_rows, ws0.src1_pad_bytes)], DType::U8)?;
            let fixup_buf = if fixup_bytes > 0 { Some(s.alloc([fixup_bytes], DType::U8)?) } else { None };
            let stream = cuda.compute_stream();

            cuda.ops().ggml_mmid_plan(
                cuda.resolve_va(expert_ids)?, cuda.resolve_va(&ids_src1)?,
                cuda.resolve_va(&ids_dst)?, cuda.resolve_va(&tile_spec)?,
                to_i32(n_experts, "n_experts")?, to_i32(n_tokens, "n_tokens")?,
                to_i32(top_k, "top_k")?, to_i32(nchannels_y, "nchannels_y")?,
                ws0.j_best, to_i32(ids_stride, "ids_stride")?, to_i32(nchannels_y, "sis1")?,
                dims.dedup_bcast, Some(cuda.resolve_va(out)?), nrows_x_i32,
                to_i64(nrows_x, "stride_channel_dst")?, to_i64(top_k * nrows_x, "stride_col_dst")?,
                stream,
            )?;

            let ne00 = to_i64(ncols_x, "ne00")?;
            let ne0_padded = to_i64(GgmlType::padded_k(ncols_x), "ne0_padded")?;
            let s12 = to_i64(nchannels_y * ncols_x, "s12")?;
            let s13 = to_i64(n_tokens * nchannels_y * ncols_x, "s13")?;
            cuda.ops().ggml_quantize_mmq_q8_1(
                cuda.resolve_va(x)?, x_type.as_raw(), Some(cuda.resolve_va(&ids_src1)?),
                cuda.resolve_va(&vy)?, weight_type.as_raw(), ne00, ne00, s12, s13, ne0_padded,
                to_i64(dims.ne_get_rows, "ne_get_rows")?,
                if dims.dedup_bcast { to_i64(n_tokens, "ne2")? } else { 1 },
                1, dims.dedup_bcast,
                if dims.dedup_bcast { to_i32(top_k, "top_k")? } else { 0 },
                stream,
            )?;

            let ne_get_rows_i32 = to_i32(dims.ne_get_rows, "ne_get_rows")?;
            let launch = GgmlMmqLaunch {
                vx: cuda.resolve_va(expert_weights)?, vy_mmq_q8_1: cuda.resolve_va(&vy)?,
                ids_dst: Some(cuda.resolve_va(&ids_dst)?), tile_spec: Some(cuda.resolve_va(&tile_spec)?),
                dst: cuda.resolve_va(out)?,
                tmp_fixup: match &fixup_buf { Some(b) => Some(cuda.resolve_va(b)?), None => None },
                tmp_fixup_bytes: fixup_bytes,
                gate: match gate { Some((g, _, _)) => Some(cuda.resolve_va(g)?), None => None },
                weight_type: weight_type.as_raw(),
                glu_op: gate.map_or(GgmlGluOp::Swiglu as i32, |(_, op, _)| op as i32),
                glu_limit: gate.map_or(0.0, |(_, _, lim)| lim),
                ncols_x: ncols_x_i32, nrows_x: nrows_x_i32, ncols_dst: ne_get_rows_i32,
                stride_row_x: to_i32(stride_row_x, "stride_row_x")?,
                ncols_y: ne_get_rows_i32, nrows_dst: nrows_x_i32,
                nchannels_x: to_i32(n_experts, "n_experts")?, nchannels_y: 1,
                stride_channel_x: to_i32(stride_channel_x, "stride_channel_x")?,
                // Unused when `ids_dst != nullptr` (`mmq.cuh` resets `offset_y = 0` & `offset_dst = 0`).
                stride_channel_y: 0, stride_channel_dst: 0, nsamples_x: 1, nsamples_y: 1,
                stride_sample_x: 0, stride_sample_y: 0, stride_sample_dst: 0,
                ntj: ntj_i32, j_best: ws0.j_best,
            };
            return cuda.ops().ggml_mmq(&launch, stream);
        }

        let _ = (s, out, x_type, ids_stride, stride_row_x, stride_channel_x);
        Err(Error::Unsupported("nn::ggml_moe_mmq requires CUDA backend".into()))
    })
}

/// Build MoE `mul_mat_id` tile plan (`ids_src1`, `ids_dst`, `tile_spec`) on device for
/// prefill MoE `mmq` dispatch (`mmid.cu`).
#[allow(clippy::too_many_arguments)]
pub fn ggml_mmid_plan(
    ctx: &StepCtx,
    ids: &Tensor,
    ids_src1: &mut Tensor,
    ids_dst: &mut Tensor,
    tile_spec: &mut Tensor,
    n_experts: usize,
    n_tokens: usize,
    n_expert_used: usize,
    nchannels_y: usize,
    tile_width: usize,
    write_inverse: bool,
    dst: Option<&mut Tensor>,
    nrows: usize,
) -> Result<()> {
    require_contiguous(ids, "ids")?;
    require_contiguous(ids_src1, "ids_src1")?;
    require_contiguous(ids_dst, "ids_dst")?;
    require_contiguous(tile_spec, "tile_spec")?;
    if ids.dtype() != DType::I32 || ids_src1.dtype() != DType::I32 || ids_dst.dtype() != DType::I32
    {
        return Err(Error::Config(
            "nn::ggml_mmid_plan expects I32 ids, ids_src1, ids_dst".into(),
        ));
    }
    if tile_spec.dtype() != DType::U8 {
        return Err(Error::Config(format!(
            "nn::ggml_mmid_plan expects U8 tile_spec buffer, got {}",
            tile_spec.dtype()
        )));
    }
    if n_experts == 0
        || n_tokens == 0
        || n_expert_used == 0
        || n_expert_used > n_experts
        || nchannels_y == 0
        || tile_width == 0
        || !tile_width.is_multiple_of(8)
        || tile_width > 128
    {
        return Err(Error::Config(format!(
            "nn::ggml_mmid_plan invalid args n_experts={n_experts}, n_tokens={n_tokens}, n_expert_used={n_expert_used}, tile_width={tile_width}"
        )));
    }
    let ne_get_rows = n_tokens * n_expert_used;
    let ntj = ne_get_rows.div_ceil(tile_width) + n_experts;
    if ids_src1.numel() < ne_get_rows
        || ids_dst.numel() < ne_get_rows + tile_width - 1
        || tile_spec.numel() < ntj * GGML_MMID_TILE_SPEC_BYTES
    {
        return Err(Error::Config(
            "nn::ggml_mmid_plan scratch buffer smaller than required".into(),
        ));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let dst_va = match dst {
            Some(d) => {
                require_contiguous(d, "dst")?;
                Some(cuda.resolve_va(d)?)
            }
            None => None,
        };
        let si1 = to_i32(n_expert_used, "si1")?;
        let sis1 = to_i32(nchannels_y, "sis1")?;
        return cuda.ops().ggml_mmid_plan(
            cuda.resolve_va(ids)?,
            cuda.resolve_va(ids_src1)?,
            cuda.resolve_va(ids_dst)?,
            cuda.resolve_va(tile_spec)?,
            to_i32(n_experts, "n_experts")?,
            to_i32(n_tokens, "n_tokens")?,
            to_i32(n_expert_used, "n_expert_used")?,
            to_i32(nchannels_y, "nchannels_y")?,
            to_i32(tile_width, "tile_width")?,
            si1,
            sis1,
            write_inverse,
            dst_va,
            to_i32(nrows, "nrows")?,
            to_i64(nrows, "stride_channel_dst")?,
            to_i64(n_expert_used * nrows, "stride_col_dst")?,
            cuda.compute_stream(),
        );
    }

    let _ = (ctx, write_inverse, dst, nrows);
    Err(Error::Unsupported(
        "nn::ggml_mmid_plan requires CUDA backend".into(),
    ))
}

/// Update device `KV_max[]` (and optional causal FP16 mask `[n_seqs, n_q, kv_capacity]`) from
/// device `d_seq_len` (`[n_seqs]`, `I32`) so `fattn-vec` runs inside a whole-token CUDA graph
/// with zero host sync or graph recompilation per token.
pub fn ggml_set_kv_max(
    ctx: &StepCtx,
    d_seq_len: &Tensor,
    kv_max_out: &mut Tensor,
    mask_f16_out: Option<&mut Tensor>,
    n_q: usize,
    kv_capacity: usize,
) -> Result<()> {
    require_contiguous(d_seq_len, "d_seq_len")?;
    require_contiguous(kv_max_out, "kv_max_out")?;
    if d_seq_len.dtype() != DType::I32 || kv_max_out.dtype() != DType::I32 {
        return Err(Error::Config(
            "nn::ggml_set_kv_max expects I32 d_seq_len and I32 kv_max_out".into(),
        ));
    }
    if n_q == 0 || kv_capacity == 0 || !kv_capacity.is_multiple_of(128) {
        return Err(Error::Config(format!(
            "nn::ggml_set_kv_max invalid n_q={n_q}, kv_capacity={kv_capacity} (must be multiple of 128)"
        )));
    }
    let n_seqs = d_seq_len.numel();
    let ncols = if n_q == 1 { 1 } else { 2 };
    let ntiles_x = n_q.div_ceil(ncols);
    if kv_max_out.numel() < n_seqs * ntiles_x {
        return Err(Error::Config(format!(
            "nn::ggml_set_kv_max kv_max_out numel {} < required {}",
            kv_max_out.numel(),
            n_seqs * ntiles_x
        )));
    }
    if let Some(mask) = mask_f16_out.as_deref() {
        require_contiguous(mask, "mask_f16_out")?;
        if mask.dtype() != DType::Fp16 {
            return Err(Error::Config(format!(
                "nn::ggml_set_kv_max expects Fp16 mask_f16_out, got {}",
                mask.dtype()
            )));
        }
        if mask.numel() < n_seqs * n_q * kv_capacity {
            return Err(Error::Config(format!(
                "nn::ggml_set_kv_max mask_f16_out numel {} < required {}",
                mask.numel(),
                n_seqs * n_q * kv_capacity
            )));
        }
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::set_kv_max(ctx, d_seq_len, kv_max_out, mask_f16_out, n_seqs, ntiles_x, n_q, kv_capacity); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let mask_va = match mask_f16_out {
            Some(m) => Some(cuda.resolve_va(m)?),
            None => None,
        };
        return cuda.ops().ggml_set_kv_max(
            cuda.resolve_va(d_seq_len)?,
            cuda.resolve_va(kv_max_out)?,
            mask_va,
            to_i32(n_seqs, "n_seqs")?,
            to_i32(ntiles_x, "ntiles_x")?,
            to_i32(n_q, "n_q")?,
            to_i32(kv_capacity, "kv_capacity")?,
            cuda.compute_stream(),
        );
    }

    let _ = ctx;
    Err(Error::Unsupported(
        "nn::ggml_set_kv_max requires CUDA backend".into(),
    ))
}

/// Query required varena workspace bytes and optimal split-K `parallel_blocks` for
/// [`ggml_fattn_vec_graph`].
pub fn ggml_fattn_vec_workspace_bytes(
    ctx: &StepCtx,
    cfg: &GgmlFattnVecConfig,
) -> Result<(usize, i32)> {
    validate_fattn_vec_config(cfg)?;
    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::fattn_vec_workspace_plan(ctx, cfg); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let launch = fattn_launch_from_cfg(cfg, 0, 0, 0, None, None, None, 0, None, 0)?;
        let ws = cuda.ops().ggml_fattn_vec_workspace_bytes(&launch)?;
        return Ok((ws.workspace_bytes, ws.parallel_blocks));
    }

    let _ = ctx;
    Err(Error::Unsupported(
        "nn::ggml_fattn_vec_workspace_bytes requires CUDA backend".into(),
    ))
}

fn validate_fattn_vec_config(cfg: &GgmlFattnVecConfig) -> Result<()> {
    if !matches!(cfg.head_dim, 64 | 128 | 256) {
        return Err(Error::Unsupported(format!(
            "nn::ggml_fattn_vec_graph unsupported head_dim={} (supported: 64, 128, 256)",
            cfg.head_dim
        )));
    }
    if !cfg.kv_type.is_fattn_kv() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_fattn_vec_graph unsupported kv_type {:?}",
            cfg.kv_type
        )));
    }
    if cfg.n_q == 0
        || cfg.n_head_q == 0
        || cfg.n_head_kv == 0
        || !cfg.n_head_q.is_multiple_of(cfg.n_head_kv)
        || cfg.n_seqs == 0
        || cfg.kv_capacity == 0
        || !cfg.kv_capacity.is_multiple_of(128)
    {
        return Err(Error::Config(format!(
            "nn::ggml_fattn_vec_graph invalid geometry: {cfg:?}"
        )));
    }
    if cfg.logit_softcap != 0.0 && cfg.head_dim == 64 {
        return Err(Error::Unsupported(
            "nn::ggml_fattn_vec_graph logit_softcap is only supported for head_dim 128 or 256"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn fattn_launch_from_cfg(
    cfg: &GgmlFattnVecConfig,
    q_va: u64,
    k_va: u64,
    v_va: u64,
    mask_va: Option<u64>,
    sinks_va: Option<u64>,
    kv_max_va: Option<u64>,
    dst_va: u64,
    ws_va: Option<u64>,
    ws_bytes: usize,
) -> Result<GgmlFattnVecLaunch> {
    let q_nb1 = to_i64(cfg.head_dim * 4, "q_nb1")?;
    let q_nb2 = to_i64(cfg.n_q * cfg.head_dim * 4, "q_nb2")?;
    let q_nb3 = to_i64(cfg.n_head_q * cfg.n_q * cfg.head_dim * 4, "q_nb3")?;
    let kv_row_bytes = cfg.kv_type.row_bytes(cfg.head_dim)?;
    let kv_nb1 = to_i64(kv_row_bytes, "kv_nb1")?;
    let kv_nb2 = to_i64(cfg.kv_capacity * kv_row_bytes, "kv_nb2")?;
    let kv_nb3 = to_i64(cfg.n_head_kv * cfg.kv_capacity * kv_row_bytes, "kv_nb3")?;
    let mask_nb1 = to_i64(cfg.kv_capacity * 2, "mask_nb1")?;
    let mask_nb2 = 0i64;
    let mask_nb3 = to_i64(cfg.n_q * cfg.kv_capacity * 2, "mask_nb3")?;
    Ok(GgmlFattnVecLaunch {
        q: q_va,
        k: k_va,
        v: v_va,
        mask: mask_va,
        sinks: sinks_va,
        kv_max: kv_max_va,
        dst: dst_va,
        workspace: ws_va,
        workspace_bytes: ws_bytes,
        q_nb1,
        q_nb2,
        q_nb3,
        k_nb1: kv_nb1,
        k_nb2: kv_nb2,
        k_nb3: kv_nb3,
        v_nb1: kv_nb1,
        v_nb2: kv_nb2,
        v_nb3: kv_nb3,
        mask_nb1,
        mask_nb2,
        mask_nb3,
        scale: cfg.scale,
        max_bias: cfg.max_bias,
        logit_softcap: cfg.logit_softcap,
        head_dim: to_i32(cfg.head_dim, "head_dim")?,
        type_k: cfg.kv_type.as_raw(),
        type_v: cfg.kv_type.as_raw(),
        n_q: to_i32(cfg.n_q, "n_q")?,
        n_head_q: to_i32(cfg.n_head_q, "n_head_q")?,
        n_head_kv: to_i32(cfg.n_head_kv, "n_head_kv")?,
        n_seqs: to_i32(cfg.n_seqs, "n_seqs")?,
        kv_capacity: to_i32(cfg.kv_capacity, "kv_capacity")?,
        mask_ne1: to_i32(cfg.n_q, "mask_ne1")?,
        mask_ne2: 1,
        mask_ne3: to_i32(cfg.n_seqs, "mask_ne3")?,
        parallel_blocks: cfg.parallel_blocks,
    })
}

/// Whole-token CUDA-graph-capturable decode FlashAttention (`fattn-vec`).
///
/// Tensor layouts matching upstream `ggml-cuda`:
/// - `q`: FP32 `[n_seqs, n_head_q, n_q, head_dim]`
/// - `k`, `v`: `[n_seqs, n_head_kv, kv_capacity, row_bytes(head_dim)]` (in `cfg.kv_type`)
/// - `mask_f16`: optional FP16 `[n_seqs, n_q, kv_capacity]` (e.g. written by [`ggml_set_kv_max`])
/// - `kv_max`: optional I32 `[n_seqs, ceil(n_q / ncols)]` (written by [`ggml_set_kv_max`])
/// - `out`: FP32 `[n_seqs, n_q, n_head_q, head_dim]` (permuted `[0, 2, 1, 3]`!)
#[allow(clippy::too_many_arguments)]
pub fn ggml_fattn_vec_graph(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask_f16: Option<&Tensor>,
    sinks: Option<&Tensor>,
    kv_max: Option<&Tensor>,
    workspace: Option<&mut Tensor>,
    out: &mut Tensor,
    cfg: &GgmlFattnVecConfig,
) -> Result<()> {
    validate_fattn_vec_config(cfg)?;
    require_contiguous(q, "q")?;
    require_contiguous(k, "k")?;
    require_contiguous(v, "v")?;
    require_contiguous(out, "out")?;
    if q.dtype() != DType::F32 || out.dtype() != DType::F32 {
        return Err(Error::Config(
            "nn::ggml_fattn_vec_graph expects F32 q and F32 out".into(),
        ));
    }
    if q.numel() < cfg.n_seqs * cfg.n_head_q * cfg.n_q * cfg.head_dim
        || out.numel() < cfg.n_seqs * cfg.n_q * cfg.n_head_q * cfg.head_dim
    {
        return Err(Error::Config(
            "nn::ggml_fattn_vec_graph q or out buffer too small".into(),
        ));
    }
    let kv_bytes = cfg.n_seqs * cfg.n_head_kv * cfg.kv_capacity * cfg.kv_type.row_bytes(cfg.head_dim)?;
    if k.numel() * k.dtype().byte_size() < kv_bytes || v.numel() * v.dtype().byte_size() < kv_bytes
    {
        return Err(Error::Config(
            "nn::ggml_fattn_vec_graph k or v cache buffer too small".into(),
        ));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::fattn_vec(ctx, q, k, v, mask_f16, sinks, workspace, out, cfg); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let mask_va = match mask_f16 {
            Some(m) => {
                require_contiguous(m, "mask_f16")?;
                Some(cuda.resolve_va(m)?)
            }
            None => None,
        };
        let sinks_va = match sinks {
            Some(s) => {
                require_contiguous(s, "sinks")?;
                Some(cuda.resolve_va(s)?)
            }
            None => None,
        };
        let kv_max_va = match kv_max {
            Some(km) => {
                require_contiguous(km, "kv_max")?;
                Some(cuda.resolve_va(km)?)
            }
            None => None,
        };
        let (ws_va, ws_bytes) = match workspace {
            Some(ws) => {
                require_contiguous(ws, "workspace")?;
                (Some(cuda.resolve_va(ws)?), ws.numel() * ws.dtype().byte_size())
            }
            None => (None, 0),
        };
        let launch = fattn_launch_from_cfg(
            cfg,
            cuda.resolve_va(q)?,
            cuda.resolve_va(k)?,
            cuda.resolve_va(v)?,
            mask_va,
            sinks_va,
            kv_max_va,
            cuda.resolve_va(out)?,
            ws_va,
            ws_bytes,
        )?;
        return cuda.ops().ggml_fattn_vec(&launch, cuda.compute_stream());
    }

    let _ = (ctx, mask_f16, sinks, kv_max, workspace);
    Err(Error::Unsupported(
        "nn::ggml_fattn_vec_graph requires CUDA backend".into(),
    ))
}

/// Gated Delta Net linear-attention step (recurrent decode or chunked Tensor Core MMA prefill).
#[allow(clippy::too_many_arguments)]
pub fn ggml_gdn_step(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state_in: &Tensor,
    dst: &mut Tensor,
    state_out: &mut Tensor,
    cfg: &GgmlGdnConfig,
) -> Result<()> {
    for (t, name) in [
        (q, "q"),
        (k, "k"),
        (v, "v"),
        (g, "g"),
        (beta, "beta"),
        (state_in, "state_in"),
        (&*dst, "dst"),
        (&*state_out, "state_out"),
    ] {
        require_contiguous(t, name)?;
        if t.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "nn::ggml_gdn_step expects F32 `{name}`, got {}",
                t.dtype()
            )));
        }
    }
    if !matches!(cfg.s_v, 16 | 32 | 64 | 128) {
        return Err(Error::Unsupported(format!(
            "nn::ggml_gdn_step unsupported s_v={} (supported: 16, 32, 64, 128)",
            cfg.s_v
        )));
    }
    if cfg.h_v == 0
        || cfg.h_qk == 0
        || !cfg.h_v.is_multiple_of(cfg.h_qk)
        || cfg.n_tokens == 0
        || cfg.n_seqs == 0
        || cfg.rq3 == 0
        || !cfg.n_seqs.is_multiple_of(cfg.rq3)
    {
        return Err(Error::Config(format!(
            "nn::ggml_gdn_step invalid config: {cfg:?}"
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::gdn_step(ctx, q, k, v, g, beta, state_in, dst, state_out, cfg); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let launch = GgmlGdnLaunch {
            q: cuda.resolve_va(q)?,
            k: cuda.resolve_va(k)?,
            v: cuda.resolve_va(v)?,
            g: cuda.resolve_va(g)?,
            beta: cuda.resolve_va(beta)?,
            state_in: cuda.resolve_va(state_in)?,
            dst: cuda.resolve_va(dst)?,
            state_out: cuda.resolve_va(state_out)?,
            sq1: cfg.sq1,
            sq2: cfg.sq2,
            sq3: cfg.sq3,
            sv1: cfg.sv1,
            sv2: cfg.sv2,
            sv3: cfg.sv3,
            sb1: cfg.sb1,
            sb2: cfg.sb2,
            sb3: cfg.sb3,
            scale: cfg.scale,
            s_v: to_i32(cfg.s_v, "s_v")?,
            h_v: to_i32(cfg.h_v, "h_v")?,
            h_qk: to_i32(cfg.h_qk, "h_qk")?,
            n_tokens: to_i32(cfg.n_tokens, "n_tokens")?,
            n_seqs: to_i32(cfg.n_seqs, "n_seqs")?,
            rq3: to_i32(cfg.rq3, "rq3")?,
            kda: cfg.kda,
            allow_mma_prefill: cfg.allow_mma_prefill,
        };
        return cuda.ops().ggml_gdn(&launch, cuda.compute_stream());
    }

    let _ = ctx;
    Err(Error::Unsupported(
        "nn::ggml_gdn_step requires CUDA backend".into(),
    ))
}

/// Depthwise causal `ssm_conv` (with optional fused bias + SiLU) on FP32 tensors.
pub fn ggml_ssm_conv(
    ctx: &StepCtx,
    conv_x: &Tensor,
    conv_w: &Tensor,
    bias: Option<&Tensor>,
    dst: &mut Tensor,
    cfg: &GgmlSsmConvConfig,
) -> Result<()> {
    require_contiguous(conv_x, "conv_x")?;
    require_contiguous(conv_w, "conv_w")?;
    require_contiguous(dst, "dst")?;
    if conv_x.dtype() != DType::F32 || conv_w.dtype() != DType::F32 || dst.dtype() != DType::F32 {
        return Err(Error::Config(
            "nn::ggml_ssm_conv expects F32 conv_x, conv_w, and dst".into(),
        ));
    }
    if !matches!(cfg.nc, 2 | 3 | 4 | 5 | 7 | 9 | 15) {
        return Err(Error::Unsupported(format!(
            "nn::ggml_ssm_conv unsupported nc={} (supported: 2, 3, 4, 5, 7, 9, 15)",
            cfg.nc
        )));
    }
    if cfg.nr == 0 || !cfg.nr.is_multiple_of(128) || cfg.n_t == 0 || cfg.n_s == 0 {
        return Err(Error::Config(format!(
            "nn::ggml_ssm_conv invalid dims: {cfg:?}"
        )));
    }
    if bias.is_some() && !cfg.apply_silu {
        return Err(Error::Unsupported(
            "nn::ggml_ssm_conv fused bias requires apply_silu=true".into(),
        ));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::ssm_conv(ctx, conv_x, conv_w, bias, dst, cfg); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let bias_va = match bias {
            Some(b) => {
                require_contiguous(b, "bias")?;
                if b.dtype() != DType::F32 {
                    return Err(Error::Config("nn::ggml_ssm_conv bias must be F32".into()));
                }
                Some(cuda.resolve_va(b)?)
            }
            None => None,
        };
        let src0_nb0 = 4i32;
        let src0_nb1 = to_i32((cfg.nc - 1 + cfg.n_t) * 4, "src0_nb1")?;
        let src0_nb2 = to_i32(cfg.nr * (cfg.nc - 1 + cfg.n_t) * 4, "src0_nb2")?;
        let src1_nb1 = to_i32(cfg.nc * 4, "src1_nb1")?;
        let dst_nb0 = 4i32;
        let dst_nb1 = to_i32(cfg.nr * 4, "dst_nb1")?;
        let dst_nb2 = to_i32(cfg.n_t * cfg.nr * 4, "dst_nb2")?;
        let launch = GgmlSsmConvLaunch {
            src0: cuda.resolve_va(conv_x)?,
            src1: cuda.resolve_va(conv_w)?,
            bias: bias_va,
            dst: cuda.resolve_va(dst)?,
            src0_nb0,
            src0_nb1,
            src0_nb2,
            src1_nb1,
            dst_nb0,
            dst_nb1,
            dst_nb2,
            nc: to_i32(cfg.nc, "nc")?,
            nr: to_i32(cfg.nr, "nr")?,
            n_t: to_i32(cfg.n_t, "n_t")?,
            n_s: to_i32(cfg.n_s, "n_s")?,
            apply_silu: cfg.apply_silu,
        };
        return cuda.ops().ggml_ssm_conv(&launch, cuda.compute_stream());
    }

    let _ = ctx;
    Err(Error::Unsupported(
        "nn::ggml_ssm_conv requires CUDA backend".into(),
    ))
}

/// Fused recurrent-state `ssm_conv_state` (`d_conv == 4` + SiLU + ring-state update).
#[allow(clippy::too_many_arguments)]
pub fn ggml_ssm_conv_state(
    ctx: &StepCtx,
    state: &Tensor,
    cols: Option<&Tensor>,
    x: &Tensor,
    conv_w: &Tensor,
    store: &mut Tensor,
    silu_dst: &mut Tensor,
    cfg: &GgmlSsmConvStateConfig,
) -> Result<()> {
    for (t, name) in [
        (state, "state"),
        (x, "x"),
        (conv_w, "conv_w"),
        (&*store, "store"),
        (&*silu_dst, "silu_dst"),
    ] {
        require_contiguous(t, name)?;
        if t.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "nn::ggml_ssm_conv_state expects F32 `{name}`, got {}",
                t.dtype()
            )));
        }
    }
    if cfg.d_conv != 4 || cfg.nr == 0 || !cfg.nr.is_multiple_of(128) || cfg.n_t == 0 || cfg.n_t > 32
    {
        return Err(Error::Config(format!(
            "nn::ggml_ssm_conv_state invalid config: {cfg:?}"
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::ssm_conv_state(ctx, state, cols, x, conv_w, store, silu_dst, cfg); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let cols_va = match cols {
            Some(c) => {
                require_contiguous(c, "cols")?;
                if c.dtype() != DType::I32 {
                    return Err(Error::Config("nn::ggml_ssm_conv_state cols must be I32".into()));
                }
                Some(cuda.resolve_va(c)?)
            }
            None => None,
        };
        let launch = GgmlSsmConvStateLaunch {
            state: cuda.resolve_va(state)?,
            cols: cols_va,
            x: cuda.resolve_va(x)?,
            conv_w: cuda.resolve_va(conv_w)?,
            store: cuda.resolve_va(store)?,
            silu_dst: cuda.resolve_va(silu_dst)?,
            state_sc: cfg.state_sc,
            state_sj: cfg.state_sj,
            state_ss: cfg.state_ss,
            cols_ss: cfg.cols_ss,
            x_st: cfg.x_st,
            x_ss: cfg.x_ss,
            store_sc: cfg.store_sc,
            store_sj: cfg.store_sj,
            store_ss: cfg.store_ss,
            n_dst: cfg.n_dst,
            conv_w_nb1: cfg.conv_w_nb1,
            silu_dst_nb1: cfg.silu_dst_nb1,
            silu_dst_nb2: cfg.silu_dst_nb2,
            nr: to_i32(cfg.nr, "nr")?,
            n_t: to_i32(cfg.n_t, "n_t")?,
            n_s: to_i32(cfg.n_s, "n_s")?,
            d_conv: to_i32(cfg.d_conv, "d_conv")?,
        };
        return cuda.ops().ggml_ssm_conv_state(&launch, cuda.compute_stream());
    }

    let _ = (ctx, cols);
    Err(Error::Unsupported(
        "nn::ggml_ssm_conv_state requires CUDA backend".into(),
    ))
}

/// Apply RoPE, NeoX RoPE, Qwen M-RoPE / IM-RoPE, or Vision RoPE via vendored `ggml-cuda` `rope`.
pub fn ggml_rope_mrope(
    ctx: &StepCtx,
    src: &Tensor,
    pos: &Tensor,
    freq_factors: Option<&Tensor>,
    dst: &mut Tensor,
    params: &GgmlRopeParams,
) -> Result<()> {
    require_contiguous(src, "src")?;
    require_contiguous(pos, "pos")?;
    require_contiguous(dst, "dst")?;
    if pos.dtype() != DType::I32 {
        return Err(Error::Config(format!(
            "nn::ggml_rope_mrope expects I32 pos, got {}",
            pos.dtype()
        )));
    }
    let src_type = GgmlType::from_dtype(src.dtype()).ok_or_else(|| {
        Error::Unsupported(format!("nn::ggml_rope_mrope unsupported src dtype {}", src.dtype()))
    })?;
    let dst_type = GgmlType::from_dtype(dst.dtype()).ok_or_else(|| {
        Error::Unsupported(format!("nn::ggml_rope_mrope unsupported dst dtype {}", dst.dtype()))
    })?;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::rope(ctx, src, pos, freq_factors, Some(dst), params); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let ff_va = match freq_factors {
            Some(f) => {
                require_contiguous(f, "freq_factors")?;
                if f.dtype() != DType::F32 {
                    return Err(Error::Config(
                        "nn::ggml_rope_mrope freq_factors must be F32".into(),
                    ));
                }
                Some(cuda.resolve_va(f)?)
            }
            None => None,
        };
        let launch = GgmlRopeLaunch {
            src: cuda.resolve_va(src)?,
            pos: cuda.resolve_va(pos)?,
            freq_factors: ff_va,
            row_indices: None,
            dst: cuda.resolve_va(dst)?,
            src_type: src_type.as_raw(),
            dst_type: dst_type.as_raw(),
            mode: params.mode as i32,
            ne00: to_i32(params.ne00, "ne00")?,
            ne01: to_i32(params.ne01, "ne01")?,
            ne02: to_i32(params.ne02, "ne02")?,
            ne03: to_i32(params.ne03, "ne03")?,
            s01: to_i32(params.s01, "s01")?,
            s02: to_i32(params.s02, "s02")?,
            s03: to_i32(params.s03, "s03")?,
            s1: to_i32(params.s1, "s1")?,
            s2: to_i32(params.s2, "s2")?,
            s3: to_i32(params.s3, "s3")?,
            n_dims: to_i32(params.n_dims, "n_dims")?,
            n_ctx_orig: to_i32(params.n_ctx_orig, "n_ctx_orig")?,
            freq_base: params.freq_base,
            freq_scale: params.freq_scale,
            ext_factor: params.ext_factor,
            attn_factor: params.attn_factor,
            beta_fast: params.beta_fast,
            beta_slow: params.beta_slow,
            truncate: params.truncate,
            sections: params.sections,
            set_rows_stride: 0,
            inplace: params.inplace,
        };
        return cuda.ops().ggml_rope(&launch, cuda.compute_stream());
    }

    let _ = (ctx, freq_factors, params, src_type, dst_type);
    Err(Error::Unsupported(
        "nn::ggml_rope_mrope requires CUDA backend".into(),
    ))
}

/// Apply RoPE, NeoX RoPE, or Qwen M-RoPE / IM-RoPE **in-place** on `x` via vendored `ggml-cuda`
/// `rope` (`src == dst`, `inplace = true`, zero extra scratch allocation, `cr-401` M2E).
pub fn ggml_rope_mrope_in_place(
    ctx: &StepCtx,
    x: &mut Tensor,
    pos: &Tensor,
    freq_factors: Option<&Tensor>,
    params: &GgmlRopeParams,
) -> Result<()> {
    require_contiguous(x, "x")?;
    require_contiguous(pos, "pos")?;
    if pos.dtype() != DType::I32 {
        return Err(Error::Config(format!(
            "nn::ggml_rope_mrope_in_place expects I32 pos, got {}",
            pos.dtype()
        )));
    }
    if params.mode == GgmlRopeMode::Vision {
        return Err(Error::Unsupported(
            "nn::ggml_rope_mrope_in_place does not support GgmlRopeMode::Vision".into(),
        ));
    }
    let dt = GgmlType::from_dtype(x.dtype()).ok_or_else(|| {
        Error::Unsupported(format!(
            "nn::ggml_rope_mrope_in_place unsupported dtype {}",
            x.dtype()
        ))
    })?;

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::rope(ctx, x, pos, freq_factors, None, params); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let ff_va = match freq_factors {
            Some(f) => {
                require_contiguous(f, "freq_factors")?;
                if f.dtype() != DType::F32 {
                    return Err(Error::Config(
                        "nn::ggml_rope_mrope_in_place freq_factors must be F32".into(),
                    ));
                }
                Some(cuda.resolve_va(f)?)
            }
            None => None,
        };
        let x_va = cuda.resolve_va(x)?;
        let launch = GgmlRopeLaunch {
            src: x_va,
            pos: cuda.resolve_va(pos)?,
            freq_factors: ff_va,
            row_indices: None,
            dst: x_va,
            src_type: dt.as_raw(),
            dst_type: dt.as_raw(),
            mode: params.mode as i32,
            ne00: to_i32(params.ne00, "ne00")?,
            ne01: to_i32(params.ne01, "ne01")?,
            ne02: to_i32(params.ne02, "ne02")?,
            ne03: to_i32(params.ne03, "ne03")?,
            s01: to_i32(params.s01, "s01")?,
            s02: to_i32(params.s02, "s02")?,
            s03: to_i32(params.s03, "s03")?,
            s1: to_i32(params.s01, "s1")?,
            s2: to_i32(params.s02, "s2")?,
            s3: to_i32(params.s03, "s3")?,
            n_dims: to_i32(params.n_dims, "n_dims")?,
            n_ctx_orig: to_i32(params.n_ctx_orig, "n_ctx_orig")?,
            freq_base: params.freq_base,
            freq_scale: params.freq_scale,
            ext_factor: params.ext_factor,
            attn_factor: params.attn_factor,
            beta_fast: params.beta_fast,
            beta_slow: params.beta_slow,
            truncate: params.truncate,
            sections: params.sections,
            set_rows_stride: 0,
            inplace: true,
        };
        return cuda.ops().ggml_rope(&launch, cuda.compute_stream());
    }

    let _ = (ctx, freq_factors, params, dt);
    Err(Error::Unsupported(
        "nn::ggml_rope_mrope_in_place requires CUDA backend".into(),
    ))
}

/// Fused Top-K MoE router (`topk-moe`).
///
/// Note: upstream `topk-moe.cu` writes `ids_out` with row stride `n_experts` (`[n_rows, n_experts]`)
/// and `weights_out` with shape `[n_rows, n_expert_used]`.
pub fn ggml_topk_moe(
    ctx: &StepCtx,
    logits: &Tensor,
    bias: Option<&Tensor>,
    weights_out: &mut Tensor,
    ids_out: &mut Tensor,
    cfg: &GgmlTopkMoeConfig,
) -> Result<()> {
    require_contiguous(logits, "logits")?;
    require_contiguous(weights_out, "weights_out")?;
    require_contiguous(ids_out, "ids_out")?;
    if logits.dtype() != DType::F32
        || weights_out.dtype() != DType::F32
        || ids_out.dtype() != DType::I32
    {
        return Err(Error::Config(
            "nn::ggml_topk_moe expects F32 logits/weights_out and I32 ids_out".into(),
        ));
    }
    if logits.numel() < cfg.n_rows * cfg.n_experts
        || weights_out.numel() < cfg.n_rows * cfg.n_expert_used
        || ids_out.numel() < cfg.n_rows * cfg.n_experts
    {
        return Err(Error::Config(
            "nn::ggml_topk_moe buffer size smaller than required".into(),
        ));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::topk_moe(ctx, logits, bias, weights_out, ids_out, cfg); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let bias_va = match bias {
            Some(b) => {
                require_contiguous(b, "bias")?;
                if b.dtype() != DType::F32 {
                    return Err(Error::Config("nn::ggml_topk_moe bias must be F32".into()));
                }
                Some(cuda.resolve_va(b)?)
            }
            None => None,
        };
        let launch = GgmlTopkMoeLaunch {
            logits: cuda.resolve_va(logits)?,
            bias: bias_va,
            weights_out: cuda.resolve_va(weights_out)?,
            ids_out: cuda.resolve_va(ids_out)?,
            n_rows: to_i32(cfg.n_rows, "n_rows")?,
            n_experts: to_i32(cfg.n_experts, "n_experts")?,
            n_expert_used: to_i32(cfg.n_expert_used, "n_expert_used")?,
            use_sigmoid: cfg.use_sigmoid,
            use_sqrt_softplus: cfg.use_sqrt_softplus,
            with_norm: cfg.with_norm,
            delayed_softmax: cfg.delayed_softmax,
            n_groups: cfg.n_groups,
            n_group_used: cfg.n_group_used,
            clamp_val: cfg.clamp_val,
            norm_bias: cfg.norm_bias,
            scale_val: cfg.scale_val,
        };
        return cuda.ops().ggml_topk_moe(&launch, cuda.compute_stream());
    }

    let _ = (ctx, bias);
    Err(Error::Unsupported(
        "nn::ggml_topk_moe requires CUDA backend".into(),
    ))
}

/// Per-row bitonic FP32 argsort (`[nrows, ncols]` -> `I32 [nrows, ncols]`).
pub fn ggml_argsort_f32(
    ctx: &StepCtx,
    x: &Tensor,
    dst: &mut Tensor,
    descending: bool,
) -> Result<()> {
    require_contiguous(x, "x")?;
    require_contiguous(dst, "dst")?;
    if x.dtype() != DType::F32 || dst.dtype() != DType::I32 {
        return Err(Error::Config(
            "nn::ggml_argsort_f32 expects F32 x and I32 dst".into(),
        ));
    }
    if x.ndim() < 1 || x.numel() != dst.numel() {
        return Err(Error::Config(format!(
            "nn::ggml_argsort_f32 shape mismatch x={:?}, dst={:?}",
            x.shape(),
            dst.shape()
        )));
    }
    let ncols = x.dim(-1)?;
    let nrows = x.numel() / ncols.max(1);

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::argsort_f32(ctx, x, dst, nrows, ncols, descending); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_argsort_f32(
            cuda.resolve_va(x)?,
            cuda.resolve_va(dst)?,
            to_i32(ncols, "ncols")?,
            to_i32(nrows, "nrows")?,
            descending,
            cuda.compute_stream(),
        );
    }

    let _ = (ctx, descending, ncols, nrows);
    Err(Error::Unsupported(
        "nn::ggml_argsort_f32 requires CUDA backend".into(),
    ))
}

/// Quantized or dense embedding row gather (`get_rows`): gathers `ids.numel()` rows of width
/// `ne00` from `table` (`table_type`) into contiguous `dst` (`F32`, `Fp16`, `Bf16`, or `I32`).
pub fn ggml_get_rows(
    ctx: &StepCtx,
    table: &Tensor,
    table_type: GgmlType,
    ids: &Tensor,
    dst: &mut Tensor,
    ne00: usize,
) -> Result<()> {
    require_contiguous(table, "table")?;
    require_contiguous(ids, "ids")?;
    require_contiguous(dst, "dst")?;
    if ids.dtype() != DType::I32 {
        return Err(Error::Config(format!(
            "nn::ggml_get_rows expects I32 ids, got {}",
            ids.dtype()
        )));
    }
    let dst_type = GgmlType::from_dtype(dst.dtype()).ok_or_else(|| {
        Error::Unsupported(format!(
            "nn::ggml_get_rows unsupported dst dtype {}",
            dst.dtype()
        ))
    })?;
    let nb01 = table_type.row_bytes(ne00)?;
    let n_ids = ids.numel();
    let dst_row_bytes = ne00 * dst.dtype().byte_size();
    if dst.numel() * dst.dtype().byte_size() < n_ids * dst_row_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_get_rows dst buffer too small for {n_ids} rows of width {ne00}"
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::get_rows(ctx, table, table_type, ids, dst, ne00); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let table_bytes = table.numel() * table.dtype().byte_size();
        return cuda.ops().ggml_get_rows(
            cuda.resolve_va(table)?,
            table_type.as_raw(),
            cuda.resolve_va(ids)?,
            cuda.resolve_va(dst)?,
            dst_type.as_raw(),
            to_i64(ne00, "ne00")?,
            nb01,
            table_bytes,
            table_bytes,
            to_i64(n_ids, "ne10")?,
            1,
            1,
            4,
            n_ids * 4,
            n_ids * 4,
            dst_row_bytes,
            n_ids * dst_row_bytes,
            n_ids * dst_row_bytes,
            cuda.compute_stream(),
        );
    }

    let _ = (ctx, dst_type, nb01);
    Err(Error::Unsupported(
        "nn::ggml_get_rows requires CUDA backend".into(),
    ))
}

/// Graph-capturable device-indexed KV scatter (`strassen_ggml_kv_scatter`, `cr-401` M2C):
/// reads live token positions `d_pos` (`I32`, first `n_seqs * n_q` elements) directly on GPU and
/// scatters FP32 `k_src`/`v_src` (`[n_seqs, n_q, n_head_kv, head_dim]`) into fixed-VA
/// `k_cache`/`v_cache` (`[n_seqs, n_head_kv, kv_capacity, row_storage_elems]`), encoding on-the-fly
/// to `F16`, `Bf16`, `F8E4m3`, `Q8_0`, or `Q4_0` with optional sliding-window ring modulo (`is_ring`).
///
/// On CPU, runs a bit-identical reference mirror so unit tests can verify every format & bound.
#[allow(clippy::too_many_arguments)]
pub fn ggml_kv_scatter(
    ctx: &StepCtx,
    k_src: &Tensor,
    v_src: &Tensor,
    d_pos: &Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    kv_type: GgmlType,
    n_seqs: usize,
    n_q: usize,
    n_head_kv: usize,
    head_dim: usize,
    kv_capacity: usize,
    is_ring: bool,
) -> Result<()> {
    require_contiguous(k_src, "k_src")?;
    require_contiguous(v_src, "v_src")?;
    require_contiguous(d_pos, "d_pos")?;
    require_contiguous(k_cache, "k_cache")?;
    require_contiguous(v_cache, "v_cache")?;
    if !kv_type.is_fattn_kv() {
        return Err(Error::Unsupported(format!(
            "nn::ggml_kv_scatter unsupported kv_type {kv_type:?}"
        )));
    }
    if k_src.dtype() != DType::F32 || v_src.dtype() != DType::F32 || d_pos.dtype() != DType::I32 {
        return Err(Error::Config(
            "nn::ggml_kv_scatter expects F32 k_src/v_src and I32 d_pos".into(),
        ));
    }
    if n_seqs == 0 || n_q == 0 || n_head_kv == 0 || head_dim == 0 || kv_capacity == 0 {
        return Err(Error::Config(format!(
            "nn::ggml_kv_scatter invalid dims n_seqs={n_seqs}, n_q={n_q}, n_head_kv={n_head_kv}, head_dim={head_dim}, kv_capacity={kv_capacity}"
        )));
    }
    let row_bytes = kv_type.row_bytes(head_dim)?;
    let expected_src = n_seqs
        .checked_mul(n_q)
        .and_then(|v| v.checked_mul(n_head_kv))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| Error::Config("nn::ggml_kv_scatter src size overflow".into()))?;
    if k_src.numel() < expected_src || v_src.numel() < expected_src {
        return Err(Error::Config(format!(
            "nn::ggml_kv_scatter k_src/v_src numel ({}, {}) < required {expected_src}",
            k_src.numel(),
            v_src.numel()
        )));
    }
    if d_pos.numel() < n_seqs * n_q {
        return Err(Error::Config(format!(
            "nn::ggml_kv_scatter d_pos numel {} < required {}",
            d_pos.numel(),
            n_seqs * n_q
        )));
    }
    let expected_cache_bytes = n_seqs
        .checked_mul(n_head_kv)
        .and_then(|v| v.checked_mul(kv_capacity))
        .and_then(|v| v.checked_mul(row_bytes))
        .ok_or_else(|| Error::Config("nn::ggml_kv_scatter cache size overflow".into()))?;
    if k_cache.byte_len() < expected_cache_bytes || v_cache.byte_len() < expected_cache_bytes {
        return Err(Error::Config(format!(
            "nn::ggml_kv_scatter cache bytes ({}, {}) < required {expected_cache_bytes}",
            k_cache.byte_len(),
            v_cache.byte_len()
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::kv_scatter(ctx, k_src, v_src, d_pos, k_cache, v_cache, kv_type, n_seqs, n_q, n_head_kv, head_dim, kv_capacity, is_ring); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_kv_scatter(
            cuda.resolve_va(k_src)?,
            cuda.resolve_va(v_src)?,
            cuda.resolve_va(d_pos)?,
            cuda.resolve_va(k_cache)?,
            cuda.resolve_va(v_cache)?,
            kv_type.as_raw(),
            to_i32(n_seqs, "n_seqs")?,
            to_i32(n_q, "n_q")?,
            to_i32(n_head_kv, "n_head_kv")?,
            to_i32(head_dim, "head_dim")?,
            to_i32(kv_capacity, "kv_capacity")?,
            is_ring,
            cuda.compute_stream(),
        );
    }

    // Exact CPU reference mirror matching `strassen_ggml_kv_scatter_*_kernel`.
    let k_vals = ctx.engine().read_tensor_f32_cpu(k_src)?;
    let v_vals = ctx.engine().read_tensor_f32_cpu(v_src)?;
    let pos_raw = ctx.engine().download_tensor_bytes(d_pos)?;
    let mut k_bytes = ctx.engine().download_tensor_bytes(k_cache)?;
    let mut v_bytes = ctx.engine().download_tensor_bytes(v_cache)?;
    let cap_i32 = i32::try_from(kv_capacity)
        .map_err(|_| Error::Config("kv_capacity overflows i32".into()))?;

    for s in 0..n_seqs {
        for t in 0..n_q {
            let p_idx = s * n_q + t;
            let raw_pos = i32::from_le_bytes([
                pos_raw[p_idx * 4],
                pos_raw[p_idx * 4 + 1],
                pos_raw[p_idx * 4 + 2],
                pos_raw[p_idx * 4 + 3],
            ]);
            if raw_pos < 0 {
                continue;
            }
            let phys_pos = if is_ring { raw_pos % cap_i32 } else { raw_pos };
            if phys_pos < 0 || phys_pos >= cap_i32 {
                continue;
            }
            let phys = phys_pos as usize;
            for h in 0..n_head_kv {
                let src_off = ((s * n_q + t) * n_head_kv + h) * head_dim;
                let dst_off = ((s * n_head_kv + h) * kv_capacity + phys) * row_bytes;
                encode_kv_row_cpu(
                    kv_type,
                    &k_vals[src_off..src_off + head_dim],
                    &mut k_bytes[dst_off..dst_off + row_bytes],
                );
                encode_kv_row_cpu(
                    kv_type,
                    &v_vals[src_off..src_off + head_dim],
                    &mut v_bytes[dst_off..dst_off + row_bytes],
                );
            }
        }
    }
    ctx.engine().upload_into_tensor_bytes(k_cache, &k_bytes)?;
    ctx.engine().upload_into_tensor_bytes(v_cache, &v_bytes)?;
    Ok(())
}

/// Graph-capturable Qwen4Exp QSA sparse indexer update + top-k FP16 mask builder
/// (`strassen_ggml_qsa_sparse_mask`, `cr-401` M2C).
///
/// Scatters `ik` (`[m, indexer_dim]`) into `key_cache` (`[kv_capacity, indexer_dim]`) at GPU
/// positions `d_pos[0..m]`, updates completed mean-pooled blocks in `pooled_keys`
/// (`[kv_capacity.div_ceil(pool_size), indexer_dim]`), and when `mask_f16_out` is `Some`,
/// scores `iq` (`[m, indexer_dim]`) against all complete pooled keys and writes the exact causal
/// top-`top_k_blocks` FP16 mask (`[1, m, kv_capacity]`, `0.0` allowed / `-inf` masked).
#[allow(clippy::too_many_arguments)]
pub fn ggml_qsa_sparse_mask(
    ctx: &StepCtx,
    iq: Option<&Tensor>,
    ik: &Tensor,
    d_pos: &Tensor,
    key_cache: &mut Tensor,
    pooled_keys: &mut Tensor,
    mask_f16_out: Option<&mut Tensor>,
    m: usize,
    indexer_dim: usize,
    pool_size: usize,
    top_k_blocks: usize,
    kv_capacity: usize,
) -> Result<()> {
    require_contiguous(ik, "ik")?;
    require_contiguous(d_pos, "d_pos")?;
    require_contiguous(key_cache, "key_cache")?;
    require_contiguous(pooled_keys, "pooled_keys")?;
    if ik.dtype() != DType::F32
        || d_pos.dtype() != DType::I32
        || key_cache.dtype() != DType::F32
        || pooled_keys.dtype() != DType::F32
    {
        return Err(Error::Config(
            "nn::ggml_qsa_sparse_mask expects F32 ik/key_cache/pooled_keys and I32 d_pos".into(),
        ));
    }
    if m == 0 || indexer_dim == 0 || pool_size == 0 || top_k_blocks == 0 || kv_capacity == 0 {
        return Err(Error::Config(format!(
            "nn::ggml_qsa_sparse_mask invalid dims m={m}, indexer_dim={indexer_dim}, pool_size={pool_size}, top_k_blocks={top_k_blocks}, kv_capacity={kv_capacity}"
        )));
    }
    let num_pools = kv_capacity.div_ceil(pool_size);
    if ik.numel() < m * indexer_dim
        || d_pos.numel() < m
        || key_cache.numel() < kv_capacity * indexer_dim
        || pooled_keys.numel() < num_pools * indexer_dim
    {
        return Err(Error::Config(
            "nn::ggml_qsa_sparse_mask buffer smaller than required".into(),
        ));
    }
    if let Some(ref mask) = mask_f16_out {
        require_contiguous(mask, "mask_f16_out")?;
        if mask.dtype() != DType::Fp16 || mask.numel() < m * kv_capacity {
            return Err(Error::Config(
                "nn::ggml_qsa_sparse_mask mask_f16_out must be Fp16 with at least m * kv_capacity elems".into(),
            ));
        }
        let iq_t = iq.ok_or_else(|| {
            Error::Config("nn::ggml_qsa_sparse_mask requires iq when mask_f16_out is Some".into())
        })?;
        require_contiguous(iq_t, "iq")?;
        if iq_t.dtype() != DType::F32 || iq_t.numel() < m * indexer_dim {
            return Err(Error::Config(
                "nn::ggml_qsa_sparse_mask iq must be F32 with at least m * indexer_dim elems".into(),
            ));
        }
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() { return crate::metal_ggml::qsa_sparse_mask(ctx, iq, ik, d_pos, key_cache, pooled_keys, mask_f16_out, m, indexer_dim, pool_size, top_k_blocks, kv_capacity); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let iq_va = match iq {
            Some(t) => Some(cuda.resolve_va(t)?),
            None => None,
        };
        let mask_va = match mask_f16_out {
            Some(ref t) => Some(cuda.resolve_va(t)?),
            None => None,
        };
        return cuda.ops().ggml_qsa_sparse_mask(
            iq_va,
            cuda.resolve_va(ik)?,
            cuda.resolve_va(d_pos)?,
            cuda.resolve_va(key_cache)?,
            cuda.resolve_va(pooled_keys)?,
            mask_va,
            to_i32(m, "m")?,
            to_i32(indexer_dim, "indexer_dim")?,
            to_i32(pool_size, "pool_size")?,
            to_i32(top_k_blocks, "top_k_blocks")?,
            to_i32(kv_capacity, "kv_capacity")?,
            cuda.compute_stream(),
        );
    }

    // Exact CPU reference mirror matching `strassen_qsa_*_kernel`.
    let ik_vals = ctx.engine().read_tensor_f32_cpu(ik)?;
    let pos_raw = ctx.engine().download_tensor_bytes(d_pos)?;
    let mut kc_vals = ctx.engine().read_tensor_f32_cpu(key_cache)?;
    let mut pk_vals = ctx.engine().read_tensor_f32_cpu(pooled_keys)?;
    let mut positions = Vec::with_capacity(m);
    for t in 0..m {
        positions.push(i32::from_le_bytes([
            pos_raw[t * 4],
            pos_raw[t * 4 + 1],
            pos_raw[t * 4 + 2],
            pos_raw[t * 4 + 3],
        ]));
    }
    for (t, &pos) in positions.iter().enumerate() {
        if pos >= 0 && (pos as usize) < kv_capacity {
            let dst = (pos as usize) * indexer_dim;
            let src = t * indexer_dim;
            kc_vals[dst..dst + indexer_dim].copy_from_slice(&ik_vals[src..src + indexer_dim]);
        }
    }
    let inv_pool = 1.0_f32 / (pool_size as f32);
    for &pos in &positions {
        if pos >= 0 && (pos as usize) < kv_capacity && ((pos as usize) + 1).is_multiple_of(pool_size) {
            let p = (pos as usize) / pool_size;
            let start = p * pool_size;
            for c in 0..indexer_dim {
                let mut sum = 0.0_f32;
                for j in 0..pool_size {
                    sum += kc_vals[(start + j) * indexer_dim + c];
                }
                pk_vals[p * indexer_dim + c] = sum * inv_pool;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(key_cache, &kc_vals)?;
    ctx.engine().write_tensor_f32_cpu(pooled_keys, &pk_vals)?;

    if let (Some(iq_t), Some(mask_t)) = (iq, mask_f16_out) {
        let iq_vals = ctx.engine().read_tensor_f32_cpu(iq_t)?;
        let zero_h = 0x0000u16.to_le_bytes();
        let neg_inf_h = 0xFC00u16.to_le_bytes();
        let mut mask_bytes = vec![0u8; mask_t.byte_len()];
        for (t, &raw_pos) in positions.iter().enumerate() {
            let row_byte_off = t * kv_capacity * 2;
            if raw_pos < 0 {
                for k in 0..kv_capacity {
                    mask_bytes[row_byte_off + k * 2..row_byte_off + k * 2 + 2]
                        .copy_from_slice(&neg_inf_h);
                }
                continue;
            }
            let cur_abs = (raw_pos as usize).min(kv_capacity - 1);
            let my_pool = cur_abs / pool_size;
            let num_complete = ((cur_abs + 1) / pool_size).min(num_pools);
            let iq_row = &iq_vals[t * indexer_dim..(t + 1) * indexer_dim];
            let mut scores = Vec::with_capacity(num_complete);
            for p in 0..num_complete {
                let pk_row = &pk_vals[p * indexer_dim..(p + 1) * indexer_dim];
                let dot: f32 = iq_row.iter().zip(pk_row.iter()).map(|(&a, &b)| a * b).sum();
                scores.push(dot);
            }
            let eff_top_k = top_k_blocks.max(1);
            let mut selected = vec![false; num_complete];
            for p in 0..num_complete {
                let my_score = scores[p];
                let mut rank = 0usize;
                for (q, &sq) in scores.iter().enumerate() {
                    if sq > my_score || (sq == my_score && q < p) {
                        rank += 1;
                    }
                }
                if rank < eff_top_k {
                    selected[p] = true;
                }
            }
            for k in 0..kv_capacity {
                let pk = k / pool_size;
                let allow = k <= cur_abs && (pk == my_pool || (pk < num_complete && selected[pk]));
                let bits = if allow { &zero_h } else { &neg_inf_h };
                mask_bytes[row_byte_off + k * 2..row_byte_off + k * 2 + 2].copy_from_slice(bits);
            }
        }
        ctx.engine().upload_into_tensor_bytes(mask_t, &mask_bytes)?;
    }
    Ok(())
}

fn read_i32_vec_cpu(ctx: &StepCtx, t: &Tensor, n: usize) -> Result<Vec<i32>> {
    let raw = ctx.engine().download_tensor_bytes(t)?;
    Ok((0..n).map(|i| i32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]])).collect())
}

fn write_i32_vec_cpu(ctx: &StepCtx, t: &mut Tensor, vals: &[i32]) -> Result<()> {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.engine().upload_into_tensor_bytes(t, &raw)
}

fn ggml_f32_bf16_type(dt: DType, name: &str) -> Result<GgmlType> {
    match dt {
        DType::F32 => Ok(GgmlType::F32),
        DType::Bf16 => Ok(GgmlType::Bf16),
        other => Err(Error::Unsupported(format!("{name} expects F32/BF16, got {other}"))),
    }
}

fn ggml_norm_weight_type(dt: DType, name: &str) -> Result<GgmlType> {
    match dt {
        DType::F32 => Ok(GgmlType::F32),
        DType::Fp16 => Ok(GgmlType::F16),
        DType::Bf16 => Ok(GgmlType::Bf16),
        other => Err(Error::Unsupported(format!("{name} expects F32/FP16/BF16, got {other}"))),
    }
}

fn quantize_row_q8_1_cpu(row_y: &[f32], nblocks_padded: usize, out: &mut [u8]) {
    for b in 0..nblocks_padded {
        let mut blk_y = [0.0_f32; GGML_QK8_1];
        let mut amax = 0.0_f32;
        for (l, slot) in blk_y.iter_mut().enumerate() {
            if let Some(&v) = row_y.get(b * GGML_QK8_1 + l) { *slot = v; amax = amax.max(v.abs()); }
        }
        let dq = amax / 127.0_f32;
        let dst = &mut out[b * GGML_BLOCK_Q8_1_BYTES..(b + 1) * GGML_BLOCK_Q8_1_BYTES];
        let mut q_sum = 0i32;
        for (l, &v) in blk_y.iter().enumerate() {
            let q = if dq > 0.0 { (v / dq).round().clamp(-127.0, 127.0) as i32 } else { 0 };
            q_sum += q;
            dst[4 + l] = (q as i8) as u8;
        }
        dst[0..2].copy_from_slice(&f32_to_f16_bits_cpu(dq).to_le_bytes());
        dst[2..4].copy_from_slice(&f32_to_f16_bits_cpu(dq * q_sum as f32).to_le_bytes());
    }
}

/// Per-stream grouped RMSNorm over `[n_tokens, hc, d]` with optional norm and padded `block_q8_1` outputs.
#[allow(clippy::too_many_arguments)]
pub fn ggml_grouped_rms_norm_q8_1_into(
    ctx: &StepCtx, x: &Tensor, weight: Option<&Tensor>, eps: f32, add_one: bool,
    dst_q8_1_opt: Option<&mut Tensor>, dst_norm_opt: Option<&mut Tensor>,
) -> Result<()> {
    require_contiguous(x, "x")?;
    let x_type = ggml_f32_bf16_type(x.dtype(), "nn::ggml_grouped_rms_norm_q8_1_into x")?;
    if x.ndim() != 3 || (dst_q8_1_opt.is_none() && dst_norm_opt.is_none()) {
        return Err(Error::Config("nn::ggml_grouped_rms_norm_q8_1_into expects 3D x and >=1 output".into()));
    }
    let (n_tokens, hc, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    let ncols = hc * d;
    if n_tokens == 0 || ncols == 0 { return Err(Error::Config("empty grouped RMSNorm input".into())); }
    let w_type = if let Some(w) = weight {
        require_contiguous(w, "weight")?;
        if w.numel() != ncols { return Err(Error::Config("weight numel != hc*d".into())); }
        ggml_norm_weight_type(w.dtype(), "nn::ggml_grouped_rms_norm_q8_1_into weight")?
    } else { GgmlType::F32 };
    let nblocks_padded = GgmlType::padded_k(ncols) / GGML_QK8_1;
    if let Some(ref q8) = dst_q8_1_opt {
        require_contiguous(q8, "dst_q8_1_opt")?;
        if q8.dtype() != DType::U8 || q8.numel() < n_tokens * nblocks_padded * GGML_BLOCK_Q8_1_BYTES {
            return Err(Error::Config("dst_q8_1_opt buffer too small or non-U8".into()));
        }
    }
    let dn_type = if let Some(ref nd) = dst_norm_opt {
        require_contiguous(nd, "dst_norm_opt")?;
        if nd.numel() < n_tokens * ncols { return Err(Error::Config("dst_norm_opt too small".into())); }
        ggml_f32_bf16_type(nd.dtype(), "nn::ggml_grouped_rms_norm_q8_1_into dst_norm_opt")?
    } else { GgmlType::F32 };
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_grouped_rms_norm_q8_1(
            cuda.resolve_va(x)?, x_type.as_raw(), weight.map(|w| cuda.resolve_va(w)).transpose()?, w_type.as_raw(),
            eps, add_one, to_i32(n_tokens, "n_tokens")?, to_i32(hc, "hc")?, to_i32(d, "d")?,
            to_i32(nblocks_padded, "nblocks_padded")?, dst_q8_1_opt.as_ref().map(|t| cuda.resolve_va(t)).transpose()?,
            dst_norm_opt.as_ref().map(|t| cuda.resolve_va(t)).transpose()?, dn_type.as_raw(), cuda.compute_stream(),
        );
    }
    let _ = (x_type, w_type, dn_type);
    let xv = ctx.engine().read_tensor_f32_cpu(x)?;
    let wv = weight.map(|w| ctx.engine().read_tensor_f32_cpu(w)).transpose()?;
    let row_bytes = nblocks_padded * GGML_BLOCK_Q8_1_BYTES;
    let mut q8_b = dst_q8_1_opt.as_ref().map(|q| vec![0u8; q.byte_len()]);
    let mut norm_v = dst_norm_opt.as_ref().map(|n| vec![0.0_f32; n.numel()]);
    let mut row_y = vec![0.0_f32; ncols];
    for t in 0..n_tokens {
        let off = t * ncols;
        for s in 0..hc {
            let so = off + s * d;
            let sum_sq = xv[so..so + d].iter().fold(0.0_f32, |a, &v| v.mul_add(v, a));
            let inv = 1.0_f32 / (sum_sq / d as f32 + eps).sqrt();
            for c in 0..d {
                let col = s * d + c;
                let w = wv.as_deref().map_or(1.0_f32, |w| if add_one { w[col] + 1.0 } else { w[col] });
                let y = xv[off + col] * inv * w;
                row_y[col] = y;
                if let Some(ref mut nb) = norm_v { nb[off + col] = y; }
            }
        }
        if let Some(ref mut qb) = q8_b { quantize_row_q8_1_cpu(&row_y, nblocks_padded, &mut qb[t * row_bytes..(t + 1) * row_bytes]); }
    }
    if let (Some(q8), Some(qb)) = (dst_q8_1_opt, q8_b) { ctx.engine().upload_into_tensor_bytes(q8, &qb)?; }
    if let (Some(nd), Some(nb)) = (dst_norm_opt, norm_v) { ctx.engine().write_tensor_f32_cpu(nd, &nb)?; }
    Ok(())
}

/// Vendored `dsv4-hc` gated hyper-connection pre-mix allocating `[n_tokens, n_embd]`.
pub fn ggml_hc_pre_gated(ctx: &StepCtx, x: &Tensor, gate: &Tensor, scale: f32) -> Result<Tensor> {
    require_contiguous(x, "x")?;
    if x.ndim() != 3 { return Err(Error::Config("nn::ggml_hc_pre_gated expects 3D x".into())); }
    let mut dst = ctx.alloc([x.dim(0)?, x.dim(2)?], x.dtype())?;
    ggml_hc_pre_gated_into(ctx, x, gate, scale, &mut dst)?;
    Ok(dst)
}

/// Vendored `dsv4-hc` gated HC pre-mix: `dst[t,c] = scale * sum_s x[t,s,c] * sigmoid(gate[t,s,c])`.
pub fn ggml_hc_pre_gated_into(ctx: &StepCtx, x: &Tensor, gate: &Tensor, scale: f32, dst: &mut Tensor) -> Result<()> {
    for (t, n) in [(x, "x"), (gate, "gate"), (dst, "dst")] { require_contiguous(t, n)?; }
    let dt = ggml_f32_bf16_type(x.dtype(), "nn::ggml_hc_pre_gated_into")?;
    if x.ndim() != 3 || gate.dtype() != x.dtype() || dst.dtype() != x.dtype() {
        return Err(Error::Config("nn::ggml_hc_pre_gated_into expects 3D x and matching dtypes".into()));
    }
    let (nt, hc, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
    if nt == 0 || hc == 0 || d == 0 || gate.numel() != x.numel() || dst.numel() != nt * d {
        return Err(Error::Config("nn::ggml_hc_pre_gated_into shape mismatch".into()));
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_hc_pre_gated(
            cuda.resolve_va(x)?, cuda.resolve_va(gate)?, cuda.resolve_va(dst)?, dt.as_raw(),
            to_i32(d, "n_embd")?, to_i32(hc, "hc")?, to_i32(nt, "n_tokens")?, scale, cuda.compute_stream(),
        );
    }
    let _ = dt;
    let (xv, gv) = (ctx.engine().read_tensor_f32_cpu(x)?, ctx.engine().read_tensor_f32_cpu(gate)?);
    let mut out = vec![0.0_f32; nt * d];
    for t in 0..nt {
        for c in 0..d {
            out[t * d + c] = scale * (0..hc).map(|s| {
                let i = (t * hc + s) * d + c;
                xv[i] / (1.0_f32 + (-gv[i]).exp())
            }).sum::<f32>();
        }
    }
    ctx.engine().write_tensor_f32_cpu(dst, &out)
}

/// Vendored `dsv4-hc` gated HC post-add (`residual_opt = None` updates `dst` in-place).
pub fn ggml_hc_post_add_into(
    ctx: &StepCtx, block_out: &Tensor, residual_opt: Option<&Tensor>, raw_inject: &Tensor,
    gate_scale_out: f32, dst: &mut Tensor,
) -> Result<()> {
    for (t, n) in [(block_out, "block_out"), (raw_inject, "raw_inject"), (dst, "dst")] { require_contiguous(t, n)?; }
    let dt = ggml_f32_bf16_type(dst.dtype(), "nn::ggml_hc_post_add_into")?;
    if dst.ndim() != 3 || block_out.dtype() != dst.dtype() || raw_inject.dtype() != dst.dtype() {
        return Err(Error::Config("nn::ggml_hc_post_add_into expects 3D dst and matching dtypes".into()));
    }
    let (nt, hc, d) = (dst.dim(0)?, dst.dim(1)?, dst.dim(2)?);
    if nt == 0 || hc == 0 || d == 0 || block_out.numel() != nt * d || raw_inject.numel() != nt * hc {
        return Err(Error::Config("nn::ggml_hc_post_add_into shape mismatch".into()));
    }
    if let Some(r) = residual_opt {
        require_contiguous(r, "residual")?;
        if r.dtype() != dst.dtype() || r.shape() != dst.shape() { return Err(Error::Config("residual mismatch".into())); }
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let dst_va = cuda.resolve_va(dst)?;
        let res_va = match residual_opt { Some(r) => cuda.resolve_va(r)?, None => dst_va };
        return cuda.ops().ggml_hc_post_add(
            cuda.resolve_va(block_out)?, res_va, cuda.resolve_va(raw_inject)?, dst_va, dt.as_raw(),
            to_i32(d, "n_embd")?, to_i32(hc, "hc")?, to_i32(nt, "n_tokens")?, gate_scale_out, cuda.compute_stream(),
        );
    }
    let _ = dt;
    let bv = ctx.engine().read_tensor_f32_cpu(block_out)?;
    let rv = ctx.engine().read_tensor_f32_cpu(residual_opt.unwrap_or(dst))?;
    let iv = ctx.engine().read_tensor_f32_cpu(raw_inject)?;
    let mut out = vec![0.0_f32; nt * hc * d];
    for t in 0..nt {
        for s in 0..hc {
            let p = gate_scale_out / (1.0_f32 + (-iv[t * hc + s]).exp());
            for c in 0..d { let i = (t * hc + s) * d + c; out[i] = rv[i] + bv[t * d + c] * p; }
        }
    }
    ctx.engine().write_tensor_f32_cpu(dst, &out)
}

/// Graph-capturable QSA raw key scatter + completed-pool mean & RMSNorm into RoPE scratch.
#[allow(clippy::too_many_arguments)]
pub fn ggml_qsa_scatter_and_pool_norm(
    ctx: &StepCtx, k_raw: &Tensor, d_pos: &Tensor, k_norm_w: Option<&Tensor>, eps: f32, add_one: bool,
    key_cache: &mut Tensor, new_pool_scratch: &mut Tensor, new_pool_ids_out: &mut Tensor,
    new_pool_pos4_out: &mut Tensor, kpool: usize,
) -> Result<()> {
    for (t, n) in [(k_raw, "k_raw"), (d_pos, "d_pos"), (key_cache, "key_cache"), (new_pool_scratch, "new_pool_scratch"),
        (new_pool_ids_out, "new_pool_ids_out"), (new_pool_pos4_out, "new_pool_pos4_out")] { require_contiguous(t, n)?; }
    if k_raw.dtype() != DType::F32 || key_cache.dtype() != DType::F32 || new_pool_scratch.dtype() != DType::F32
        || d_pos.dtype() != DType::I32 || new_pool_ids_out.dtype() != DType::I32 || new_pool_pos4_out.dtype() != DType::I32
        || k_raw.ndim() != 2 || key_cache.ndim() != 2 || kpool == 0
    { return Err(Error::Config("nn::ggml_qsa_scatter_and_pool_norm invalid dtypes/dims".into())); }
    let (m, d, kv_cap) = (k_raw.dim(0)?, k_raw.dim(1)?, key_cache.dim(0)?);
    if m == 0 || d == 0 || kv_cap == 0 || key_cache.dim(1)? != d || d_pos.numel() < m
        || new_pool_scratch.numel() < m * d || new_pool_ids_out.numel() < m || new_pool_pos4_out.numel() < 4 * m
    { return Err(Error::Config("nn::ggml_qsa_scatter_and_pool_norm buffer mismatch".into())); }
    let kw_type = if let Some(w) = k_norm_w {
        require_contiguous(w, "k_norm_w")?;
        if w.numel() != d { return Err(Error::Config("k_norm_w numel != idx_dim".into())); }
        ggml_norm_weight_type(w.dtype(), "nn::ggml_qsa_scatter_and_pool_norm k_norm_w")?
    } else { GgmlType::F32 };
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_qsa_scatter_and_pool_norm(
            cuda.resolve_va(k_raw)?, cuda.resolve_va(d_pos)?, k_norm_w.map(|w| cuda.resolve_va(w)).transpose()?,
            kw_type.as_raw(), eps, add_one, cuda.resolve_va(key_cache)?, cuda.resolve_va(new_pool_scratch)?,
            cuda.resolve_va(new_pool_ids_out)?, cuda.resolve_va(new_pool_pos4_out)?,
            to_i32(m, "m")?, to_i32(d, "idx_dim")?, to_i32(kpool, "kpool")?, to_i32(kv_cap, "kv_capacity")?, cuda.compute_stream(),
        );
    }
    let _ = kw_type;
    let (kr, positions) = (ctx.engine().read_tensor_f32_cpu(k_raw)?, read_i32_vec_cpu(ctx, d_pos, m)?);
    let kw = k_norm_w.map(|w| ctx.engine().read_tensor_f32_cpu(w)).transpose()?;
    let mut kc = ctx.engine().read_tensor_f32_cpu(key_cache)?;
    for (t, &pos) in positions.iter().enumerate() {
        if pos >= 0 && (pos as usize) < kv_cap {
            kc[pos as usize * d..(pos as usize + 1) * d].copy_from_slice(&kr[t * d..(t + 1) * d]);
        }
    }
    let (mut scratch, mut ids, mut pos4) = (vec![0.0_f32; new_pool_scratch.numel()], vec![-1i32; new_pool_ids_out.numel()], vec![0i32; new_pool_pos4_out.numel()]);
    let inv_kp = 1.0_f32 / kpool as f32;
    for (t, &pos) in positions.iter().enumerate() {
        if pos >= 0 && (pos as usize) < kv_cap && (pos as usize + 1).is_multiple_of(kpool) {
            let (p, start) = (pos as usize / kpool, (pos as usize / kpool) * kpool);
            ids[t] = p as i32;
            for a in 0..4 { pos4[a * m + t] = start as i32; }
            let mut sum_sq = 0.0_f32;
            for c in 0..d {
                let mv = (0..kpool).map(|j| kc[(start + j) * d + c]).sum::<f32>() * inv_kp;
                scratch[t * d + c] = mv;
                sum_sq = mv.mul_add(mv, sum_sq);
            }
            let inv_rms = 1.0_f32 / (sum_sq / d as f32 + eps).sqrt();
            for c in 0..d {
                let w = kw.as_deref().map_or(1.0_f32, |w| if add_one { w[c] + 1.0 } else { w[c] });
                scratch[t * d + c] *= inv_rms * w;
            }
        }
    }
    ctx.engine().write_tensor_f32_cpu(key_cache, &kc)?;
    ctx.engine().write_tensor_f32_cpu(new_pool_scratch, &scratch)?;
    write_i32_vec_cpu(ctx, new_pool_ids_out, &ids)?;
    write_i32_vec_cpu(ctx, new_pool_pos4_out, &pos4)
}

/// Scatter rotated new pooled QSA keys into `pooled_keys`.
pub fn ggml_qsa_scatter_pooled(
    ctx: &StepCtx, new_pool_scratch: &Tensor, new_pool_ids: &Tensor, pooled_keys: &mut Tensor,
) -> Result<()> {
    for (t, n) in [(new_pool_scratch, "new_pool_scratch"), (new_pool_ids, "new_pool_ids"), (pooled_keys, "pooled_keys")] { require_contiguous(t, n)?; }
    if new_pool_scratch.dtype() != DType::F32 || new_pool_ids.dtype() != DType::I32 || pooled_keys.dtype() != DType::F32 || pooled_keys.ndim() != 2 {
        return Err(Error::Config("nn::ggml_qsa_scatter_pooled invalid dtypes/dims".into()));
    }
    let (max_pools, d) = (pooled_keys.dim(0)?, pooled_keys.dim(1)?);
    let m = if d > 0 && new_pool_scratch.numel().is_multiple_of(d) { new_pool_scratch.numel() / d } else { 0 };
    if max_pools == 0 || m == 0 || new_pool_ids.numel() < m { return Err(Error::Config("nn::ggml_qsa_scatter_pooled shape mismatch".into())); }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_qsa_scatter_pooled(
            cuda.resolve_va(new_pool_scratch)?, cuda.resolve_va(new_pool_ids)?, cuda.resolve_va(pooled_keys)?,
            to_i32(m, "m")?, to_i32(d, "idx_dim")?, to_i32(max_pools, "max_pools")?, cuda.compute_stream(),
        );
    }
    let (src, ids) = (ctx.engine().read_tensor_f32_cpu(new_pool_scratch)?, read_i32_vec_cpu(ctx, new_pool_ids, m)?);
    let mut dst = ctx.engine().read_tensor_f32_cpu(pooled_keys)?;
    for (t, &p) in ids.iter().enumerate() {
        if p >= 0 && (p as usize) < max_pools { dst[p as usize * d..(p as usize + 1) * d].copy_from_slice(&src[t * d..(t + 1) * d]); }
    }
    ctx.engine().write_tensor_f32_cpu(pooled_keys, &dst)
}

/// Vendored `lightning-indexer` (with exact IEEE fallback) + causal pool mask (`p >= (pos+1)/kpool` -> `-inf`).
pub fn ggml_lightning_indexer(
    ctx: &StepCtx, q: &Tensor, k_pooled: &Tensor, d_pos: &Tensor, scores_out: &mut Tensor, kpool: usize,
) -> Result<()> {
    for (t, n) in [(q, "q"), (k_pooled, "k_pooled"), (d_pos, "d_pos"), (scores_out, "scores_out")] { require_contiguous(t, n)?; }
    if q.dtype() != DType::F32 || k_pooled.dtype() != DType::F32 || d_pos.dtype() != DType::I32
        || scores_out.dtype() != DType::F32 || q.ndim() != 3 || k_pooled.ndim() != 2 || kpool == 0
    { return Err(Error::Config("nn::ggml_lightning_indexer invalid dtypes/dims".into())); }
    let ((nt, nh, d), np) = ((q.dim(0)?, q.dim(1)?, q.dim(2)?), k_pooled.dim(0)?);
    if nt == 0 || nh == 0 || d == 0 || np == 0 || k_pooled.dim(1)? != d || d_pos.numel() < nt || scores_out.numel() < nt * np {
        return Err(Error::Config("nn::ggml_lightning_indexer shape mismatch".into()));
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_lightning_indexer(
            cuda.resolve_va(q)?, cuda.resolve_va(k_pooled)?, cuda.resolve_va(d_pos)?, cuda.resolve_va(scores_out)?,
            to_i32(nt, "n_tokens")?, to_i32(nh, "n_idx_heads")?, to_i32(d, "idx_dim")?,
            to_i32(np, "n_pools")?, to_i32(kpool, "kpool")?, cuda.compute_stream(),
        );
    }
    let (qv, kv, positions) = (ctx.engine().read_tensor_f32_cpu(q)?, ctx.engine().read_tensor_f32_cpu(k_pooled)?, read_i32_vec_cpu(ctx, d_pos, nt)?);
    let inv_sd = 1.0_f32 / (d as f32).sqrt();
    let mut out = vec![f32::NEG_INFINITY; scores_out.numel()];
    for (t, &pos) in positions.iter().enumerate() {
        let vis = if pos >= 0 { (pos as usize + 1) / kpool } else { 0 };
        for p in 0..np.min(vis) {
            let kp = &kv[p * d..(p + 1) * d];
            let mut acc = 0.0_f32;
            for h in 0..nh {
                let qh = &qv[(t * nh + h) * d..(t * nh + h + 1) * d];
                let dot = qh.iter().zip(kp).fold(0.0_f32, |s, (&a, &b)| a.mul_add(b, s));
                if dot > 0.0 { acc = dot.mul_add(inv_sd, acc); }
            }
            out[t * np + p] = acc;
        }
    }
    ctx.engine().write_tensor_f32_cpu(scores_out, &out)
}

/// Build QSA attention mask (`Fp16`/`Bf16`/`F32`) from top-k pool IDs + exact upstream tail `n_tail = (pos + 1) % kpool`.
pub fn ggml_qsa_build_mask_from_topk(
    ctx: &StepCtx, top_k_ids: &Tensor, scores: &Tensor, d_pos: &Tensor,
    mask_out: &mut Tensor, n_top_pool: usize, kpool: usize,
) -> Result<()> {
    for (t, n) in [(top_k_ids, "top_k_ids"), (scores, "scores"), (d_pos, "d_pos"), (mask_out, "mask_out")] { require_contiguous(t, n)?; }
    let mask_type = ggml_norm_weight_type(mask_out.dtype(), "nn::ggml_qsa_build_mask_from_topk mask_out")?;
    if top_k_ids.dtype() != DType::I32 || scores.dtype() != DType::F32 || d_pos.dtype() != DType::I32
        || scores.ndim() != 2 || mask_out.ndim() < 2 || n_top_pool == 0 || kpool == 0
    { return Err(Error::Config("nn::ggml_qsa_build_mask_from_topk invalid dtypes/dims".into())); }
    let (m, np, kv_len) = (scores.dim(0)?, scores.dim(1)?, mask_out.dim(-1)?);
    let tk_stride = if top_k_ids.ndim() >= 2 && top_k_ids.dim(0)? == m { top_k_ids.dim(1)? }
        else if m == 1 && top_k_ids.ndim() == 1 { top_k_ids.dim(0)? }
        else { return Err(Error::Config("top_k_ids shape mismatch".into())); };
    if m == 0 || np == 0 || kv_len == 0 || tk_stride == 0 || d_pos.numel() < m || mask_out.numel() < m * kv_len {
        return Err(Error::Config("nn::ggml_qsa_build_mask_from_topk buffer mismatch".into()));
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        return cuda.ops().ggml_qsa_build_mask_from_topk(
            cuda.resolve_va(top_k_ids)?, cuda.resolve_va(scores)?, cuda.resolve_va(d_pos)?, cuda.resolve_va(mask_out)?,
            mask_type.as_raw(), to_i32(m, "m")?, to_i32(np, "n_pools")?, to_i32(n_top_pool, "n_top_pool")?,
            to_i32(tk_stride, "top_k_stride")?, to_i32(kpool, "kpool")?, to_i32(kv_len, "kv_len")?, cuda.compute_stream(),
        );
    }
    let _ = mask_type;
    let (ids, sc, positions) = (read_i32_vec_cpu(ctx, top_k_ids, m * tk_stride)?, ctx.engine().read_tensor_f32_cpu(scores)?, read_i32_vec_cpu(ctx, d_pos, m)?);
    let n_take = n_top_pool.min(np).min(tk_stride);
    let mut out = vec![f32::NEG_INFINITY; mask_out.numel()];
    for (t, &pos) in positions.iter().enumerate() {
        if pos < 0 { continue; }
        let row = &mut out[t * kv_len..(t + 1) * kv_len];
        for r in 0..n_take {
            let p = ids[t * tk_stride + r];
            if p >= 0 && (p as usize) < np && sc[t * np + p as usize] > f32::NEG_INFINITY {
                for j in 0..kpool { if let Some(slot) = row.get_mut(p as usize * kpool + j) { *slot = 0.0; } }
            }
        }
        for k in 0..((pos as usize + 1) % kpool) {
            if let Some(slot) = row.get_mut(pos as usize - k) { *slot = 0.0; }
        }
    }
    ctx.engine().write_tensor_f32_cpu(mask_out, &out)
}

fn encode_kv_row_cpu(kv_type: GgmlType, src: &[f32], dst: &mut [u8]) {
    match kv_type {
        GgmlType::F16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16_bits_cpu(v).to_le_bytes());
            }
        }
        GgmlType::Bf16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16_bits_cpu(v).to_le_bytes());
            }
        }
        GgmlType::F8E4m3 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i] = f32_to_fp8_e4m3fn_cpu(v);
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = src.len() / 32;
            for b in 0..n_blocks {
                let block = &src[b * 32..(b + 1) * 32];
                let amax = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0_f32;
                let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0_f32 };
                let out = &mut dst[b * 34..(b + 1) * 34];
                out[0..2].copy_from_slice(&f32_to_f16_bits_cpu(d).to_le_bytes());
                for (i, &v) in block.iter().enumerate() {
                    let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                    out[2 + i] = q as u8;
                }
            }
        }
        GgmlType::Q4_0 => {
            let n_blocks = src.len() / 32;
            for b in 0..n_blocks {
                let block = &src[b * 32..(b + 1) * 32];
                let mut max_abs = 0.0_f32;
                let mut signed_max = 0.0_f32;
                for &v in block {
                    if v.abs() > max_abs {
                        max_abs = v.abs();
                        signed_max = v;
                    }
                }
                let d = signed_max / -8.0_f32;
                let inv_d = if d != 0.0 { 1.0_f32 / d } else { 0.0_f32 };
                let out = &mut dst[b * 18..(b + 1) * 18];
                out[0..2].copy_from_slice(&f32_to_f16_bits_cpu(d).to_le_bytes());
                for j in 0..16 {
                    let q0 = ((block[j] * inv_d + 8.5_f32).floor() as i32).clamp(0, 15) as u8;
                    let q1 = ((block[j + 16] * inv_d + 8.5_f32).floor() as i32).clamp(0, 15) as u8;
                    out[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn f32_to_bf16_bits_cpu(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return 0x7FC0;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn f32_to_f16_bits_cpu(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let half_m = (m + 0x0000_1000) >> 13;
        return sign | (half_m as u16);
    }
    let rounded_mant = mant + 0x0000_1000;
    if rounded_mant >= 0x0080_0000 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

/// E4M3FN with nearest-even rounding and finite saturation, matching the CUDA KV encoder.
#[inline]
pub fn f32_to_fp8_e4m3fn_cpu(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign = ((v.to_bits() >> 24) as u8) & 0x80;
    let mag = v.abs();
    if mag >= 448.0 {
        return sign | 0x7e;
    }
    if mag < 1.0 / 64.0 {
        // The rounding carry into the smallest normal is valid here, too.
        return sign | (mag * 512.0).round_ties_even() as u8;
    }
    // Drop 20 fraction bits, carrying directly into the exponent before rebiasing.
    let bits = mag.to_bits();
    let rounded = bits + 0x0007_ffff + ((bits >> 20) & 1);
    sign | ((rounded >> 20) - ((127 - 7) << 3)) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_type_discriminants_and_block_sizes_match_llama_b13235() {
        assert_eq!(GgmlType::F32.as_raw(), 0);
        assert_eq!(GgmlType::F16.as_raw(), 1);
        assert_eq!(GgmlType::Q4_0.as_raw(), 2);
        assert_eq!(GgmlType::Q4_1.as_raw(), 3);
        assert_eq!(GgmlType::Q5_0.as_raw(), 6);
        assert_eq!(GgmlType::Q5_1.as_raw(), 7);
        assert_eq!(GgmlType::Q8_0.as_raw(), 8);
        assert_eq!(GgmlType::Q8_1.as_raw(), 9);
        assert_eq!(GgmlType::Q4K.as_raw(), 12);
        assert_eq!(GgmlType::Q5K.as_raw(), 13);
        assert_eq!(GgmlType::Q6K.as_raw(), 14);
        assert_eq!(GgmlType::I32.as_raw(), 26);
        assert_eq!(GgmlType::Bf16.as_raw(), 30);
        assert_eq!(GgmlType::F8E4m3.as_raw(), 43);

        assert_eq!(GgmlType::Q4K.row_bytes(4096).unwrap(), 16 * 144);
        assert_eq!(GgmlType::Q5K.row_bytes(4096).unwrap(), 16 * 176);
        assert_eq!(GgmlType::Q6K.row_bytes(4096).unwrap(), 16 * 210);
        assert_eq!(GgmlType::Q8_0.row_bytes(4096).unwrap(), 128 * 34);
        assert!(GgmlType::Q4K.row_bytes(300).is_err());
        assert!(GgmlType::Q4K.row_bytes(0).is_err());

        assert_eq!(GgmlType::padded_k(1), 512);
        assert_eq!(GgmlType::padded_k(512), 512);
        assert_eq!(GgmlType::padded_k(513), 1024);
        assert_eq!(GgmlType::q8_1_row_bytes(512), 16 * 36);
        assert_eq!(GgmlType::weight_tail_bytes(), 512);

        for raw in [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 26, 30, 43] {
            let t = GgmlType::from_raw(raw).expect("known ggml_type");
            assert_eq!(t.as_raw(), raw);
        }
        assert!(GgmlType::from_raw(4).is_none());
        assert!(GgmlType::from_raw(44).is_none());
    }

    #[test]
    fn fattn_vec_config_validation_rejects_illegal_shapes_and_d64_softcap() {
        let mut cfg = GgmlFattnVecConfig {
            head_dim: 128,
            kv_type: GgmlType::F16,
            n_q: 1,
            n_head_q: 32,
            n_head_kv: 8,
            n_seqs: 1,
            kv_capacity: 4096,
            scale: 1.0 / 128.0_f32.sqrt(),
            max_bias: 0.0,
            logit_softcap: 0.0,
            parallel_blocks: 0,
        };
        assert!(validate_fattn_vec_config(&cfg).is_ok());

        // D=64 with logit_softcap must be rejected (matches NO_DEVICE_CODE guard).
        cfg.head_dim = 64;
        cfg.logit_softcap = 50.0;
        assert!(validate_fattn_vec_config(&cfg).is_err());
        cfg.logit_softcap = 0.0;
        assert!(validate_fattn_vec_config(&cfg).is_ok());

        // kv_capacity must be a multiple of 128.
        cfg.kv_capacity = 100;
        assert!(validate_fattn_vec_config(&cfg).is_err());

        // Unsupported head_dim.
        cfg.kv_capacity = 256;
        cfg.head_dim = 96;
        assert!(validate_fattn_vec_config(&cfg).is_err());

        // Unsupported kv_type (Q4K is not a fattn-vec KV format).
        cfg.head_dim = 128;
        cfg.kv_type = GgmlType::Q4K;
        assert!(validate_fattn_vec_config(&cfg).is_err());
    }

    #[test]
    fn ggml_moe_mmq_plan_dims_matches_upstream_mmid_and_mmq_layout() {
        let up = ggml_moe_mmq_plan_dims(256, 1024, 8, 1, 32).unwrap();
        assert_eq!((up.ne_get_rows, up.ids_src1_len, up.ids_dst_len, up.ntj, up.ncols_opt, up.dedup_bcast),
            (8192, 8192, 8223, 512, 32, true));
        assert_eq!(up.tile_spec_bytes, 512 * GGML_MMID_TILE_SPEC_BYTES);
        let down = ggml_moe_mmq_plan_dims(256, 1024, 8, 8, 32).unwrap();
        assert_eq!((down.ne_get_rows, down.ntj, down.dedup_bcast), (8192, 512, false));
        let top1 = ggml_moe_mmq_plan_dims(16, 17, 1, 1, 8).unwrap();
        assert_eq!((top1.ne_get_rows, top1.ids_dst_len, top1.ntj, top1.ncols_opt, top1.dedup_bcast),
            (17, 24, 19, 2, false));
        for (e, t, k, cy, tw) in [
            (0, 8, 1, 1, 8), (8, 0, 2, 1, 8), (8, 8, 9, 1, 8), (8, 8, 4, 5, 8),
            (8, 8, 4, 1, 12), (8, 8, 4, 1, 136), (8, 1 << 22, 2, 1, 8), (2048, 8, 1 << 10, 1, 8),
        ] {
            assert!(ggml_moe_mmq_plan_dims(e, t, k, cy, tw).is_err());
        }
    }

    #[test]
    fn ggml_moe_mmq_validates_inputs_and_fusion_before_cuda_dispatch() {
        let engine = crate::v1::engine::Engine::cpu(crate::SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let (e, n, k, t, top_k) = (8, 128, 256, 4, 2);
        let w_bytes = e * n * GgmlType::Q4K.row_bytes(k).unwrap();
        let w = ctx.alloc([w_bytes + GGML_MATRIX_ROW_PADDING], DType::U8).unwrap();
        let g = ctx.alloc([w_bytes + GGML_MATRIX_ROW_PADDING], DType::U8).unwrap();
        let x_bcast = ctx.alloc([t, k], DType::F32).unwrap();
        let x_slot = ctx.alloc([t, top_k, k], DType::Bf16).unwrap();
        let ids_topk = ctx.alloc([t, top_k], DType::I32).unwrap();
        let ids_full = ctx.alloc([t, e], DType::I32).unwrap();

        // Broadcast + fused SwiGLU with direct `ggml_topk_moe` `[t, e]` ids reaches CUDA check.
        let err = ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_bcast, &ids_full, e, n, k, t, top_k, 1, Some((&g, GgmlGluOp::Swiglu, 0.0))).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref m) if m.contains("CUDA backend")));
        // Per-slot BF16 down_proj reaches CUDA check cleanly.
        let err = ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_slot, &ids_topk, e, n, k, t, top_k, top_k, None).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref m) if m.contains("CUDA backend")));
        // Reject Fp16 activations, unsupported fusion quant/alignment, short weights/gate, bad ids/x.
        let x_fp16 = ctx.alloc([t, k], DType::Fp16).unwrap();
        assert!(matches!(ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_fp16, &ids_topk, e, n, k, t, top_k, 1, None), Err(Error::Unsupported(_))));
        let w_q4_0 = ctx.alloc([e * n * GgmlType::Q4_0.row_bytes(k).unwrap()], DType::U8).unwrap();
        assert!(matches!(ggml_moe_mmq(&ctx, &w_q4_0, GgmlType::Q4_0, &x_bcast, &ids_topk, e, n, k, t, top_k, 1, Some((&w_q4_0, GgmlGluOp::Swiglu, 0.0))), Err(Error::Unsupported(_))));
        assert!(matches!(ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_bcast, &ids_topk, e, 96, k, t, top_k, 1, Some((&g, GgmlGluOp::Swiglu, 0.0))), Err(Error::Unsupported(_))));
        let short_w = ctx.alloc([w_bytes - 1], DType::U8).unwrap();
        assert!(ggml_moe_mmq(&ctx, &short_w, GgmlType::Q4K, &x_bcast, &ids_topk, e, n, k, t, top_k, 1, None).is_err());
        assert!(ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_bcast, &ids_topk, e, n, k, t, top_k, 1, Some((&short_w, GgmlGluOp::Swiglu, 0.0))).is_err());
        let bad_ids = ctx.alloc([t, 1], DType::I32).unwrap();
        assert!(ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_bcast, &bad_ids, e, n, k, t, top_k, 1, None).is_err());
        assert!(ggml_moe_mmq(&ctx, &w, GgmlType::Q4K, &x_bcast, &ids_topk, e, n, k, t, top_k, top_k, None).is_err());
    }

    #[test]
    fn qwen4_hc_grouped_rms_norm_q8_1_pre_and_post_parity() {
        let ctx = StepCtx::with_engine(crate::v1::engine::Engine::cpu(crate::SmArch::Sm89), 4 << 20).unwrap();
        let (nt, hc, d) = (2, 3, 4);
        let x_d: Vec<f32> = (0..nt * hc * d).map(|i| (i as f32 - 11.0) * 0.25).collect();
        let w_d: Vec<f32> = (0..hc * d).map(|i| 0.1 * i as f32).collect();
        let (x, w) = (ctx.alloc([nt, hc, d], DType::F32).unwrap(), ctx.alloc([hc, d], DType::F32).unwrap());
        ctx.engine().write_tensor_f32_cpu(&x, &x_d).unwrap();
        ctx.engine().write_tensor_f32_cpu(&w, &w_d).unwrap();
        let (mut q8, mut norm) = (ctx.alloc([nt * GgmlType::q8_1_row_bytes(hc * d)], DType::U8).unwrap(), ctx.alloc([nt, hc, d], DType::F32).unwrap());
        ggml_grouped_rms_norm_q8_1_into(&ctx, &x, Some(&w), 1e-6, true, Some(&mut q8), Some(&mut norm)).unwrap();
        let gn = ctx.engine().read_tensor_f32_cpu(&norm).unwrap();
        for t in 0..nt {
            for s in 0..hc {
                let b = (t * hc + s) * d;
                let rms = (x_d[b..b + d].iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
                for c in 0..d { assert!((gn[b + c] - x_d[b + c] / rms * (w_d[s * d + c] + 1.0)).abs() < 1e-5); }
            }
        }
        let q8_raw = ctx.engine().download_tensor_bytes(&q8).unwrap();
        assert!(q8_raw[GGML_BLOCK_Q8_1_BYTES..GgmlType::q8_1_row_bytes(hc * d)].iter().all(|&b| b == 0));

        let g_d: Vec<f32> = (0..nt * hc * d).map(|i| (i as f32 - 8.0) * 0.3).collect();
        let gate = ctx.alloc([nt, hc, d], DType::F32).unwrap();
        ctx.engine().write_tensor_f32_cpu(&gate, &g_d).unwrap();
        let mixed = ggml_hc_pre_gated(&ctx, &norm, &gate, 1.0 / hc as f32).unwrap();
        let gm = ctx.engine().read_tensor_f32_cpu(&mixed).unwrap();
        for t in 0..nt {
            for c in 0..d {
                let want = (0..hc).map(|s| { let i = (t * hc + s) * d + c; gn[i] / (1.0 + (-g_d[i]).exp()) }).sum::<f32>() / hc as f32;
                assert!((gm[t * d + c] - want).abs() < 1e-5);
            }
        }
        let inj_d = [0.0_f32, 0.5, -0.5, 1.0, -1.0, 0.25];
        let inj = ctx.alloc([nt, hc], DType::F32).unwrap();
        ctx.engine().write_tensor_f32_cpu(&inj, &inj_d).unwrap();
        let (mut oop, mut inp) = (ctx.alloc([nt, hc, d], DType::F32).unwrap(), ctx.alloc([nt, hc, d], DType::F32).unwrap());
        ctx.engine().write_tensor_f32_cpu(&inp, &x_d).unwrap();
        ggml_hc_post_add_into(&ctx, &mixed, Some(&x), &inj, 2.0, &mut oop).unwrap();
        ggml_hc_post_add_into(&ctx, &mixed, None, &inj, 2.0, &mut inp).unwrap();
        let vo = ctx.engine().read_tensor_f32_cpu(&oop).unwrap();
        assert_eq!(vo, ctx.engine().read_tensor_f32_cpu(&inp).unwrap());
        for t in 0..nt { for s in 0..hc {
            let p = 2.0 / (1.0 + (-inj_d[t * hc + s]).exp());
            for c in 0..d { let i = (t * hc + s) * d + c; assert!((vo[i] - (x_d[i] + gm[t * d + c] * p)).abs() < 1e-5); }
        }}
    }

    #[test]
    fn qwen4_qsa_pool_norm_scatter_lightning_indexer_and_mask_tail_parity() {
        let ctx = StepCtx::with_engine(crate::v1::engine::Engine::cpu(crate::SmArch::Sm89), 4 << 20).unwrap();
        let (m, d, kpool, kv_cap, np) = (8, 4, 4, 16, 4);
        let (k_raw, mut d_pos, kw) = (ctx.alloc([m, d], DType::F32).unwrap(), ctx.alloc([m], DType::I32).unwrap(), ctx.alloc([d], DType::F32).unwrap());
        ctx.engine().write_tensor_f32_cpu(&k_raw, &(0..m * d).map(|i| (i as f32 + 1.0) * 0.25).collect::<Vec<_>>()).unwrap();
        write_i32_vec_cpu(&ctx, &mut d_pos, &(0..m as i32).collect::<Vec<_>>()).unwrap();
        ctx.engine().write_tensor_f32_cpu(&kw, &[1.0, 2.0, 1.5, 0.5]).unwrap();
        let (mut kc, mut scratch, mut ids, mut pos4) = (ctx.alloc([kv_cap, d], DType::F32).unwrap(), ctx.alloc([m, d], DType::F32).unwrap(), ctx.alloc([m], DType::I32).unwrap(), ctx.alloc([4, m], DType::I32).unwrap());
        ggml_qsa_scatter_and_pool_norm(&ctx, &k_raw, &d_pos, Some(&kw), 1e-6, false, &mut kc, &mut scratch, &mut ids, &mut pos4, kpool).unwrap();
        assert_eq!(read_i32_vec_cpu(&ctx, &ids, m).unwrap(), vec![-1, -1, -1, 0, -1, -1, -1, 1]);
        let gp4 = read_i32_vec_cpu(&ctx, &pos4, 4 * m).unwrap();
        for a in 0..4 { assert_eq!((gp4[a * m + 3], gp4[a * m + 7]), (0, 4)); }
        let mut pooled = ctx.alloc([np, d], DType::F32).unwrap();
        ggml_qsa_scatter_pooled(&ctx, &scratch, &ids, &mut pooled).unwrap();

        let (q, mut qp, mut scores) = (ctx.alloc([3, 2, d], DType::F32).unwrap(), ctx.alloc([3], DType::I32).unwrap(), ctx.alloc([3, np], DType::F32).unwrap());
        ctx.engine().write_tensor_f32_cpu(&q, &vec![1.0_f32; 3 * 2 * d]).unwrap();
        write_i32_vec_cpu(&ctx, &mut qp, &[2, 3, 7]).unwrap();
        ggml_lightning_indexer(&ctx, &q, &pooled, &qp, &mut scores, kpool).unwrap();
        let sc = ctx.engine().read_tensor_f32_cpu(&scores).unwrap();
        assert!(sc[0..np].iter().all(|v| v.is_infinite() && v.is_sign_negative()));
        assert!(sc[np].is_finite() && sc[np + 1].is_infinite());
        assert!(sc[2 * np].is_finite() && sc[2 * np + 1].is_finite() && sc[2 * np + 2].is_infinite());

        let (m_sc, mut tk_full, mut tk_narrow, mut mp) = (ctx.alloc([2, np], DType::F32).unwrap(), ctx.alloc([2, np], DType::I32).unwrap(), ctx.alloc([2, 1], DType::I32).unwrap(), ctx.alloc([2], DType::I32).unwrap());
        ctx.engine().write_tensor_f32_cpu(&m_sc, &[5.0, 1.0, f32::NEG_INFINITY, f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]).unwrap();
        write_i32_vec_cpu(&ctx, &mut tk_full, &[0, 1, 2, 3, 0, 1, 2, 3]).unwrap();
        write_i32_vec_cpu(&ctx, &mut tk_narrow, &[0, 0]).unwrap();
        write_i32_vec_cpu(&ctx, &mut mp, &[7, 5]).unwrap(); // pos=7 -> (7+1)%4==0 => n_tail==0; pos=5 -> n_tail==2
        for (tk, dt) in [(&tk_full, DType::Fp16), (&tk_full, DType::Bf16), (&tk_narrow, DType::F32)] {
            let mut mask = ctx.alloc([2, 12], dt).unwrap();
            ggml_qsa_build_mask_from_topk(&ctx, tk, &m_sc, &mp, &mut mask, 1, kpool).unwrap();
            let mv = ctx.engine().read_tensor_f32_cpu(&mask).unwrap();
            for (k, &v) in mv[..12].iter().enumerate() { assert_eq!(v == 0.0, k < 4, "dt={dt} tok0 k={k}"); }
            for (k, &v) in mv[12..24].iter().enumerate() { assert_eq!(v == 0.0, k < 6, "dt={dt} tok1 k={k}"); }
        }
    }
}
