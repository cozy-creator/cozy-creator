//! Scaled Dot-Product Attention ([`Attention`], [`AttnSpec`], [`KvCacheOp`], [`UlyssesMode`])
//! with GQA, cross-attention, strided QKV views, KV-cache, head gating, `AttentionPolicy`
//! dispatch, and transparent 1×–8× multi-GPU Ulysses Sequence Parallelism (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::v1::chunking::{ChunkBudget, StripePlan, plan_head_stripes_cross};
use crate::v1::ctx::StepCtx;
use crate::v1::dist::UlyssesScratch;
use crate::v1::nn::ops::{cat, contiguous};
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::tiled_single_head_sdpa_bf16_scaled;
use crate::v1::tensor::{DType, Layout, Tensor};
use crate::{Error, Result};

#[cfg(any(feature = "cuda", test))]
use std::sync::Once;

#[cfg(feature = "cuda")]
use crate::kernels::SmArch;
use crate::ops::{SdpaBackend, select_sdpa_backend};
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalBufSlice, MetalDType, SdpaParams, to_u32};
use crate::v1::adapter::AttentionBackend;

/// Resolved Sol block-sparse launch parameters for `(mode, prefix_clamped)`.
///
/// When `mode == MODE_SOL_INT8` and the loaded sidecar exports `#5260`'s `ck_sol_int8_attn`
/// (`has_ck_sol_int8_attn == true`), protected prefix query rows `[0..prefix_clamped)` are
/// computed densely inside the single `ck_block_sparse_attention_int8_mma` pass
/// (`q_start_row = 0`, `sink_q_tokens = prefix_clamped`, `sink_k_tokens = prefix_clamped`),
/// eliminating the separate 188-TFLOP BF16 cuDNN SDPA prefix launch.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SolPrefixLaunchPlan {
    q_start_row: i32,
    sink_q_tokens: i32,
    sink_k_tokens: i32,
    needs_exact_prefix_pass: bool,
}

#[cfg(any(feature = "cuda", test))]
#[inline]
const fn plan_sol_prefix_launch(
    mode: i32,
    prefix_clamped: usize,
    has_ck_sol_int8_attn: bool,
) -> SolPrefixLaunchPlan {
    let p = prefix_clamped as i32;
    if prefix_clamped == 0 {
        return SolPrefixLaunchPlan {
            q_start_row: 0,
            sink_q_tokens: 0,
            sink_k_tokens: 0,
            needs_exact_prefix_pass: false,
        };
    }
    if mode == crate::kernels::abi::StrassenAttnDesc::MODE_SOL_INT8 && has_ck_sol_int8_attn {
        SolPrefixLaunchPlan {
            q_start_row: 0,
            sink_q_tokens: p,
            sink_k_tokens: p,
            needs_exact_prefix_pass: false,
        }
    } else {
        SolPrefixLaunchPlan {
            q_start_row: p,
            sink_q_tokens: 0,
            sink_k_tokens: p,
            needs_exact_prefix_pass: true,
        }
    }
}

/// Canonical CUDA SDPA kernel selected by [`select_cuda_sdpa_kernel`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SdpaKernelChoice {
    CudnnSdpa,
    CudnnSdpaCausal,
    CudnnSdpaGqa,
    CudnnSdpaExBias,
    FlashAttentionD128,
    FlashAttentionD128Causal,
    FlashAttentionFp16Acc,
    FlashAttentionBf16,
    FlashAttentionF16,
    FlashAttentionD512,
    TiledSingleHeadD512,
    Int8Mma,
    CkSageInt8Gqa,
    Int8Fp8Wgmma,
    Fp8Tcgen05,
    SolInt8,
    SolWgmma,
    SolFp8,
}

#[cfg(feature = "cuda")]
impl SdpaKernelChoice {
    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CudnnSdpa => "cudnn_sdpa",
            Self::CudnnSdpaCausal => "cudnn_sdpa_causal",
            Self::CudnnSdpaGqa => "cudnn_sdpa_gqa",
            Self::CudnnSdpaExBias => "cudnn_sdpa_ex_bias",
            Self::FlashAttentionD128 => "flash_attention_d128",
            Self::FlashAttentionD128Causal => "flash_attention_d128_causal",
            Self::FlashAttentionFp16Acc => "flash_attention_fp16acc",
            Self::FlashAttentionBf16 => "flash_attention_bf16",
            Self::FlashAttentionF16 => "flash_attention_f16",
            Self::FlashAttentionD512 => "flash_attention_d512",
            Self::TiledSingleHeadD512 => "tiled_single_head_d512",
            Self::Int8Mma => "int8_mma",
            Self::CkSageInt8Gqa => "ck_sage_int8_gqa",
            Self::Int8Fp8Wgmma => "int8_fp8_wgmma",
            Self::Fp8Tcgen05 => "fp8_tcgen05",
            Self::SolInt8 => "sol_int8",
            Self::SolWgmma => "sol_wgmma",
            Self::SolFp8 => "sol_fp8",
        }
    }

    #[inline]
    pub(crate) const fn uses_sidecar_attn_workspace(self) -> bool {
        matches!(self, Self::Int8Mma | Self::Int8Fp8Wgmma | Self::Fp8Tcgen05 | Self::SolInt8 | Self::SolWgmma | Self::SolFp8)
    }
}

/// Complete shape/policy descriptor consumed by [`select_cuda_sdpa_kernel`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SdpaKernelDesc {
    pub(crate) b: i32,
    pub(crate) sq: i32,
    pub(crate) sk: i32,
    pub(crate) hq: i32,
    pub(crate) hkv: i32,
    pub(crate) d: i32,
    pub(crate) causal: bool,
    pub(crate) has_bias: bool,
    pub(crate) dtype: DType,
    pub(crate) backend: AttentionBackend,
    pub(crate) arch: SmArch,
    pub(crate) aligned_16b: bool,
    #[allow(dead_code)]
    pub(crate) strides: [i64; 8],
    #[allow(dead_code)]
    pub(crate) bias_dims: Option<[i32; 4]>,
    #[allow(dead_code)]
    pub(crate) bias_dtype: Option<DType>,
}

#[cfg(feature = "cuda")]
#[inline]
pub(crate) fn sdpa_packed_strides(sq: i32, sk: i32, hq: i32, hkv: i32, d: i32) -> [i64; 8] {
    let (dq, dkv) = (i64::from(hq) * i64::from(d), i64::from(hkv) * i64::from(d));
    [i64::from(sq) * dq, dq, i64::from(sk) * dkv, dkv, i64::from(sk) * dkv, dkv, i64::from(sq) * dq, dq]
}

/// Loaded CUDA sidecar + cuDNN capability flags consumed by [`select_cuda_sdpa_kernel`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CudaSdpaCaps {
    pub(crate) cudnn_sdpa: bool,
    pub(crate) cudnn_sdpa_causal: bool,
    pub(crate) flash_d128_causal: bool,
    pub(crate) flash_fp16acc: bool,
    pub(crate) row_softmax_bf16: bool,
    pub(crate) row_softmax_f16: bool,
    pub(crate) conv_vae_sdpa: bool,
    pub(crate) attn_fwd: bool,
    pub(crate) int8_attn: bool,
    pub(crate) sol_attn: bool,
    pub(crate) ck_sage_int8: bool,
}

#[cfg(feature = "cuda")]
impl CudaSdpaCaps {
    pub(crate) fn from_ops(ops: &crate::cuda_ffi::StrassenKernelOps, has_conv_vae: bool) -> Self {
        Self {
            cudnn_sdpa: ops.cudnn_sdpa_available(),
            cudnn_sdpa_causal: ops.cudnn_sdpa_causal_available(),
            flash_d128_causal: ops.has_flash_sdpa_d128_causal(),
            flash_fp16acc: ops.has_flash_sdpa_bf16_fp16acc(),
            row_softmax_bf16: ops.has_row_softmax_bf16(),
            row_softmax_f16: ops.has_row_softmax_f16(),
            conv_vae_sdpa: has_conv_vae,
            attn_fwd: ops.has_attn_fwd(),
            int8_attn: ops.has_int8_attn(),
            sol_attn: ops.has_sol_attn(),
            ck_sage_int8: ops.has_ck_sage_int8_attn(),
        }
    }
}

/// Deterministic native CUDA fallback when a cuDNN kernel declines (`CUDA_ERROR_NOT_SUPPORTED`).
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedCudaSdpaFallback {
    pub(crate) kernel: SdpaKernelChoice,
    #[allow(dead_code)]
    pub(crate) workspace_bytes: u64,
}

/// Direct CUDA SDPA kernel selection result for eager execution.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedCudaSdpaKernel {
    pub(crate) kernel: SdpaKernelChoice,
    #[allow(dead_code)]
    pub(crate) workspace_bytes: Option<u64>,
    pub(crate) fallback: Option<SelectedCudaSdpaFallback>,
}

/// Direct table-shaped CUDA SDPA kernel selector for eager execution.
#[cfg(feature = "cuda")]
pub(crate) fn select_cuda_sdpa_kernel(
    desc: &SdpaKernelDesc,
    caps: &CudaSdpaCaps,
) -> std::result::Result<SelectedCudaSdpaKernel, String> {
    if desc.b <= 0 || desc.sq <= 0 || desc.sk <= 0 || desc.hq <= 0 || desc.hkv <= 0 || desc.d <= 0 || desc.hq % desc.hkv != 0 {
        return Err("invalid SDPA dims".into());
    }
    if desc.causal && desc.sq > desc.sk {
        return Err(format!(
            "CUDA bottom-right causal SDPA requires seq_q <= seq_k (got seq_q={}, seq_k={})",
            desc.sq, desc.sk
        ));
    }
    if !matches!(desc.dtype, DType::Bf16 | DType::Fp16) {
        return Err(format!("CUDA SDPA requires bf16 or fp16, got `{}`", desc.dtype));
    }
    let elem = desc.dtype.byte_size() as u64;
    let gqa_expand_ws = if desc.hq != desc.hkv {
        (desc.b as u64)
            .checked_mul(desc.sk as u64)
            .and_then(|v| v.checked_mul(desc.hq as u64))
            .and_then(|v| v.checked_mul(desc.d as u64))
            .and_then(|v| v.checked_mul(elem))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "CUDA GQA SDPA K/V expansion workspace overflow".to_owned())?
    } else {
        0
    };

    let native_fallback = if desc.has_bias || desc.d > 512 {
        None
    } else if desc.causal {
        if desc.dtype == DType::Bf16 && desc.d == 128 && desc.aligned_16b && caps.flash_d128_causal {
            Some(SelectedCudaSdpaFallback {
                kernel: SdpaKernelChoice::FlashAttentionD128Causal,
                workspace_bytes: gqa_expand_ws,
            })
        } else {
            None
        }
    } else if desc.d > 256 {
        let has_row_sm = if desc.dtype == DType::Bf16 { caps.row_softmax_bf16 } else { caps.row_softmax_f16 };
        if should_use_tiled_single_head_sdpa(
            desc.hq as usize, desc.hkv as usize, desc.d as usize, false, has_row_sm,
        ) {
            let ws = (desc.sq as u64)
                .min(2048)
                .checked_mul(desc.sk as u64)
                .and_then(|v| v.checked_mul(elem))
                .ok_or_else(|| "CUDA tiled single-head SDPA workspace overflow".to_owned())?;
            Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::TiledSingleHeadD512, workspace_bytes: ws })
        } else if caps.conv_vae_sdpa {
            Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionD512, workspace_bytes: gqa_expand_ws })
        } else {
            None
        }
    } else if desc.dtype == DType::Fp16 {
        Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionF16, workspace_bytes: gqa_expand_ws })
    } else if desc.d == 128 && desc.aligned_16b {
        Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionD128, workspace_bytes: gqa_expand_ws })
    } else {
        Some(SelectedCudaSdpaFallback { kernel: SdpaKernelChoice::FlashAttentionBf16, workspace_bytes: gqa_expand_ws })
    };

    if desc.has_bias {
        if !caps.cudnn_sdpa {
            return Err("CUDA SDPA with row_bias requires cuDNN 9 Composite Flash SDPA (cuDNN not loaded)".into());
        }
        if !desc.aligned_16b {
            return Err("CUDA SDPA with row_bias requires 16-byte alignment and strides multiple of 8".into());
        }
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CudnnSdpaExBias,
            workspace_bytes: None,
            fallback: None,
        });
    }

    if desc.d > 256 {
        if desc.causal {
            return Err(format!("CUDA causal SDPA requires head_dim <= 256, got {}", desc.d));
        }
        let fb = native_fallback.ok_or_else(|| {
            format!("CUDA SDPA head_dim={} (>256) requires d <= 512 and native tiled/conv_vae SDPA", desc.d)
        })?;
        return Ok(SelectedCudaSdpaKernel {
            kernel: fb.kernel,
            workspace_bytes: Some(fb.workspace_bytes),
            fallback: None,
        });
    }

    let (cudnn_ok, cudnn_causal_ok) = (caps.cudnn_sdpa && desc.aligned_16b, caps.cudnn_sdpa_causal && desc.aligned_16b);

    if desc.dtype == DType::Fp16 {
        if desc.hq != desc.hkv && (!desc.causal || desc.sq <= desc.sk) && cudnn_ok
            && desc.backend != AttentionBackend::FlashAttention
        {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaGqa,
                workspace_bytes: None,
                fallback: native_fallback,
            });
        }
        if desc.causal {
            if !cudnn_causal_ok {
                return Err(if !caps.cudnn_sdpa_causal {
                    "CUDA FP16 causal SDPA requires cuDNN 9 (cuDNN not loaded)".into()
                } else {
                    "CUDA FP16 causal SDPA requires 16-byte alignment and strides multiple of 8".into()
                });
            }
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaCausal,
                workspace_bytes: None,
                fallback: None,
            });
        }
        if cudnn_ok && desc.backend != AttentionBackend::FlashAttention {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpa,
                workspace_bytes: None,
                fallback: native_fallback,
            });
        }
        let fb = native_fallback.ok_or_else(|| "CUDA FP16 SDPA has no native kernel".to_owned())?;
        return Ok(SelectedCudaSdpaKernel {
            kernel: fb.kernel,
            workspace_bytes: Some(fb.workspace_bytes),
            fallback: None,
        });
    }

    let (hq_u, hkv_u, d_u, sq_u, sk_u) = (desc.hq as usize, desc.hkv as usize, desc.d as usize, desc.sq as usize, desc.sk as usize);
    if should_try_native_cudnn_gqa(
        hq_u, hkv_u, d_u, sq_u, sk_u, desc.causal, desc.backend, cudnn_ok,
    ) {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CudnnSdpaGqa,
            workspace_bytes: None,
            fallback: native_fallback,
        });
    }

    if desc.causal {
        if use_cudnn_for_dense_sdpa(
            desc.backend, desc.arch, d_u, cudnn_causal_ok,
        ) {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaCausal,
                workspace_bytes: None,
                fallback: native_fallback,
            });
        }
        if let Some(fb) = native_fallback {
            return Ok(SelectedCudaSdpaKernel {
                kernel: fb.kernel,
                workspace_bytes: Some(fb.workspace_bytes),
                fallback: None,
            });
        }
        if desc.backend != AttentionBackend::FlashAttention && cudnn_causal_ok {
            return Ok(SelectedCudaSdpaKernel {
                kernel: SdpaKernelChoice::CudnnSdpaCausal,
                workspace_bytes: None,
                fallback: None,
            });
        }
        let cause = if !desc.aligned_16b { "16-byte alignment / stride multiple of 8" } else if !caps.cudnn_sdpa_causal { "cuDNN not loaded" } else { "cuDNN causal or d=128 flash" };
        return Err(format!("CUDA causal BF16 SDPA (d={}) unsupported ({cause})", desc.d));
    }

    if desc.hq > desc.hkv
        && desc.backend == AttentionBackend::Int8Mma
        && caps.ck_sage_int8
        && desc.arch.spec().has_int8_tc
        && matches!(desc.d, 64 | 128 | 256)
    {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CkSageInt8Gqa,
            workspace_bytes: Some(0),
            fallback: None,
        });
    }

    let cat_b = match desc.backend {
        AttentionBackend::Int8Mma
            if desc.arch.spec().has_int8_tc
                && ((desc.d == 128 && (caps.attn_fwd || caps.int8_attn))
                    || (matches!(desc.d, 64 | 256) && caps.ck_sage_int8 && caps.attn_fwd)) =>
        {
            Some(SdpaKernelChoice::Int8Mma)
        }
        AttentionBackend::Int8Fp8Wgmma
            if desc.arch.spec().has_wgmma && desc.d == 128 && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::Int8Fp8Wgmma)
        }
        AttentionBackend::Fp8Tcgen05
            if desc.arch.spec().has_tcgen05 && desc.d == 128 && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::Fp8Tcgen05)
        }
        AttentionBackend::BlockSparseInt8Mma
            if desc.arch.spec().has_int8_tc
                && desc.b == 1
                && desc.sq == desc.sk
                && desc.d == 128
                && (caps.attn_fwd || caps.sol_attn) =>
        {
            Some(SdpaKernelChoice::SolInt8)
        }
        AttentionBackend::BlockSparseInt8Fp8Wgmma
            if desc.arch.spec().has_wgmma
                && desc.b == 1
                && desc.sq == desc.sk
                && desc.d == 128
                && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::SolWgmma)
        }
        AttentionBackend::BlockSparseFp8Tcgen05
            if desc.arch.spec().has_tcgen05
                && desc.b == 1
                && desc.sq == desc.sk
                && desc.d == 128
                && caps.attn_fwd =>
        {
            Some(SdpaKernelChoice::SolFp8)
        }
        _ => None,
    };
    if let Some(kernel) = cat_b {
        return Ok(SelectedCudaSdpaKernel {
            kernel,
            workspace_bytes: Some(gqa_expand_ws),
            fallback: None,
        });
    }

    if desc.aligned_16b
        && should_use_fp16_accum_sdpa(
            desc.arch, d_u, false, false, desc.backend, caps.flash_fp16acc,
        )
    {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::FlashAttentionFp16Acc,
            workspace_bytes: Some(gqa_expand_ws),
            fallback: None,
        });
    }

    if use_cudnn_for_dense_sdpa(
        desc.backend, desc.arch, d_u, cudnn_ok,
    ) {
        return Ok(SelectedCudaSdpaKernel {
            kernel: SdpaKernelChoice::CudnnSdpa,
            workspace_bytes: None,
            fallback: native_fallback,
        });
    }
    let fb = native_fallback.ok_or_else(|| {
        format!("no native CUDA BF16 SDPA kernel for head_dim={}", desc.d)
    })?;
    Ok(SelectedCudaSdpaKernel {
        kernel: fb.kernel,
        workspace_bytes: Some(fb.workspace_bytes),
        fallback: None,
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn select_cat_b_decline_kernel(desc: &SdpaKernelDesc, caps: &CudaSdpaCaps) -> std::result::Result<SelectedCudaSdpaKernel, String> {
    select_cuda_sdpa_kernel(&SdpaKernelDesc { hkv: desc.hq, backend: AttentionBackend::FlashAttention, ..*desc }, caps)
}

/// Ulysses Sequence Parallelism mode for [`Attention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum UlyssesMode {
    /// Automatically execute 1×–8× Ulysses All-to-All SP whenever `ctx.world_size() > 1`
    /// and non-causal MHA geometry applies (`batch == 1`, equal or unequal `seq_q`/`seq_k`).
    #[default]
    Auto,
    /// Disable Ulysses SP and execute strictly local SDPA (e.g. cross-attention against
    /// replicated prompt K/V).
    Disabled,
}

/// Optional KV-cache operation executed seamlessly inside [`Attention::forward`].
#[derive(Debug)]
#[non_exhaustive]
pub enum KvCacheOp<'a> {
    /// Extract current K and V tensors into caller-provided persistent cache buffers.
    Extract {
        k_out: &'a mut Tensor,
        v_out: &'a mut Tensor,
    },
    /// Prepend static cached prefix K/V (`[B, S_prefix, H_kv, D]`) ahead of current K/V.
    StaticPrefix {
        k_prefix: &'a Tensor,
        v_prefix: &'a Tensor,
    },
    /// Append current K/V into `k_cache`/`v_cache` at `write_offset` along sequence axis `1`,
    /// then attend over `0..write_offset + seq_k`.
    Append {
        k_cache: &'a mut Tensor,
        v_cache: &'a mut Tensor,
        write_offset: usize,
    },
}

/// Extensible per-call attention specification (`#[non_exhaustive]` for SemVer safety).
#[derive(Debug)]
#[non_exhaustive]
pub struct AttnSpec<'a> {
    pub layer_idx: usize,
    pub step_idx: usize,
    pub total_steps: usize,
    pub causal: bool,
    pub scale: Option<f32>,
    pub protected_prefix_tokens: usize,
    pub kv_cache: Option<KvCacheOp<'a>>,
    pub head_gate: Option<&'a Tensor>,
    /// Optional additive attention logit bias broadcast across `[B, H, S_q, S_k]`
    /// (supports `[S_k]`, `[1|S_q, S_k]`, `[1|H, 1|S_q, S_k]`, or `[1|B, 1|H, 1|S_q, S_k]`,
    /// e.g. Krea 2 per-query-range `RowBias`).
    pub row_bias: Option<&'a Tensor>,
    pub ulysses: UlyssesMode,
    /// Optional explicit global query sequence length for multi-GPU Ulysses SP with uneven shards
    /// (required when `global_seq_len` is not divisible by `world_size` to prevent NCCL deadlock).
    pub global_seq_len: Option<usize>,
    /// Optional explicit global key/value sequence length for unequal-length (`seq_q != seq_k`)
    /// multi-GPU Ulysses cross-attention (e.g. LTX-2.5 Audio↔Video cross-attention).
    pub global_kv_seq_len: Option<usize>,
    /// When `true`, marks this attention site as an exact/outlier-key layer (e.g. token refiners,
    /// auto-detected `has_outlier_key_gain` blocks 45/48/49, image block 0, or MiniMax-H3 block 1
    /// when dense attention quantizes coarser than INT8) that MUST route to `policy.exact_backend`
    /// (16-bit lossless dense) and never sparse/4-bit/FP8.
    pub is_exact_layer: bool,
    /// When `true`, marks this attention site as an always-dense layer (e.g. MiniMax-H3 blocks
    /// `0, 1` per `official.py:_DENSE_ATTENTION_PATHS`) that MUST NEVER run block-sparse attention,
    /// while still permitting `policy.dense_step_backend` (such as `Int8Mma`) unless also exact.
    pub is_dense_layer: bool,
}

impl Default for AttnSpec<'_> {
    fn default() -> Self {
        Self {
            layer_idx: 0,
            step_idx: 0,
            total_steps: 0,
            causal: false,
            scale: None,
            protected_prefix_tokens: 0,
            kv_cache: None,
            head_gate: None,
            row_bias: None,
            ulysses: UlyssesMode::Auto,
            global_seq_len: None,
            global_kv_seq_len: None,
            is_exact_layer: false,
            is_dense_layer: false,
        }
    }
}

impl<'a> AttnSpec<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_layer(mut self, layer_idx: usize) -> Self {
        self.layer_idx = layer_idx;
        self
    }

    pub fn with_step(mut self, step_idx: usize) -> Self {
        self.step_idx = step_idx;
        self
    }

    pub fn with_total_steps(mut self, total_steps: usize) -> Self {
        self.total_steps = total_steps;
        self
    }

    pub fn with_causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = Some(scale);
        self
    }

    pub fn with_protected_prefix(mut self, tokens: usize) -> Self {
        self.protected_prefix_tokens = tokens;
        self
    }

    pub fn with_kv_cache(mut self, op: KvCacheOp<'a>) -> Self {
        self.kv_cache = Some(op);
        self
    }

    pub fn with_head_gate(mut self, gate: &'a Tensor) -> Self {
        self.head_gate = Some(gate);
        self
    }

    pub fn with_row_bias(mut self, bias: &'a Tensor) -> Self {
        self.row_bias = Some(bias);
        self
    }

    pub fn with_ulysses(mut self, ulysses: UlyssesMode) -> Self {
        self.ulysses = ulysses;
        self
    }

    pub fn with_global_seq(mut self, global_seq_len: usize) -> Self {
        self.global_seq_len = Some(global_seq_len);
        self
    }

    pub fn with_global_kv_seq(mut self, global_kv_seq_len: usize) -> Self {
        self.global_kv_seq_len = Some(global_kv_seq_len);
        self
    }

    pub fn with_exact_layer(mut self, is_exact_layer: bool) -> Self {
        self.is_exact_layer = is_exact_layer;
        self
    }

    pub fn with_dense_layer(mut self, is_dense_layer: bool) -> Self {
        self.is_dense_layer = is_dense_layer;
        self
    }
}

/// Emit a loud one-time warning when the loaded CUDA sidecar (`libstrassen_kernels_sm*.so`) is
/// missing the kernel symbol required by `backend`, and return an actionable [`Error::Unsupported`]
/// when the caller explicitly pinned `backend` (`explicit_backend == true`).
#[cfg(any(feature = "cuda", test))]
fn handle_missing_attn_sidecar_symbol(
    backend: AttentionBackend,
    symbol: &'static str,
    arch: crate::kernels::SmArch,
    explicit_backend: bool,
    warn_once: &'static Once,
) -> Result<()> {
    let sm = arch.sm_code();
    let msg = format!(
        "loaded sidecar libstrassen_kernels_sm{sm}.so is missing '{symbol}' required for {backend:?} attention; rebuild/update the strassen kernel sidecar"
    );
    if explicit_backend {
        return Err(Error::Unsupported(msg));
    }
    crate::v1::telemetry::inc_attn_policy_fallback();
    warn_once.call_once(|| {
        tracing::warn!(
            backend = ?backend,
            symbol,
            sm,
            "{msg}; falling back to dense attention"
        );
    });
    Ok(())
}

/// Emit a loud one-time warning when an attention backend has no compiled/wired CUDA kernel path
/// on `arch`, and return an actionable [`Error::Unsupported`] when the caller explicitly pinned
/// `backend` (`explicit_backend == true`) so explicit pins never degrade silently into BF16/INT8.
#[cfg(any(feature = "cuda", test))]
fn handle_unimplemented_attn_backend(
    backend: AttentionBackend,
    reason: &'static str,
    arch: crate::kernels::SmArch,
    explicit_backend: bool,
    warn_once: &'static Once,
) -> Result<()> {
    let sm = arch.sm_code();
    let msg = format!(
        "attention backend {backend:?} on sm_{sm} is unavailable ({reason}); use a supported backend or lossless auto"
    );
    if explicit_backend {
        return Err(Error::Unsupported(msg));
    }
    crate::v1::telemetry::inc_attn_policy_fallback();
    warn_once.call_once(|| {
        tracing::warn!(
            backend = ?backend,
            reason,
            sm,
            "{msg}; falling back cleanly"
        );
    });
    Ok(())
}

/// Record telemetry and emit a one-time diagnostic when `AttentionBackend::Int8Mma` declines a
/// shape or loaded sidecar capability (e.g. `D=64/256` on a sidecar without comfy-kitchen Sage)
/// and falls back cleanly to dense cuDNN 9 / BF16 Flash (`cr-397`).
#[cfg(feature = "cuda")]
fn record_int8_attn_fallback(
    head_dim: usize,
    arch: crate::kernels::SmArch,
    reason: &str,
    warn_once: &'static Once,
) {
    crate::v1::telemetry::inc_attn_policy_fallback();
    let sm = arch.sm_code();
    warn_once.call_once(|| {
        tracing::warn!(
            head_dim,
            sm,
            reason,
            "Int8Mma attention declined shape/sidecar capability on sm_{sm} (head_dim={head_dim}); falling back cleanly to dense cuDNN/BF16 attention"
        );
    });
}

#[cfg(feature = "cuda")]
#[inline]
fn sdpa_tensors_aligned_16b(q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor, contig_out: bool) -> bool {
    let (o_off, o_s0, o_s1) = if contig_out && !out.is_contiguous() { (0, 0, out.shape()[2] * out.shape()[3]) } else { (out.effective_byte_offset(), out.strides()[0], out.strides()[1]) };
    ((q.effective_byte_offset() | k.effective_byte_offset() | v.effective_byte_offset() | o_off) & 15) == 0 && ((q.strides()[0] | q.strides()[1] | k.strides()[0] | k.strides()[1] | v.strides()[0] | v.strides()[1] | o_s0 | o_s1) & 7) == 0
}
#[cfg(feature = "cuda")]
#[inline]
fn sdpa_tensor_strides(q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor, contig_out: bool) -> [i64; 8] {
    let (o0, o1) = if contig_out && !out.is_contiguous() { let d = out.shape()[2] * out.shape()[3]; (out.shape()[1] * d, d) } else { (out.strides()[0], out.strides()[1]) };
    [q.strides()[0] as i64, q.strides()[1] as i64, k.strides()[0] as i64, k.strides()[1] as i64, v.strides()[0] as i64, v.strides()[1] as i64, o0 as i64, o1 as i64]
}
#[cfg(feature = "cuda")]
#[inline]
fn is_cat_b_backend(b: AttentionBackend) -> bool { matches!(b, AttentionBackend::Int8Mma | AttentionBackend::Int8Fp8Wgmma | AttentionBackend::Fp8Tcgen05 | AttentionBackend::BlockSparseInt8Mma | AttentionBackend::BlockSparseInt8Fp8Wgmma | AttentionBackend::BlockSparseFp8Tcgen05) }
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn check_row_bias_sdpa_plan(ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor, spec: &AttnSpec<'_>, b: usize, s_q: usize, s_k: usize, h_q: usize, h_kv: usize, d: usize, dtype: DType, bias_dims: [i32; 4], bias_dtype: DType) -> Result<()> {
    ctx.engine().bind_current_thread_context()?;
    let pol = ctx.attn_policy();
    let backend = pol.effective_backend_with_dense(ctx.engine().arch(), spec.layer_idx, spec.step_idx, spec.total_steps, effective_policy_tokens(spec, s_q, s_k), if spec.protected_prefix_tokens > 0 { spec.protected_prefix_tokens } else { pol.protected_prefix }, spec.is_exact_layer, spec.is_dense_layer)?;
    let desc = SdpaKernelDesc { b: b as i32, sq: s_q as i32, sk: s_k as i32, hq: h_q as i32, hkv: h_kv as i32, d: d as i32, causal: spec.causal, has_bias: true, dtype, backend, arch: ctx.engine().arch(), aligned_16b: sdpa_tensors_aligned_16b(q, k, v, out, false), strides: sdpa_tensor_strides(q, k, v, out, false), bias_dims: Some(bias_dims), bias_dtype: Some(bias_dtype) };
    let sel = ctx.resolve_cuda_sdpa_kernel(&desc, &ctx.engine().cuda_sdpa_caps())?;
    if sel.kernel != SdpaKernelChoice::CudnnSdpaExBias { return Err(Error::Unsupported(format!("CUDA {dtype} row_bias SDPA cannot execute `{}`", sel.kernel.as_str()))); }
    Ok(())
}

/// Multi-Head / Grouped-Query / Cross-Attention module (`[B, S_q, H, D]` × `[B, S_k, H_kv, D]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl Attention {
    /// Standard Multi-Head Attention (`kv_heads == heads`).
    pub fn new(heads: usize, head_dim: usize) -> Self {
        Self {
            heads,
            kv_heads: heads,
            head_dim,
        }
    }

    /// Grouped-Query Attention (`heads` must be a positive multiple of `kv_heads`).
    pub fn gqa(heads: usize, kv_heads: usize, head_dim: usize) -> Result<Self> {
        if heads == 0 || kv_heads == 0 || head_dim == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::Config(format!(
                "invalid Attention::gqa config: heads={heads}, kv_heads={kv_heads}, head_dim={head_dim}"
            )));
        }
        Ok(Self {
            heads,
            kv_heads,
            head_dim,
        })
    }

    /// Execute SDPA into a newly allocated `[B, S_q, H, D]` scratch tensor.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: AttnSpec<'_>,
    ) -> Result<Tensor> {
        q.validate_live()?;
        if q.ndim() != 4 {
            return Err(Error::Config(format!(
                "Attention expects 4D [B, S_q, H, D] q, got {:?}",
                q.shape()
            )));
        }
        let out_shape = [q.dim(0)?, q.dim(1)?, self.heads, self.head_dim];
        ctx.scoped_out(out_shape, q.dtype(), |s, out| {
            self.forward_into(s, q, k, v, spec, out)
        })
        .map(|t| t.with_layout(Layout::Bshd))
    }

    /// Execute SDPA directly into caller-provided `out` (`[B, S_q, H, D]`).
    pub fn forward_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mut spec: AttnSpec<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        q.validate_live()?;
        k.validate_live()?;
        v.validate_live()?;
        out.validate_live()?;
        if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 {
            return Err(Error::Config(format!(
                "Attention expects 4D [B, S, H, D] tensors (got q={:?}, k={:?}, v={:?}, out={:?})",
                q.shape(),
                k.shape(),
                v.shape(),
                out.shape()
            )));
        }
        let (b, s_q, h_q, d_q) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (bk, s_k, h_k, d_k) = (k.dim(0)?, k.dim(1)?, k.dim(2)?, k.dim(3)?);
        let (bv, s_v, h_v, d_v) = (v.dim(0)?, v.dim(1)?, v.dim(2)?, v.dim(3)?);
        if h_q != self.heads || d_q != self.head_dim {
            return Err(Error::Config(format!(
                "Attention q shape {:?} does not match configured heads={}, head_dim={}",
                q.shape(),
                self.heads,
                self.head_dim
            )));
        }
        if bk != b || bv != b || s_v != s_k || h_k != self.kv_heads || h_v != self.kv_heads || d_k != d_q || d_v != d_q {
            return Err(Error::Config(format!(
                "Attention k/v shape mismatch: q={:?}, k={:?}, v={:?} (expected kv_heads={}, head_dim={})",
                q.shape(),
                k.shape(),
                v.shape(),
                self.kv_heads,
                self.head_dim
            )));
        }
        if out.shape() != [b, s_q, h_q, d_q] {
            return Err(Error::Config(format!(
                "Attention out shape {:?} != expected [{b}, {s_q}, {h_q}, {d_q}]",
                out.shape()
            )));
        }
        if q.dtype() != k.dtype() || q.dtype() != v.dtype() || q.dtype() != out.dtype() {
            return Err(Error::Config(format!(
                "Attention dtype mismatch: q={}, k={}, v={}, out={}",
                q.dtype(),
                k.dtype(),
                v.dtype(),
                out.dtype()
            )));
        }
        // Validate strided QKV inner layout: head & head_dim axes must be packed (`stride[3] == 1`, `stride[2] == D`).
        for (name, t) in [("q", q), ("k", k), ("v", v), ("out", out)] {
            if t.strides()[3] != 1 || (t.shape()[2] > 1 && t.strides()[2] != d_q) {
                return Err(Error::Config(format!(
                    "Attention {name} requires packed [H, D] inner strides (got shape={:?}, strides={:?}); call contiguous(ctx) first",
                    t.shape(),
                    t.strides()
                )));
            }
        }
        if let Some(gate) = spec.head_gate {
            gate.validate_live()?;
            if gate.numel() != b * s_q * h_q {
                return Err(Error::Config(format!(
                    "Attention head_gate numel {} != B*S_q*H ({})",
                    gate.numel(),
                    b * s_q * h_q
                )));
            }
        }
        if let Some(bias) = spec.row_bias {
            bias.validate_live()?;
            if bias.dtype() != crate::v1::tensor::DType::F32 && bias.dtype() != q.dtype() {
                return Err(Error::Config(format!(
                    "Attention row_bias dtype {} must be F32 or match q dtype {}",
                    bias.dtype(),
                    q.dtype()
                )));
            }
        }

        let scale = spec
            .scale
            .unwrap_or_else(|| 1.0f32 / (self.head_dim as f32).sqrt());

        // Handle KV-cache ops before SDPA.
        let (k_eff, v_eff) = apply_kv_cache_op(ctx, k, v, spec.kv_cache.take())?;

        ctx.note_op_writes(&[out]);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            return self.forward_cuda_into(ctx, q, &k_eff, &v_eff, &spec, scale, out);
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            return self.forward_metal_into(ctx, q, &k_eff, &v_eff, &spec, scale, out);
        }

        self.forward_cpu_into(ctx, q, &k_eff, &v_eff, &spec, scale, out)
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn forward_metal_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: &AttnSpec<'_>,
        scale: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        if spec.ulysses == UlyssesMode::Auto && ctx.world_size() > 1 {
            return Err(Error::Unsupported(format!(
                "multi-rank Ulysses Attention (world_size={}) is not supported on Metal",
                ctx.world_size()
            )));
        }
        if spec.head_gate.is_some() || spec.row_bias.is_some() {
            return Err(Error::Unsupported(
                "Metal Attention does not yet support head_gate or row_bias".into(),
            ));
        }
        let dt = MetalDType::from_dtype(q.dtype())?;
        let (b, s_q, h_q, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (s_k, h_kv) = (k.dim(1)?, k.dim(2)?);
        let metal = ctx.engine().metal_inner()?;
        let (q_buf, q_off) = metal.resolve_tensor(q)?;
        let (k_buf, k_off) = metal.resolve_tensor(k)?;
        let (v_buf, v_off) = metal.resolve_tensor(v)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(out)?;
        let params = SdpaParams {
            batch: to_u32(b, "sdpa.batch")?,
            seq_q: to_u32(s_q, "sdpa.seq_q")?,
            seq_k: to_u32(s_k, "sdpa.seq_k")?,
            heads: to_u32(h_q, "sdpa.heads")?,
            kv_heads: to_u32(h_kv, "sdpa.kv_heads")?,
            head_dim: to_u32(d, "sdpa.head_dim")?,
            causal: u32::from(spec.causal),
            q_seq_stride: to_u32(q.strides()[1], "sdpa.q_seq_stride")?,
            q_batch_stride: to_u32(q.strides()[0], "sdpa.q_batch_stride")?,
            k_seq_stride: to_u32(k.strides()[1], "sdpa.k_seq_stride")?,
            k_batch_stride: to_u32(k.strides()[0], "sdpa.k_batch_stride")?,
            v_seq_stride: to_u32(v.strides()[1], "sdpa.v_seq_stride")?,
            v_batch_stride: to_u32(v.strides()[0], "sdpa.v_batch_stride")?,
            out_seq_stride: to_u32(out.strides()[1], "sdpa.out_seq_stride")?,
            out_batch_stride: to_u32(out.strides()[0], "sdpa.out_batch_stride")?,
            scale,
        };
        metal.ctx().sdpa_forward(
            MetalBufSlice::new(&q_buf, q_off),
            MetalBufSlice::new(&k_buf, k_off),
            MetalBufSlice::new(&v_buf, v_off),
            MetalBufSlice::new(&o_buf, o_off),
            params,
            dt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_cpu_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: &AttnSpec<'_>,
        scale: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        if spec.ulysses == UlyssesMode::Auto && ctx.world_size() > 1 {
            return Err(Error::Unsupported(format!(
                "multi-rank Ulysses Attention (world_size={}) requires a live CUDA NCCL ProcessGroup",
                ctx.world_size()
            )));
        }

        let (b, s_q, h_q, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (s_k, h_kv) = (k.dim(1)?, k.dim(2)?);
        let heads_per_kv = h_q / h_kv;

        let policy = ctx.attn_policy();
        let eff_prefix = if spec.protected_prefix_tokens > 0 {
            spec.protected_prefix_tokens
        } else {
            policy.protected_prefix
        };
        let eff_tokens = effective_policy_tokens(spec, s_q, s_k);
        let resolved_backend = policy.effective_backend_with_dense(
            ctx.engine().arch(),
            spec.layer_idx,
            spec.step_idx,
            spec.total_steps,
            eff_tokens,
            eff_prefix,
            spec.is_exact_layer,
            spec.is_dense_layer,
        )?;
        if policy.backend.is_lossy()
            && (spec.is_exact_layer || policy.outlier_layers.contains(&spec.layer_idx))
        {
            crate::v1::telemetry::inc_attn_exact_layer_override();
        }

        let q_vals = ctx.engine().read_tensor_f32_cpu(q)?;
        let k_vals = ctx.engine().read_tensor_f32_cpu(k)?;
        let v_vals = ctx.engine().read_tensor_f32_cpu(v)?;
        let gate_vals = match spec.head_gate {
            Some(g) => Some(ctx.engine().read_tensor_f32_cpu(g)?),
            None => None,
        };

        if resolved_backend.is_sparse()
            && !spec.causal
            && b == 1
            && s_q == s_k
            && h_q == h_kv
            && spec.row_bias.is_none()
        {
            let out_vals = forward_cpu_sol_reference(
                &q_vals,
                &k_vals,
                &v_vals,
                gate_vals.as_deref(),
                s_q,
                h_q,
                d,
                scale,
                policy.tau,
                eff_prefix.min(s_q),
                policy.sol_block_size.max(1),
            );
            return ctx.engine().write_tensor_f32_cpu(out, &out_vals);
        }
        let bias_info = match spec.row_bias {
            Some(bias) => {
                let dims = resolve_row_bias_dims(bias.shape(), b, h_q, s_q, s_k)?;
                let vals = ctx.engine().read_tensor_f32_cpu(bias)?;
                Some((dims, vals))
            }
            None => None,
        };

        let mut out_vals = vec![0.0f32; b * s_q * h_q * d];
        let mut scores = vec![0.0f32; s_k];

        for bi in 0..b {
            for h in 0..h_q {
                let kv_h = h / heads_per_kv;
                for qi in 0..s_q {
                    let q_base = ((bi * s_q + qi) * h_q + h) * d;
                    let max_ki = if spec.causal {
                        if s_k >= s_q {
                            qi + 1 + (s_k - s_q)
                        } else {
                            (qi + 1).min(s_k)
                        }
                    } else {
                        s_k
                    };
                    let mut max_score = f32::NEG_INFINITY;
                    for (ki, sc) in scores.iter_mut().enumerate().take(max_ki) {
                        let k_base = ((bi * s_k + ki) * h_kv + kv_h) * d;
                        let mut dot = 0.0f32;
                        for di in 0..d {
                            dot += q_vals[q_base + di] * k_vals[k_base + di];
                        }
                        let mut s_val = dot * scale;
                        if let Some(((bb, hb, qb, kb), ref bvals)) = bias_info {
                            let b_idx = (((bi % bb) * hb + (h % hb)) * qb + (qi % qb)) * kb + ki;
                            s_val += bvals[b_idx];
                        }
                        *sc = s_val;
                        if s_val > max_score {
                            max_score = s_val;
                        }
                    }
                    let mut denom = 0.0f32;
                    if max_score.is_finite() {
                        for sc in scores.iter_mut().take(max_ki) {
                            let e = (*sc - max_score).exp();
                            *sc = e;
                            denom += e;
                        }
                    } else {
                        for sc in scores.iter_mut().take(max_ki) {
                            *sc = 0.0;
                        }
                    }
                    let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    // Matches `attn_head_gate_bf16_kernel`: LTX-2.5 `2.0 * sigmoid(logit)`
                    // (identity when `logit == 0`).
                    let gate_mult = match &gate_vals {
                        Some(gv) => {
                            let logit = gv[(bi * s_q + qi) * h_q + h];
                            2.0 / (1.0 + (-logit).exp())
                        }
                        None => 1.0,
                    };
                    let o_base = ((bi * s_q + qi) * h_q + h) * d;
                    for di in 0..d {
                        let mut acc = 0.0f32;
                        for (ki, &p) in scores.iter().enumerate().take(max_ki) {
                            let v_base = ((bi * s_k + ki) * h_kv + kv_h) * d;
                            acc += (p * inv_denom) * v_vals[v_base + di];
                        }
                        out_vals[o_base + di] = acc * gate_mult;
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(out, &out_vals)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: &AttnSpec<'_>,
        scale: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        if q.dtype() == DType::Fp16 {
            return self.forward_cuda_fp16_into(ctx, q, k, v, spec, scale, out);
        }
        if q.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA Attention currently requires BF16 or FP16 (got {})",
                q.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let (b, s_q, h_q, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (s_k, h_kv) = (k.dim(1)?, k.dim(2)?);

        if let Some(bias) = spec.row_bias {
            if spec.ulysses == UlyssesMode::Auto
                && ctx.dist().is_some_and(|pg| pg.is_distributed())
            {
                return Err(Error::Unsupported(
                    "CUDA Ulysses SP does not support AttnSpec::row_bias".into(),
                ));
            }
            let (bb, hb, qb, kb) = resolve_row_bias_dims(bias.shape(), b, h_q, s_q, s_k)?;
            if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
                return Err(Error::Config(format!(
                    "CUDA GQA requires heads ({h_q}) to be a positive multiple of kv_heads ({h_kv})"
                )));
            }
            let need_contiguous_out = spec.head_gate.is_some();
            let (out_target, needs_copy_back) = if !need_contiguous_out || out.is_contiguous() {
                (out.clone(), false)
            } else {
                (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
            };
            let mut bias_c = contiguous(ctx, bias)?;
            let bias_dims = [
                i32::try_from(bb).map_err(|_| Error::Config("row_bias batch dim overflows i32".into()))?,
                i32::try_from(hb).map_err(|_| Error::Config("row_bias head dim overflows i32".into()))?,
                i32::try_from(qb).map_err(|_| Error::Config("row_bias seq_q dim overflows i32".into()))?,
                i32::try_from(kb).map_err(|_| Error::Config("row_bias seq_k dim overflows i32".into()))?,
            ];
            let bias_is_f32 = bias_c.dtype() == DType::F32;
            if !bias_is_f32 && bias_c.dtype() != DType::Bf16 { return Err(Error::Config(format!("CUDA BF16 row_bias must be F32 or BF16, got {}", bias_c.dtype()))); }
            check_row_bias_sdpa_plan(ctx, q, k, v, &out_target, spec, b, s_q, s_k, h_q, h_kv, d, DType::Bf16, bias_dims, bias_c.dtype())?;
            let req_align =
                crate::cuda_ffi::cudnn_sdpa_bias_required_alignment(bias_dims[3], bias_is_f32);
            if !cuda.resolve_va(&bias_c)?.is_multiple_of(req_align) {
                let mut aligned = ctx.alloc(bias_c.shape().to_vec(), bias_c.dtype())?;
                copy_tensor_into(ctx, &bias_c, &mut aligned)?;
                bias_c = aligned;
            }
            let bias_key = crate::cuda_ffi::CudnnSdpaBiasKey {
                dims: bias_dims,
                is_f32: bias_is_f32,
            };
            // Resolve VAs strictly after all scratch allocations (`contiguous` / `ctx.alloc`) so a
            // raw scratch slab growth can never leave stale freed pointers.
            let executed = cuda.ops().try_cudnn_sdpa_bf16_ex(
                cuda.device(),
                cuda.resolve_va(q)?,
                cuda.resolve_va(k)?,
                cuda.resolve_va(v)?,
                cuda.resolve_va(&out_target)?,
                b as i32,
                h_q as i32,
                h_kv as i32,
                s_q as i32,
                s_k as i32,
                d as i32,
                q.strides()[0] as i64,
                q.strides()[1] as i64,
                k.strides()[0] as i64,
                k.strides()[1] as i64,
                v.strides()[0] as i64,
                v.strides()[1] as i64,
                out_target.strides()[0] as i64,
                out_target.strides()[1] as i64,
                scale,
                spec.causal,
                Some((cuda.resolve_va(&bias_c)?, bias_key)),
                ctx.is_capturing(),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
            if !executed {
                return Err(Error::Unsupported(format!(
                    "CUDA Attention with AttnSpec::row_bias {:?} requires cuDNN 9 Composite Flash SDPA support (B={b}, H_q={h_q}, H_kv={h_kv}, S_q={s_q}, S_k={s_k}, D={d}, causal={})",
                    bias.shape(),
                    spec.causal
                )));
            }
            if let Some(gate) = spec.head_gate {
                let g_c = contiguous(ctx, gate)?;
                cuda.ops().attn_head_gate_bf16(
                    cuda.resolve_va(&out_target)?,
                    cuda.resolve_va(&g_c)?,
                    (b * s_q) as i64,
                    h_q as i32,
                    d as i32,
                    cuda.compute_stream(),
                )?;
            }
            if needs_copy_back {
                copy_tensor_into(ctx, &out_target, out)?;
            }
            return Ok(());
        }

        // Transparent 1x..8x Ulysses Sequence Parallelism inside `nn::Attention`!
        if spec.ulysses == UlyssesMode::Auto
            && let Some(pg) = ctx.dist()
            && pg.is_distributed()
        {
            if ctx.is_capturing() {
                return Err(Error::Schedule(
                    "Ulysses NCCL All-to-All cannot execute inside a CUDA graph capture segment; wrap attention in ctx.no_graph(...)".into(),
                ));
            }
            if b != 1 || h_q != h_kv || spec.causal {
                return Err(Error::Unsupported(format!(
                    "Ulysses SP currently supports batch=1 non-causal MHA attention (got B={b}, S_q={s_q}, S_k={s_k}, H={h_q}, H_kv={h_kv}, causal={})",
                    spec.causal
                )));
            }
            let global_seq_q = spec
                .global_seq_len
                .unwrap_or_else(|| s_q.saturating_mul(pg.world_size()));
            let global_seq_kv = spec.global_kv_seq_len.unwrap_or_else(|| {
                if s_k == s_q && spec.global_seq_len.is_some() {
                    global_seq_q
                } else {
                    s_k.saturating_mul(pg.world_size())
                }
            });
            let cross_plan = pg.ulysses_cross_plan(global_seq_q, global_seq_kv, h_q, d)?;
            if cross_plan.q_seq_count(pg.rank()) != s_q {
                return Err(Error::Config(format!(
                    "Ulysses SP rank {} local seq_q {s_q} does not match UlyssesCrossPlan expected {} for global_seq_q={global_seq_q} (pass AttnSpec::with_global_seq for uneven shards)",
                    pg.rank(),
                    cross_plan.q_seq_count(pg.rank())
                )));
            }
            if cross_plan.kv_seq_count(pg.rank()) != s_k {
                return Err(Error::Config(format!(
                    "Ulysses SP rank {} local seq_k {s_k} does not match UlyssesCrossPlan expected {} for global_seq_kv={global_seq_kv} (pass AttnSpec::with_global_kv_seq for uneven cross-attn shards)",
                    pg.rank(),
                    cross_plan.kv_seq_count(pg.rank())
                )));
            }
            let q_c = contiguous(ctx, q)?;
            let k_c = contiguous(ctx, k)?;
            let v_c = contiguous(ctx, v)?;
            let (out_target, needs_copy_back) = if out.is_contiguous() {
                (out.clone(), false)
            } else {
                (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
            };

            let policy = ctx.attn_policy();
            let eff_prefix = if spec.protected_prefix_tokens > 0 {
                spec.protected_prefix_tokens
            } else {
                policy.protected_prefix
            };
            let eff_tokens = global_seq_q.min(global_seq_kv);
            let resolved_backend = policy.effective_backend_with_dense(
                ctx.engine().arch(),
                spec.layer_idx,
                spec.step_idx,
                spec.total_steps,
                eff_tokens,
                eff_prefix,
                spec.is_exact_layer,
                spec.is_dense_layer,
            )?;
            let arch = ctx.engine().arch();
            // Ensure this thread has the engine's CUDA primary context bound before querying
            // sidecar workspace sizes (`cudaGetDevice` inside `comfy_kitchen` smem check).
            ctx.engine().bind_current_thread_context()?;
            let max_h_local = cross_plan.head_count(pg.rank());
            let sdpa_caps = ctx.engine().cuda_sdpa_caps();
            let ulysses_desc = SdpaKernelDesc { b: 1, sq: global_seq_q as i32, sk: global_seq_kv as i32, hq: max_h_local as i32, hkv: max_h_local as i32, d: d as i32, causal: false, has_bias: false, dtype: DType::Bf16, backend: resolved_backend, arch, aligned_16b: ((max_h_local * d) & 7) == 0, strides: sdpa_packed_strides(global_seq_q as i32, global_seq_kv as i32, max_h_local as i32, max_h_local as i32, d as i32), bias_dims: None, bias_dtype: None };
            let ulysses_selected = (max_h_local > 0 && global_seq_q > 0 && global_seq_kv > 0).then(|| ctx.resolve_cuda_sdpa_kernel(&ulysses_desc, &sdpa_caps)).transpose()?;
            let ulysses_cat_b_selected = ulysses_selected.is_some_and(|s| s.kernel.uses_sidecar_attn_workspace());

            #[derive(Clone, Copy)]
            enum UlyssesLocalPlan {
                AttnFwd { mode: i32, ws_bytes: usize },
                LegacyInt8Dense { ws_bytes: usize },
                SolAttnFwd {
                    mode: i32,
                    ws_bytes: usize,
                    prefix_clamped: usize,
                    prefix_plan: SolPrefixLaunchPlan,
                },
                LegacySolInt8 { ws_bytes: usize, prefix_clamped: usize },
                Dense,
            }

            let mut local_plan = UlyssesLocalPlan::Dense;
            let ulysses_cat_b_dim_ok = match resolved_backend {
                AttentionBackend::Int8Mma => matches!(d, 64 | 128 | 256),
                _ => d == 128,
            };
            if !ulysses_cat_b_selected && policy.explicit_backend && is_cat_b_backend(resolved_backend) { return Err(Error::Unsupported(format!("explicit --attention-kernel {} unsupported for Ulysses BF16 SDPA on {arch:?} (H={max_h_local}, S_q={global_seq_q}, S_k={global_seq_kv}, D={d}) or sidecar symbol missing", resolved_backend.as_str()))); }
            if ulysses_cat_b_selected && ulysses_cat_b_dim_ok && max_h_local > 0 && global_seq_q > 0 && global_seq_kv > 0 {
                use crate::kernels::abi::StrassenAttnDesc;
                match resolved_backend {
                    AttentionBackend::Int8Mma => {
                        if cuda.ops().has_attn_fwd() {
                            match cuda.ops().attn_workspace_bytes(
                                1,
                                max_h_local as i32,
                                global_seq_q as i32,
                                global_seq_kv as i32,
                                d as i32,
                                StrassenAttnDesc::MODE_INT8_DENSE,
                            ) {
                                Ok(ws_bytes) => {
                                    local_plan = UlyssesLocalPlan::AttnFwd {
                                        mode: StrassenAttnDesc::MODE_INT8_DENSE,
                                        ws_bytes,
                                    };
                                }
                                Err(Error::Unsupported(reason)) => {
                                    static WARN_INT8_ULYSSES_WS: Once = Once::new();
                                    record_int8_attn_fallback(
                                        d,
                                        arch,
                                        &reason,
                                        &WARN_INT8_ULYSSES_WS,
                                    );
                                }
                                Err(e) => return Err(e),
                            }
                        } else if cuda.ops().has_int8_attn() {
                            match cuda.ops().attn_sol_workspace_bytes(
                                1,
                                max_h_local as i32,
                                global_seq_q as i32,
                                global_seq_kv as i32,
                                d as i32,
                                false,
                                false,
                            ) {
                                Ok(ws_bytes) => {
                                    local_plan = UlyssesLocalPlan::LegacyInt8Dense { ws_bytes };
                                }
                                Err(Error::Unsupported(reason)) => {
                                    static WARN_INT8_ULYSSES_LEGACY_WS: Once = Once::new();
                                    record_int8_attn_fallback(
                                        d,
                                        arch,
                                        &reason,
                                        &WARN_INT8_ULYSSES_LEGACY_WS,
                                    );
                                }
                                Err(e) => return Err(e),
                            }
                        } else {
                            static WARN_MISSING_INT8_ULYSSES: Once = Once::new();
                            handle_missing_attn_sidecar_symbol(
                                resolved_backend,
                                "attention_forward",
                                arch,
                                policy.explicit_backend,
                                &WARN_MISSING_INT8_ULYSSES,
                            )?;
                        }
                    }
                    AttentionBackend::Int8Fp8Wgmma => {
                        if !arch.spec().has_wgmma {
                            static WARN_SAGE2_ULYSSES_NON_SM90: Once = Once::new();
                            handle_unimplemented_attn_backend(
                                resolved_backend,
                                "Int8Fp8Wgmma attention requires Hopper sm_90a",
                                arch,
                                policy.explicit_backend,
                                &WARN_SAGE2_ULYSSES_NON_SM90,
                            )?;
                        } else if cuda.ops().has_attn_fwd() {
                            let ws_bytes = cuda.ops().attn_workspace_bytes(
                                1,
                                max_h_local as i32,
                                global_seq_q as i32,
                                global_seq_kv as i32,
                                d as i32,
                                StrassenAttnDesc::MODE_SAGE2_FP8,
                            )?;
                            local_plan = UlyssesLocalPlan::AttnFwd {
                                mode: StrassenAttnDesc::MODE_SAGE2_FP8,
                                ws_bytes,
                            };
                        } else {
                            static WARN_MISSING_SAGE2_ULYSSES: Once = Once::new();
                            handle_missing_attn_sidecar_symbol(
                                resolved_backend,
                                "attention_forward",
                                arch,
                                policy.explicit_backend,
                                &WARN_MISSING_SAGE2_ULYSSES,
                            )?;
                        }
                    }
                    AttentionBackend::Fp8Tcgen05 => {
                        if !arch.spec().has_tcgen05 {
                            static WARN_FP8_ULYSSES_NON_TCGEN05: Once = Once::new();
                            handle_unimplemented_attn_backend(
                                resolved_backend,
                                "Fp8Tcgen05 attention requires Blackwell sm_100a/sm_103a",
                                arch,
                                policy.explicit_backend,
                                &WARN_FP8_ULYSSES_NON_TCGEN05,
                            )?;
                        } else if cuda.ops().has_attn_fwd() {
                            let ws_bytes = cuda.ops().attn_workspace_bytes(
                                1,
                                max_h_local as i32,
                                global_seq_q as i32,
                                global_seq_kv as i32,
                                d as i32,
                                StrassenAttnDesc::MODE_FP8_DENSE,
                            )?;
                            local_plan = UlyssesLocalPlan::AttnFwd {
                                mode: StrassenAttnDesc::MODE_FP8_DENSE,
                                ws_bytes,
                            };
                        } else {
                            static WARN_MISSING_FP8_ULYSSES: Once = Once::new();
                            handle_missing_attn_sidecar_symbol(
                                resolved_backend,
                                "attention_forward",
                                arch,
                                policy.explicit_backend,
                                &WARN_MISSING_FP8_ULYSSES,
                            )?;
                        }
                    }
                    AttentionBackend::BlockSparseInt8Mma
                    | AttentionBackend::BlockSparseInt8Fp8Wgmma
                    | AttentionBackend::BlockSparseFp8Tcgen05 => {
                        let sol_mode = match resolved_backend {
                            AttentionBackend::BlockSparseInt8Mma => {
                                if !arch.spec().has_int8_tc {
                                    static WARN_SOL_ULYSSES_SM103: Once = Once::new();
                                    handle_unimplemented_attn_backend(
                                        resolved_backend,
                                        "BlockSparseInt8Mma attention is unsupported on sm_103 (no hardware INT8 Tensor Cores)",
                                        arch,
                                        policy.explicit_backend,
                                        &WARN_SOL_ULYSSES_SM103,
                                    )?;
                                    None
                                } else {
                                    Some(StrassenAttnDesc::MODE_SOL_INT8)
                                }
                            }
                            AttentionBackend::BlockSparseInt8Fp8Wgmma => {
                                if !arch.spec().has_wgmma {
                                    static WARN_SOL_WGMMA_ULYSSES: Once = Once::new();
                                    handle_unimplemented_attn_backend(
                                        resolved_backend,
                                        "BlockSparseInt8Fp8Wgmma attention requires Hopper sm_90a",
                                        arch,
                                        policy.explicit_backend,
                                        &WARN_SOL_WGMMA_ULYSSES,
                                    )?;
                                    None
                                } else {
                                    Some(StrassenAttnDesc::MODE_SOL_WGMMA)
                                }
                            }
                            AttentionBackend::BlockSparseFp8Tcgen05 => {
                                if !arch.spec().has_tcgen05 {
                                    static WARN_SOL_FP8_ULYSSES: Once = Once::new();
                                    handle_unimplemented_attn_backend(
                                        resolved_backend,
                                        "BlockSparseFp8Tcgen05 attention requires Blackwell sm_100a/sm_103a",
                                        arch,
                                        policy.explicit_backend,
                                        &WARN_SOL_FP8_ULYSSES,
                                    )?;
                                    None
                                } else {
                                    Some(StrassenAttnDesc::MODE_SOL_FP8)
                                }
                            }
                            _ => None,
                        };
                        if let Some(mode) = sol_mode
                            && global_seq_q == global_seq_kv
                        {
                            let prefix_clamped = eff_prefix.min(global_seq_q);
                            if cuda.ops().has_attn_fwd() {
                                let ws_bytes = cuda.ops().attn_workspace_bytes(
                                    1,
                                    max_h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    mode,
                                )?;
                                let prefix_plan = plan_sol_prefix_launch(
                                    mode,
                                    prefix_clamped,
                                    cuda.ops().sidecar().has_ck_sol_int8_attn(),
                                );
                                local_plan = UlyssesLocalPlan::SolAttnFwd {
                                    mode,
                                    ws_bytes,
                                    prefix_clamped,
                                    prefix_plan,
                                };
                            } else if mode == StrassenAttnDesc::MODE_SOL_INT8
                                && cuda.ops().has_sol_attn()
                            {
                                let ws_bytes = cuda.ops().attn_sol_workspace_bytes(
                                    1,
                                    max_h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    true,
                                    false,
                                )?;
                                local_plan = UlyssesLocalPlan::LegacySolInt8 {
                                    ws_bytes,
                                    prefix_clamped,
                                };
                            } else {
                                static WARN_MISSING_SOL_ULYSSES: Once = Once::new();
                                handle_missing_attn_sidecar_symbol(
                                    resolved_backend,
                                    "attention_forward",
                                    arch,
                                    policy.explicit_backend,
                                    &WARN_MISSING_SOL_ULYSSES,
                                )?;
                            }
                        }
                    }
                    AttentionBackend::Auto
                    | AttentionBackend::Cudnn
                    | AttentionBackend::FlashAttention
                    | AttentionBackend::Fp16Accum => {}
                }
            }

            // Pre-allocate any policy workspace ONCE before resolving Q/K/V/O VAs so pipelined
            // `comm_stream` transfers NEVER race with a scratch-slab reallocation (`Xid 31`).
            ctx.scope(|ws_ctx| {
                let ws_buf = match local_plan {
                    UlyssesLocalPlan::AttnFwd { ws_bytes, .. }
                    | UlyssesLocalPlan::LegacyInt8Dense { ws_bytes }
                    | UlyssesLocalPlan::SolAttnFwd { ws_bytes, .. }
                    | UlyssesLocalPlan::LegacySolInt8 { ws_bytes, .. } => {
                        Some((ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?, ws_bytes))
                    }
                    _ => None,
                };

                let q_seq_va = cuda.resolve_va(&q_c)?;
                let k_seq_va = cuda.resolve_va(&k_c)?;
                let v_seq_va = cuda.resolve_va(&v_c)?;
                let out_t_va = cuda.resolve_va(&out_target)?;
                let ws_va = match ws_buf.as_ref() {
                    Some((t, bytes)) => Some((cuda.resolve_va(t)?, *bytes)),
                    None => None,
                };

                let (has_fp16acc, explicit_fp16acc) = (sdpa_caps.flash_fp16acc, policy.explicit_backend && policy.backend == AttentionBackend::Fp16Accum);
                if resolved_backend == AttentionBackend::Fp16Accum && d == 128 && !has_fp16acc {
                    static WARN_MISSING_FP16ACC_ULYSSES: Once = Once::new();
                    handle_missing_attn_sidecar_symbol(resolved_backend, "flash_attention_fp16acc", arch, explicit_fp16acc, &WARN_MISSING_FP16ACC_ULYSSES)?;
                }
                                let dense_kernel = match ulysses_selected {
                    Some(s) if s.kernel.uses_sidecar_attn_workspace() => select_cat_b_decline_kernel(&ulysses_desc, &sdpa_caps).map_err(Error::Unsupported)?.kernel,
                    Some(s) => s.kernel,
                    None => SdpaKernelChoice::FlashAttentionBf16,
                };
                let pref_kernel = match local_plan {
                    UlyssesLocalPlan::SolAttnFwd {
                        prefix_clamped,
                        prefix_plan,
                        ..
                    } if prefix_clamped > 0 && prefix_plan.needs_exact_prefix_pass =>
                        Some(ctx.resolve_cuda_sdpa_kernel(&SdpaKernelDesc { sq: prefix_clamped as i32, backend: policy.exact_backend, strides: sdpa_packed_strides(prefix_clamped as i32, global_seq_kv as i32, max_h_local as i32, max_h_local as i32, d as i32), ..ulysses_desc }, &sdpa_caps)?.kernel),
                    UlyssesLocalPlan::LegacySolInt8 { prefix_clamped, .. } if prefix_clamped > 0 =>
                        Some(ctx.resolve_cuda_sdpa_kernel(&SdpaKernelDesc { sq: prefix_clamped as i32, backend: policy.exact_backend, strides: sdpa_packed_strides(prefix_clamped as i32, global_seq_kv as i32, max_h_local as i32, max_h_local as i32, d as i32), ..ulysses_desc }, &sdpa_caps)?.kernel),
                    _ => None,
                };
                let stream = cuda.compute_stream();

                pg.ulysses_cross_sdpa_with_local(
                    ctx.engine(),
                    q_seq_va,
                    k_seq_va,
                    v_seq_va,
                    out_t_va,
                    global_seq_q,
                    global_seq_kv,
                    h_q,
                    d,
                    |q_va, k_va, v_va, out_va, h_local| {
                        let stride = (h_local * d) as i64;
                        let run_dense = || {
                            if dense_kernel == SdpaKernelChoice::FlashAttentionFp16Acc {
                                cuda.ops().flash_sdpa_bf16_fp16acc(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    stream,
                                )
                            } else if dense_kernel == SdpaKernelChoice::CudnnSdpa {
                                cuda.ops().cudnn_sdpa_bf16_with_workspace(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    Some(cuda.cublas_workspace()),
                                    stream,
                                )
                            } else if dense_kernel == SdpaKernelChoice::FlashAttentionBf16 {
                                cuda.ops().flash_sdpa_bf16_scalar(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    stream,
                                )
                            } else if dense_kernel == SdpaKernelChoice::FlashAttentionD128 {
                                cuda.ops().flash_sdpa_bf16(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    stream,
                                )
                            } else if matches!(dense_kernel, SdpaKernelChoice::FlashAttentionD512 | SdpaKernelChoice::TiledSingleHeadD512) { cuda.conv_vae_ops().ok_or_else(|| Error::Kernel(format!("Ulysses d={d} (>256) SDPA requires strassen_conv_vae bundle")))?.flash_sdpa_bf16(q_va, k_va, v_va, out_va, 1, h_local, global_seq_q, global_seq_kv, d, scale, stream)
                            } else { Err(Error::Unsupported(format!("Ulysses BF16 SDPA cannot execute selected kernel `{}`", dense_kernel.as_str()))) }
                        };
                        match local_plan {
                            UlyssesLocalPlan::AttnFwd { mode, .. } => {
                                let (w_va, w_bytes) = ws_va.expect("preallocated attn_fwd ws");
                                match cuda.ops().attn_fwd(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    None,
                                    None,
                                    None,
                                    w_va,
                                    w_bytes,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    mode,
                                    0,
                                    0,
                                    0,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    0.0,
                                    stream,
                                ) {
                                    Err(Error::Unsupported(reason))
                                        if mode
                                            == crate::kernels::abi::StrassenAttnDesc::MODE_INT8_DENSE =>
                                    {
                                        static WARN_INT8_ULYSSES_FWD: Once = Once::new();
                                        record_int8_attn_fallback(
                                            d,
                                            arch,
                                            &reason,
                                            &WARN_INT8_ULYSSES_FWD,
                                        );
                                        run_dense()
                                    }
                                    other => other,
                                }
                            }
                            UlyssesLocalPlan::LegacyInt8Dense { .. } => {
                                let (w_va, w_bytes) = ws_va.expect("preallocated int8 ws");
                                match cuda.ops().attn_int8_dense_bf16(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    None,
                                    w_va,
                                    w_bytes,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    None,
                                    None,
                                    stream,
                                ) {
                                    Err(Error::Unsupported(reason)) => {
                                        static WARN_INT8_ULYSSES_LEGACY_FWD: Once = Once::new();
                                        record_int8_attn_fallback(
                                            d,
                                            arch,
                                            &reason,
                                            &WARN_INT8_ULYSSES_LEGACY_FWD,
                                        );
                                        run_dense()
                                    }
                                    other => other,
                                }
                            }
                            UlyssesLocalPlan::SolAttnFwd {
                                mode,
                                prefix_clamped,
                                prefix_plan,
                                ..
                            } => {
                                let (w_va, w_bytes) = ws_va.expect("preallocated sol ws");
                                cuda.ops().attn_fwd(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    None,
                                    None,
                                    None,
                                    w_va,
                                    w_bytes,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    mode,
                                    prefix_plan.q_start_row,
                                    prefix_plan.sink_q_tokens,
                                    prefix_plan.sink_k_tokens,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    policy.tau,
                                    stream,
                                )?;
                                if prefix_plan.needs_exact_prefix_pass && prefix_clamped > 0 {
                                    if pref_kernel == Some(SdpaKernelChoice::FlashAttentionFp16Acc) {
                                        cuda.ops().flash_sdpa_bf16_fp16acc(
                                            q_va,
                                            k_va,
                                            v_va,
                                            out_va,
                                            1,
                                            h_local as i32,
                                            prefix_clamped as i32,
                                            global_seq_kv as i32,
                                            d as i32,
                                            stride,
                                            stride,
                                            stride,
                                            stride,
                                            scale,
                                            stream,
                                        )?;
                                    } else if pref_kernel == Some(SdpaKernelChoice::CudnnSdpa) {
                                        cuda.ops().cudnn_sdpa_bf16_with_workspace(
                                            q_va,
                                            k_va,
                                            v_va,
                                            out_va,
                                            1,
                                            h_local as i32,
                                            prefix_clamped as i32,
                                            global_seq_kv as i32,
                                            d as i32,
                                            stride,
                                            stride,
                                            stride,
                                            stride,
                                            scale,
                                            Some(cuda.cublas_workspace()),
                                            stream,
                                        )?;
                                    } else if pref_kernel == Some(SdpaKernelChoice::FlashAttentionD128) {
                                        cuda.ops().flash_sdpa_bf16(
                                            q_va,
                                            k_va,
                                            v_va,
                                            out_va,
                                            1,
                                            h_local as i32,
                                            prefix_clamped as i32,
                                            global_seq_kv as i32,
                                            d as i32,
                                            stride,
                                            stride,
                                            stride,
                                            stride,
                                            scale,
                                            stream,
                                        )?;
                                    } else if pref_kernel == Some(SdpaKernelChoice::FlashAttentionBf16) { cuda.ops().flash_sdpa_bf16_scalar(q_va, k_va, v_va, out_va, 1, h_local as i32, prefix_clamped as i32, global_seq_kv as i32, d as i32, stride, stride, stride, stride, scale, stream)?;
                                    } else { return Err(Error::Unsupported(format!("Ulysses protected-prefix SDPA cannot execute `{}`", pref_kernel.map_or("none", SdpaKernelChoice::as_str)))); }
                                }
                                Ok(())
                            }
                            UlyssesLocalPlan::LegacySolInt8 { prefix_clamped, .. } => {
                                let (w_va, w_bytes) = ws_va.expect("preallocated legacy sol ws");
                                cuda.ops().attn_sol_bf16(
                                    q_va,
                                    k_va,
                                    v_va,
                                    out_va,
                                    None,
                                    w_va,
                                    w_bytes,
                                    1,
                                    h_local as i32,
                                    global_seq_q as i32,
                                    global_seq_kv as i32,
                                    d as i32,
                                    stride,
                                    stride,
                                    stride,
                                    stride,
                                    scale,
                                    policy.tau,
                                    0,
                                    prefix_clamped as i32,
                                    None,
                                    None,
                                    stream,
                                )?;
                                if prefix_clamped > 0 {
                                    if pref_kernel == Some(SdpaKernelChoice::FlashAttentionFp16Acc) {
                                        cuda.ops().flash_sdpa_bf16_fp16acc(
                                            q_va,
                                            k_va,
                                            v_va,
                                            out_va,
                                            1,
                                            h_local as i32,
                                            prefix_clamped as i32,
                                            global_seq_kv as i32,
                                            d as i32,
                                            stride,
                                            stride,
                                            stride,
                                            stride,
                                            scale,
                                            stream,
                                        )?;
                                    } else if pref_kernel == Some(SdpaKernelChoice::CudnnSdpa) {
                                        cuda.ops().cudnn_sdpa_bf16_with_workspace(
                                            q_va,
                                            k_va,
                                            v_va,
                                            out_va,
                                            1,
                                            h_local as i32,
                                            prefix_clamped as i32,
                                            global_seq_kv as i32,
                                            d as i32,
                                            stride,
                                            stride,
                                            stride,
                                            stride,
                                            scale,
                                            Some(cuda.cublas_workspace()),
                                            stream,
                                        )?;
                                    } else if pref_kernel == Some(SdpaKernelChoice::FlashAttentionD128) {
                                        cuda.ops().flash_sdpa_bf16(
                                            q_va,
                                            k_va,
                                            v_va,
                                            out_va,
                                            1,
                                            h_local as i32,
                                            prefix_clamped as i32,
                                            global_seq_kv as i32,
                                            d as i32,
                                            stride,
                                            stride,
                                            stride,
                                            stride,
                                            scale,
                                            stream,
                                        )?;
                                    } else if pref_kernel == Some(SdpaKernelChoice::FlashAttentionBf16) { cuda.ops().flash_sdpa_bf16_scalar(q_va, k_va, v_va, out_va, 1, h_local as i32, prefix_clamped as i32, global_seq_kv as i32, d as i32, stride, stride, stride, stride, scale, stream)?;
                                    } else { return Err(Error::Unsupported(format!("Ulysses protected-prefix SDPA cannot execute `{}`", pref_kernel.map_or("none", SdpaKernelChoice::as_str)))); }
                                }
                                Ok(())
                            }
                            UlyssesLocalPlan::Dense => run_dense(),
                        }
                    },
                )
            })?;
            if let Some(gate) = spec.head_gate {
                let g_c = contiguous(ctx, gate)?;
                cuda.ops().attn_head_gate_bf16(
                    cuda.resolve_va(&out_target)?,
                    cuda.resolve_va(&g_c)?,
                    (b * s_q) as i64,
                    h_q as i32,
                    d as i32,
                    cuda.compute_stream(),
                )?;
            }
            if needs_copy_back {
                copy_tensor_into(ctx, &out_target, out)?;
            }
            return Ok(());
        }

        if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(Error::Config(format!(
                "CUDA GQA requires heads ({h_q}) to be a positive multiple of kv_heads ({h_kv})"
            )));
        }
        if spec.causal && d > 256 {
            return Err(Error::Unsupported(
                "CUDA causal SDPA requires cuDNN 9 bottom-right causal SDPA support (head_dim <= 256)".into(),
            ));
        }

        // Large head_dim (e.g. SDXL VAE head_dim=512) requires contiguous Q/K/V/O buffers.
        let need_contiguous_out = d > 256 || spec.head_gate.is_some();
        let (mut out_target, needs_copy_back) = if !need_contiguous_out || out.is_contiguous() {
            (out.clone(), false)
        } else {
            (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
        };

        let policy = ctx.attn_policy();
        let eff_prefix = if spec.protected_prefix_tokens > 0 {
            spec.protected_prefix_tokens
        } else {
            policy.protected_prefix
        };
        // Use `min(eff_q, eff_k)` for automatic sequence-length thresholding so tiny text/cross-attn
        // sequences (e.g. Fibo-2 sparse text injection `s_q=4096, s_k=128`) stay exact 16-bit
        // cuDNN while self-attention (`s_q == s_k`), static-prefix attention (`s_q <= s_k`), and
        // query-chunked striped self-attention (`s_q = q_chunk`, `s_k = global_seq`,
        // `global_seq_len = Some(global_seq)`) engage the global-length policy cleanly.
        let eff_tokens = effective_policy_tokens(spec, s_q, s_k);
        let resolved_backend = policy.effective_backend_with_dense(
            ctx.engine().arch(),
            spec.layer_idx,
            spec.step_idx,
            spec.total_steps,
            eff_tokens,
            eff_prefix,
            spec.is_exact_layer,
            spec.is_dense_layer,
        )?;
        if policy.backend.is_lossy()
            && (spec.is_exact_layer || policy.outlier_layers.contains(&spec.layer_idx))
        {
            crate::v1::telemetry::inc_attn_exact_layer_override();
        }
        // Ensure this thread has the engine's CUDA primary context bound before any cuDNN 9
        // runtime/driver call (multi-lane warm reuse can execute on a fresh OS thread).
        ctx.engine().bind_current_thread_context()?;
        let sdpa_desc = SdpaKernelDesc {
            b: b as i32,
            sq: s_q as i32,
            sk: s_k as i32,
            hq: h_q as i32,
            hkv: h_kv as i32,
            d: d as i32,
            causal: spec.causal,
            has_bias: false,
            dtype: DType::Bf16,
            backend: resolved_backend,
            arch: ctx.engine().arch(),
            aligned_16b: sdpa_tensors_aligned_16b(q, k, v, &out_target, false),
            strides: sdpa_tensor_strides(q, k, v, &out_target, false),
            bias_dims: None,
            bias_dtype: None,
        };
        let sdpa_caps = ctx.engine().cuda_sdpa_caps();
        let selected_kernel = ctx.resolve_cuda_sdpa_kernel(&sdpa_desc, &sdpa_caps)?;
        let mut ran_native_gqa = false;
        if selected_kernel.kernel == SdpaKernelChoice::CudnnSdpaGqa {
            let q_va = cuda.resolve_va(q)?;
            let k_va = cuda.resolve_va(k)?;
            let v_va = cuda.resolve_va(v)?;
            let out_va = cuda.resolve_va(&out_target)?;
            ran_native_gqa = cuda.ops().try_cudnn_gqa_sdpa_bf16(
                cuda.device(),
                q_va,
                k_va,
                v_va,
                out_va,
                b as i32,
                h_q as i32,
                h_kv as i32,
                s_q as i32,
                s_k as i32,
                d as i32,
                q.strides()[0] as i64,
                q.strides()[1] as i64,
                k.strides()[0] as i64,
                k.strides()[1] as i64,
                v.strides()[0] as i64,
                v.strides()[1] as i64,
                out_target.strides()[0] as i64,
                out_target.strides()[1] as i64,
                scale,
                spec.causal,
                ctx.is_capturing(),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
        }

        // Compact GQA INT8 dense attention (`cr-390` + `cr-383`): dispatch `h_q : h_kv` directly to
        // `comfy-kitchen` SageAttention INT8 (`D ∈ {64, 128, 256}`) before allocating and repeating K/V.
        if !ran_native_gqa
            && selected_kernel.kernel == SdpaKernelChoice::CkSageInt8Gqa
            && q.strides()[1] >= h_q * d
            && k.strides()[1] >= h_kv * d
            && v.strides()[1] >= h_kv * d
            && out_target.strides()[1] >= h_q * d
            && (b == 1
                || (q.strides()[0] == s_q * q.strides()[1]
                    && k.strides()[0] == s_k * k.strides()[1]
                    && v.strides()[0] == s_k * v.strides()[1]
                    && out_target.strides()[0] == s_q * out_target.strides()[1]))
            && let (Ok(b_i), Ok(hq_i), Ok(hkv_i), Ok(sq_i), Ok(sk_i), Ok(d_i)) = (
                i32::try_from(b),
                i32::try_from(h_q),
                i32::try_from(h_kv),
                i32::try_from(s_q),
                i32::try_from(s_k),
                i32::try_from(d),
            )
        {
            let q_stride = q.strides()[1] as i64;
            let k_stride = k.strides()[1] as i64;
            let v_stride = v.strides()[1] as i64;
            let o_stride = out_target.strides()[1] as i64;
            if let Some(ws_bytes) = cuda
                .ops()
                .try_ck_sage_int8_workspace_bytes(b_i, hq_i, hkv_i, sq_i, sk_i, d_i)?
            {
                ran_native_gqa = ctx.scope(|ws_ctx| {
                    // Allocate workspace strictly BEFORE resolving any CUDA VA.
                    let ws = ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                    cuda.ops().try_ck_sage_int8_bf16(
                        cuda.resolve_va(q)?,
                        cuda.resolve_va(k)?,
                        cuda.resolve_va(v)?,
                        cuda.resolve_va(&out_target)?,
                        cuda.resolve_va(&ws)?,
                        ws_bytes,
                        b_i,
                        hq_i,
                        hkv_i,
                        sq_i,
                        sk_i,
                        d_i,
                        0,
                        q_stride,
                        k_stride,
                        v_stride,
                        o_stride,
                        scale,
                        cuda.compute_stream(),
                    )
                })?;
            }
        }

        if !ran_native_gqa {
                        let effective_kernel = if selected_kernel.kernel == SdpaKernelChoice::CudnnSdpaGqa {
                selected_kernel
                    .fallback
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "cuDNN GQA SDPA declined shape (B={b}, H_q={h_q}, H_kv={h_kv}, S_q={s_q}, S_k={s_k}, D={d}, causal={}) and no native CUDA fallback exists",
                            spec.causal
                        ))
                    })?
                    .kernel
            } else {
                selected_kernel.kernel
            };
            // Transparent fallback when GQA could not use native cuDNN 9 GQA (e.g. Fa2 forced,
            // d > 256, unaligned strides, or cuDNN 9 absent/declined): expand K/V to `h_q` heads.
            let (k_mha, v_mha): (Tensor, Tensor) = if h_kv != h_q {
                (
                    expand_gqa_kv_tensor(ctx, k, h_q)?,
                    expand_gqa_kv_tensor(ctx, v, h_q)?,
                )
            } else {
                (k.clone(), v.clone())
            };
            let o_stride = out_target.strides()[1] as i64;

            if spec.causal {
                ensure_causal_sdpa_batch_stride_ok("BF16", b, s_q, s_k, q, &k_mha, &v_mha, &out_target)?;
                let out_va = cuda.resolve_va(&out_target)?;
                let q_va = cuda.resolve_va(q)?;
                let k_va = cuda.resolve_va(&k_mha)?;
                let v_va = cuda.resolve_va(&v_mha)?;
                let q_stride = q.strides()[1] as i64;
                let k_stride = k_mha.strides()[1] as i64;
                let v_stride = v_mha.strides()[1] as i64;
                match effective_kernel {
                    SdpaKernelChoice::CudnnSdpaCausal => {
                        cuda.ops().cudnn_sdpa_causal_bf16_with_workspace(
                            q_va,
                            k_va,
                            v_va,
                            out_va,
                            b as i32,
                            h_q as i32,
                            s_q as i32,
                            s_k as i32,
                            d as i32,
                            q_stride,
                            k_stride,
                            v_stride,
                            o_stride,
                            scale,
                            Some(cuda.cublas_workspace()),
                            cuda.compute_stream(),
                        )?;
                    }
                    SdpaKernelChoice::FlashAttentionD128Causal => {
                        cuda.ops().flash_sdpa_d128_causal(
                            q_va,
                            k_va,
                            v_va,
                            out_va,
                            b as i32,
                            h_q as i32,
                            s_q as i32,
                            s_k as i32,
                            d as i32,
                            q_stride,
                            k_stride,
                            v_stride,
                            o_stride,
                            scale,
                            cuda.compute_stream(),
                        )?;
                    }
                    other => {
                        return Err(Error::Unsupported(format!(
                            "CUDA causal BF16 SDPA cannot execute selected kernel `{}` (B={b}, H={h_q}, S_q={s_q}, S_k={s_k}, D={d})",
                            other.as_str()
                        )));
                    }
                }
            } else if d > 256 {
                match effective_kernel {
                    SdpaKernelChoice::TiledSingleHeadD512 => {
                        tiled_single_head_sdpa_bf16_scaled(
                            ctx,
                            q,
                            &k_mha,
                            &v_mha,
                            &mut out_target,
                            2048,
                            scale,
                        )?;
                        crate::v1::telemetry::inc_attn_tiled_single_head();
                    }
                    SdpaKernelChoice::FlashAttentionD512 => {
                        let q_c = contiguous(ctx, q)?;
                        let k_c = contiguous(ctx, &k_mha)?;
                        let v_c = contiguous(ctx, &v_mha)?;
                        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                            Error::Kernel(format!(
                                "CUDA Attention head_dim={d} (>256) requires strassen_conv_vae bundle"
                            ))
                        })?;
                        conv_ops.flash_sdpa_bf16(
                            cuda.resolve_va(&q_c)?,
                            cuda.resolve_va(&k_c)?,
                            cuda.resolve_va(&v_c)?,
                            cuda.resolve_va(&out_target)?,
                            b,
                            h_q,
                            s_q,
                            s_k,
                            d,
                            scale,
                            cuda.compute_stream(),
                        )?;
                        crate::v1::telemetry::inc_attn_conv_vae_sdpa();
                    }
                    other => {
                        return Err(Error::Unsupported(format!(
                            "CUDA d={d} (>256) SDPA cannot execute selected kernel `{}`",
                            other.as_str()
                        )));
                    }
                }
            } else {
                // Never hold resolved device VAs across `ws_ctx.alloc` or any scratch allocation:
                // if the backing raw scratch slab grows (`cuMemAlloc` + `cuMemFree`), previously
                // resolved VAs become dangling GPU pointers (`Xid 31`). Resolve `(q, k, v, out)`
                // strictly after all allocations inside each backend launch site.
                let q_stride = q.strides()[1] as i64;
                let k_stride = k_mha.strides()[1] as i64;
                let v_stride = v_mha.strides()[1] as i64;

                let mut dispatched_cat_b = false;
                let cat_b_selected = effective_kernel.uses_sidecar_attn_workspace();
                let cat_b_dim_ok = match resolved_backend {
                    AttentionBackend::Int8Mma => matches!(d, 64 | 128 | 256),
                    _ => d == 128,
                };
                let cat_b_batch_stride_ok = b == 1
                    || (q.strides()[0] == s_q * q.strides()[1]
                        && k_mha.strides()[0] == s_k * k_mha.strides()[1]
                        && v_mha.strides()[0] == s_k * v_mha.strides()[1]
                        && out_target.strides()[0] == s_q * out_target.strides()[1]);
                if !cat_b_selected && policy.explicit_backend && is_cat_b_backend(resolved_backend) { return Err(Error::Unsupported(format!("explicit --attention-kernel {} unsupported on {:?} (B={b}, H_q={h_q}, S_q={s_q}, S_k={s_k}, D={d}) or sidecar symbol missing", resolved_backend.as_str(), ctx.engine().arch()))); }
                if cat_b_selected && cat_b_dim_ok && cat_b_batch_stride_ok && b > 0 && s_q > 0 && s_k > 0 {
                    use crate::kernels::abi::StrassenAttnDesc;
                    let arch = ctx.engine().arch();
                    match resolved_backend {
                        AttentionBackend::Int8Mma => {
                            if cuda.ops().has_attn_fwd() {
                                match cuda.ops().attn_workspace_bytes(
                                    b as i32,
                                    h_q as i32,
                                    s_q as i32,
                                    s_k as i32,
                                    d as i32,
                                    StrassenAttnDesc::MODE_INT8_DENSE,
                                ) {
                                    Ok(ws_bytes) => {
                                        dispatched_cat_b = ctx.scope(|ws_ctx| {
                                            let ws =
                                                ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                                            match cuda.ops().attn_fwd(
                                                cuda.resolve_va(q)?,
                                                cuda.resolve_va(&k_mha)?,
                                                cuda.resolve_va(&v_mha)?,
                                                cuda.resolve_va(&out_target)?,
                                                None,
                                                None,
                                                None,
                                                cuda.resolve_va(&ws)?,
                                                ws_bytes,
                                                b as i32,
                                                h_q as i32,
                                                s_q as i32,
                                                s_k as i32,
                                                d as i32,
                                                StrassenAttnDesc::MODE_INT8_DENSE,
                                                0,
                                                0,
                                                0,
                                                q_stride,
                                                k_stride,
                                                v_stride,
                                                o_stride,
                                                scale,
                                                0.0,
                                                cuda.compute_stream(),
                                            ) {
                                                Ok(()) => Ok(true),
                                                Err(Error::Unsupported(reason)) => {
                                                    static WARN_INT8_FWD_FALLBACK: Once =
                                                        Once::new();
                                                    record_int8_attn_fallback(
                                                        d,
                                                        arch,
                                                        &reason,
                                                        &WARN_INT8_FWD_FALLBACK,
                                                    );
                                                    Ok(false)
                                                }
                                                Err(e) => Err(e),
                                            }
                                        })?;
                                    }
                                    Err(Error::Unsupported(reason)) => {
                                        static WARN_INT8_WS_FALLBACK: Once = Once::new();
                                        record_int8_attn_fallback(
                                            d,
                                            arch,
                                            &reason,
                                            &WARN_INT8_WS_FALLBACK,
                                        );
                                    }
                                    Err(e) => return Err(e),
                                }
                            } else if cuda.ops().has_int8_attn() {
                                match cuda.ops().attn_sol_workspace_bytes(
                                    b as i32,
                                    h_q as i32,
                                    s_q as i32,
                                    s_k as i32,
                                    d as i32,
                                    false,
                                    false,
                                ) {
                                    Ok(ws_bytes) => {
                                        dispatched_cat_b = ctx.scope(|ws_ctx| {
                                            let ws =
                                                ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                                            match cuda.ops().attn_int8_dense_bf16(
                                                cuda.resolve_va(q)?,
                                                cuda.resolve_va(&k_mha)?,
                                                cuda.resolve_va(&v_mha)?,
                                                cuda.resolve_va(&out_target)?,
                                                None,
                                                cuda.resolve_va(&ws)?,
                                                ws_bytes,
                                                b as i32,
                                                h_q as i32,
                                                s_q as i32,
                                                s_k as i32,
                                                d as i32,
                                                q_stride,
                                                k_stride,
                                                v_stride,
                                                o_stride,
                                                scale,
                                                None,
                                                None,
                                                cuda.compute_stream(),
                                            ) {
                                                Ok(()) => Ok(true),
                                                Err(Error::Unsupported(reason)) => {
                                                    static WARN_INT8_LEGACY_FWD_FALLBACK: Once =
                                                        Once::new();
                                                    record_int8_attn_fallback(
                                                        d,
                                                        arch,
                                                        &reason,
                                                        &WARN_INT8_LEGACY_FWD_FALLBACK,
                                                    );
                                                    Ok(false)
                                                }
                                                Err(e) => Err(e),
                                            }
                                        })?;
                                    }
                                    Err(Error::Unsupported(reason)) => {
                                        static WARN_INT8_LEGACY_WS_FALLBACK: Once = Once::new();
                                        record_int8_attn_fallback(
                                            d,
                                            arch,
                                            &reason,
                                            &WARN_INT8_LEGACY_WS_FALLBACK,
                                        );
                                    }
                                    Err(e) => return Err(e),
                                }
                            } else {
                                static WARN_MISSING_INT8_ATTN: Once = Once::new();
                                handle_missing_attn_sidecar_symbol(
                                    resolved_backend,
                                    "attention_forward",
                                    arch,
                                    policy.explicit_backend,
                                    &WARN_MISSING_INT8_ATTN,
                                )?;
                            }
                        }
                        AttentionBackend::Int8Fp8Wgmma => {
                            if !arch.spec().has_wgmma {
                                static WARN_SAGE2_NON_SM90: Once = Once::new();
                                handle_unimplemented_attn_backend(
                                    resolved_backend,
                                    "Int8Fp8Wgmma attention requires Hopper sm_90a",
                                    arch,
                                    policy.explicit_backend,
                                    &WARN_SAGE2_NON_SM90,
                                )?;
                            } else if cuda.ops().has_attn_fwd() {
                                let ws_bytes = cuda.ops().attn_workspace_bytes(
                                    b as i32,
                                    h_q as i32,
                                    s_q as i32,
                                    s_k as i32,
                                    d as i32,
                                    StrassenAttnDesc::MODE_SAGE2_FP8,
                                )?;
                                ctx.scope(|ws_ctx| {
                                    let ws = ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                                    cuda.ops().attn_fwd(
                                        cuda.resolve_va(q)?,
                                        cuda.resolve_va(&k_mha)?,
                                        cuda.resolve_va(&v_mha)?,
                                        cuda.resolve_va(&out_target)?,
                                        None,
                                        None,
                                        None,
                                        cuda.resolve_va(&ws)?,
                                        ws_bytes,
                                        b as i32,
                                        h_q as i32,
                                        s_q as i32,
                                        s_k as i32,
                                        d as i32,
                                        StrassenAttnDesc::MODE_SAGE2_FP8,
                                        0,
                                        0,
                                        0,
                                        q_stride,
                                        k_stride,
                                        v_stride,
                                        o_stride,
                                        scale,
                                        0.0,
                                        cuda.compute_stream(),
                                    )
                                })?;
                                dispatched_cat_b = true;
                            } else {
                                static WARN_MISSING_SAGE2_FP8: Once = Once::new();
                                handle_missing_attn_sidecar_symbol(
                                    resolved_backend,
                                    "attention_forward",
                                    arch,
                                    policy.explicit_backend,
                                    &WARN_MISSING_SAGE2_FP8,
                                )?;
                            }
                        }
                        AttentionBackend::Fp8Tcgen05 => {
                            if !arch.spec().has_tcgen05 {
                                static WARN_FP8_DENSE_NON_TCGEN05: Once = Once::new();
                                handle_unimplemented_attn_backend(
                                    resolved_backend,
                                    "Fp8Tcgen05 attention requires Blackwell sm_100a/sm_103a",
                                    arch,
                                    policy.explicit_backend,
                                    &WARN_FP8_DENSE_NON_TCGEN05,
                                )?;
                            } else if cuda.ops().has_attn_fwd() {
                                let ws_bytes = cuda.ops().attn_workspace_bytes(
                                    b as i32,
                                    h_q as i32,
                                    s_q as i32,
                                    s_k as i32,
                                    d as i32,
                                    StrassenAttnDesc::MODE_FP8_DENSE,
                                )?;
                                ctx.scope(|ws_ctx| {
                                    let ws = ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                                    cuda.ops().attn_fwd(
                                        cuda.resolve_va(q)?,
                                        cuda.resolve_va(&k_mha)?,
                                        cuda.resolve_va(&v_mha)?,
                                        cuda.resolve_va(&out_target)?,
                                        None,
                                        None,
                                        None,
                                        cuda.resolve_va(&ws)?,
                                        ws_bytes,
                                        b as i32,
                                        h_q as i32,
                                        s_q as i32,
                                        s_k as i32,
                                        d as i32,
                                        StrassenAttnDesc::MODE_FP8_DENSE,
                                        0,
                                        0,
                                        0,
                                        q_stride,
                                        k_stride,
                                        v_stride,
                                        o_stride,
                                        scale,
                                        0.0,
                                        cuda.compute_stream(),
                                    )
                                })?;
                                dispatched_cat_b = true;
                            } else {
                                static WARN_MISSING_FP8_DENSE: Once = Once::new();
                                handle_missing_attn_sidecar_symbol(
                                    resolved_backend,
                                    "attention_forward",
                                    arch,
                                    policy.explicit_backend,
                                    &WARN_MISSING_FP8_DENSE,
                                )?;
                            }
                        }
                        AttentionBackend::BlockSparseInt8Mma
                        | AttentionBackend::BlockSparseInt8Fp8Wgmma
                        | AttentionBackend::BlockSparseFp8Tcgen05 => {
                            let sol_mode = match resolved_backend {
                                AttentionBackend::BlockSparseInt8Mma => {
                                    if !arch.spec().has_int8_tc {
                                        static WARN_SOL_SM103: Once = Once::new();
                                        handle_unimplemented_attn_backend(
                                            resolved_backend,
                                            "BlockSparseInt8Mma attention is unsupported on sm_103 (no hardware INT8 Tensor Cores)",
                                            arch,
                                            policy.explicit_backend,
                                            &WARN_SOL_SM103,
                                        )?;
                                        None
                                    } else {
                                        Some(StrassenAttnDesc::MODE_SOL_INT8)
                                    }
                                }
                                AttentionBackend::BlockSparseInt8Fp8Wgmma => {
                                    if !arch.spec().has_wgmma {
                                        static WARN_SOL_WGMMA_NON_SM90: Once = Once::new();
                                        handle_unimplemented_attn_backend(
                                            resolved_backend,
                                            "BlockSparseInt8Fp8Wgmma attention requires Hopper sm_90a",
                                            arch,
                                            policy.explicit_backend,
                                            &WARN_SOL_WGMMA_NON_SM90,
                                        )?;
                                        None
                                    } else {
                                        Some(StrassenAttnDesc::MODE_SOL_WGMMA)
                                    }
                                }
                                AttentionBackend::BlockSparseFp8Tcgen05 => {
                                    if !arch.spec().has_tcgen05 {
                                        static WARN_SOL_FP8_NON_TCGEN05: Once = Once::new();
                                        handle_unimplemented_attn_backend(
                                            resolved_backend,
                                            "BlockSparseFp8Tcgen05 attention requires Blackwell sm_100a/sm_103a",
                                            arch,
                                            policy.explicit_backend,
                                            &WARN_SOL_FP8_NON_TCGEN05,
                                        )?;
                                        None
                                    } else {
                                        Some(StrassenAttnDesc::MODE_SOL_FP8)
                                    }
                                }
                                _ => None,
                            };

                            if let Some(mode) = sol_mode
                                && b == 1
                                && s_q == s_k
                            {
                                let prefix_clamped = eff_prefix.min(s_q);
                                let mut launched_sol = false;
                                let mut needs_exact_prefix_pass = prefix_clamped > 0;
                                if cuda.ops().has_attn_fwd() {
                                    let prefix_plan = plan_sol_prefix_launch(
                                        mode,
                                        prefix_clamped,
                                        cuda.ops().sidecar().has_ck_sol_int8_attn(),
                                    );
                                    let ws_bytes = cuda.ops().attn_workspace_bytes(
                                        b as i32,
                                        h_q as i32,
                                        s_q as i32,
                                        s_k as i32,
                                        d as i32,
                                        mode,
                                    )?;
                                    ctx.scope(|ws_ctx| {
                                        let ws = ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                                        cuda.ops().attn_fwd(
                                            cuda.resolve_va(q)?,
                                            cuda.resolve_va(&k_mha)?,
                                            cuda.resolve_va(&v_mha)?,
                                            cuda.resolve_va(&out_target)?,
                                            None,
                                            None,
                                            None,
                                            cuda.resolve_va(&ws)?,
                                            ws_bytes,
                                            b as i32,
                                            h_q as i32,
                                            s_q as i32,
                                            s_k as i32,
                                            d as i32,
                                            mode,
                                            prefix_plan.q_start_row,
                                            prefix_plan.sink_q_tokens,
                                            prefix_plan.sink_k_tokens,
                                            q_stride,
                                            k_stride,
                                            v_stride,
                                            o_stride,
                                            scale,
                                            policy.tau,
                                            cuda.compute_stream(),
                                        )
                                    })?;
                                    needs_exact_prefix_pass = prefix_plan.needs_exact_prefix_pass;
                                    launched_sol = true;
                                } else if mode == StrassenAttnDesc::MODE_SOL_INT8
                                    && cuda.ops().has_sol_attn()
                                {
                                    // Clean fallback for older sidecars exporting only `strassen_attn_sol_bf16`.
                                    let ws_bytes = cuda.ops().attn_sol_workspace_bytes(
                                        b as i32,
                                        h_q as i32,
                                        s_q as i32,
                                        s_k as i32,
                                        d as i32,
                                        true,
                                        false,
                                    )?;
                                    ctx.scope(|ws_ctx| {
                                        let ws = ws_ctx.alloc([ws_bytes.max(256)], DType::U8)?;
                                        cuda.ops().attn_sol_bf16(
                                            cuda.resolve_va(q)?,
                                            cuda.resolve_va(&k_mha)?,
                                            cuda.resolve_va(&v_mha)?,
                                            cuda.resolve_va(&out_target)?,
                                            None,
                                            cuda.resolve_va(&ws)?,
                                            ws_bytes,
                                            b as i32,
                                            h_q as i32,
                                            s_q as i32,
                                            s_k as i32,
                                            d as i32,
                                            q_stride,
                                            k_stride,
                                            v_stride,
                                            o_stride,
                                            scale,
                                            policy.tau,
                                            0,
                                            prefix_clamped as i32,
                                            None,
                                            None,
                                            cuda.compute_stream(),
                                        )
                                    })?;
                                    launched_sol = true;
                                } else {
                                    static WARN_MISSING_SOL_ATTN: Once = Once::new();
                                    handle_missing_attn_sidecar_symbol(
                                        resolved_backend,
                                        "attention_forward",
                                        arch,
                                        policy.explicit_backend,
                                        &WARN_MISSING_SOL_ATTN,
                                    )?;
                                }

                                if launched_sol {
                                    // Compute protected prefix query rows [0..prefix_clamped) with
                                    // exact 16-bit lossless dense attention ONLY when the Sol pass
                                    // did not fuse `sink_q_tokens` in-kernel.
                                    if needs_exact_prefix_pass && prefix_clamped > 0 {
                                        crate::v1::telemetry::inc_attn_prefix_exact();
                                        let pref_desc = SdpaKernelDesc {
                                            sq: prefix_clamped as i32,
                                            hkv: h_q as i32,
                                            backend: policy.exact_backend,
                                            aligned_16b: sdpa_tensors_aligned_16b(q, &k_mha, &v_mha, &out_target, false),
                                            strides: sdpa_tensor_strides(q, &k_mha, &v_mha, &out_target, false),
                                            ..sdpa_desc
                                        };
                                        let pref_kernel = ctx.resolve_cuda_sdpa_kernel(&pref_desc, &sdpa_caps)?.kernel;
                                        let q_va = cuda.resolve_va(q)?;
                                        let k_va = cuda.resolve_va(&k_mha)?;
                                        let v_va = cuda.resolve_va(&v_mha)?;
                                        let out_va = cuda.resolve_va(&out_target)?;
                                        if pref_kernel == SdpaKernelChoice::FlashAttentionFp16Acc {
                                            cuda.ops().flash_sdpa_bf16_fp16acc(
                                                q_va,
                                                k_va,
                                                v_va,
                                                out_va,
                                                b as i32,
                                                h_q as i32,
                                                prefix_clamped as i32,
                                                s_k as i32,
                                                d as i32,
                                                q_stride,
                                                k_stride,
                                                v_stride,
                                                o_stride,
                                                scale,
                                                cuda.compute_stream(),
                                            )?;
                                        } else if pref_kernel == SdpaKernelChoice::CudnnSdpa {
                                            cuda.ops().cudnn_sdpa_bf16_with_workspace(
                                                q_va,
                                                k_va,
                                                v_va,
                                                out_va,
                                                b as i32,
                                                h_q as i32,
                                                prefix_clamped as i32,
                                                s_k as i32,
                                                d as i32,
                                                q_stride,
                                                k_stride,
                                                v_stride,
                                                o_stride,
                                                scale,
                                                Some(cuda.cublas_workspace()),
                                                cuda.compute_stream(),
                                            )?;
                                        } else if pref_kernel == SdpaKernelChoice::FlashAttentionD128 {
                                            cuda.ops().flash_sdpa_bf16(
                                                q_va,
                                                k_va,
                                                v_va,
                                                out_va,
                                                b as i32,
                                                h_q as i32,
                                                prefix_clamped as i32,
                                                s_k as i32,
                                                d as i32,
                                                q_stride,
                                                k_stride,
                                                v_stride,
                                                o_stride,
                                                scale,
                                                cuda.compute_stream(),
                                            )?;
                                        } else if pref_kernel == SdpaKernelChoice::FlashAttentionBf16 { cuda.ops().flash_sdpa_bf16_scalar(q_va, k_va, v_va, out_va, b as i32, h_q as i32, prefix_clamped as i32, s_k as i32, d as i32, q_stride, k_stride, v_stride, o_stride, scale, cuda.compute_stream())?;
                                        } else { return Err(Error::Unsupported(format!("CUDA protected-prefix SDPA cannot execute `{}`", pref_kernel.as_str()))); }
                                    }
                                    dispatched_cat_b = true;
                                }
                            }
                        }
                        AttentionBackend::Auto
                        | AttentionBackend::Cudnn
                        | AttentionBackend::FlashAttention
                        | AttentionBackend::Fp16Accum => {}
                    }
                }

                if !dispatched_cat_b {
                    let arch = ctx.engine().arch();
                    let has_fp16acc = cuda.ops().has_flash_sdpa_bf16_fp16acc();
                    let explicit_fp16acc =
                        policy.explicit_backend && policy.backend == AttentionBackend::Fp16Accum;
                    if resolved_backend == AttentionBackend::Fp16Accum && d == 128 && !has_fp16acc {
                        static WARN_MISSING_FP16ACC: Once = Once::new();
                        handle_missing_attn_sidecar_symbol(
                            resolved_backend,
                            "flash_attention_fp16acc",
                            arch,
                            explicit_fp16acc,
                            &WARN_MISSING_FP16ACC,
                        )?;
                    }
                    let dense_kernel = match effective_kernel {
                        SdpaKernelChoice::FlashAttentionFp16Acc
                            if cat_b_batch_stride_ok && b > 0 && s_q > 0 && s_k > 0 =>
                        {
                            SdpaKernelChoice::FlashAttentionFp16Acc
                        }
                        SdpaKernelChoice::CudnnSdpa
                        | SdpaKernelChoice::FlashAttentionD128
                        | SdpaKernelChoice::FlashAttentionBf16 => effective_kernel,
                        _ => select_cat_b_decline_kernel(&sdpa_desc, &sdpa_caps)
                            .map_err(Error::Unsupported)?
                            .kernel,
                    };
                    let q_va = cuda.resolve_va(q)?;
                    let k_va = cuda.resolve_va(&k_mha)?;
                    let v_va = cuda.resolve_va(&v_mha)?;
                    let out_va = cuda.resolve_va(&out_target)?;
                    match dense_kernel {
                        SdpaKernelChoice::FlashAttentionFp16Acc => {
                            cuda.ops().flash_sdpa_bf16_fp16acc(
                                q_va,
                                k_va,
                                v_va,
                                out_va,
                                b as i32,
                                h_q as i32,
                                s_q as i32,
                                s_k as i32,
                                d as i32,
                                q_stride,
                                k_stride,
                                v_stride,
                                o_stride,
                                scale,
                                cuda.compute_stream(),
                            )?;
                        }
                        SdpaKernelChoice::CudnnSdpa => {
                            cuda.ops().cudnn_sdpa_bf16_with_workspace(
                                q_va,
                                k_va,
                                v_va,
                                out_va,
                                b as i32,
                                h_q as i32,
                                s_q as i32,
                                s_k as i32,
                                d as i32,
                                q_stride,
                                k_stride,
                                v_stride,
                                o_stride,
                                scale,
                                Some(cuda.cublas_workspace()),
                                cuda.compute_stream(),
                            )?;
                        }
                        SdpaKernelChoice::FlashAttentionBf16 => {
                            cuda.ops().flash_sdpa_bf16_scalar(
                                q_va,
                                k_va,
                                v_va,
                                out_va,
                                b as i32,
                                h_q as i32,
                                s_q as i32,
                                s_k as i32,
                                d as i32,
                                q_stride,
                                k_stride,
                                v_stride,
                                o_stride,
                                scale,
                                cuda.compute_stream(),
                            )?;
                        }
                        _ => {
                            cuda.ops().flash_sdpa_bf16(
                                q_va,
                                k_va,
                                v_va,
                                out_va,
                                b as i32,
                                h_q as i32,
                                s_q as i32,
                                s_k as i32,
                                d as i32,
                                q_stride,
                                k_stride,
                                v_stride,
                                o_stride,
                                scale,
                                cuda.compute_stream(),
                            )?;
                        }
                    }
                }
            }
        }

        if let Some(gate) = spec.head_gate {
            let g_c = contiguous(ctx, gate)?;
            cuda.ops().attn_head_gate_bf16(
                cuda.resolve_va(&out_target)?,
                cuda.resolve_va(&g_c)?,
                (b * s_q) as i64,
                h_q as i32,
                d as i32,
                cuda.compute_stream(),
            )?;
        }

        if needs_copy_back {
            copy_tensor_into(ctx, &out_target, out)?;
        }

        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_fp16_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: &AttnSpec<'_>,
        scale: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        let cuda = ctx.engine().cuda_inner()?;
        let (b, s_q, h_q, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (s_k, h_kv) = (k.dim(1)?, k.dim(2)?);
        if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(Error::Config(format!(
                "CUDA FP16 GQA requires heads ({h_q}) to be a positive multiple of kv_heads ({h_kv})"
            )));
        }
        ctx.engine().bind_current_thread_context()?;

        if let Some(bias) = spec.row_bias {
            let (bb, hb, qb, kb) = resolve_row_bias_dims(bias.shape(), b, h_q, s_q, s_k)?;
            let need_contiguous_out = spec.head_gate.is_some();
            let (out_target, needs_copy_back) = if !need_contiguous_out || out.is_contiguous() {
                (out.clone(), false)
            } else {
                (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
            };
            let mut bias_c = contiguous(ctx, bias)?;
            let bias_dims = [
                i32::try_from(bb)
                    .map_err(|_| Error::Config("row_bias batch dim overflows i32".into()))?,
                i32::try_from(hb)
                    .map_err(|_| Error::Config("row_bias head dim overflows i32".into()))?,
                i32::try_from(qb)
                    .map_err(|_| Error::Config("row_bias seq_q dim overflows i32".into()))?,
                i32::try_from(kb)
                    .map_err(|_| Error::Config("row_bias seq_k dim overflows i32".into()))?,
            ];
            let bias_is_f32 = bias_c.dtype() == DType::F32;
            if !bias_is_f32 && bias_c.dtype() != DType::Fp16 { return Err(Error::Config(format!("CUDA FP16 row_bias must be F32 or FP16, got {}", bias_c.dtype()))); }
            check_row_bias_sdpa_plan(ctx, q, k, v, &out_target, spec, b, s_q, s_k, h_q, h_kv, d, DType::Fp16, bias_dims, bias_c.dtype())?;
            let req_align =
                crate::cuda_ffi::cudnn_sdpa_bias_required_alignment(bias_dims[3], bias_is_f32);
            if !cuda.resolve_va(&bias_c)?.is_multiple_of(req_align) {
                let mut aligned = ctx.alloc(bias_c.shape().to_vec(), bias_c.dtype())?;
                copy_tensor_into(ctx, &bias_c, &mut aligned)?;
                bias_c = aligned;
            }
            let bias_key = crate::cuda_ffi::CudnnSdpaBiasKey {
                dims: bias_dims,
                is_f32: bias_is_f32,
            };
            let executed = cuda.ops().try_cudnn_sdpa_f16_ex(
                cuda.device(),
                cuda.resolve_va(q)?,
                cuda.resolve_va(k)?,
                cuda.resolve_va(v)?,
                cuda.resolve_va(&out_target)?,
                b as i32,
                h_q as i32,
                h_kv as i32,
                s_q as i32,
                s_k as i32,
                d as i32,
                q.strides()[0] as i64,
                q.strides()[1] as i64,
                k.strides()[0] as i64,
                k.strides()[1] as i64,
                v.strides()[0] as i64,
                v.strides()[1] as i64,
                out_target.strides()[0] as i64,
                out_target.strides()[1] as i64,
                scale,
                spec.causal,
                Some((cuda.resolve_va(&bias_c)?, bias_key)),
                ctx.is_capturing(),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
            if !executed {
                return Err(Error::Unsupported(format!(
                    "CUDA FP16 Attention with AttnSpec::row_bias {:?} requires cuDNN 9 Composite Flash SDPA support (B={b}, H_q={h_q}, H_kv={h_kv}, S_q={s_q}, S_k={s_k}, D={d}, causal={})",
                    bias.shape(),
                    spec.causal
                )));
            }
            if let Some(gate) = spec.head_gate {
                let g_c = contiguous(ctx, gate)?;
                cuda.ops().attn_head_gate_f16(
                    cuda.resolve_va(&out_target)?,
                    cuda.resolve_va(&g_c)?,
                    (b * s_q) as i64,
                    h_q as i32,
                    d as i32,
                    cuda.compute_stream(),
                )?;
            }
            if needs_copy_back {
                copy_tensor_into(ctx, &out_target, out)?;
            }
            return Ok(());
        }

        if spec.causal && d > 256 {
            return Err(Error::Unsupported(
                "CUDA FP16 causal SDPA requires cuDNN 9 bottom-right causal SDPA support (head_dim <= 256)"
                    .into(),
            ));
        }

        let policy = ctx.attn_policy();
        let eff_prefix = if spec.protected_prefix_tokens > 0 {
            spec.protected_prefix_tokens
        } else {
            policy.protected_prefix
        };
        let resolved_backend = policy.effective_backend_with_dense(
            ctx.engine().arch(),
            spec.layer_idx,
            spec.step_idx,
            spec.total_steps,
            effective_policy_tokens(spec, s_q, s_k),
            eff_prefix,
            spec.is_exact_layer,
            spec.is_dense_layer,
        )?;
        let sdpa_desc = SdpaKernelDesc {
            b: b as i32,
            sq: s_q as i32,
            sk: s_k as i32,
            hq: h_q as i32,
            hkv: h_kv as i32,
            d: d as i32,
            causal: spec.causal,
            has_bias: false,
            dtype: DType::Fp16,
            backend: resolved_backend,
            arch: ctx.engine().arch(),
            aligned_16b: sdpa_tensors_aligned_16b(q, k, v, out, d > 256 || spec.head_gate.is_some()),
            strides: sdpa_tensor_strides(q, k, v, out, d > 256 || spec.head_gate.is_some()),
            bias_dims: None,
            bias_dtype: None,
        };
        let sdpa_caps = ctx.engine().cuda_sdpa_caps();
        let selected_kernel = ctx.resolve_cuda_sdpa_kernel(&sdpa_desc, &sdpa_caps)?;

        let need_contiguous_out = d > 256 || spec.head_gate.is_some();
        let (mut out_target, needs_copy_back) = if !need_contiguous_out || out.is_contiguous() {
            (out.clone(), false)
        } else {
            (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
        };

        let mut ran_native_gqa = false;
        if selected_kernel.kernel == SdpaKernelChoice::CudnnSdpaGqa {
            ran_native_gqa = cuda.ops().try_cudnn_gqa_sdpa_f16(
                cuda.device(),
                cuda.resolve_va(q)?,
                cuda.resolve_va(k)?,
                cuda.resolve_va(v)?,
                cuda.resolve_va(&out_target)?,
                b as i32,
                h_q as i32,
                h_kv as i32,
                s_q as i32,
                s_k as i32,
                d as i32,
                q.strides()[0] as i64,
                q.strides()[1] as i64,
                k.strides()[0] as i64,
                k.strides()[1] as i64,
                v.strides()[0] as i64,
                v.strides()[1] as i64,
                out_target.strides()[0] as i64,
                out_target.strides()[1] as i64,
                scale,
                spec.causal,
                ctx.is_capturing(),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
        }

        if !ran_native_gqa {
                        let effective_kernel = if selected_kernel.kernel == SdpaKernelChoice::CudnnSdpaGqa {
                selected_kernel
                    .fallback
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "cuDNN FP16 GQA SDPA declined shape (B={b}, H_q={h_q}, H_kv={h_kv}, S_q={s_q}, S_k={s_k}, D={d}, causal={}) and no native CUDA fallback exists",
                            spec.causal
                        ))
                    })?
                    .kernel
            } else {
                selected_kernel.kernel
            };
            let (k_mha, v_mha): (Tensor, Tensor) = if h_kv != h_q {
                (
                    expand_gqa_kv_tensor(ctx, k, h_q)?,
                    expand_gqa_kv_tensor(ctx, v, h_q)?,
                )
            } else {
                (k.clone(), v.clone())
            };
            let o_stride = out_target.strides()[1] as i64;

            match effective_kernel {
                SdpaKernelChoice::CudnnSdpaCausal => {
                    ensure_causal_sdpa_batch_stride_ok("FP16", b, s_q, s_k, q, &k_mha, &v_mha, &out_target)?;
                    cuda.ops().cudnn_sdpa_causal_f16_with_workspace(
                        cuda.resolve_va(q)?,
                        cuda.resolve_va(&k_mha)?,
                        cuda.resolve_va(&v_mha)?,
                        cuda.resolve_va(&out_target)?,
                        b as i32,
                        h_q as i32,
                        s_q as i32,
                        s_k as i32,
                        d as i32,
                        q.strides()[1] as i64,
                        k_mha.strides()[1] as i64,
                        v_mha.strides()[1] as i64,
                        o_stride,
                        scale,
                        Some(cuda.cublas_workspace()),
                        cuda.compute_stream(),
                    )?;
                }
                SdpaKernelChoice::TiledSingleHeadD512 => {
                    tiled_single_head_sdpa_bf16_scaled(
                        ctx,
                        q,
                        &k_mha,
                        &v_mha,
                        &mut out_target,
                        2048,
                        scale,
                    )?;
                    crate::v1::telemetry::inc_attn_tiled_single_head();
                }
                SdpaKernelChoice::FlashAttentionD512 => {
                    let q_c = contiguous(ctx, q)?;
                    let k_c = contiguous(ctx, &k_mha)?;
                    let v_c = contiguous(ctx, &v_mha)?;
                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                        Error::Kernel(format!(
                            "CUDA FP16 Attention head_dim={d} (>256) requires strassen_conv_vae bundle"
                        ))
                    })?;
                    conv_ops.flash_sdpa_f16(
                        cuda.resolve_va(&q_c)?,
                        cuda.resolve_va(&k_c)?,
                        cuda.resolve_va(&v_c)?,
                        cuda.resolve_va(&out_target)?,
                        b,
                        h_q,
                        s_q,
                        s_k,
                        d,
                        scale,
                        cuda.compute_stream(),
                    )?;
                    crate::v1::telemetry::inc_attn_conv_vae_sdpa();
                }
                SdpaKernelChoice::CudnnSdpa => {
                    cuda.ops().cudnn_sdpa_f16_with_workspace(
                        cuda.resolve_va(q)?,
                        cuda.resolve_va(&k_mha)?,
                        cuda.resolve_va(&v_mha)?,
                        cuda.resolve_va(&out_target)?,
                        b as i32,
                        h_q as i32,
                        s_q as i32,
                        s_k as i32,
                        d as i32,
                        q.strides()[1] as i64,
                        k_mha.strides()[1] as i64,
                        v_mha.strides()[1] as i64,
                        o_stride,
                        scale,
                        Some(cuda.cublas_workspace()),
                        cuda.compute_stream(),
                    )?;
                }
                SdpaKernelChoice::FlashAttentionF16 => {
                    cuda.ops().flash_sdpa_f16_scalar(
                        cuda.resolve_va(q)?,
                        cuda.resolve_va(&k_mha)?,
                        cuda.resolve_va(&v_mha)?,
                        cuda.resolve_va(&out_target)?,
                        b as i32,
                        h_q as i32,
                        s_q as i32,
                        s_k as i32,
                        d as i32,
                        q.strides()[1] as i64,
                        k_mha.strides()[1] as i64,
                        v_mha.strides()[1] as i64,
                        o_stride,
                        scale,
                        cuda.compute_stream(),
                    )?;
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "CUDA FP16 SDPA cannot execute selected kernel `{}`",
                        other.as_str()
                    )));
                }
            }
        }

        if let Some(gate) = spec.head_gate {
            let g_c = contiguous(ctx, gate)?;
            cuda.ops().attn_head_gate_f16(
                cuda.resolve_va(&out_target)?,
                cuda.resolve_va(&g_c)?,
                (b * s_q) as i64,
                h_q as i32,
                d as i32,
                cuda.compute_stream(),
            )?;
        }

        if needs_copy_back {
            copy_tensor_into(ctx, &out_target, out)?;
        }

        Ok(())
    }
}

fn copy_tensor_into(ctx: &StepCtx, src: &Tensor, dst: &mut Tensor) -> Result<()> {
    src.validate_live()?;
    dst.validate_live()?;
    if src.shape() != dst.shape() || src.dtype() != dst.dtype() {
        return Err(Error::Config(format!(
            "KV cache copy mismatch: src={:?} ({}), dst={:?} ({})",
            src.shape(),
            src.dtype(),
            dst.shape(),
            dst.dtype()
        )));
    }
    ctx.note_op_writes(&[dst]);
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let src_c = contiguous(ctx, src)?;
        let cuda = ctx.engine().cuda_inner()?;
        let src_va = cuda.resolve_va(&src_c)?;
        let dst_va = cuda.resolve_va(dst)?;
        if dst.is_contiguous() {
            return cuda.dtod_async(dst_va, src_va, src_c.byte_len());
        }
        // Strided 4D `[B, S, H, D]` destination (e.g. `B > 1` KV-cache append along axis 1 OR
        // strided QKV slice along axis 1): copy via lock-free 2D strided D2D!
        if dst.ndim() == 4
            && dst.strides()[3] == 1
            && (dst.shape()[2] <= 1 || dst.strides()[2] == dst.shape()[3])
        {
            let eb = dst.dtype().byte_size();
            let (b, s, h, d) = (dst.shape()[0], dst.shape()[1], dst.shape()[2], dst.shape()[3]);
            // Case A: packed `[S, H, D]` per batch (e.g. `k_cache.narrow(1, write_offset, s_k)` with B > 1).
            if s <= 1 || dst.strides()[1] == h * d {
                let width_bytes = s * h * d * eb;
                let dst_pitch = dst.strides()[0] * eb;
                return cuda.memcpy_2d_dtod_async(
                    dst_va,
                    dst_pitch,
                    0,
                    src_va,
                    width_bytes,
                    0,
                    width_bytes,
                    b,
                );
            }
            // Case B: strided per-token `[H, D]` (e.g. fused QKV projection slice).
            let width_bytes = h * d * eb;
            let dst_pitch = dst.strides()[1] * eb;
            for bi in 0..b {
                let b_src = src_va + (bi * s * width_bytes) as u64;
                let b_dst = dst_va + (bi * dst.strides()[0] * eb) as u64;
                cuda.memcpy_2d_dtod_async(
                    b_dst,
                    dst_pitch,
                    0,
                    b_src,
                    width_bytes,
                    0,
                    width_bytes,
                    s,
                )?;
            }
            return Ok(());
        }
        return Err(Error::Config(format!(
            "CUDA copy_tensor_into unsupported non-contiguous destination shape={:?} strides={:?}",
            dst.shape(),
            dst.strides()
        )));
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        return crate::v1::nn::ops::copy_into(ctx, src, dst);
    }

    let vals = ctx.engine().read_tensor_f32_cpu(src)?;
    ctx.engine().write_tensor_f32_cpu(dst, &vals)
}

/// Validate and normalize an additive attention `row_bias` shape to broadcastable 4D `(B_b, H_b, S_q_b, S_k)`.
fn resolve_row_bias_dims(
    shape: &[usize],
    b: usize,
    h_q: usize,
    s_q: usize,
    s_k: usize,
) -> Result<(usize, usize, usize, usize)> {
    let (bb, hb, qb, kb) = match *shape {
        [k] => (1, 1, 1, k),
        [q, k] => (1, 1, q, k),
        [h, q, k] => (1, h, q, k),
        [bi, h, q, k] => (bi, h, q, k),
        _ => {
            return Err(Error::Config(format!(
                "Attention row_bias expects 1D..4D shape broadcastable to [{b}, {h_q}, {s_q}, {s_k}], got {shape:?}"
            )));
        }
    };
    let dim_ok = |actual: usize, target: usize| actual == 1 || actual == target;
    if kb != s_k || !dim_ok(bb, b) || !dim_ok(hb, h_q) || !dim_ok(qb, s_q) {
        return Err(Error::Config(format!(
            "Attention row_bias shape {shape:?} is not broadcastable to [{b}, {h_q}, {s_q}, {s_k}]"
        )));
    }
    Ok((bb, hb, qb, kb))
}

/// Centralized dense BF16 SDPA backend selection (`Cudnn` vs `FlashAttention`), honoring explicit
/// `--attention-kernel` pins (`Cudnn` / `FlashAttention`) and falling back to the per-`SmArch`
/// capability table ([`select_sdpa_backend`]) for `AttentionBackend::Auto` and declined `Fp16Accum`
/// calls (e.g. `head_dim != 128` or missing sidecar symbol).
pub(crate) fn use_cudnn_for_dense_sdpa(
    backend: AttentionBackend,
    arch: crate::kernels::SmArch,
    head_dim: usize,
    has_cudnn_sdpa: bool,
) -> bool {
    match backend {
        AttentionBackend::Cudnn => has_cudnn_sdpa,
        AttentionBackend::FlashAttention => false,
        _ => select_sdpa_backend(arch, head_dim, has_cudnn_sdpa) == SdpaBackend::Cudnn9Flash,
    }
}

/// Centralized consumer GeForce FP16-accum SDPA selection (`sm_86`/`sm_89`/`sm_120`/`sm_121`,
/// `head_dim == 128`, non-causal, unbiased, `AttentionBackend::Fp16Accum`, sidecar symbol present).
///
/// Strictly NEVER selected on datacenter architectures (`sm_80`, `sm_90`, `sm_100`, `sm_103`)
/// where BF16 FP32-accum already runs at 100% full Tensor Core rate.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn should_use_fp16_accum_sdpa(
    arch: crate::kernels::SmArch,
    head_dim: usize,
    causal: bool,
    has_row_bias: bool,
    backend: AttentionBackend,
    has_fp16acc_kernel: bool,
) -> bool {
    has_fp16acc_kernel
        && head_dim == 128
        && !causal
        && !has_row_bias
        && backend == AttentionBackend::Fp16Accum
        && AttentionBackend::supports_fp16_accum(arch)
}

/// Whether CUDA GQA (`h_kv != h_q`) should attempt native cuDNN 9 Composite Flash SDPA directly
/// without allocating and repeating K/V buffers to `h_q` heads.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn should_try_native_cudnn_gqa(
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    seq_q: usize,
    seq_k: usize,
    causal: bool,
    backend: AttentionBackend,
    cudnn_available: bool,
) -> bool {
    cudnn_available
        && h_kv != h_q
        && h_kv > 0
        && h_q.is_multiple_of(h_kv)
        && head_dim <= 256
        && (!causal || seq_q <= seq_k)
        && (matches!(backend, AttentionBackend::Auto | AttentionBackend::Cudnn)
            || (backend == AttentionBackend::Fp16Accum && (causal || head_dim != 128)))
}

/// Exact FP32 CPU reference implementation of Sol block-sparse attention (`B = 1`, non-causal,
/// unmasked MHA `[1, N, H, D]`):
/// - Base block size `B_q = B_k = block_size` (default `64`), ragged tail `length[j] = min(B, N - B*j)`.
/// - Mean-pooled `Q_c[i]`, `K_c[j]`, `V_m[j]` in exact FP32.
/// - Exact FP32 threshold `thresh[i] = mu[i] + tau * sqrt(max(var[i], 0))` in `log2`-logit units.
/// - Routing: `exact[i, j] = (s_c[i, j] > thresh[i]) || (|i - j| <= 1) || (j < ceil(P / B))`.
/// - Protected prefix query rows `qi < P` are computed 100% dense over all keys `0..N`.
/// - Non-prefix query rows `qi >= P` combine exact keys for `exact[i, j]` with approximated
///   block-mean `(K_c[j], V_m[j])` weighted by multiplicity `length[j]` (`+ log2(length[j])`)
///   in the same online-softmax denominator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_cpu_sol_reference(
    q_vals: &[f32],
    k_vals: &[f32],
    v_vals: &[f32],
    gate_vals: Option<&[f32]>,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    tau: f32,
    protected_prefix: usize,
    block_size: usize,
) -> Vec<f32> {
    let mut out_vals = vec![0.0f32; seq_len * heads * head_dim];
    if seq_len == 0 || heads == 0 || head_dim == 0 {
        return out_vals;
    }
    let num_blocks = seq_len.div_ceil(block_size);
    let sink_k_end_blk = protected_prefix.div_ceil(block_size);
    let log2e = std::f32::consts::LOG2_E;
    let scale_log2 = scale * log2e;

    let lengths: Vec<usize> = (0..num_blocks)
        .map(|j| block_size.min(seq_len - j * block_size))
        .collect();

    let mut q_c = vec![0.0f32; num_blocks * head_dim];
    let mut k_c = vec![0.0f32; num_blocks * head_dim];
    let mut v_m = vec![0.0f32; num_blocks * head_dim];
    let mut s_c = vec![0.0f32; num_blocks];
    let mut is_exact = vec![false; num_blocks];

    for h in 0..heads {
        // 1. Mean-pool Q_c, K_c, V_m for this head.
        for blk in 0..num_blocks {
            let start = blk * block_size;
            let len = lengths[blk];
            let inv = 1.0f32 / (len as f32);
            for d in 0..head_dim {
                let mut qs = 0.0f32;
                let mut ks = 0.0f32;
                let mut vs = 0.0f32;
                for t in 0..len {
                    let off = ((start + t) * heads + h) * head_dim + d;
                    qs += q_vals[off];
                    ks += k_vals[off];
                    vs += v_vals[off];
                }
                q_c[blk * head_dim + d] = qs * inv;
                k_c[blk * head_dim + d] = ks * inv;
                v_m[blk * head_dim + d] = vs * inv;
            }
        }

        // 2. Per query block exact threshold & dual-branch attention.
        for qb in 0..num_blocks {
            let q_start = qb * block_size;
            let q_len = lengths[qb];

            // Compute exact block scores s_c[qb, j] in log2 units.
            let mut sum = 0.0f32;
            for j in 0..num_blocks {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_c[qb * head_dim + d] * k_c[j * head_dim + d];
                }
                let val = dot * scale_log2;
                s_c[j] = val;
                sum += val;
            }
            let mu = sum / (num_blocks as f32);
            let mut sq = 0.0f32;
            for &v in &s_c {
                let diff = v - mu;
                sq += diff * diff;
            }
            let var = (sq / (num_blocks as f32)).max(0.0f32);
            let thresh = mu + tau * var.sqrt();

            for j in 0..num_blocks {
                is_exact[j] = s_c[j] > thresh || qb.abs_diff(j) <= 1 || j < sink_k_end_blk;
            }

            for dt in 0..q_len {
                let qi = q_start + dt;
                let q_base = (qi * heads + h) * head_dim;
                let row_is_prefix = qi < protected_prefix;

                // Online softmax in log2 units across exact tokens + approximated unselected blocks.
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];

                for j in 0..num_blocks {
                    if row_is_prefix || is_exact[j] {
                        let k_start = j * block_size;
                        let k_len = lengths[j];
                        for kt in 0..k_len {
                            let ki = k_start + kt;
                            let k_base = (ki * heads + h) * head_dim;
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += q_vals[q_base + d] * k_vals[k_base + d];
                            }
                            let s = dot * scale_log2;
                            let m_new = m.max(s);
                            let alpha = if m.is_finite() { (m - m_new).exp2() } else { 0.0 };
                            let p = (s - m_new).exp2();
                            l = l * alpha + p;
                            for d in 0..head_dim {
                                acc[d] = acc[d] * alpha + p * v_vals[k_base + d];
                            }
                            m = m_new;
                        }
                    } else {
                        // Unselected block: K_c[j], V_m[j] with multiplicity bias +log2(length[j]).
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q_vals[q_base + d] * k_c[j * head_dim + d];
                        }
                        let s = dot * scale_log2 + (lengths[j] as f32).log2();
                        let m_new = m.max(s);
                        let alpha = if m.is_finite() { (m - m_new).exp2() } else { 0.0 };
                        let p = (s - m_new).exp2();
                        l = l * alpha + p;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * alpha + p * v_m[j * head_dim + d];
                        }
                        m = m_new;
                    }
                }

                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                let gate_mult = match gate_vals {
                    Some(gv) => {
                        let logit = gv[qi * heads + h];
                        2.0 / (1.0 + (-logit).exp())
                    }
                    None => 1.0,
                };
                let o_base = (qi * heads + h) * head_dim;
                for d in 0..head_dim {
                    out_vals[o_base + d] = acc[d] * inv_l * gate_mult;
                }
            }
        }
    }

    out_vals
}

/// Expand `[B, S, H_kv, D]` to `[B, S, H_q, D]` by repeating each KV head `H_q / H_kv` times.
/// Used as a transparent fallback when native cuDNN 9 GQA is unavailable or declined.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn expand_gqa_kv_tensor(
    ctx: &StepCtx,
    x: &Tensor,
    num_heads: usize,
) -> Result<Tensor> {
    let (b, seq, num_kv_heads, head_dim) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if num_kv_heads == num_heads {
        return Ok(x.clone());
    }
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::Config(format!(
            "expand_gqa_kv_tensor requires num_heads ({num_heads}) divisible by num_kv_heads ({num_kv_heads})"
        )));
    }
    let groups = num_heads / num_kv_heads;
    let x_u = x.unsqueeze(3)?;
    let refs: Vec<&Tensor> = vec![&x_u; groups];
    let repeated = cat(ctx, &refs, 3)?;
    repeated.view([b, seq, num_heads, head_dim])
}

/// Resolve the effective sequence length used for `AttentionPolicy` crossover thresholding:
/// respects explicit `global_seq_len` / `global_kv_seq_len` (so query-chunked striped
/// self-attention with `s_q = q_chunk` and `s_k = global_seq` uses `global_seq` instead of
/// collapsing to `q_chunk`), while preserving `min(eff_q, eff_k)` so short cross-attention
/// (`s_k = 128`) remains on exact 16-bit attention.
#[inline]
pub(crate) fn effective_policy_tokens(spec: &AttnSpec<'_>, s_q: usize, s_k: usize) -> usize {
    let eff_q = spec.global_seq_len.unwrap_or(s_q);
    let eff_k = spec.global_kv_seq_len.unwrap_or(s_k);
    eff_q.min(eff_k)
}

/// Guard against non-contiguous batch strides when dispatching `flash_attention_d128_causal`
/// or `cudnn_sdpa_causal_*` (whose C ABI indexes batch `b` via `b * seq * seq_stride`).
/// Allows `b == 1` (including Qwen's sequence-narrowed prefix slices) and packed-QKV views
/// (`strides[0] == seq * strides[1]`), while refusing `b > 1` sequence-narrowed or broadcasted
/// views that would otherwise silently mis-index batch `b >= 1`.
#[cfg(any(feature = "cuda", test))]
#[inline]
fn causal_sdpa_batch_stride_ok(
    b: usize, s_q: usize, s_k: usize,
    q_strides: &[usize], k_strides: &[usize], v_strides: &[usize], o_strides: &[usize],
) -> bool {
    b == 1
        || (s_q.checked_mul(q_strides[1]) == Some(q_strides[0])
            && s_k.checked_mul(k_strides[1]) == Some(k_strides[0])
            && s_k.checked_mul(v_strides[1]) == Some(v_strides[0])
            && s_q.checked_mul(o_strides[1]) == Some(o_strides[0]))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn ensure_causal_sdpa_batch_stride_ok(
    dtype_label: &'static str, b: usize, s_q: usize, s_k: usize,
    q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor,
) -> Result<()> {
    if causal_sdpa_batch_stride_ok(b, s_q, s_k, q.strides(), k.strides(), v.strides(), out.strides()) {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "CUDA causal {dtype_label} SDPA requires batch-contiguous strides for B={b} > 1 (q={:?}, k={:?}, v={:?}, out={:?}); call contiguous(ctx) first",
        q.strides(), k.strides(), v.strides(), out.strides()
    )))
}

/// Whether `Attention::forward_cuda_into` should auto-route single-head `d > 256` attention
/// (SDXL / FLUX / Krea-2 VAE mid-block `heads == 1, d == 512`) to cuBLASLt Tensor Core
/// `tiled_single_head_sdpa_bf16_scaled` instead of the scalar `flash_sdpa_hd512_bf16` fallback.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[inline]
pub(crate) fn should_use_tiled_single_head_sdpa(
    h_q: usize,
    h_kv: usize,
    d: usize,
    causal: bool,
    has_row_softmax: bool,
) -> bool {
    h_q == 1 && h_kv == 1 && d > 256 && !causal && has_row_softmax
}

fn clone_attn_spec_local<'a>(
    spec: &AttnSpec<'_>, global_seq_len: Option<usize>, global_kv_seq_len: Option<usize>,
    head_gate: Option<&'a Tensor>, row_bias: Option<&'a Tensor>,
) -> AttnSpec<'a> {
    AttnSpec {
        layer_idx: spec.layer_idx, step_idx: spec.step_idx, total_steps: spec.total_steps,
        causal: spec.causal, scale: spec.scale, protected_prefix_tokens: spec.protected_prefix_tokens,
        kv_cache: None, head_gate, row_bias, ulysses: UlyssesMode::Disabled,
        global_seq_len, global_kv_seq_len, is_exact_layer: spec.is_exact_layer, is_dense_layer: spec.is_dense_layer,
    }
}

fn slice_row_bias_for_stripe(bias: &Tensor, num_heads: usize, q_start: usize, q_count: usize) -> Result<Tensor> {
    match bias.ndim() {
        3 if bias.dim(0)? == num_heads => bias.narrow(0, q_start, q_count),
        4 if bias.dim(1)? == num_heads => bias.narrow(1, q_start, q_count),
        _ => Ok(bias.clone()),
    }
}

fn apply_kv_cache_op(ctx: &StepCtx, k: &Tensor, v: &Tensor, kv_cache: Option<KvCacheOp<'_>>) -> Result<(Tensor, Tensor)> {
    match kv_cache {
        None => Ok((k.clone(), v.clone())),
        Some(KvCacheOp::Extract { k_out, v_out }) => {
            copy_tensor_into(ctx, k, k_out)?; copy_tensor_into(ctx, v, v_out)?;
            Ok((k.clone(), v.clone()))
        }
        Some(KvCacheOp::StaticPrefix { k_prefix, v_prefix }) => Ok((cat(ctx, &[k_prefix, k], 1)?, cat(ctx, &[v_prefix, v], 1)?)),
        Some(KvCacheOp::Append { k_cache, v_cache, write_offset }) => {
            let s_k = k.dim(1)?;
            let (mut k_dst, mut v_dst) = (k_cache.narrow(1, write_offset, s_k)?, v_cache.narrow(1, write_offset, s_k)?);
            copy_tensor_into(ctx, k, &mut k_dst)?; copy_tensor_into(ctx, v, &mut v_dst)?;
            let total = write_offset + s_k;
            Ok((k_cache.narrow(1, 0, total)?, v_cache.narrow(1, 0, total)?))
        }
    }
}

impl Attention {
    /// Execute SDPA with automatic multi-GPU Ulysses SP and VRAM-budgeted head-group striping
    /// derived from `ChunkBudget::from_ctx(ctx)` (single [`Self::forward`] on the fast path).
    pub fn forward_projected_streamed(&self, ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor, spec: AttnSpec<'_>) -> Result<Tensor> {
        self.forward_projected_streamed_with_budget(ctx, q, k, v, spec, ChunkBudget::from_ctx(ctx), None)
    }

    /// Variant of [`Self::forward_projected_streamed`] with explicit [`ChunkBudget`] and optional [`UlyssesScratch`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_projected_streamed_with_budget(
        &self, ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor,
        mut spec: AttnSpec<'_>, budget: ChunkBudget, ulysses_scratch: Option<&UlyssesScratch>,
    ) -> Result<Tensor> {
        q.validate_live()?; k.validate_live()?; v.validate_live()?;
        if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
            return Err(Error::Config(format!("forward_projected_streamed expects 4D tensors, got {:?}/{:?}/{:?}", q.shape(), k.shape(), v.shape())));
        }
        let (b, s_q, h_q, d, s_k_raw) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?, k.dim(1)?);
        if h_q != self.heads || d != self.head_dim || k.dim(2)? != self.kv_heads || v.dim(2)? != self.kv_heads {
            return Err(Error::Config(format!(
                "forward_projected_streamed shape mismatch: {:?}/{:?}/{:?} vs H={}, H_kv={}, D={}",
                q.shape(), k.shape(), v.shape(), self.heads, self.kv_heads, self.head_dim
            )));
        }

        if spec.ulysses == UlyssesMode::Auto && ctx.dist().is_some_and(|pg| pg.is_distributed()) {
            if b != 1 || self.heads != self.kv_heads || spec.causal {
                return Err(Error::Unsupported(format!("Ulysses SP supports batch=1 non-causal MHA (B={b}, H={h_q}, H_kv={}, causal={})", self.kv_heads, spec.causal)));
            }
            let pg = ctx.dist().expect("checked distributed");
            let g_sq = spec.global_seq_len.unwrap_or_else(|| s_q.saturating_mul(pg.world_size()));
            let g_sk = spec.global_kv_seq_len.unwrap_or_else(|| if s_k_raw == s_q && spec.global_seq_len.is_some() { g_sq } else { s_k_raw.saturating_mul(pg.world_size()) });
            let h_local = pg.ulysses_cross_plan(g_sq, g_sk, h_q, d)?.head_count(pg.rank());
            let local_plan = plan_head_stripes_cross(h_local, h_local, g_sq, g_sk, d, q.dtype().byte_size(), budget);
            let use_scratch = spec.head_gate.is_none() && spec.row_bias.is_none() && spec.kv_cache.is_none()
                && (ulysses_scratch.is_some() || local_plan.needs_striping);
            if !use_scratch { return self.forward(ctx, q, k, v, spec); }
            let scoped = UlyssesScratch::scoped();
            let scratch = ulysses_scratch.unwrap_or(&scoped);
            return ctx.scoped_out([b, s_q, self.heads, self.head_dim], q.dtype(), |s, out| {
                let (q_h, k_h, v_h) = scratch.all_to_all_qkv(s, q, k, v, g_sq, g_sk)?;
                let o_h = if h_local == 0 {
                    s.alloc([1, g_sq, 0, d], q.dtype())?
                } else {
                    let lspec = clone_attn_spec_local(&spec, Some(g_sq), Some(g_sk), None, None);
                    Attention::new(h_local, d).forward_projected_streamed_with_budget(s, &q_h, &k_h, &v_h, lspec, budget, None)?
                };
                scratch.all_to_all_out_into(s, &o_h, g_sq, self.heads, out)
            }).map(|t| t.with_layout(Layout::Bshd));
        }

        let s_k_eff = match spec.kv_cache.as_ref() {
            Some(KvCacheOp::StaticPrefix { k_prefix, .. }) => k_prefix.dim(1)? + s_k_raw,
            Some(KvCacheOp::Append { write_offset, .. }) => write_offset + s_k_raw,
            _ => s_k_raw,
        };
        let plan = plan_head_stripes_cross(self.heads, self.kv_heads, s_q, s_k_eff, d, q.dtype().byte_size(), budget);
        if !plan.needs_striping { return self.forward(ctx, q, k, v, spec); }

        let kv_op = spec.kv_cache.take();
        ctx.scoped_out([b, s_q, self.heads, self.head_dim], q.dtype(), |s, out| {
            let (k_eff, v_eff) = apply_kv_cache_op(s, k, v, kv_op)?;
            self.run_head_stripes_into(s, b, s_q, &spec, plan, out, |_, qs, qc, kvs, kvc| {
                Ok((q.narrow(2, qs, qc)?, k_eff.narrow(2, kvs, kvc)?, v_eff.narrow(2, kvs, kvc)?))
            })
        }).map(|t| t.with_layout(Layout::Bshd))
    }

    /// Head-striped QKV projection + SDPA streaming helper invoking `project_stripe` per stripe
    /// inside a lexical scratch scope so full-head `Q/K/V` never coexist under tight VRAM caps.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_streamed_qkv<F: FnMut(&StepCtx, usize, usize, usize, usize) -> Result<(Tensor, Tensor, Tensor)>>(
        &self, ctx: &StepCtx, batch: usize, seq_q: usize, seq_k: usize, dtype: DType,
        spec: AttnSpec<'_>, budget: ChunkBudget, ulysses_scratch: Option<&UlyssesScratch>, mut project_stripe: F,
    ) -> Result<Tensor> {
        let is_ulysses = spec.ulysses == UlyssesMode::Auto && ctx.dist().is_some_and(|pg| pg.is_distributed());
        let plan = plan_head_stripes_cross(self.heads, self.kv_heads, seq_q, seq_k, self.head_dim, dtype.byte_size(), budget);
        if is_ulysses || !plan.needs_striping || spec.kv_cache.is_some() {
            return ctx.scoped_out([batch, seq_q, self.heads, self.head_dim], dtype, |s, out| {
                let (q, k, v) = project_stripe(s, 0, self.heads, 0, self.kv_heads)?;
                if !is_ulysses && !plan.needs_striping {
                    self.forward_into(s, &q, &k, &v, spec, out)
                } else {
                    let res = self.forward_projected_streamed_with_budget(s, &q, &k, &v, spec, budget, ulysses_scratch)?;
                    copy_tensor_into(s, &res, out)
                }
            }).map(|t| t.with_layout(Layout::Bshd));
        }
        ctx.scoped_out([batch, seq_q, self.heads, self.head_dim], dtype, |s, out| {
            self.run_head_stripes_into(s, batch, seq_q, &spec, plan, out, &mut project_stripe)
        }).map(|t| t.with_layout(Layout::Bshd))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_head_stripes_into<F: FnMut(&StepCtx, usize, usize, usize, usize) -> Result<(Tensor, Tensor, Tensor)>>(
        &self, s: &StepCtx, b: usize, s_q: usize, spec: &AttnSpec<'_>, plan: StripePlan, out: &mut Tensor, mut stripe_qkv: F,
    ) -> Result<()> {
        let gate_3d = match spec.head_gate {
            Some(g) => {
                g.validate_live()?;
                if g.numel() != b * s_q * self.heads {
                    return Err(Error::Config(format!("head_gate numel {} != B*S_q*H ({})", g.numel(), b * s_q * self.heads)));
                }
                let gc = if g.is_contiguous() { g.clone() } else { contiguous(s, g)? };
                Some(gc.view([b, s_q, self.heads])?)
            }
            None => None,
        };
        plan.for_each(|qs, qc, kvs, kvc| {
            s.scope(|st| {
                let (q_s, k_s, v_s) = stripe_qkv(st, qs, qc, kvs, kvc)?;
                let mut out_sub = out.narrow(2, qs, qc)?;
                let gate_sub = match gate_3d.as_ref() { Some(g3) => Some(contiguous(st, &g3.narrow(2, qs, qc)?)?), None => None };
                let bias_sub = match spec.row_bias { Some(bias) => Some(slice_row_bias_for_stripe(bias, self.heads, qs, qc)?), None => None };
                let s_spec = clone_attn_spec_local(spec, spec.global_seq_len, spec.global_kv_seq_len, gate_sub.as_ref(), bias_sub.as_ref());
                Attention::gqa(qc, kvc, self.head_dim)?.forward_into(st, &q_s, &k_s, &v_s, s_spec, &mut out_sub)
            })
        })
    }
}

#[cfg(test)]
mod gqa_tests {
    use super::*;

    #[test]
    fn native_cudnn_gqa_dispatch_policy_checks_all_invariants() {
        // Krea-2 GQA (48Q:12KV, D=128) non-causal & causal
        assert!(should_try_native_cudnn_gqa(
            48,
            12,
            128,
            4096,
            4096,
            false,
            AttentionBackend::Auto,
            true
        ));
        assert!(should_try_native_cudnn_gqa(
            48,
            12,
            128,
            128,
            512,
            true,
            AttentionBackend::Cudnn,
            true
        ));
        // MHA (h_q == h_kv) uses standard sidecar MHA path, not GQA helper
        assert!(!should_try_native_cudnn_gqa(
            32,
            32,
            128,
            1024,
            1024,
            false,
            AttentionBackend::Auto,
            true
        ));
        // Forced Fa2 declines native cuDNN GQA
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            128,
            4096,
            4096,
            false,
            AttentionBackend::FlashAttention,
            true
        ));
        // Unavailable cuDNN declines native cuDNN GQA
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            128,
            4096,
            4096,
            false,
            AttentionBackend::Auto,
            false
        ));
        // head_dim > 256 or causal seq_q > seq_k or non-divisible heads decline native cuDNN GQA
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            512,
            1024,
            1024,
            false,
            AttentionBackend::Auto,
            true
        ));
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            128,
            64,
            32,
            true,
            AttentionBackend::Auto,
            true
        ));
        assert!(!should_try_native_cudnn_gqa(
            48,
            10,
            128,
            128,
            128,
            false,
            AttentionBackend::Auto,
            true
        ));
    }

    #[test]
    fn gqa_cpu_matches_expanded_mha_non_causal_and_causal() {
        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();

        let (b, s_q, s_k, h_q, h_kv, d) = (2, 5, 7, 8, 2, 16);
        let q_f32: Vec<f32> = (0..(b * s_q * h_q * d))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let k_f32: Vec<f32> = (0..(b * s_k * h_kv * d))
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let v_f32: Vec<f32> = (0..(b * s_k * h_kv * d))
            .map(|i| (((i * 19 + 11) % 23) as f32 - 11.0) * 0.05)
            .collect();

        let q = ctx.from_host_f32(&q_f32, [b, s_q, h_q, d]).unwrap();
        let k = ctx.from_host_f32(&k_f32, [b, s_k, h_kv, d]).unwrap();
        let v = ctx.from_host_f32(&v_f32, [b, s_k, h_kv, d]).unwrap();

        let k_exp = expand_gqa_kv_tensor(&ctx, &k, h_q).unwrap();
        let v_exp = expand_gqa_kv_tensor(&ctx, &v, h_q).unwrap();
        assert_eq!(k_exp.shape(), &[b, s_k, h_q, d]);
        assert_eq!(v_exp.shape(), &[b, s_k, h_q, d]);

        let gqa = Attention::gqa(h_q, h_kv, d).unwrap();
        let mha = Attention::new(h_q, d);

        for causal in [false, true] {
            let out_gqa = gqa
                .forward(&ctx, &q, &k, &v, AttnSpec::new().with_causal(causal))
                .unwrap();
            let out_mha = mha
                .forward(&ctx, &q, &k_exp, &v_exp, AttnSpec::new().with_causal(causal))
                .unwrap();
            let a = ctx.to_host_f32(&out_gqa).unwrap();
            let b_ref = ctx.to_host_f32(&out_mha).unwrap();
            let max_diff = a
                .iter()
                .zip(b_ref.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "GQA vs expanded MHA (causal={causal}) max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn sol_cpu_reference_tau_neg_1000_matches_dense_and_tau_1_matches_dual_branch_formula() {
        use crate::v1::adapter::{AttentionPolicy, InferenceProfile};

        // 5 blocks of 64 + ragged tail of 13 = 333 tokens, protected prefix = 32 (< 29.29% cutoff!).
        let (seq_len, heads, head_dim, prefix) = (333usize, 2usize, 16usize, 32usize);
        let q_f32: Vec<f32> = (0..(seq_len * heads * head_dim))
            .map(|i| (((i * 31 + 7) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let k_f32: Vec<f32> = (0..(seq_len * heads * head_dim))
            .map(|i| (((i * 19 + 13) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let v_f32: Vec<f32> = (0..(seq_len * heads * head_dim))
            .map(|i| (((i * 23 + 5) % 29) as f32 - 14.0) * 0.04)
            .collect();

        // 1. Dense baseline (`InferenceProfile::Quality`, default lossless).
        let ctx_dense = StepCtx::new(8 * 1024 * 1024);
        ctx_dense.begin_step();
        let q = ctx_dense.from_host_f32(&q_f32, [1, seq_len, heads, head_dim]).unwrap();
        let k = ctx_dense.from_host_f32(&k_f32, [1, seq_len, heads, head_dim]).unwrap();
        let v = ctx_dense.from_host_f32(&v_f32, [1, seq_len, heads, head_dim]).unwrap();
        let attn = Attention::new(heads, head_dim);
        let dense_out = attn
            .forward(
                &ctx_dense,
                &q,
                &k,
                &v,
                AttnSpec::new().with_layer(5).with_step(4).with_total_steps(8),
            )
            .unwrap();
        let dense_vals = ctx_dense.to_host_f32(&dense_out).unwrap();

        // 2. Sol with `tau = -1000.0` (every block selected exact) MUST match dense < 1e-4!
        let sol_all_exact_policy = AttentionPolicy::auto()
            .with_profile(InferenceProfile::Fast)
            .with_backend(AttentionBackend::BlockSparseInt8Mma)
            .with_tau(-1000.0)
            .with_protected_prefix(prefix);
        let ctx_all_exact = StepCtx::new(8 * 1024 * 1024).with_attn_policy(sol_all_exact_policy);
        ctx_all_exact.begin_step();
        let q2 = ctx_all_exact.from_host_f32(&q_f32, [1, seq_len, heads, head_dim]).unwrap();
        let k2 = ctx_all_exact.from_host_f32(&k_f32, [1, seq_len, heads, head_dim]).unwrap();
        let v2 = ctx_all_exact.from_host_f32(&v_f32, [1, seq_len, heads, head_dim]).unwrap();
        let sol_exact_out = attn
            .forward(
                &ctx_all_exact,
                &q2,
                &k2,
                &v2,
                AttnSpec::new()
                    .with_layer(5)
                    .with_step(4)
                    .with_total_steps(8)
                    .with_protected_prefix(prefix),
            )
            .unwrap();
        let sol_exact_vals = ctx_all_exact.to_host_f32(&sol_exact_out).unwrap();
        let max_diff_all_exact = dense_vals
            .iter()
            .zip(sol_exact_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_all_exact < 1e-4,
            "Sol tau=-1000 must match dense < 1e-4, got max_diff={max_diff_all_exact}"
        );

        // 3. Sol with `tau = 1.0` must match exact dual-branch reference formula AND preserve
        //    protected prefix query rows `0..prefix` bitwise-close (< 1e-4) to dense!
        let sol_tau1_policy = AttentionPolicy::auto()
            .with_profile(InferenceProfile::Fast)
            .with_backend(AttentionBackend::BlockSparseInt8Mma)
            .with_tau(1.0)
            .with_protected_prefix(prefix);
        let ctx_tau1 = StepCtx::new(8 * 1024 * 1024).with_attn_policy(sol_tau1_policy);
        ctx_tau1.begin_step();
        let q3 = ctx_tau1.from_host_f32(&q_f32, [1, seq_len, heads, head_dim]).unwrap();
        let k3 = ctx_tau1.from_host_f32(&k_f32, [1, seq_len, heads, head_dim]).unwrap();
        let v3 = ctx_tau1.from_host_f32(&v_f32, [1, seq_len, heads, head_dim]).unwrap();
        let sol_tau1_out = attn
            .forward(
                &ctx_tau1,
                &q3,
                &k3,
                &v3,
                AttnSpec::new()
                    .with_layer(5)
                    .with_step(4)
                    .with_total_steps(8)
                    .with_protected_prefix(prefix),
            )
            .unwrap();
        let sol_tau1_vals = ctx_tau1.to_host_f32(&sol_tau1_out).unwrap();

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let ref_tau1_vals = forward_cpu_sol_reference(
            &q_f32, &k_f32, &v_f32, None, seq_len, heads, head_dim, scale, 1.0, prefix, 64,
        );
        let max_diff_ref = sol_tau1_vals
            .iter()
            .zip(ref_tau1_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_ref < 1e-6,
            "Sol tau=1.0 must match exact dual-branch reference formula, got max_diff={max_diff_ref}"
        );

        // Protected prefix query rows `0..prefix` must match dense < 1e-4!
        let prefix_elems = prefix * heads * head_dim;
        let max_prefix_diff = dense_vals[..prefix_elems]
            .iter()
            .zip(sol_tau1_vals[..prefix_elems].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_prefix_diff < 1e-4,
            "Protected prefix query rows must remain exact dense, got max_prefix_diff={max_prefix_diff}"
        );

        // 4. `is_exact_layer = true` forces full dense output even under Sol tau = 1.0!
        let exact_layer_out = attn
            .forward(
                &ctx_tau1,
                &q3,
                &k3,
                &v3,
                AttnSpec::new()
                    .with_layer(45)
                    .with_step(4)
                    .with_total_steps(8)
                    .with_protected_prefix(prefix)
                    .with_exact_layer(true),
            )
            .unwrap();
        let exact_layer_vals = ctx_tau1.to_host_f32(&exact_layer_out).unwrap();
        let max_exact_layer_diff = dense_vals
            .iter()
            .zip(exact_layer_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_exact_layer_diff < 1e-4,
            "is_exact_layer=true must force exact dense attention, got max_diff={max_exact_layer_diff}"
        );

        // 5. `is_dense_layer = true` skips Sol sparse routing (stays dense without changing
        //    `is_exact_layer` semantics).
        let dense_layer_out = attn
            .forward(
                &ctx_tau1,
                &q3,
                &k3,
                &v3,
                AttnSpec::new()
                    .with_layer(1)
                    .with_step(4)
                    .with_total_steps(8)
                    .with_protected_prefix(prefix)
                    .with_dense_layer(true),
            )
            .unwrap();
        let dense_layer_vals = ctx_tau1.to_host_f32(&dense_layer_out).unwrap();
        let max_dense_layer_diff = dense_vals
            .iter()
            .zip(dense_layer_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dense_layer_diff < 1e-4,
            "is_dense_layer=true must bypass Sol sparse attention, got max_diff={max_dense_layer_diff}"
        );
    }

    #[test]
    fn missing_attn_sidecar_symbol_warns_on_auto_and_errors_on_explicit_pin() {
        use crate::kernels::SmArch;
        use crate::v1::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload};

        static TEST_ONCE: Once = Once::new();
        let auto_policy =
            AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm89);
        assert!(!auto_policy.explicit_backend);
        assert!(
            handle_missing_attn_sidecar_symbol(
                AttentionBackend::BlockSparseInt8Mma,
                "attention_forward",
                SmArch::Sm89,
                auto_policy.explicit_backend,
                &TEST_ONCE,
            )
            .is_ok(),
            "profile-auto block-sparse backend should warn and fall back cleanly to dense"
        );

        let pinned_policy = auto_policy
            .with_validated_backend(AttentionBackend::BlockSparseInt8Mma, SmArch::Sm89)
            .unwrap();
        assert!(pinned_policy.explicit_backend);
        let err = handle_missing_attn_sidecar_symbol(
            AttentionBackend::BlockSparseInt8Mma,
            "attention_forward",
            SmArch::Sm89,
            pinned_policy.explicit_backend,
            &TEST_ONCE,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("libstrassen_kernels_sm89.so") && msg.contains("attention_forward"),
            "explicit pin missing sidecar symbol must return actionable error, got: {msg}"
        );
    }

    #[test]
    fn unimplemented_attn_backends_warn_on_auto_and_error_on_explicit_pin() {
        use crate::kernels::SmArch;
        use crate::v1::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload};

        static TEST_ONCE_FP8: Once = Once::new();
        static TEST_ONCE_SOL_FP8: Once = Once::new();
        static TEST_ONCE_EXPLICIT: Once = Once::new();

        // Profile-auto Fp8Tcgen05 / BlockSparseFp8Tcgen05 warn once and fall back cleanly if an older sidecar lacks symbols.
        // Datacenter Blackwell ImageDit Fast routes dense attention to `Cudnn` (`cr-387`).
        let b300_img =
            AttentionPolicy::from_table(ModelWorkload::ImageDit, InferenceProfile::Fast, SmArch::Sm103);
        assert_eq!(b300_img.backend, AttentionBackend::Cudnn);
        assert!(!b300_img.explicit_backend);
        assert!(
            handle_missing_attn_sidecar_symbol(
                AttentionBackend::Fp8Tcgen05,
                "attention_forward",
                SmArch::Sm103,
                b300_img.explicit_backend,
                &TEST_ONCE_FP8,
            )
            .is_ok()
        );

        let b300_sol =
            AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm103);
        assert_eq!(b300_sol.backend, AttentionBackend::BlockSparseFp8Tcgen05);
        assert!(!b300_sol.explicit_backend);
        assert!(
            handle_missing_attn_sidecar_symbol(
                AttentionBackend::BlockSparseFp8Tcgen05,
                "attention_forward",
                SmArch::Sm103,
                b300_sol.explicit_backend,
                &TEST_ONCE_SOL_FP8,
            )
            .is_ok()
        );

        // Aggressive on sm_120 uses 8-bit Int8Mma (NEVER 4-bit!).
        let rtx5090_agg = AttentionPolicy::from_table(
            ModelWorkload::ImageDit,
            InferenceProfile::Aggressive,
            SmArch::Sm120,
        );
        assert_eq!(rtx5090_agg.backend, AttentionBackend::Int8Mma);
        assert!(!rtx5090_agg.backend.is_4bit());

        // Arch-mismatched tcgen05 pins (`Fp8Tcgen05`/`BlockSparseFp8Tcgen05` on `Sm120`) are refused loudly at
        // policy validation itself, while retired `sage3` is refused at parse time and an
        // explicitly pinned backend without runtime support fails loudly with `Error::Unsupported`.
        for backend in [
            AttentionBackend::Fp8Tcgen05,
            AttentionBackend::BlockSparseFp8Tcgen05,
        ] {
            assert!(
                AttentionPolicy::auto()
                    .with_validated_backend(backend, SmArch::Sm120)
                    .is_err(),
                "{backend:?} must be refused at policy validation on non-tcgen05 Sm120"
            );
        }
        assert!(AttentionBackend::parse("sage3").is_err());
        assert!(AttentionBackend::parse("attn4").is_err());
        let pinned_int8 = AttentionPolicy::auto()
            .with_validated_backend(AttentionBackend::Int8Mma, SmArch::Sm89)
            .unwrap();
        assert!(pinned_int8.explicit_backend);
        let err = handle_unimplemented_attn_backend(
            AttentionBackend::Int8Mma,
            "not supported on this shape",
            SmArch::Sm89,
            pinned_int8.explicit_backend,
            &TEST_ONCE_EXPLICIT,
        )
        .expect_err("explicitly pinned unsupported backend must fail loudly");
        assert!(
            matches!(err, Error::Unsupported(_)),
            "expected Error::Unsupported for explicit Int8Mma pin, got {err:?}"
        );
    }

    #[test]
    fn forward_cuda_into_never_holds_resolved_va_across_scratch_allocations() {
        let src = include_str!("attention.rs");
        let start = src
            .find("fn forward_cuda_into(")
            .expect("forward_cuda_into must exist");
        let end = src[start..]
            .find("\nfn copy_tensor_into(")
            .map(|rel| start + rel)
            .expect("copy_tensor_into must follow forward_cuda_into");
        let body = &src[start..end];

        // 1. In the `row_bias` branch, no `resolve_va(q)` / `resolve_va(&out_target)` may occur
        //    before `contiguous(ctx, bias)` or `ctx.alloc(bias_c.shape()`, FP32 row_bias must
        //    NEVER be silently downcast to BF16/FP16 on 801 decline, and all CUDA SDPA paths
        //    must route through `ctx.resolve_cuda_sdpa_kernel` (never bypassing the selector).
        let bias_start = body
            .find("if let Some(bias) = spec.row_bias")
            .expect("row_bias branch");
        let ulysses_start = body[bias_start..]
            .find("// Transparent 1x..8x Ulysses Sequence Parallelism")
            .map(|rel| bias_start + rel)
            .expect("ulysses branch");
        let bias_branch = &body[bias_start..ulysses_start];
        let bias_align_alloc = bias_branch
            .find("ctx.alloc(bias_c.shape()")
            .expect("row_bias alignment alloc");
        assert!(
            !bias_branch[..bias_align_alloc].contains("resolve_va(q)")
                && !bias_branch[..bias_align_alloc].contains("resolve_va(&out_target)"),
            "row_bias branch must not resolve Q/out VAs before bias contiguous/alignment allocs"
        );
        assert!(
            !body.contains("to_dtype(ctx, &bias_c")
                && !body.contains("use_cudnn_for_dense_sdpa(")
                && !body.contains("should_use_fp16_accum_sdpa(")
                && !body.contains("select_sdpa_backend("),
            "BF16/FP16 CUDA attention must never downcast FP32 row_bias or bypass resolve_cuda_sdpa_kernel"
        );

        // 2. In the non-causal `d <= 256` Cat-B/dense dispatch branch, NEVER resolve Q/K/V/out
        //    before `match resolved_backend` (where `ws_ctx.alloc` can grow/reallocate the scratch slab).
        let cat_b_start = body
            .find("let mut dispatched_cat_b = false;")
            .expect("cat-b dispatch section");
        let d_gt_256 = body
            .find("} else if d > 256 {")
            .expect("d > 256 branch");
        let before_cat_b = &body[d_gt_256..cat_b_start];
        let else_after_256 = before_cat_b
            .rfind("} else {")
            .expect("else branch after d > 256");
        let pre_match = &before_cat_b[else_after_256..];
        assert!(
            !pre_match.contains("resolve_va("),
            "forward_cuda_into must not eagerly resolve Q/K/V/out VAs before Cat-B ws_ctx.alloc branches:\n{pre_match}"
        );

        // 3. Every `ctx.scope(|ws_ctx|` block that allocates workspace must resolve `q` and
        //    `out_target` strictly after its last `ws_ctx.alloc(` inside that scope.
        let mut cursor = cat_b_start;
        let mut scope_count = 0usize;
        while let Some(rel) = body[cursor..].find("ctx.scope(|ws_ctx| {") {
            let s_idx = cursor + rel;
            let s_end = body[s_idx..]
                .find("})?;")
                .map(|r| s_idx + r)
                .expect("closing ws_ctx scope");
            let scope_body = &body[s_idx..s_end];
            let last_alloc = scope_body
                .rfind("ws_ctx.alloc(")
                .expect("ws_ctx scope must allocate workspace");
            assert!(
                !scope_body[..last_alloc].contains("resolve_va("),
                "ws_ctx scope must not resolve any VA before its final ws_ctx.alloc:\n{scope_body}"
            );
            assert!(
                scope_body[last_alloc..].contains("resolve_va(q)")
                    && scope_body[last_alloc..].contains("resolve_va(&k_mha)")
                    && scope_body[last_alloc..].contains("resolve_va(&v_mha)")
                    && scope_body[last_alloc..].contains("resolve_va(&out_target)"),
                "ws_ctx scope must resolve Q/K/V/out strictly after ws_ctx.alloc:\n{scope_body}"
            );
            scope_count += 1;
            cursor = s_end + 4;
        }
        assert!(
            scope_count >= 5,
            "expected at least 5 ws_ctx.alloc scopes (Int8Mma, Int8Fp8Wgmma, Fp8Tcgen05, BlockSparse, etc.), found {scope_count}"
        );
    }

    #[test]
    fn single_head_large_head_dim_routes_to_tiled_tensor_core_sdpa() {
        // SDXL / FLUX / Krea-2 VAE mid-block (heads=1, d=512, non-causal) MUST route to tiled Tensor Core SDPA.
        assert!(should_use_tiled_single_head_sdpa(1, 1, 512, false, true));
        assert!(should_use_tiled_single_head_sdpa(1, 1, 384, false, true));
        // Standard head_dim <= 256 stays on cuDNN 9 / FA2.
        assert!(!should_use_tiled_single_head_sdpa(1, 1, 256, false, true));
        assert!(!should_use_tiled_single_head_sdpa(1, 1, 128, false, true));
        // Multi-head, causal, or missing row_softmax stays on scalar fallback.
        assert!(!should_use_tiled_single_head_sdpa(2, 2, 512, false, true));
        assert!(!should_use_tiled_single_head_sdpa(1, 1, 512, true, true));
        assert!(!should_use_tiled_single_head_sdpa(1, 1, 512, false, false));
    }

    #[test]
    fn effective_policy_tokens_uses_global_seq_len_for_query_chunked_self_attention() {
        // Plain self-attention uses s_q == s_k.
        assert_eq!(effective_policy_tokens(&AttnSpec::new(), 8192, 8192), 8192);
        // Short cross-attention stays anchored to tiny s_k (128).
        assert_eq!(effective_policy_tokens(&AttnSpec::new(), 4096, 128), 128);
        assert_eq!(
            effective_policy_tokens(
                &AttnSpec::new()
                    .with_global_seq(10_000)
                    .with_global_kv_seq(128),
                10_000,
                128,
            ),
            128
        );
        // Striped query-chunked self-attention (`s_q = 1024`, `s_k = 109_190`,
        // `global_seq_len = Some(109_190)`) must resolve to global sequence length, NOT 1024!
        assert_eq!(
            effective_policy_tokens(&AttnSpec::new().with_global_seq(109_190), 1024, 109_190),
            109_190
        );
    }

    #[test]
    fn fp16_accum_sdpa_eligibility_prefix_exact_and_cudnn_fallback() {
        use crate::kernels::SmArch;
        use crate::v1::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload};

        // 1. Default policies (Quality/Fast) on sm_86/sm_89/sm_120/sm_121 stay on FP32-accumulate
        //    `Auto`/cuDNN; explicit `Fp16Accum` opt-in pins route eligible D=128 non-causal
        //    unbiased calls to `Fp16Accum` when the sidecar exports it.
        for arch in [SmArch::Sm86, SmArch::Sm89, SmArch::Sm120, SmArch::Sm121] {
            for profile in [InferenceProfile::Quality, InferenceProfile::Fast] {
                let pol = AttentionPolicy::from_table(ModelWorkload::H3Turbo, profile, arch);
                assert_eq!(pol.exact_backend, AttentionBackend::Auto);
                assert!(!should_use_fp16_accum_sdpa(arch, 128, false, false, pol.exact_backend, true));
            }
            let pinned = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Quality, arch)
                .with_validated_backend(AttentionBackend::Fp16Accum, arch)
                .unwrap();
            assert_eq!((pinned.backend, pinned.exact_backend), (AttentionBackend::Fp16Accum, AttentionBackend::Fp16Accum));
            assert!(should_use_fp16_accum_sdpa(arch, 128, false, false, pinned.backend, true));
            assert!(should_use_fp16_accum_sdpa(arch, 128, false, false, pinned.exact_backend, true));
            // Unsupported head_dim (64, 96, 256), causal, or row_bias decline Fp16Accum and fall back to cuDNN.
            for d in [64usize, 96, 256] {
                assert!(!should_use_fp16_accum_sdpa(arch, d, false, false, AttentionBackend::Fp16Accum, true));
                assert!(use_cudnn_for_dense_sdpa(AttentionBackend::Fp16Accum, arch, d, true));
                assert!(should_try_native_cudnn_gqa(48, 12, d, 4096, 4096, false, AttentionBackend::Fp16Accum, true));
            }
            assert!(!should_use_fp16_accum_sdpa(arch, 128, true, false, AttentionBackend::Fp16Accum, true));
            assert!(!should_use_fp16_accum_sdpa(arch, 128, false, true, AttentionBackend::Fp16Accum, true));
            assert!(should_try_native_cudnn_gqa(48, 12, 128, 128, 512, true, AttentionBackend::Fp16Accum, true));
            assert!(!should_try_native_cudnn_gqa(48, 12, 128, 4096, 4096, false, AttentionBackend::Fp16Accum, true));
            // Missing sidecar symbol declines Fp16Accum and falls back to cuDNN on Sm89/Sm120/Sm121.
            assert!(!should_use_fp16_accum_sdpa(arch, 128, false, false, AttentionBackend::Fp16Accum, false));
            assert_eq!(
                use_cudnn_for_dense_sdpa(AttentionBackend::Fp16Accum, arch, 128, true),
                arch.prefers_cudnn_sdpa()
            );
        }

        // 2. Datacenter GPUs (Sm80/Sm90/Sm100/Sm103) and InferenceProfile::Exact never select Fp16Accum.
        for arch in [SmArch::Sm80, SmArch::Sm90, SmArch::Sm100, SmArch::Sm103] {
            let pol = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, arch);
            assert_eq!(pol.exact_backend, AttentionBackend::Auto);
            assert!(!should_use_fp16_accum_sdpa(arch, 128, false, false, AttentionBackend::Fp16Accum, true));
        }
        let exact_5090 = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Exact, SmArch::Sm120);
        assert_eq!(exact_5090.exact_backend, AttentionBackend::Auto);
        assert!(!should_use_fp16_accum_sdpa(SmArch::Sm120, 128, false, false, exact_5090.exact_backend, true));

        // 3. Biased attention under explicit Fp16Accum pin executes cleanly (bias applied).
        let pol_5090 = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm120)
            .with_validated_backend(AttentionBackend::Fp16Accum, SmArch::Sm120)
            .unwrap();
        let ctx = StepCtx::new(4 * 1024 * 1024).with_attn_policy(pol_5090);
        ctx.begin_step();
        let q = ctx.from_host_f32(&[1.0; 1 * 2 * 1 * 4], [1, 2, 1, 4]).unwrap();
        let k = ctx.from_host_f32(&[1.0; 1 * 2 * 1 * 4], [1, 2, 1, 4]).unwrap();
        let v = ctx.from_host_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1, 2, 1, 4]).unwrap();
        let bias = ctx.from_host_f32(&[0.0, -1e9], [2]).unwrap();
        let out = Attention::new(1, 4)
            .forward(&ctx, &q, &k, &v, AttnSpec::new().with_exact_layer(true).with_row_bias(&bias))
            .unwrap();
        let vals = ctx.to_host_f32(&out).unwrap();
        assert!((vals[0] - 1.0).abs() < 1e-4 && vals[1].abs() < 1e-4);
    }

    #[test]
    fn forward_projected_streamed_matches_unstriped_cpu_f32() {
        // CPU F32 numerical parity (< 1e-5) for MHA, GQA, causal, head_gate, and row_bias.
        let ctx = StepCtx::new(8 * 1024 * 1024);
        ctx.begin_step();
        for &(h_q, h_kv, causal) in &[(8usize, 8usize, false), (8, 2, false), (8, 2, true)] {
            let (b, s_q, s_k, d) = (2usize, 12usize, 16usize, 8usize);
            let q = ctx.from_host_f32(&(0..(b * s_q * h_q * d)).map(|i| (((i * 29 + 5) % 37) as f32 - 18.0) * 0.05).collect::<Vec<_>>(), [b, s_q, h_q, d]).unwrap();
            let k = ctx.from_host_f32(&(0..(b * s_k * h_kv * d)).map(|i| (((i * 17 + 11) % 31) as f32 - 15.0) * 0.05).collect::<Vec<_>>(), [b, s_k, h_kv, d]).unwrap();
            let v = ctx.from_host_f32(&(0..(b * s_k * h_kv * d)).map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.05).collect::<Vec<_>>(), [b, s_k, h_kv, d]).unwrap();
            let gate = ctx.from_host_f32(&(0..(b * s_q * h_q)).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect::<Vec<_>>(), [b, s_q, h_q]).unwrap();
            let bias = ctx.from_host_f32(&(0..(h_q * s_q * s_k)).map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.05).collect::<Vec<_>>(), [h_q, s_q, s_k]).unwrap();
            let attn = Attention::gqa(h_q, h_kv, d).unwrap();
            let mk_spec = || AttnSpec::new().with_causal(causal).with_head_gate(&gate).with_row_bias(&bias);
            let tight = ChunkBudget::with_max_activation_bytes(1);
            let out_wide = attn.forward_projected_streamed_with_budget(&ctx, &q, &k, &v, mk_spec(), ChunkBudget::with_max_activation_bytes(64 << 20), None).unwrap();
            let out_striped = attn.forward_projected_streamed_with_budget(&ctx, &q, &k, &v, mk_spec(), tight, None).unwrap();
            let out_closure = attn.forward_streamed_qkv(&ctx, b, s_q, s_k, DType::F32, mk_spec(), tight, None, |st, qs, qc, kvs, kvc| {
                Ok((contiguous(st, &q.narrow(2, qs, qc)?)?, contiguous(st, &k.narrow(2, kvs, kvc)?)?, contiguous(st, &v.narrow(2, kvs, kvc)?)?))
            }).unwrap();
            let ref_f32 = ctx.to_host_f32(&out_wide).unwrap();
            for (label, cand) in [("striped", &out_striped), ("streamed_qkv", &out_closure)] {
                let max_diff = ref_f32.iter().zip(ctx.to_host_f32(cand).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff < 1e-5, "{label} mismatch ({h_q}:{h_kv}, causal={causal}): {max_diff}");
            }
        }
    }

    #[test]
    fn causal_sdpa_batch_stride_guard_accepts_packed_qkv_and_refuses_noncontiguous_batch() {
        let (h, d) = (4usize, 128usize);
        let hd = h * d;
        // b = 1 allows sequence-narrowed views (Qwen prefix segment slicing).
        assert!(causal_sdpa_batch_stride_ok(1, 64, 192, &[1024 * hd, hd, d, 1], &[1024 * hd, hd, d, 1], &[1024 * hd, hd, d, 1], &[64 * hd, hd, d, 1]));
        // b = 2 accepts contiguous and packed-QKV (batch_stride == S * seq_stride).
        let q_packed = [64 * 3 * hd, 3 * hd, d, 1];
        let kv_contig = [128 * hd, hd, d, 1];
        let o_contig = [64 * hd, hd, d, 1];
        assert!(causal_sdpa_batch_stride_ok(2, 64, 128, &q_packed, &kv_contig, &kv_contig, &o_contig));
        // b = 2 refuses sequence-narrowed non-contiguous batch stride and zero-broadcasted batch stride.
        assert!(!causal_sdpa_batch_stride_ok(2, 64, 128, &[128 * hd, hd, d, 1], &kv_contig, &kv_contig, &o_contig));
        assert!(!causal_sdpa_batch_stride_ok(2, 64, 128, &q_packed, &[0, hd, d, 1], &kv_contig, &o_contig));
    }

    #[cfg(feature = "cuda")]
    fn make_deterministic_bf16_f32(len: usize, seed: u64) -> Vec<f32> {
        use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        (0..len).map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            bf16_bits_to_f32(f32_to_bf16_bits((((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.4))
        }).collect()
    }

    /// Exact F32-accumulated BF16 bottom-right causal SDPA reference matching
    /// `qwen_image_2::block_causal_sdpa_segment_bf16(..., start=sk-sq, end=sk, key_end=sk, is_causal=true)`
    /// extended across batch `0..b`.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn block_causal_sdpa_reference_bf16(
        q_f32: &[f32], k_f32: &[f32], v_f32: &[f32], b: usize, sq: usize, sk: usize, heads: usize, head_dim: usize,
    ) -> Vec<f32> {
        use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
        assert!(sq <= sk, "block_causal_sdpa_reference_bf16 requires sq <= sk");
        let (start, stride, scale) = (sk - sq, heads * head_dim, 1.0_f32 / (head_dim as f32).sqrt());
        let (mut out, mut scores, mut acc) = (vec![0.0_f32; b * sq * stride], vec![f32::NEG_INFINITY; sk], vec![0.0_f32; head_dim]);
        for bi in 0..b {
            let (q_b, k_b, v_b) = (&q_f32[bi * sq * stride..], &k_f32[bi * sk * stride..], &v_f32[bi * sk * stride..]);
            let o_b = &mut out[bi * sq * stride..(bi + 1) * sq * stride];
            for q_rel in 0..sq {
                let k_limit = (start + q_rel + 1).min(sk);
                for h in 0..heads {
                    let qr = &q_b[q_rel * stride + h * head_dim..][..head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for (kp, slot) in scores.iter_mut().enumerate().take(k_limit) {
                        let kr = &k_b[kp * stride + h * head_dim..][..head_dim];
                        let s: f32 = qr.iter().zip(kr).map(|(a, x)| a * x).sum::<f32>() * scale;
                        *slot = s;
                        max_s = max_s.max(s);
                    }
                    acc.fill(0.0);
                    if max_s.is_finite() {
                        let mut denom = 0.0_f32;
                        for s in scores.iter_mut().take(k_limit) {
                            *s = if s.is_finite() { let e = (*s - max_s).exp(); denom += e; e } else { 0.0 };
                        }
                        let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        for (kp, &p) in scores.iter().enumerate().take(k_limit) {
                            if p == 0.0 { continue; }
                            let vr = &v_b[kp * stride + h * head_dim..][..head_dim];
                            for (a, &v) in acc.iter_mut().zip(vr) { *a += (p * inv) * v; }
                        }
                    }
                    for (d_slot, &val) in o_b[q_rel * stride + h * head_dim..][..head_dim].iter_mut().zip(acc.iter()) {
                        *d_slot = bf16_bits_to_f32(f32_to_bf16_bits(val));
                    }
                }
            }
        }
        out
    }

    #[cfg(feature = "cuda")]
    fn cuda_flash_causal_test_ctx(scratch_bytes: usize) -> StepCtx {
        use std::sync::Arc;
        use crate::v1::adapter::AttentionPolicy;
        use crate::v1::engine::{Engine, EngineConfig};
        let engine = Engine::cuda(EngineConfig::default()).expect("live CUDA GPU + sidecar required");
        let policy = AttentionPolicy::auto().with_backend(AttentionBackend::FlashAttention).with_exact_backend(AttentionBackend::FlashAttention);
        StepCtx::with_engine(Arc::clone(&engine), scratch_bytes).expect("StepCtx::with_engine").with_attn_policy(policy)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires live CUDA GPU and compiled strassen-kernels sidecar"]
    fn cuda_flash_attention_d128_causal_parity_against_block_causal_reference() {
        let (ctx, d) = (cuda_flash_causal_test_ctx(64 * 1024 * 1024), 128usize);
        let check_parity = |label: &str, got: &[f32], expected: &[f32]| {
            let (mut max_abs, mut sq_err, mut sq_ref) = (0.0_f32, 0.0_f64, 0.0_f64);
            for (&g, &r) in got.iter().zip(expected.iter()) {
                assert!(g.is_finite(), "{label}: non-finite output {g}");
                let diff = (g - r).abs();
                max_abs = max_abs.max(diff);
                sq_err += f64::from(diff) * f64::from(diff);
                sq_ref += f64::from(r) * f64::from(r);
            }
            let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt() as f32;
            assert!(max_abs <= 2e-2 && rel_l2 < 1e-2, "{label}: max_abs_diff={max_abs}, rel_l2={rel_l2}");
        };
        for (i, &(b, sq, sk, h)) in [(1usize, 64usize, 64usize, 4usize), (1, 37, 37, 4), (1, 64, 192, 4), (1, 45, 113, 4), (1, 1, 97, 4), (2, 64, 64, 4), (2, 73, 137, 4)].iter().enumerate() {
            ctx.begin_step();
            let seed = 0x5194_0000_u64 + (i as u64) * 16;
            let (qf, kf, vf) = (make_deterministic_bf16_f32(b * sq * h * d, seed), make_deterministic_bf16_f32(b * sk * h * d, seed + 1), make_deterministic_bf16_f32(b * sk * h * d, seed + 2));
            let (q, k, v) = (ctx.from_host_f32_as_bf16(&qf, [b, sq, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&kf, [b, sk, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&vf, [b, sk, h, d]).unwrap());
            let scope = crate::v1::telemetry::enter_scope();
            let out = Attention::new(h, d).forward(&ctx, &q, &k, &v, AttnSpec::new().with_causal(true)).unwrap();
            assert_eq!((scope.snapshot().attn_fa2_causal_d128, scope.snapshot().attn_cudnn9_causal), (1, 0), "({b},{sq},{sk},{h}) must run flash_attention_d128_causal");
            drop(scope);
            check_parity(&format!("({b},{sq},{sk},{h})"), &ctx.to_host_f32(&out).unwrap(), &block_causal_sdpa_reference_bf16(&qf, &kf, &vf, b, sq, sk, h, d));
        }
        // Packed-QKV strided layout (`b=2`, `seq_stride = 3*H*D`, `batch_stride = S*seq_stride`).
        ctx.begin_step();
        let (b, s, h) = (2usize, 64usize, 4usize);
        let qkv_f = make_deterministic_bf16_f32(b * s * (3 * h) * d, 0x5194_9999);
        let qkv = ctx.from_host_f32_as_bf16(&qkv_f, [b, s, 3 * h, d]).unwrap();
        let (qv, kv, vv) = (qkv.narrow(2, 0, h).unwrap(), qkv.narrow(2, h, h).unwrap(), qkv.narrow(2, 2 * h, h).unwrap());
        let scope = crate::v1::telemetry::enter_scope();
        let out_s = Attention::new(h, d).forward(&ctx, &qv, &kv, &vv, AttnSpec::new().with_causal(true)).unwrap();
        assert_eq!(scope.snapshot().attn_fa2_causal_d128, 1);
        drop(scope);
        let slice = |off: usize| -> Vec<f32> {
            let mut buf = Vec::with_capacity(b * s * h * d);
            for bi in 0..b { for si in 0..s { let p = ((bi * s + si) * (3 * h) + off) * d; buf.extend_from_slice(&qkv_f[p..p + h * d]); } }
            buf
        };
        check_parity("packed-QKV b=2", &ctx.to_host_f32(&out_s).unwrap(), &block_causal_sdpa_reference_bf16(&slice(0), &slice(h), &slice(2 * h), b, s, s, h, d));
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires live CUDA GPU and compiled strassen-kernels sidecar"]
    fn cuda_flash_attention_d128_causal_refuses_sq_gt_sk_and_noncontiguous_batch() {
        let ctx = cuda_flash_causal_test_ctx(32 * 1024 * 1024);
        ctx.begin_step();
        let (h, d, sq_bad, sk_bad) = (4usize, 128usize, 65usize, 64usize);
        let (q_bad, k_bad, v_bad) = (ctx.from_host_f32_as_bf16(&vec![0.25_f32; sq_bad * h * d], [1, sq_bad, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&vec![0.25_f32; sk_bad * h * d], [1, sk_bad, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&vec![0.25_f32; sk_bad * h * d], [1, sk_bad, h, d]).unwrap());
        let out_sent = ctx.from_host_f32_as_bf16(&vec![1.0_f32; sq_bad * h * d], [1, sq_bad, h, d]).unwrap();
        assert!(matches!(Attention::new(h, d).forward(&ctx, &q_bad, &k_bad, &v_bad, AttnSpec::new().with_causal(true)), Err(Error::Unsupported(_))));

        ctx.engine().bind_current_thread_context().unwrap();
        let cuda = ctx.engine().cuda_inner().unwrap();
        let (q_va, k_va, v_va, out_va) = (cuda.resolve_va(&q_bad).unwrap(), cuda.resolve_va(&k_bad).unwrap(), cuda.resolve_va(&v_bad).unwrap(), cuda.resolve_va(&out_sent).unwrap());
        let (st, sc) = ((h * d) as i64, 1.0_f32 / (d as f32).sqrt());
        assert!(matches!(cuda.ops().flash_sdpa_d128_causal(q_va, k_va, v_va, out_va, 1, h as i32, sq_bad as i32, sk_bad as i32, d as i32, st, st, st, st, sc, cuda.compute_stream()), Err(Error::Unsupported(_))));
        assert!(matches!(cuda.ops().cudnn_sdpa_causal_bf16_with_workspace(q_va, k_va, v_va, out_va, 1, h as i32, sq_bad as i32, sk_bad as i32, d as i32, st, st, st, st, sc, Some(cuda.cublas_workspace()), cuda.compute_stream()), Err(Error::Unsupported(_))));
        let raw_rc = cuda.ops().raw_flash_sdpa_d128_causal_rc(q_va, k_va, v_va, out_va, 1, h as i32, sq_bad as i32, sk_bad as i32, d as i32, st, st, st, st, sc, cuda.compute_stream()).unwrap();
        assert_eq!(raw_rc, 801, "flash_attention_d128_causal must return cudaErrorNotSupported (801) for sq > sk");
        assert!(ctx.to_host_f32(&out_sent).unwrap().iter().all(|&x| (x - 1.0).abs() < 1e-3), "refused sq > sk must not zero output");

        let (q_full, k_full, v_full) = (ctx.from_host_f32_as_bf16(&vec![0.25_f32; 2 * 128 * h * d], [2, 128, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&vec![0.25_f32; 2 * 128 * h * d], [2, 128, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&vec![0.25_f32; 2 * 128 * h * d], [2, 128, h, d]).unwrap());
        let q_nc = q_full.narrow(1, 0, 64).unwrap();
        assert!(matches!(Attention::new(h, d).forward(&ctx, &q_nc, &k_full, &v_full, AttnSpec::new().with_causal(true)), Err(Error::Unsupported(_))));
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires live CUDA GPU and compiled strassen-kernels sidecar"]
    fn cuda_flash_attention_d128_causal_graph_capture_replay_bit_exact() {
        use crate::v1::graph::{GraphKey, GraphRunOutcome, StepGraph, geometry_hash};
        let mut ctx = cuda_flash_causal_test_ctx(64 * 1024 * 1024);
        let (b, sq, sk, h, d) = (2usize, 73usize, 137usize, 4usize, 128usize);
        let (q, k, v) = (ctx.from_host_f32_as_bf16(&make_deterministic_bf16_f32(b * sq * h * d, 0xCA05_0001), [b, sq, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&make_deterministic_bf16_f32(b * sk * h * d, 0xCA05_0002), [b, sk, h, d]).unwrap(), ctx.from_host_f32_as_bf16(&make_deterministic_bf16_f32(b * sk * h * d, 0xCA05_0003), [b, sk, h, d]).unwrap());
        let (mut out_eager, mut out_graph, attn) = (ctx.alloc_persistent_zeroed([b, sq, h, d], DType::Bf16).unwrap(), ctx.alloc_persistent_zeroed([b, sq, h, d], DType::Bf16).unwrap(), Attention::new(h, d));

        ctx.begin_step();
        let s_eager = crate::v1::telemetry::enter_scope();
        attn.forward_into(&ctx, &q, &k, &v, AttnSpec::new().with_causal(true), &mut out_eager).unwrap();
        assert_eq!((s_eager.snapshot().attn_fa2_causal_d128, s_eager.snapshot().attn_cudnn9_causal), (1, 0));
        drop(s_eager);
        let (eager_bytes, eager_f32) = (ctx.to_host_bytes(&out_eager).unwrap(), ctx.to_host_f32(&out_eager).unwrap());
        let zeros = vec![0u8; eager_bytes.len()];

        let (mut graph, key) = (StepGraph::new(true), GraphKey::new(0, 0, geometry_hash(&[b, sq, sk, h, d])));
        ctx.begin_step();
        assert_eq!(graph.run(&mut ctx, key, |c| attn.forward_into(c, &q, &k, &v, AttnSpec::new().with_causal(true), &mut out_graph)).unwrap(), GraphRunOutcome::Warmup);
        ctx.upload_bf16_into(&mut out_graph, &zeros).unwrap();
        ctx.begin_step();
        let s_cap = crate::v1::telemetry::enter_scope();
        assert_eq!(graph.run(&mut ctx, key, |c| { assert!(c.is_capturing()); attn.forward_into(c, &q, &k, &v, AttnSpec::new().with_causal(true), &mut out_graph) }).unwrap(), GraphRunOutcome::Captured);
        assert_eq!((s_cap.snapshot().attn_fa2_causal_d128, s_cap.snapshot().attn_cudnn9_causal), (1, 0));
        drop(s_cap);
        ctx.upload_bf16_into(&mut out_graph, &zeros).unwrap();
        ctx.begin_step();
        assert_eq!(graph.run(&mut ctx, key, |_| panic!("captured graph must replay without re-running closure")).unwrap(), GraphRunOutcome::Replayed);

        let (replay_bytes, replay_f32) = (ctx.to_host_bytes(&out_graph).unwrap(), ctx.to_host_f32(&out_graph).unwrap());
        let graph_max_abs_diff = eager_f32.iter().zip(replay_f32.iter()).map(|(a, x)| (a - x).abs()).fold(0.0_f32, f32::max);
        assert_eq!(graph_max_abs_diff, 0.0, "expected bit-exact graph replay (got {graph_max_abs_diff})");
        assert_eq!(replay_bytes, eager_bytes, "graph replay BF16 bytes must match eager bit-for-bit");
        graph.clear_and_destroy(ctx.engine());
    }

    #[test]
    fn sol_prefix_launch_plan_fuses_sink_q_tokens_when_ck_sol_int8_attn_is_present() {
        use crate::kernels::abi::StrassenAttnDesc;

        // With #5260 `ck_sol_int8_attn` available on `MODE_SOL_INT8`, protected prefix query rows
        // `[0..1334)` are fused directly into the single Sol INT8 kernel pass (`q_start_row = 0`,
        // `sink_q_tokens = 1334`, `sink_k_tokens = 1334`, zero separate BF16 cuDNN prefix pass).
        let fused = plan_sol_prefix_launch(StrassenAttnDesc::MODE_SOL_INT8, 1334, true);
        assert_eq!(
            fused,
            SolPrefixLaunchPlan {
                q_start_row: 0,
                sink_q_tokens: 1334,
                sink_k_tokens: 1334,
                needs_exact_prefix_pass: false,
            }
        );

        // Older sidecars lacking `has_ck_sol_int8_attn` fall back cleanly to split prefix launch.
        let fallback = plan_sol_prefix_launch(StrassenAttnDesc::MODE_SOL_INT8, 1334, false);
        assert_eq!(
            fallback,
            SolPrefixLaunchPlan {
                q_start_row: 1334,
                sink_q_tokens: 0,
                sink_k_tokens: 1334,
                needs_exact_prefix_pass: true,
            }
        );

        // Non-INT8 Sol modes (WGMMA / FP8) keep their split exact prefix pass.
        for mode in [
            StrassenAttnDesc::MODE_SOL_WGMMA,
            StrassenAttnDesc::MODE_SOL_FP8,
        ] {
            let split = plan_sol_prefix_launch(mode, 1334, true);
            assert_eq!(
                split,
                SolPrefixLaunchPlan {
                    q_start_row: 1334,
                    sink_q_tokens: 0,
                    sink_k_tokens: 1334,
                    needs_exact_prefix_pass: true,
                }
            );
        }

        // Zero protected prefix never triggers an extra prefix pass.
        assert_eq!(
            plan_sol_prefix_launch(StrassenAttnDesc::MODE_SOL_INT8, 0, true),
            SolPrefixLaunchPlan {
                q_start_row: 0,
                sink_q_tokens: 0,
                sink_k_tokens: 0,
                needs_exact_prefix_pass: false,
            }
        );
    }
}
