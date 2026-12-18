//! Per-SM C-ABI sidecar CUDA kernel catalog, dynamic loader, and dispatch signatures
//! (`strassen::kernels`, formerly `crates/kernels`).
//!
//! Architecture invariants (Owner decisions 2026-12-06 & 2026-12-07):
//! - Reuses Cozy's precompiled CUDA kernels from `cozy-runtime/kernels/csrc/` (`int8.convrot`,
//!   `fp8.rowwise`, `w4a8.convrot`, `svdq.nvfp4`, `fa3`, `fa2`/`cuDNN SDPA`, `attn4`,
//!   `conv8`) plus Strassen's unified IEEE-exact elementwise/cuDNN/Conv2d/VAE
//!   kernels (`crates/strassen/csrc/{strassen_elementwise,strassen_cudnn,strassen_conv_vae,strassen_cozy_shim}.cu`)
//!   with zero Python, PyTorch, or Triton dependency.
//! - Ships **per-SM C-ABI sidecar shared libraries** (`libstrassen_kernels_sm86.so`,
//!   `libstrassen_kernels_sm89.so`, `libstrassen_kernels_sm90.so`, `libstrassen_kernels_sm120.so`;
//!   ~40–60 MiB per user GPU, ~150–250 MiB total across all SM targets) loaded at runtime via
//!   `libloading` with thin `extern "C"` wrappers around C++ host launchers — never embedded
//!   into Rust `.rodata` via `include_bytes!`.

#[doc(hidden)]
pub mod abi;
pub mod catalog;
pub mod plan_cache;

pub use abi::SIDECAR_ABI_VERSION;
#[cfg(feature = "cuda")]
pub use abi::probe_sidecar_abi_version;
pub use plan_cache::{
    BoundedLruPlanCache, DEFAULT_CUDNN_PLAN_CACHE_MAX_BYTES, DEFAULT_CUDNN_PLAN_CACHE_MAX_ENTRIES,
};

pub use catalog::{
    KernelCategory, KernelDescriptor, KernelRegistry, NATIVE_KERNEL_INVENTORY, SmArch,
    TARGET_BUNDLE_FOOTPRINT_MAX_MIB, TARGET_BUNDLE_FOOTPRINT_MIN_MIB,
    TARGET_PER_SM_SIDECAR_MAX_MIB, TARGET_PER_SM_SIDECAR_MIN_MIB, cublas_library_candidates,
    cublas_library_candidates_for_os, cublaslt_library_candidates,
    cublaslt_library_candidates_for_os, cuda_driver_library_candidates,
    cuda_driver_library_candidates_for_os, cuda_runtime_lib_search_dirs,
    cuda_runtime_library_candidates, cudart_library_candidates, cudart_library_candidates_for_os,
    cudnn_library_candidates, cudnn_library_candidates_for_os, discover_sidecar_path,
    sidecar_search_candidates, sidecar_search_candidates_with, windows_cublaslt_library_candidates,
    windows_cuda_dll_search_dirs, windows_dll_candidates_with,
};

use serde::{Deserialize, Serialize};

/// Supported precision & quantization lanes in `cozytensors/1` headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum QuantLane {
    Bf16,
    Fp16,
    Fp8Rowwise,
    Fp8Tensorwise,
    Int8ConvRot,
    Nvfp4,
    SvdqNvfp4,
    W4A8ConvRot,
}

impl QuantLane {
    /// All supported precision & quantization lanes in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::Bf16,
        Self::Fp16,
        Self::Fp8Rowwise,
        Self::Fp8Tensorwise,
        Self::Int8ConvRot,
        Self::Nvfp4,
        Self::SvdqNvfp4,
        Self::W4A8ConvRot,
    ];

    /// Whether this lane stores quantized weights (any lane other than 16-bit `Bf16` / `Fp16`).
    #[inline]
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::Bf16 | Self::Fp16)
    }

    /// Canonical `cozytensors` encoding scheme string (`None` for plain BF16/FP16).
    pub fn scheme_name(self) -> Option<&'static str> {
        match self {
            Self::Bf16 | Self::Fp16 => None,
            Self::Fp8Rowwise => Some("fp8.rowwise"),
            Self::Fp8Tensorwise => Some("fp8.tensorwise"),
            Self::Int8ConvRot => Some("int8.convrot"),
            Self::Nvfp4 => Some("nvfp4"),
            Self::SvdqNvfp4 => Some("svdq.nvfp4"),
            Self::W4A8ConvRot => Some("w4a8.convrot"),
        }
    }

    /// Required stored part roles for an encoded tensor of this lane.
    pub fn required_part_roles(self) -> &'static [&'static str] {
        match self {
            Self::Bf16 | Self::Fp16 => &[],
            Self::Fp8Rowwise | Self::Fp8Tensorwise | Self::Int8ConvRot => &["weight", "scale"],
            Self::Nvfp4 => &["weight", "scale", "scale_2"],
            Self::SvdqNvfp4 => &["weight", "scale", "scale_2", "down", "up"],
            Self::W4A8ConvRot => &["weight", "scale", "group_scale"],
        }
    }
}

/// One kernel operation inside a per-block `CUgraphExec` capture specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BlockKernelOp {
    /// AdaLN-Zero / LayerNorm + modulation shift/scale/gate preparation.
    ModulatedNorm {
        label: String,
        hidden_dim: usize,
        fused_with_quant: bool,
    },
    /// Quantized or dense linear projection (`cozy_int8`, `cozy_fp8`, `cozy_svdq`, `cuBLASLt`).
    Linear {
        label: String,
        weight_key: String,
        in_features: usize,
        out_features: usize,
        lane: QuantLane,
    },
    /// Fused Q/K RMSNorm + 4D RoPE (`launch_rms_rope_kernel`).
    QkRmsNormRope {
        label: String,
        heads: usize,
        head_dim: usize,
        interleaved: bool,
    },
    /// Joint or self attention (`fa3`, cuDNN SDPA, or `attn4`).
    Attention {
        label: String,
        heads: usize,
        head_dim: usize,
        seq_len: usize,
    },
    /// Gated SwiGLU / GeGLU activation + residual gate add.
    GatedMlpResidual {
        label: String,
        hidden_dim: usize,
        ff_dim: usize,
    },
}
