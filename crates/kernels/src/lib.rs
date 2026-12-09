//! Per-SM C-ABI sidecar CUDA kernel catalog, dynamic loader, and dispatch signatures
//! (`crates/kernels`, Cargo package `ember-kernels`).
//!
//! Architecture invariants (Owner decisions 2026-12-06 & 2026-12-07):
//! - Reuses Cozy's precompiled CUDA kernels from `cozy-runtime/kernels/csrc/` (`int8.convrot`,
//!   `fp8.rowwise`, `w4a8.convrot`, `svdq.nvfp4`, `fa3`, `fa2`/`cuDNN SDPA`, `attn4`, `sage3`,
//!   fused `rms_rope`, `conv8`) with zero Python, PyTorch, or Triton dependency.
//! - Ships **per-SM C-ABI sidecar shared libraries** (`libember_kernels_sm86.so`,
//!   `libember_kernels_sm89.so`, `libember_kernels_sm90.so`, `libember_kernels_sm120.so`;
//!   ~40–60 MiB per user GPU, ~150–250 MiB total across all SM targets) loaded at runtime via
//!   `libloading` with thin `extern "C"` wrappers around `cozy-runtime/kernels/csrc/` C++ host
//!   launchers — never embedded into Rust `.rodata` via `include_bytes!`.
//! - Raw `.fatbin` + `cuModuleLoad` is reserved for pure device elementwise kernels.

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod abi;
pub mod catalog;

pub use catalog::{
    KernelCategory, KernelDescriptor, KernelRegistry, NATIVE_KERNEL_INVENTORY, SmArch,
    TARGET_BUNDLE_FOOTPRINT_MAX_MIB, TARGET_BUNDLE_FOOTPRINT_MIN_MIB,
    TARGET_PER_SM_SIDECAR_MAX_MIB, TARGET_PER_SM_SIDECAR_MIN_MIB,
};

use serde::{Deserialize, Serialize};

/// Crate-wide result alias for `ember-kernels`.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed error surface for `ember-kernels`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid kernel configuration: {0}")]
    Config(String),
    #[error("kernel dispatch error: {0}")]
    Kernel(String),
}

/// Supported precision & quantization lanes in `cozytensors/1` headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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
    /// Joint or self attention (`sage3`, `fa3`, or `attn4`).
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
