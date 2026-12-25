//! Precompiled per-SM CUDA/Metal kernel sidecars, C-ABI loader, declarative SM dispatch catalog,
//! bounded plan cache, and dispatch telemetry (`crates/strassen-kernels`, `xs-257`).
//!
//! Architecture invariants:
//! - Strict zero-Python, zero-PyTorch, zero-Triton C-ABI boundary.
//! - Ships per-SM C-ABI sidecar shared libraries (`libstrassen_kernels_sm*.so` / `.dll`) loaded
//!   at runtime via `libloading` — never embedded into Rust `.rodata` via `include_bytes!`.
//! - All `unsafe` dynamic symbol-loading FFI is confined strictly to [`abi`] and `cpu`.

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[doc(hidden)]
pub mod abi;
pub mod catalog;
#[cfg(feature = "cuda")]
pub mod cpu;
#[cfg(test)]
mod kernel_conventions_test;
pub mod pins;
pub mod plan_cache;
pub mod telemetry;

pub use abi::{
    LoadedSidecarIdentity, SIDECAR_ABI_VERSION, SIDECAR_SCHEMA_HASH, SidecarError,
    SidecarIdentitySource, SidecarKernelCapability, SidecarManifest,
    expected_arch_from_sidecar_filename, loaded_sidecar_identity, probe_sidecar_identity,
    validate_and_load_kernel_table,
};
#[cfg(feature = "cuda")]
pub use abi::{SidecarProbeInfo, probe_sidecar_abi, probe_sidecar_abi_version};
pub use catalog::{
    KernelCategory, KernelDescriptor, KernelRegistry, NATIVE_KERNEL_INVENTORY, SmArch,
    TARGET_BUNDLE_FOOTPRINT_MAX_MIB, TARGET_BUNDLE_FOOTPRINT_MIN_MIB,
    TARGET_PER_SM_SIDECAR_MAX_MIB, TARGET_PER_SM_SIDECAR_MIN_MIB, cublas_library_candidates,
    cublas_library_candidates_for_os, cublaslt_library_candidates,
    cublaslt_library_candidates_for_os, cuda_driver_library_candidates,
    cuda_driver_library_candidates_for_os, cuda_runtime_lib_search_dirs,
    cuda_runtime_library_candidates, cudart_library_candidates, cudart_library_candidates_for_os,
    cudnn_library_candidates, cudnn_library_candidates_for_os, discover_sidecar_path,
    nvrtc_library_candidates, nvrtc_library_candidates_for_os,
    sidecar_search_candidates, sidecar_search_candidates_with, windows_cublaslt_library_candidates,
    windows_cuda_dll_search_dirs, windows_dll_candidates_with,
};
pub use pins::{
    KERNEL_INPUT_HASH, KERNEL_PINS, KERNEL_PINS_STRICT, KernelPin, KernelPinsReport,
    OwnedKernelPin, current_pins_report, is_valid_sha256_hex, kernel_pin, kernel_pins_for_target,
};
pub use plan_cache::{
    BoundedLruPlanCache, DEFAULT_CUDNN_PLAN_CACHE_MAX_BYTES, DEFAULT_CUDNN_PLAN_CACHE_MAX_ENTRIES,
};
pub use telemetry::{KernelTier, TierDispatchSnapshot};

use serde::{Deserialize, Serialize};

/// Embedded upstream pin manifest (`UPSTREAM-PINS.toml`) audited by RC Step 0.
pub const UPSTREAM_PINS_TOML: &str = include_str!("../UPSTREAM-PINS.toml");

/// Crate-wide result alias for `strassen-kernels`.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed error surface for `strassen-kernels`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid configuration: {0}")]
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
    /// Quantized or dense linear projection.
    Linear {
        label: String,
        weight_key: String,
        in_features: usize,
        out_features: usize,
        lane: QuantLane,
    },
    /// Fused Q/K RMSNorm + RoPE.
    QkRmsNormRope {
        label: String,
        heads: usize,
        head_dim: usize,
        interleaved: bool,
    },
    /// Joint or self attention.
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
