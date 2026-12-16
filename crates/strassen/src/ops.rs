//! Architecture-aware high-level operator dispatch & execution helpers (`strassen::ops`).
//!
//! Encapsulates Cozy's GPU-verified SM dispatch rules (Ampere/Ada/Hopper/Blackwell datacenter
//! vs consumer SM120) so model crates in `crates/models/*` can select and invoke `linear`,
//! `sdpa`, and `conv2d` cleanly without duplicating SM-specific branching.

use serde::{Deserialize, Serialize};

use crate::kernels::catalog::{Fp8GemmStrategy, Int8GemmStrategy};
use crate::kernels::{QuantLane, SmArch};
use crate::{Error, Result};

/// Attention kernel backend selector shared across Strassen model runners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AttnBackend {
    /// Automatic per-SM selection: cuDNN 9 Flash SDPA on `sm_89`/`sm_90`/`sm_100`/`sm_103`/
    /// `sm_120`/`sm_121` when available, and portable PTX MMA FlashAttention-2 (`fa2`) on
    /// `sm_80`/`sm_86` (or whenever `libcudnn.so.9` is unavailable at runtime).
    #[default]
    Auto,
    /// High-occupancy SM80+ PTX MMA FlashAttention-2 (`strassen_flash_sdpa_bf16`).
    Fa2,
    /// Runtime-loaded cuDNN 9 Flash SDPA (`strassen_cudnn_sdpa_bf16`, falls back to `fa2` if unavailable).
    Cudnn,
    /// Exact FP32 online-softmax scalar reference (`strassen_flash_sdpa_bf16_scalar`).
    Scalar,
}

impl AttnBackend {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fa2" | "mma" | "flash" => Ok(Self::Fa2),
            "cudnn" | "cudnn9" => Ok(Self::Cudnn),
            "scalar" | "ref" => Ok(Self::Scalar),
            other => Err(Error::Config(format!(
                "unknown --attn-backend {other:?}; expected auto|fa2|cudnn|scalar"
            ))),
        }
    }

    /// Resolve `Auto` / `Cudnn` to the concrete kernel backend for `(sm_code, cudnn_available)`.
    pub fn resolve(self, sm_code: u32, cudnn_available: bool) -> Self {
        match self {
            Self::Auto => {
                let prefers_cudnn = SmArch::from_sm_code(sm_code)
                    .is_some_and(SmArch::prefers_cudnn_sdpa);
                if prefers_cudnn && cudnn_available {
                    Self::Cudnn
                } else {
                    Self::Fa2
                }
            }
            Self::Cudnn => {
                if cudnn_available {
                    Self::Cudnn
                } else {
                    Self::Fa2
                }
            }
            Self::Fa2 => Self::Fa2,
            Self::Scalar => Self::Scalar,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fa2 => "fa2",
            Self::Cudnn => "cudnn",
            Self::Scalar => "scalar",
        }
    }
}

/// Weight quantization lane selector shared across Strassen model runners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BenchWeightLane {
    /// Architecture-aware default: native `int8.convrot` on `sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120`
    /// when checkpoint & sidecar support it; dense BF16 on `sm_100`/`sm_103` (`tcgen05` UMMA)
    /// where legacy SM80 `int8.convrot` is slower than dense BF16.
    #[default]
    Auto,
    /// Dense BF16 weights (`cuBLASLt` BF16 Tensor Cores).
    Bf16,
    /// Native `int8.convrot` weights (`cozy_int8_rotate_quantize` + `cozy_int8_mma_sync_gemm`).
    Int8,
}

impl BenchWeightLane {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "int8" | "int8.convrot" | "int8-convrot" => Ok(Self::Int8),
            other => Err(Error::Config(format!(
                "unknown --lane {other:?}; expected auto|bf16|int8"
            ))),
        }
    }

    /// Whether `int8.convrot` execution should be enabled for `(sm_code, sidecar_has_int8)`.
    ///
    /// Driven directly by [`crate::kernels::catalog::ArchSpec::has_int8_tc`]: enabled on all
    /// INT8-capable SMs (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_100`/`sm_120`/`sm_121`, including
    /// `sm_100` `tcgen05` TMA INT8) when the sidecar exports INT8 kernels, and always disabled
    /// on `sm_103` (B300 lacks hardware INT8 Tensor Cores).
    pub fn resolve_allow_int8(self, sm_code: u32, sidecar_has_int8: bool) -> bool {
        let has_int8_tc = SmArch::from_sm_code(sm_code).is_none_or(|a| a.spec().has_int8_tc);
        if !has_int8_tc {
            return false;
        }
        match self {
            Self::Bf16 => false,
            Self::Int8 | Self::Auto => sidecar_has_int8,
        }
    }
}

/// Selected backend for a dense or quantized linear projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearBackend {
    /// Dense BF16 / FP16 Tensor Core GEMM via `cuBLASLt`.
    CublasLtBf16,
    /// `cozy-runtime` SM80+ Hadamard-rotated INT8 MMA GEMM (`int8.convrot`).
    CozyInt8ConvRot,
    /// Row-wise FP8 E4M3 Tensor Core GEMM via `cuBLASLt` / `cozy_fp8`.
    Fp8Rowwise,
    /// Per-tensor FP8 E4M3 Tensor Core GEMM via `cuBLASLt` (`SCALAR_32F`) / broadcast rowwise FP8.
    Fp8Tensorwise,
    /// Blackwell SM120 NVFP4 SVDQuant GEMM (`svdq.nvfp4`).
    SvdqNvfp4,
    /// Block-scaled plain NVFP4 GEMM (`nvfp4`).
    Nvfp4,
    /// Group-16 W4A8 ConvRot-256 `mma.sync` GEMM (`w4a8.convrot`).
    W4A8ConvRot,
}

/// Selected backend for scaled dot-product attention (SDPA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdpaBackend {
    /// Runtime-loaded cuDNN 9 Composite Flash SDPA (`sm_89`/`sm_90` WGMMA FA3 /
    /// `sm_100`/`sm_103` `tcgen05` UMMA / `sm_120`/`sm_121`, `head_dim <= 256`).
    Cudnn9Flash,
    /// Strassen PTX `mma.sync` FlashAttention-2 (`head_dim=128`, Ampere `sm_80`/`sm_86` or no-cuDNN fallback).
    StrassenFlashMma,
    /// Strassen scalar-tiled online-softmax SDPA fallback (arbitrary `head_dim`).
    StrassenFlashScalar,
}

/// Selected backend for NCHW 2D convolution (`SDXL`, `AutoencoderKL`, `FLUX.2 VAE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Conv2dBackend {
    /// Runtime-loaded cuDNN 9 Tensor Core BF16 Conv2d (`IMPLICIT_PRECOMP_GEMM`).
    Cudnn9TensorCore,
    /// Strip-tiled `im2col + cuBLASLt` BF16 fallback (bounded scratch memory).
    Im2ColCublasLt,
}

/// Choose the optimal linear execution backend for `(arch, lane, has_cozy_int8)`.
///
/// Matches our GPU-verified dispatch policy:
/// - Datacenter GPUs (`Sm90`, `Sm100`) run dense BF16 on `cuBLASLt` unless a quantized lane is
///   explicitly stored (`Fp8Rowwise`, `Int8ConvRot`, `SvdqNvfp4`).
/// - Consumer/prosumer GPUs (`Sm86`, `Sm89`, `Sm120`) use `CozyInt8ConvRot` for `Int8ConvRot`
///   lanes (when `has_cozy_int8`), `SvdqNvfp4` on SM120 for `SvdqNvfp4`, and `CublasLtBf16` for
///   dense weights.
pub fn select_linear_backend(
    arch: SmArch,
    lane: QuantLane,
    has_cozy_int8: bool,
) -> LinearBackend {
    let spec = arch.spec();
    match lane {
        QuantLane::Int8ConvRot if has_cozy_int8 && spec.has_int8_tc => {
            LinearBackend::CozyInt8ConvRot
        }
        QuantLane::Fp8Rowwise if spec.has_fp8_tc => LinearBackend::Fp8Rowwise,
        QuantLane::Fp8Tensorwise if spec.has_fp8_tc => LinearBackend::Fp8Tensorwise,
        QuantLane::SvdqNvfp4 if spec.has_nvfp4_tc => LinearBackend::SvdqNvfp4,
        QuantLane::Nvfp4 if spec.has_nvfp4_tc => LinearBackend::Nvfp4,
        QuantLane::W4A8ConvRot if has_cozy_int8 && spec.has_int8_tc => LinearBackend::W4A8ConvRot,
        _ => LinearBackend::CublasLtBf16,
    }
}

/// Recommend the default automatic weight quantization lane for `arch` when a model runner is
/// configured with `--lane auto`.
///
/// Unified with [`SmArch::preferred_auto_lane`]:
/// - `sm_103` (B300, no hardware INT8 Tensor Cores): `Fp8Rowwise` (`tcgen05` FP8).
/// - `sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_100`/`sm_120`/`sm_121`: `Int8ConvRot` whenever the
///   loaded sidecar exports Cozy INT8 kernels, otherwise dense `Bf16`.
pub fn recommended_auto_lane(arch: SmArch, has_cozy_int8: bool) -> QuantLane {
    arch.preferred_auto_lane(has_cozy_int8)
}

/// Choose the optimal BF16 SDPA backend for `(arch, head_dim, has_cudnn_sdpa)`.
///
/// - For `head_dim == 128`: Ada/Hopper/Blackwell (`prefers_cudnn_sdpa()`) prefer cuDNN 9 Flash
///   SDPA when available, while Ampere (`sm_80`/`sm_86`) uses Strassen's portable SM80 PTX MMA
///   FlashAttention-2 kernel (`StrassenFlashMma`).
/// - For all other cuDNN-supported head dimensions (`0 < head_dim <= 256` and divisible by 8,
///   including `40`, `64`, `72`, `80`, `96`, `160`, `192`, `256`): routes to `Cudnn9Flash` on
///   all SM architectures (including Ampere `sm_80`/`sm_86`) whenever cuDNN 9 is available,
///   avoiding scalar warp-dot fallback on SigLIP2 (`72`) and SDXL ControlNet (`40`).
/// - Above `256`, non-multiple-of-8 head dims, or when cuDNN 9 is unavailable for non-128 dims:
///   `StrassenFlashScalar`.
pub fn select_sdpa_backend(
    arch: SmArch,
    head_dim: usize,
    has_cudnn_sdpa: bool,
) -> SdpaBackend {
    if head_dim == 128 {
        if has_cudnn_sdpa && arch.prefers_cudnn_sdpa() {
            return SdpaBackend::Cudnn9Flash;
        }
        return SdpaBackend::StrassenFlashMma;
    }
    if has_cudnn_sdpa && head_dim > 0 && head_dim <= 256 && head_dim.is_multiple_of(8) {
        SdpaBackend::Cudnn9Flash
    } else {
        SdpaBackend::StrassenFlashScalar
    }
}

/// Choose the optimal BF16 Conv2d backend given runtime `libcudnn.so.9` availability.
#[inline]
pub fn select_conv2d_backend(has_cudnn_conv2d: bool) -> Conv2dBackend {
    if has_cudnn_conv2d {
        Conv2dBackend::Cudnn9TensorCore
    } else {
        Conv2dBackend::Im2ColCublasLt
    }
}

/// Snapshot of optional quantized/TMA/SVDQ/Conv8/RMS-RoPE kernel capabilities exported by
/// the loaded per-SM sidecar library (xs-234 Slice 3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantKernelCapabilities {
    pub has_int8_convrot: bool,
    pub has_int8_tma_gemm: bool,
    pub has_int8_gemv: bool,
    pub has_fp8_gemm: bool,
    pub has_svdq: bool,
    pub has_w4a8: bool,
    pub has_nvfp4: bool,
    pub has_conv8: bool,
    pub has_rotate_prologue: bool,
    pub has_rms_rope: bool,
}

impl QuantKernelCapabilities {
    /// Probe all optional quantized kernel capabilities from a live [`crate::cuda_ffi::StrassenKernelOps`].
    #[cfg(feature = "cuda")]
    pub fn from_ops(ops: &crate::cuda_ffi::StrassenKernelOps) -> Self {
        Self {
            has_int8_convrot: ops.has_int8_convrot(),
            has_int8_tma_gemm: ops.has_int8_tma_gemm(),
            has_int8_gemv: ops.has_int8_gemv(),
            has_fp8_gemm: ops.has_fp8_gemm(),
            has_svdq: ops.has_svdq(),
            has_w4a8: ops.has_w4a8(),
            has_nvfp4: ops.has_nvfp4(),
            has_conv8: ops.has_conv8(),
            has_rotate_prologue: ops.has_rotate_prologue(),
            has_rms_rope: ops.has_rms_rope(),
        }
    }
}

/// Selected FP8 rowwise Tensor Core GEMM family exported by `strassen_fp8_gemm` (`gemm/gemm_fp8.cu`)
/// or runtime cuBLASLt `OUTER_VEC_32F` (`try_linear_fp8_e4m3_rowwise`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8GemmFamily {
    /// Hopper `sm_90a` WGMMA FP8 fast-accum GEMM (`cozy_int8::wgmma::fp8_gemm`).
    Wgmma,
    /// Datacenter Blackwell `sm_100a`/`sm_103a` `tcgen05` FP8 GEMM (`cozy_int8::tcgen05::fp8_gemm`, 2.5–2.9 PF).
    Tcgen05,
    /// Consumer Blackwell `sm_120a`/`sm_121a` TMA `mma.sync` FP8 GEMM (`cozy_int8::mma_sync::fp8_gemm`).
    MmaSyncSm120,
    /// cuBLASLt rowwise `OUTER_VEC_32F` FP8 fast-accum GEMM (`sm_89` Ada RTX 4090/L40S, and Hopper
    /// `sm_90` for shapes `M >= 4096 && N >= 2048` where cuBLASLt beats CUTLASS WGMMA by 3–23%).
    CublasLtRowwise,
}

/// Hopper (`sm_90`) minimum `(M, N)` dimensions from which cuBLASLt rowwise FP8 (`OUTER_VEC_32F`,
/// `use_fast_accum=true`) beats CUTLASS WGMMA FP8 by 3–23% (mirrors `cozy-runtime` `FP8_CUBLASLT`).
pub const HOPPER_FP8_CUBLASLT_MIN_M: usize = 4096;
pub const HOPPER_FP8_CUBLASLT_MIN_N: usize = 2048;

/// Explicit W4A8 config code requesting weight unpack to INT8 followed by the arch's native INT8 GEMM
/// (mirrors `cozy-runtime` `prebuilt.UNPACK = 3`).
pub const W4A8_UNPACK_CONFIG: i32 = 3;
/// Minimum rows `M` from which unpacking W4A8 to INT8 beats the fused `mma.sync` kernel on
/// Ampere/Ada/consumer-Blackwell (`mma.sync` family; mirrors `cozy-runtime` `UNPACK_ROWS`).
pub const W4A8_UNPACK_ROWS_MMA_SYNC: usize = 2048;
/// Minimum rows `M` from which unpacking W4A8 to INT8 beats fused `mma.sync` on Hopper (`wgmma`, 2× faster).
pub const W4A8_UNPACK_ROWS_WGMMA: usize = 32;
/// Minimum rows `M` from which unpacking W4A8 to INT8 beats fused `mma.sync` on datacenter Blackwell (`tcgen05`).
pub const W4A8_UNPACK_ROWS_TCGEN05: usize = 32;

/// Selected execution strategy for a group-16 W4A8 ConvRot-256 linear projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum W4a8ExecPath {
    /// Fused register-unpack `mma.sync` W4A8 kernel (`strassen_w4a8_gemm`).
    FusedMmaSync,
    /// Unpack weights once to INT8 (`strassen_w4a8_unpack`) and run the family's native INT8 GEMM.
    UnpackToInt8(Int8GemmBackend),
}

/// Selected INT8 ConvRot linear backend for `linear_int8_best`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Int8GemmBackend {
    /// Single-launch fused rotate + quantize + INT8 GEMV for low-batch decode (`M <= 4`, `strassen_int8_gemv`).
    Gemv,
    /// Hopper `sm_90a` WGMMA TMA INT8 GEMM (`strassen_int8_tma_gemm`).
    TmaWgmma,
    /// Datacenter Blackwell `sm_100a` `tcgen05` TMA INT8 GEMM (`strassen_int8_tma_gemm`).
    TmaTcgen05,
    /// SM80+ `mma.sync` INT8 GEMM (`cozy_int8_mma_sync_gemm` on `sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`
    /// and fallback when TMA is unavailable).
    MmaSyncSm80,
}

/// Select the zero-PyTorch FP8 rowwise GEMM family for `(arch, has_fp8_gemm)`.
///
/// Returns `None` on architectures without `gemm_fp8.cu` (`sm_80`/`sm_86`/`sm_89`) or when the
/// loaded sidecar does not export `strassen_fp8_quantize` + `strassen_fp8_gemm` (e.g. Windows).
pub fn select_fp8_gemm_family(arch: SmArch, has_fp8_gemm: bool) -> Option<Fp8GemmFamily> {
    if !has_fp8_gemm {
        return None;
    }
    match arch.spec().fp8_gemm_strategy {
        Fp8GemmStrategy::WgmmaHybridCublasLt { .. } => Some(Fp8GemmFamily::Wgmma),
        Fp8GemmStrategy::Tcgen05 => Some(Fp8GemmFamily::Tcgen05),
        Fp8GemmStrategy::MmaSyncSm120 => Some(Fp8GemmFamily::MmaSyncSm120),
        Fp8GemmStrategy::CublasLtOnly | Fp8GemmStrategy::FusedDequantBf16 => None,
    }
}

/// Select the shape-aware FP8 rowwise GEMM family for `(arch, has_fp8_gemm, m, n)`, including
/// cuBLASLt `OUTER_VEC_32F` rowwise fast-accum dispatch driven by [`crate::kernels::catalog::ArchSpec`].
pub fn select_fp8_gemm_family_for_shape(
    arch: SmArch,
    has_fp8_gemm: bool,
    m: usize,
    n: usize,
) -> Option<Fp8GemmFamily> {
    match arch.spec().fp8_gemm_strategy {
        Fp8GemmStrategy::FusedDequantBf16 => None,
        Fp8GemmStrategy::CublasLtOnly => Some(Fp8GemmFamily::CublasLtRowwise),
        Fp8GemmStrategy::WgmmaHybridCublasLt {
            cublas_min_m,
            cublas_min_n,
        } => {
            if m >= cublas_min_m && n >= cublas_min_n {
                Some(Fp8GemmFamily::CublasLtRowwise)
            } else if has_fp8_gemm {
                Some(Fp8GemmFamily::Wgmma)
            } else {
                Some(Fp8GemmFamily::CublasLtRowwise)
            }
        }
        Fp8GemmStrategy::Tcgen05 => Some(if has_fp8_gemm {
            Fp8GemmFamily::Tcgen05
        } else {
            Fp8GemmFamily::CublasLtRowwise
        }),
        Fp8GemmStrategy::MmaSyncSm120 => Some(if has_fp8_gemm {
            Fp8GemmFamily::MmaSyncSm120
        } else {
            Fp8GemmFamily::CublasLtRowwise
        }),
    }
}

/// Minimum row count `M` at which unpacking group-16 W4A8 weights to INT8 and calling the arch's
/// native INT8 GEMM outperforms the fused `mma.sync` W4A8 kernel (`None` on `Sm103` B300 which
/// lacks hardware INT8 Tensor Cores).
#[inline]
pub const fn w4a8_unpack_rows_threshold(arch: SmArch) -> Option<usize> {
    arch.spec().w4a8_unpack_min_m
}

/// Select the fastest execution path for group-16 W4A8 ConvRot-256 given `(arch, m, k, config,
/// has_w4a8_unpack, caps)`:
/// - Returns `None` on architectures without INT8 Tensor Cores (`Sm103`), invalid `(m, k)`, or
///   when neither fused `w4a8_gemm` nor unpack is available.
/// - Selects [`W4a8ExecPath::UnpackToInt8`] when `has_w4a8_unpack` is true, a native INT8 GEMM
///   backend is available, and either `config == W4A8_UNPACK_CONFIG` (`3`) or `config < 0` with
///   `m >= w4a8_unpack_rows_threshold(arch)` (`32` on Hopper/B200, `2048` on Ampere/Ada/RTX 50).
/// - Otherwise selects [`W4a8ExecPath::FusedMmaSync`].
pub fn select_w4a8_exec_path(
    arch: SmArch,
    m: usize,
    k: usize,
    config: i32,
    has_w4a8_unpack: bool,
    caps: QuantKernelCapabilities,
) -> Option<W4a8ExecPath> {
    if !arch.spec().has_int8_tc || m == 0 || k == 0 || k > 32_768 || !k.is_multiple_of(256) {
        return None;
    }
    let wants_unpack = config == W4A8_UNPACK_CONFIG
        || (config < 0 && w4a8_unpack_rows_threshold(arch).is_some_and(|thr| m >= thr));
    if wants_unpack && has_w4a8_unpack {
        let int8_caps = QuantKernelCapabilities {
            has_int8_gemv: false,
            ..caps
        };
        if let Some(int8_backend) = select_int8_gemm_backend(arch, m, k, true, true, int8_caps) {
            return Some(W4a8ExecPath::UnpackToInt8(int8_backend));
        }
    }
    if config == W4A8_UNPACK_CONFIG {
        return None;
    }
    if caps.has_w4a8 {
        Some(W4a8ExecPath::FusedMmaSync)
    } else {
        None
    }
}

/// Select the best INT8 ConvRot linear kernel for `(arch, m, k, has_prologue, same_io_dtype, caps)`
/// driven directly by [`crate::kernels::catalog::ArchSpec::int8_gemm_strategy`].
pub fn select_int8_gemm_backend(
    arch: SmArch,
    m: usize,
    k: usize,
    has_prologue: bool,
    same_io_dtype: bool,
    caps: QuantKernelCapabilities,
) -> Option<Int8GemmBackend> {
    let spec = arch.spec();
    if !spec.has_int8_tc || m == 0 || k == 0 || k > 32_768 || !k.is_multiple_of(256) {
        return None;
    }
    // `cozy_int8::gemv` fits when M <= 4 and `M * K + M * (kGemvWarps + 1) * sizeof(float) <= 48 KiB`.
    let gemv_smem = m.saturating_mul(k).saturating_add(m.saturating_mul(36));
    if caps.has_int8_gemv
        && !has_prologue
        && same_io_dtype
        && m <= 4
        && gemv_smem <= 48 * 1024
    {
        return Some(Int8GemmBackend::Gemv);
    }
    match spec.int8_gemm_strategy {
        Int8GemmStrategy::Unsupported => None,
        Int8GemmStrategy::TmaWgmma if caps.has_int8_tma_gemm => Some(Int8GemmBackend::TmaWgmma),
        Int8GemmStrategy::TmaTcgen05 if caps.has_int8_tma_gemm => Some(Int8GemmBackend::TmaTcgen05),
        Int8GemmStrategy::MmaSync
        | Int8GemmStrategy::TmaWgmma
        | Int8GemmStrategy::TmaTcgen05
        | Int8GemmStrategy::TmaSm120
            if caps.has_int8_convrot =>
        {
            Some(Int8GemmBackend::MmaSyncSm80)
        }
        _ => None,
    }
}

/// Select the optimal linear backend for `(arch, lane, caps)` driven by [`crate::kernels::catalog::ArchSpec`].
pub fn select_quant_linear_backend(
    arch: SmArch,
    lane: QuantLane,
    caps: QuantKernelCapabilities,
) -> LinearBackend {
    let spec = arch.spec();
    match lane {
        QuantLane::Int8ConvRot
            if spec.has_int8_tc
                && ((spec.prefers_tma_int8 && caps.has_int8_tma_gemm) || caps.has_int8_convrot) =>
        {
            LinearBackend::CozyInt8ConvRot
        }
        QuantLane::Fp8Rowwise
            if select_fp8_gemm_family_for_shape(arch, caps.has_fp8_gemm, 1, 1).is_some() =>
        {
            LinearBackend::Fp8Rowwise
        }
        QuantLane::Fp8Tensorwise if spec.has_fp8_tc => LinearBackend::Fp8Tensorwise,
        QuantLane::SvdqNvfp4 if spec.has_nvfp4_tc && caps.has_svdq => LinearBackend::SvdqNvfp4,
        QuantLane::Nvfp4 if spec.has_nvfp4_tc && caps.has_nvfp4 => LinearBackend::Nvfp4,
        QuantLane::W4A8ConvRot if spec.has_int8_tc && caps.has_w4a8 => LinearBackend::W4A8ConvRot,
        _ => LinearBackend::CublasLtBf16,
    }
}

/// Recommend the highest-throughput quantization lane for `(arch, caps)` driven by [`crate::kernels::catalog::ArchSpec`]:
/// - `sm_100` (B200): `Fp8Rowwise` (`tcgen05`) when available, else `Int8ConvRot` (`tcgen05` TMA INT8), else `Bf16`.
/// - `sm_103` (B300): `Fp8Rowwise` (`tcgen05`) when available, else `Bf16` (no INT8 Tensor Cores).
/// - `sm_90` (H100/H200): `Fp8Rowwise` (WGMMA FP8) when available, else `Int8ConvRot` (WGMMA TMA), else `Bf16`.
/// - `sm_120`/`sm_121` (RTX 5090 / PRO 6000 / DGX Spark): `SvdqNvfp4` when available, else `Int8ConvRot`,
///   else `Fp8Rowwise`, else `Bf16`.
/// - `sm_80`/`sm_86`/`sm_89`: `Int8ConvRot` when available, else `Bf16`.
pub fn recommended_quant_lane(arch: SmArch, caps: QuantKernelCapabilities) -> QuantLane {
    let spec = arch.spec();
    match spec.default_quant_lane {
        QuantLane::Fp8Rowwise => {
            if caps.has_fp8_gemm {
                QuantLane::Fp8Rowwise
            } else if spec.prefers_tma_int8 && caps.has_int8_tma_gemm {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            }
        }
        QuantLane::SvdqNvfp4 => {
            if caps.has_svdq {
                QuantLane::SvdqNvfp4
            } else if spec.has_int8_tc && caps.has_int8_convrot {
                QuantLane::Int8ConvRot
            } else if spec.has_fp8_tc && caps.has_fp8_gemm {
                QuantLane::Fp8Rowwise
            } else {
                QuantLane::Bf16
            }
        }
        QuantLane::Int8ConvRot => {
            if spec.has_int8_tc && caps.has_int8_convrot {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            }
        }
        _ => QuantLane::Bf16,
    }
}

/// Select the preferred `conv/conv8.cu` tile config for `(arch, has_conv8)` from [`crate::kernels::catalog::ArchSpec`].
#[inline]
pub const fn select_conv8_config(arch: SmArch, has_conv8: bool) -> Option<i32> {
    if !has_conv8 {
        return None;
    }
    arch.spec().conv8_tile_config
}

/// Whether `(n, k, r)` satisfies `cozy_svdq::fits(N, K, R)` (`gemm/svdq.h`).
#[inline]
pub const fn svdq_shape_fits(n: usize, k: usize, r: usize) -> bool {
    n >= 128
        && n.is_multiple_of(128)
        && (n / 128) <= 65_535
        && k > 0
        && k.is_multiple_of(64)
        && matches!(r, 32 | 64 | 128)
}

/// Validate `rms_rope.cu` parameters matching `cozy-runtime/kernels/csrc/norm.cpp` and
/// `dtype_dispatch.cuh` so invalid dtype codes, null `k_scale`, or unsupported head/rotary
/// dimensions are rejected in Rust before entering C++.
///
/// Returns `Ok(has_k)` where `has_k` is `true` iff `(has_k_in, has_k_scale, has_k_out)` are all
/// `true` and `false` iff all three are `false`.
#[allow(clippy::too_many_arguments)]
pub fn validate_rms_rope_params(
    has_k_in: bool,
    has_k_scale: bool,
    has_k_out: bool,
    head_dim: i64,
    rot_dim: i64,
    input_dtype_code: i32,
    freqs_dtype_code: i32,
    scale_dtype_code: i32,
) -> Result<bool> {
    let has_k = match (has_k_in, has_k_scale, has_k_out) {
        (true, true, true) => true,
        (false, false, false) => false,
        _ => {
            return Err(Error::Config(format!(
                "cozy_rms_rope requires (k, k_scale, k_out) to be all Some or all None (got k={has_k_in}, k_scale={has_k_scale}, k_out={has_k_out})"
            )));
        }
    };
    if input_dtype_code != 1 && input_dtype_code != 2 {
        return Err(Error::Config(format!(
            "cozy_rms_rope invalid input_dtype_code={input_dtype_code} (expected 1=FP16 or 2=BF16)"
        )));
    }
    if !(0..=2).contains(&freqs_dtype_code) {
        return Err(Error::Config(format!(
            "cozy_rms_rope invalid freqs_dtype_code={freqs_dtype_code} (expected 0=FP32, 1=FP16, or 2=BF16)"
        )));
    }
    if !(0..=2).contains(&scale_dtype_code) {
        return Err(Error::Config(format!(
            "cozy_rms_rope invalid scale_dtype_code={scale_dtype_code} (expected 0=FP32, 1=FP16, or 2=BF16)"
        )));
    }
    if head_dim < 32 || head_dim % 32 != 0 || head_dim > i64::from(i32::MAX) {
        return Err(Error::Config(format!(
            "cozy_rms_rope invalid head_dim={head_dim} (must be a positive multiple of 32 <= i32::MAX)"
        )));
    }
    if rot_dim <= 0 || rot_dim > head_dim || rot_dim % 2 != 0 {
        return Err(Error::Config(format!(
            "cozy_rms_rope invalid rot_dim={rot_dim} for head_dim={head_dim} (must be even and in 2..=head_dim)"
        )));
    }
    Ok(has_k)
}

/// Validate a [`crate::kernels::abi::CozyInt8Prologue`] against `cozy-runtime/kernels/csrc/gemm.cpp`
/// invariants and return `Ok(reads_packed_2k)`, which is `true` when the activation reads packed
/// `[M, 2*K]` rows (`ACT_SITU`, or `ACT_SWIGLU` with `up.is_null()`).
pub fn validate_prologue(prologue: &crate::kernels::abi::CozyInt8Prologue) -> Result<bool> {
    use crate::kernels::abi::CozyInt8Prologue as P;
    if !(P::NORM_NONE..=P::NORM_RMS).contains(&prologue.norm) {
        return Err(Error::Config(format!(
            "invalid CozyInt8Prologue norm={} (expected 0..=2)",
            prologue.norm
        )));
    }
    if !(P::ACT_NONE..=P::ACT_SWIGLU).contains(&prologue.activation) {
        return Err(Error::Config(format!(
            "invalid CozyInt8Prologue activation={} (expected 0..=4)",
            prologue.activation
        )));
    }
    if prologue.rows_per_entry < 1 {
        return Err(Error::Config(format!(
            "invalid CozyInt8Prologue rows_per_entry={} (must be >= 1)",
            prologue.rows_per_entry
        )));
    }
    let is_gated = matches!(prologue.activation, P::ACT_SITU | P::ACT_SWIGLU);
    if is_gated
        && (prologue.norm != P::NORM_NONE
            || !prologue.scale.is_null()
            || !prologue.shift.is_null())
    {
        return Err(Error::Config(
            "gated CozyInt8Prologue (SiTU/SwiGLU) cannot combine with norm, scale, or shift".into(),
        ));
    }
    if !prologue.up.is_null() && prologue.activation != P::ACT_SWIGLU {
        return Err(Error::Config(
            "CozyInt8Prologue.up may only be non-null when activation == ACT_SWIGLU".into(),
        ));
    }
    let reads_packed_2k = prologue.activation == P::ACT_SITU
        || (prologue.activation == P::ACT_SWIGLU && prologue.up.is_null());
    Ok(reads_packed_2k)
}

/// Validate shapes, alignment, prologue invariants, and `i32` bounds for `linear_fp8` and
/// `linear_int8_best`. Returns validated `(m, n, k)` as `(i32, i32, i32)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_quant_linear_shapes(
    op_name: &str,
    x_dims: &[usize],
    w_dims: &[usize],
    out_dims: &[usize],
    q_act_numel: usize,
    act_scales_numel: usize,
    w_scale_numel: usize,
    k_align: usize,
    prologue: Option<&crate::kernels::abi::CozyInt8Prologue>,
) -> Result<(i32, i32, i32)> {
    let reads_packed_2k = match prologue {
        Some(p) => validate_prologue(p)?,
        None => false,
    };
    if x_dims.len() != 2 || w_dims.len() != 2 || out_dims.len() != 2 {
        return Err(Error::Config(format!(
            "{op_name} expects 2D x/w/out views (got x={x_dims:?}, w={w_dims:?}, out={out_dims:?})"
        )));
    }
    let (m, x_k) = (x_dims[0], x_dims[1]);
    let (n, k) = (w_dims[0], w_dims[1]);
    if m == 0 || n == 0 || k == 0 {
        return Err(Error::Config(format!(
            "{op_name} requires positive dimensions (got m={m}, n={n}, k={k})"
        )));
    }
    let expected_x_k = if reads_packed_2k {
        k.checked_mul(2).ok_or_else(|| {
            Error::Config(format!("{op_name} gated input width overflow for k={k}"))
        })?
    } else {
        k
    };
    let mk = m.checked_mul(k).ok_or_else(|| {
        Error::Config(format!("{op_name} activation element count overflow ({m} * {k})"))
    })?;
    if x_k != expected_x_k
        || out_dims != [m, n]
        || q_act_numel < mk
        || act_scales_numel < m
        || w_scale_numel < n
        || k_align == 0
        || !k.is_multiple_of(k_align)
        || k > 32_768
    {
        return Err(Error::Config(format!(
            "{op_name} shape mismatch: x=[{m},{x_k}] (expected x_k={expected_x_k}), w=[{n},{k}] (align={k_align}), out={out_dims:?}, q_act={q_act_numel} (need >= {mk}), act_scales={act_scales_numel}, w_scale={w_scale_numel}"
        )));
    }
    let m_i32 = i32::try_from(m)
        .map_err(|_| Error::Config(format!("{op_name} m={m} exceeds i32::MAX")))?;
    let n_i32 = i32::try_from(n)
        .map_err(|_| Error::Config(format!("{op_name} n={n} exceeds i32::MAX")))?;
    let k_i32 = i32::try_from(k)
        .map_err(|_| Error::Config(format!("{op_name} k={k} exceeds i32::MAX")))?;
    Ok((m_i32, n_i32, k_i32))
}

/// Validate shapes and alignment for pre-quantized INT8 ConvRot linear execution
/// (`linear_int8_prepared` / `linear_w4a8_prepared`) where `q_act` (`[m, k]`) and `act_scales`
/// (`[m]`) were already produced by ConvRot-256 FWHT + INT8 quantization and are shared across
/// sibling projections (e.g. Q/K/V or gate+up). Returns validated `(m, n, k)` as `(i32, i32, i32)`.
pub fn validate_prepared_int8_linear_shapes(
    op_name: &str,
    q_act_dims: &[usize],
    act_scales_numel: usize,
    w_dims: &[usize],
    w_scale_numel: usize,
    out_dims: &[usize],
) -> Result<(i32, i32, i32)> {
    if q_act_dims.len() != 2 || w_dims.len() != 2 || out_dims.len() != 2 {
        return Err(Error::Config(format!(
            "{op_name} expects 2D q_act/w/out views (got q_act={q_act_dims:?}, w={w_dims:?}, out={out_dims:?})"
        )));
    }
    let (m, k) = (q_act_dims[0], q_act_dims[1]);
    let (n, wk) = (w_dims[0], w_dims[1]);
    if m == 0 || n == 0 || k == 0 {
        return Err(Error::Config(format!(
            "{op_name} requires positive dimensions (got m={m}, n={n}, k={k})"
        )));
    }
    if wk != k
        || out_dims != [m, n]
        || act_scales_numel < m
        || w_scale_numel < n
        || !k.is_multiple_of(256)
        || k > 32_768
    {
        return Err(Error::Config(format!(
            "{op_name} shape mismatch: q_act=[{m},{k}], w=[{n},{wk}], out={out_dims:?}, act_scales={act_scales_numel} (need >= {m}), w_scale={w_scale_numel} (need >= {n}), requires k % 256 == 0 and k <= 32768"
        )));
    }
    let m_i32 = i32::try_from(m)
        .map_err(|_| Error::Config(format!("{op_name} m={m} exceeds i32::MAX")))?;
    let n_i32 = i32::try_from(n)
        .map_err(|_| Error::Config(format!("{op_name} n={n} exceeds i32::MAX")))?;
    let k_i32 = i32::try_from(k)
        .map_err(|_| Error::Config(format!("{op_name} k={k} exceeds i32::MAX")))?;
    Ok((m_i32, n_i32, k_i32))
}

/// Validate shapes, alignment, prologue invariants, and buffer sizes for `linear_w4a8` (`w4a8.convrot`,
/// group-16 E4M3 group scales, ConvRot-256 rotated INT8 activations).
/// Returns validated `(m, n, k)` as `(i32, i32, i32)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_w4a8_shapes(
    x_dims: &[usize],
    out_dims: &[usize],
    q_act_numel: usize,
    act_scales_numel: usize,
    w_bytes: usize,
    group_scale_numel: usize,
    w_scale_numel: usize,
    codebook_numel: Option<usize>,
    prologue: Option<&crate::kernels::abi::CozyInt8Prologue>,
) -> Result<(i32, i32, i32)> {
    let reads_packed_2k = match prologue {
        Some(p) => validate_prologue(p)?,
        None => false,
    };
    if x_dims.len() != 2 || out_dims.len() != 2 {
        return Err(Error::Config(format!(
            "linear_w4a8 expects 2D x and out views (got x={x_dims:?}, out={out_dims:?})"
        )));
    }
    let (m, x_k) = (x_dims[0], x_dims[1]);
    let (out_m, n) = (out_dims[0], out_dims[1]);
    let k = if reads_packed_2k {
        if !x_k.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "linear_w4a8 gated prologue requires even x_k, got {x_k}"
            )));
        }
        x_k / 2
    } else {
        x_k
    };
    if m == 0
        || n < 8
        || !n.is_multiple_of(8)
        || k == 0
        || out_m != m
        || !k.is_multiple_of(256)
        || k > 32_768
    {
        return Err(Error::Config(format!(
            "linear_w4a8 shape invalid: x=[{m},{x_k}], out={out_dims:?} (requires m>0, n>=8, n%8==0, k>0, k%256==0, k<=32768)"
        )));
    }
    let mk = m
        .checked_mul(k)
        .ok_or_else(|| Error::Config("linear_w4a8 activation element count overflow".into()))?;
    let req_w_bytes = n
        .checked_mul(k / 2)
        .ok_or_else(|| Error::Config("linear_w4a8 weight byte count overflow".into()))?;
    let req_group_scales = n
        .checked_mul(k / 16)
        .ok_or_else(|| Error::Config("linear_w4a8 group_scale count overflow".into()))?;
    if q_act_numel < mk
        || act_scales_numel < m
        || w_bytes < req_w_bytes
        || group_scale_numel < req_group_scales
        || w_scale_numel < n
    {
        return Err(Error::Config(format!(
            "linear_w4a8 buffer too small for [{m},{k}]->[{m},{n}]: q_act={q_act_numel} (>={mk}), act_scales={act_scales_numel} (>={m}), w_bytes={w_bytes} (>={req_w_bytes}), group_scale={group_scale_numel} (>={req_group_scales}), w_scale={w_scale_numel} (>={n})"
        )));
    }
    if let Some(cb) = codebook_numel
        && cb < 16
    {
        return Err(Error::Config(format!(
            "linear_w4a8 codebook too small: got {cb}, need >= 16"
        )));
    }
    let m_i32 =
        i32::try_from(m).map_err(|_| Error::Config(format!("linear_w4a8 m={m} exceeds i32::MAX")))?;
    let n_i32 =
        i32::try_from(n).map_err(|_| Error::Config(format!("linear_w4a8 n={n} exceeds i32::MAX")))?;
    let k_i32 =
        i32::try_from(k).map_err(|_| Error::Config(format!("linear_w4a8 k={k} exceeds i32::MAX")))?;
    Ok((m_i32, n_i32, k_i32))
}

/// Validate shapes, alignment, and buffer sizes for plain block-scaled NVFP4 (`nvfp4`, block size 16).
/// Returns validated `(m, n, k)` as `(i32, i32, i32)`.
pub fn validate_nvfp4_shapes(
    x_dims: &[usize],
    out_dims: &[usize],
    w_bytes: usize,
    w_scale_numel: usize,
    w_scale_2_numel: usize,
) -> Result<(i32, i32, i32)> {
    if x_dims.len() != 2 || out_dims.len() != 2 {
        return Err(Error::Config(format!(
            "linear_nvfp4 expects 2D x and out views (got x={x_dims:?}, out={out_dims:?})"
        )));
    }
    let (m, k) = (x_dims[0], x_dims[1]);
    let (out_m, n) = (out_dims[0], out_dims[1]);
    if m == 0 || n == 0 || k == 0 || out_m != m || !k.is_multiple_of(16) {
        return Err(Error::Config(format!(
            "linear_nvfp4 shape invalid: x=[{m},{k}], out={out_dims:?} (requires m>0, n>0, k>0, k%16==0)"
        )));
    }
    let req_w_bytes = n
        .checked_mul(k / 2)
        .ok_or_else(|| Error::Config("linear_nvfp4 weight byte count overflow".into()))?;
    let req_w_scales = n
        .checked_mul(k / 16)
        .ok_or_else(|| Error::Config("linear_nvfp4 scale count overflow".into()))?;
    if w_bytes < req_w_bytes || w_scale_numel < req_w_scales || w_scale_2_numel < 1 {
        return Err(Error::Config(format!(
            "linear_nvfp4 buffer too small for [{m},{k}]->[{m},{n}]: w_bytes={w_bytes} (>={req_w_bytes}), w_scale={w_scale_numel} (>={req_w_scales}), scale_2={w_scale_2_numel} (>=1)"
        )));
    }
    let m_i32 = i32::try_from(m)
        .map_err(|_| Error::Config(format!("linear_nvfp4 m={m} exceeds i32::MAX")))?;
    let n_i32 = i32::try_from(n)
        .map_err(|_| Error::Config(format!("linear_nvfp4 n={n} exceeds i32::MAX")))?;
    let k_i32 = i32::try_from(k)
        .map_err(|_| Error::Config(format!("linear_nvfp4 k={k} exceeds i32::MAX")))?;
    Ok((m_i32, n_i32, k_i32))
}

/// Validate `conv8_quant` voxel partitioning (`per_n >= 1`, `voxels >= 0`, `voxels % per_n == 0`).
pub fn validate_conv8_quant_params(voxels: i64, per_n: i64) -> Result<()> {
    if per_n < 1 || voxels < 0 || voxels % per_n != 0 {
        return Err(Error::Config(format!(
            "conv8_quant invalid voxels/per_n: voxels={voxels}, per_n={per_n} (requires per_n >= 1, voxels >= 0, voxels % per_n == 0)"
        )));
    }
    Ok(())
}

/// Validated `i32` dimensions for `strassen_conv8` (`conv/conv8.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv8ValidatedDims {
    pub n: i32,
    pub d: i32,
    pub h: i32,
    pub wd: i32,
    pub c: i32,
    pub k_out: i32,
    pub z: i32,
    pub p: i32,
    pub q_out: i32,
}

/// Validate all `conv.cpp:84-87` NDHWC `conv8` invariants (kernel extents, padding, channel/filter
/// alignment, exact spatial padding equations, `n*z*p*q <= i32::MAX`, and scale buffer sizes).
#[allow(clippy::too_many_arguments)]
pub fn validate_conv8_3d_shapes(
    x_dims: &[usize],
    w_dims: &[usize],
    out_dims: &[usize],
    x_scales_numel: usize,
    w_scales_numel: usize,
    kernel_trs: (i32, i32, i32),
    pad_trs: (i32, i32, i32),
    ws_tap: bool,
) -> Result<Conv8ValidatedDims> {
    if x_dims.len() != 5 || w_dims.len() != 3 || out_dims.len() != 5 {
        return Err(Error::Config(format!(
            "conv8_3d expects 5D NDHWC x_q/out and 3D [K, taps, C] w_q (got x_q={x_dims:?}, w_q={w_dims:?}, out={out_dims:?})"
        )));
    }
    let (t, r, s) = kernel_trs;
    let (pt, pr, ps) = pad_trs;
    if !(1..=8).contains(&t) || !(1..=8).contains(&r) || !(1..=8).contains(&s) {
        return Err(Error::Config(format!(
            "conv8_3d kernel_trs={kernel_trs:?} must have each extent in 1..=8"
        )));
    }
    if pt < 0 || pr < 0 || ps < 0 {
        return Err(Error::Config(format!(
            "conv8_3d pad_trs={pad_trs:?} must be non-negative"
        )));
    }
    let (n, d, h, wd, c) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
    let (k_out, taps, w_c) = (w_dims[0], w_dims[1], w_dims[2]);
    let (out_n, z, p, q_out, out_k) = (
        out_dims[0],
        out_dims[1],
        out_dims[2],
        out_dims[3],
        out_dims[4],
    );
    if n == 0 || d == 0 || h == 0 || wd == 0 || c == 0 || k_out == 0 || z == 0 || p == 0 || q_out == 0
    {
        return Err(Error::Config(format!(
            "conv8_3d requires strictly positive dimensions (got x_q={x_dims:?}, w_q={w_dims:?}, out={out_dims:?})"
        )));
    }
    if !c.is_multiple_of(64) || !k_out.is_multiple_of(8) {
        return Err(Error::Config(format!(
            "conv8_3d requires c % 64 == 0 and k_out % 8 == 0 (got c={c}, k_out={k_out})"
        )));
    }
    let expected_taps = (t as usize) * (r as usize) * (s as usize);
    if w_c != c || taps != expected_taps || out_n != n || out_k != k_out {
        return Err(Error::Config(format!(
            "conv8_3d shape mismatch: x_q={x_dims:?}, w_q={w_dims:?} (expected taps={expected_taps}), out={out_dims:?}"
        )));
    }

    let to_i32 = |name: &str, v: usize| -> Result<i32> {
        i32::try_from(v)
            .map_err(|_| Error::Config(format!("conv8_3d {name}={v} exceeds i32::MAX")))
    };
    let dims = Conv8ValidatedDims {
        n: to_i32("n", n)?,
        d: to_i32("d", d)?,
        h: to_i32("h", h)?,
        wd: to_i32("wd", wd)?,
        c: to_i32("c", c)?,
        k_out: to_i32("k_out", k_out)?,
        z: to_i32("z", z)?,
        p: to_i32("p", p)?,
        q_out: to_i32("q_out", q_out)?,
    };

    let out_voxels = n
        .checked_mul(z)
        .and_then(|v| v.checked_mul(p))
        .and_then(|v| v.checked_mul(q_out))
        .ok_or_else(|| Error::Config("conv8_3d output voxel count n*z*p*q overflowed".into()))?;
    if out_voxels > i32::MAX as usize {
        return Err(Error::Config(format!(
            "conv8_3d output voxel count n*z*p*q={out_voxels} exceeds i32::MAX"
        )));
    }

    // Stride-1 padding equations matching `conv8.cuh`:
    // - Spatial (symmetric): `p + r - 1 - 2*pr == h`, `q + s - 1 - 2*ps == w`.
    // - Temporal: `conv8.cuh` indexes strictly via left-padding `pt` and explicit output extent `z`,
    //   supporting BOTH symmetric (`z + t - 1 - 2*pt == d`) and causal left-only (`z + t - 1 - pt == d`).
    let sym_pad_ok = |out_ext: i32, kern: i32, pad: i32, in_ext: i32| -> bool {
        i64::from(out_ext) + i64::from(kern) - 1 - 2 * i64::from(pad) == i64::from(in_ext)
    };
    let temporal_pad_ok = sym_pad_ok(dims.z, t, pt, dims.d)
        || (i64::from(dims.z) + i64::from(t) - 1 - i64::from(pt) == i64::from(dims.d));
    if !temporal_pad_ok
        || !sym_pad_ok(dims.p, r, pr, dims.h)
        || !sym_pad_ok(dims.q_out, s, ps, dims.wd)
    {
        return Err(Error::Config(format!(
            "conv8_3d spatial/padding mismatch: in=({d},{h},{wd}), out=({z},{p},{q_out}), kernel={kernel_trs:?}, pad={pad_trs:?}"
        )));
    }

    let in_voxels = n
        .checked_mul(d)
        .and_then(|v| v.checked_mul(h))
        .and_then(|v| v.checked_mul(wd))
        .ok_or_else(|| Error::Config("conv8_3d input voxel count n*d*h*w overflowed".into()))?;
    if x_scales_numel < in_voxels {
        return Err(Error::Config(format!(
            "conv8_3d x_scales too small: got {x_scales_numel}, need >= {in_voxels}"
        )));
    }
    let req_w_scales = if ws_tap {
        k_out
            .checked_mul(taps)
            .ok_or_else(|| Error::Config("conv8_3d w_scales count overflowed".into()))?
    } else {
        k_out
    };
    if w_scales_numel < req_w_scales {
        return Err(Error::Config(format!(
            "conv8_3d w_scales too small: got {w_scales_numel}, need >= {req_w_scales} (ws_tap={ws_tap})"
        )));
    }
    Ok(dims)
}

/// Validate shapes, `i32` bounds, and minimum buffer sizes for `linear_svdq` (`gemm/svdq.h`).
/// Returns validated `(m, n, k, rank)` as `(i32, i32, i32, i32)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_svdq_shapes(
    x_dims: &[usize],
    out_dims: &[usize],
    rank: usize,
    p_numel: usize,
    gx_numel: usize,
    gw_numel: usize,
    act_bytes: usize,
    ascales_numel: usize,
    la_numel: usize,
    w_bytes: usize,
    wscales_numel: usize,
    down_numel: usize,
    up_numel: usize,
) -> Result<(i32, i32, i32, i32)> {
    if x_dims.len() != 2 || out_dims.len() != 2 {
        return Err(Error::Config(format!(
            "linear_svdq expects 2D x and out views (got x={x_dims:?}, out={out_dims:?})"
        )));
    }
    let (m, k) = (x_dims[0], x_dims[1]);
    let n = out_dims[1];
    if m == 0 || out_dims[0] != m || !svdq_shape_fits(n, k, rank) {
        return Err(Error::Config(format!(
            "linear_svdq shape/rank unsupported: x=[{m},{k}], out={out_dims:?}, rank={rank} (requires m>0, N%128==0, K%64==0, R in {{32,64,128}})"
        )));
    }
    let m_i32 = i32::try_from(m)
        .map_err(|_| Error::Config(format!("linear_svdq m={m} exceeds i32::MAX")))?;
    let n_i32 = i32::try_from(n)
        .map_err(|_| Error::Config(format!("linear_svdq n={n} exceeds i32::MAX")))?;
    let k_i32 = i32::try_from(k)
        .map_err(|_| Error::Config(format!("linear_svdq k={k} exceeds i32::MAX")))?;
    let r_i32 = i32::try_from(rank)
        .map_err(|_| Error::Config(format!("linear_svdq rank={rank} exceeds i32::MAX")))?;

    if p_numel < k || gx_numel < 1 || gw_numel < 1 {
        return Err(Error::Config(format!(
            "linear_svdq scale buffer too small: p={p_numel} (need >= {k}), gx={gx_numel} (need >= 1), gw={gw_numel} (need >= 1)"
        )));
    }
    let rows_m = m
        .div_ceil(256)
        .checked_mul(256)
        .ok_or_else(|| Error::Config(format!("linear_svdq padded rows overflow for m={m}")))?;
    let req_act_bytes = rows_m
        .checked_mul(k / 2)
        .ok_or_else(|| Error::Config("linear_svdq act byte count overflow".into()))?;
    let req_ascales = rows_m
        .checked_mul(k / 16)
        .ok_or_else(|| Error::Config("linear_svdq ascales count overflow".into()))?;
    let req_la = rows_m
        .checked_mul(rank)
        .ok_or_else(|| Error::Config("linear_svdq la count overflow".into()))?;
    let req_w_bytes = n
        .checked_mul(k / 2)
        .ok_or_else(|| Error::Config("linear_svdq w byte count overflow".into()))?;
    let req_wscales = n
        .checked_mul(k / 16)
        .ok_or_else(|| Error::Config("linear_svdq wscales count overflow".into()))?;
    let req_down = rank
        .checked_mul(k)
        .ok_or_else(|| Error::Config("linear_svdq down count overflow".into()))?;
    let req_up = n
        .checked_mul(rank)
        .ok_or_else(|| Error::Config("linear_svdq up count overflow".into()))?;

    if act_bytes < req_act_bytes
        || ascales_numel < req_ascales
        || la_numel < req_la
        || w_bytes < req_w_bytes
        || wscales_numel < req_wscales
        || down_numel < req_down
        || up_numel < req_up
    {
        return Err(Error::Config(format!(
            "linear_svdq buffer too small (rows_m={rows_m}, n={n}, k={k}, r={rank}): act={act_bytes}B/{req_act_bytes}B, ascales={ascales_numel}/{req_ascales}, la={la_numel}/{req_la}, w={w_bytes}B/{req_w_bytes}B, wscales={wscales_numel}/{req_wscales}, down={down_numel}/{req_down}, up={up_numel}/{req_up}"
        )));
    }
    Ok((m_i32, n_i32, k_i32, r_i32))
}

/// High-level GPU operator helpers over [`crate::raw_tensor::TensorView`], [`crate::cuda_ffi::CublasLt`],
/// and [`crate::cuda_ffi::StrassenKernelOps`].
#[cfg(feature = "cuda")]
pub mod gpu {
    use crate::cuda_ffi::{
        CozyInt8Prologue, CublasLt, CublasLtRowwiseFp8Status, DeviceBuf, StrassenKernelOps,
        StreamHandle,
    };
    use crate::kernels::SmArch;
    use crate::ops::{
        Fp8GemmFamily, Int8GemmBackend, QuantKernelCapabilities, SdpaBackend, select_conv8_config,
        select_fp8_gemm_family, select_fp8_gemm_family_for_shape, select_int8_gemm_backend,
        select_sdpa_backend, validate_conv8_3d_shapes, validate_nvfp4_shapes,
        validate_prepared_int8_linear_shapes, validate_quant_linear_shapes, validate_svdq_shapes,
        validate_w4a8_shapes,
    };
    use crate::raw_tensor::{DType, TensorView};
    use crate::{Error, Result};

    /// Execute dense BF16 linear projection `y[m, n] = x[m, k] @ w[n, k]^T (+ bias[n])`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        x: &TensorView,
        w: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if x.dtype() != DType::Bf16 || w.dtype() != DType::Bf16 || out.dtype() != DType::Bf16 {
            return Err(Error::Config(format!(
                "linear_bf16 requires BF16 tensors (got x={}, w={}, out={})",
                x.dtype(),
                w.dtype(),
                out.dtype()
            )));
        }
        if x.dims().len() != 2 || w.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_bf16 expects 2D tensors (got x={:?}, w={:?}, out={:?})",
                x.dims(),
                w.dims(),
                out.dims()
            )));
        }
        let (m, k) = (x.dims()[0], x.dims()[1]);
        let (n, wk) = (w.dims()[0], w.dims()[1]);
        if wk != k || out.dims() != [m, n] {
            return Err(Error::Config(format!(
                "linear_bf16 shape mismatch: x=[{m},{k}], w=[{n},{wk}], out={:?}",
                out.dims()
            )));
        }
        if let Some(b) = bias {
            if b.dtype() != DType::Bf16 || b.numel() != n {
                return Err(Error::Config(format!(
                    "linear_bf16 bias mismatch: expected {n} BF16 elements, got {:?} ({})",
                    b.dims(),
                    b.dtype()
                )));
            }
            if !cublas.try_linear_bf16_with_bias(
                x.ptr(),
                w.ptr(),
                b.ptr(),
                out.ptr(),
                m,
                n,
                k,
                workspace,
                stream,
            )? {
                cublas.linear_bf16(x.ptr(), w.ptr(), out.ptr(), m, n, k, workspace, stream)?;
                ops.add_bias_bf16(out.ptr(), b.ptr(), m as i64, n as i32, stream)?;
            }
        } else {
            cublas.linear_bf16(x.ptr(), w.ptr(), out.ptr(), m, n, k, workspace, stream)?;
        }
        Ok(())
    }

    /// Execute dense FP16 linear projection `y[m, n] = x[m, k] @ w[n, k]^T (+ bias[n])`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp16(
        cublas: &CublasLt,
        x: &TensorView,
        w: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if x.dtype() != DType::Fp16 || w.dtype() != DType::Fp16 || out.dtype() != DType::Fp16 {
            return Err(Error::Config(format!(
                "linear_fp16 requires FP16 tensors (got x={}, w={}, out={})",
                x.dtype(),
                w.dtype(),
                out.dtype()
            )));
        }
        if x.dims().len() != 2 || w.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_fp16 expects 2D tensors (got x={:?}, w={:?}, out={:?})",
                x.dims(),
                w.dims(),
                out.dims()
            )));
        }
        let (m, k) = (x.dims()[0], x.dims()[1]);
        let (n, wk) = (w.dims()[0], w.dims()[1]);
        if wk != k || out.dims() != [m, n] {
            return Err(Error::Config(format!(
                "linear_fp16 shape mismatch: x=[{m},{k}], w=[{n},{wk}], out={:?}",
                out.dims()
            )));
        }
        if let Some(b) = bias {
            if b.dtype() != DType::Fp16 || b.numel() != n {
                return Err(Error::Config(format!(
                    "linear_fp16 bias mismatch: expected {n} FP16 elements, got {:?} ({})",
                    b.dims(),
                    b.dtype()
                )));
            }
            if !cublas.try_linear_fp16_with_bias(
                x.ptr(),
                w.ptr(),
                b.ptr(),
                out.ptr(),
                m,
                n,
                k,
                workspace,
                stream,
            )? {
                return Err(Error::Unsupported(format!(
                    "linear_fp16 bias epilogue unsupported by cuBLASLt for [{m},{k}]->[{m},{n}] (requires 16-byte aligned FP16 bias)"
                )));
            }
        } else {
            cublas.linear_fp16(x.ptr(), w.ptr(), out.ptr(), m, n, k, workspace, stream)?;
        }
        Ok(())
    }

    /// Execute strict IEEE-754 FP32 linear projection `y[m, n] = x[m, k] @ w[n, k]^T (+ bias[n])`
    /// using `cuBLASLt` `CUBLAS_COMPUTE_32F` (never TF32).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32(
        cublas: &CublasLt,
        conv_ops: Option<&crate::cuda_ffi::StrassenConvVaeOps>,
        x: &TensorView,
        w: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 || out.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_f32 requires F32 tensors (got x={}, w={}, out={})",
                x.dtype(),
                w.dtype(),
                out.dtype()
            )));
        }
        if x.dims().len() != 2 || w.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_f32 expects 2D tensors (got x={:?}, w={:?}, out={:?})",
                x.dims(),
                w.dims(),
                out.dims()
            )));
        }
        let (m, k) = (x.dims()[0], x.dims()[1]);
        let (n, wk) = (w.dims()[0], w.dims()[1]);
        if wk != k || out.dims() != [m, n] {
            return Err(Error::Config(format!(
                "linear_f32 shape mismatch: x=[{m},{k}], w=[{n},{wk}], out={:?}",
                out.dims()
            )));
        }
        cublas.linear_f32(x.ptr(), w.ptr(), out.ptr(), m, n, k, workspace, stream)?;
        if let Some(b) = bias {
            if b.dtype() != DType::F32 || b.numel() != n {
                return Err(Error::Config(format!(
                    "linear_f32 bias mismatch: expected {n} F32 elements, got {:?} ({})",
                    b.dims(),
                    b.dtype()
                )));
            }
            let c_ops = conv_ops.ok_or_else(|| {
                Error::Kernel("CUDA linear_f32 bias requires strassen_conv_vae bundle".into())
            })?;
            c_ops.add_bias_f32(out.ptr(), b.ptr(), m, n, stream)?;
        }
        Ok(())
    }

    /// Execute SM-aware BF16 SDPA on contiguous `[batch, seq, heads, head_dim]` tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16(
        ops: &StrassenKernelOps,
        arch: SmArch,
        q: &TensorView,
        k: &TensorView,
        v: &TensorView,
        out: &TensorView,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<SdpaBackend> {
        if q.dims().len() != 4 || k.dims().len() != 4 || v.dims().len() != 4 || out.dims().len() != 4
        {
            return Err(Error::Config(format!(
                "sdpa_bf16 expects 4D [B, S, H, D] views (got q={:?}, k={:?}, v={:?}, out={:?})",
                q.dims(),
                k.dims(),
                v.dims(),
                out.dims()
            )));
        }
        let (batch, seq_q, heads, head_dim) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let seq_k = k.dims()[1];
        if k.dims() != [batch, seq_k, heads, head_dim]
            || v.dims() != [batch, seq_k, heads, head_dim]
            || out.dims() != [batch, seq_q, heads, head_dim]
        {
            return Err(Error::Config(format!(
                "sdpa_bf16 shape mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
                q.dims(),
                k.dims(),
                v.dims(),
                out.dims()
            )));
        }
        let stride = (heads * head_dim) as i64;
        let backend = select_sdpa_backend(arch, head_dim, ops.cudnn_sdpa_available());
        match backend {
            SdpaBackend::Cudnn9Flash => {
                ops.cudnn_sdpa_bf16(
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    out.ptr(),
                    batch as i32,
                    heads as i32,
                    seq_q as i32,
                    seq_k as i32,
                    head_dim as i32,
                    stride,
                    stride,
                    stride,
                    stride,
                    scale,
                    stream,
                )?;
            }
            SdpaBackend::StrassenFlashMma => {
                ops.flash_sdpa_bf16(
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    out.ptr(),
                    batch as i32,
                    heads as i32,
                    seq_q as i32,
                    seq_k as i32,
                    head_dim as i32,
                    stride,
                    stride,
                    stride,
                    stride,
                    scale,
                    stream,
                )?;
            }
            SdpaBackend::StrassenFlashScalar => {
                ops.flash_sdpa_bf16_scalar(
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    out.ptr(),
                    batch as i32,
                    heads as i32,
                    seq_q as i32,
                    seq_k as i32,
                    head_dim as i32,
                    stride,
                    stride,
                    stride,
                    stride,
                    scale,
                    stream,
                )?;
            }
        }
        Ok(backend)
    }

    /// Execute cuDNN 9 Tensor Core BF16 NCHW Conv2d over validated 4D [`TensorView`]s.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_cudnn_bf16(
        ops: &StrassenKernelOps,
        x: &TensorView,
        w: &TensorView,
        y: &TensorView,
        stride: (i32, i32),
        pad: (i32, i32),
        dilation: (i32, i32),
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if x.dims().len() != 4 || w.dims().len() != 4 || y.dims().len() != 4 {
            return Err(Error::Config(format!(
                "conv2d_cudnn_bf16 expects 4D NCHW views (got x={:?}, w={:?}, y={:?})",
                x.dims(),
                w.dims(),
                y.dims()
            )));
        }
        let (n, c_in, h_in, w_in) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
        let (c_out, w_cin, kh, kw) = (w.dims()[0], w.dims()[1], w.dims()[2], w.dims()[3]);
        if w_cin != c_in || y.dims()[0] != n || y.dims()[1] != c_out {
            return Err(Error::Config(format!(
                "conv2d_cudnn_bf16 channel/batch mismatch: x={:?}, w={:?}, y={:?}",
                x.dims(),
                w.dims(),
                y.dims()
            )));
        }
        ops.cudnn_conv2d_bf16(
            x.ptr(),
            w.ptr(),
            y.ptr(),
            n as i32,
            c_in as i32,
            h_in as i32,
            w_in as i32,
            c_out as i32,
            kh as i32,
            kw as i32,
            stride.0,
            stride.1,
            pad.0,
            pad.1,
            dilation.0,
            dilation.1,
            workspace,
            stream,
        )
    }

    /// Execute cuDNN 9 NHWC Graph Tensor Core BF16 Conv2d over validated 4D NHWC [`TensorView`]s:
    /// `x_nhwc: [N, H_in, W_in, C_in]`, `w_nhwc: [C_out, kH, kW, C_in]`, `y_nhwc: [N, H_out, W_out, C_out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_cudnn_nhwc_bf16(
        ops: &StrassenKernelOps,
        x_nhwc: &TensorView,
        w_nhwc: &TensorView,
        y_nhwc: &TensorView,
        stride: (i32, i32),
        pad: (i32, i32),
        dilation: (i32, i32),
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if x_nhwc.dims().len() != 4 || w_nhwc.dims().len() != 4 || y_nhwc.dims().len() != 4 {
            return Err(Error::Config(format!(
                "conv2d_cudnn_nhwc_bf16 expects 4D NHWC/KRSC views (got x={:?}, w={:?}, y={:?})",
                x_nhwc.dims(),
                w_nhwc.dims(),
                y_nhwc.dims()
            )));
        }
        let (n, h_in, w_in, c_in) = (
            x_nhwc.dims()[0],
            x_nhwc.dims()[1],
            x_nhwc.dims()[2],
            x_nhwc.dims()[3],
        );
        let (c_out, kh, kw, w_cin) = (
            w_nhwc.dims()[0],
            w_nhwc.dims()[1],
            w_nhwc.dims()[2],
            w_nhwc.dims()[3],
        );
        if w_cin != c_in || y_nhwc.dims()[0] != n || y_nhwc.dims()[3] != c_out {
            return Err(Error::Config(format!(
                "conv2d_cudnn_nhwc_bf16 channel/batch mismatch: x={:?}, w={:?}, y={:?}",
                x_nhwc.dims(),
                w_nhwc.dims(),
                y_nhwc.dims()
            )));
        }
        ops.cudnn_conv2d_nhwc_bf16(
            x_nhwc.ptr(),
            w_nhwc.ptr(),
            y_nhwc.ptr(),
            n as i32,
            c_in as i32,
            h_in as i32,
            w_in as i32,
            c_out as i32,
            kh as i32,
            kw as i32,
            stride.0,
            stride.1,
            pad.0,
            pad.1,
            dilation.0,
            dilation.1,
            workspace,
            stream,
        )
    }

    /// Execute single-pass fused RMSNorm + AdaLN modulation over 2D `[rows, cols]` BF16 views.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_rmsnorm_bf16(
        ops: &StrassenKernelOps,
        out: &TensorView,
        x: &TensorView,
        weight: Option<&TensorView>,
        shift: Option<&TensorView>,
        scale: Option<&TensorView>,
        rows_per_mod: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if x.dtype() != DType::Bf16 || out.dtype() != DType::Bf16 {
            return Err(Error::Config(format!(
                "fused_adaln_rmsnorm_bf16 requires BF16 x/out (got x={}, out={})",
                x.dtype(),
                out.dtype()
            )));
        }
        if x.dims().len() != 2 || out.dims() != x.dims() {
            return Err(Error::Config(format!(
                "fused_adaln_rmsnorm_bf16 expects matching 2D [rows, cols] views (got x={:?}, out={:?})",
                x.dims(),
                out.dims()
            )));
        }
        let (rows, cols) = (x.dims()[0], x.dims()[1]);
        if let Some(w) = weight
            && (w.dtype() != DType::Bf16 || w.numel() != cols)
        {
            return Err(Error::Config(format!(
                "fused_adaln_rmsnorm_bf16 weight mismatch: expected {cols} BF16 elements, got {:?} ({})",
                w.dims(),
                w.dtype()
            )));
        }
        ops.fused_adaln_rmsnorm_bf16(
            out.ptr(),
            x.ptr(),
            weight.map(TensorView::ptr),
            shift.map(TensorView::ptr),
            scale.map(TensorView::ptr),
            rows as i64,
            cols as i32,
            rows_per_mod,
            eps,
            stream,
        )
    }

    /// Execute single-pass fused LayerNorm + AdaLN modulation over 2D `[rows, cols]` BF16 views.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_layernorm_bf16(
        ops: &StrassenKernelOps,
        out: &TensorView,
        x: &TensorView,
        weight: Option<&TensorView>,
        bias: Option<&TensorView>,
        shift: Option<&TensorView>,
        scale: Option<&TensorView>,
        rows_per_mod: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if x.dtype() != DType::Bf16 || out.dtype() != DType::Bf16 {
            return Err(Error::Config(format!(
                "fused_adaln_layernorm_bf16 requires BF16 x/out (got x={}, out={})",
                x.dtype(),
                out.dtype()
            )));
        }
        if x.dims().len() != 2 || out.dims() != x.dims() {
            return Err(Error::Config(format!(
                "fused_adaln_layernorm_bf16 expects matching 2D [rows, cols] views (got x={:?}, out={:?})",
                x.dims(),
                out.dims()
            )));
        }
        let (rows, cols) = (x.dims()[0], x.dims()[1]);
        for (name, opt) in [("weight", weight), ("bias", bias)] {
            if let Some(t) = opt
                && (t.dtype() != DType::Bf16 || t.numel() != cols)
            {
                return Err(Error::Config(format!(
                    "fused_adaln_layernorm_bf16 {name} mismatch: expected {cols} BF16 elements, got {:?} ({})",
                    t.dims(),
                    t.dtype()
                )));
            }
        }
        ops.fused_adaln_layernorm_bf16(
            out.ptr(),
            x.ptr(),
            weight.map(TensorView::ptr),
            bias.map(TensorView::ptr),
            shift.map(TensorView::ptr),
            scale.map(TensorView::ptr),
            rows as i64,
            cols as i32,
            rows_per_mod,
            eps,
            stream,
        )
    }

    /// Execute single-pass fused gated residual `out = residual + gate? * x` over 2D BF16 views.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_gate_residual_bf16(
        ops: &StrassenKernelOps,
        out: &TensorView,
        residual: &TensorView,
        x: &TensorView,
        gate: Option<&TensorView>,
        rows_per_gate: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        if out.dtype() != DType::Bf16 || residual.dtype() != DType::Bf16 || x.dtype() != DType::Bf16
        {
            return Err(Error::Config(format!(
                "fused_gate_residual_bf16 requires BF16 tensors (got out={}, residual={}, x={})",
                out.dtype(),
                residual.dtype(),
                x.dtype()
            )));
        }
        if x.dims().len() != 2 || residual.dims() != x.dims() || out.dims() != x.dims() {
            return Err(Error::Config(format!(
                "fused_gate_residual_bf16 expects matching 2D views (got out={:?}, residual={:?}, x={:?})",
                out.dims(),
                residual.dims(),
                x.dims()
            )));
        }
        let (rows, cols) = (x.dims()[0], x.dims()[1]);
        ops.fused_gate_residual_bf16(
            out.ptr(),
            residual.ptr(),
            x.ptr(),
            gate.map(TensorView::ptr),
            rows as i64,
            cols as i32,
            rows_per_gate,
            stream,
        )
    }

    /// Execute single-pass fused per-head Q/K RMSNorm + RoPE over contiguous 4D `[B, S, H, D]` views.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qk_rmsnorm_rope_bf16(
        ops: &StrassenKernelOps,
        q: &TensorView,
        k: Option<&TensorView>,
        q_weight: Option<&TensorView>,
        k_weight: Option<&TensorView>,
        cos_table: &TensorView,
        sin_table: &TensorView,
        rotary_dim: usize,
        interleaved: bool,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if q.dims().len() != 4 || q.dtype() != DType::Bf16 {
            return Err(Error::Config(format!(
                "fused_qk_rmsnorm_rope_bf16 expects 4D BF16 q [B, S, H, D] (got {:?}, {})",
                q.dims(),
                q.dtype()
            )));
        }
        if let Some(kt) = k
            && (kt.dims() != q.dims() || kt.dtype() != DType::Bf16)
        {
            return Err(Error::Config(format!(
                "fused_qk_rmsnorm_rope_bf16 k mismatch: expected {:?} bf16, got {:?} ({})",
                q.dims(),
                kt.dims(),
                kt.dtype()
            )));
        }
        if cos_table.dtype() != DType::F32 || sin_table.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "fused_qk_rmsnorm_rope_bf16 expects F32 cos/sin tables (got cos={}, sin={})",
                cos_table.dtype(),
                sin_table.dtype()
            )));
        }
        let (batch, seq, heads, head_dim) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let stride = (heads * head_dim) as i64;
        ops.fused_qk_rmsnorm_rope_bf16(
            q.ptr(),
            k.map(TensorView::ptr),
            q_weight.map(TensorView::ptr),
            k_weight.map(TensorView::ptr),
            cos_table.ptr(),
            sin_table.ptr(),
            batch as i32,
            seq as i32,
            heads as i32,
            head_dim as i32,
            rotary_dim as i32,
            stride,
            stride,
            interleaved,
            eps,
            stream,
        )
    }

    fn is_half_dtype(dtype: DType) -> Result<bool> {
        match dtype {
            DType::Bf16 => Ok(false),
            DType::Fp16 => Ok(true),
            other => Err(Error::Config(format!(
                "expected BF16 or FP16 tensor, got {other}"
            ))),
        }
    }

    /// Dispatch the FP8 rowwise GEMM half given pre-quantized `(q_act, act_scales)` and validated
    /// dimensions `(m, n, k)`. Routes Ada (`sm_89`) and Hopper (`sm_90`, `M >= 4096 && N >= 2048`)
    /// to cuBLASLt `OUTER_VEC_32F` with transparent fallback to sidecar `strassen_fp8_gemm` if
    /// runtime cuBLASLt returns `CUBLAS_STATUS_NOT_SUPPORTED`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_fp8_gemm(
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        arch: SmArch,
        q_act: &TensorView,
        act_scales: &TensorView,
        w: &TensorView,
        w_scale: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        out_half: bool,
        m_i32: i32,
        n_i32: i32,
        k_i32: i32,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<Fp8GemmFamily> {
        let (m, n, k) = (m_i32 as usize, n_i32 as usize, k_i32 as usize);
        let family =
            select_fp8_gemm_family_for_shape(arch, ops.has_fp8_gemm(), m, n).ok_or_else(|| {
                Error::Unsupported(format!(
                    "linear_fp8 unavailable on {arch:?} for [{m},{k}]->[{m},{n}] (sidecar has_fp8_gemm={})",
                    ops.has_fp8_gemm()
                ))
            })?;

        if family == Fp8GemmFamily::CublasLtRowwise {
            match cublas.try_linear_fp8_e4m3_rowwise(
                q_act.ptr(),
                w.ptr(),
                out.ptr(),
                act_scales.ptr(),
                w_scale.ptr(),
                bias.map(TensorView::ptr),
                out_half,
                m,
                n,
                k,
                true,
                workspace,
                stream,
            )? {
                CublasLtRowwiseFp8Status::Executed => {
                    return Ok(Fp8GemmFamily::CublasLtRowwise);
                }
                CublasLtRowwiseFp8Status::ExecutedNeedsBias => {
                    if let Some(b) = bias {
                        if !out_half {
                            ops.add_bias_bf16(out.ptr(), b.ptr(), m as i64, n as i32, stream)?;
                            return Ok(Fp8GemmFamily::CublasLtRowwise);
                        }
                    } else {
                        return Ok(Fp8GemmFamily::CublasLtRowwise);
                    }
                }
                CublasLtRowwiseFp8Status::Unsupported => {}
            }
            // Runtime cuBLASLt declined `OUTER_VEC_32F` (e.g. CUDA < 12.9): fall back cleanly to
            // sidecar CUTLASS `strassen_fp8_gemm` when available (e.g. Hopper `Sm90` WGMMA).
            let fallback = select_fp8_gemm_family(arch, ops.has_fp8_gemm()).ok_or_else(|| {
                Error::Unsupported(format!(
                    "cuBLASLt rowwise FP8 OUTER_VEC_32F unsupported on {arch:?} for [{m},{k}]->[{m},{n}] and no sidecar strassen_fp8_gemm fallback is available"
                ))
            })?;
            ops.fp8_gemm(
                q_act.ptr(),
                w.ptr(),
                act_scales.ptr(),
                w_scale.ptr(),
                bias.map(TensorView::ptr),
                out.ptr(),
                i64::from(n_i32),
                out_half,
                m_i32,
                n_i32,
                k_i32,
                sms,
                config,
                stream,
            )?;
            return Ok(fallback);
        }

        ops.fp8_gemm(
            q_act.ptr(),
            w.ptr(),
            act_scales.ptr(),
            w_scale.ptr(),
            bias.map(TensorView::ptr),
            out.ptr(),
            i64::from(n_i32),
            out_half,
            m_i32,
            n_i32,
            k_i32,
            sms,
            config,
            stream,
        )?;
        Ok(family)
    }

    /// Execute `SmArch`-aware FP8 E4M3 rowwise linear projection:
    /// `out[m, n] = (fp8_quant(prologue(x))[m, k] @ w[n, k]^T) * scales[m] * w_scale[n] + bias[n]?`.
    ///
    /// Dispatches shape-aware cuBLASLt `OUTER_VEC_32F` (Ada `sm_89` and Hopper `sm_90`
    /// `M >= 4096 && N >= 2048`), `sm_90a` WGMMA, `sm_100a`/`sm_103a` `tcgen05` (2.5–2.9 PF), or
    /// `sm_120a`/`sm_121a` TMA `mma.sync`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8(
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        arch: SmArch,
        x: &TensorView,
        q_act: &TensorView,
        act_scales: &TensorView,
        w: &TensorView,
        w_scale: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        prologue: Option<&CozyInt8Prologue>,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<Fp8GemmFamily> {
        if !ops.has_fp8_quantize() {
            return Err(Error::Unsupported(format!(
                "linear_fp8 unavailable on {arch:?} (sidecar has_fp8_quantize=false)"
            )));
        }
        let x_half = is_half_dtype(x.dtype())?;
        let out_half = is_half_dtype(out.dtype())?;
        if !matches!(q_act.dtype(), DType::Fp8E4m3 | DType::U8)
            || !matches!(w.dtype(), DType::Fp8E4m3 | DType::U8)
        {
            return Err(Error::Config(format!(
                "linear_fp8 requires FP8 E4M3/U8 q_act and w (got q_act={}, w={})",
                q_act.dtype(),
                w.dtype()
            )));
        }
        if act_scales.dtype() != DType::F32 || w_scale.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_fp8 requires F32 scales (got act_scales={}, w_scale={})",
                act_scales.dtype(),
                w_scale.dtype()
            )));
        }
        let (m_i32, n_i32, k_i32) = validate_quant_linear_shapes(
            "linear_fp8",
            x.dims(),
            w.dims(),
            out.dims(),
            q_act.numel(),
            act_scales.numel(),
            w_scale.numel(),
            16,
            prologue,
        )?;
        let (m, n) = (m_i32 as usize, n_i32 as usize);
        if select_fp8_gemm_family_for_shape(arch, ops.has_fp8_gemm(), m, n).is_none() {
            return Err(Error::Unsupported(format!(
                "linear_fp8 unavailable on {arch:?} for [{m},{}]->[{m},{n}] (sidecar has_fp8_gemm={})",
                k_i32,
                ops.has_fp8_gemm()
            )));
        }
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_fp8 bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        ops.fp8_quantize(
            x.ptr(),
            x_half,
            q_act.ptr(),
            act_scales.ptr(),
            m_i32,
            k_i32,
            prologue,
            stream,
        )?;
        dispatch_fp8_gemm(
            cublas, ops, arch, q_act, act_scales, w, w_scale, bias, out, out_half, m_i32, n_i32,
            k_i32, sms, config, workspace, stream,
        )
    }

    /// Execute `SmArch`-aware FP8 E4M3 rowwise GEMM reusing a pre-quantized `(q_act, act_scales)`
    /// pair (`PreparedFp8Input`, `quantize_once` across sibling Q/K/V or gate/up projections).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_prepared(
        cublas: &CublasLt,
        ops: &StrassenKernelOps,
        arch: SmArch,
        q_act: &TensorView,
        act_scales: &TensorView,
        w: &TensorView,
        w_scale: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<Fp8GemmFamily> {
        let out_half = is_half_dtype(out.dtype())?;
        if !matches!(q_act.dtype(), DType::Fp8E4m3 | DType::U8)
            || !matches!(w.dtype(), DType::Fp8E4m3 | DType::U8)
        {
            return Err(Error::Config(format!(
                "linear_fp8_prepared requires FP8 E4M3/U8 q_act and w (got q_act={}, w={})",
                q_act.dtype(),
                w.dtype()
            )));
        }
        if act_scales.dtype() != DType::F32 || w_scale.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_fp8_prepared requires F32 scales (got act_scales={}, w_scale={})",
                act_scales.dtype(),
                w_scale.dtype()
            )));
        }
        if q_act.dims().len() != 2 || w.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_fp8_prepared expects 2D q_act/w/out views (got q_act={:?}, w={:?}, out={:?})",
                q_act.dims(),
                w.dims(),
                out.dims()
            )));
        }
        let (m, k) = (q_act.dims()[0], q_act.dims()[1]);
        let (n, wk) = (w.dims()[0], w.dims()[1]);
        if m == 0
            || n == 0
            || k == 0
            || wk != k
            || out.dims() != [m, n]
            || !k.is_multiple_of(16)
            || k > 32_768
            || act_scales.numel() < m
            || w_scale.numel() < n
        {
            return Err(Error::Config(format!(
                "linear_fp8_prepared invalid shapes: q_act=[{m},{k}], w=[{n},{wk}], out={:?}, act_scales={}, w_scale={}",
                out.dims(),
                act_scales.numel(),
                w_scale.numel()
            )));
        }
        let m_i32 = i32::try_from(m)
            .map_err(|_| Error::Config(format!("linear_fp8_prepared m={m} exceeds i32::MAX")))?;
        let n_i32 = i32::try_from(n)
            .map_err(|_| Error::Config(format!("linear_fp8_prepared n={n} exceeds i32::MAX")))?;
        let k_i32 = i32::try_from(k)
            .map_err(|_| Error::Config(format!("linear_fp8_prepared k={k} exceeds i32::MAX")))?;
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_fp8_prepared bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        dispatch_fp8_gemm(
            cublas, ops, arch, q_act, act_scales, w, w_scale, bias, out, out_half, m_i32, n_i32,
            k_i32, sms, config, workspace, stream,
        )
    }

    /// Execute `SmArch`-aware INT8 ConvRot linear projection choosing the fastest compiled kernel:
    /// - One-launch `strassen_int8_gemv` for low-batch decode (`M <= 4`, no prologue, matching I/O dtype).
    /// - `strassen_int8_tma_gemm` on `sm_90` (WGMMA) and `sm_100` (`tcgen05`) when available.
    /// - `cozy_int8_mma_sync_gemm` (`gemm_sm80.cu`) on `sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`
    ///   (and fallback on `sm_90`/`sm_100` when TMA is unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_int8_best(
        ops: &StrassenKernelOps,
        arch: SmArch,
        x: &TensorView,
        q_act: &TensorView,
        act_scales: &TensorView,
        w: &TensorView,
        w_scale: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        prologue: Option<&CozyInt8Prologue>,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<Int8GemmBackend> {
        let x_half = is_half_dtype(x.dtype())?;
        let out_half = is_half_dtype(out.dtype())?;
        if q_act.dtype() != DType::I8 || w.dtype() != DType::I8 {
            return Err(Error::Config(format!(
                "linear_int8_best requires I8 q_act and w (got q_act={}, w={})",
                q_act.dtype(),
                w.dtype()
            )));
        }
        if act_scales.dtype() != DType::F32 || w_scale.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_int8_best requires F32 scales (got act_scales={}, w_scale={})",
                act_scales.dtype(),
                w_scale.dtype()
            )));
        }
        let (m_i32, n_i32, k_i32) = validate_quant_linear_shapes(
            "linear_int8_best",
            x.dims(),
            w.dims(),
            out.dims(),
            q_act.numel(),
            act_scales.numel(),
            w_scale.numel(),
            256,
            prologue,
        )?;
        let (m, n, k) = (m_i32 as usize, n_i32 as usize, k_i32 as usize);
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_int8_best bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        let caps = QuantKernelCapabilities::from_ops(ops);
        let backend = select_int8_gemm_backend(
            arch,
            m,
            k,
            prologue.is_some(),
            x_half == out_half,
            caps,
        )
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "linear_int8_best unavailable on {arch:?} for shape [{m},{k}] -> [{m},{n}] (caps={caps:?})"
            ))
        })?;

        if backend == Int8GemmBackend::Gemv {
            ops.int8_gemv(
                x.ptr(),
                x_half,
                w.ptr(),
                w_scale.ptr(),
                bias.map(TensorView::ptr),
                out.ptr(),
                out_half,
                m_i32,
                n_i32,
                k_i32,
                sms,
                stream,
            )?;
            return Ok(backend);
        }

        if let Some(p) = prologue {
            ops.rotate_quantize_prologue(
                x.ptr(),
                x_half,
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                p,
                stream,
            )?;
        } else if x_half {
            let empty = CozyInt8Prologue::default();
            ops.rotate_quantize_prologue(
                x.ptr(),
                true,
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                &empty,
                stream,
            )?;
        } else {
            ops.int8_rotate_quantize(
                x.ptr(),
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                None,
                stream,
            )?;
        }

        match backend {
            Int8GemmBackend::TmaWgmma | Int8GemmBackend::TmaTcgen05 => {
                ops.int8_tma_gemm(
                    q_act.ptr(),
                    w.ptr(),
                    act_scales.ptr(),
                    w_scale.ptr(),
                    bias.map(TensorView::ptr),
                    out.ptr(),
                    i64::from(n_i32),
                    out_half,
                    m_i32,
                    n_i32,
                    k_i32,
                    sms,
                    config,
                    workspace,
                    stream,
                )?;
            }
            Int8GemmBackend::MmaSyncSm80 => {
                ops.int8_mma_sync_gemm_with_bias(
                    q_act.ptr(),
                    w.ptr(),
                    act_scales.ptr(),
                    w_scale.ptr(),
                    bias.map(TensorView::ptr),
                    out.ptr(),
                    i64::from(n_i32),
                    out_half,
                    m_i32,
                    n_i32,
                    k_i32,
                    sms,
                    config,
                    workspace,
                    stream,
                )?;
            }
            Int8GemmBackend::Gemv => unreachable!("handled above"),
        }
        Ok(backend)
    }

    /// Quantize a BF16/FP16 activation `[m, k]` ONCE via ConvRot-256 Hadamard + per-row INT8
    /// scaling into `(q_act [m, k] I8, act_scales [m] F32)` so multiple sibling `Int8ConvRot`
    /// linears sharing `x` (e.g. `to_q`/`to_k`/`to_v` or `gate_proj`/`up_proj`) can skip
    /// redundant FWHT passes via [`linear_int8_prepared`].
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_int8_convrot(
        ops: &StrassenKernelOps,
        arch: SmArch,
        x: &TensorView,
        q_act: &TensorView,
        act_scales: &TensorView,
        prologue: Option<&CozyInt8Prologue>,
        stream: StreamHandle,
    ) -> Result<()> {
        if matches!(arch, SmArch::Sm103) {
            return Err(Error::Unsupported(
                "quantize_int8_convrot unavailable on Sm103 (no hardware INT8 Tensor Cores)".into(),
            ));
        }
        let x_half = is_half_dtype(x.dtype())?;
        if q_act.dtype() != DType::I8 || act_scales.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "quantize_int8_convrot requires I8 q_act and F32 act_scales (got q_act={}, act_scales={})",
                q_act.dtype(),
                act_scales.dtype()
            )));
        }
        if x.dims().len() != 2 || q_act.dims().len() != 2 {
            return Err(Error::Config(format!(
                "quantize_int8_convrot expects 2D x and q_act views (got x={:?}, q_act={:?})",
                x.dims(),
                q_act.dims()
            )));
        }
        let reads_packed_2k = match prologue {
            Some(p) => crate::ops::validate_prologue(p)?,
            None => false,
        };
        let (m, k) = (q_act.dims()[0], q_act.dims()[1]);
        let expected_x_k = if reads_packed_2k {
            k.checked_mul(2).ok_or_else(|| {
                Error::Config(format!("quantize_int8_convrot gated width overflow for k={k}"))
            })?
        } else {
            k
        };
        if m == 0
            || k == 0
            || x.dims()[0] != m
            || x.dims()[1] != expected_x_k
            || act_scales.numel() < m
            || !k.is_multiple_of(256)
            || k > 32_768
        {
            return Err(Error::Config(format!(
                "quantize_int8_convrot shape mismatch: x={:?} (expected [{m},{expected_x_k}]), q_act=[{m},{k}], act_scales={}",
                x.dims(),
                act_scales.numel()
            )));
        }
        let m_i32 = i32::try_from(m)
            .map_err(|_| Error::Config(format!("quantize_int8_convrot m={m} exceeds i32::MAX")))?;
        let k_i32 = i32::try_from(k)
            .map_err(|_| Error::Config(format!("quantize_int8_convrot k={k} exceeds i32::MAX")))?;
        if let Some(p) = prologue {
            ops.rotate_quantize_prologue(
                x.ptr(),
                x_half,
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                p,
                stream,
            )
        } else if x_half {
            let empty = CozyInt8Prologue::default();
            ops.rotate_quantize_prologue(
                x.ptr(),
                true,
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                &empty,
                stream,
            )
        } else {
            ops.int8_rotate_quantize(
                x.ptr(),
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                None,
                stream,
            )
        }
    }

    /// Execute an `Int8ConvRot` GEMM directly over already-rotated & quantized `(q_act, act_scales)`
    /// produced by [`quantize_int8_convrot`], skipping per-projection FWHT + quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_int8_prepared(
        ops: &StrassenKernelOps,
        arch: SmArch,
        q_act: &TensorView,
        act_scales: &TensorView,
        w: &TensorView,
        w_scale: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<Int8GemmBackend> {
        let out_half = is_half_dtype(out.dtype())?;
        if q_act.dtype() != DType::I8 || w.dtype() != DType::I8 {
            return Err(Error::Config(format!(
                "linear_int8_prepared requires I8 q_act and w (got q_act={}, w={})",
                q_act.dtype(),
                w.dtype()
            )));
        }
        if act_scales.dtype() != DType::F32 || w_scale.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_int8_prepared requires F32 scales (got act_scales={}, w_scale={})",
                act_scales.dtype(),
                w_scale.dtype()
            )));
        }
        let (m_i32, n_i32, k_i32) = validate_prepared_int8_linear_shapes(
            "linear_int8_prepared",
            q_act.dims(),
            act_scales.numel(),
            w.dims(),
            w_scale.numel(),
            out.dims(),
        )?;
        let (m, n, k) = (m_i32 as usize, n_i32 as usize, k_i32 as usize);
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_int8_prepared bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        let mut caps = QuantKernelCapabilities::from_ops(ops);
        // Prepared inputs are already rotated & quantized; always dispatch a GEMM backend (never GEMV).
        caps.has_int8_gemv = false;
        let backend = select_int8_gemm_backend(arch, m, k, false, true, caps).ok_or_else(|| {
            Error::Unsupported(format!(
                "linear_int8_prepared unavailable on {arch:?} for shape [{m},{k}] -> [{m},{n}] (caps={caps:?})"
            ))
        })?;
        match backend {
            Int8GemmBackend::TmaWgmma | Int8GemmBackend::TmaTcgen05 => {
                ops.int8_tma_gemm(
                    q_act.ptr(),
                    w.ptr(),
                    act_scales.ptr(),
                    w_scale.ptr(),
                    bias.map(TensorView::ptr),
                    out.ptr(),
                    i64::from(n_i32),
                    out_half,
                    m_i32,
                    n_i32,
                    k_i32,
                    sms,
                    config,
                    workspace,
                    stream,
                )?;
            }
            Int8GemmBackend::MmaSyncSm80 => {
                ops.int8_mma_sync_gemm_with_bias(
                    q_act.ptr(),
                    w.ptr(),
                    act_scales.ptr(),
                    w_scale.ptr(),
                    bias.map(TensorView::ptr),
                    out.ptr(),
                    i64::from(n_i32),
                    out_half,
                    m_i32,
                    n_i32,
                    k_i32,
                    sms,
                    config,
                    workspace,
                    stream,
                )?;
            }
            Int8GemmBackend::Gemv => unreachable!("has_int8_gemv disabled for prepared inputs"),
        }
        Ok(backend)
    }

    /// Execute Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121`) NVFP4 SVDQuant linear projection:
    /// `strassen_svdq_quantize` + `strassen_svdq_gemm`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_svdq(
        ops: &StrassenKernelOps,
        arch: SmArch,
        x: &TensorView,
        p: &TensorView,
        gx: &TensorView,
        down: &TensorView,
        act: &TensorView,
        ascales: &TensorView,
        la: &TensorView,
        w: &TensorView,
        wscales: &TensorView,
        gw: &TensorView,
        c: Option<&TensorView>,
        up: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        rank: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if !arch.supports_blackwell_fp4() || !ops.has_svdq() {
            return Err(Error::Unsupported(format!(
                "linear_svdq requires Blackwell sm100/sm103/sm120/sm121 and sidecar strassen_svdq_* (arch={arch:?}, has_svdq={})",
                ops.has_svdq()
            )));
        }
        let x_half = is_half_dtype(x.dtype())?;
        let out_half = is_half_dtype(out.dtype())?;
        if p.dtype() != DType::F32 || gx.dtype() != DType::F32 || gw.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_svdq requires F32 p/gx/gw scales (got p={}, gx={}, gw={})",
                p.dtype(),
                gx.dtype(),
                gw.dtype()
            )));
        }
        if down.dtype() != DType::Bf16 || up.dtype() != DType::Bf16 || la.dtype() != DType::Bf16 {
            return Err(Error::Config(format!(
                "linear_svdq requires BF16 down/up/la low-rank factors (got down={}, up={}, la={})",
                down.dtype(),
                up.dtype(),
                la.dtype()
            )));
        }
        let (m_i32, n_i32, k_i32, r_i32) = validate_svdq_shapes(
            x.dims(),
            out.dims(),
            rank,
            p.numel(),
            gx.numel(),
            gw.numel(),
            act.byte_len(),
            ascales.numel(),
            la.numel(),
            w.byte_len(),
            wscales.numel(),
            down.numel(),
            up.numel(),
        )?;
        let n = n_i32 as usize;
        if let Some(ct) = c
            && (ct.dtype() != DType::F32 || ct.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_svdq c scale mismatch: expected {n} F32 elements, got {:?} ({})",
                ct.dims(),
                ct.dtype()
            )));
        }
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_svdq bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        ops.svdq_quantize(
            x.ptr(),
            x_half,
            p.ptr(),
            gx.ptr(),
            down.ptr(),
            act.ptr(),
            ascales.ptr(),
            la.ptr(),
            m_i32,
            k_i32,
            r_i32,
            stream,
        )?;
        ops.svdq_gemm(
            act.ptr(),
            ascales.ptr(),
            w.ptr(),
            wscales.ptr(),
            gx.ptr(),
            gw.ptr(),
            c.map(TensorView::ptr),
            la.ptr(),
            up.ptr(),
            bias.map(TensorView::ptr),
            out.ptr(),
            out_half,
            m_i32,
            n_i32,
            k_i32,
            r_i32,
            stream,
        )
    }

    /// Execute group-16 W4A8 ConvRot-256 linear projection (`w4a8.convrot`):
    /// `cozy_int8_rotate_quantize` (with optional fused `CozyInt8Prologue`) + `strassen_w4a8_gemm`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_w4a8(
        ops: &StrassenKernelOps,
        arch: SmArch,
        x: &TensorView,
        q_act: &TensorView,
        act_scales: &TensorView,
        w: &TensorView,
        group_scale: &TensorView,
        w_scale: &TensorView,
        codebook: Option<&TensorView>,
        bias: Option<&TensorView>,
        out: &TensorView,
        prologue: Option<&CozyInt8Prologue>,
        config: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if matches!(arch, SmArch::Sm103) || !ops.has_w4a8() {
            return Err(Error::Unsupported(format!(
                "linear_w4a8 unavailable on {arch:?} (sidecar has_w4a8={})",
                ops.has_w4a8()
            )));
        }
        let x_half = is_half_dtype(x.dtype())?;
        let out_half = is_half_dtype(out.dtype())?;
        if q_act.dtype() != DType::I8 {
            return Err(Error::Config(format!(
                "linear_w4a8 requires I8 q_act (got {})",
                q_act.dtype()
            )));
        }
        if !matches!(w.dtype(), DType::U8 | DType::I8)
            || !matches!(group_scale.dtype(), DType::U8 | DType::Fp8E4m3)
        {
            return Err(Error::Config(format!(
                "linear_w4a8 requires U8/I8 w and U8/Fp8E4m3 group_scale (got w={}, group_scale={})",
                w.dtype(),
                group_scale.dtype()
            )));
        }
        if act_scales.dtype() != DType::F32 || w_scale.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_w4a8 requires F32 act_scales and w_scale (got act_scales={}, w_scale={})",
                act_scales.dtype(),
                w_scale.dtype()
            )));
        }
        if let Some(cb) = codebook
            && cb.dtype() != DType::F32
        {
            return Err(Error::Config(format!(
                "linear_w4a8 requires F32 codebook (got {})",
                cb.dtype()
            )));
        }
        let (m_i32, n_i32, k_i32) = validate_w4a8_shapes(
            x.dims(),
            out.dims(),
            q_act.numel(),
            act_scales.numel(),
            w.byte_len(),
            group_scale.numel(),
            w_scale.numel(),
            codebook.map(TensorView::numel),
            prologue,
        )?;
        if !out.ptr().is_multiple_of(16) {
            return Err(Error::Config(format!(
                "linear_w4a8 requires 16-byte aligned out pointer (got {:#x})",
                out.ptr()
            )));
        }
        let n = n_i32 as usize;
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_w4a8 bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        if let Some(p) = prologue {
            ops.rotate_quantize_prologue(
                x.ptr(),
                x_half,
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                p,
                stream,
            )?;
        } else if x_half {
            let empty = CozyInt8Prologue::default();
            ops.rotate_quantize_prologue(
                x.ptr(),
                true,
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                &empty,
                stream,
            )?;
        } else {
            ops.int8_rotate_quantize(
                x.ptr(),
                q_act.ptr(),
                act_scales.ptr(),
                m_i32,
                k_i32,
                None,
                stream,
            )?;
        }
        ops.w4a8_gemm(
            q_act.ptr(),
            w.ptr(),
            group_scale.ptr(),
            codebook.map(TensorView::ptr),
            act_scales.ptr(),
            w_scale.ptr(),
            bias.map(TensorView::ptr),
            out.ptr(),
            out_half,
            m_i32,
            n_i32,
            k_i32,
            config,
            stream,
        )
    }

    /// Execute plain block-scaled NVFP4 linear projection (`nvfp4`, block size 16):
    /// dispatches `strassen_nvfp4_gemm` on Blackwell `sm_100`/`sm_103`/`sm_120`/`sm_121` when exported by the sidecar,
    /// or returns an explicit `Error::Unsupported` naming the SM arch and missing symbol.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4(
        ops: &StrassenKernelOps,
        arch: SmArch,
        x: &TensorView,
        w: &TensorView,
        w_scale: &TensorView,
        w_scale_2: &TensorView,
        bias: Option<&TensorView>,
        out: &TensorView,
        stream: StreamHandle,
    ) -> Result<()> {
        if !arch.supports_blackwell_fp4() || !ops.has_nvfp4() {
            return Err(Error::Unsupported(format!(
                "linear_nvfp4 requires Blackwell sm100/sm103/sm120/sm121 and sidecar strassen_nvfp4_gemm (arch={arch:?}, has_nvfp4={})",
                ops.has_nvfp4()
            )));
        }
        let x_half = is_half_dtype(x.dtype())?;
        let out_half = is_half_dtype(out.dtype())?;
        if !matches!(w.dtype(), DType::U8 | DType::I8)
            || !matches!(w_scale.dtype(), DType::U8 | DType::Fp8E4m3)
        {
            return Err(Error::Config(format!(
                "linear_nvfp4 requires U8/I8 w and U8/Fp8E4m3 w_scale (got w={}, w_scale={})",
                w.dtype(),
                w_scale.dtype()
            )));
        }
        if w_scale_2.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_nvfp4 requires F32 scale_2 (got {})",
                w_scale_2.dtype()
            )));
        }
        let (m_i32, n_i32, k_i32) = validate_nvfp4_shapes(
            x.dims(),
            out.dims(),
            w.byte_len(),
            w_scale.numel(),
            w_scale_2.numel(),
        )?;
        let n = n_i32 as usize;
        if let Some(b) = bias
            && (b.dtype() != out.dtype() || b.numel() != n)
        {
            return Err(Error::Config(format!(
                "linear_nvfp4 bias mismatch: expected {n} {} elements, got {:?} ({})",
                out.dtype(),
                b.dims(),
                b.dtype()
            )));
        }
        ops.nvfp4_gemm(
            x.ptr(),
            x_half,
            w.ptr(),
            w_scale.ptr(),
            w_scale_2.ptr(),
            bias.map(TensorView::ptr),
            out.ptr(),
            out_half,
            m_i32,
            n_i32,
            k_i32,
            stream,
        )
    }

    /// Execute `SmArch`-aware NDHWC INT8 ConvRot 3D convolution (`strassen_conv8`), automatically
    /// selecting the per-SM tile config and falling back from config `2` (132 KiB) to config `0`
    /// (99 KiB) / config `1` (65 KiB) when opt-in shared memory or channel stride requires it.
    ///
    /// Tensor layouts match `conv/conv8.cuh`:
    /// - `x_q`: `[N, D, H, W, C]` (`I8`)
    /// - `x_scales`: `[N, D, H, W]` (`F32`)
    /// - `w_q`: `[K, T*R*S, C]` (`I8`)
    /// - `w_scales`: `[K, T*R*S]` (`F32`, `ws_tap = true`) or `[K]` (`F32`, `ws_tap = false`)
    /// - `out`: `[N, Z, P, Q, K]` (`BF16` or `FP16`)
    #[allow(clippy::too_many_arguments)]
    pub fn conv8_3d(
        ops: &StrassenKernelOps,
        arch: SmArch,
        x_q: &TensorView,
        x_scales: &TensorView,
        w_q: &TensorView,
        w_scales: &TensorView,
        bias: Option<&TensorView>,
        residual: Option<&TensorView>,
        out: &TensorView,
        kernel_trs: (i32, i32, i32),
        pad_trs: (i32, i32, i32),
        ws_tap: bool,
        stream: StreamHandle,
    ) -> Result<i32> {
        let primary_cfg = select_conv8_config(arch, ops.has_conv8()).ok_or_else(|| {
            Error::Unsupported(format!(
                "conv8_3d unavailable on {arch:?} (has_conv8={})",
                ops.has_conv8()
            ))
        })?;
        let out_half = is_half_dtype(out.dtype())?;
        if x_q.dtype() != DType::I8 || w_q.dtype() != DType::I8 {
            return Err(Error::Config(format!(
                "conv8_3d requires I8 x_q and w_q (got x_q={}, w_q={})",
                x_q.dtype(),
                w_q.dtype()
            )));
        }
        if x_scales.dtype() != DType::F32 || w_scales.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "conv8_3d requires F32 x_scales and w_scales (got x_scales={}, w_scales={})",
                x_scales.dtype(),
                w_scales.dtype()
            )));
        }
        let dims = validate_conv8_3d_shapes(
            x_q.dims(),
            w_q.dims(),
            out.dims(),
            x_scales.numel(),
            w_scales.numel(),
            kernel_trs,
            pad_trs,
            ws_tap,
        )?;
        let k_out = dims.k_out as usize;
        if let Some(b) = bias
            && (b.dtype() != DType::F32 || b.numel() != k_out)
        {
            return Err(Error::Config(format!(
                "conv8_3d bias mismatch: expected {k_out} F32 elements, got {:?} ({})",
                b.dims(),
                b.dtype()
            )));
        }
        if let Some(res) = residual
            && (res.dtype() != out.dtype() || res.dims() != out.dims())
        {
            return Err(Error::Config(format!(
                "conv8_3d residual mismatch: expected {:?} {}, got {:?} ({})",
                out.dims(),
                out.dtype(),
                res.dims(),
                res.dtype()
            )));
        }

        let candidates: &[i32] = if primary_cfg == 2 {
            &[2, 0, 1]
        } else {
            &[0, 1]
        };
        for &cfg in candidates {
            let launched = ops.conv8_try(
                x_q.ptr(),
                x_scales.ptr(),
                w_q.ptr(),
                w_scales.ptr(),
                bias.map(TensorView::ptr),
                residual.map(TensorView::ptr),
                out.ptr(),
                dims.n,
                dims.d,
                dims.h,
                dims.wd,
                dims.c,
                dims.k_out,
                kernel_trs.0,
                kernel_trs.1,
                kernel_trs.2,
                pad_trs.0,
                pad_trs.1,
                pad_trs.2,
                dims.z,
                dims.p,
                dims.q_out,
                ws_tap,
                out_half,
                cfg,
                stream,
            )?;
            if launched {
                return Ok(cfg);
            }
        }
        Err(Error::Unsupported(format!(
            "conv8_3d shape (C={}, K={}) not supported by any conv8 tile config on {arch:?}",
            dims.c, dims.k_out
        )))
    }
}

/// Exact CPU FP32-accumulated BF16 reference implementations matching `strassen_elementwise.cu`
/// and `strassen_cudnn.cu` for deterministic host-side mathematical parity verification.
pub mod reference {
    /// Round an IEEE-754 `f32` to BF16 (`u16`) using exact round-to-nearest-even.
    #[inline]
    pub fn f32_to_bf16_rn(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            // Preserve NaN payload and quiet bit.
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        (rounded >> 16) as u16
    }

    /// Widen a BF16 (`u16`) bit pattern back to exact `f32`.
    #[inline]
    pub fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }

    /// Reference for `strassen_fused_adaln_rmsnorm_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_rmsnorm_bf16(
        x: &[u16],
        weight: Option<&[u16]>,
        shift: Option<&[u16]>,
        scale: Option<&[u16]>,
        rows: usize,
        cols: usize,
        rows_per_mod: usize,
        eps: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * cols];
        for r in 0..rows {
            let row_in = &x[r * cols..(r + 1) * cols];
            let row_out = &mut out[r * cols..(r + 1) * cols];
            let mod_row = r.checked_div(rows_per_mod).unwrap_or(0);
            let sum_sq: f32 = row_in
                .iter()
                .map(|&b| {
                    let v = bf16_to_f32(b);
                    v * v
                })
                .sum();
            let inv_rms = 1.0_f32 / (sum_sq / (cols as f32) + eps).sqrt();
            for c in 0..cols {
                let w = weight.map_or(1.0_f32, |ws| bf16_to_f32(ws[c]));
                let norm = bf16_to_f32(row_in[c]) * inv_rms * w;
                let sc = scale.map_or(1.0_f32, |s| 1.0_f32 + bf16_to_f32(s[mod_row * cols + c]));
                let sh = shift.map_or(0.0_f32, |s| bf16_to_f32(s[mod_row * cols + c]));
                row_out[c] = f32_to_bf16_rn(norm.mul_add(sc, sh));
            }
        }
        out
    }

    /// Reference for `strassen_fused_adaln_layernorm_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_layernorm_bf16(
        x: &[u16],
        weight: Option<&[u16]>,
        bias: Option<&[u16]>,
        shift: Option<&[u16]>,
        scale: Option<&[u16]>,
        rows: usize,
        cols: usize,
        rows_per_mod: usize,
        eps: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * cols];
        for r in 0..rows {
            let row_in = &x[r * cols..(r + 1) * cols];
            let row_out = &mut out[r * cols..(r + 1) * cols];
            let mod_row = r.checked_div(rows_per_mod).unwrap_or(0);
            let mean: f32 = row_in.iter().map(|&b| bf16_to_f32(b)).sum::<f32>() / (cols as f32);
            let var: f32 = row_in
                .iter()
                .map(|&b| {
                    let d = bf16_to_f32(b) - mean;
                    d * d
                })
                .sum::<f32>()
                / (cols as f32);
            let inv_std = 1.0_f32 / (var + eps).sqrt();
            for c in 0..cols {
                let mut norm = (bf16_to_f32(row_in[c]) - mean) * inv_std;
                if weight.is_some() || bias.is_some() {
                    let w = weight.map_or(1.0_f32, |ws| bf16_to_f32(ws[c]));
                    let b = bias.map_or(0.0_f32, |bs| bf16_to_f32(bs[c]));
                    norm = norm.mul_add(w, b);
                }
                let sc = scale.map_or(1.0_f32, |s| 1.0_f32 + bf16_to_f32(s[mod_row * cols + c]));
                let sh = shift.map_or(0.0_f32, |s| bf16_to_f32(s[mod_row * cols + c]));
                row_out[c] = f32_to_bf16_rn(norm.mul_add(sc, sh));
            }
        }
        out
    }

    /// Reference for `strassen_fused_gate_residual_bf16`.
    pub fn fused_gate_residual_bf16(
        residual: &[u16],
        x: &[u16],
        gate: Option<&[u16]>,
        rows: usize,
        cols: usize,
        rows_per_gate: usize,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * cols];
        for r in 0..rows {
            let g_row = r.checked_div(rows_per_gate).unwrap_or(0);
            for c in 0..cols {
                let idx = r * cols + c;
                let rv = bf16_to_f32(residual[idx]);
                let xv = bf16_to_f32(x[idx]);
                let gv = gate.map_or(1.0_f32, |g| bf16_to_f32(g[g_row * cols + c]));
                out[idx] = f32_to_bf16_rn(gv.mul_add(xv, rv));
            }
        }
        out
    }

    /// Reference for `strassen_fused_qk_rmsnorm_rope_bf16` on a single `[B, S, H, D]` tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qk_rmsnorm_rope_bf16(
        buf: &mut [u16],
        weight: Option<&[u16]>,
        cos_table: &[f32],
        sin_table: &[f32],
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        interleaved: bool,
        eps: f32,
    ) {
        let eff_rot = if rotary_dim == 0 || rotary_dim > head_dim {
            head_dim
        } else {
            rotary_dim
        };
        let half_rot = eff_rot / 2;
        for b in 0..batch {
            for s in 0..seq {
                let cos_s = &cos_table[s * half_rot..(s + 1) * half_rot];
                let sin_s = &sin_table[s * half_rot..(s + 1) * half_rot];
                for h in 0..heads {
                    let base = ((b * seq + s) * heads + h) * head_dim;
                    let row = &mut buf[base..base + head_dim];
                    let sum_sq: f32 = row
                        .iter()
                        .map(|&v| {
                            let f = bf16_to_f32(v);
                            f * f
                        })
                        .sum();
                    let inv_rms = 1.0_f32 / (sum_sq / (head_dim as f32) + eps).sqrt();
                    let mut normed = vec![0.0_f32; head_dim];
                    for d in 0..head_dim {
                        let w = weight.map_or(1.0_f32, |ws| bf16_to_f32(ws[d]));
                        normed[d] = bf16_to_f32(row[d]) * inv_rms * w;
                    }
                    if interleaved {
                        for p in 0..(head_dim / 2) {
                            let x0 = normed[2 * p];
                            let x1 = normed[2 * p + 1];
                            if p < half_rot {
                                let c = cos_s[p];
                                let sv = sin_s[p];
                                row[2 * p] = f32_to_bf16_rn(x0 * c - x1 * sv);
                                row[2 * p + 1] = f32_to_bf16_rn(x0 * sv + x1 * c);
                            } else {
                                row[2 * p] = f32_to_bf16_rn(x0);
                                row[2 * p + 1] = f32_to_bf16_rn(x1);
                            }
                        }
                    } else {
                        for p in 0..half_rot {
                            let x0 = normed[p];
                            let x1 = normed[p + half_rot];
                            let c = cos_s[p];
                            let sv = sin_s[p];
                            row[p] = f32_to_bf16_rn(x0 * c - x1 * sv);
                            row[p + half_rot] = f32_to_bf16_rn(x0 * sv + x1 * c);
                        }
                        for d in eff_rot..head_dim {
                            row[d] = f32_to_bf16_rn(normed[d]);
                        }
                    }
                }
            }
        }
    }

    /// Reference for `strassen_fused_rmsnorm_rope_split_per_head_bf16` (LTX-2.5 full-width norm + split per-head RoPE).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_rope_split_per_head_bf16(
        buf: &mut [u16],
        weight: Option<&[u16]>,
        cos_table: &[f32],
        sin_table: &[f32],
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) {
        let half_dim = head_dim / 2;
        let inner_dim = heads * head_dim;
        let total_pairs = heads * half_dim;
        for b in 0..batch {
            for s in 0..seq {
                let base = (b * seq + s) * inner_dim;
                let row = &mut buf[base..base + inner_dim];
                let sum_sq: f32 = row
                    .iter()
                    .map(|&v| {
                        let f = bf16_to_f32(v);
                        f * f
                    })
                    .sum();
                let inv_rms = 1.0_f32 / (sum_sq / (inner_dim as f32) + eps).sqrt();
                let cos_s = &cos_table[s * total_pairs..(s + 1) * total_pairs];
                let sin_s = &sin_table[s * total_pairs..(s + 1) * total_pairs];
                for h in 0..heads {
                    for p in 0..half_dim {
                        let i0 = h * head_dim + p;
                        let i1 = i0 + half_dim;
                        let w0 = weight.map_or(1.0_f32, |ws| bf16_to_f32(ws[i0]));
                        let w1 = weight.map_or(1.0_f32, |ws| bf16_to_f32(ws[i1]));
                        let x0 = bf16_to_f32(row[i0]) * inv_rms * w0;
                        let x1 = bf16_to_f32(row[i1]) * inv_rms * w1;
                        let pidx = h * half_dim + p;
                        let c = cos_s[pidx];
                        let sv = sin_s[pidx];
                        row[i0] = f32_to_bf16_rn(x0 * c - x1 * sv);
                        row[i1] = f32_to_bf16_rn(x0 * sv + x1 * c);
                    }
                }
            }
        }
    }

    /// Reference NCHW -> NHWC layout transpose (`[B, C, HW] -> [B, HW, C]`).
    pub fn nchw_to_nhwc_bf16(src: &[u16], batch: usize, channels: usize, hw: usize) -> Vec<u16> {
        let mut dst = vec![0u16; batch * channels * hw];
        for b in 0..batch {
            for c in 0..channels {
                for p in 0..hw {
                    dst[(b * hw + p) * channels + c] = src[(b * channels + c) * hw + p];
                }
            }
        }
        dst
    }

    /// Reference NHWC -> NCHW layout transpose (`[B, HW, C] -> [B, C, HW]`).
    pub fn nhwc_to_nchw_bf16(src: &[u16], batch: usize, channels: usize, hw: usize) -> Vec<u16> {
        let mut dst = vec![0u16; batch * channels * hw];
        for b in 0..batch {
            for p in 0..hw {
                for c in 0..channels {
                    dst[(b * channels + c) * hw + p] = src[(b * hw + p) * channels + c];
                }
            }
        }
        dst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm_aware_linear_and_auto_lane_policy_matches_gpu_tiers() {
        // Every SM with hardware INT8 Tensor Cores (SM80..SM89/SM120/SM121 mma.sync, SM90 WGMMA,
        // SM100 tcgen05) prefers int8.convrot on auto when the sidecar exports cozy_int8, and
        // falls back safely to BF16 when the sidecar lacks INT8 kernels.
        for arch in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                recommended_auto_lane(arch, true),
                QuantLane::Int8ConvRot,
                "expected Int8ConvRot on {arch:?} when has_cozy_int8=true"
            );
            assert_eq!(
                recommended_auto_lane(arch, false),
                QuantLane::Bf16,
                "expected Bf16 fallback on {arch:?} when has_cozy_int8=false"
            );
        }
        // B300 (sm_103) lacks hardware INT8 Tensor Cores and selects tcgen05 Fp8Rowwise.
        assert_eq!(recommended_auto_lane(SmArch::Sm103, true), QuantLane::Fp8Rowwise);
        assert_eq!(recommended_auto_lane(SmArch::Sm103, false), QuantLane::Fp8Rowwise);

        assert_eq!(
            select_linear_backend(SmArch::Sm120, QuantLane::Int8ConvRot, true),
            LinearBackend::CozyInt8ConvRot
        );
        assert_eq!(
            select_linear_backend(SmArch::Sm103, QuantLane::Int8ConvRot, true),
            LinearBackend::CublasLtBf16
        );
        assert_eq!(
            select_linear_backend(SmArch::Sm103, QuantLane::Fp8Rowwise, true),
            LinearBackend::Fp8Rowwise
        );
        assert_eq!(
            select_linear_backend(SmArch::Sm120, QuantLane::SvdqNvfp4, true),
            LinearBackend::SvdqNvfp4
        );
        assert_eq!(
            select_linear_backend(SmArch::Sm86, QuantLane::SvdqNvfp4, true),
            LinearBackend::CublasLtBf16
        );
    }

    #[test]
    fn sm_aware_sdpa_and_conv2d_dispatch_rules() {
        // Hopper / B200 / B300 prefer cuDNN 9 Flash SDPA when available.
        assert_eq!(
            select_sdpa_backend(SmArch::Sm90, 128, true),
            SdpaBackend::Cudnn9Flash
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm100, 128, true),
            SdpaBackend::Cudnn9Flash
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm103, 128, true),
            SdpaBackend::Cudnn9Flash
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm103, 128, false),
            SdpaBackend::StrassenFlashMma
        );
        // Ada (sm_89) & Consumer Blackwell (sm_120/sm_121) prefer cuDNN 9 Flash SDPA for
        // head_dim <= 256 (verified on live RTX 5090 / 4090 / PRO 6000 runs vs ComfyUI HEAD),
        // falling back cleanly to Strassen PTX MMA FA2 when cuDNN 9 is unavailable at runtime.
        for sm in [SmArch::Sm89, SmArch::Sm120, SmArch::Sm121] {
            assert_eq!(
                select_sdpa_backend(sm, 128, true),
                SdpaBackend::Cudnn9Flash,
                "select_sdpa_backend({sm:?}, 128, true)"
            );
            assert_eq!(
                select_sdpa_backend(sm, 128, false),
                SdpaBackend::StrassenFlashMma,
                "select_sdpa_backend({sm:?}, 128, false)"
            );
            assert_eq!(
                select_sdpa_backend(sm, 384, true),
                SdpaBackend::StrassenFlashScalar,
                "select_sdpa_backend({sm:?}, 384, true)"
            );
        }
        for sm in [SmArch::Sm80, SmArch::Sm86] {
            assert_eq!(
                select_sdpa_backend(sm, 128, true),
                SdpaBackend::StrassenFlashMma,
                "select_sdpa_backend({sm:?}, 128, true)"
            );
        }
        assert_eq!(
            select_sdpa_backend(SmArch::Sm120, 64, true),
            SdpaBackend::Cudnn9Flash
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm120, 64, false),
            SdpaBackend::StrassenFlashScalar
        );
        // Ideogram 4.6 (`head_dim = 256`) routes through cuDNN 9 Flash SDPA on Ampere/Ada/SM120
        // when available, and falls back to scalar SDPA when cuDNN 9 is unavailable.
        for sm in [SmArch::Sm80, SmArch::Sm86, SmArch::Sm89, SmArch::Sm120] {
            assert_eq!(
                select_sdpa_backend(sm, 256, true),
                SdpaBackend::Cudnn9Flash,
                "select_sdpa_backend({sm:?}, 256, true)"
            );
            assert_eq!(
                select_sdpa_backend(sm, 256, false),
                SdpaBackend::StrassenFlashScalar,
                "select_sdpa_backend({sm:?}, 256, false)"
            );
        }

        assert_eq!(select_conv2d_backend(true), Conv2dBackend::Cudnn9TensorCore);
        assert_eq!(select_conv2d_backend(false), Conv2dBackend::Im2ColCublasLt);
    }

    #[test]
    fn xs234_slice3_sm_arch_fp8_tma_svdq_conv8_dispatch() {
        let all_caps = QuantKernelCapabilities {
            has_int8_convrot: true,
            has_int8_tma_gemm: true,
            has_int8_gemv: true,
            has_fp8_gemm: true,
            has_svdq: true,
            has_w4a8: true,
            has_nvfp4: true,
            has_conv8: true,
            has_rotate_prologue: true,
            has_rms_rope: true,
        };
        let empty_caps = QuantKernelCapabilities::default();

        // 1. FP8 GEMM family selection: sm_100/sm_103 -> tcgen05 (2.5-2.9 PF), sm_90 -> WGMMA,
        //    sm_120/sm_121 -> mma.sync TMA, sm_80/86/89 -> None.
        assert_eq!(
            select_fp8_gemm_family(SmArch::Sm100, true),
            Some(Fp8GemmFamily::Tcgen05)
        );
        assert_eq!(
            select_fp8_gemm_family(SmArch::Sm103, true),
            Some(Fp8GemmFamily::Tcgen05)
        );
        assert_eq!(
            select_fp8_gemm_family(SmArch::Sm90, true),
            Some(Fp8GemmFamily::Wgmma)
        );
        assert_eq!(
            select_fp8_gemm_family(SmArch::Sm120, true),
            Some(Fp8GemmFamily::MmaSyncSm120)
        );
        assert_eq!(
            select_fp8_gemm_family(SmArch::Sm121, true),
            Some(Fp8GemmFamily::MmaSyncSm120)
        );
        assert_eq!(select_fp8_gemm_family(SmArch::Sm89, true), None);
        assert_eq!(select_fp8_gemm_family(SmArch::Sm100, false), None);

        // 2. INT8 best backend: TMA on sm_90/sm_100, mma_sync on sm_80/86/89/120/121,
        //    GEMV on low-batch M <= 4 without prologue, None on B300 sm_103.
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm90, 1024, 3072, false, true, all_caps),
            Some(Int8GemmBackend::TmaWgmma)
        );
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm100, 1024, 3072, false, true, all_caps),
            Some(Int8GemmBackend::TmaTcgen05)
        );
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm103, 1024, 3072, false, true, all_caps),
            None
        );
        for sm in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                select_int8_gemm_backend(sm, 1024, 3072, false, true, all_caps),
                Some(Int8GemmBackend::MmaSyncSm80),
                "expected gemm_sm80 on {sm:?}"
            );
        }
        // Fallback from TMA to SM80 mma.sync on sm_90/sm_100 when TMA isn't compiled (e.g. Windows).
        let no_tma = QuantKernelCapabilities {
            has_int8_tma_gemm: false,
            ..all_caps
        };
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm90, 1024, 3072, false, true, no_tma),
            Some(Int8GemmBackend::MmaSyncSm80)
        );
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm100, 1024, 3072, false, true, no_tma),
            Some(Int8GemmBackend::MmaSyncSm80)
        );
        // Low-batch decode (M <= 4) selects one-launch GEMV unless prologue/smem prevents it.
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm120, 4, 4096, false, true, all_caps),
            Some(Int8GemmBackend::Gemv)
        );
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm120, 4, 4096, true, true, all_caps),
            Some(Int8GemmBackend::MmaSyncSm80)
        );
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm120, 4, 16_384, false, true, all_caps),
            Some(Int8GemmBackend::MmaSyncSm80)
        );
        assert_eq!(
            select_int8_gemm_backend(SmArch::Sm120, 1024, 3072, false, true, empty_caps),
            None
        );

        // 3. Recommended quant lane across architectures & capabilities.
        assert_eq!(
            recommended_quant_lane(SmArch::Sm100, all_caps),
            QuantLane::Fp8Rowwise
        );
        assert_eq!(
            recommended_quant_lane(SmArch::Sm103, all_caps),
            QuantLane::Fp8Rowwise
        );
        assert_eq!(
            recommended_quant_lane(SmArch::Sm90, all_caps),
            QuantLane::Fp8Rowwise
        );
        assert_eq!(
            recommended_quant_lane(SmArch::Sm120, all_caps),
            QuantLane::SvdqNvfp4
        );
        let sm120_int8_only = QuantKernelCapabilities {
            has_svdq: false,
            ..all_caps
        };
        assert_eq!(
            recommended_quant_lane(SmArch::Sm120, sm120_int8_only),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            recommended_quant_lane(SmArch::Sm89, all_caps),
            QuantLane::Int8ConvRot
        );
        // Sm100 (B200) has tcgen05 TMA INT8 (`gemm_tma.cu`), so when FP8 is absent it falls back
        // to `Int8ConvRot` (aligned with Sm90), whereas Sm103 (B300, no INT8 TC) falls back to Bf16.
        let tma_int8_only = QuantKernelCapabilities {
            has_fp8_gemm: false,
            has_int8_tma_gemm: true,
            ..empty_caps
        };
        assert_eq!(
            recommended_quant_lane(SmArch::Sm100, tma_int8_only),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            recommended_quant_lane(SmArch::Sm103, tma_int8_only),
            QuantLane::Bf16
        );
        assert_eq!(
            recommended_quant_lane(SmArch::Sm100, empty_caps),
            QuantLane::Bf16
        );

        // 4. Quant linear backend selection respects capability probes.
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm103, QuantLane::Fp8Rowwise, all_caps),
            LinearBackend::Fp8Rowwise
        );
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm103, QuantLane::Int8ConvRot, all_caps),
            LinearBackend::CublasLtBf16
        );
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm120, QuantLane::SvdqNvfp4, all_caps),
            LinearBackend::SvdqNvfp4
        );
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm120, QuantLane::SvdqNvfp4, sm120_int8_only),
            LinearBackend::CublasLtBf16
        );
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm90, QuantLane::Int8ConvRot, all_caps),
            LinearBackend::CozyInt8ConvRot
        );
        // TMA-only capability (`has_int8_tma_gemm && !has_int8_convrot`) must only enable
        // CozyInt8ConvRot on SM90/SM100, never on SM80/SM86/SM89/SM120/SM121.
        let tma_only = QuantKernelCapabilities {
            has_int8_tma_gemm: true,
            ..empty_caps
        };
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm90, QuantLane::Int8ConvRot, tma_only),
            LinearBackend::CozyInt8ConvRot
        );
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm100, QuantLane::Int8ConvRot, tma_only),
            LinearBackend::CozyInt8ConvRot
        );
        for sm in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm103,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::Int8ConvRot, tma_only),
                LinearBackend::CublasLtBf16,
                "TMA-only INT8 capability must not select CozyInt8ConvRot on {sm:?}"
            );
        }

        // 5. Conv8 3D config selection (disabled on datacenter Hopper/Blackwell sm90/100/103).
        assert_eq!(select_conv8_config(SmArch::Sm80, true), Some(2));
        assert_eq!(select_conv8_config(SmArch::Sm90, true), None);
        assert_eq!(select_conv8_config(SmArch::Sm100, true), None);
        assert_eq!(select_conv8_config(SmArch::Sm86, true), Some(0));
        assert_eq!(select_conv8_config(SmArch::Sm89, true), Some(0));
        assert_eq!(select_conv8_config(SmArch::Sm120, true), Some(0));
        assert_eq!(select_conv8_config(SmArch::Sm121, true), Some(0));
        assert_eq!(select_conv8_config(SmArch::Sm103, true), None);
        assert_eq!(select_conv8_config(SmArch::Sm120, false), None);

        // 6. SVDQ shape predicate matches `cozy_svdq::fits`.
        assert!(svdq_shape_fits(3072, 3072, 32));
        assert!(svdq_shape_fits(128, 64, 64));
        assert!(svdq_shape_fits(4096, 12288, 128));
        assert!(!svdq_shape_fits(64, 64, 32));
        assert!(!svdq_shape_fits(128, 32, 32));
        assert!(!svdq_shape_fits(128, 64, 16));
    }

    #[test]
    fn xs234_slice3_prologue_and_gated_linear_shape_validation() {
        use crate::kernels::abi::CozyInt8Prologue as P;
        let non_null = (&0u8 as *const u8).cast::<std::ffi::c_void>();

        // Valid standard LayerNorm + AdaLN + GELU prologue reads [M, K].
        let adaln = P {
            scale: non_null,
            shift: non_null,
            norm: P::NORM_LAYER,
            activation: P::ACT_GELU,
            ..P::default()
        };
        assert!(!validate_prologue(&adaln).unwrap());
        assert_eq!(
            validate_quant_linear_shapes(
                "linear_fp8",
                &[64, 1024],
                &[2048, 1024],
                &[64, 2048],
                64 * 1024,
                64,
                2048,
                16,
                Some(&adaln),
            )
            .unwrap(),
            (64, 2048, 1024)
        );

        // Gated packed halves: ACT_SITU or ACT_SWIGLU with up=null require x=[M, 2*K] while w=[N, K], q_act=[M, K].
        let situ = P {
            activation: P::ACT_SITU,
            ..P::default()
        };
        assert!(validate_prologue(&situ).unwrap());
        assert_eq!(
            validate_quant_linear_shapes(
                "linear_int8_best",
                &[32, 2048],
                &[512, 1024],
                &[32, 512],
                32 * 1024,
                32,
                512,
                256,
                Some(&situ),
            )
            .unwrap(),
            (32, 512, 1024)
        );
        // Reject un-doubled x=[M, K] for packed gated prologue.
        assert!(
            validate_quant_linear_shapes(
                "linear_int8_best",
                &[32, 1024],
                &[512, 1024],
                &[32, 512],
                32 * 1024,
                32,
                512,
                256,
                Some(&situ),
            )
            .is_err()
        );

        // Unpacked SwiGLU with explicit `up != null` reads x=[M, K].
        let swiglu_up = P {
            activation: P::ACT_SWIGLU,
            up: non_null,
            ..P::default()
        };
        assert!(!validate_prologue(&swiglu_up).unwrap());
        assert!(
            validate_quant_linear_shapes(
                "linear_fp8",
                &[16, 512],
                &[256, 512],
                &[16, 256],
                16 * 512,
                16,
                256,
                16,
                Some(&swiglu_up),
            )
            .is_ok()
        );

        // Reject invalid prologue combinations.
        assert!(validate_prologue(&P { norm: 3, ..P::default() }).is_err());
        assert!(validate_prologue(&P { activation: 5, ..P::default() }).is_err());
        assert!(validate_prologue(&P { rows_per_entry: 0, ..P::default() }).is_err());
        assert!(
            validate_prologue(&P {
                activation: P::ACT_SWIGLU,
                norm: P::NORM_RMS,
                ..P::default()
            })
            .is_err()
        );
        assert!(
            validate_prologue(&P {
                activation: P::ACT_SITU,
                scale: non_null,
                ..P::default()
            })
            .is_err()
        );
        assert!(
            validate_prologue(&P {
                activation: P::ACT_GELU,
                up: non_null,
                ..P::default()
            })
            .is_err()
        );

        // Reject zero m / n / overflowed dims.
        assert!(
            validate_quant_linear_shapes(
                "linear_fp8",
                &[0, 256],
                &[256, 256],
                &[0, 256],
                0,
                0,
                256,
                16,
                None,
            )
            .is_err()
        );
        assert!(
            validate_quant_linear_shapes(
                "linear_fp8",
                &[usize::MAX, 256],
                &[256, 256],
                &[usize::MAX, 256],
                usize::MAX,
                usize::MAX,
                256,
                16,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn xs234_slice3_conv8_svdq_and_rms_rope_validation_guards() {
        // 1. rms_rope: (k, k_scale, k_out) must be all-Some or all-None; dtypes & head/rot dims validated.
        assert!(validate_rms_rope_params(true, true, true, 128, 128, 2, 0, 2).unwrap());
        assert!(!validate_rms_rope_params(false, false, false, 64, 32, 1, 2, 0).unwrap());
        // Partial K tuple (e.g. k + k_out without k_scale) must be rejected to prevent GPU null deref!
        assert!(validate_rms_rope_params(true, false, true, 128, 128, 2, 0, 2).is_err());
        assert!(validate_rms_rope_params(false, true, false, 128, 128, 2, 0, 2).is_err());
        assert!(validate_rms_rope_params(true, true, false, 128, 128, 2, 0, 2).is_err());
        // Invalid dtype codes & head_dim/rot_dim rejected before entering C++ DISPATCH_*_DTYPE.
        assert!(validate_rms_rope_params(false, false, false, 128, 128, 0, 0, 0).is_err());
        assert!(validate_rms_rope_params(false, false, false, 128, 128, 2, 3, 0).is_err());
        assert!(validate_rms_rope_params(false, false, false, 128, 128, 2, 0, -1).is_err());
        assert!(validate_rms_rope_params(false, false, false, 48, 48, 2, 0, 0).is_err());
        assert!(validate_rms_rope_params(false, false, false, 128, 130, 2, 0, 0).is_err());
        assert!(validate_rms_rope_params(false, false, false, 128, 63, 2, 0, 0).is_err());

        // 2. conv8_quant voxel partitioning checks.
        assert!(validate_conv8_quant_params(1024, 256).is_ok());
        assert!(validate_conv8_quant_params(0, 1).is_ok());
        assert!(validate_conv8_quant_params(1024, 0).is_err());
        assert!(validate_conv8_quant_params(-8, 4).is_err());
        assert!(validate_conv8_quant_params(100, 30).is_err());

        // 3. conv8_3d exact conv.cpp:84-87 invariants.
        // Valid 3x3x3 same-padded conv: d=4, h=8, w=8, pad=(1,1,1) -> z=4, p=8, q=8.
        let valid = validate_conv8_3d_shapes(
            &[2, 4, 8, 8, 512],
            &[256, 27, 512],
            &[2, 4, 8, 8, 256],
            2 * 4 * 8 * 8,
            256 * 27,
            (3, 3, 3),
            (1, 1, 1),
            true,
        )
        .unwrap();
        assert_eq!((valid.n, valid.c, valid.k_out), (2, 512, 256));
        // Reject kernel > 8, negative pad, c % 64 != 0, k % 8 != 0, bad padding equation, small scales.
        assert!(
            validate_conv8_3d_shapes(
                &[1, 9, 8, 8, 512],
                &[64, 9, 512],
                &[1, 1, 8, 8, 64],
                9 * 8 * 8,
                64,
                (9, 1, 1),
                (0, 0, 0),
                false,
            )
            .is_err()
        );
        assert!(
            validate_conv8_3d_shapes(
                &[1, 4, 8, 8, 512],
                &[64, 27, 512],
                &[1, 4, 8, 8, 64],
                4 * 8 * 8,
                64 * 27,
                (3, 3, 3),
                (-1, 1, 1),
                true,
            )
            .is_err()
        );
        assert!(
            validate_conv8_3d_shapes(
                &[1, 4, 8, 8, 96],
                &[64, 27, 96],
                &[1, 4, 8, 8, 64],
                4 * 8 * 8,
                64 * 27,
                (3, 3, 3),
                (1, 1, 1),
                true,
            )
            .is_err()
        );
        assert!(
            validate_conv8_3d_shapes(
                &[1, 4, 8, 8, 512],
                &[60, 27, 512],
                &[1, 4, 8, 8, 60],
                4 * 8 * 8,
                60 * 27,
                (3, 3, 3),
                (1, 1, 1),
                true,
            )
            .is_err()
        );
        // Valid 3x3x3 causal left-only padded conv: d=4, h=8, w=8, pad_l=(2,1,1), pad_r=(0,1,1) -> z=4, p=8, q=8.
        let causal_valid = validate_conv8_3d_shapes(
            &[2, 4, 8, 8, 512],
            &[256, 27, 512],
            &[2, 4, 8, 8, 256],
            2 * 4 * 8 * 8,
            256 * 27,
            (3, 3, 3),
            (2, 1, 1),
            true,
        )
        .unwrap();
        assert_eq!((causal_valid.d, causal_valid.z), (4, 4));
        // Valid 3x3x3 causal left-only pad=1 -> z=3 for d=4 (z + t - 1 - pt = 3 + 3 - 1 - 1 = 4).
        let causal_trim = validate_conv8_3d_shapes(
            &[1, 4, 8, 8, 64],
            &[64, 27, 64],
            &[1, 3, 8, 8, 64],
            4 * 8 * 8,
            64,
            (3, 3, 3),
            (1, 1, 1),
            false,
        )
        .unwrap();
        assert_eq!((causal_trim.d, causal_trim.z), (4, 3));
        // Padding equation violation: z + t - 1 - 2*pt = 5 != 4 and z + t - 1 - pt = 6 != 4.
        assert!(
            validate_conv8_3d_shapes(
                &[1, 4, 8, 8, 512],
                &[64, 27, 512],
                &[1, 5, 8, 8, 64],
                4 * 8 * 8,
                64 * 27,
                (3, 3, 3),
                (1, 1, 1),
                true,
            )
            .is_err()
        );
        // Undersized x_scales / w_scales.
        assert!(
            validate_conv8_3d_shapes(
                &[2, 4, 8, 8, 512],
                &[256, 27, 512],
                &[2, 4, 8, 8, 256],
                2 * 4 * 8 * 8 - 1,
                256 * 27,
                (3, 3, 3),
                (1, 1, 1),
                true,
            )
            .is_err()
        );
        assert!(
            validate_conv8_3d_shapes(
                &[2, 4, 8, 8, 512],
                &[256, 27, 512],
                &[2, 4, 8, 8, 256],
                2 * 4 * 8 * 8,
                256, // too small when ws_tap=true (needs 256*27)
                (3, 3, 3),
                (1, 1, 1),
                true,
            )
            .is_err()
        );
        // Output voxels > i32::MAX rejected.
        assert!(
            validate_conv8_3d_shapes(
                &[1024, 1024, 1024, 4, 64],
                &[64, 1, 64],
                &[1024, 1024, 1024, 4, 64],
                usize::MAX,
                64,
                (1, 1, 1),
                (0, 0, 0),
                false,
            )
            .is_err()
        );

        // 4. linear_svdq shape & buffer size validation (rows_m = ceil(m/256)*256).
        // m=300 -> rows_m=512, n=256, k=128, rank=64.
        let rows_m = 512usize;
        assert_eq!(
            validate_svdq_shapes(
                &[300, 128],
                &[300, 256],
                64,
                128,
                1,
                1,
                rows_m * 128 / 2,
                rows_m * 128 / 16,
                rows_m * 64,
                256 * 128 / 2,
                256 * 128 / 16,
                64 * 128,
                256 * 64,
            )
            .unwrap(),
            (300, 256, 128, 64)
        );
        // Reject m=0, undersized act (not padded to rows_m), undersized p/gx/gw/la/w/down/up.
        assert!(
            validate_svdq_shapes(
                &[0, 128],
                &[0, 256],
                64,
                128,
                1,
                1,
                rows_m * 128 / 2,
                rows_m * 128 / 16,
                rows_m * 64,
                256 * 128 / 2,
                256 * 128 / 16,
                64 * 128,
                256 * 64,
            )
            .is_err()
        );
        assert!(
            validate_svdq_shapes(
                &[300, 128],
                &[300, 256],
                64,
                128,
                1,
                1,
                300 * 128 / 2, // unpadded m instead of rows_m=512
                rows_m * 128 / 16,
                rows_m * 64,
                256 * 128 / 2,
                256 * 128 / 16,
                64 * 128,
                256 * 64,
            )
            .is_err()
        );
        assert!(
            validate_svdq_shapes(
                &[300, 128],
                &[300, 256],
                64,
                127, // p < k
                1,
                1,
                rows_m * 128 / 2,
                rows_m * 128 / 16,
                rows_m * 64,
                256 * 128 / 2,
                256 * 128 / 16,
                64 * 128,
                256 * 64,
            )
            .is_err()
        );
        assert!(
            validate_svdq_shapes(
                &[300, 128],
                &[300, 256],
                64,
                128,
                0, // gx < 1
                1,
                rows_m * 128 / 2,
                rows_m * 128 / 16,
                rows_m * 64,
                256 * 128 / 2,
                256 * 128 / 16,
                64 * 128,
                256 * 64,
            )
            .is_err()
        );
        assert!(
            validate_svdq_shapes(
                &[300, 128],
                &[300, 256],
                64,
                128,
                1,
                1,
                rows_m * 128 / 2,
                rows_m * 128 / 16,
                rows_m * 64,
                256 * 128 / 2,
                256 * 128 / 16,
                64 * 128,
                256 * 64 - 1, // up too small
            )
            .is_err()
        );
    }

    fn to_bf16(xs: &[f32]) -> Vec<u16> {
        xs.iter().map(|&v| reference::f32_to_bf16_rn(v)).collect()
    }

    fn from_bf16(xs: &[u16]) -> Vec<f32> {
        xs.iter().map(|&b| reference::bf16_to_f32(b)).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn fused_adaln_rmsnorm_matches_unfused_broadcast_and_per_frame() {
        let rows = 6;
        let cols = 16;
        let eps = 1e-6_f32;
        let x_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.0)
            .collect();
        let w_f32: Vec<f32> = (0..cols).map(|c| 0.8 + 0.05 * (c as f32)).collect();
        // 3 frames (rows_per_mod = 2 -> frames = 3)
        let shift_f32: Vec<f32> = (0..3 * cols).map(|i| ((i as f32) * 0.13).cos() * 0.25).collect();
        let scale_f32: Vec<f32> = (0..3 * cols).map(|i| ((i as f32) * 0.19).sin() * 0.3).collect();

        let x = to_bf16(&x_f32);
        let w = to_bf16(&w_f32);
        let shift = to_bf16(&shift_f32);
        let scale = to_bf16(&scale_f32);

        // Broadcast mode (rows_per_mod = 0) with weight (MiniMax-H3)
        let fused_bc = from_bf16(&reference::fused_adaln_rmsnorm_bf16(
            &x,
            Some(&w),
            Some(&shift[..cols]),
            Some(&scale[..cols]),
            rows,
            cols,
            0,
            eps,
        ));
        let unfused_norm =
            reference::fused_adaln_rmsnorm_bf16(&x, Some(&w), None, None, rows, cols, 0, eps);
        let scale_ref = &scale[..];
        let shift_ref = &shift[..];
        let unfused_bc: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let n = &unfused_norm[r * cols..(r + 1) * cols];
                (0..cols).map(move |c| {
                    let nv = reference::bf16_to_f32(n[c]);
                    let sc = 1.0 + reference::bf16_to_f32(scale_ref[c]);
                    let sh = reference::bf16_to_f32(shift_ref[c]);
                    reference::bf16_to_f32(reference::f32_to_bf16_rn(nv * sc + sh))
                })
            })
            .collect();
        assert!(
            max_abs_diff(&fused_bc, &unfused_bc) < 0.02,
            "broadcast RMSNorm+AdaLN drifted: {}",
            max_abs_diff(&fused_bc, &unfused_bc)
        );

        // Per-frame mode (rows_per_mod = 2) without weight (LTX-2.5)
        let fused_pf = from_bf16(&reference::fused_adaln_rmsnorm_bf16(
            &x,
            None,
            Some(&shift),
            Some(&scale),
            rows,
            cols,
            2,
            eps,
        ));
        let unfused_no_w =
            reference::fused_adaln_rmsnorm_bf16(&x, None, None, None, rows, cols, 0, eps);
        let unfused_pf: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let f = r / 2;
                let n = &unfused_no_w[r * cols..(r + 1) * cols];
                (0..cols).map(move |c| {
                    let nv = reference::bf16_to_f32(n[c]);
                    let sc = 1.0 + reference::bf16_to_f32(scale_ref[f * cols + c]);
                    let sh = reference::bf16_to_f32(shift_ref[f * cols + c]);
                    reference::bf16_to_f32(reference::f32_to_bf16_rn(nv * sc + sh))
                })
            })
            .collect();
        assert!(
            max_abs_diff(&fused_pf, &unfused_pf) < 0.02,
            "per-frame RMSNorm+AdaLN drifted: {}",
            max_abs_diff(&fused_pf, &unfused_pf)
        );
    }

    #[test]
    fn fused_adaln_layernorm_matches_unfused_affine_and_scale_only() {
        let rows = 4;
        let cols = 16;
        let eps = 1e-6_f32;
        let x = to_bf16(&(0..rows * cols).map(|i| (i as f32 * 0.29).sin() * 3.0 + 1.2).collect::<Vec<_>>());
        let w = to_bf16(&(0..cols).map(|c| 0.9 + 0.03 * c as f32).collect::<Vec<_>>());
        let b = to_bf16(&(0..cols).map(|c| -0.1 + 0.02 * c as f32).collect::<Vec<_>>());
        let shift = to_bf16(&(0..cols).map(|c| (c as f32 * 0.17).cos() * 0.2).collect::<Vec<_>>());
        let scale = to_bf16(&(0..cols).map(|c| (c as f32 * 0.23).sin() * 0.25).collect::<Vec<_>>());

        // Scale-only (Qwen-Image-2) with shift = None, weight = None, bias = None
        let fused_qwen = from_bf16(&reference::fused_adaln_layernorm_bf16(
            &x, None, None, None, Some(&scale), rows, cols, 0, eps,
        ));
        let ln_only = reference::fused_adaln_layernorm_bf16(&x, None, None, None, None, rows, cols, 0, eps);
        let unfused_qwen: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let c = i % cols;
                let nv = reference::bf16_to_f32(ln_only[i]);
                let sc = 1.0 + reference::bf16_to_f32(scale[c]);
                reference::bf16_to_f32(reference::f32_to_bf16_rn(nv * sc))
            })
            .collect();
        assert!(max_abs_diff(&fused_qwen, &unfused_qwen) < 0.02);

        // Full affine weight + bias + shift + scale
        let fused_aff = from_bf16(&reference::fused_adaln_layernorm_bf16(
            &x, Some(&w), Some(&b), Some(&shift), Some(&scale), rows, cols, 0, eps,
        ));
        let ln_aff = reference::fused_adaln_layernorm_bf16(&x, Some(&w), Some(&b), None, None, rows, cols, 0, eps);
        let unfused_aff: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let c = i % cols;
                let nv = reference::bf16_to_f32(ln_aff[i]);
                let sc = 1.0 + reference::bf16_to_f32(scale[c]);
                let sh = reference::bf16_to_f32(shift[c]);
                reference::bf16_to_f32(reference::f32_to_bf16_rn(nv * sc + sh))
            })
            .collect();
        assert!(max_abs_diff(&fused_aff, &unfused_aff) < 0.02);
    }

    #[test]
    fn fused_gate_residual_matches_broadcast_per_frame_and_ungated() {
        let rows = 4;
        let cols = 8;
        let residual = to_bf16(&(0..rows * cols).map(|i| (i as f32) * 0.1 - 1.5).collect::<Vec<_>>());
        let x = to_bf16(&(0..rows * cols).map(|i| ((i as f32) * 0.41).sin()).collect::<Vec<_>>());
        let gate = to_bf16(&(0..2 * cols).map(|i| 0.2 + 0.05 * (i as f32)).collect::<Vec<_>>());

        // Per-frame gate (rows_per_gate = 2)
        let fused = from_bf16(&reference::fused_gate_residual_bf16(
            &residual, &x, Some(&gate), rows, cols, 2,
        ));
        for r in 0..rows {
            let g_row = r / 2;
            for c in 0..cols {
                let idx = r * cols + c;
                let expected = reference::bf16_to_f32(reference::f32_to_bf16_rn(
                    reference::bf16_to_f32(residual[idx])
                        + reference::bf16_to_f32(gate[g_row * cols + c])
                            * reference::bf16_to_f32(x[idx]),
                ));
                assert_eq!(fused[idx], expected);
            }
        }

        // Ungated residual (gate = None)
        let ungated = from_bf16(&reference::fused_gate_residual_bf16(
            &residual, &x, None, rows, cols, 0,
        ));
        for i in 0..rows * cols {
            let expected = reference::bf16_to_f32(reference::f32_to_bf16_rn(
                reference::bf16_to_f32(residual[i]) + reference::bf16_to_f32(x[i]),
            ));
            assert_eq!(ungated[i], expected);
        }
    }

    #[test]
    fn fused_qk_rmsnorm_rope_matches_interleaved_and_partial_split_half() {
        let (batch, seq, heads, head_dim) = (1, 3, 2, 16);
        let eps = 1e-6_f32;
        let init = to_bf16(
            &(0..batch * seq * heads * head_dim)
                .map(|i| ((i as f32) * 0.31).sin() * 1.7)
                .collect::<Vec<_>>(),
        );
        let w = to_bf16(&(0..head_dim).map(|d| 0.75 + 0.02 * (d as f32)).collect::<Vec<_>>());

        // 1. Interleaved full RoPE (FLUX.2 / Qwen-Image-2)
        let half_dim = head_dim / 2;
        let cos_full: Vec<f32> = (0..seq * half_dim).map(|i| (i as f32 * 0.17).cos()).collect();
        let sin_full: Vec<f32> = (0..seq * half_dim).map(|i| (i as f32 * 0.17).sin()).collect();
        let mut fused_inter = init.clone();
        reference::fused_qk_rmsnorm_rope_bf16(
            &mut fused_inter,
            Some(&w),
            &cos_full,
            &sin_full,
            batch,
            seq,
            heads,
            head_dim,
            head_dim,
            true,
            eps,
        );
        // Unfused: per-head RMSNorm then interleaved RoPE
        let mut unfused_inter =
            reference::fused_adaln_rmsnorm_bf16(&init, Some(&w), None, None, seq * heads, head_dim, 0, eps);
        for s in 0..seq {
            for h in 0..heads {
                let base = (s * heads + h) * head_dim;
                for p in 0..half_dim {
                    let x0 = reference::bf16_to_f32(unfused_inter[base + 2 * p]);
                    let x1 = reference::bf16_to_f32(unfused_inter[base + 2 * p + 1]);
                    let c = cos_full[s * half_dim + p];
                    let sv = sin_full[s * half_dim + p];
                    unfused_inter[base + 2 * p] = reference::f32_to_bf16_rn(x0 * c - x1 * sv);
                    unfused_inter[base + 2 * p + 1] = reference::f32_to_bf16_rn(x0 * sv + x1 * c);
                }
            }
        }
        assert!(max_abs_diff(&from_bf16(&fused_inter), &from_bf16(&unfused_inter)) < 0.02);

        // 2. Partial split-half RoPE (MiniMax-H3: rotary_dim = 12 out of 16 -> 4 pass-through)
        let rotary_dim = 12;
        let half_rot = rotary_dim / 2;
        let cos_part: Vec<f32> = (0..seq * half_rot).map(|i| (i as f32 * 0.23).cos()).collect();
        let sin_part: Vec<f32> = (0..seq * half_rot).map(|i| (i as f32 * 0.23).sin()).collect();
        let mut fused_part = init.clone();
        reference::fused_qk_rmsnorm_rope_bf16(
            &mut fused_part,
            Some(&w),
            &cos_part,
            &sin_part,
            batch,
            seq,
            heads,
            head_dim,
            rotary_dim,
            false,
            eps,
        );
        let mut unfused_part =
            reference::fused_adaln_rmsnorm_bf16(&init, Some(&w), None, None, seq * heads, head_dim, 0, eps);
        for s in 0..seq {
            for h in 0..heads {
                let base = (s * heads + h) * head_dim;
                for p in 0..half_rot {
                    let x0 = reference::bf16_to_f32(unfused_part[base + p]);
                    let x1 = reference::bf16_to_f32(unfused_part[base + p + half_rot]);
                    let c = cos_part[s * half_rot + p];
                    let sv = sin_part[s * half_rot + p];
                    unfused_part[base + p] = reference::f32_to_bf16_rn(x0 * c - x1 * sv);
                    unfused_part[base + p + half_rot] = reference::f32_to_bf16_rn(x0 * sv + x1 * c);
                }
            }
        }
        assert!(max_abs_diff(&from_bf16(&fused_part), &from_bf16(&unfused_part)) < 0.02);
        // Trailing pass-through channels [rotary_dim..head_dim) must match RMSNorm bit-for-bit.
        for s in 0..seq {
            for h in 0..heads {
                let base = (s * heads + h) * head_dim;
                assert_eq!(
                    &fused_part[base + rotary_dim..base + head_dim],
                    &unfused_part[base + rotary_dim..base + head_dim]
                );
            }
        }
    }

    #[test]
    fn fused_full_rmsnorm_rope_split_per_head_matches_ltx25_unfused() {
        let (batch, seq, heads, head_dim) = (1, 3, 2, 8);
        let inner = heads * head_dim;
        let half_dim = head_dim / 2;
        let eps = 1e-6_f32;
        let init = to_bf16(&(0..seq * inner).map(|i| ((i as f32) * 0.43).cos() * 2.1).collect::<Vec<_>>());
        let w = to_bf16(&(0..inner).map(|d| 0.85 + 0.01 * (d as f32)).collect::<Vec<_>>());
        let cos: Vec<f32> = (0..seq * heads * half_dim).map(|i| (i as f32 * 0.11).cos()).collect();
        let sin: Vec<f32> = (0..seq * heads * half_dim).map(|i| (i as f32 * 0.11).sin()).collect();

        let mut fused = init.clone();
        reference::fused_rmsnorm_rope_split_per_head_bf16(
            &mut fused, Some(&w), &cos, &sin, batch, seq, heads, head_dim, eps,
        );

        let mut unfused =
            reference::fused_adaln_rmsnorm_bf16(&init, Some(&w), None, None, seq, inner, 0, eps);
        for s in 0..seq {
            for h in 0..heads {
                let base = s * inner + h * head_dim;
                for p in 0..half_dim {
                    let pidx = (s * heads + h) * half_dim + p;
                    let x0 = reference::bf16_to_f32(unfused[base + p]);
                    let x1 = reference::bf16_to_f32(unfused[base + p + half_dim]);
                    unfused[base + p] = reference::f32_to_bf16_rn(x0 * cos[pidx] - x1 * sin[pidx]);
                    unfused[base + p + half_dim] =
                        reference::f32_to_bf16_rn(x0 * sin[pidx] + x1 * cos[pidx]);
                }
            }
        }
        assert!(max_abs_diff(&from_bf16(&fused), &from_bf16(&unfused)) < 0.02);
    }

    #[test]
    fn nchw_nhwc_transpose_roundtrip_is_bit_exact() {
        let (batch, c, hw) = (2, 19, 37);
        let src: Vec<u16> = (0..batch * c * hw).map(|i| (i as u16).wrapping_mul(37)).collect();
        let nhwc = reference::nchw_to_nhwc_bf16(&src, batch, c, hw);
        let back = reference::nhwc_to_nchw_bf16(&nhwc, batch, c, hw);
        assert_eq!(src, back);
    }

    #[test]
    fn xs238_t2_w4a8_and_nvfp4_dispatch_and_shape_validation() {
        let caps = QuantKernelCapabilities {
            has_w4a8: true,
            has_nvfp4: true,
            ..QuantKernelCapabilities::default()
        };
        let empty = QuantKernelCapabilities::default();

        // W4A8ConvRot supported on sm80..sm121 except sm103 (B300 lacks INT8 MMA).
        for sm in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::W4A8ConvRot, caps),
                LinearBackend::W4A8ConvRot
            );
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::W4A8ConvRot, empty),
                LinearBackend::CublasLtBf16
            );
        }
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm103, QuantLane::W4A8ConvRot, caps),
            LinearBackend::CublasLtBf16
        );

        // Plain NVFP4 supported on Blackwell sm100/sm103/sm120/sm121 when sidecar exports it.
        for sm in [SmArch::Sm100, SmArch::Sm103, SmArch::Sm120, SmArch::Sm121] {
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::Nvfp4, caps),
                LinearBackend::Nvfp4,
                "expected Nvfp4 on {sm:?}"
            );
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::Nvfp4, empty),
                LinearBackend::CublasLtBf16,
                "expected Bf16 fallback without has_nvfp4 on {sm:?}"
            );
        }
        assert_eq!(
            select_quant_linear_backend(SmArch::Sm89, QuantLane::Nvfp4, caps),
            LinearBackend::CublasLtBf16
        );

        // W4A8 shape validator: valid plain + valid gated 2*K SiTU prologue + invalid cases.
        assert_eq!(
            validate_w4a8_shapes(
                &[16, 512],
                &[16, 256],
                16 * 512,
                16,
                256 * 256,
                256 * 32,
                256,
                Some(16),
                None,
            )
            .unwrap(),
            (16, 256, 512)
        );
        let situ_pro = crate::kernels::abi::CozyInt8Prologue {
            activation: crate::kernels::abi::CozyInt8Prologue::ACT_SITU,
            ..Default::default()
        };
        assert_eq!(
            validate_w4a8_shapes(
                &[8, 1024],
                &[8, 256],
                8 * 512,
                8,
                256 * 256,
                256 * 32,
                256,
                None,
                Some(&situ_pro),
            )
            .unwrap(),
            (8, 256, 512)
        );
        // k not divisible by 256 rejected
        assert!(
            validate_w4a8_shapes(&[8, 128], &[8, 256], 8 * 128, 8, 256 * 64, 256 * 8, 256, None, None)
                .is_err()
        );
        // n < 8 or n not divisible by 8 rejected (w4a8.cu vectorised 16B store alignment)
        assert!(
            validate_w4a8_shapes(&[8, 256], &[8, 4], 8 * 256, 8, 4 * 128, 4 * 16, 4, None, None)
                .is_err()
        );
        assert!(
            validate_w4a8_shapes(&[8, 256], &[8, 12], 8 * 256, 8, 12 * 128, 12 * 16, 12, None, None)
                .is_err()
        );
        // short codebook rejected
        assert!(
            validate_w4a8_shapes(
                &[8, 256],
                &[8, 128],
                8 * 256,
                8,
                128 * 128,
                128 * 16,
                128,
                Some(8),
                None,
            )
            .is_err()
        );

        // Plain NVFP4 shape validator: valid + k%16 check + scale_2 check.
        assert_eq!(
            validate_nvfp4_shapes(&[16, 128], &[16, 64], 64 * 64, 64 * 8, 1).unwrap(),
            (16, 64, 128)
        );
        assert!(validate_nvfp4_shapes(&[16, 24], &[16, 64], 64 * 12, 64 * 2, 1).is_err());
        assert!(validate_nvfp4_shapes(&[16, 128], &[16, 64], 64 * 64, 64 * 8, 0).is_err());
    }

    #[test]
    fn prepared_int8_linear_shape_validation_and_backend_selection() {
        assert_eq!(
            validate_prepared_int8_linear_shapes(
                "linear_int8_prepared",
                &[4096, 3072],
                4096,
                &[1536, 3072],
                1536,
                &[4096, 1536],
            )
            .unwrap(),
            (4096, 1536, 3072)
        );
        // k not divisible by 256 rejected
        assert!(
            validate_prepared_int8_linear_shapes(
                "linear_int8_prepared",
                &[16, 128],
                16,
                &[64, 128],
                64,
                &[16, 64],
            )
            .is_err()
        );
        // mismatched k rejected
        assert!(
            validate_prepared_int8_linear_shapes(
                "linear_int8_prepared",
                &[16, 256],
                16,
                &[64, 512],
                64,
                &[16, 64],
            )
            .is_err()
        );
        // undersized act_scales or w_scale rejected
        assert!(
            validate_prepared_int8_linear_shapes(
                "linear_int8_prepared",
                &[16, 256],
                15,
                &[64, 256],
                64,
                &[16, 64],
            )
            .is_err()
        );
        assert!(
            validate_prepared_int8_linear_shapes(
                "linear_int8_prepared",
                &[16, 256],
                16,
                &[64, 256],
                63,
                &[16, 64],
            )
            .is_err()
        );
        // wrong out shape rejected
        assert!(
            validate_prepared_int8_linear_shapes(
                "linear_int8_prepared",
                &[16, 256],
                16,
                &[64, 256],
                64,
                &[16, 32],
            )
            .is_err()
        );
    }

    #[test]
    fn parity_cat_a_per_sm_dispatch_matrix_all_arches() {
        const ALL_SMS: [SmArch; 8] = [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm103,
            SmArch::Sm120,
            SmArch::Sm121,
        ];
        let all_caps = QuantKernelCapabilities {
            has_int8_convrot: true,
            has_int8_tma_gemm: true,
            has_int8_gemv: true,
            has_fp8_gemm: true,
            has_svdq: true,
            has_w4a8: true,
            has_nvfp4: true,
            has_conv8: true,
            has_rotate_prologue: true,
            has_rms_rope: true,
        };

        for sm in ALL_SMS {
            // 1. SDPA backend (head_dim=128 with cuDNN 9): Ada/Hopper/Blackwell -> cuDNN 9
            //    (verified on live RTX 5090 / 4090 / PRO 6000 / H200 / B200 runs), Ampere -> FA2.
            let expected_sdpa = if matches!(
                sm,
                SmArch::Sm89
                    | SmArch::Sm90
                    | SmArch::Sm100
                    | SmArch::Sm103
                    | SmArch::Sm120
                    | SmArch::Sm121
            ) {
                SdpaBackend::Cudnn9Flash
            } else {
                SdpaBackend::StrassenFlashMma
            };
            assert_eq!(
                select_sdpa_backend(sm, 128, true),
                expected_sdpa,
                "select_sdpa_backend({sm:?}, 128, true)"
            );
            assert_eq!(
                select_sdpa_backend(sm, 128, false),
                SdpaBackend::StrassenFlashMma,
                "select_sdpa_backend({sm:?}, 128, false)"
            );

            // 2. Conv8 3D config: disabled on datacenter Hopper/Blackwell (sm90/100/103), enabled on consumer/Ampere.
            let expected_conv8 = match sm {
                SmArch::Sm80 => Some(2),
                SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 | SmArch::Sm121 => Some(0),
                SmArch::Sm90 | SmArch::Sm100 | SmArch::Sm103 => None,
            };
            assert_eq!(
                select_conv8_config(sm, true),
                expected_conv8,
                "select_conv8_config({sm:?}, true)"
            );
            assert_eq!(
                select_conv8_config(sm, false),
                None,
                "select_conv8_config({sm:?}, false)"
            );

            // 3. Auto-lane consistency between `ops::recommended_auto_lane` and `SmArch::preferred_auto_lane`.
            assert_eq!(
                recommended_auto_lane(sm, true),
                sm.preferred_auto_lane(true),
                "auto lane parity (has_int8=true) on {sm:?}"
            );
            assert_eq!(
                recommended_auto_lane(sm, false),
                sm.preferred_auto_lane(false),
                "auto lane parity (has_int8=false) on {sm:?}"
            );
            if sm == SmArch::Sm103 {
                assert_eq!(recommended_auto_lane(sm, true), QuantLane::Fp8Rowwise);
                assert_eq!(recommended_auto_lane(sm, false), QuantLane::Fp8Rowwise);
            } else {
                assert_eq!(recommended_auto_lane(sm, true), QuantLane::Int8ConvRot);
                assert_eq!(recommended_auto_lane(sm, false), QuantLane::Bf16);
            }

            // 4. Blackwell FP4 capability includes Sm100 | Sm103 | Sm120 | Sm121.
            let expected_fp4 = matches!(
                sm,
                SmArch::Sm100 | SmArch::Sm103 | SmArch::Sm120 | SmArch::Sm121
            );
            assert_eq!(
                select_linear_backend(sm, QuantLane::Nvfp4, true),
                if expected_fp4 {
                    LinearBackend::Nvfp4
                } else {
                    LinearBackend::CublasLtBf16
                },
                "select_linear_backend({sm:?}, Nvfp4)"
            );
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::Nvfp4, all_caps),
                if expected_fp4 {
                    LinearBackend::Nvfp4
                } else {
                    LinearBackend::CublasLtBf16
                },
                "select_quant_linear_backend({sm:?}, Nvfp4)"
            );

            // 5. Full parity between `select_linear_backend` and `select_quant_linear_backend`
            //    across all QuantLanes (never conflating Fp8Tensorwise with Fp8Rowwise).
            for lane in [
                QuantLane::Bf16,
                QuantLane::Fp16,
                QuantLane::Int8ConvRot,
                QuantLane::Fp8Rowwise,
                QuantLane::Fp8Tensorwise,
                QuantLane::SvdqNvfp4,
                QuantLane::Nvfp4,
                QuantLane::W4A8ConvRot,
            ] {
                assert_eq!(
                    select_linear_backend(sm, lane, true),
                    select_quant_linear_backend(sm, lane, all_caps),
                    "select_linear_backend vs select_quant_linear_backend mismatch on ({sm:?}, {lane:?})"
                );
            }
            let expected_fp8_tensorwise = if sm.supports_fp8() {
                LinearBackend::Fp8Tensorwise
            } else {
                LinearBackend::CublasLtBf16
            };
            assert_eq!(
                select_linear_backend(sm, QuantLane::Fp8Tensorwise, true),
                expected_fp8_tensorwise,
                "Fp8Tensorwise must resolve cleanly without conflating with Fp8Rowwise on {sm:?}"
            );
            let expected_fp8_rowwise = if sm.supports_fp8() {
                LinearBackend::Fp8Rowwise
            } else {
                LinearBackend::CublasLtBf16
            };
            assert_eq!(
                select_linear_backend(sm, QuantLane::Fp8Rowwise, true),
                expected_fp8_rowwise,
                "select_linear_backend({sm:?}, Fp8Rowwise)"
            );
        }
    }

    #[test]
    fn parity_cat_a_part3_fp8_shape_dispatch_hopper_and_ada() {
        // Hopper Sm90: CUTLASS WGMMA below (4096, 2048), cuBLASLt OUTER_VEC_32F at/above (4096, 2048).
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm90, true, 2048, 4096),
            Some(Fp8GemmFamily::Wgmma)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(
                SmArch::Sm90,
                true,
                HOPPER_FP8_CUBLASLT_MIN_M - 1,
                HOPPER_FP8_CUBLASLT_MIN_N,
            ),
            Some(Fp8GemmFamily::Wgmma)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(
                SmArch::Sm90,
                true,
                HOPPER_FP8_CUBLASLT_MIN_M,
                HOPPER_FP8_CUBLASLT_MIN_N - 1,
            ),
            Some(Fp8GemmFamily::Wgmma)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(
                SmArch::Sm90,
                true,
                HOPPER_FP8_CUBLASLT_MIN_M,
                HOPPER_FP8_CUBLASLT_MIN_N,
            ),
            Some(Fp8GemmFamily::CublasLtRowwise)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm90, true, 8192, 3072),
            Some(Fp8GemmFamily::CublasLtRowwise)
        );
        // Hopper without sidecar CUTLASS FP8 still uses cuBLASLt rowwise FP8.
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm90, false, 1024, 1024),
            Some(Fp8GemmFamily::CublasLtRowwise)
        );

        // Ada Sm89 (RTX 4090 / L40S): rowwise FP8 via cuBLASLt even with has_fp8_gemm=false.
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm89, false, 1024, 3072),
            Some(Fp8GemmFamily::CublasLtRowwise)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm89, true, 4096, 4096),
            Some(Fp8GemmFamily::CublasLtRowwise)
        );

        // Datacenter & consumer Blackwell keep native tcgen05 / mma.sync FP8.
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm100, true, 8192, 4096),
            Some(Fp8GemmFamily::Tcgen05)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm103, true, 8192, 4096),
            Some(Fp8GemmFamily::Tcgen05)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm120, true, 8192, 4096),
            Some(Fp8GemmFamily::MmaSyncSm120)
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm121, true, 8192, 4096),
            Some(Fp8GemmFamily::MmaSyncSm120)
        );
        // Without sidecar gemm_fp8.cu (e.g. Windows MSVC builds), all FP8-capable Blackwell
        // architectures fall back cleanly to cuBLASLt rowwise OUTER_VEC_32F.
        for sm in [SmArch::Sm100, SmArch::Sm103, SmArch::Sm120, SmArch::Sm121] {
            assert_eq!(
                select_fp8_gemm_family_for_shape(sm, false, 8192, 4096),
                Some(Fp8GemmFamily::CublasLtRowwise),
                "expected CublasLtRowwise fallback on {sm:?} when has_fp8_gemm=false"
            );
        }

        // Ampere lacks hardware FP8 tensor cores.
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm80, true, 8192, 4096),
            None
        );
        assert_eq!(
            select_fp8_gemm_family_for_shape(SmArch::Sm86, true, 8192, 4096),
            None
        );
    }

    #[test]
    fn parity_cat_a_part3_w4a8_unpack_rows_and_blackwell_fp4_audit() {
        let all_caps = QuantKernelCapabilities {
            has_int8_convrot: true,
            has_int8_tma_gemm: true,
            has_int8_gemv: true,
            has_fp8_gemm: true,
            has_svdq: true,
            has_w4a8: true,
            has_nvfp4: true,
            has_conv8: true,
            has_rotate_prologue: true,
            has_rms_rope: true,
        };

        // Exact UNPACK_ROWS thresholds matching cozy-runtime prebuilt.py:
        // mma.sync: 2048, wgmma: 32, tcgen05: 32, sm_103 (no INT8): None.
        assert_eq!(w4a8_unpack_rows_threshold(SmArch::Sm90), Some(32));
        assert_eq!(w4a8_unpack_rows_threshold(SmArch::Sm100), Some(32));
        assert_eq!(w4a8_unpack_rows_threshold(SmArch::Sm103), None);
        for sm in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(w4a8_unpack_rows_threshold(sm), Some(2048));
        }

        // Hopper Sm90: M < 32 fused, M >= 32 unpack -> TmaWgmma.
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm90, 31, 3072, -1, true, all_caps),
            Some(W4a8ExecPath::FusedMmaSync)
        );
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm90, 32, 3072, -1, true, all_caps),
            Some(W4a8ExecPath::UnpackToInt8(Int8GemmBackend::TmaWgmma))
        );
        // Without sidecar w4a8_unpack symbol, auto falls back cleanly to FusedMmaSync.
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm90, 4096, 3072, -1, false, all_caps),
            Some(W4a8ExecPath::FusedMmaSync)
        );
        // Explicit UNPACK config (3) forces unpack when available and refuses when absent.
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm90, 8, 3072, W4A8_UNPACK_CONFIG, true, all_caps),
            Some(W4a8ExecPath::UnpackToInt8(Int8GemmBackend::TmaWgmma))
        );
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm90, 8, 3072, W4A8_UNPACK_CONFIG, false, all_caps),
            None
        );

        // Datacenter Blackwell B200 (Sm100): M >= 32 unpack -> TmaTcgen05.
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm100, 31, 3072, -1, true, all_caps),
            Some(W4a8ExecPath::FusedMmaSync)
        );
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm100, 32, 3072, -1, true, all_caps),
            Some(W4a8ExecPath::UnpackToInt8(Int8GemmBackend::TmaTcgen05))
        );

        // B300 (Sm103) lacks INT8 Tensor Cores -> None.
        assert_eq!(
            select_w4a8_exec_path(SmArch::Sm103, 4096, 3072, -1, true, all_caps),
            None
        );

        // Ampere / Ada / RTX 50: M < 2048 fused, M >= 2048 unpack -> MmaSyncSm80.
        for sm in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                select_w4a8_exec_path(sm, 2047, 3072, -1, true, all_caps),
                Some(W4a8ExecPath::FusedMmaSync),
                "{sm:?} M=2047"
            );
            assert_eq!(
                select_w4a8_exec_path(sm, 2048, 3072, -1, true, all_caps),
                Some(W4a8ExecPath::UnpackToInt8(Int8GemmBackend::MmaSyncSm80)),
                "{sm:?} M=2048"
            );
        }

        // Blackwell FP4 capability audit: Sm100 | Sm103 | Sm120 | Sm121 all support NVFP4 & SVDQ.
        for sm in [SmArch::Sm100, SmArch::Sm103, SmArch::Sm120, SmArch::Sm121] {
            assert!(sm.supports_blackwell_fp4(), "{sm:?} must support FP4");
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::Nvfp4, all_caps),
                LinearBackend::Nvfp4
            );
            assert_eq!(
                select_quant_linear_backend(sm, QuantLane::SvdqNvfp4, all_caps),
                LinearBackend::SvdqNvfp4
            );
        }
        for sm in [SmArch::Sm80, SmArch::Sm86, SmArch::Sm89, SmArch::Sm90] {
            assert!(!sm.supports_blackwell_fp4(), "{sm:?} must not support FP4");
        }
    }

    #[test]
    fn exhaustive_op_x_sm_dispatch_matrix() {
        use crate::kernels::KernelRegistry;
        use crate::v1::adapter::{AttentionPolicy, InferenceProfile, ModelWorkload, QuantPolicy};

        let reg = KernelRegistry::native_inventory();
        let all_caps = QuantKernelCapabilities {
            has_int8_convrot: true,
            has_int8_tma_gemm: true,
            has_int8_gemv: true,
            has_fp8_gemm: true,
            has_svdq: true,
            has_w4a8: true,
            has_nvfp4: true,
            has_conv8: true,
            has_rotate_prologue: true,
            has_rms_rope: true,
        };
        let win_no_fp8_caps = QuantKernelCapabilities {
            has_fp8_gemm: false,
            ..all_caps
        };
        let all_lanes = [
            QuantLane::Bf16,
            QuantLane::Fp16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Fp8Tensorwise,
            QuantLane::SvdqNvfp4,
            QuantLane::Nvfp4,
            QuantLane::W4A8ConvRot,
        ];
        let all_profiles = [
            InferenceProfile::Exact,
            InferenceProfile::Quality,
            InferenceProfile::Fast,
            InferenceProfile::Aggressive,
        ];

        assert_eq!(SmArch::ALL.len(), 8);
        for &arch in SmArch::ALL {
            // 1. Linear backend parity across every QuantLane & sidecar capability profile.
            for lane in all_lanes {
                assert_eq!(
                    select_linear_backend(arch, lane, true),
                    select_quant_linear_backend(arch, lane, all_caps),
                    "select_linear_backend vs select_quant_linear_backend mismatch on ({arch:?}, {lane:?})"
                );
            }

            // 2. FP8 rowwise dispatch (with and without sidecar gemm_fp8.cu, e.g. Windows sm_120).
            if arch.supports_fp8() {
                assert_eq!(
                    select_linear_backend(arch, QuantLane::Fp8Rowwise, true),
                    LinearBackend::Fp8Rowwise,
                    "{arch:?} supports FP8 and must select LinearBackend::Fp8Rowwise"
                );
                assert_eq!(
                    select_quant_linear_backend(arch, QuantLane::Fp8Rowwise, win_no_fp8_caps),
                    LinearBackend::Fp8Rowwise,
                    "{arch:?} without sidecar gemm_fp8 must still select LinearBackend::Fp8Rowwise via cuBLASLt"
                );
                assert_eq!(
                    select_fp8_gemm_family_for_shape(arch, false, 1024, 3072),
                    Some(Fp8GemmFamily::CublasLtRowwise),
                    "{arch:?} with has_fp8_gemm=false must fall back to CublasLtRowwise"
                );
                assert!(
                    select_fp8_gemm_family_for_shape(arch, true, 1024, 3072).is_some(),
                    "{arch:?} with has_fp8_gemm=true must select an FP8 GEMM family"
                );
            } else {
                assert_eq!(
                    select_linear_backend(arch, QuantLane::Fp8Rowwise, true),
                    LinearBackend::CublasLtBf16
                );
                assert_eq!(select_fp8_gemm_family_for_shape(arch, true, 1024, 3072), None);
                assert_eq!(select_fp8_gemm_family_for_shape(arch, false, 1024, 3072), None);
            }

            // 3. INT8 & Sm100 / Sm103 consistency across ops, adapter, and catalog.
            let auto_qp = QuantPolicy::auto();
            let resolved_int8 = auto_qp.resolve_lane("blk.0.attn_q", QuantLane::Int8ConvRot, arch);
            let catalog_int8 = reg.select_linear(arch, QuantLane::Int8ConvRot).unwrap();
            if arch == SmArch::Sm103 {
                assert_eq!(resolved_int8, QuantLane::Bf16);
                assert_eq!(catalog_int8.id, "gemm.cublaslt_dense");
                assert_eq!(select_int8_gemm_backend(arch, 1024, 3072, false, true, all_caps), None);
                assert_eq!(select_w4a8_exec_path(arch, 1024, 3072, -1, true, all_caps), None);
                assert!(!BenchWeightLane::Auto.resolve_allow_int8(arch.sm_code(), true));
                assert!(!BenchWeightLane::Int8.resolve_allow_int8(arch.sm_code(), true));
            } else {
                assert_eq!(resolved_int8, QuantLane::Int8ConvRot);
                assert_eq!(
                    select_linear_backend(arch, QuantLane::Int8ConvRot, true),
                    LinearBackend::CozyInt8ConvRot
                );
                let expected_int8_backend = match arch {
                    SmArch::Sm90 => Int8GemmBackend::TmaWgmma,
                    SmArch::Sm100 => Int8GemmBackend::TmaTcgen05,
                    _ => Int8GemmBackend::MmaSyncSm80,
                };
                let expected_catalog_id = match arch {
                    SmArch::Sm90 | SmArch::Sm100 => "gemm.int8_convrot_tma",
                    _ => "gemm.int8_convrot_mma_sync",
                };
                assert_eq!(
                    select_int8_gemm_backend(arch, 1024, 3072, false, true, all_caps),
                    Some(expected_int8_backend),
                    "INT8 backend mismatch on {arch:?}"
                );
                assert_eq!(
                    catalog_int8.id, expected_catalog_id,
                    "KernelRegistry::select_linear({arch:?}, Int8ConvRot) must match runtime dispatch"
                );
                assert!(
                    BenchWeightLane::Auto.resolve_allow_int8(arch.sm_code(), true),
                    "BenchWeightLane::Auto must allow INT8 on INT8-capable {arch:?}"
                );
                assert!(
                    BenchWeightLane::Int8.resolve_allow_int8(arch.sm_code(), true),
                    "BenchWeightLane::Int8 must allow INT8 on INT8-capable {arch:?}"
                );
            }

            // 4. SDPA head_dim dispatch matrix (incl. Ampere head_dim=40 SDXL ControlNet & 72 SigLIP2).
            for head_dim in [40usize, 64, 72, 80, 96, 160, 192, 256] {
                assert_eq!(
                    select_sdpa_backend(arch, head_dim, true),
                    SdpaBackend::Cudnn9Flash,
                    "({arch:?}, head_dim={head_dim}, cudnn=true) must use Cudnn9Flash, never scalar"
                );
                assert_eq!(
                    select_sdpa_backend(arch, head_dim, false),
                    SdpaBackend::StrassenFlashScalar,
                    "({arch:?}, head_dim={head_dim}, cudnn=false)"
                );
            }
            assert_eq!(
                select_sdpa_backend(arch, 128, true),
                if arch.prefers_cudnn_sdpa() {
                    SdpaBackend::Cudnn9Flash
                } else {
                    SdpaBackend::StrassenFlashMma
                },
                "({arch:?}, head_dim=128, cudnn=true)"
            );
            assert_eq!(
                select_sdpa_backend(arch, 128, false),
                SdpaBackend::StrassenFlashMma,
                "({arch:?}, head_dim=128, cudnn=false)"
            );
            for scalar_dim in [0usize, 36, 384, 512] {
                assert_eq!(
                    select_sdpa_backend(arch, scalar_dim, true),
                    SdpaBackend::StrassenFlashScalar,
                    "({arch:?}, head_dim={scalar_dim}, cudnn=true)"
                );
            }

            // 5. Conv8 dispatch agrees 100% with NATIVE_KERNEL_INVENTORY `conv.vae_conv8`.
            let conv8_desc = reg
                .descriptors()
                .iter()
                .find(|d| d.id == "conv.vae_conv8")
                .expect("conv.vae_conv8 descriptor");
            assert_eq!(
                select_conv8_config(arch, true).is_some(),
                conv8_desc.supports_arch(arch),
                "select_conv8_config vs catalog conv.vae_conv8 mismatch on {arch:?}"
            );

            // 6. Catalog attention selection is always valid and hardware-faithful across all lanes.
            for lane in all_lanes {
                let attn_desc = reg
                    .select_attention(arch, lane)
                    .unwrap_or_else(|e| panic!("select_attention({arch:?}, {lane:?}) failed: {e}"));
                assert!(attn_desc.supports_arch(arch));
                assert!(attn_desc.supports_lane(lane));
                if arch.supports_tcgen05() {
                    assert_eq!(
                        attn_desc.id, "attn.fa2_cudnn_sdpa",
                        "datacenter Blackwell ({arch:?}, {lane:?}) must resolve to cuDNN SDPA"
                    );
                }
            }

            // 7. AttentionPolicy table resolves and validates cleanly across every Workload x Profile x SM,
            //    with strictly zero 4-bit automatic defaults.
            for profile in all_profiles {
                for &workload in ModelWorkload::ALL {
                    let pol = AttentionPolicy::from_table(workload, profile, arch);
                    let eff = pol
                        .effective_backend(arch, 5, 6, 8, 16_384, 512, false)
                        .unwrap_or_else(|e| {
                            panic!(
                                "effective_backend failed for ({workload:?}, {arch:?}, {profile:?}): {e}"
                            )
                        });
                    assert!(
                        !eff.is_4bit(),
                        "automatic AttentionTable entry ({workload:?}, {profile:?}, {arch:?}) must never select 4-bit {eff:?}"
                    );
                    eff.validate_for_arch(arch).unwrap_or_else(|e| {
                        panic!("validate_for_arch failed for ({workload:?}, {arch:?}, {profile:?}, {eff:?}): {e}")
                    });
                }
            }
        }
    }

    #[test]
    fn test_op_arch_matrix_invariants() {
        use crate::kernels::catalog::ARCH_SPECS;
        use crate::v1::adapter::{
            AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload,
        };

        #[derive(Debug, Clone, Copy)]
        enum OpKind {
            Linear(QuantLane),
            Sdpa(AttentionBackend),
            Conv2d,
            Conv3dConv8,
            W4A8,
            Int8Gemm,
        }

        let all_ops = [
            OpKind::Linear(QuantLane::Bf16),
            OpKind::Linear(QuantLane::Fp16),
            OpKind::Linear(QuantLane::Fp8Rowwise),
            OpKind::Linear(QuantLane::Fp8Tensorwise),
            OpKind::Linear(QuantLane::Int8ConvRot),
            OpKind::Linear(QuantLane::Nvfp4),
            OpKind::Linear(QuantLane::SvdqNvfp4),
            OpKind::Linear(QuantLane::W4A8ConvRot),
            OpKind::Sdpa(AttentionBackend::Auto),
            OpKind::Sdpa(AttentionBackend::Cudnn9),
            OpKind::Sdpa(AttentionBackend::Fa2),
            OpKind::Sdpa(AttentionBackend::Int8Dense),
            OpKind::Sdpa(AttentionBackend::Sage2Fp8),
            OpKind::Sdpa(AttentionBackend::Fp8Dense),
            OpKind::Sdpa(AttentionBackend::Sol),
            OpKind::Sdpa(AttentionBackend::SolInt8),
            OpKind::Sdpa(AttentionBackend::SolWgmma),
            OpKind::Sdpa(AttentionBackend::SolFp8),
            OpKind::Sdpa(AttentionBackend::Attn4),
            OpKind::Sdpa(AttentionBackend::Sage3),
            OpKind::Conv2d,
            OpKind::Conv3dConv8,
            OpKind::W4A8,
            OpKind::Int8Gemm,
        ];

        let all_caps = QuantKernelCapabilities {
            has_int8_convrot: true,
            has_int8_tma_gemm: true,
            has_int8_gemv: true,
            has_fp8_gemm: true,
            has_svdq: true,
            has_w4a8: true,
            has_nvfp4: true,
            has_conv8: true,
            has_rotate_prologue: true,
            has_rms_rope: true,
        };

        assert_eq!(ARCH_SPECS.len(), 8);
        for spec in ARCH_SPECS {
            let arch = spec.arch;
            for op in all_ops {
                match op {
                    OpKind::Linear(lane) => {
                        let backend = select_quant_linear_backend(arch, lane, all_caps);
                        if !spec.has_int8_tc {
                            assert!(
                                !matches!(
                                    backend,
                                    LinearBackend::CozyInt8ConvRot | LinearBackend::W4A8ConvRot
                                ),
                                "{arch:?} lacks INT8 TC but resolved {lane:?} to {backend:?}"
                            );
                        }
                        if !spec.has_fp8_tc {
                            assert!(
                                !matches!(
                                    backend,
                                    LinearBackend::Fp8Rowwise | LinearBackend::Fp8Tensorwise
                                ),
                                "{arch:?} lacks FP8 TC but resolved {lane:?} to {backend:?}"
                            );
                        }
                        if !spec.has_nvfp4_tc {
                            assert!(
                                !matches!(backend, LinearBackend::Nvfp4 | LinearBackend::SvdqNvfp4),
                                "{arch:?} lacks NVFP4 TC but resolved {lane:?} to {backend:?}"
                            );
                        }
                    }
                    OpKind::Sdpa(backend) => {
                        let res = backend.validate_for_arch(arch);
                        if matches!(
                            backend,
                            AttentionBackend::Int8Dense | AttentionBackend::SolInt8
                        ) {
                            assert_eq!(
                                res.is_ok(),
                                spec.has_int8_tc,
                                "{arch:?} INT8 TC validation mismatch for {backend:?}"
                            );
                        }
                        if matches!(
                            backend,
                            AttentionBackend::Sage2Fp8 | AttentionBackend::SolWgmma
                        ) {
                            assert_eq!(
                                res.is_ok(),
                                spec.has_wgmma,
                                "{arch:?} Hopper WGMMA validation mismatch for {backend:?}"
                            );
                        }
                        if matches!(
                            backend,
                            AttentionBackend::Fp8Dense | AttentionBackend::SolFp8
                        ) {
                            assert_eq!(
                                res.is_ok(),
                                spec.has_tcgen05,
                                "{arch:?} Blackwell tcgen05 validation mismatch for {backend:?}"
                            );
                        }
                        if matches!(backend, AttentionBackend::Attn4) {
                            assert_eq!(res.is_ok(), spec.has_attn4_int4);
                        }
                        if matches!(backend, AttentionBackend::Sage3) {
                            assert_eq!(res.is_ok(), spec.has_sage3_fp4);
                        }
                    }
                    OpKind::Conv2d => {
                        assert_eq!(select_conv2d_backend(true), Conv2dBackend::Cudnn9TensorCore);
                        assert_eq!(select_conv2d_backend(false), Conv2dBackend::Im2ColCublasLt);
                    }
                    OpKind::Conv3dConv8 => {
                        let cfg = select_conv8_config(arch, true);
                        assert_eq!(cfg, spec.conv8_tile_config);
                        if !spec.has_int8_tc {
                            assert_eq!(cfg, None);
                        }
                    }
                    OpKind::W4A8 => {
                        let path = select_w4a8_exec_path(arch, 4096, 3072, -1, true, all_caps);
                        assert_eq!(path.is_some(), spec.has_int8_tc);
                    }
                    OpKind::Int8Gemm => {
                        let gemm =
                            select_int8_gemm_backend(arch, 1024, 3072, false, true, all_caps);
                        assert_eq!(gemm.is_some(), spec.has_int8_tc);
                    }
                }
            }

            // H3 automatic Sol coverage invariant across all 8 SMs:
            // Sm80/86/89/120/121 -> SolInt8, Sm90 -> native Hopper SolWgmma, Sm100/103 -> native
            // Blackwell tcgen05 SolFp8 (all engage at seq_len = 32_768 >= 16_384).
            for profile in [InferenceProfile::Fast, InferenceProfile::Aggressive] {
                for workload in [
                    ModelWorkload::H3Turbo,
                    ModelWorkload::H3Regular,
                    ModelWorkload::H3Regenerate,
                ] {
                    let pol = AttentionPolicy::from_table(workload, profile, arch);
                    let sparse = pol.is_sparse_call(5, 10, 30, 32_768, 512, false);
                    assert_eq!(
                        sparse, spec.allows_auto_h3_sol,
                        "H3 auto Sol mismatch for ({workload:?}, {arch:?}, {profile:?})"
                    );
                }
            }
        }
    }
}
