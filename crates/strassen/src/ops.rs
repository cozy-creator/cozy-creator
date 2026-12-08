//! Architecture-aware high-level operator dispatch & execution helpers (`strassen::ops`).
//!
//! Encapsulates Cozy's GPU-verified SM dispatch rules (Ampere/Ada/Hopper/Blackwell datacenter
//! vs consumer SM120) so model crates in `crates/models/*` can select and invoke `linear`,
//! `sdpa`, and `conv2d` cleanly without duplicating SM-specific branching.

use serde::{Deserialize, Serialize};

use crate::kernels::{QuantLane, SmArch};
use crate::{Error, Result};

/// Attention kernel backend selector shared across Strassen model runners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AttnBackend {
    /// Automatic per-SM selection: cuDNN 9 Flash SDPA on `sm_90`/`sm_100`/`sm_103` when
    /// available (WGMMA FA3 on H200, `tcgen05` UMMA on B200/B300), and portable PTX MMA
    /// FlashAttention-2 (`fa2`) on `sm_80`/`sm_86`/`sm_89`/`sm_120`.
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
    pub fn resolve_allow_int8(self, sm_code: u32, sidecar_has_int8: bool) -> bool {
        match self {
            Self::Bf16 => false,
            Self::Int8 => sidecar_has_int8,
            Self::Auto => {
                let arch_prefers_int8 = SmArch::from_sm_code(sm_code)
                    .is_none_or(SmArch::prefers_sm80_int8_convrot);
                sidecar_has_int8 && arch_prefers_int8
            }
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
    /// Blackwell SM120 NVFP4 SVDQuant GEMM (`svdq.nvfp4`).
    SvdqNvfp4,
}

/// Selected backend for scaled dot-product attention (SDPA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdpaBackend {
    /// Runtime-loaded cuDNN 9 Composite Flash SDPA (`sm_90` WGMMA FA3, `sm_100` UMMA, `head_dim=64`).
    Cudnn9Flash,
    /// Strassen PTX `mma.sync` FlashAttention-2 (`head_dim=128`, Ampere/Ada/SM120).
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
    match lane {
        QuantLane::Int8ConvRot if has_cozy_int8 => LinearBackend::CozyInt8ConvRot,
        QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise
            if matches!(arch, SmArch::Sm89 | SmArch::Sm90 | SmArch::Sm100 | SmArch::Sm120) =>
        {
            LinearBackend::Fp8Rowwise
        }
        QuantLane::SvdqNvfp4 if matches!(arch, SmArch::Sm100 | SmArch::Sm120) => {
            LinearBackend::SvdqNvfp4
        }
        _ => LinearBackend::CublasLtBf16,
    }
}

/// Recommend the default automatic weight quantization lane for `arch` when a model runner is
/// configured with `--lane auto`.
pub fn recommended_auto_lane(arch: SmArch, has_cozy_int8: bool) -> QuantLane {
    match arch {
        // Datacenter H100/H200 (SM90) & B200/B300 (SM100) deliver higher throughput on dense BF16.
        SmArch::Sm90 | SmArch::Sm100 => QuantLane::Bf16,
        // Consumer/prosumer Ampere/Ada/Blackwell (RTX 3090/4090/5090/PRO 6000) gain ~1.5-2x on int8.convrot.
        SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 if has_cozy_int8 => QuantLane::Int8ConvRot,
        _ => QuantLane::Bf16,
    }
}

/// Choose the optimal BF16 SDPA backend for `(arch, head_dim, has_cudnn_sdpa)`.
pub fn select_sdpa_backend(
    arch: SmArch,
    head_dim: usize,
    has_cudnn_sdpa: bool,
) -> SdpaBackend {
    if has_cudnn_sdpa
        && (matches!(arch, SmArch::Sm90 | SmArch::Sm100) || (head_dim == 64 && arch != SmArch::Sm86))
    {
        return SdpaBackend::Cudnn9Flash;
    }
    if head_dim == 128 {
        SdpaBackend::StrassenFlashMma
    } else if has_cudnn_sdpa && (head_dim == 64 || head_dim == 80 || head_dim == 96) {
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
            has_conv8: ops.has_conv8(),
            has_rotate_prologue: ops.has_rotate_prologue(),
            has_rms_rope: ops.has_rms_rope(),
        }
    }
}

/// Selected FP8 rowwise Tensor Core GEMM family exported by `strassen_fp8_gemm` (`gemm/gemm_fp8.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8GemmFamily {
    /// Hopper `sm_90a` WGMMA FP8 fast-accum GEMM (`cozy_int8::wgmma::fp8_gemm`).
    Wgmma,
    /// Datacenter Blackwell `sm_100a`/`sm_103a` `tcgen05` FP8 GEMM (`cozy_int8::tcgen05::fp8_gemm`, 2.5–2.9 PF).
    Tcgen05,
    /// Consumer Blackwell `sm_120a`/`sm_121a` TMA `mma.sync` FP8 GEMM (`cozy_int8::mma_sync::fp8_gemm`).
    MmaSyncSm120,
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
    match arch {
        SmArch::Sm90 => Some(Fp8GemmFamily::Wgmma),
        SmArch::Sm100 | SmArch::Sm103 => Some(Fp8GemmFamily::Tcgen05),
        SmArch::Sm120 | SmArch::Sm121 => Some(Fp8GemmFamily::MmaSyncSm120),
        SmArch::Sm80 | SmArch::Sm86 | SmArch::Sm89 => None,
    }
}

/// Select the best INT8 ConvRot linear kernel for `(arch, m, k, has_prologue, same_io_dtype, caps)`:
/// - Prefers one-launch `Gemv` when `1 <= m <= 4`, no fused prologue, matching I/O dtype, and the
///   quantized rows fit in `rotate.cu`'s 48 KiB shared-memory budget (`m * k + m * 36 <= 49152`).
/// - Prefers `TmaWgmma` on `sm_90` and `TmaTcgen05` on `sm_100` when `has_int8_tma_gemm` is true.
/// - Prefers `MmaSyncSm80` (`gemm_sm80.cu`) on `sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121` (and as
///   fallback on `sm_90`/`sm_100` when TMA was not compiled).
/// - Returns `None` on `sm_103` (B300 lacks INT8 tensor cores).
pub fn select_int8_gemm_backend(
    arch: SmArch,
    m: usize,
    k: usize,
    has_prologue: bool,
    same_io_dtype: bool,
    caps: QuantKernelCapabilities,
) -> Option<Int8GemmBackend> {
    if matches!(arch, SmArch::Sm103) || m == 0 || k == 0 || k > 32_768 || !k.is_multiple_of(256) {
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
    match arch {
        SmArch::Sm90 if caps.has_int8_tma_gemm => Some(Int8GemmBackend::TmaWgmma),
        SmArch::Sm100 if caps.has_int8_tma_gemm => Some(Int8GemmBackend::TmaTcgen05),
        SmArch::Sm80
        | SmArch::Sm86
        | SmArch::Sm89
        | SmArch::Sm90
        | SmArch::Sm100
        | SmArch::Sm120
        | SmArch::Sm121
            if caps.has_int8_convrot =>
        {
            Some(Int8GemmBackend::MmaSyncSm80)
        }
        _ => None,
    }
}

/// Select the optimal linear backend for `(arch, lane, caps)` using full xs-234 Slice 3 capability probes.
pub fn select_quant_linear_backend(
    arch: SmArch,
    lane: QuantLane,
    caps: QuantKernelCapabilities,
) -> LinearBackend {
    match lane {
        QuantLane::Int8ConvRot
            if !matches!(arch, SmArch::Sm103)
                && (caps.has_int8_tma_gemm || caps.has_int8_convrot) =>
        {
            LinearBackend::CozyInt8ConvRot
        }
        QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise
            if select_fp8_gemm_family(arch, caps.has_fp8_gemm).is_some() =>
        {
            LinearBackend::Fp8Rowwise
        }
        QuantLane::SvdqNvfp4 if arch.supports_blackwell_fp4() && caps.has_svdq => {
            LinearBackend::SvdqNvfp4
        }
        _ => LinearBackend::CublasLtBf16,
    }
}

/// Recommend the highest-throughput quantization lane for `(arch, caps)` across xs-234 Slice 3 kernels:
/// - `sm_100`/`sm_103` (B200/B300): `Fp8Rowwise` (`tcgen05` 2.5–2.9 PF) when available, else `Bf16`.
/// - `sm_90` (H100/H200): `Fp8Rowwise` (WGMMA FP8) when available, else `Int8ConvRot` (WGMMA TMA), else `Bf16`.
/// - `sm_120`/`sm_121` (RTX 5090 / PRO 6000 / DGX Spark): `SvdqNvfp4` when available, else `Int8ConvRot`,
///   else `Fp8Rowwise`, else `Bf16`.
/// - `sm_80`/`sm_86`/`sm_89`: `Int8ConvRot` when available, else `Bf16`.
pub fn recommended_quant_lane(arch: SmArch, caps: QuantKernelCapabilities) -> QuantLane {
    match arch {
        SmArch::Sm100 | SmArch::Sm103 => {
            if caps.has_fp8_gemm {
                QuantLane::Fp8Rowwise
            } else {
                QuantLane::Bf16
            }
        }
        SmArch::Sm90 => {
            if caps.has_fp8_gemm {
                QuantLane::Fp8Rowwise
            } else if caps.has_int8_tma_gemm {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            }
        }
        SmArch::Sm120 | SmArch::Sm121 => {
            if caps.has_svdq {
                QuantLane::SvdqNvfp4
            } else if caps.has_int8_convrot {
                QuantLane::Int8ConvRot
            } else if caps.has_fp8_gemm {
                QuantLane::Fp8Rowwise
            } else {
                QuantLane::Bf16
            }
        }
        SmArch::Sm80 | SmArch::Sm86 | SmArch::Sm89 => {
            if caps.has_int8_convrot {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            }
        }
    }
}

/// Select the preferred `conv/conv8.cu` tile config for `(arch, has_conv8)`.
///
/// - Config `2` (`128x128x128`, 4-stage, 132 KiB smem) on datacenter `sm_80`/`sm_90`/`sm_100`.
/// - Config `0` (`128x128x128`, 3-stage, 99 KiB smem) on `sm_86`/`sm_89`/`sm_120`/`sm_121`.
/// - `None` on `sm_103` (B300 lacks INT8 MMA) or when `has_conv8 == false`.
pub fn select_conv8_config(arch: SmArch, has_conv8: bool) -> Option<i32> {
    if !has_conv8 || matches!(arch, SmArch::Sm103) {
        return None;
    }
    match arch {
        SmArch::Sm80 | SmArch::Sm90 | SmArch::Sm100 => Some(2),
        SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 | SmArch::Sm121 => Some(0),
        SmArch::Sm103 => None,
    }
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

/// High-level GPU operator helpers over [`crate::tensor::TensorView`], [`crate::cuda_ffi::CublasLt`],
/// and [`crate::cuda_ffi::StrassenKernelOps`].
#[cfg(feature = "cuda")]
pub mod gpu {
    use crate::cuda_ffi::{CozyInt8Prologue, CublasLt, DeviceBuf, StrassenKernelOps, StreamHandle};
    use crate::kernels::SmArch;
    use crate::ops::{
        Fp8GemmFamily, Int8GemmBackend, QuantKernelCapabilities, SdpaBackend, select_conv8_config,
        select_fp8_gemm_family, select_int8_gemm_backend, select_sdpa_backend, svdq_shape_fits,
    };
    use crate::tensor::{DType, TensorView};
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
        cublas.linear_bf16(x.ptr(), w.ptr(), out.ptr(), m, n, k, workspace, stream)?;
        if let Some(b) = bias {
            if b.dtype() != DType::Bf16 || b.numel() != n {
                return Err(Error::Config(format!(
                    "linear_bf16 bias mismatch: expected {n} BF16 elements, got {:?} ({})",
                    b.dims(),
                    b.dtype()
                )));
            }
            ops.add_bias_bf16(out.ptr(), b.ptr(), m as i64, n as i32, stream)?;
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

    /// Execute `SmArch`-aware FP8 E4M3 rowwise linear projection:
    /// `out[m, n] = (fp8_quant(prologue(x))[m, k] @ w[n, k]^T) * scales[m] * w_scale[n] + bias[n]?`.
    ///
    /// Dispatches `sm_90a` WGMMA, `sm_100a`/`sm_103a` `tcgen05` (2.5–2.9 PF), or `sm_120a`/`sm_121a`
    /// TMA `mma.sync` via `strassen_fp8_quantize` + `strassen_fp8_gemm`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8(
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
        stream: StreamHandle,
    ) -> Result<Fp8GemmFamily> {
        let family = select_fp8_gemm_family(arch, ops.has_fp8_gemm()).ok_or_else(|| {
            Error::Unsupported(format!(
                "linear_fp8 unavailable on {arch:?} (sidecar has_fp8_gemm={})",
                ops.has_fp8_gemm()
            ))
        })?;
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
        if x.dims().len() != 2 || w.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_fp8 expects 2D x/w/out views (got x={:?}, w={:?}, out={:?})",
                x.dims(),
                w.dims(),
                out.dims()
            )));
        }
        let (m, k) = (x.dims()[0], x.dims()[1]);
        let (n, wk) = (w.dims()[0], w.dims()[1]);
        if wk != k
            || out.dims() != [m, n]
            || q_act.numel() < m * k
            || act_scales.numel() < m
            || w_scale.numel() < n
            || k == 0
            || !k.is_multiple_of(16)
            || k > 32_768
        {
            return Err(Error::Config(format!(
                "linear_fp8 shape mismatch: x=[{m},{k}], w=[{n},{wk}], out={:?}, q_act={}, act_scales={}, w_scale={}",
                out.dims(),
                q_act.numel(),
                act_scales.numel(),
                w_scale.numel()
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
            m as i32,
            k as i32,
            prologue,
            stream,
        )?;
        ops.fp8_gemm(
            q_act.ptr(),
            w.ptr(),
            act_scales.ptr(),
            w_scale.ptr(),
            bias.map(TensorView::ptr),
            out.ptr(),
            n as i64,
            out_half,
            m as i32,
            n as i32,
            k as i32,
            sms,
            config,
            stream,
        )?;
        Ok(family)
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
        if x.dims().len() != 2 || w.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_int8_best expects 2D x/w/out views (got x={:?}, w={:?}, out={:?})",
                x.dims(),
                w.dims(),
                out.dims()
            )));
        }
        let (m, k) = (x.dims()[0], x.dims()[1]);
        let (n, wk) = (w.dims()[0], w.dims()[1]);
        if wk != k
            || out.dims() != [m, n]
            || q_act.numel() < m * k
            || act_scales.numel() < m
            || w_scale.numel() < n
        {
            return Err(Error::Config(format!(
                "linear_int8_best shape mismatch: x=[{m},{k}], w=[{n},{wk}], out={:?}, q_act={}, act_scales={}, w_scale={}",
                out.dims(),
                q_act.numel(),
                act_scales.numel(),
                w_scale.numel()
            )));
        }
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
                m as i32,
                n as i32,
                k as i32,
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
                m as i32,
                k as i32,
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
                m as i32,
                k as i32,
                &empty,
                stream,
            )?;
        } else {
            ops.int8_rotate_quantize(
                x.ptr(),
                q_act.ptr(),
                act_scales.ptr(),
                m as i32,
                k as i32,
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
                    n as i64,
                    out_half,
                    m as i32,
                    n as i32,
                    k as i32,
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
                    n as i64,
                    out_half,
                    m as i32,
                    n as i32,
                    k as i32,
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

    /// Execute Blackwell consumer/prosumer (`sm_120a`/`sm_121a`) NVFP4 SVDQuant linear projection:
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
                "linear_svdq requires Blackwell sm120/sm121 and sidecar strassen_svdq_* (arch={arch:?}, has_svdq={})",
                ops.has_svdq()
            )));
        }
        let x_half = is_half_dtype(x.dtype())?;
        let out_half = is_half_dtype(out.dtype())?;
        if x.dims().len() != 2 || out.dims().len() != 2 {
            return Err(Error::Config(format!(
                "linear_svdq expects 2D x and out views (got x={:?}, out={:?})",
                x.dims(),
                out.dims()
            )));
        }
        let (m, k) = (x.dims()[0], x.dims()[1]);
        let n = out.dims()[1];
        if out.dims()[0] != m || !svdq_shape_fits(n, k, rank) {
            return Err(Error::Config(format!(
                "linear_svdq shape/rank unsupported: x=[{m},{k}], out={:?}, rank={rank} (requires N%128==0, K%64==0, R in {{32,64,128}})",
                out.dims()
            )));
        }
        if p.dtype() != DType::F32 || gx.dtype() != DType::F32 || gw.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "linear_svdq requires F32 p/gx/gw scales (got p={}, gx={}, gw={})",
                p.dtype(),
                gx.dtype(),
                gw.dtype()
            )));
        }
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
            m as i32,
            k as i32,
            rank as i32,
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
            m as i32,
            n as i32,
            k as i32,
            rank as i32,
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
        if x_q.dims().len() != 5 || w_q.dims().len() != 3 || out.dims().len() != 5 {
            return Err(Error::Config(format!(
                "conv8_3d expects 5D NDHWC x_q/out and 3D [K, taps, C] w_q (got x_q={:?}, w_q={:?}, out={:?})",
                x_q.dims(),
                w_q.dims(),
                out.dims()
            )));
        }
        let (n, d, h, wd, c) = (
            x_q.dims()[0],
            x_q.dims()[1],
            x_q.dims()[2],
            x_q.dims()[3],
            x_q.dims()[4],
        );
        let (k_out, taps, w_c) = (w_q.dims()[0], w_q.dims()[1], w_q.dims()[2]);
        let (out_n, z, p, q_out, out_k) = (
            out.dims()[0],
            out.dims()[1],
            out.dims()[2],
            out.dims()[3],
            out.dims()[4],
        );
        let expected_taps = (kernel_trs.0 as usize) * (kernel_trs.1 as usize) * (kernel_trs.2 as usize);
        if w_c != c || taps != expected_taps || out_n != n || out_k != k_out {
            return Err(Error::Config(format!(
                "conv8_3d shape mismatch: x_q={:?}, w_q={:?} (expected taps={expected_taps}), out={:?}",
                x_q.dims(),
                w_q.dims(),
                out.dims()
            )));
        }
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
                n as i32,
                d as i32,
                h as i32,
                wd as i32,
                c as i32,
                k_out as i32,
                kernel_trs.0,
                kernel_trs.1,
                kernel_trs.2,
                pad_trs.0,
                pad_trs.1,
                pad_trs.2,
                z as i32,
                p as i32,
                q_out as i32,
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
            "conv8_3d shape (C={c}, K={k_out}) not supported by any conv8 tile config on {arch:?}"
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
        // Datacenter SM90 / SM100 prefer dense BF16 on auto.
        assert_eq!(recommended_auto_lane(SmArch::Sm90, true), QuantLane::Bf16);
        assert_eq!(recommended_auto_lane(SmArch::Sm100, true), QuantLane::Bf16);
        // Consumer/prosumer SM89 / SM120 prefer int8.convrot when sidecar exports cozy_int8.
        assert_eq!(
            recommended_auto_lane(SmArch::Sm89, true),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            recommended_auto_lane(SmArch::Sm120, true),
            QuantLane::Int8ConvRot
        );
        assert_eq!(recommended_auto_lane(SmArch::Sm120, false), QuantLane::Bf16);

        assert_eq!(
            select_linear_backend(SmArch::Sm120, QuantLane::Int8ConvRot, true),
            LinearBackend::CozyInt8ConvRot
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
        // Hopper / B200 prefer cuDNN 9 Flash SDPA when available.
        assert_eq!(
            select_sdpa_backend(SmArch::Sm90, 128, true),
            SdpaBackend::Cudnn9Flash
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm100, 128, true),
            SdpaBackend::Cudnn9Flash
        );
        // SM89 / SM120 use Strassen PTX MMA FA2 for head_dim=128 and cuDNN 9 for SDXL head_dim=64.
        assert_eq!(
            select_sdpa_backend(SmArch::Sm120, 128, true),
            SdpaBackend::StrassenFlashMma
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm120, 64, true),
            SdpaBackend::Cudnn9Flash
        );
        assert_eq!(
            select_sdpa_backend(SmArch::Sm120, 64, false),
            SdpaBackend::StrassenFlashScalar
        );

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

        // 5. Conv8 3D config selection (excludes sm_103).
        assert_eq!(select_conv8_config(SmArch::Sm80, true), Some(2));
        assert_eq!(select_conv8_config(SmArch::Sm90, true), Some(2));
        assert_eq!(select_conv8_config(SmArch::Sm100, true), Some(2));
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
}
