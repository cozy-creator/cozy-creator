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

/// High-level GPU operator helpers over [`crate::tensor::TensorView`], [`crate::cuda_ffi::CublasLt`],
/// and [`crate::cuda_ffi::StrassenKernelOps`].
#[cfg(feature = "cuda")]
pub mod gpu {
    use crate::cuda_ffi::{CublasLt, DeviceBuf, StrassenKernelOps, StreamHandle};
    use crate::kernels::SmArch;
    use crate::ops::{SdpaBackend, select_sdpa_backend};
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
}
