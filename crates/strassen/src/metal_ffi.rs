//! Localized dynamic Apple Silicon Metal & MetalPerformanceShaders (MPS) FFI boundary
//! (`strassen::metal_ffi`).
//!
//! Architecture invariants:
//! - **Zero external Objective-C crates**: loads `/System/Library/Frameworks/{Metal,
//!   MetalPerformanceShaders,Foundation}.framework` and `/usr/lib/libobjc.A.dylib` dynamically via
//!   `libloading`, following the exact pattern proven in `crates/platform/src/gpu/apple.rs`.
//! - **Localized `unsafe`**: all `objc_msgSend` and raw pointer operations are strictly confined
//!   to this module with explicit `// SAFETY:` comments (`#![deny(clippy::undocumented_unsafe_blocks)]`),
//!   exposing a 100% safe [`MetalContext`] API to `strassen::v1`.
//! - **Unified Memory (UMA)**: allocates `MTLResourceStorageModeShared` buffers through
//!   [`varena::metal::MetalBufferPool`] with working-set budgeting and content-addressed SHA-256
//!   deduplication (0 PCIe H2D copies).
//! - **Command batching**: compute and MPS kernels encode sequentially onto an active
//!   `MTLCommandBuffer` and flush on [`MetalContext::sync`] (or high command count), avoiding
//!   per-op CPU-GPU roundtrip stalls.

#![allow(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(target_os = "macos")]
use std::collections::HashMap;
#[cfg(target_os = "macos")]
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::Mutex;

use varena::metal::{MetalBufferHandle, MetalBufferPool, MetalError};

use crate::v1::tensor::DType;
use crate::{Error, Result};

/// Default precompiled Metal kernel library filename.
pub const DEFAULT_METALLIB_FILENAME: &str = "strassen_kernels_apple.metallib";

/// Default Metal shader source filename used as a dev fallback if no `.metallib` is present.
pub const DEFAULT_METAL_SOURCE_FILENAME: &str = "kernels.metal";

/// Maximum compute buffer/bytes argument slots supported by Metal (`0..=30`, `#4591`).
pub const MAX_METAL_COMPUTE_ARGS: usize = 31;

/// Convert a [`varena::metal::MetalError`] into [`crate::Error`].
pub(crate) fn map_metal_err(err: MetalError) -> Error {
    match err {
        MetalError::OutOfMemory { .. } => Error::OutOfMemory(err.to_string()),
        MetalError::Unavailable(msg) => Error::Unsupported(msg),
        MetalError::AllocationFailed { .. } => Error::OutOfMemory(err.to_string()),
        MetalError::Invalid(msg) => Error::Config(msg.to_owned()),
    }
}

/// Convert a `usize` kernel dimension/count into `u32`, failing loudly on overflow.
#[inline]
pub(crate) fn to_u32(val: usize, name: &str) -> Result<u32> {
    u32::try_from(val).map_err(|_| {
        Error::Config(format!(
            "Metal kernel parameter {name}={val} exceeds u32::MAX"
        ))
    })
}

/// Supported Metal compute element dtypes (all accumulate in FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MetalDType {
    Bf16,
    F16,
    F32,
}

/// Metal `MTLFunctionConstantValues` entry (`b13235` `FC_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MetalFnConst { Bool(u32, bool), I16(u32, i16), I32(u32, i32) }

/// Apple Silicon Metal GPU capability family (`#4652`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalGpuFamily {
    /// M1 / M2 (Pro/Max/Ultra): `simdgroup_float8x8` / `simdgroup_half8x8` MMA (`-std=metal3.1`).
    Apple7_8,
    /// M3 / M4 / M5 (Pro/Max/Ultra): native hardware `bfloat` (`simdgroup_bfloat8x8`, `-std=metal3.1`).
    Apple9Plus,
}

/// Declarative Apple Silicon Metal kernel capability & dispatch table mirroring CUDA's `ArchSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalArchSpec {
    pub family: MetalGpuFamily,
    pub has_native_bfloat_mma: bool,
    pub gemm_bf16_kernel: &'static str,
    pub sdpa_bf16_kernel: &'static str,
}

impl MetalArchSpec {
    pub const APPLE7_8: Self = Self {
        family: MetalGpuFamily::Apple7_8,
        has_native_bfloat_mma: false,
        gemm_bf16_kernel: "gemm_simdgroup_bf16_a7",
        sdpa_bf16_kernel: "flash_attention_simdgroup_bf16_a7",
    };

    pub const APPLE9_PLUS: Self = Self {
        family: MetalGpuFamily::Apple9Plus,
        has_native_bfloat_mma: true,
        gemm_bf16_kernel: "gemm_simdgroup_bf16_a9",
        sdpa_bf16_kernel: "flash_attention_simdgroup_bf16_a9",
    };

    #[inline]
    pub const fn for_device(supports_apple9: bool, has_apple9_bf16_kernels: bool) -> Self {
        if supports_apple9 && has_apple9_bf16_kernels {
            Self::APPLE9_PLUS
        } else {
            Self::APPLE7_8
        }
    }
}

/// Pure-Rust MPS eligibility check for `matmul_nt` (`C[M, N] = A[M, K] * B[N, K]^T + bias?[N]`).
///
/// Apple's `MPSMatrixMultiplication` accelerates 4-byte-aligned F16/F32 GEMMs above the 64^3
/// dispatch threshold when bias dtype matches `dtype`, and rejects `Bf16` (routing BF16 to
/// `gemm_bf16`).
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn should_use_mps_matmul_nt(
    has_mps: bool,
    dtype: MetalDType,
    bias_dtype: Option<MetalDType>,
    m: usize,
    n: usize,
    k: usize,
    a_offset: usize,
    b_offset: usize,
    c_offset: usize,
) -> bool {
    let elem_bytes = dtype.elem_bytes();
    let mps_ok = has_mps && dtype.mps_data_type().is_some();
    let aligned_4 = (k * elem_bytes).is_multiple_of(4)
        && (n * elem_bytes).is_multiple_of(4)
        && a_offset.is_multiple_of(4)
        && b_offset.is_multiple_of(4)
        && c_offset.is_multiple_of(4);
    let large_enough = m.saturating_mul(n).saturating_mul(k) >= 64 * 64 * 64;
    let bias_matches = bias_dtype.is_none_or(|bdt| bdt == dtype);
    mps_ok && aligned_4 && large_enough && bias_matches
}

impl MetalDType {
    pub(crate) fn from_dtype(dtype: DType) -> Result<Self> {
        match dtype {
            DType::Bf16 => Ok(Self::Bf16),
            DType::Fp16 => Ok(Self::F16),
            DType::F32 => Ok(Self::F32),
            other => Err(Error::Unsupported(format!(
                "Metal backend does not support dtype {other} (supported: bf16, f16, f32)"
            ))),
        }
    }

    #[inline]
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    #[inline]
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::F16 => 1,
            Self::F32 => 2,
        }
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[inline]
    pub(crate) fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Apple `MPSDataType` bitmask constant for `MPSMatrixMultiplication` (`MPSCoreTypes.h`):
    /// - `MPSDataTypeFloat32 = 0x1000_0020`
    /// - `MPSDataTypeFloat16 = 0x1000_0010`
    /// - `Bf16` returns `None`: Apple's `MPSMatrixMultiplication` asserts on `MPSDataTypeBFloat16`
    ///   and must route exclusively to `gemm_bf16`.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[inline]
    pub(crate) fn mps_data_type(self) -> Option<u32> {
        match self {
            Self::F32 => Some(0x1000_0020),
            Self::F16 => Some(0x1000_0010),
            Self::Bf16 => None,
        }
    }
}

/// A buffer + byte offset binding into a unified-memory [`MetalBufferHandle`].
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct MetalBufSlice<'a> {
    pub(crate) buf: &'a Arc<MetalBufferHandle>,
    pub(crate) offset: usize,
}

impl<'a> MetalBufSlice<'a> {
    #[inline]
    pub(crate) fn new(buf: &'a Arc<MetalBufferHandle>, offset: usize) -> Self {
        Self { buf, offset }
    }
}

/// Metal 3D grid / threadgroup size (`MTLSize`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MTLSize {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) depth: usize,
}

impl MTLSize {
    #[inline]
    pub(crate) const fn d1(width: usize) -> Self {
        Self {
            width,
            height: 1,
            depth: 1,
        }
    }

    #[inline]
    pub(crate) const fn d2(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            depth: 1,
        }
    }

    #[inline]
    pub(crate) const fn d3(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }
}

// ---------------------------------------------------------------------------
// Uniform parameter structs (layout-identical to `strassen_kernels.metal`)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ElemParams {
    pub(crate) count: u32,
    pub(crate) mode: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GatedParams {
    pub(crate) rows: u32,
    pub(crate) inner: u32,
    pub(crate) gate_first: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GateResidualParams {
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) gate_rows: u32,
    pub(crate) rows_per_gate: u32,
    pub(crate) has_gate: u32,
    pub(crate) tanh_mode: u32,
    pub(crate) _p0: u32,
    pub(crate) _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BroadcastChanParams {
    pub(crate) batch: u32,
    pub(crate) channels: u32,
    pub(crate) hw: u32,
    pub(crate) is_nhwc: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CopyStridedParams {
    pub(crate) count: u32,
    pub(crate) ndim: u32,
    pub(crate) shape: [u32; 6],
    pub(crate) src_strides: [u32; 6],
    pub(crate) dst_strides: [u32; 6],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CastParams {
    pub(crate) count: u32,
    pub(crate) src_dtype: u32,
    pub(crate) dst_dtype: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Upsample2dParams {
    pub(crate) n: u32,
    pub(crate) c: u32,
    pub(crate) h_in: u32,
    pub(crate) w_in: u32,
    pub(crate) h_out: u32,
    pub(crate) w_out: u32,
    pub(crate) is_nhwc: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout4dParams {
    pub(crate) n: u32,
    pub(crate) c: u32,
    pub(crate) h: u32,
    pub(crate) w: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormParams {
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) has_weight: u32,
    pub(crate) zero_center: u32,
    pub(crate) has_bias: u32,
    pub(crate) has_shift: u32,
    pub(crate) has_scale: u32,
    pub(crate) mod_rows: u32,
    pub(crate) rows_per_mod: u32,
    pub(crate) weight_dtype: u32,
    pub(crate) eps: f32,
    pub(crate) bias_dtype: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupNormParams {
    pub(crate) batch: u32,
    pub(crate) channels: u32,
    pub(crate) groups: u32,
    pub(crate) hw: u32,
    pub(crate) has_weight: u32,
    pub(crate) has_bias: u32,
    pub(crate) apply_silu: u32,
    pub(crate) weight_dtype: u32,
    pub(crate) eps: f32,
    pub(crate) bias_dtype: u32,
    pub(crate) _p1: u32,
    pub(crate) _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RopeParams {
    pub(crate) batch: u32,
    pub(crate) rot_seq: u32,
    pub(crate) heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) rotary_dim: u32,
    pub(crate) seq_stride: u32,
    pub(crate) batch_stride: u32,
    pub(crate) per_head: u32,
    pub(crate) cos_seq_stride: u32,
    pub(crate) cos_head_stride: u32,
    pub(crate) _p0: u32,
    pub(crate) _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SdpaParams {
    pub(crate) batch: u32,
    pub(crate) seq_q: u32,
    pub(crate) seq_k: u32,
    pub(crate) heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) causal: u32,
    pub(crate) q_seq_stride: u32,
    pub(crate) q_batch_stride: u32,
    pub(crate) k_seq_stride: u32,
    pub(crate) k_batch_stride: u32,
    pub(crate) v_seq_stride: u32,
    pub(crate) v_batch_stride: u32,
    pub(crate) out_seq_stride: u32,
    pub(crate) out_batch_stride: u32,
    pub(crate) scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmParams {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) has_bias: u32,
    pub(crate) bias_dtype: u32,
    pub(crate) _p0: u32,
    pub(crate) _p1: u32,
    pub(crate) _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Im2ColParams {
    pub(crate) n: u32,
    pub(crate) c_in: u32,
    pub(crate) h_in: u32,
    pub(crate) w_in: u32,
    pub(crate) h_out: u32,
    pub(crate) w_out: u32,
    pub(crate) kh: u32,
    pub(crate) kw: u32,
    pub(crate) stride_h: u32,
    pub(crate) stride_w: u32,
    pub(crate) pad_h: u32,
    pub(crate) pad_w: u32,
    pub(crate) dil_h: u32,
    pub(crate) dil_w: u32,
    pub(crate) _p0: u32,
    pub(crate) _p1: u32,
}

/// Ordered search paths for the precompiled `strassen_kernels_apple.metallib`.
///
/// Checks, in priority order:
/// 1. Explicit override path (file or directory containing `strassen_kernels_apple.metallib`, e.g. `--metallib`)
/// 2. `<exe_dir>/strassen_kernels_apple.metallib`
/// 4. `<exe_dir>/../lib/cozy/strassen/strassen_kernels_apple.metallib`
/// 5. `<exe_dir>/../lib/strassen_kernels_apple.metallib`
/// 6. `<exe_dir>/lib/strassen_kernels_apple.metallib`
/// 7. `<home>/.cozy/bin/strassen_kernels_apple.metallib`
/// 8. `<home>/.cozy/sidecars/v<CARGO_PKG_VERSION>/strassen_kernels_apple.metallib`
/// 9. `<home>/.cozy/runtime/strassen/strassen_kernels_apple.metallib`
/// 10. `<CARGO_MANIFEST_DIR>/../strassen-kernels/csrc/metal/strassen_kernels_apple.metallib` (dev build fallback)
pub fn metallib_search_candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let push_path_or_dir = |out: &mut Vec<PathBuf>, p: &Path| {
        if p.as_os_str().is_empty() {
            return;
        }
        if p.is_dir() {
            out.push(p.join(DEFAULT_METALLIB_FILENAME));
        } else {
            out.push(p.to_path_buf());
        }
    };
    if let Some(p) = explicit {
        push_path_or_dir(&mut out, p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join(DEFAULT_METALLIB_FILENAME));
        out.push(
            dir.join("..")
                .join("lib")
                .join("cozy")
                .join("strassen")
                .join(DEFAULT_METALLIB_FILENAME),
        );
        out.push(dir.join("..").join("lib").join(DEFAULT_METALLIB_FILENAME));
        out.push(dir.join("lib").join(DEFAULT_METALLIB_FILENAME));
    }
    if let Some(home) = std::env::home_dir() {
        for cand in [
            home.join(".cozy")
                .join("sidecars")
                .join(format!("v{}", env!("CARGO_PKG_VERSION")))
                .join(DEFAULT_METALLIB_FILENAME),
            home.join(".cozy")
                .join("runtime")
                .join("strassen")
                .join(DEFAULT_METALLIB_FILENAME),
        ] {
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    out.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("strassen-kernels")
            .join("csrc")
            .join("metal")
            .join(DEFAULT_METALLIB_FILENAME),
    );
    out
}

/// Locate the first existing `strassen_kernels_apple.metallib` across [`metallib_search_candidates`].
pub fn discover_metallib_path(explicit: Option<&Path>) -> Option<PathBuf> {
    metallib_search_candidates(explicit)
        .into_iter()
        .find(|cand| cand.is_file())
}

/// Ordered search paths for the MSL source fallback (`kernels.metal`) in dev builds.
/// Never reads `STRASSEN_METAL_SOURCE_PATH` from the environment (`cl-1379`).
pub fn metal_source_search_candidates() -> Vec<PathBuf> {
    vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("strassen-kernels")
            .join("csrc")
            .join("metal")
            .join(DEFAULT_METAL_SOURCE_FILENAME),
    ]
}

#[cfg(target_os = "macos")]
mod objc_metal {
    use super::{MTLSize, MetalBufSlice, MetalDType};
    use crate::{Error, Result};
    use libloading::Library;
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::path::Path;
    use std::sync::OnceLock;

    const METAL_FRAMEWORK: &str = "/System/Library/Frameworks/Metal.framework/Metal";
    const MPS_FRAMEWORK: &str =
        "/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders";
    const FOUNDATION_FRAMEWORK: &str =
        "/System/Library/Frameworks/Foundation.framework/Foundation";
    const OBJC_DYLIB: &str = "/usr/lib/libobjc.A.dylib";
    const LIBSYSTEM_DYLIB: &str = "/usr/lib/libSystem.B.dylib";

    /// `MTLGPUFamilyApple9` (M3/M4+ hardware BF16).
    const MTL_GPU_FAMILY_APPLE9: i64 = 1009;
    /// `MTLCommandBufferStatusError = 5`; `MTLDataType{Int=29,Short=37,Bool=53}`.
    const MTL_CMD_BUF_STATUS_ERROR: usize = 5;
    const MTL_DATA_TYPE_INT: usize = 29;
    const MTL_DATA_TYPE_SHORT: usize = 37;
    const MTL_DATA_TYPE_BOOL: usize = 53;

    pub(crate) type Id = *mut c_void;
    pub(crate) type Sel = *const c_void;

    pub(crate) struct AutoreleasePool<'a> {
        rt: &'a MetalObjc,
        token: *mut c_void,
    }

    impl<'a> AutoreleasePool<'a> {
        pub(crate) fn new(rt: &'a MetalObjc) -> Self {
            // SAFETY: `objc_autoreleasePoolPush` creates a thread-local autorelease scope paired
            // strictly with `objc_autoreleasePoolPop` in `Drop`.
            let token = unsafe { (rt.pool_push)() };
            Self { rt, token }
        }
    }

    impl Drop for AutoreleasePool<'_> {
        fn drop(&mut self) {
            // SAFETY: `self.token` was returned by `objc_autoreleasePoolPush` on the current thread.
            unsafe { (self.rt.pool_pop)(self.token) };
        }
    }

    pub(crate) struct MetalObjc {
        _metal: Library,
        _mps: Option<Library>,
        _foundation: Library,
        _objc: Library,
        _libsystem: Option<Library>,
        pool_push: unsafe extern "C" fn() -> *mut c_void,
        pool_pop: unsafe extern "C" fn(*mut c_void),
        dispatch_data_create: Option<
            unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut c_void) -> Id,
        >,
        dispatch_release: Option<unsafe extern "C" fn(Id)>,
        msg_id: unsafe extern "C" fn(Id, Sel) -> Id,
        msg_void: unsafe extern "C" fn(Id, Sel),
        msg_usize: unsafe extern "C" fn(Id, Sel) -> usize,
        msg_cstr: unsafe extern "C" fn(Id, Sel) -> *const c_char,
        msg_bool_i64: unsafe extern "C" fn(Id, Sel, i64) -> i8,
        msg_id_cstr: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id,
        msg_id_id: unsafe extern "C" fn(Id, Sel, Id) -> Id,
        msg_id_id_err: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id,
        msg_id_id_id_err: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id,
        msg_void_id: unsafe extern "C" fn(Id, Sel, Id),
        msg_set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize),
        msg_set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize),
        msg_set_tg_mem: unsafe extern "C" fn(Id, Sel, usize, usize),
        msg_dispatch: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize),
        msg_mps_desc: unsafe extern "C" fn(Id, Sel, usize, usize, usize, u32) -> Id,
        msg_mps_matrix_init: unsafe extern "C" fn(Id, Sel, Id, usize, Id) -> Id,
        msg_mps_matmul_init: unsafe extern "C" fn(
            Id,
            Sel,
            Id,
            bool,
            bool,
            usize,
            usize,
            usize,
            f64,
            f64,
        ) -> Id,
        msg_mps_encode: unsafe extern "C" fn(Id, Sel, Id, Id, Id, Id),
        cls_ns_string: Id,
        cls_ns_url: Id,
        cls_mtl_func_consts: Id,
        cls_mps_matrix_desc: Id,
        cls_mps_matrix: Id,
        cls_mps_matmul: Id,
        sel_alloc: Sel,
        sel_new: Sel,
        sel_retain: Sel,
        sel_release: Sel,
        sel_supports_family: Sel,
        sel_new_command_queue: Sel,
        sel_command_buffer: Sel,
        sel_compute_command_encoder: Sel,
        sel_end_encoding: Sel,
        sel_commit: Sel,
        sel_wait_until_completed: Sel,
        sel_status: Sel,
        sel_error: Sel,
        sel_localized_description: Sel,
        sel_utf8_string: Sel,
        sel_string_with_utf8: Sel,
        sel_file_url_with_path: Sel,
        sel_new_library_with_url: Sel,
        sel_new_library_with_data: Sel,
        sel_new_library_with_source: Sel,
        sel_new_function_with_name: Sel,
        sel_new_function_with_name_consts: Sel,
        sel_set_constant_value: Sel,
        sel_new_compute_pipeline: Sel,
        sel_set_compute_pipeline: Sel,
        sel_set_buffer: Sel,
        sel_set_bytes: Sel,
        sel_set_threadgroup_memory_length: Sel,
        sel_dispatch_threads: Sel,
        sel_dispatch_threadgroups: Sel,
        sel_max_total_threads_per_tg: Sel,
        sel_max_threadgroup_memory_length: Sel,
        sel_mps_matrix_desc: Sel,
        sel_mps_matrix_init: Sel,
        sel_mps_matmul_init: Sel,
        sel_mps_encode: Sel,
    }

    // SAFETY: Loaded Apple system frameworks, Objective-C classes, selectors, and function
    // pointers are process-global immutable handles.
    unsafe impl Send for MetalObjc {}
    // SAFETY: Same immutable process-global Objective-C runtime symbols.
    unsafe impl Sync for MetalObjc {}

    static OBJC: OnceLock<std::result::Result<MetalObjc, String>> = OnceLock::new();

    impl MetalObjc {
        pub(crate) fn global() -> Result<&'static Self> {
            OBJC.get_or_init(Self::load)
                .as_ref()
                .map_err(|msg| Error::Unsupported(msg.clone()))
        }

        fn load() -> std::result::Result<Self, String> {
            // SAFETY: Loading documented macOS system frameworks at fixed system paths and
            // transmuting `objc_msgSend` to exact C ABI signatures matching Apple headers.
            unsafe {
                let metal = Library::new(METAL_FRAMEWORK)
                    .map_err(|e| format!("failed to load {METAL_FRAMEWORK}: {e}"))?;
                let mps = Library::new(MPS_FRAMEWORK).ok();
                let foundation = Library::new(FOUNDATION_FRAMEWORK)
                    .map_err(|e| format!("failed to load {FOUNDATION_FRAMEWORK}: {e}"))?;
                let objc = Library::new(OBJC_DYLIB)
                    .map_err(|e| format!("failed to load {OBJC_DYLIB}: {e}"))?;
                let libsystem = Library::new(LIBSYSTEM_DYLIB).ok();
                let dispatch_data_create = libsystem.as_ref().and_then(|sys| {
                    sys.get::<unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut c_void) -> Id>(
                        b"dispatch_data_create\0",
                    )
                    .ok()
                    .map(|s| *s)
                });
                let dispatch_release = libsystem.as_ref().and_then(|sys| {
                    sys.get::<unsafe extern "C" fn(Id)>(b"dispatch_release\0")
                        .ok()
                        .map(|s| *s)
                });

                let sel_register = *objc
                    .get::<unsafe extern "C" fn(*const c_char) -> Sel>(b"sel_registerName\0")
                    .map_err(|e| format!("missing sel_registerName: {e}"))?;
                let get_class = *objc
                    .get::<unsafe extern "C" fn(*const c_char) -> Id>(b"objc_getClass\0")
                    .map_err(|e| format!("missing objc_getClass: {e}"))?;
                let pool_push = *objc
                    .get::<unsafe extern "C" fn() -> *mut c_void>(b"objc_autoreleasePoolPush\0")
                    .map_err(|e| format!("missing objc_autoreleasePoolPush: {e}"))?;
                let pool_pop = *objc
                    .get::<unsafe extern "C" fn(*mut c_void)>(b"objc_autoreleasePoolPop\0")
                    .map_err(|e| format!("missing objc_autoreleasePoolPop: {e}"))?;
                let send = *objc
                    .get::<unsafe extern "C" fn()>(b"objc_msgSend\0")
                    .map_err(|e| format!("missing objc_msgSend: {e}"))?;

                let cls_ns_string = get_class(c"NSString".as_ptr());
                let cls_ns_url = get_class(c"NSURL".as_ptr());
                let cls_mtl_func_consts = get_class(c"MTLFunctionConstantValues".as_ptr());
                let cls_mps_matrix_desc = get_class(c"MPSMatrixDescriptor".as_ptr());
                let cls_mps_matrix = get_class(c"MPSMatrix".as_ptr());
                let cls_mps_matmul = get_class(c"MPSMatrixMultiplication".as_ptr());

                Ok(Self {
                    _metal: metal,
                    _mps: mps,
                    _foundation: foundation,
                    _objc: objc,
                    _libsystem: libsystem,
                    pool_push,
                    pool_pop,
                    dispatch_data_create,
                    dispatch_release,
                    msg_id: std::mem::transmute(send),
                    msg_void: std::mem::transmute(send),
                    msg_usize: std::mem::transmute(send),
                    msg_cstr: std::mem::transmute(send),
                    msg_bool_i64: std::mem::transmute(send),
                    msg_id_cstr: std::mem::transmute(send),
                    msg_id_id: std::mem::transmute(send),
                    msg_id_id_err: std::mem::transmute(send),
                    msg_id_id_id_err: std::mem::transmute(send),
                    msg_void_id: std::mem::transmute(send),
                    msg_set_buf: std::mem::transmute(send),
                    msg_set_bytes: std::mem::transmute(send),
                    msg_set_tg_mem: std::mem::transmute(send),
                    msg_dispatch: std::mem::transmute(send),
                    msg_mps_desc: std::mem::transmute(send),
                    msg_mps_matrix_init: std::mem::transmute(send),
                    msg_mps_matmul_init: std::mem::transmute(send),
                    msg_mps_encode: std::mem::transmute(send),
                    cls_ns_string,
                    cls_ns_url,
                    cls_mtl_func_consts,
                    cls_mps_matrix_desc,
                    cls_mps_matrix,
                    cls_mps_matmul,
                    sel_alloc: sel_register(c"alloc".as_ptr()),
                    sel_new: sel_register(c"new".as_ptr()),
                    sel_retain: sel_register(c"retain".as_ptr()),
                    sel_release: sel_register(c"release".as_ptr()),
                    sel_supports_family: sel_register(c"supportsFamily:".as_ptr()),
                    sel_new_command_queue: sel_register(c"newCommandQueue".as_ptr()),
                    sel_command_buffer: sel_register(c"commandBuffer".as_ptr()),
                    sel_compute_command_encoder: sel_register(c"computeCommandEncoder".as_ptr()),
                    sel_end_encoding: sel_register(c"endEncoding".as_ptr()),
                    sel_commit: sel_register(c"commit".as_ptr()),
                    sel_wait_until_completed: sel_register(c"waitUntilCompleted".as_ptr()),
                    sel_status: sel_register(c"status".as_ptr()),
                    sel_error: sel_register(c"error".as_ptr()),
                    sel_localized_description: sel_register(c"localizedDescription".as_ptr()),
                    sel_utf8_string: sel_register(c"UTF8String".as_ptr()),
                    sel_string_with_utf8: sel_register(c"stringWithUTF8String:".as_ptr()),
                    sel_file_url_with_path: sel_register(c"fileURLWithPath:".as_ptr()),
                    sel_new_library_with_url: sel_register(c"newLibraryWithURL:error:".as_ptr()),
                    sel_new_library_with_data: sel_register(c"newLibraryWithData:error:".as_ptr()),
                    sel_new_library_with_source: sel_register(
                        c"newLibraryWithSource:options:error:".as_ptr(),
                    ),
                    sel_new_function_with_name: sel_register(c"newFunctionWithName:".as_ptr()),
                    sel_new_function_with_name_consts: sel_register(c"newFunctionWithName:constantValues:error:".as_ptr()),
                    sel_set_constant_value: sel_register(c"setConstantValue:type:atIndex:".as_ptr()),
                    sel_new_compute_pipeline: sel_register(
                        c"newComputePipelineStateWithFunction:error:".as_ptr(),
                    ),
                    sel_set_compute_pipeline: sel_register(
                        c"setComputePipelineState:".as_ptr(),
                    ),
                    sel_set_buffer: sel_register(c"setBuffer:offset:atIndex:".as_ptr()),
                    sel_set_bytes: sel_register(c"setBytes:length:atIndex:".as_ptr()),
                    sel_set_threadgroup_memory_length: sel_register(
                        c"setThreadgroupMemoryLength:atIndex:".as_ptr(),
                    ),
                    sel_dispatch_threads: sel_register(
                        c"dispatchThreads:threadsPerThreadgroup:".as_ptr(),
                    ),
                    sel_dispatch_threadgroups: sel_register(
                        c"dispatchThreadgroups:threadsPerThreadgroup:".as_ptr(),
                    ),
                    sel_max_total_threads_per_tg: sel_register(
                        c"maxTotalThreadsPerThreadgroup".as_ptr(),
                    ),
                    sel_max_threadgroup_memory_length: sel_register(
                        c"maxThreadgroupMemoryLength".as_ptr(),
                    ),
                    sel_mps_matrix_desc: sel_register(
                        c"matrixDescriptorWithRows:columns:rowBytes:dataType:".as_ptr(),
                    ),
                    sel_mps_matrix_init: sel_register(
                        c"initWithBuffer:offset:descriptor:".as_ptr(),
                    ),
                    sel_mps_matmul_init: sel_register(
                        c"initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"
                            .as_ptr(),
                    ),
                    sel_mps_encode: sel_register(
                        c"encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:".as_ptr(),
                    ),
                })
            }
        }

        pub(crate) fn has_mps(&self) -> bool {
            !self.cls_mps_matrix_desc.is_null()
                && !self.cls_mps_matrix.is_null()
                && !self.cls_mps_matmul.is_null()
        }

        pub(crate) fn supports_apple9(&self, device: Id) -> bool {
            // SAFETY: `device` is a valid `id<MTLDevice>`; Objective-C `BOOL` is `signed char`.
            unsafe { (self.msg_bool_i64)(device, self.sel_supports_family, MTL_GPU_FAMILY_APPLE9) != 0 }
        }

        pub(crate) fn ns_string(&self, s: &str) -> Result<Id> {
            let cstr = CString::new(s)
                .map_err(|_| Error::Config("string contains interior NUL byte".into()))?;
            // SAFETY: `cls_ns_string` is `NSString`, `cstr` is valid NUL-terminated UTF-8.
            let obj = unsafe { (self.msg_id_cstr)(self.cls_ns_string, self.sel_string_with_utf8, cstr.as_ptr()) };
            if obj.is_null() {
                return Err(Error::Kernel("NSString stringWithUTF8String: returned null".into()));
            }
            Ok(obj)
        }

        pub(crate) fn format_ns_error(&self, err: Id) -> String {
            if err.is_null() {
                return "unknown Metal error".to_owned();
            }
            // SAFETY: `err` is a non-null `NSError*` returned by Metal.
            unsafe {
                let desc = (self.msg_id)(err, self.sel_localized_description);
                if desc.is_null() {
                    return "unknown Metal error".to_owned();
                }
                let ptr = (self.msg_cstr)(desc, self.sel_utf8_string);
                if ptr.is_null() {
                    "unknown Metal error".to_owned()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            }
        }

        pub(crate) fn retain(&self, obj: Id) -> Id {
            if !obj.is_null() {
                // SAFETY: `obj` is a valid Objective-C object.
                unsafe { (self.msg_id)(obj, self.sel_retain) }
            } else {
                obj
            }
        }

        pub(crate) fn release(&self, obj: Id) {
            if !obj.is_null() {
                // SAFETY: `obj` is a retained Objective-C object owned by the caller.
                unsafe { (self.msg_void)(obj, self.sel_release) };
            }
        }

        pub(crate) fn new_command_queue(&self, device: Id) -> Result<Id> {
            // SAFETY: `device` is a valid `id<MTLDevice>`.
            let q = unsafe { (self.msg_id)(device, self.sel_new_command_queue) };
            if q.is_null() {
                return Err(Error::Kernel("MTLDevice newCommandQueue returned null".into()));
            }
            Ok(q)
        }

        pub(crate) fn max_threadgroup_memory_length(&self, device: Id) -> usize {
            // SAFETY: `device` is a valid `id<MTLDevice>`.
            unsafe { (self.msg_usize)(device, self.sel_max_threadgroup_memory_length) }
        }

        pub(crate) fn load_library_from_data(&self, device: Id, bytes: &[u8]) -> Result<Id> {
            let (Some(create), Some(release)) = (self.dispatch_data_create, self.dispatch_release)
            else {
                return Err(Error::Unsupported(
                    "dispatch_data_create/dispatch_release unavailable for Metal newLibraryWithData"
                        .into(),
                ));
            };
            let _pool = AutoreleasePool::new(self);
            // SAFETY: `DISPATCH_DATA_DESTRUCTOR_DEFAULT` (`null`) instructs libdispatch to copy
            // `bytes[..bytes.len()]` into an immutable `dispatch_data_t` object.
            let data = unsafe {
                create(
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if data.is_null() {
                return Err(Error::Kernel(
                    "dispatch_data_create returned null for Metal .metallib buffer".into(),
                ));
            }
            let mut err: Id = std::ptr::null_mut();
            // SAFETY: `device` is a valid `id<MTLDevice>`, `data` is a valid `dispatch_data_t`,
            // and `&mut err` receives any `NSError*`.
            let lib = unsafe {
                (self.msg_id_id_err)(device, self.sel_new_library_with_data, data, &mut err)
            };
            // SAFETY: `data` was created by `dispatch_data_create` above and is released once.
            unsafe { release(data) };
            if lib.is_null() {
                return Err(Error::Kernel(format!(
                    "MTLDevice newLibraryWithData:error: failed: {}",
                    self.format_ns_error(err)
                )));
            }
            Ok(lib)
        }

        pub(crate) fn encode_custom_compute(
            &self,
            cmd_buf: Id,
            pso: Id,
            args: &[super::CustomMetalArg<'_>],
            grid: MTLSize,
            threadgroup: MTLSize,
            shared_mem_bytes: u32,
        ) -> Result<()> {
            if args.len() > super::MAX_METAL_COMPUTE_ARGS {
                return Err(Error::Config(format!(
                    "Metal custom kernel argument count {} exceeds maximum {} buffer slots (0..={})",
                    args.len(),
                    super::MAX_METAL_COMPUTE_ARGS,
                    super::MAX_METAL_COMPUTE_ARGS - 1,
                )));
            }
            if shared_mem_bytes > 0 && !shared_mem_bytes.is_multiple_of(16) {
                return Err(Error::Config(format!(
                    "Metal threadgroup shared_mem_bytes ({shared_mem_bytes}) must be a multiple of 16 bytes"
                )));
            }
            let _pool = AutoreleasePool::new(self);
            // SAFETY: `cmd_buf` is an uncommitted `id<MTLCommandBuffer>`, `pso` is a live
            // `id<MTLComputePipelineState>`, and every `CustomMetalArg::Buffer` holds a live
            // `MetalBufferHandle` owned by this `Engine`.
            unsafe {
                let enc = (self.msg_id)(cmd_buf, self.sel_compute_command_encoder);
                if enc.is_null() {
                    return Err(Error::Kernel(
                        "MTLCommandBuffer computeCommandEncoder returned null".into(),
                    ));
                }
                (self.msg_void_id)(enc, self.sel_set_compute_pipeline, pso);
                for (idx, arg) in args.iter().enumerate() {
                    match arg {
                        super::CustomMetalArg::Buffer { buf, offset } => {
                            let raw_buf = buf.raw_mtl_buffer();
                            if raw_buf.is_null() {
                                (self.msg_void)(enc, self.sel_end_encoding);
                                return Err(Error::Kernel(format!(
                                    "Metal custom compute buffer slot {idx} has null MTLBuffer handle"
                                )));
                            }
                            (self.msg_set_buf)(enc, self.sel_set_buffer, raw_buf, *offset, idx);
                        }
                        super::CustomMetalArg::Bytes(raw, len) => {
                            (self.msg_set_bytes)(
                                enc,
                                self.sel_set_bytes,
                                raw.as_ptr().cast(),
                                *len,
                                idx,
                            );
                        }
                    }
                }
                if shared_mem_bytes > 0 {
                    (self.msg_set_tg_mem)(
                        enc,
                        self.sel_set_threadgroup_memory_length,
                        shared_mem_bytes as usize,
                        0,
                    );
                }
                (self.msg_dispatch)(enc, self.sel_dispatch_threadgroups, grid, threadgroup);
                (self.msg_void)(enc, self.sel_end_encoding);
            }
            Ok(())
        }

        pub(crate) fn load_library_from_url(&self, device: Id, path: &Path) -> Result<Id> {
            let _pool = AutoreleasePool::new(self);
            let path_str = path.to_string_lossy();
            let ns_path = self.ns_string(&path_str)?;
            // SAFETY: `cls_ns_url` is `NSURL` and `ns_path` is a valid `NSString*`.
            let url = unsafe { (self.msg_id_id)(self.cls_ns_url, self.sel_file_url_with_path, ns_path) };
            if url.is_null() {
                return Err(Error::Kernel(format!(
                    "NSURL fileURLWithPath: failed for {}",
                    path.display()
                )));
            }
            let mut err: Id = std::ptr::null_mut();
            // SAFETY: `device` is `id<MTLDevice>`, `url` is `NSURL*`, `&mut err` receives `NSError*`.
            let lib = unsafe {
                (self.msg_id_id_err)(device, self.sel_new_library_with_url, url, &mut err)
            };
            if lib.is_null() {
                return Err(Error::Kernel(format!(
                    "newLibraryWithURL:error: failed for {}: {}",
                    path.display(),
                    self.format_ns_error(err)
                )));
            }
            Ok(lib)
        }

        pub(crate) fn compile_library_from_source(&self, device: Id, source: &str) -> Result<Id> {
            let _pool = AutoreleasePool::new(self);
            let ns_src = self.ns_string(source)?;
            let mut err: Id = std::ptr::null_mut();
            // SAFETY: `device` is `id<MTLDevice>`, `ns_src` is `NSString*`, `options` is nil (defaults).
            let lib = unsafe {
                (self.msg_id_id_id_err)(
                    device,
                    self.sel_new_library_with_source,
                    ns_src,
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if lib.is_null() {
                return Err(Error::Kernel(format!(
                    "Metal shader compilation failed: {}",
                    self.format_ns_error(err)
                )));
            }
            Ok(lib)
        }

        pub(crate) fn has_function(&self, library: Id, fn_name: &str) -> bool {
            let _pool = AutoreleasePool::new(self);
            let Ok(ns_name) = self.ns_string(fn_name) else { return false };
            // SAFETY: `library` is a valid `id<MTLLibrary>`; `newFunctionWithName:` returns +1 retained.
            let func = unsafe { (self.msg_id_id)(library, self.sel_new_function_with_name, ns_name) };
            if func.is_null() { false } else { self.release(func); true }
        }

        pub(crate) fn new_compute_pipeline(&self, device: Id, library: Id, fn_name: &str) -> Result<Id> {
            self.new_compute_pipeline_with_constants(device, library, fn_name, &[])
        }

        pub(crate) fn new_compute_pipeline_with_constants(
            &self, device: Id, library: Id, fn_name: &str, constants: &[super::MetalFnConst],
        ) -> Result<Id> {
            let _pool = AutoreleasePool::new(self);
            let ns_name = self.ns_string(fn_name)?;
            let func = if constants.is_empty() {
                // SAFETY: `library` is a valid `id<MTLLibrary>`; `newFunctionWithName:` returns +1 retained.
                unsafe { (self.msg_id_id)(library, self.sel_new_function_with_name, ns_name) }
            } else {
                if self.cls_mtl_func_consts.is_null() { return Err(Error::Unsupported("MTLFunctionConstantValues unavailable".into())); }
                // SAFETY: `[MTLFunctionConstantValues new]` returns +1 retained; released unconditionally below.
                let cv = unsafe { (self.msg_id)(self.cls_mtl_func_consts, self.sel_new) };
                if cv.is_null() { return Err(Error::Kernel("MTLFunctionConstantValues new returned null".into())); }
                for c in constants {
                    // SAFETY: `cv` is valid; `setConstantValue:type:atIndex:` shares `(Id, Sel, *const c_void, usize, usize)` ABI with `msg_set_bytes`.
                    unsafe {
                        match *c {
                            super::MetalFnConst::Bool(i, v) => { let b = u8::from(v); (self.msg_set_bytes)(cv, self.sel_set_constant_value, (&b as *const u8).cast(), MTL_DATA_TYPE_BOOL, i as usize); }
                            super::MetalFnConst::I16(i, v) => (self.msg_set_bytes)(cv, self.sel_set_constant_value, (&v as *const i16).cast(), MTL_DATA_TYPE_SHORT, i as usize),
                            super::MetalFnConst::I32(i, v) => (self.msg_set_bytes)(cv, self.sel_set_constant_value, (&v as *const i32).cast(), MTL_DATA_TYPE_INT, i as usize),
                        }
                    }
                }
                let mut err: Id = std::ptr::null_mut();
                // SAFETY: `library`, `ns_name`, and `cv` are valid; `&mut err` receives any `NSError*`.
                let f = unsafe { (self.msg_id_id_id_err)(library, self.sel_new_function_with_name_consts, ns_name, cv, &mut err) };
                self.release(cv);
                if f.is_null() { return Err(Error::Kernel(format!("Metal specialized function {fn_name:?} failed: {}", self.format_ns_error(err)))); }
                f
            };
            if func.is_null() {
                return Err(Error::Kernel(format!(
                    "Metal kernel function {fn_name:?} not found in MTLLibrary"
                )));
            }
            let mut err: Id = std::ptr::null_mut();
            // SAFETY: `device` is `id<MTLDevice>` and `func` is a valid `id<MTLFunction>`.
            let pso = unsafe {
                (self.msg_id_id_err)(device, self.sel_new_compute_pipeline, func, &mut err)
            };
            self.release(func);
            if pso.is_null() {
                return Err(Error::Kernel(format!(
                    "failed to build MTLComputePipelineState for {fn_name:?}: {}",
                    self.format_ns_error(err)
                )));
            }
            Ok(pso)
        }

        pub(crate) fn command_buffer_retained(&self, queue: Id) -> Result<Id> {
            let _pool = AutoreleasePool::new(self);
            // SAFETY: `queue` is a valid `id<MTLCommandQueue>`.
            let cb = unsafe { (self.msg_id)(queue, self.sel_command_buffer) };
            if cb.is_null() {
                return Err(Error::Kernel("MTLCommandQueue commandBuffer returned null".into()));
            }
            Ok(self.retain(cb))
        }

        pub(crate) fn commit_and_wait(&self, cmd_buf: Id) -> Result<()> {
            let _pool = AutoreleasePool::new(self);
            // SAFETY: `cmd_buf` is a valid retained `id<MTLCommandBuffer>`.
            unsafe {
                (self.msg_void)(cmd_buf, self.sel_commit);
                (self.msg_void)(cmd_buf, self.sel_wait_until_completed);
                let status = (self.msg_usize)(cmd_buf, self.sel_status);
                if status == MTL_CMD_BUF_STATUS_ERROR {
                    let err = (self.msg_id)(cmd_buf, self.sel_error);
                    let msg = self.format_ns_error(err);
                    return Err(Error::Kernel(format!("Metal command buffer failed: {msg}")));
                }
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn encode_compute<P: Copy>(
            &self, cmd_buf: Id, pso: Id, buffers: &[MetalBufSlice<'_>], params: &P,
            params_first: bool, grid: MTLSize, threadgroup: MTLSize, use_threadgroups: bool, tg_mem: usize,
        ) -> Result<()> {
            let _pool = AutoreleasePool::new(self);
            // SAFETY: `cmd_buf` is an uncommitted `id<MTLCommandBuffer>`, `pso` is a valid
            // `id<MTLComputePipelineState>`, and every `MetalBufSlice` holds a live `MTLBuffer`.
            unsafe {
                let enc = (self.msg_id)(cmd_buf, self.sel_compute_command_encoder);
                if enc.is_null() {
                    return Err(Error::Kernel(
                        "MTLCommandBuffer computeCommandEncoder returned null".into(),
                    ));
                }
                (self.msg_void_id)(enc, self.sel_set_compute_pipeline, pso);
                let (buf_base, param_slot) = if params_first { (1, 0) } else { (0, buffers.len()) };
                for (idx, b) in buffers.iter().enumerate() {
                    let raw_buf = b.buf.raw_mtl_buffer();
                    if raw_buf.is_null() {
                        (self.msg_void)(enc, self.sel_end_encoding);
                        return Err(Error::Kernel(format!(
                            "Metal compute buffer slot {} has null MTLBuffer handle",
                            buf_base + idx
                        )));
                    }
                    (self.msg_set_buf)(enc, self.sel_set_buffer, raw_buf, b.offset, buf_base + idx);
                }
                let param_ptr = (params as *const P).cast::<c_void>();
                (self.msg_set_bytes)(enc, self.sel_set_bytes, param_ptr, std::mem::size_of::<P>(), param_slot);
                if tg_mem > 0 { (self.msg_set_tg_mem)(enc, self.sel_set_threadgroup_memory_length, tg_mem, 0); }
                if use_threadgroups {
                    (self.msg_dispatch)(enc, self.sel_dispatch_threadgroups, grid, threadgroup);
                } else {
                    (self.msg_dispatch)(enc, self.sel_dispatch_threads, grid, threadgroup);
                }
                (self.msg_void)(enc, self.sel_end_encoding);
            }
            Ok(())
        }

        pub(crate) fn max_threads_per_threadgroup(&self, pso: Id) -> usize {
            // SAFETY: `pso` is a valid `id<MTLComputePipelineState>`.
            unsafe { (self.msg_usize)(pso, self.sel_max_total_threads_per_tg) }
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn encode_mps_matmul_nt(
            &self,
            device: Id,
            cmd_buf: Id,
            a: MetalBufSlice<'_>,
            b: MetalBufSlice<'_>,
            c: MetalBufSlice<'_>,
            m: usize,
            n: usize,
            k: usize,
            dtype: MetalDType,
        ) -> Result<()> {
            if !self.has_mps() {
                return Err(Error::Unsupported(
                    "MetalPerformanceShaders classes unavailable on this host".into(),
                ));
            }
            let Some(mps_dt) = dtype.mps_data_type() else {
                return Err(Error::Unsupported(format!(
                    "MPSMatrixMultiplication does not support {dtype:?}"
                )));
            };
            let raw_a = a.buf.raw_mtl_buffer();
            let raw_b = b.buf.raw_mtl_buffer();
            let raw_c = c.buf.raw_mtl_buffer();
            if raw_a.is_null() || raw_b.is_null() || raw_c.is_null() {
                return Err(Error::Kernel(
                    "MPSMatrixMultiplication received null MTLBuffer handle".into(),
                ));
            }
            let _pool = AutoreleasePool::new(self);
            let elem_bytes = dtype.elem_bytes();
            // SAFETY: All MPS classes, descriptors, buffers, and dimensions are validated above;
            // retained alloc+init objects are explicitly released before returning.
            unsafe {
                let desc_a = (self.msg_mps_desc)(
                    self.cls_mps_matrix_desc,
                    self.sel_mps_matrix_desc,
                    m,
                    k,
                    k * elem_bytes,
                    mps_dt,
                );
                let desc_b = (self.msg_mps_desc)(
                    self.cls_mps_matrix_desc,
                    self.sel_mps_matrix_desc,
                    n,
                    k,
                    k * elem_bytes,
                    mps_dt,
                );
                let desc_c = (self.msg_mps_desc)(
                    self.cls_mps_matrix_desc,
                    self.sel_mps_matrix_desc,
                    m,
                    n,
                    n * elem_bytes,
                    mps_dt,
                );
                if desc_a.is_null() || desc_b.is_null() || desc_c.is_null() {
                    return Err(Error::Kernel(
                        "MPSMatrixDescriptor creation returned null".into(),
                    ));
                }

                let mat_a = (self.msg_mps_matrix_init)(
                    (self.msg_id)(self.cls_mps_matrix, self.sel_alloc),
                    self.sel_mps_matrix_init,
                    raw_a,
                    a.offset,
                    desc_a,
                );
                let mat_b = (self.msg_mps_matrix_init)(
                    (self.msg_id)(self.cls_mps_matrix, self.sel_alloc),
                    self.sel_mps_matrix_init,
                    raw_b,
                    b.offset,
                    desc_b,
                );
                let mat_c = (self.msg_mps_matrix_init)(
                    (self.msg_id)(self.cls_mps_matrix, self.sel_alloc),
                    self.sel_mps_matrix_init,
                    raw_c,
                    c.offset,
                    desc_c,
                );

                let op = (self.msg_mps_matmul_init)(
                    (self.msg_id)(self.cls_mps_matmul, self.sel_alloc),
                    self.sel_mps_matmul_init,
                    device,
                    false, // transposeLeft = false (A is [M, K])
                    true,  // transposeRight = true (B is [N, K])
                    m,
                    n,
                    k,
                    1.0f64,
                    0.0f64,
                );

                let ok = !mat_a.is_null() && !mat_b.is_null() && !mat_c.is_null() && !op.is_null();
                if ok {
                    (self.msg_mps_encode)(op, self.sel_mps_encode, cmd_buf, mat_a, mat_b, mat_c);
                }

                self.release(op);
                self.release(mat_c);
                self.release(mat_b);
                self.release(mat_a);

                if !ok {
                    return Err(Error::Kernel(
                        "MPSMatrixMultiplication object creation returned null".into(),
                    ));
                }
            }
            Ok(())
        }
    }

    pub(crate) struct RawHandle(pub(crate) Id);

    // SAFETY: Metal queue, library, pipeline state, and command buffer handles are thread-safe
    // when access to mutable command buffers is serialized by a `Mutex`.
    unsafe impl Send for RawHandle {}
    // SAFETY: Pipeline states and libraries are immutable after creation; command buffers are
    // guarded by `Mutex`.
    unsafe impl Sync for RawHandle {}

    /// RAII guard for a retained Objective-C handle during initialization (releases on drop
    /// unless explicitly transferred via `into_raw`).
    pub(crate) struct OwnedObjc {
        rt: &'static MetalObjc,
        id: Id,
    }

    impl OwnedObjc {
        pub(crate) fn new(rt: &'static MetalObjc, id: Id) -> Self {
            Self { rt, id }
        }

        pub(crate) fn as_raw(&self) -> Id {
            self.id
        }

        pub(crate) fn into_raw(mut self) -> RawHandle {
            let id = self.id;
            self.id = std::ptr::null_mut();
            RawHandle(id)
        }
    }

    impl Drop for OwnedObjc {
        fn drop(&mut self) {
            if !self.id.is_null() {
                self.rt.release(self.id);
                self.id = std::ptr::null_mut();
            }
        }
    }

    pub(crate) struct PendingCmdBuf {
        pub(crate) handle: Option<RawHandle>,
        pub(crate) encoded_ops: usize,
    }
}

#[cfg(target_os = "macos")]
const MAX_BATCHED_OPS: usize = 512;

/// Safe Apple Silicon Metal execution context holding the unified-memory [`MetalBufferPool`],
/// `MTLCommandQueue`, `MTLLibrary`, pipeline-state cache, and batched `MTLCommandBuffer`.
pub struct MetalContext {
    pool: MetalBufferPool,
    supports_apple9: bool,
    has_apple9_bf16_kernels: bool,
    has_ggml_kernels: bool,
    dummy_buf: Arc<MetalBufferHandle>,
    #[cfg(target_os = "macos")]
    rt: &'static objc_metal::MetalObjc,
    #[cfg(target_os = "macos")]
    device: *mut c_void,
    #[cfg(target_os = "macos")]
    queue: objc_metal::RawHandle,
    #[cfg(target_os = "macos")]
    library: objc_metal::RawHandle,
    #[cfg(target_os = "macos")]
    pipelines: Mutex<HashMap<String, objc_metal::RawHandle>>,
    #[cfg(target_os = "macos")]
    commit_lock: Mutex<()>,
    #[cfg(target_os = "macos")]
    pending: Mutex<objc_metal::PendingCmdBuf>,
}

// SAFETY: All Metal object pointers inside `MetalContext` are thread-safe or guarded by `Mutex`.
#[cfg(target_os = "macos")]
unsafe impl Send for MetalContext {}
// SAFETY: Pipeline cache, commit serialization, and pending command buffer are protected by
// `Mutex`; `MTLDevice` and `MTLCommandQueue` are thread-safe per Apple Metal specification.
#[cfg(target_os = "macos")]
unsafe impl Sync for MetalContext {}

impl std::fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalContext")
            .field("device", &self.pool.device_name())
            .field("supports_apple9", &self.supports_apple9)
            .field("has_apple9_bf16_kernels", &self.has_apple9_bf16_kernels)
            .field("has_ggml_kernels", &self.has_ggml_kernels)
            .field("used_bytes", &self.pool.used_bytes())
            .field("budget_bytes", &self.pool.budget_bytes())
            .finish()
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalContext {
    fn drop(&mut self) {
        let _ = self.sync();
        if let Ok(mut cache) = self.pipelines.lock() {
            for (_, pso) in cache.drain() {
                self.rt.release(pso.0);
            }
        }
        self.rt.release(self.library.0);
        self.rt.release(self.queue.0);
    }
}

impl MetalContext {
    /// Initialize a live Apple Silicon Metal context (`MTLDevice`, `MTLCommandQueue`,
    /// `MTLLibrary`, unified-memory [`MetalBufferPool`]).
    ///
    /// Loads precompiled `strassen_kernels_apple.metallib` if found, falling back cleanly to
    /// runtime MSL compilation of `strassen_kernels.metal` for local development.
    pub fn new(budget_override: Option<usize>, metallib_path: Option<&Path>) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            let pool = MetalBufferPool::system_default(budget_override).map_err(map_metal_err)?;
            let rt = objc_metal::MetalObjc::global()?;
            let device = pool.raw_mtl_device();
            if device.is_null() {
                return Err(Error::Unsupported(
                    "MetalBufferPool returned null MTLDevice".into(),
                ));
            }
            let supports_apple9 = rt.supports_apple9(device);
            let queue_guard = objc_metal::OwnedObjc::new(rt, rt.new_command_queue(device)?);

            // Load precompiled `.metallib` first; fall back to runtime source compile in dev.
            let mut library_guard: Option<objc_metal::OwnedObjc> = None;
            let mut last_err = None;
            for cand in metallib_search_candidates(metallib_path) {
                if cand.is_file() {
                    match rt.load_library_from_url(device, &cand) {
                        Ok(lib) => {
                            library_guard = Some(objc_metal::OwnedObjc::new(rt, lib));
                            break;
                        }
                        Err(e) => last_err = Some(e),
                    }
                }
            }
            if library_guard.is_none() {
                for src_path in metal_source_search_candidates() {
                    if src_path.is_file() {
                        let source = std::fs::read_to_string(&src_path)?;
                        let compile_res = if supports_apple9 {
                            let a9_src = format!("#define STRASSEN_METAL_NATIVE_BF16 1\n{source}");
                            rt.compile_library_from_source(device, &a9_src)
                                .or_else(|_| rt.compile_library_from_source(device, &source))
                        } else {
                            rt.compile_library_from_source(device, &source)
                        };
                        match compile_res {
                            Ok(lib) => {
                                library_guard = Some(objc_metal::OwnedObjc::new(rt, lib));
                                break;
                            }
                            Err(e) => last_err = Some(e),
                        }
                    }
                }
            }
            let library_guard = library_guard.ok_or_else(|| {
                last_err.unwrap_or_else(|| {
                    Error::Kernel(format!(
                        "could not find {DEFAULT_METALLIB_FILENAME} or {DEFAULT_METAL_SOURCE_FILENAME}; \
                         build with crates/strassen-kernels/scripts/build_metallib.sh or pass --metallib"
                    ))
                })
            })?;
            let has_apple9_bf16_kernels = if supports_apple9 {
                let probe_gemm =
                    rt.new_compute_pipeline(device, library_guard.as_raw(), "gemm_simdgroup_bf16_a9");
                let probe_sdpa = rt.new_compute_pipeline(
                    device,
                    library_guard.as_raw(),
                    "flash_attention_simdgroup_bf16_a9",
                );
                match (probe_gemm, probe_sdpa) {
                    (Ok(p1), Ok(p2)) => {
                        rt.release(p1);
                        rt.release(p2);
                        true
                    }
                    (Ok(p1), Err(_)) => {
                        rt.release(p1);
                        false
                    }
                    (Err(_), Ok(p2)) => {
                        rt.release(p2);
                        false
                    }
                    (Err(_), Err(_)) => false,
                }
            } else {
                false
            };

            let has_ggml_kernels = rt.has_function(library_guard.as_raw(), "kernel_mul_mv_q4_K_f32")
                && rt.has_function(library_guard.as_raw(), "strassen_ggml_rms_norm_q8_1");
            let dummy_buf = pool.alloc(256).map_err(map_metal_err)?;

            Ok(Self {
                pool,
                supports_apple9,
                has_apple9_bf16_kernels,
                has_ggml_kernels,
                dummy_buf,
                rt,
                device,
                queue: queue_guard.into_raw(),
                library: library_guard.into_raw(),
                pipelines: Mutex::new(HashMap::new()),
                commit_lock: Mutex::new(()),
                pending: Mutex::new(objc_metal::PendingCmdBuf {
                    handle: None,
                    encoded_ops: 0,
                }),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (budget_override, metallib_path);
            Err(Error::Unsupported(
                "Metal GPU execution is only available on macOS (Apple Silicon)".into(),
            ))
        }
    }

    /// Underlying unified-memory [`MetalBufferPool`].
    #[inline]
    pub fn pool(&self) -> &MetalBufferPool {
        &self.pool
    }

    /// Metal GPU name (`MTLDevice.name`).
    #[inline]
    pub fn device_name(&self) -> &str {
        self.pool.device_name()
    }

    /// Whether the active Apple Silicon GPU supports `MTLGPUFamilyApple9` (M3/M4+).
    #[inline]
    pub fn supports_apple9(&self) -> bool {
        self.supports_apple9
    }

    /// Declarative Metal hardware capability & kernel selection spec for this device.
    #[inline]
    pub fn arch_spec(&self) -> MetalArchSpec {
        MetalArchSpec::for_device(self.supports_apple9, self.has_apple9_bf16_kernels)
    }

    /// Whether the loaded `MTLLibrary` exports the universal GGML Metal LLM kernel bundle.
    #[inline]
    pub fn has_ggml_kernels(&self) -> bool { self.has_ggml_kernels }

    #[inline]
    pub(crate) fn max_threadgroup_memory_length(&self) -> usize {
        #[cfg(target_os = "macos")] { self.rt.max_threadgroup_memory_length(self.device) }
        #[cfg(not(target_os = "macos"))] { 32 * 1024 }
    }

    /// Small zeroed placeholder buffer for optional shader bindings (`weight`/`bias`/`gate` = None).
    #[inline]
    pub(crate) fn dummy_slice(&self) -> MetalBufSlice<'_> {
        MetalBufSlice::new(&self.dummy_buf, 0)
    }

    /// Commit any pending batched commands and block until the GPU finishes executing them.
    ///
    /// Serialized under `commit_lock` so concurrent callers cannot observe an earlier command
    /// buffer still in flight and command buffers are never committed out of order.
    pub fn sync(&self) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            let _commit_guard = self.commit_lock.lock().unwrap_or_else(|e| e.into_inner());
            let cb = {
                let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                guard.encoded_ops = 0;
                guard.handle.take()
            };
            if let Some(raw) = cb {
                let res = self.rt.commit_and_wait(raw.0);
                self.rt.release(raw.0);
                res?;
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
    }

    #[cfg(target_os = "macos")]
    fn pipeline_for_with_constants(&self, kernel_name: &str, constants: &[MetalFnConst]) -> Result<*mut c_void> {
        use std::fmt::Write;
        let mut key = kernel_name.to_owned();
        for c in constants {
            match *c {
                MetalFnConst::Bool(i, v) => { let _ = write!(key, "|{i}:b={}", u8::from(v)); }
                MetalFnConst::I16(i, v) => { let _ = write!(key, "|{i}:s={v}"); }
                MetalFnConst::I32(i, v) => { let _ = write!(key, "|{i}:i={v}"); }
            }
        }
        if let Some(pso) = self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).get(&key) { return Ok(pso.0); }
        let pso = self.rt.new_compute_pipeline_with_constants(self.device, self.library.0, kernel_name, constants)?;
        let mut cache = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.get(&key) { self.rt.release(pso); return Ok(existing.0); }
        cache.insert(key, objc_metal::RawHandle(pso));
        Ok(pso)
    }

    #[cfg(target_os = "macos")]
    fn pipeline_for(&self, kernel_name: &str) -> Result<*mut c_void> { self.pipeline_for_with_constants(kernel_name, &[]) }

    pub(crate) fn pipeline_max_threads(&self, kernel_name: &str, constants: &[MetalFnConst]) -> Result<usize> {
        #[cfg(target_os = "macos")] { Ok(self.rt.max_threads_per_threadgroup(self.pipeline_for_with_constants(kernel_name, constants)?)) }
        #[cfg(not(target_os = "macos"))] { let _ = (kernel_name, constants); Err(Error::Unsupported("Metal compute dispatch requires macOS (Apple Silicon)".into())) }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn dispatch_custom_pso(
        &self,
        pso: *mut c_void,
        kernel_name: &str,
        args: &[CustomMetalArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
    ) -> Result<()> {
        if args.len() > MAX_METAL_COMPUTE_ARGS {
            return Err(Error::Config(format!(
                "Metal custom kernel {kernel_name:?} argument count {} exceeds maximum {MAX_METAL_COMPUTE_ARGS} slots",
                args.len()
            )));
        }
        if shared_mem_bytes > 0 {
            if !shared_mem_bytes.is_multiple_of(16) {
                return Err(Error::Config(format!(
                    "Metal custom kernel {kernel_name:?} shared_mem_bytes ({shared_mem_bytes}) must be 16-byte aligned"
                )));
            }
            let max_tg_mem = self.rt.max_threadgroup_memory_length(self.device);
            if max_tg_mem > 0 && (shared_mem_bytes as usize) > max_tg_mem {
                return Err(Error::Config(format!(
                    "Metal custom kernel {kernel_name:?} shared_mem_bytes ({shared_mem_bytes}) exceeds device maxThreadgroupMemoryLength ({max_tg_mem})"
                )));
            }
        }
        let grid_size = MTLSize::d3(grid[0] as usize, grid[1] as usize, grid[2] as usize);
        let tg_size = MTLSize::d3(block[0] as usize, block[1] as usize, block[2] as usize);
        let tg_threads = tg_size
            .width
            .saturating_mul(tg_size.height)
            .saturating_mul(tg_size.depth);
        let max_tg = self.rt.max_threads_per_threadgroup(pso);
        if tg_threads == 0 || tg_threads > max_tg {
            return Err(Error::Kernel(format!(
                "Metal custom kernel {kernel_name:?} threadgroup size {tg_threads} exceeds \
                 pipeline maxTotalThreadsPerThreadgroup ({max_tg})"
            )));
        }
        let should_flush = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if guard.handle.is_none() {
                let cb = self.rt.command_buffer_retained(self.queue.0)?;
                guard.handle = Some(objc_metal::RawHandle(cb));
                guard.encoded_ops = 0;
            }
            let cb_id = guard.handle.as_ref().expect("just created").0;
            self.rt.encode_custom_compute(
                cb_id,
                pso,
                args,
                grid_size,
                tg_size,
                shared_mem_bytes,
            )?;
            guard.encoded_ops += 1;
            guard.encoded_ops >= MAX_BATCHED_OPS
        };
        if should_flush {
            self.sync()?;
        }
        Ok(())
    }

    /// Safe compute encoder supporting `MTLFunctionConstantValues`, `setBytes` (slot 0 or trailing),
    /// and optional 16-byte-aligned threadgroup shared memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_compute_with_constants<P: Copy>(
        &self, kernel_name: &str, constants: &[MetalFnConst], buffers: &[MetalBufSlice<'_>], params: &P,
        params_first: bool, grid: MTLSize, threadgroup: MTLSize, use_threadgroups: bool, tg_mem_bytes: usize,
    ) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            if buffers.len() + 1 > MAX_METAL_COMPUTE_ARGS { return Err(Error::Config(format!("Metal kernel {kernel_name:?} arg count {} > {MAX_METAL_COMPUTE_ARGS}", buffers.len() + 1))); }
            let tg_mem = if tg_mem_bytes > 0 { tg_mem_bytes.div_ceil(16) * 16 } else { 0 };
            let max_tg_mem = self.rt.max_threadgroup_memory_length(self.device);
            if tg_mem > 0 && max_tg_mem > 0 && tg_mem > max_tg_mem { return Err(Error::Config(format!("Metal kernel {kernel_name:?} tg_mem {tg_mem} B > {max_tg_mem} B"))); }
            let pso = self.pipeline_for_with_constants(kernel_name, constants)?;
            let tg_threads = threadgroup.width.saturating_mul(threadgroup.height).saturating_mul(threadgroup.depth);
            let max_tg = self.rt.max_threads_per_threadgroup(pso);
            if tg_threads == 0 || tg_threads > max_tg { return Err(Error::Kernel(format!("Metal kernel {kernel_name:?} threadgroup {tg_threads} > max {max_tg}"))); }
            let should_flush = {
                let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                if guard.handle.is_none() { guard.handle = Some(objc_metal::RawHandle(self.rt.command_buffer_retained(self.queue.0)?)); guard.encoded_ops = 0; }
                let cb_id = guard.handle.as_ref().expect("just created").0;
                self.rt.encode_compute(cb_id, pso, buffers, params, params_first, grid, threadgroup, use_threadgroups, tg_mem)?;
                guard.encoded_ops += 1;
                guard.encoded_ops >= MAX_BATCHED_OPS
            };
            if should_flush { self.sync()?; }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        { let _ = (kernel_name, constants, buffers, params, params_first, grid, threadgroup, use_threadgroups, tg_mem_bytes); Err(Error::Unsupported("Metal compute dispatch requires macOS (Apple Silicon)".into())) }
    }

    fn dispatch_kernel<P: Copy>(
        &self, kernel_name: &str, buffers: &[MetalBufSlice<'_>], params: &P, grid: MTLSize, threadgroup: MTLSize, use_threadgroups: bool,
    ) -> Result<()> {
        self.encode_compute_with_constants(kernel_name, &[], buffers, params, false, grid, threadgroup, use_threadgroups, 0)
    }

    pub(crate) fn dispatch_1d<P: Copy>(
        &self,
        kernel_name: &str,
        buffers: &[MetalBufSlice<'_>],
        params: &P,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        let tg_w = {
            let pso = self.pipeline_for(kernel_name)?;
            self.rt.max_threads_per_threadgroup(pso).clamp(1, 256).min(count)
        };
        #[cfg(not(target_os = "macos"))]
        let tg_w = count.min(256);
        self.dispatch_kernel(
            kernel_name,
            buffers,
            params,
            MTLSize::d1(count),
            MTLSize::d1(tg_w),
            false,
        )
    }

    // -----------------------------------------------------------------------
    // Typed Strassen kernel dispatch entrypoints
    // -----------------------------------------------------------------------

    pub(crate) fn silu(
        &self,
        x: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "silu.count")?,
            mode: 0,
            alpha: 0.0,
            beta: 0.0,
        };
        self.dispatch_1d(&format!("silu_{}", dtype.suffix()), &[x, out], &p, count)
    }

    pub(crate) fn gelu(
        &self,
        x: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        count: usize,
        tanh_approx: bool,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "gelu.count")?,
            mode: u32::from(tanh_approx),
            alpha: 0.0,
            beta: 0.0,
        };
        self.dispatch_1d(&format!("gelu_{}", dtype.suffix()), &[x, out], &p, count)
    }

    pub(crate) fn swiglu(
        &self,
        x: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        rows: usize,
        inner: usize,
        gate_first: bool,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = rows
            .checked_mul(inner)
            .ok_or_else(|| Error::Config("swiglu element count overflow".into()))?;
        let p = GatedParams {
            rows: to_u32(rows, "swiglu.rows")?,
            inner: to_u32(inner, "swiglu.inner")?,
            gate_first: u32::from(gate_first),
            _pad: 0,
        };
        self.dispatch_1d(&format!("swiglu_{}", dtype.suffix()), &[x, out], &p, total)
    }

    pub(crate) fn swiglu_split(
        &self,
        gate: MetalBufSlice<'_>,
        up: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "swiglu_split.count")?,
            mode: 0,
            alpha: 0.0,
            beta: 0.0,
        };
        self.dispatch_1d(
            &format!("swiglu_split_{}", dtype.suffix()),
            &[gate, up, out],
            &p,
            count,
        )
    }

    pub(crate) fn geglu(
        &self,
        x: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        rows: usize,
        inner: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = rows
            .checked_mul(inner)
            .ok_or_else(|| Error::Config("geglu element count overflow".into()))?;
        let p = GatedParams {
            rows: to_u32(rows, "geglu.rows")?,
            inner: to_u32(inner, "geglu.inner")?,
            gate_first: 0,
            _pad: 0,
        };
        self.dispatch_1d(&format!("geglu_{}", dtype.suffix()), &[x, out], &p, total)
    }

    pub(crate) fn sigmoid_mul(
        &self,
        x: MetalBufSlice<'_>,
        gate: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "sigmoid_mul.count")?,
            mode: 0,
            alpha: 0.0,
            beta: 0.0,
        };
        self.dispatch_1d(
            &format!("sigmoid_gate_{}", dtype.suffix()),
            &[x, gate, out],
            &p,
            count,
        )
    }

    pub(crate) fn add_in_place(
        &self,
        x: MetalBufSlice<'_>,
        y: MetalBufSlice<'_>,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "add_in_place.count")?,
            mode: 0,
            alpha: 0.0,
            beta: 0.0,
        };
        self.dispatch_1d(
            &format!("add_{}", dtype.suffix()),
            &[x, y],
            &p,
            count,
        )
    }

    pub(crate) fn scale_in_place(
        &self,
        x: MetalBufSlice<'_>,
        scale: f32,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "scale_in_place.count")?,
            mode: 0,
            alpha: scale,
            beta: 0.0,
        };
        self.dispatch_1d(
            &format!("scale_{}", dtype.suffix()),
            &[x],
            &p,
            count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gate_residual_in_place(
        &self,
        x: MetalBufSlice<'_>,
        y: MetalBufSlice<'_>,
        gate: Option<MetalBufSlice<'_>>,
        rows: usize,
        cols: usize,
        gate_rows: usize,
        rows_per_gate: usize,
        tanh_mode: bool,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Config("gate_residual element count overflow".into()))?;
        let p = GateResidualParams {
            rows: to_u32(rows, "gate_residual.rows")?,
            cols: to_u32(cols, "gate_residual.cols")?,
            gate_rows: to_u32(gate_rows, "gate_residual.gate_rows")?,
            rows_per_gate: to_u32(rows_per_gate.max(1), "gate_residual.rows_per_gate")?,
            has_gate: u32::from(gate.is_some()),
            tanh_mode: u32::from(tanh_mode),
            _p0: 0,
            _p1: 0,
        };
        let g = gate.unwrap_or_else(|| self.dummy_slice());
        self.dispatch_1d(
            &format!("gated_residual_{}", dtype.suffix()),
            &[x, y, g],
            &p,
            total,
        )
    }

    pub(crate) fn broadcast_channel_add_in_place(
        &self,
        x: MetalBufSlice<'_>,
        bias: MetalBufSlice<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        is_nhwc: bool,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = batch
            .checked_mul(channels)
            .and_then(|v| v.checked_mul(hw))
            .ok_or_else(|| Error::Config("broadcast_channel_add element count overflow".into()))?;
        let p = BroadcastChanParams {
            batch: to_u32(batch, "broadcast_channel_add.batch")?,
            channels: to_u32(channels, "broadcast_channel_add.channels")?,
            hw: to_u32(hw, "broadcast_channel_add.hw")?,
            is_nhwc: u32::from(is_nhwc),
        };
        self.dispatch_1d(
            &format!("add_bias_nchw_{}", dtype.suffix()),
            &[x, bias],
            &p,
            total,
        )
    }

    pub(crate) fn cfg_blend(
        &self,
        uncond: MetalBufSlice<'_>,
        cond: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        guidance: f32,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "cfg_blend.count")?,
            mode: 0,
            alpha: guidance,
            beta: 0.0,
        };
        self.dispatch_1d(
            &format!("cfg_blend_{}", dtype.suffix()),
            &[uncond, cond, out],
            &p,
            count,
        )
    }

    pub(crate) fn euler_step_in_place(
        &self,
        x: MetalBufSlice<'_>,
        pred: MetalBufSlice<'_>,
        dt: f32,
        count: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let p = ElemParams {
            count: to_u32(count, "euler_step.count")?,
            mode: 0,
            alpha: dt,
            beta: 0.0,
        };
        self.dispatch_1d(
            &format!("euler_step_{}", dtype.suffix()),
            &[x, pred],
            &p,
            count,
        )
    }

    pub(crate) fn copy_strided(
        &self,
        src: MetalBufSlice<'_>,
        dst: MetalBufSlice<'_>,
        shape: &[usize],
        src_strides: &[usize],
        dst_strides: &[usize],
        dtype: MetalDType,
    ) -> Result<()> {
        if shape.len() > 6 || src_strides.len() != shape.len() || dst_strides.len() != shape.len() {
            return Err(Error::Config(format!(
                "Metal copy_strided invalid rank/strides: shape.len()={}, src_strides.len()={}, dst_strides.len()={} (max rank 6)",
                shape.len(),
                src_strides.len(),
                dst_strides.len()
            )));
        }
        let count: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Config("copy_strided element count overflow".into()))?;
        if count == 0 {
            return Ok(());
        }
        let mut sh = [1u32; 6];
        let mut ss = [0u32; 6];
        let mut ds = [0u32; 6];
        for i in 0..shape.len() {
            sh[i] = to_u32(shape[i], "copy_strided.shape")?;
            ss[i] = to_u32(src_strides[i], "copy_strided.src_strides")?;
            ds[i] = to_u32(dst_strides[i], "copy_strided.dst_strides")?;
        }
        let p = CopyStridedParams {
            count: to_u32(count, "copy_strided.count")?,
            ndim: shape.len() as u32,
            shape: sh,
            src_strides: ss,
            dst_strides: ds,
        };
        self.dispatch_1d(
            &format!("copy_strided_{}", dtype.suffix()),
            &[src, dst],
            &p,
            count,
        )
    }

    pub(crate) fn cast_dtype(
        &self,
        src: MetalBufSlice<'_>,
        dst: MetalBufSlice<'_>,
        count: usize,
        src_dtype: MetalDType,
        dst_dtype: MetalDType,
    ) -> Result<()> {
        let p = CastParams {
            count: to_u32(count, "cast_dtype.count")?,
            src_dtype: src_dtype.code(),
            dst_dtype: dst_dtype.code(),
            _pad: 0,
        };
        self.dispatch_1d("cast", &[src, dst], &p, count)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upsample_nearest_2d(
        &self,
        x: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        n: usize,
        c: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        is_nhwc: bool,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = n
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h_out))
            .and_then(|v| v.checked_mul(w_out))
            .ok_or_else(|| Error::Config("upsample_nearest_2d element count overflow".into()))?;
        let p = Upsample2dParams {
            n: to_u32(n, "upsample.n")?,
            c: to_u32(c, "upsample.c")?,
            h_in: to_u32(h_in, "upsample.h_in")?,
            w_in: to_u32(w_in, "upsample.w_in")?,
            h_out: to_u32(h_out, "upsample.h_out")?,
            w_out: to_u32(w_out, "upsample.w_out")?,
            is_nhwc: u32::from(is_nhwc),
            _pad: 0,
        };
        self.dispatch_1d(
            &format!("upsample_nearest_2x_{}", dtype.suffix()),
            &[x, out],
            &p,
            total,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nchw_to_nhwc(
        &self,
        src: MetalBufSlice<'_>,
        dst: MetalBufSlice<'_>,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = n
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| Error::Config("nchw_to_nhwc element count overflow".into()))?;
        let p = Layout4dParams {
            n: to_u32(n, "nchw_to_nhwc.n")?,
            c: to_u32(c, "nchw_to_nhwc.c")?,
            h: to_u32(h, "nchw_to_nhwc.h")?,
            w: to_u32(w, "nchw_to_nhwc.w")?,
        };
        self.dispatch_1d(
            &format!("nchw_to_nhwc_{}", dtype.suffix()),
            &[src, dst],
            &p,
            total,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nhwc_to_nchw(
        &self,
        src: MetalBufSlice<'_>,
        dst: MetalBufSlice<'_>,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = n
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| Error::Config("nhwc_to_nchw element count overflow".into()))?;
        let p = Layout4dParams {
            n: to_u32(n, "nhwc_to_nchw.n")?,
            c: to_u32(c, "nhwc_to_nchw.c")?,
            h: to_u32(h, "nhwc_to_nchw.h")?,
            w: to_u32(w, "nhwc_to_nchw.w")?,
        };
        self.dispatch_1d(
            &format!("nhwc_to_nchw_{}", dtype.suffix()),
            &[src, dst],
            &p,
            total,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm(
        &self,
        x: MetalBufSlice<'_>,
        weight: Option<(MetalBufSlice<'_>, MetalDType)>,
        shift: Option<MetalBufSlice<'_>>,
        scale: Option<MetalBufSlice<'_>>,
        out: MetalBufSlice<'_>,
        rows: usize,
        cols: usize,
        zero_center: bool,
        mod_rows: usize,
        rows_per_mod: usize,
        eps: f32,
        dtype: MetalDType,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (w_slice, w_dt) = match weight {
            Some((s, dt)) => (s, dt),
            None => (self.dummy_slice(), dtype),
        };
        let p = NormParams {
            rows: to_u32(rows, "rms_norm.rows")?,
            cols: to_u32(cols, "rms_norm.cols")?,
            has_weight: u32::from(weight.is_some()),
            zero_center: u32::from(zero_center),
            has_bias: 0,
            has_shift: u32::from(shift.is_some()),
            has_scale: u32::from(scale.is_some()),
            mod_rows: to_u32(mod_rows, "rms_norm.mod_rows")?,
            rows_per_mod: to_u32(rows_per_mod.max(1), "rms_norm.rows_per_mod")?,
            weight_dtype: w_dt.code(),
            eps,
            bias_dtype: dtype.code(),
        };
        let sh = shift.unwrap_or_else(|| self.dummy_slice());
        let sc = scale.unwrap_or_else(|| self.dummy_slice());
        self.dispatch_kernel(
            &format!("rms_norm_{}", dtype.suffix()),
            &[x, w_slice, sh, sc, out],
            &p,
            MTLSize::d1(rows),
            MTLSize::d1(256),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer_norm(
        &self,
        x: MetalBufSlice<'_>,
        weight: Option<(MetalBufSlice<'_>, MetalDType)>,
        bias: Option<(MetalBufSlice<'_>, MetalDType)>,
        shift: Option<MetalBufSlice<'_>>,
        scale: Option<MetalBufSlice<'_>>,
        out: MetalBufSlice<'_>,
        rows: usize,
        cols: usize,
        mod_rows: usize,
        rows_per_mod: usize,
        eps: f32,
        dtype: MetalDType,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (w_slice, w_dt) = match weight {
            Some((s, dt)) => (s, dt),
            None => (self.dummy_slice(), dtype),
        };
        let (b_slice, b_dt) = match bias {
            Some((s, dt)) => (s, dt),
            None => (self.dummy_slice(), dtype),
        };
        let p = NormParams {
            rows: to_u32(rows, "layer_norm.rows")?,
            cols: to_u32(cols, "layer_norm.cols")?,
            has_weight: u32::from(weight.is_some()),
            zero_center: 0,
            has_bias: u32::from(bias.is_some()),
            has_shift: u32::from(shift.is_some()),
            has_scale: u32::from(scale.is_some()),
            mod_rows: to_u32(mod_rows, "layer_norm.mod_rows")?,
            rows_per_mod: to_u32(rows_per_mod.max(1), "layer_norm.rows_per_mod")?,
            weight_dtype: w_dt.code(),
            eps,
            bias_dtype: b_dt.code(),
        };
        let sh = shift.unwrap_or_else(|| self.dummy_slice());
        let sc = scale.unwrap_or_else(|| self.dummy_slice());
        self.dispatch_kernel(
            &format!("layer_norm_{}", dtype.suffix()),
            &[x, w_slice, b_slice, sh, sc, out],
            &p,
            MTLSize::d1(rows),
            MTLSize::d1(256),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn group_norm(
        &self,
        x: MetalBufSlice<'_>,
        weight: Option<(MetalBufSlice<'_>, MetalDType)>,
        bias: Option<(MetalBufSlice<'_>, MetalDType)>,
        out: MetalBufSlice<'_>,
        batch: usize,
        channels: usize,
        groups: usize,
        hw: usize,
        apply_silu: bool,
        eps: f32,
        dtype: MetalDType,
    ) -> Result<()> {
        if batch == 0 || groups == 0 {
            return Ok(());
        }
        let (w_slice, w_dt) = match weight {
            Some((s, dt)) => (s, dt),
            None => (self.dummy_slice(), dtype),
        };
        let (b_slice, b_dt) = match bias {
            Some((s, dt)) => (s, dt),
            None => (self.dummy_slice(), dtype),
        };
        let p = GroupNormParams {
            batch: to_u32(batch, "group_norm.batch")?,
            channels: to_u32(channels, "group_norm.channels")?,
            groups: to_u32(groups, "group_norm.groups")?,
            hw: to_u32(hw, "group_norm.hw")?,
            has_weight: u32::from(weight.is_some()),
            has_bias: u32::from(bias.is_some()),
            apply_silu: u32::from(apply_silu),
            weight_dtype: w_dt.code(),
            eps,
            bias_dtype: b_dt.code(),
            _p1: 0,
            _p2: 0,
        };
        self.dispatch_kernel(
            &format!("group_norm_{}", dtype.suffix()),
            &[x, w_slice, b_slice, out],
            &p,
            MTLSize::d2(groups, batch),
            MTLSize::d1(256),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope_in_place(
        &self,
        x: MetalBufSlice<'_>,
        cos_tbl: MetalBufSlice<'_>,
        sin_tbl: MetalBufSlice<'_>,
        params: RopeParams,
        interleaved: bool,
        dtype: MetalDType,
    ) -> Result<()> {
        let half_rot = (params.rotary_dim as usize) / 2;
        let total = (params.batch as usize)
            .checked_mul(params.rot_seq as usize)
            .and_then(|v| v.checked_mul(params.heads as usize))
            .and_then(|v| v.checked_mul(half_rot))
            .ok_or_else(|| Error::Config("rope_in_place element count overflow".into()))?;
        if total == 0 {
            return Ok(());
        }
        let name = if interleaved {
            format!("rope_interleaved_{}", dtype.suffix())
        } else {
            format!("rope_split_half_{}", dtype.suffix())
        };
        self.dispatch_1d(&name, &[x, cos_tbl, sin_tbl], &params, total)
    }

    pub(crate) fn sdpa_forward(
        &self,
        q: MetalBufSlice<'_>,
        k: MetalBufSlice<'_>,
        v: MetalBufSlice<'_>,
        out: MetalBufSlice<'_>,
        params: SdpaParams,
        dtype: MetalDType,
    ) -> Result<()> {
        if params.head_dim > 256 {
            return Err(Error::Unsupported(format!(
                "Metal sdpa_forward supports head_dim <= 256 (got {})",
                params.head_dim
            )));
        }
        if params.batch == 0 || params.seq_q == 0 || params.heads == 0 {
            return Ok(());
        }
        // Use hardware `simdgroup_matrix` FlashAttention (`BQ = 32`) for all `head_dim <= 128`
        // (covers FLUX, Qwen, SDXL, LTX-2.5, Hunyuan, Llama), falling back to `sdpa_forward_*`
        // for `128 < head_dim <= 256`.
        if params.head_dim <= 128 {
            let spec = self.arch_spec();
            let kernel_name = match dtype {
                MetalDType::Bf16 => spec.sdpa_bf16_kernel,
                MetalDType::F16 => "flash_attention_simdgroup_f16",
                MetalDType::F32 => "flash_attention_simdgroup_f32",
            };
            let q_blocks = (params.seq_q as usize).div_ceil(32);
            return self.dispatch_kernel(
                kernel_name,
                &[q, k, v, out],
                &params,
                MTLSize::d3(q_blocks, params.heads as usize, params.batch as usize),
                MTLSize::d1(128),
                true,
            );
        }
        let q_groups = (params.seq_q as usize).div_ceil(4);
        self.dispatch_kernel(
            &format!("attention_{}", dtype.suffix()),
            &[q, k, v, out],
            &params,
            MTLSize::d3(q_groups, params.heads as usize, params.batch as usize),
            MTLSize::d1(128),
            true,
        )
    }

    /// Matrix multiply `C[M, N] = A[M, K] * B[N, K]^T + bias?[N]`.
    ///
    /// Uses hardware-accelerated `MPSMatrixMultiplication` on Apple Silicon for 4-byte-aligned
    /// FP16/FP32 GEMMs, routing BF16 (which `MPSMatrixMultiplication` does not support), small
    /// shapes, and unaligned row-byte / offset cases to `gemm_tiled`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_nt(
        &self,
        a: MetalBufSlice<'_>,
        b: MetalBufSlice<'_>,
        bias: Option<(MetalBufSlice<'_>, MetalDType)>,
        c: MetalBufSlice<'_>,
        m: usize,
        n: usize,
        k: usize,
        dtype: MetalDType,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            if should_use_mps_matmul_nt(
                self.rt.has_mps(),
                dtype,
                bias.map(|(_, bdt)| bdt),
                m,
                n,
                k,
                a.offset,
                b.offset,
                c.offset,
            ) {
                let should_flush = {
                    let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.handle.is_none() {
                        let cb = self.rt.command_buffer_retained(self.queue.0)?;
                        guard.handle = Some(objc_metal::RawHandle(cb));
                        guard.encoded_ops = 0;
                    }
                    let cb_id = guard.handle.as_ref().expect("just created").0;
                    self.rt.encode_mps_matmul_nt(
                        self.device,
                        cb_id,
                        a,
                        b,
                        c,
                        m,
                        n,
                        k,
                        dtype,
                    )?;
                    guard.encoded_ops += 1;
                    guard.encoded_ops >= MAX_BATCHED_OPS
                };
                if should_flush {
                    self.sync()?;
                }
                if let Some((bias_slice, _)) = bias {
                    self.broadcast_channel_add_in_place(c, bias_slice, 1, n, m, true, dtype)?;
                }
                return Ok(());
            }
        }

        let (bias_slice, bias_dt) = match bias {
            Some((s, dt)) => (s, dt),
            None => (self.dummy_slice(), dtype),
        };
        let p = GemmParams {
            m: to_u32(m, "gemm.m")?,
            n: to_u32(n, "gemm.n")?,
            k: to_u32(k, "gemm.k")?,
            has_bias: u32::from(bias.is_some()),
            bias_dtype: bias_dt.code(),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        if m <= 8 && k >= 64 {
            return self.dispatch_kernel(
                &format!("gemv_{}", dtype.suffix()),
                &[a, b, bias_slice, c],
                &p,
                MTLSize::d1(n.div_ceil(4)),
                MTLSize::d1(128),
                true,
            );
        }
        let spec = self.arch_spec();
        let kernel_name = match dtype {
            MetalDType::Bf16 => spec.gemm_bf16_kernel,
            MetalDType::F16 => "gemm_simdgroup_f16",
            MetalDType::F32 => "gemm_simdgroup_f32",
        };
        self.dispatch_kernel(
            kernel_name,
            &[a, b, bias_slice, c],
            &p,
            MTLSize::d2(n.div_ceil(64), m.div_ceil(64)),
            MTLSize::d1(128),
            true,
        )
    }

    pub(crate) fn im2col_2d(
        &self,
        x: MetalBufSlice<'_>,
        col: MetalBufSlice<'_>,
        params: Im2ColParams,
        dtype: MetalDType,
    ) -> Result<()> {
        let total = (params.n as usize)
            .checked_mul(params.h_out as usize)
            .and_then(|v| v.checked_mul(params.w_out as usize))
            .and_then(|v| v.checked_mul(params.c_in as usize))
            .and_then(|v| v.checked_mul(params.kh as usize))
            .and_then(|v| v.checked_mul(params.kw as usize))
            .ok_or_else(|| Error::Config("im2col_2d element count overflow".into()))?;
        if total == 0 {
            return Ok(());
        }
        self.dispatch_1d(
            &format!("im2col_{}", dtype.suffix()),
            &[x, col],
            &params,
            total,
        )
    }
}

/// Validated argument bound to a custom Metal compute kernel dispatch (`#4591`).
pub enum CustomMetalArg<'a> {
    Buffer {
        buf: &'a MetalBufferHandle,
        offset: usize,
    },
    Bytes([u8; 8], usize),
}

/// Safe RAII wrapper around a custom `.metallib` loaded via `MTLDevice newLibraryWithData:error:`
/// (`#4591`). Releases all cached `MTLComputePipelineState` handles and the `MTLLibrary` on drop.
pub struct MetalCustomLibrary {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    ctx: Arc<MetalContext>,
    #[cfg(target_os = "macos")]
    library: objc_metal::RawHandle,
    #[cfg(target_os = "macos")]
    pipelines: Mutex<HashMap<String, objc_metal::RawHandle>>,
}

#[cfg(target_os = "macos")]
// SAFETY: `MTLLibrary` is immutable after creation, `pipelines` is guarded by `Mutex`, and
// `MetalContext` is `Send + Sync`.
unsafe impl Send for MetalCustomLibrary {}
#[cfg(target_os = "macos")]
// SAFETY: Same immutable library + `Mutex`-guarded pipeline cache guarantee as `Send`.
unsafe impl Sync for MetalCustomLibrary {}

impl std::fmt::Debug for MetalCustomLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalCustomLibrary")
            .field("device", &self.ctx.device_name())
            .finish()
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalCustomLibrary {
    fn drop(&mut self) {
        let _ = self.ctx.sync();
        if let Ok(mut cache) = self.pipelines.lock() {
            for (_, pso) in cache.drain() {
                self.ctx.rt.release(pso.0);
            }
        }
        self.ctx.rt.release(self.library.0);
    }
}

impl MetalCustomLibrary {
    /// Load a validated `.metallib` payload into `ctx` via `newLibraryWithData:error:`.
    pub fn load_data(ctx: Arc<MetalContext>, bytes: &[u8]) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            let lib = ctx.rt.load_library_from_data(ctx.device, bytes)?;
            Ok(Self {
                ctx,
                library: objc_metal::RawHandle(lib),
                pipelines: Mutex::new(HashMap::new()),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ctx, bytes);
            Err(Error::Unsupported(
                "Metal custom kernel loading requires macOS (Apple Silicon)".into(),
            ))
        }
    }

    /// Dispatch compute function `fn_name` from this custom `.metallib` on `self.ctx`.
    pub fn dispatch(
        &self,
        fn_name: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &[CustomMetalArg<'_>],
    ) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            let pso = {
                let cache = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                cache.get(fn_name).map(|h| h.0)
            };
            let pso = match pso {
                Some(pso) => pso,
                None => {
                    let created =
                        self.ctx
                            .rt
                            .new_compute_pipeline(self.ctx.device, self.library.0, fn_name)?;
                    let mut cache = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(existing) = cache.get(fn_name) {
                        self.ctx.rt.release(created);
                        existing.0
                    } else {
                        cache.insert(fn_name.to_owned(), objc_metal::RawHandle(created));
                        created
                    }
                }
            };
            self.ctx
                .dispatch_custom_pso(pso, fn_name, args, grid, block, shared_mem_bytes)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (fn_name, grid, block, shared_mem_bytes, args);
            Err(Error::Unsupported(
                "Metal custom kernel dispatch requires macOS (Apple Silicon)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_dtype_mps_constants_and_suffixes() {
        assert_eq!(MetalDType::F32.mps_data_type(), Some(0x1000_0020));
        assert_eq!(MetalDType::F16.mps_data_type(), Some(0x1000_0010));
        assert_eq!(MetalDType::Bf16.mps_data_type(), None);
        assert_eq!(MetalDType::Bf16.suffix(), "bf16");
        assert_eq!(MetalDType::F16.suffix(), "f16");
        assert_eq!(MetalDType::F32.suffix(), "f32");
        assert_eq!(MetalDType::from_dtype(DType::Bf16).unwrap(), MetalDType::Bf16);
        assert_eq!(MetalDType::from_dtype(DType::Fp16).unwrap(), MetalDType::F16);
        assert_eq!(MetalDType::from_dtype(DType::F32).unwrap(), MetalDType::F32);
        assert!(MetalDType::from_dtype(DType::I64).is_err());
        assert_eq!(to_u32(42, "ok").unwrap(), 42);
        #[cfg(target_pointer_width = "64")]
        assert!(to_u32((u32::MAX as usize) + 1, "overflow").is_err());
    }

    #[test]
    fn metal_arch_spec_and_simdgroup_matrix_shader_exports() {
        let a7 = MetalArchSpec::for_device(false, false);
        assert_eq!(a7.family, MetalGpuFamily::Apple7_8);
        assert!(!a7.has_native_bfloat_mma);
        assert_eq!(a7.gemm_bf16_kernel, "gemm_simdgroup_bf16_a7");
        assert_eq!(a7.sdpa_bf16_kernel, "flash_attention_simdgroup_bf16_a7");

        // Apple9 hardware with an older metallib lacking `_a9` falls back cleanly to `_a7`.
        let a9_fallback = MetalArchSpec::for_device(true, false);
        assert_eq!(a9_fallback, MetalArchSpec::APPLE7_8);

        let a9 = MetalArchSpec::for_device(true, true);
        assert_eq!(a9.family, MetalGpuFamily::Apple9Plus);
        assert!(a9.has_native_bfloat_mma);
        assert_eq!(a9.gemm_bf16_kernel, "gemm_simdgroup_bf16_a9");
        assert_eq!(a9.sdpa_bf16_kernel, "flash_attention_simdgroup_bf16_a9");

        let metal_src = include_str!("../../strassen-kernels/csrc/metal/kernels.metal");
        for token in [
            "#include <metal_simdgroup_matrix>",
            "DEFINE_GEMV_SIMD(bf16,",
            "DEFINE_GEMM_SGM(bf16_a7,",
            "DEFINE_GEMM_SGM(f16,",
            "DEFINE_GEMM_SGM(f32,",
            "DEFINE_GEMM_SGM(bf16_a9,",
            "DEFINE_FLASH_SDPA_SGM(bf16_a7,",
            "DEFINE_FLASH_SDPA_SGM(f16,",
            "DEFINE_FLASH_SDPA_SGM(f32,",
            "DEFINE_FLASH_SDPA_SGM(bf16_a9,",
            "simdgroup_multiply_accumulate",
        ] {
            assert!(
                metal_src.contains(token),
                "strassen_kernels.metal is missing expected simdgroup_matrix token `{token}`"
            );
        }
    }

    #[test]
    fn metal_mps_matmul_routing_policy() {
        // Large 4-byte-aligned F16 / F32 GEMMs with matching bias engage MPS.
        assert!(should_use_mps_matmul_nt(
            true,
            MetalDType::F16,
            Some(MetalDType::F16),
            256,
            256,
            256,
            0,
            0,
            0
        ));
        assert!(should_use_mps_matmul_nt(
            true,
            MetalDType::F32,
            None,
            128,
            128,
            128,
            0,
            0,
            0
        ));
        // BF16 never routes to MPSMatrixMultiplication.
        assert!(!should_use_mps_matmul_nt(
            true,
            MetalDType::Bf16,
            None,
            256,
            256,
            256,
            0,
            0,
            0
        ));
        // Mismatched bias dtype, small shapes, unaligned offsets, or missing MPS stay off MPS.
        assert!(!should_use_mps_matmul_nt(
            true,
            MetalDType::F16,
            Some(MetalDType::F32),
            256,
            256,
            256,
            0,
            0,
            0
        ));
        assert!(!should_use_mps_matmul_nt(
            true,
            MetalDType::F16,
            None,
            16,
            16,
            16,
            0,
            0,
            0
        ));
        assert!(!should_use_mps_matmul_nt(
            true,
            MetalDType::F16,
            None,
            256,
            256,
            256,
            2,
            0,
            0
        ));
        assert!(!should_use_mps_matmul_nt(
            false,
            MetalDType::F16,
            None,
            256,
            256,
            256,
            0,
            0,
            0
        ));
    }

    #[test]
    fn metal_uniform_struct_sizes_are_16_byte_aligned_or_packed() {
        assert_eq!(std::mem::size_of::<ElemParams>(), 16);
        assert_eq!(std::mem::size_of::<GatedParams>(), 16);
        assert_eq!(std::mem::size_of::<GateResidualParams>(), 32);
        assert_eq!(std::mem::size_of::<BroadcastChanParams>(), 16);
        assert_eq!(std::mem::size_of::<CastParams>(), 16);
        assert_eq!(std::mem::size_of::<Upsample2dParams>(), 32);
        assert_eq!(std::mem::size_of::<Layout4dParams>(), 16);
        assert_eq!(std::mem::size_of::<NormParams>(), 48);
        assert_eq!(std::mem::size_of::<GroupNormParams>(), 48);
        assert_eq!(std::mem::size_of::<RopeParams>(), 48);
        assert_eq!(std::mem::size_of::<SdpaParams>(), 64);
        assert_eq!(std::mem::size_of::<GemmParams>(), 32);
        assert_eq!(std::mem::size_of::<Im2ColParams>(), 64);
    }

    #[test]
    fn metal_source_file_exists_in_manifest_dir() {
        let candidates = metal_source_search_candidates();
        assert!(
            candidates.iter().any(|p| p.is_file()),
            "expected strassen_kernels.metal in candidates: {candidates:?}"
        );
        let lib_candidates = metallib_search_candidates(Some(Path::new("/tmp/custom.metallib")));
        assert_eq!(lib_candidates[0], PathBuf::from("/tmp/custom.metallib"));
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            assert!(lib_candidates.contains(&dir.join(DEFAULT_METALLIB_FILENAME)));
            assert!(
                lib_candidates.contains(
                    &dir.join("..")
                        .join("lib")
                        .join("cozy")
                        .join("strassen")
                        .join(DEFAULT_METALLIB_FILENAME)
                )
            );
            assert!(
                lib_candidates
                    .contains(&dir.join("..").join("lib").join(DEFAULT_METALLIB_FILENAME))
            );
        }
        // Empty explicit path must not inject a bogus empty candidate.
        let empty_explicit = metallib_search_candidates(Some(Path::new("")));
        assert!(empty_explicit.iter().all(|p| !p.as_os_str().is_empty()));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_live_device_smoke_if_available() {
        use crate::v1::ctx::StepCtx;
        use crate::v1::engine::{Engine, EngineConfig};
        use crate::v1::nn;

        let engine = match Engine::metal(EngineConfig::new()) {
            Ok(e) => e,
            Err(Error::Unsupported(reason)) => {
                // Virtualized macOS CI VMs may not expose an Apple Silicon Metal GPU; skip cleanly.
                eprintln!("[strassen-metal] skipping live GPU smoke test: {reason}");
                return;
            }
            Err(err) => panic!("unexpected Engine::metal initialization error: {err}"),
        };
        assert!(engine.is_metal());
        let ctx = StepCtx::with_engine(engine, 1024 * 1024).expect("metal StepCtx");
        let input = [0.0f32, 1.0, -1.0, 2.0];
        let x = ctx.from_host_f32(&input, [1, 4]).expect("upload f32");
        let y = nn::silu(&ctx, &x).expect("metal silu");
        let out = ctx.to_host_f32(&y).expect("readback f32");
        for (&xi, &yi) in input.iter().zip(out.iter()) {
            let expected = xi / (1.0 + (-xi).exp());
            assert!(
                (yi - expected).abs() < 1e-4,
                "metal silu mismatch for {xi}: got {yi}, expected {expected}"
            );
        }
    }
}
