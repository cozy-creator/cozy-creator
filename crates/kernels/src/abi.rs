//! C-ABI parameter descriptors, kernel entrypoint function-pointer signatures, and dynamic
//! sidecar loader for Cozy's precompiled CUDA kernel bundles (`cozy-runtime/kernels/csrc/`).

#![allow(unsafe_code)]

use std::ffi::{c_int, c_void};

#[cfg(feature = "cuda")]
use std::path::Path;

#[cfg(feature = "cuda")]
use libloading::Library;

#[cfg(feature = "cuda")]
use crate::{Error, Result};

/// CUDA Driver result code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;
/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;
/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;
/// Opaque CUDA function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

/// C-ABI prologue descriptor matching `cozy_int8::Prologue` in `cozy-runtime/kernels/csrc/gemm/int8.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CozyInt8Prologue {
    pub scale: *const c_void,
    pub shift: *const c_void,
    pub scale_stride: i64,
    pub shift_stride: i64,
    pub rows_per_entry: c_int,
    /// `0 = none`, `1 = layer`, `2 = rms`.
    pub norm: c_int,
    pub eps: f32,
    /// `0 = none`, `1 = gelu`, `2 = gelu_tanh`, `3 = situ`, `4 = swiglu`.
    pub activation: c_int,
    pub up: *const c_void,
}

impl Default for CozyInt8Prologue {
    fn default() -> Self {
        Self {
            scale: std::ptr::null(),
            shift: std::ptr::null(),
            scale_stride: 0,
            shift_stride: 0,
            rows_per_entry: 1,
            norm: 0,
            eps: 0.0,
            activation: 0,
            up: std::ptr::null(),
        }
    }
}

/// C-ABI attention call descriptor matching `cozy::attn4::Call` in `cozy-runtime/kernels/csrc/attn4/attn4.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CozyAttn4Call {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub out: *mut c_void,
    pub q4: *mut c_void,
    pub k4: *mut c_void,
    pub v8: *mut c_void,
    pub q_scale: *mut f32,
    pub k_scale: *mut f32,
    pub v_scale: *mut f32,
    pub k_sum: *mut i64,
    pub batch: c_int,
    pub heads: c_int,
    pub heads_k: c_int,
    pub len_q: c_int,
    pub len_k: c_int,
    pub cta_k: c_int,
    pub bf16: bool,
    pub scale: f32,
    pub q_strides: [i64; 3],
    pub k_strides: [i64; 3],
    pub v_strides: [i64; 3],
    pub out_strides: [i64; 3],
}

/// C-ABI function signatures exported by the precompiled native kernel sidecar library
/// (compiled from `cozy-runtime/kernels/csrc/` without nanobind/Python/PyTorch).
pub type FnCozyInt8RotateQuantize = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    q: *mut i8,
    scales: *mut f32,
    m: c_int,
    k: c_int,
    prologue: *const CozyInt8Prologue,
    stream: CuStream,
) -> CuResult;

pub type FnCozyFp8Quantize = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    q: *mut c_void,
    scales: *mut f32,
    m: c_int,
    k: c_int,
    prologue: *const CozyInt8Prologue,
    stream: CuStream,
) -> CuResult;

pub type FnCozySvdqQuantize = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    p: *const f32,
    g: *const f32,
    down: *const c_void,
    act: *mut c_void,
    ascales: *mut c_void,
    la: *mut c_void,
    m: c_int,
    k: c_int,
    r: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnCozySvdqGemm = unsafe extern "C" fn(
    act: *const c_void,
    ascales: *const c_void,
    w: *const c_void,
    wscales: *const c_void,
    gx: *const f32,
    gw: *const f32,
    c: *const f32,
    la: *const c_void,
    up: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    r: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnCozyRmsRope = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    freqs: *const c_void,
    q_scale: *const c_void,
    k_scale: *const c_void,
    q_out: *mut c_void,
    k_out: *mut c_void,
    batch: i64,
    dim1: i64,
    dim2: i64,
    head_dim: i64,
    rot_dim: i64,
    freqs_batch: i64,
    freqs_dim1: i64,
    freqs_dim2: i64,
    q_s0: i64,
    q_s1: i64,
    q_s2: i64,
    q_s3: i64,
    k_s0: i64,
    k_s1: i64,
    k_s2: i64,
    k_s3: i64,
    qo_s0: i64,
    qo_s1: i64,
    qo_s2: i64,
    qo_s3: i64,
    ko_s0: i64,
    ko_s1: i64,
    ko_s2: i64,
    ko_s3: i64,
    f_s0: i64,
    f_s1: i64,
    f_s2: i64,
    f_s3: i64,
    f_s4: i64,
    f_s5: i64,
    qs_stride: i64,
    ks_stride: i64,
    epsilon: f32,
    input_dtype_code: c_int,
    freqs_dtype_code: c_int,
    scale_dtype_code: c_int,
    has_k: bool,
    split_half: bool,
    stream: CuStream,
);

/// Dynamically loaded handle to a per-SM C-ABI kernel sidecar shared library
/// (`libember_kernels_sm{86,89,90,120}.so`, wrapping `cozy-runtime/kernels/csrc/` C++ host
/// launchers via thin `extern "C"` shims — zero Python/PyTorch, zero `include_bytes!`).
#[cfg(feature = "cuda")]
pub struct KernelSidecarBundle {
    _lib: Library,
    pub rms_rope: Option<FnCozyRmsRope>,
    pub int8_rotate_quantize: Option<FnCozyInt8RotateQuantize>,
    pub fp8_quantize: Option<FnCozyFp8Quantize>,
    pub svdq_quantize: Option<FnCozySvdqQuantize>,
    pub svdq_gemm: Option<FnCozySvdqGemm>,
}

#[cfg(feature = "cuda")]
impl KernelSidecarBundle {
    /// Open a precompiled C-ABI kernel sidecar library built from `cozy-runtime/kernels/csrc/`.
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: Loading a user/deployment-supplied native Ember kernel library.
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            Error::Kernel(format!(
                "failed to load Ember kernel sidecar {}: {e}",
                path.display()
            ))
        })?;
        // SAFETY: Optional symbol lookups matching C-ABI signatures exported from `ember-kernels`.
        let rms_rope = unsafe { lib.get::<FnCozyRmsRope>(b"launch_rms_rope_kernel\0") }
            .ok()
            .map(|s| *s);
        // SAFETY: Optional symbol lookup for `cozy_int8_rotate_quantize`.
        let int8_rotate_quantize =
            unsafe { lib.get::<FnCozyInt8RotateQuantize>(b"cozy_int8_rotate_quantize\0") }
                .ok()
                .map(|s| *s);
        // SAFETY: Optional symbol lookup for `cozy_fp8_quantize`.
        let fp8_quantize = unsafe { lib.get::<FnCozyFp8Quantize>(b"cozy_fp8_quantize\0") }
            .ok()
            .map(|s| *s);
        // SAFETY: Optional symbol lookup for `cozy_svdq_quantize`.
        let svdq_quantize = unsafe { lib.get::<FnCozySvdqQuantize>(b"cozy_svdq_quantize\0") }
            .ok()
            .map(|s| *s);
        // SAFETY: Optional symbol lookup for `cozy_svdq_gemm`.
        let svdq_gemm = unsafe { lib.get::<FnCozySvdqGemm>(b"cozy_svdq_gemm\0") }
            .ok()
            .map(|s| *s);
        Ok(Self {
            _lib: lib,
            rms_rope,
            int8_rotate_quantize,
            fp8_quantize,
            svdq_quantize,
            svdq_gemm,
        })
    }
}
