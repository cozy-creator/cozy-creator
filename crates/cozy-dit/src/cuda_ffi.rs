//! Localized FFI boundary for CUDA Driver API (`libcuda`), `cuBLASLt`, and Cozy's precompiled
//! native CUDA kernel bundles (`cozy-runtime/kernels/csrc/` compiled without Python/torch).
//!
//! This is the ONLY module in `cozy-dit` permitted to contain `unsafe` code. Every library is
//! loaded dynamically via `libloading` so `--features cuda` compiles cleanly on headless build
//! machines without requiring the NVIDIA SDK at link time.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;

use libloading::Library;

use crate::{Error, Result};

/// CUDA Driver result code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;
/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;
/// Opaque CUDA event handle (`CUevent`).
pub type CuEvent = *mut c_void;
/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;
/// Opaque CUDA function handle (`CUfunction`).
pub type CuFunction = *mut c_void;
/// Opaque CUDA graph handle (`CUgraph`).
pub type CuGraph = *mut c_void;
/// Opaque instantiated CUDA graph executable (`CUgraphExec`).
pub type CuGraphExec = *mut c_void;
/// Opaque cuBLASLt handle (`cublasLtHandle_t`).
pub type CublasLtHandle = *mut c_void;
/// 64-bit CUDA device virtual address (`CUdeviceptr`).
pub type CuDevicePtr = u64;

/// `CU_STREAM_NON_BLOCKING`.
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
/// `CU_EVENT_DISABLE_TIMING`.
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`.
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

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

type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
type FnCuStreamCreate = unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuEventCreate = unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "system" fn(CuEvent, CuStream) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuEventSynchronize = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuModuleLoad = unsafe extern "system" fn(*mut CuModule, *const c_char) -> CuResult;
type FnCuModuleLoadData = unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuStreamBeginCapture = unsafe extern "system" fn(CuStream, c_int) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "system" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "system" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphLaunch = unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "system" fn(CuGraphExec) -> CuResult;
type FnCuGraphDestroy = unsafe extern "system" fn(CuGraph) -> CuResult;

/// Dynamically loaded CUDA Driver API table for explicit per-block `cuGraphLaunch` execution.
pub struct CudaDriver {
    _lib: Library,
    cu_init: FnCuInit,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_module_load: FnCuModuleLoad,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate: FnCuGraphInstantiateWithFlags,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    cu_graph_destroy: FnCuGraphDestroy,
}

impl CudaDriver {
    /// Load `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows) and resolve graph/stream entrypoints.
    pub fn load() -> Result<Self> {
        let candidate = if cfg!(target_os = "windows") {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        // SAFETY: Opening the system CUDA driver library with standard OS search semantics.
        let lib = unsafe { Library::new(candidate) }.map_err(|e| {
            Error::CudaUnavailable(format!("failed to load {candidate}: {e}"))
        })?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Symbol names and signatures match the NVIDIA CUDA Driver ABI.
                let s = unsafe { lib.get::<$ty>($name) }.map_err(|e| {
                    Error::CudaUnavailable(format!(
                        "missing CUDA driver symbol {}: {e}",
                        String::from_utf8_lossy($name)
                    ))
                })?;
                *s
            }};
        }
        let driver = Self {
            cu_init: sym!(b"cuInit\0", FnCuInit),
            cu_stream_create: sym!(b"cuStreamCreate\0", FnCuStreamCreate),
            cu_stream_destroy: sym!(b"cuStreamDestroy_v2\0", FnCuStreamDestroy),
            cu_stream_synchronize: sym!(b"cuStreamSynchronize\0", FnCuStreamSynchronize),
            cu_event_create: sym!(b"cuEventCreate\0", FnCuEventCreate),
            cu_event_destroy: sym!(b"cuEventDestroy_v2\0", FnCuEventDestroy),
            cu_event_record: sym!(b"cuEventRecord\0", FnCuEventRecord),
            cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0", FnCuStreamWaitEvent),
            cu_event_synchronize: sym!(b"cuEventSynchronize\0", FnCuEventSynchronize),
            cu_module_load: sym!(b"cuModuleLoad\0", FnCuModuleLoad),
            cu_module_load_data: sym!(b"cuModuleLoadData\0", FnCuModuleLoadData),
            cu_module_unload: sym!(b"cuModuleUnload\0", FnCuModuleUnload),
            cu_module_get_function: sym!(b"cuModuleGetFunction\0", FnCuModuleGetFunction),
            cu_launch_kernel: sym!(b"cuLaunchKernel\0", FnCuLaunchKernel),
            cu_stream_begin_capture: sym!(b"cuStreamBeginCapture_v2\0", FnCuStreamBeginCapture),
            cu_stream_end_capture: sym!(b"cuStreamEndCapture\0", FnCuStreamEndCapture),
            cu_graph_instantiate: sym!(
                b"cuGraphInstantiateWithFlags\0",
                FnCuGraphInstantiateWithFlags
            ),
            cu_graph_launch: sym!(b"cuGraphLaunch\0", FnCuGraphLaunch),
            cu_graph_exec_destroy: sym!(b"cuGraphExecDestroy\0", FnCuGraphExecDestroy),
            cu_graph_destroy: sym!(b"cuGraphDestroy\0", FnCuGraphDestroy),
            _lib: lib,
        };
        // SAFETY: `cuInit(0)` initializes the CUDA driver once per process.
        check_cu("cuInit", unsafe { (driver.cu_init)(0) })?;
        Ok(driver)
    }

    pub fn stream_create(&self, flags: c_uint) -> Result<CuStream> {
        let mut stream = std::ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer and driver is initialized.
        check_cu("cuStreamCreate", unsafe {
            (self.cu_stream_create)(&mut stream, flags)
        })?;
        Ok(stream)
    }

    /// # Safety
    /// `stream` must be a valid live `CUstream` created by this driver and no longer referenced.
    pub unsafe fn stream_destroy(&self, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees stream validity and exclusivity.
        check_cu("cuStreamDestroy_v2", unsafe { (self.cu_stream_destroy)(stream) })
    }

    /// # Safety
    /// `stream` must be a valid live `CUstream`.
    pub unsafe fn stream_synchronize(&self, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees `stream` is live.
        check_cu("cuStreamSynchronize", unsafe {
            (self.cu_stream_synchronize)(stream)
        })
    }

    pub fn event_create(&self, flags: c_uint) -> Result<CuEvent> {
        let mut event = std::ptr::null_mut();
        // SAFETY: `event` is a valid out-pointer and driver is initialized.
        check_cu("cuEventCreate", unsafe {
            (self.cu_event_create)(&mut event, flags)
        })?;
        Ok(event)
    }

    /// # Safety
    /// `event` must be a valid live `CUevent` no longer awaited by any stream.
    pub unsafe fn event_destroy(&self, event: CuEvent) -> Result<()> {
        // SAFETY: Caller guarantees event validity and quiescence.
        check_cu("cuEventDestroy_v2", unsafe { (self.cu_event_destroy)(event) })
    }

    /// # Safety
    /// `event` and `stream` must be valid live handles on the active CUDA context.
    pub unsafe fn event_record(&self, event: CuEvent, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees handle validity.
        check_cu("cuEventRecord", unsafe { (self.cu_event_record)(event, stream) })
    }

    /// # Safety
    /// `stream` and `event` must be valid live handles on the active CUDA context.
    pub unsafe fn stream_wait_event(&self, stream: CuStream, event: CuEvent) -> Result<()> {
        // SAFETY: Caller guarantees handle validity.
        check_cu("cuStreamWaitEvent", unsafe {
            (self.cu_stream_wait_event)(stream, event, 0)
        })
    }

    /// # Safety
    /// `event` must be a valid live handle on the active CUDA context.
    pub unsafe fn event_synchronize(&self, event: CuEvent) -> Result<()> {
        // SAFETY: Caller guarantees handle validity.
        check_cu("cuEventSynchronize", unsafe {
            (self.cu_event_synchronize)(event)
        })
    }

    /// Load a per-SM precompiled `.fatbin` sidecar file from disk via `cuModuleLoad`
    /// (e.g. `cozy_kernels_sm120.fatbin`, ~40–60 MiB per user GPU; never `include_bytes!`).
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn module_load(&self, fatbin_path: &Path) -> Result<CuModule> {
        let path_str = fatbin_path.to_str().ok_or_else(|| {
            Error::Kernel(format!(
                "non-UTF-8 fatbin sidecar path: {}",
                fatbin_path.display()
            ))
        })?;
        let c_path = CString::new(path_str)
            .map_err(|_| Error::Kernel("fatbin sidecar path contains NUL byte".into()))?;
        let mut module = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated and caller guarantees an active CUDA context.
        check_cu("cuModuleLoad", unsafe {
            (self.cu_module_load)(&mut module, c_path.as_ptr())
        })?;
        Ok(module)
    }

    /// Load a precompiled `.fatbin` or PTX buffer into the current CUDA context.
    ///
    /// # Safety
    /// `image` must be a valid CUDA fatbin or NUL-terminated PTX buffer.
    pub unsafe fn module_load_data(&self, image: &[u8]) -> Result<CuModule> {
        let mut module = std::ptr::null_mut();
        // SAFETY: Caller supplies a valid fatbin/PTX image buffer.
        check_cu("cuModuleLoadData", unsafe {
            (self.cu_module_load_data)(&mut module, image.as_ptr().cast())
        })?;
        Ok(module)
    }

    /// # Safety
    /// `module` must be a valid loaded `CUmodule` with no in-flight kernels.
    pub unsafe fn module_unload(&self, module: CuModule) -> Result<()> {
        // SAFETY: Caller guarantees module quiescence.
        check_cu("cuModuleUnload", unsafe { (self.cu_module_unload)(module) })
    }

    /// # Safety
    /// `module` must be a valid loaded `CUmodule`.
    pub unsafe fn module_get_function(&self, module: CuModule, name: &CStr) -> Result<CuFunction> {
        let mut func = std::ptr::null_mut();
        // SAFETY: `name` is NUL-terminated and `module` is valid per caller contract.
        check_cu("cuModuleGetFunction", unsafe {
            (self.cu_module_get_function)(&mut func, module, name.as_ptr())
        })?;
        Ok(func)
    }

    /// # Safety
    /// All kernel argument pointers and grid/block dimensions must match `func`'s ABI.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel(
        &self,
        func: CuFunction,
        grid: [c_uint; 3],
        block: [c_uint; 3],
        shared_mem_bytes: c_uint,
        stream: CuStream,
        kernel_params: *mut *mut c_void,
    ) -> Result<()> {
        // SAFETY: Caller guarantees kernel parameters, pointers, and stream lifetime.
        check_cu("cuLaunchKernel", unsafe {
            (self.cu_launch_kernel)(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream,
                kernel_params,
                std::ptr::null_mut(),
            )
        })
    }

    /// # Safety
    /// `stream` must be a valid non-default CUDA stream not currently capturing.
    pub unsafe fn stream_begin_capture(&self, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees non-default idle stream.
        check_cu("cuStreamBeginCapture_v2", unsafe {
            (self.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        })
    }

    /// # Safety
    /// `stream` must currently be in thread-local capture mode.
    pub unsafe fn stream_end_capture(&self, stream: CuStream) -> Result<CuGraph> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: Caller guarantees stream is actively capturing.
        check_cu("cuStreamEndCapture", unsafe {
            (self.cu_stream_end_capture)(stream, &mut graph)
        })?;
        Ok(graph)
    }

    /// # Safety
    /// `graph` must be a valid captured `CUgraph`.
    pub unsafe fn graph_instantiate(&self, graph: CuGraph) -> Result<CuGraphExec> {
        let mut exec = std::ptr::null_mut();
        // SAFETY: Caller guarantees `graph` is valid.
        check_cu("cuGraphInstantiateWithFlags", unsafe {
            (self.cu_graph_instantiate)(&mut exec, graph, 0)
        })?;
        Ok(exec)
    }

    /// # Safety
    /// `exec` and `stream` must be valid, and all baked `varena` VMM addresses must be resident.
    pub unsafe fn graph_launch(&self, exec: CuGraphExec, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees resident stable VAs and live stream/graph handles.
        check_cu("cuGraphLaunch", unsafe { (self.cu_graph_launch)(exec, stream) })
    }

    /// # Safety
    /// `exec` must be valid and idle on all streams.
    pub unsafe fn graph_exec_destroy(&self, exec: CuGraphExec) -> Result<()> {
        // SAFETY: Caller guarantees quiescence.
        check_cu("cuGraphExecDestroy", unsafe {
            (self.cu_graph_exec_destroy)(exec)
        })
    }

    /// # Safety
    /// `graph` must be a valid `CUgraph`.
    pub unsafe fn graph_destroy(&self, graph: CuGraph) -> Result<()> {
        // SAFETY: Caller guarantees graph handle validity.
        check_cu("cuGraphDestroy", unsafe { (self.cu_graph_destroy)(graph) })
    }
}

type FnCublasLtCreate = unsafe extern "C" fn(*mut CublasLtHandle) -> c_int;
type FnCublasLtDestroy = unsafe extern "C" fn(CublasLtHandle) -> c_int;

/// Dynamically loaded `cuBLASLt` handle for BF16/FP16/FP8 dense linears and modulation heads.
pub struct CublasLt {
    _lib: Library,
    handle: CublasLtHandle,
    destroy: FnCublasLtDestroy,
}

impl CublasLt {
    /// Load `libcublasLt` dynamically (CUDA 13 or 12) and eagerly initialize its handle.
    pub fn load() -> Result<Self> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["cublasLt64_13.dll", "cublasLt64_12.dll"]
        } else {
            &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
        };
        let mut last_err = String::new();
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Standard OS dynamic library load of NVIDIA cuBLASLt.
            match unsafe { Library::new(*name) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = e.to_string(),
            }
        }
        let lib = loaded.ok_or_else(|| {
            Error::CudaUnavailable(format!("failed to load cuBLASLt ({last_err})"))
        })?;
        // SAFETY: Symbol signatures match NVIDIA's `cublasLt.h` C ABI.
        let create: FnCublasLtCreate = *unsafe { lib.get(b"cublasLtCreate\0") }
            .map_err(|e| Error::CudaUnavailable(format!("missing cublasLtCreate: {e}")))?;
        // SAFETY: Symbol signatures match NVIDIA's `cublasLt.h` C ABI.
        let destroy: FnCublasLtDestroy = *unsafe { lib.get(b"cublasLtDestroy\0") }
            .map_err(|e| Error::CudaUnavailable(format!("missing cublasLtDestroy: {e}")))?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer.
        let status = unsafe { create(&mut handle) };
        if status != 0 {
            return Err(Error::CudaUnavailable(format!(
                "cublasLtCreate failed with status {status}"
            )));
        }
        Ok(Self {
            _lib: lib,
            handle,
            destroy,
        })
    }

    pub fn raw(&self) -> CublasLtHandle {
        self.handle
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `cublasLtCreate` and is destroyed once here.
            let _ = unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// C-ABI function signatures exported by Cozy's precompiled C-ABI kernel library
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

/// Dynamically loaded handle to Cozy's standalone C-ABI kernel library (`libcozy_kernels`).
pub struct CozyKernelBundle {
    _lib: Library,
    pub rms_rope: Option<FnCozyRmsRope>,
    pub int8_rotate_quantize: Option<FnCozyInt8RotateQuantize>,
    pub fp8_quantize: Option<FnCozyFp8Quantize>,
    pub svdq_quantize: Option<FnCozySvdqQuantize>,
    pub svdq_gemm: Option<FnCozySvdqGemm>,
}

impl CozyKernelBundle {
    /// Open a precompiled C-ABI kernel shared library built from `cozy-runtime/kernels/csrc/`.
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: Loading a user/deployment-supplied Cozy native kernel library.
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            Error::Kernel(format!(
                "failed to load Cozy kernel bundle {}: {e}",
                path.display()
            ))
        })?;
        // SAFETY: Optional symbol lookups matching C-ABI signatures exported from `cozy-kernels`.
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

fn check_cu(op: &'static str, code: CuResult) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Kernel(format!("{op} failed with CUresult {code}")))
    }
}
