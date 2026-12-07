//! Localized FFI boundary for CUDA Driver API (`libcuda`) and `cuBLASLt` for `ember-dit`,
//! re-exporting per-SM sidecar kernel C-ABI bindings from `ember-kernels`.
//!
//! This is the ONLY module in `ember-dit` permitted to contain `unsafe` code. Every library is
//! loaded dynamically via `libloading` so `--features cuda` compiles cleanly on headless build
//! machines without requiring the NVIDIA SDK at link time.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub use ember_kernels::abi::{
    CozyAttn4Call, CozyInt8Prologue, CuFunction, CuModule, CuResult, CuStream,
    FnCozyFp8Quantize, FnCozyInt8RotateQuantize, FnCozyRmsRope, FnCozySvdqGemm,
    FnCozySvdqQuantize, KernelSidecarBundle,
};
use libloading::Library;

use crate::{Error, Result};

/// CUDA device ordinal handle (`CUdevice`).
pub type CuDevice = c_int;
/// Opaque CUDA context handle (`CUcontext`).
pub type CuContext = *mut c_void;
/// Opaque CUDA event handle (`CUevent`).
pub type CuEvent = *mut c_void;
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

type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "system" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuStreamCreate = unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuEventCreate = unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "system" fn(CuEvent, CuStream) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuEventSynchronize = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "system" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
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
    cu_device_get: FnCuDeviceGet,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memset_d8_async: FnCuMemsetD8Async,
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
    /// Load `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows) and resolve context/stream/graph entrypoints.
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
            cu_device_get: sym!(b"cuDeviceGet\0", FnCuDeviceGet),
            cu_device_primary_ctx_retain: sym!(
                b"cuDevicePrimaryCtxRetain\0",
                FnCuDevicePrimaryCtxRetain
            ),
            cu_device_primary_ctx_release: sym!(
                b"cuDevicePrimaryCtxRelease_v2\0",
                FnCuDevicePrimaryCtxRelease
            ),
            cu_ctx_set_current: sym!(b"cuCtxSetCurrent\0", FnCuCtxSetCurrent),
            cu_stream_create: sym!(b"cuStreamCreate\0", FnCuStreamCreate),
            cu_stream_destroy: sym!(b"cuStreamDestroy_v2\0", FnCuStreamDestroy),
            cu_stream_synchronize: sym!(b"cuStreamSynchronize\0", FnCuStreamSynchronize),
            cu_event_create: sym!(b"cuEventCreate\0", FnCuEventCreate),
            cu_event_destroy: sym!(b"cuEventDestroy_v2\0", FnCuEventDestroy),
            cu_event_record: sym!(b"cuEventRecord\0", FnCuEventRecord),
            cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0", FnCuStreamWaitEvent),
            cu_event_synchronize: sym!(b"cuEventSynchronize\0", FnCuEventSynchronize),
            cu_memcpy_htod_async: sym!(b"cuMemcpyHtoDAsync_v2\0", FnCuMemcpyHtoDAsync),
            cu_memcpy_dtoh_async: sym!(b"cuMemcpyDtoHAsync_v2\0", FnCuMemcpyDtoHAsync),
            cu_memset_d8_async: sym!(b"cuMemsetD8Async\0", FnCuMemsetD8Async),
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

    /// Resolve a CUDA device handle for `ordinal` (e.g. `0`).
    pub fn device_get(&self, ordinal: c_int) -> Result<CuDevice> {
        let mut device: CuDevice = 0;
        // SAFETY: `device` is a valid out-pointer and driver is initialized.
        check_cu("cuDeviceGet", unsafe {
            (self.cu_device_get)(&mut device, ordinal)
        })?;
        Ok(device)
    }

    /// Retain the primary CUDA context for `device` (must be paired with `device_primary_ctx_release`).
    pub fn device_primary_ctx_retain(&self, device: CuDevice) -> Result<CuContext> {
        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: `ctx` is a valid out-pointer and `device` came from `cuDeviceGet`.
        check_cu("cuDevicePrimaryCtxRetain", unsafe {
            (self.cu_device_primary_ctx_retain)(&mut ctx, device)
        })?;
        Ok(ctx)
    }

    /// Release one retention count on `device`'s primary CUDA context.
    ///
    /// # Safety
    /// Must balance a prior successful [`Self::device_primary_ctx_retain`] call for `device`
    /// after all handles created on the context have been destroyed.
    pub unsafe fn device_primary_ctx_release(&self, device: CuDevice) -> Result<()> {
        // SAFETY: Caller guarantees balanced retention count and handle teardown.
        check_cu("cuDevicePrimaryCtxRelease_v2", unsafe {
            (self.cu_device_primary_ctx_release)(device)
        })
    }

    /// Bind `ctx` as the current CUDA context on the calling thread.
    ///
    /// # Safety
    /// `ctx` must be a valid live `CUcontext` (or null to unbind).
    pub unsafe fn ctx_set_current(&self, ctx: CuContext) -> Result<()> {
        // SAFETY: Caller guarantees `ctx` is valid or null.
        check_cu("cuCtxSetCurrent", unsafe { (self.cu_ctx_set_current)(ctx) })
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

    /// # Safety
    /// `dst_device` and `src_host` must be valid for `byte_count` bytes on `stream`'s active context.
    pub unsafe fn memcpy_htod_async(
        &self,
        dst_device: CuDevicePtr,
        src_host: *const c_void,
        byte_count: usize,
        stream: CuStream,
    ) -> Result<()> {
        // SAFETY: Caller guarantees valid device/host buffers and stream lifetime.
        check_cu("cuMemcpyHtoDAsync_v2", unsafe {
            (self.cu_memcpy_htod_async)(dst_device, src_host, byte_count, stream)
        })
    }

    /// # Safety
    /// `dst_host` and `src_device` must be valid for `byte_count` bytes on `stream`'s active context.
    pub unsafe fn memcpy_dtoh_async(
        &self,
        dst_host: *mut c_void,
        src_device: CuDevicePtr,
        byte_count: usize,
        stream: CuStream,
    ) -> Result<()> {
        // SAFETY: Caller guarantees valid host/device buffers and stream lifetime.
        check_cu("cuMemcpyDtoHAsync_v2", unsafe {
            (self.cu_memcpy_dtoh_async)(dst_host, src_device, byte_count, stream)
        })
    }

    /// # Safety
    /// `dst_device` must be a valid device allocation of at least `count` bytes on `stream`'s context.
    pub unsafe fn memset_d8_async(
        &self,
        dst_device: CuDevicePtr,
        value: u8,
        count: usize,
        stream: CuStream,
    ) -> Result<()> {
        // SAFETY: Caller guarantees valid device buffer and stream lifetime.
        check_cu("cuMemsetD8Async", unsafe {
            (self.cu_memset_d8_async)(dst_device, value, count, stream)
        })
    }

    /// Load a pure-device `.fatbin` module from disk via `cuModuleLoad` (reserved for pure device
    /// elementwise kernels; host-launched kernels from `cozy-runtime/kernels/csrc/` ship in per-SM
    /// C-ABI shared libraries `libember_kernels_sm{86,89,90,120}.so` loaded via `libloading`).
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

/// Owns a retained device primary CUDA context, two non-blocking CUDA streams
/// (`compute_stream` + `copy_stream`), synchronization events, and instantiated per-block
/// `CUgraphExec` handles for zero-overhead `cuGraphLaunch` replay.
///
/// Implementing `Drop` here guarantees every allocated graph, event, stream, and primary context
/// retention count is released cleanly — including on partial-allocation failures inside `new()`.
pub struct CudaBlockGraphRuntime {
    driver: CudaDriver,
    device: CuDevice,
    context: CuContext,
    compute_stream: CuStream,
    copy_stream: CuStream,
    copy_done_events: Vec<CuEvent>,
    compute_done_events: Vec<CuEvent>,
    block_graphs: Vec<Option<CuGraphExec>>,
}

impl CudaBlockGraphRuntime {
    /// Initialize the runtime on CUDA device `0`, retaining and activating its primary context.
    pub fn new(block_count: usize) -> Result<Self> {
        Self::new_on_device(0, block_count)
    }

    /// Initialize the runtime on `device_ordinal`, retaining and activating its primary context.
    ///
    /// Partial allocations are cleaned up automatically by [`Drop`] if any subsequent CUDA call
    /// fails.
    pub fn new_on_device(device_ordinal: c_int, block_count: usize) -> Result<Self> {
        let driver = CudaDriver::load()?;
        let device = driver.device_get(device_ordinal)?;
        let context = driver.device_primary_ctx_retain(device)?;
        // Construct `Self` immediately after retaining the primary context so any error below
        // unwinds through `Drop`, releasing all already-allocated events, streams, and the context.
        let mut runtime = Self {
            driver,
            device,
            context,
            compute_stream: std::ptr::null_mut(),
            copy_stream: std::ptr::null_mut(),
            copy_done_events: Vec::with_capacity(block_count),
            compute_done_events: Vec::with_capacity(block_count),
            block_graphs: vec![None; block_count],
        };
        // SAFETY: `runtime.context` was just retained for `runtime.device`.
        unsafe { runtime.driver.ctx_set_current(runtime.context) }?;
        runtime.compute_stream = runtime.driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        runtime.copy_stream = runtime.driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        for _ in 0..block_count {
            runtime
                .copy_done_events
                .push(runtime.driver.event_create(CU_EVENT_DISABLE_TIMING)?);
            runtime
                .compute_done_events
                .push(runtime.driver.event_create(CU_EVENT_DISABLE_TIMING)?);
        }
        Ok(runtime)
    }

    pub fn device(&self) -> CuDevice {
        self.device
    }

    pub fn context(&self) -> CuContext {
        self.context
    }

    pub fn compute_stream(&self) -> CuStream {
        self.compute_stream
    }

    pub fn copy_stream(&self) -> CuStream {
        self.copy_stream
    }

    pub fn driver(&self) -> &CudaDriver {
        &self.driver
    }

    pub fn block_count(&self) -> usize {
        self.block_graphs.len()
    }

    pub fn copy_done_event(&self, block: usize) -> Option<CuEvent> {
        self.copy_done_events.get(block).copied()
    }

    pub fn compute_done_event(&self, block: usize) -> Option<CuEvent> {
        self.compute_done_events.get(block).copied()
    }

    pub fn block_graph(&self, block: usize) -> Option<CuGraphExec> {
        self.block_graphs.get(block).copied().flatten()
    }

    pub fn check_cancelled(cancel: &AtomicBool, block: usize) -> Result<()> {
        if cancel.load(Ordering::Acquire) {
            Err(Error::Schedule(format!(
                "cancelled cleanly at block boundary {block}"
            )))
        } else {
            Ok(())
        }
    }
}

impl Drop for CudaBlockGraphRuntime {
    fn drop(&mut self) {
        if !self.context.is_null() {
            // SAFETY: `self.context` was retained in `new_on_device` and has not yet been released.
            let _ = unsafe { self.driver.ctx_set_current(self.context) };
        }
        if !self.compute_stream.is_null() {
            // SAFETY: `self.compute_stream` is a live stream owned by `self`.
            let _ = unsafe { self.driver.stream_synchronize(self.compute_stream) };
        }
        if !self.copy_stream.is_null() {
            // SAFETY: `self.copy_stream` is a live stream owned by `self`.
            let _ = unsafe { self.driver.stream_synchronize(self.copy_stream) };
        }
        for slot in &mut self.block_graphs {
            if let Some(exec) = slot.take()
                && !exec.is_null()
            {
                // SAFETY: Streams are quiescent and `exec` is owned exclusively by `self`.
                let _ = unsafe { self.driver.graph_exec_destroy(exec) };
            }
        }
        for event in self.compute_done_events.drain(..) {
            if !event.is_null() {
                // SAFETY: Streams are quiescent and `event` is owned exclusively by `self`.
                let _ = unsafe { self.driver.event_destroy(event) };
            }
        }
        for event in self.copy_done_events.drain(..) {
            if !event.is_null() {
                // SAFETY: Streams are quiescent and `event` is owned exclusively by `self`.
                let _ = unsafe { self.driver.event_destroy(event) };
            }
        }
        if !self.copy_stream.is_null() {
            // SAFETY: `self.copy_stream` is quiescent and owned exclusively by `self`.
            let _ = unsafe { self.driver.stream_destroy(self.copy_stream) };
            self.copy_stream = std::ptr::null_mut();
        }
        if !self.compute_stream.is_null() {
            // SAFETY: `self.compute_stream` is quiescent and owned exclusively by `self`.
            let _ = unsafe { self.driver.stream_destroy(self.compute_stream) };
            self.compute_stream = std::ptr::null_mut();
        }
        if !self.context.is_null() {
            // SAFETY: Balances the single `cuDevicePrimaryCtxRetain` call in `new_on_device`.
            let _ = unsafe { self.driver.device_primary_ctx_release(self.device) };
            self.context = std::ptr::null_mut();
        }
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

fn check_cu(op: &'static str, code: CuResult) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Kernel(format!("{op} failed with CUresult {code}")))
    }
}
